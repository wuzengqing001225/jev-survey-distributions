"""Collect model probabilities for the frozen Study 2 requests. Standard library only.
  python3 s2_run.py probe  <model>                      four harmless requests; checks the response schema, the precision of
                                                        the returned values and whether identical requests agree
  python3 s2_run.py run    <model> [--condition primary|variant|dev_followup] [--limit N]
  python3 s2_run.py keycheck <model>                    where the API key is read from and its shape (never its content)
  python3 s2_run.py status <model>                      progress, and the largest difference between repeated responses
Responses are cached in runs/<model>/responses.sqlite3; rerunning resumes. The API key is read from the
environment variable or key file named in models.json and is never printed or stored."""
import argparse, datetime as dt, os, sqlite3, string, sys, time, urllib.error, urllib.request
from s2_common import *

MAX_RETRY = 2            # extra attempts after a transport error, HTTP 429 or 5xx
ATTEMPT_MARGIN = 1.05    # hard cap on POST attempts relative to the planned number of calls
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()

class Store:
    def __init__(self, model):
        d = RUNS / model; d.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(d / "responses.sqlite3")
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (request_id TEXT, rep INTEGER, payload_sha TEXT, probs TEXT, request_json TEXT, response_json TEXT, meta TEXT, ts TEXT, PRIMARY KEY (request_id, rep))")
        self.db.execute("CREATE TABLE IF NOT EXISTS attempts (n INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, rep INTEGER, status TEXT, ts TEXT)")
        self.db.commit()
    def has(self, rid, rep): return self.db.execute("SELECT 1 FROM responses WHERE request_id=? AND rep=?", (rid, rep)).fetchone() is not None
    def put(self, rid, rep, payload, probs, response, meta):
        self.db.execute("INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?,?)", (rid, rep, digest(payload), json.dumps(probs), json.dumps(payload, ensure_ascii=False),
                        json.dumps(response, ensure_ascii=False), json.dumps(meta, ensure_ascii=False), now())); self.db.commit()
    def attempt(self, rid, rep, status):
        self.db.execute("INSERT INTO attempts(request_id, rep, status, ts) VALUES (?,?,?,?)", (rid, rep, str(status), now())); self.db.commit()
    def n_attempts(self): return self.db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    def n_responses(self): return self.db.execute("SELECT count(*) FROM responses").fetchone()[0]

KEY_NAMES = {"typesafe_api_key", "api_key", "apikey", "key", "token"}
def clean_key(text):
    """first usable line of a key file or variable: tolerates a BOM, comments, quotes, `NAME=value`, `name: value`, `export ...`, `Bearer ...`"""
    for line in text.lstrip("\ufeff").splitlines():
        x = line.strip()
        if not x or x.startswith("#"): continue
        if x.lower().startswith("export "): x = x[7:].strip()
        for sep in ("=", ":"):
            name, _, value = x.partition(sep)
            if value and name.strip().strip("\"'").lower() in KEY_NAMES: x = value.strip(); break
        x = x.strip().strip("\"'").strip()
        if x.lower().startswith("bearer "): x = x[7:].strip()
        return x or None
    return None

def key_report(cfg):
    """where the key comes from and what it looks like, without revealing any character of it"""
    env = cfg.get("key_env"); out = dict(env_variable=env, env_variable_set=bool(env and os.environ.get(env)), key_file=cfg.get("key_file"))
    raw = None
    if out["env_variable_set"]: raw, out["source_used"] = os.environ[env], "environment variable (takes precedence over the file)"
    elif cfg.get("key_file"):
        p = Path(cfg["key_file"]).expanduser(); out["key_file_exists"] = p.exists()
        if p.exists():
            data = p.read_bytes(); out.update(source_used="key file", file_bytes=len(data), file_starts_like_rtf=data.startswith(b"{\\rtf"), file_is_utf8=True)
            try: raw = data.decode("utf-8")
            except UnicodeDecodeError: out["file_is_utf8"] = False
    key = clean_key(raw) if raw else None
    if raw: out.update(nonempty_lines=len([x for x in raw.splitlines() if x.strip()]), key_found=bool(key))
    if key: out.update(key_length=len(key), contains_whitespace=any(c.isspace() for c in key), only_printable_ascii=all(33 <= ord(c) <= 126 for c in key))
    return out

def load_key(cfg):
    raw = os.environ.get(cfg.get("key_env", "")) if cfg.get("key_env") else None
    if not raw and cfg.get("key_file"):
        p = Path(cfg["key_file"]).expanduser()
        if p.exists(): raw = p.read_text(encoding="utf-8", errors="replace")
    return clean_key(raw) if raw else None

def post(url, body, key, timeout=90):
    headers = {"Content-Type": "application/json"}
    if key: headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))

def get_json(url, key, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read().decode("utf-8"))

def server_info(cfg, key):
    """what the server reports about itself (weights, calibration constants); kept with the run for provenance"""
    out = {}
    for path in cfg.get("info_paths", []):
        try: out[path] = get_json(cfg["base_url"].rstrip("/") + path, key)
        except Exception as e: out[path] = dict(error=type(e).__name__)
    return out

def find_probabilities(obj, options):
    """locate the per-option probability mapping anywhere in a systemone-style response"""
    if isinstance(obj, dict):
        p = obj.get("probabilities")
        if isinstance(p, dict) and set(options) <= set(p): return p
        for v in obj.values():
            r = find_probabilities(v, options)
            if r is not None: return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_probabilities(v, options)
            if r is not None: return r
    return None

def validate(p, options):
    v = [float(p[o]) for o in options]
    if not all(x == x and 0 <= x <= 1 for x in v): raise ValueError("probability outside [0,1]")
    s = sum(v)
    if s <= 0 or abs(s - 1) > 0.005 * len(v) + 1e-8: raise ValueError(f"probabilities sum to {s:.4f}")
    return [x / s for x in v]

def systemone_body(cfg, payload):
    body = json.loads(json.dumps(payload))
    if cfg.get("model"): body = dict(model=cfg["model"], **body)
    crit = list(body["questions"]["answer"]["criteria"])
    style = cfg.get("criteria_style", "null_dict")
    body["questions"]["answer"]["criteria"] = crit if style == "list" else ({o: o for o in crit} if style == "desc_dict" else {o: None for o in crit})
    if cfg.get("state_style") == "string": body["state"] = json.dumps(body["state"], ensure_ascii=False, indent=1)
    return body

def ask_systemone(cfg, payload, options, key):
    body = systemone_body(cfg, payload)
    status, obj = post(cfg["base_url"].rstrip("/") + "/v1/systemone", body, key, cfg.get("timeout_seconds", 90))
    if cfg.get("require_model_echo") and obj.get("model") != cfg["model"]: raise ValueError("response model differs from the pinned version: " + str(obj.get("model")))
    p = find_probabilities(obj, options)
    if p is None: raise ValueError("no per-option probabilities found in the response")
    return validate(p, options), obj, dict(model_reported=obj.get("model") if isinstance(obj, dict) else None)

LETTERS = string.ascii_uppercase
def logprob_prompt(payload):
    st, q = payload["state"], payload["questions"]["answer"]; opts = list(q["criteria"])
    lines = ["Survey: " + st["survey"], "Field period: " + st.get("field_period", ""), "Population: " + st["population"]["description"]]
    if st["known_answers"]:
        lines.append("Known answers given by this person in the same survey:")
        lines += [f"- Question: {k['question']}\n  Answer: {k['answer']}" for k in st["known_answers"]]
    lines += ["", "Task: " + q["instructions"]["question"], "Survey question: " + q["instructions"]["survey_question"], "Options:"]
    lines += [f"({LETTERS[i]}) {o}" for i, o in enumerate(opts)]
    return "\n".join(lines) + "\nAnswer: (", opts

def ask_logprob(cfg, payload, options, key):
    """open-weight LLM read through next-token log probabilities of the option letters (OpenAI-compatible /v1/completions)"""
    prompt, shown = logprob_prompt(payload); k = cfg.get("top_logprobs", 20)
    status, obj = post(cfg["base_url"].rstrip("/") + "/v1/completions", dict(model=cfg["model"], prompt=prompt, max_tokens=1, temperature=0, logprobs=k), key, cfg.get("timeout_seconds", 90))
    lp = obj["choices"][0]["logprobs"]
    if lp.get("top_logprobs"): top = dict(lp["top_logprobs"][0])
    else: top = {t["token"]: t["logprob"] for t in lp["content"][0]["top_logprobs"]}
    mass = {}
    for tok, v in top.items():
        t = tok.strip()
        if len(t) == 1 and t in LETTERS[: len(shown)]: mass[t] = mass.get(t, 0.0) + float(np.exp(v))
    missing = [LETTERS[i] for i in range(len(shown)) if LETTERS[i] not in mass]
    if len(missing) == len(shown): raise ValueError("no option letter among the returned top tokens")
    floor = float(np.exp(min(top.values())))
    raw = {o: mass.get(LETTERS[i], floor) for i, o in enumerate(shown)}       # a letter outside the top-k gets the smallest listed mass
    s = sum(raw.values())
    return [raw[o] / s for o in options], obj, dict(option_letter_mass=float(sum(mass.values())), letters_outside_top_k=missing)

ASK = dict(systemone=ask_systemone, logprob=ask_logprob)

def planned(cfg, condition=None):
    reqs = {r["id"]: r for r in read_json(DESIGN / "requests.json")["requests"]}
    jobs = [tuple(j) for j in read_json(DESIGN / "schedule.json")["jobs"]]
    if cfg.get("deterministic"):                  # one pass; identical requests give identical outputs (checked on a subset)
        seen, uniq = set(), []
        for rid, rep in jobs:
            if rid not in seen: seen.add(rid); uniq.append((rid, 0))
        jobs = uniq + [(rid, 1) for rid, _ in uniq[:30]]
    if condition: jobs = [j for j in jobs if reqs[j[0]]["condition"] == condition]
    return reqs, jobs

def run(name, condition, limit):
    cfg = read_json(HERE / "models.json")[name]; key = load_key(cfg)
    if "FILL_IN" in json.dumps(cfg): raise SystemExit(f"models.json entry '{name}' still contains FILL_IN; record the resolved commits first (MODELS_SETUP.md).")
    if cfg["backend"] == "systemone" and cfg["base_url"].startswith("https://api.typesafe.ai") and not key: raise SystemExit("No API key found (see key_env / key_file in models.json).")
    design = dict(sample=sha_file(DESIGN / "sample.json"), requests=sha_file(DESIGN / "requests.json"), schedule=sha_file(DESIGN / "schedule.json"))
    freeze = DESIGN / "FROZEN.json"
    if not freeze.exists(): raise SystemExit("Design is not frozen. Run `python3 s2_freeze.py --commit=<public commit>` after the protocol is committed, then rerun.")
    if read_json(freeze)["sha256"] != design: raise SystemExit("Design files differ from the frozen hashes; refusing to collect.")
    if read_json(freeze).get("models_sha256") not in (None, sha_file(HERE / "models.json")): print("NOTE: models.json changed after the freeze; report the change.", flush=True)
    reqs, jobs = planned(cfg, condition); store = Store(name)
    if cfg.get("info_paths"):
        p = RUNS / name / "server_info.json"; log = read_json(p) if p.exists() else []
        write_json(p, log + [dict(utc=now(), revision=cfg.get("revision"), runtime=cfg.get("runtime"), info=server_info(cfg, key))])
    cap = int(len(planned(cfg)[1]) * ATTEMPT_MARGIN) + 5; done = 0
    pending = [j for j in jobs if not store.has(*j)]; todo = pending[: limit or None]
    print(f"{name}: {len(jobs) - len(pending)} cached, {len(todo)} to collect now", flush=True)
    for rid, rep in todo:
        r = reqs[rid]; err = None
        for attempt in range(MAX_RETRY + 1):
            if store.n_attempts() >= cap: raise SystemExit("Attempt cap reached; stopping.")
            try:
                probs, obj, meta = ASK[cfg["backend"]](cfg, r["payload"], r["options"], key)
                store.attempt(rid, rep, 200); store.put(rid, rep, r["payload"], probs, obj, dict(meta, model_config=name, revision=cfg.get("revision"), runtime=cfg.get("runtime"))); err = None; break
            except urllib.error.HTTPError as e:
                store.attempt(rid, rep, e.code); err = f"HTTP {e.code}"
                if e.code not in (429, 500, 502, 503, 504): break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                store.attempt(rid, rep, type(e).__name__); err = type(e).__name__
            except (ValueError, KeyError, IndexError, TypeError) as e:
                store.attempt(rid, rep, "invalid:" + str(e)[:80]); err = "invalid response: " + str(e)[:120]; break
            time.sleep(float(os.environ.get("S2_RETRY_SLEEP", 2)) * (attempt + 1))
        if err:
            if key: err = err.replace(key, "[REDACTED]")
            write_json(RUNS / name / "status.json", dict(utc=now(), status="stopped", reason=err, request=rid, responses=store.n_responses(), attempts=store.n_attempts()))
            raise SystemExit(f"Stopped at {rid} rep {rep}: {err}")
        done += 1
        if done % 100 == 0: print(f"  {done}/{len(todo)}", flush=True)
        if cfg.get("pause_seconds"): time.sleep(cfg["pause_seconds"])
    left = len([j for j in jobs if not store.has(*j)])
    write_json(RUNS / name / "status.json", dict(utc=now(), status="complete" if left == 0 else "partial", remaining=left, responses=store.n_responses(), attempts=store.n_attempts(), design=design))
    print(f"{name}: collected {done}; remaining {left}; total stored {store.n_responses()}")

def probe(name):
    cfg = read_json(HERE / "models.json")[name]; key = load_key(cfg)
    def ask(population, known, survey_question, question, options):
        payload = dict(state=dict(survey="Connectivity check", field_period="n/a", population=dict(description=population), known_answers=known),
                       questions=dict(answer=dict(type="choice", instructions=dict(survey_question=survey_question, question=question), criteria={o: None for o in options})))
        t = time.time()
        try: probs, obj, meta = ASK[cfg["backend"]](cfg, payload, options, key)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and (cfg.get("key_env") or cfg.get("key_file")): print("key check (no character of the key is shown):", json.dumps(key_report(cfg), ensure_ascii=False, indent=1))
            raise SystemExit(f"probe failed: HTTP {e.code}")
        except Exception as e:
            msg = str(e); raise SystemExit("probe failed: " + (msg.replace(key, "[REDACTED]") if key else msg))
        return probs, obj, meta, round(time.time() - t, 2)
    if (cfg.get("key_env") or cfg.get("key_file")) and not key:
        print("key check:", json.dumps(key_report(cfg), ensure_ascii=False, indent=1)); raise SystemExit("probe failed: no API key found (see key_env / key_file in models.json).")
    sides, suits = ["Heads", "Tails"], ["Hearts", "Diamonds", "Clubs", "Spades"]
    coin = [ask("A fair coin is tossed once.", [], "Which side came up?", "Report the probability of each side.", sides) for _ in range(3)]
    probs, obj, meta, _ = coin[0]
    print("probe ok:", dict(zip(sides, [round(x, 4) for x in probs])), meta)
    print("top-level response fields:", sorted(obj) if isinstance(obj, dict) else type(obj).__name__)
    raw = find_probabilities(obj, sides) if cfg["backend"] == "systemone" else None
    if raw is not None: print("values as returned (shows the precision of the interface):", raw)
    spread = max(abs(x - y) for c in coin[1:] for x, y in zip(c[0], probs))
    print(f"same request sent 3 times: max abs difference {spread:.6f}; seconds per call {[c[3] for c in coin]}")
    card = ask("One card is drawn from a well-shuffled standard 52-card deck.", [dict(question="Is the card red or black?", answer="Red")],
               "Which suit is the card?", "Report the probability of each suit.", suits)
    print("request with one known answer and four options:", dict(zip(suits, [round(x, 4) for x in card[0]])), f"({card[3]} s)")
    info = server_info(cfg, key)
    if info: print("server self-report:", json.dumps(info, ensure_ascii=False)[:1500])
    (RUNS / name).mkdir(parents=True, exist_ok=True)
    write_json(RUNS / name / "probe.json", dict(utc=now(), model_config=name, revision=cfg.get("revision"), runtime=cfg.get("runtime"), coin=[c[0] for c in coin], coin_as_returned=raw,
               max_abs_difference=spread, seconds=[c[3] for c in coin], card=dict(zip(suits, card[0])), first_response=obj, server_info=info))

def repeat_check(name):
    """largest difference between the first two stored responses to the same request (determinism check for local models)"""
    worst, n = 0.0, 0
    for x, y in Store(name).db.execute("SELECT a.probs, b.probs FROM responses a JOIN responses b ON a.request_id = b.request_id WHERE a.rep = 0 AND b.rep = 1"):
        worst = max(worst, max(abs(u - v) for u, v in zip(json.loads(x), json.loads(y)))); n += 1
    return dict(requests_with_two_responses=n, max_abs_difference=worst)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["probe", "run", "status", "keycheck"]); ap.add_argument("model")
    ap.add_argument("--condition"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    if a.cmd == "probe": probe(a.model)
    elif a.cmd == "keycheck": print(json.dumps(key_report(read_json(HERE / "models.json")[a.model]), ensure_ascii=False, indent=1))
    elif a.cmd == "run": run(a.model, a.condition, a.limit)
    else:
        s = Store(a.model); cfg = read_json(HERE / "models.json")[a.model]; _, jobs = planned(cfg)
        print(dict(planned=len(jobs), stored=s.n_responses(), attempts=s.n_attempts(), repeat_check=repeat_check(a.model)))
