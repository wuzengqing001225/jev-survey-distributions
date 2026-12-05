"""Runner for work done after the Study 2 freeze. The frozen Study 2 folder is imported, never modified.
  python3 x_run.py s3 probe|run|status <model>      Study 3 (Wave 203) requests, stored in ./runs
  python3 x_run.py s2 probe|run|status <model>      the frozen Study 2 requests for an ADDITIONAL probability source,
                                                    stored in ../revision_study2/runs/<model>; analyze with s2_analyze.py
  python3 x_run.py s2 keycheck <model>
Models: the frozen ../revision_study2/models.json plus ./models_extra.json (sources added after the freeze).
Adds two backends for chat models:
  `openai_chat`    read through the log probabilities of the first output token (needs a model that returns them);
  `openai_verbal`  the model is asked to state the percentage of people choosing each option and replies in JSON."""
import argparse, json, re, sys, time, urllib.error, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"; sys.path.insert(0, str(S2))
import s2_run
from s2_common import read_json, write_json
import numpy as np

def chat_prompt(payload):
    text, shown = s2_run.logprob_prompt(payload); tail = "\nAnswer: ("; assert text.endswith(tail)
    return text[: -len(tail)] + "\n\nReply with the letter of one option only, with no other text.", shown

def letter(tok, n):
    t = tok.strip().strip("()[]*.:\"' ").upper()
    return t if len(t) == 1 and t in s2_run.LETTERS[:n] else None

def ask_openai_chat(cfg, payload, options, key):
    if not key: raise ValueError("no API key found (key_env / key_file in models_extra.json)")
    prompt, shown = chat_prompt(payload); k = int(cfg.get("top_logprobs", 20))
    body = dict(model=cfg["model"], messages=[dict(role="user", content=prompt)], logprobs=True, top_logprobs=k)
    body[cfg.get("max_tokens_field", "max_completion_tokens")] = int(cfg.get("max_output_tokens", 1))
    if cfg.get("temperature") is not None: body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra_body") or {})
    req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")
    obj = None
    for attempt in range(int(cfg.get("null_logprob_retries", 3)) + 1):
        try:
            with urllib.request.urlopen(req, timeout=cfg.get("timeout_seconds", 90)) as r: obj = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 422):                      # configuration errors: show the server's explanation
                raise ValueError(f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:600].replace(key, "[REDACTED]"))
            raise
        lp = (obj.get("choices") or [{}])[0].get("logprobs") or {}
        if lp.get("content"): break                                      # the service sometimes returns no log probabilities; ask again
        time.sleep(1 + attempt)
    else: raise ValueError("the response carried no token log probabilities: " + json.dumps(obj)[:300])
    top = {t["token"]: t["logprob"] for t in lp["content"][0]["top_logprobs"]}; mass = {}
    for tok, v in top.items():
        t = letter(tok, len(shown))
        if t: mass[t] = mass.get(t, 0.0) + float(np.exp(v))
    missing = [s2_run.LETTERS[i] for i in range(len(shown)) if s2_run.LETTERS[i] not in mass]
    if len(missing) == len(shown): raise ValueError("no option letter among the top tokens: " + json.dumps(list(top)[:8]))
    # a letter outside the top-k cannot exceed the smallest listed mass, nor its share of the mass the list leaves unaccounted for
    rest = max(0.0, 1.0 - float(sum(np.exp(v) for v in top.values()))); floor = min(float(np.exp(min(top.values()))), rest / max(1, len(missing)))
    raw = {o: mass.get(s2_run.LETTERS[i], floor) for i, o in enumerate(shown)}; s = sum(raw.values())
    return [raw[o] / s for o in options], obj, dict(model_reported=obj.get("model"), system_fingerprint=obj.get("system_fingerprint"), option_letter_mass=float(sum(mass.values())), letters_outside_top_k=missing)

def verbal_prompt(payload):
    text, shown = s2_run.logprob_prompt(payload); tail = "\nAnswer: ("; assert text.endswith(tail)
    fmt = "{" + ", ".join(f'"{s2_run.LETTERS[i]}": <number>' for i in range(len(shown))) + "}"
    return (text[: -len(tail)] + "\n\nState the percentage of such people who gave each option. Reply with one JSON object and nothing else, "
            f"in the form {fmt}, where the numbers are percentages that sum to 100."), shown

def chat_call(cfg, body, key):
    req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=cfg.get("timeout_seconds", 180)) as r: return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403, 404, 422): raise ValueError(f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:600].replace(key, "[REDACTED]"))
        raise

def parse_percentages(text, n):
    m = re.search(r"\{[^{}]*\}", text or "", re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except ValueError: return None
    try: v = [float(d[s2_run.LETTERS[i]]) for i in range(n)]
    except (KeyError, TypeError, ValueError): return None
    return v if all(x == x and x >= 0 for x in v) and sum(v) > 0 else None

def ask_openai_verbal(cfg, payload, options, key):
    if not key: raise ValueError("no API key found (key_env / key_file in models_extra.json)")
    prompt, shown = verbal_prompt(payload); body = dict(model=cfg["model"], messages=[dict(role="user", content=prompt)])
    body[cfg.get("max_tokens_field", "max_completion_tokens")] = int(cfg.get("max_output_tokens", 4000))
    if cfg.get("temperature") is not None: body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra_body") or {}); obj, v, tries = None, None, 0
    for tries in range(1, int(cfg.get("parse_retries", 3)) + 2):
        obj = chat_call(cfg, body, key); msg = (obj.get("choices") or [{}])[0].get("message") or {}; v = parse_percentages(msg.get("content"), len(shown))
        if v is not None: break
    if v is None: raise ValueError("no usable JSON percentages in the reply: " + json.dumps(obj)[:300])
    s = sum(v); raw = dict(zip(shown, v)); u = obj.get("usage") or {}
    return [raw[o] / s for o in options], obj, dict(model_reported=obj.get("model"), stated_sum=s, attempts=tries, completion_tokens=u.get("completion_tokens"), prompt_tokens=u.get("prompt_tokens"))

def setup(study):
    base = read_json(S2 / "models.json"); extra = read_json(HERE / "models_extra.json") if (HERE / "models_extra.json").exists() else {}
    clash = [k for k in extra if k in base and not k.startswith("_")]
    if clash: raise SystemExit(f"models_extra.json must not redefine frozen entries: {clash}")
    merged = dict(base); merged.update({k: v for k, v in extra.items() if not k.startswith("_")})
    (HERE / "_merged").mkdir(exist_ok=True); write_json(HERE / "_merged" / "models.json", merged)
    s2_run.HERE = HERE / "_merged"; s2_run.ASK["openai_chat"] = ask_openai_chat; s2_run.ASK["openai_verbal"] = ask_openai_verbal
    if study == "s3": s2_run.DESIGN = HERE / "design"; s2_run.RUNS = HERE / "runs"
    return merged

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("study", choices=["s2", "s3"]); ap.add_argument("cmd", choices=["probe", "run", "status", "keycheck"]); ap.add_argument("model")
    ap.add_argument("--condition"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); models = setup(a.study)
    if a.model not in models: raise SystemExit(f"unknown model '{a.model}'; known: {sorted(k for k in models if not k.startswith('_'))}")
    if a.cmd == "probe": s2_run.probe(a.model)
    elif a.cmd == "keycheck": print(json.dumps(s2_run.key_report(models[a.model]), ensure_ascii=False, indent=1))
    elif a.cmd == "run": s2_run.run(a.model, a.condition, a.limit)
    else:
        st = s2_run.Store(a.model); _, jobs = s2_run.planned(models[a.model])
        print(dict(planned=len(jobs), stored=st.n_responses(), attempts=st.n_attempts(), repeat_check=s2_run.repeat_check(a.model)))
