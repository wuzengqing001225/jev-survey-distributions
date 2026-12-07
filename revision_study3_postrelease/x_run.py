"""Runner for work done after the Study 2 freeze. The frozen Study 2 folder is imported, never modified.
  python3 x_run.py s3 probe|run|status <model>      Study 3 (Wave 203) requests, stored in ./runs
  python3 x_run.py s2 probe|run|status <model>      the frozen Study 2 requests for an ADDITIONAL probability source,
                                                    stored in ../revision_study2/runs/<model>; analyze with s2_analyze.py
  python3 x_run.py s2 keycheck <model>
Models: the frozen ../revision_study2/models.json plus ./models_extra.json (sources added after the freeze).
Adds two backends for chat models:
  `openai_chat`    read through the log probabilities of the first output token (needs a model that returns them);
  `openai_verbal`  the model is asked to state the percentage of people choosing each option and replies in JSON;
  `anthropic_verbal`  the same request and reply format through the Anthropic Messages API;
  `mlx_logprob`    an open-weight language model run locally with mlx-lm (no server): next-token probabilities of the
                   option letters over the whole vocabulary, for the completion prompt of the frozen Study 2 code.
                   Run with a Python that has mlx-lm, e.g. ~/models/openjev/mlx/bin/python x_run.py s2 probe llama-logprob"""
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
    """option percentages from a reply; tolerant of code fences, percent signs, quoted numbers and keys such as "(A)" or "A)"."""
    want = list(s2_run.LETTERS[:n]); text = text or ""
    def clean(d):
        out = {}
        for k, v in d.items():
            k2 = re.sub(r"[^A-Za-z]", "", str(k)).upper()
            if isinstance(v, str): v = v.replace("%", "").strip()
            try: out[k2[:1] if len(k2) == 1 else k2] = float(v)
            except (TypeError, ValueError): return None
        return [out[x] for x in want] if all(x in out for x in want) else None
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try: d = json.loads(m.group(0))
        except ValueError: continue
        v = clean(d) if isinstance(d, dict) else None
        if v is not None and all(x == x and x >= 0 for x in v) and sum(v) > 0: return v
    found = {}                                                            # fallback: lines such as  A: 12%  or  (B) 30
    for k, x in re.findall(r"(?m)^[\s\"'(*-]*([A-E])[\"')*.]*\s*[:=\-]\s*\"?(\d+(?:\.\d+)?)", text): found.setdefault(k, float(x))
    v = [found[x] for x in want] if all(x in found for x in want) else None
    return v if v and sum(v) > 0 else None

def is_abstention(msg, n):
    """the model declined to give numbers: an explicit refusal, or a JSON object for the options with no number in it"""
    if msg.get("refusal"): return True
    if (msg.get("content") or "").strip() and not re.search(r"\d", msg.get("content")): return True          # a reply in words only, with no number
    for m in re.finditer(r"\{[^{}]*\}", msg.get("content") or "", re.S):
        try: d = json.loads(m.group(0))
        except ValueError: continue
        if isinstance(d, dict) and d and all(not isinstance(v, (int, float)) or isinstance(v, bool) for v in d.values()) and not any(re.search(r"\d", str(v)) for v in d.values()): return True
    return False

def ask_openai_verbal(cfg, payload, options, key):
    if not key: raise ValueError("no API key found (key_env / key_file in models_extra.json)")
    prompt, shown = verbal_prompt(payload); body = dict(model=cfg["model"], messages=[dict(role="user", content=prompt)]); field = cfg.get("max_tokens_field", "max_completion_tokens")
    body[field] = int(cfg.get("max_output_tokens", 4000))
    if cfg.get("temperature") is not None: body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra_body") or {}); obj, v, tries, why, declined = None, None, 0, "", 0
    for tries in range(1, int(cfg.get("parse_retries", 3)) + 2):
        obj = chat_call(cfg, body, key); ch = (obj.get("choices") or [{}])[0]; msg = ch.get("message") or {}; v = parse_percentages(msg.get("content"), len(shown))
        if v is not None: break
        declined += is_abstention(msg, len(shown))
        why = f"finish={ch.get('finish_reason')}, refusal={msg.get('refusal')!r}, content={(msg.get('content') or '')[:70]!r}"
        if ch.get("finish_reason") == "length": body[field] = min(2 * body[field], 32000)          # the limit also covers reasoning tokens
    if v is None:
        try: write_json(HERE / "last_invalid_response.json", dict(prompt=prompt, response=obj))
        except Exception: pass
        if declined == tries:                       # every try declined: stored as an abstention (NaN), reported as such, never imputed
            return [float("nan")] * len(options), obj, dict(model_reported=obj.get("model"), abstained=True, attempts=tries)
        raise ValueError("unusable reply after %d tries (%s)" % (tries, why))
    s = sum(v); raw = dict(zip(shown, v)); u = obj.get("usage") or {}
    return [raw[o] / s for o in options], obj, dict(model_reported=obj.get("model"), stated_sum=s, attempts=tries, completion_tokens=u.get("completion_tokens"), prompt_tokens=u.get("prompt_tokens"))

def ask_anthropic_verbal(cfg, payload, options, key):
    """same prompt, parser and abstention rule as `openai_verbal`; only the transport differs"""
    if not key: raise ValueError("no API key found (key_env / key_file in models_extra.json)")
    prompt, shown = verbal_prompt(payload); body = dict(model=cfg["model"], max_tokens=int(cfg.get("max_output_tokens", 400)), messages=[dict(role="user", content=prompt)])
    if cfg.get("temperature") is not None: body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra_body") or {}); obj, v, tries, why, declined = None, None, 0, "", 0
    for tries in range(1, int(cfg.get("parse_retries", 3)) + 2):
        req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/v1/messages", data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": cfg.get("anthropic_version", "2023-06-01")})
        try:
            with urllib.request.urlopen(req, timeout=cfg.get("timeout_seconds", 180)) as r: obj = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 422): raise ValueError(f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:600].replace(key, "[REDACTED]"))
            raise
        text = "".join(b.get("text", "") for b in obj.get("content") or [] if b.get("type") == "text"); stop = obj.get("stop_reason"); v = parse_percentages(text, len(shown))
        if v is not None: break
        declined += stop == "refusal" or is_abstention(dict(content=text), len(shown))
        why = f"stop={stop}, content={text[:70]!r}"
        if stop == "max_tokens": body["max_tokens"] = min(2 * body["max_tokens"], 16000)
    if v is None:
        try: write_json(HERE / "last_invalid_response.json", dict(prompt=prompt, response=obj))
        except Exception: pass
        if declined == tries: return [float("nan")] * len(options), obj, dict(model_reported=obj.get("model"), abstained=True, attempts=tries)
        raise ValueError("unusable reply after %d tries (%s)" % (tries, why))
    s = sum(v); raw = dict(zip(shown, v)); u = obj.get("usage") or {}
    return [raw[o] / s for o in options], obj, dict(model_reported=obj.get("model"), stated_sum=s, attempts=tries, completion_tokens=u.get("output_tokens"), prompt_tokens=u.get("input_tokens"))

_MLX = {}
def ask_mlx_logprob(cfg, payload, options, key):
    """exact next-token probabilities of the option letters (no top-k limit), normalized over the listed options"""
    st = _MLX.get(cfg["model"])
    if st is None:
        from mlx_lm import load
        import mlx.core as mx
        model, tok = load(cfg["model"]); hf = getattr(tok, "_tokenizer", tok); size = len(hf)
        texts = hf.batch_decode([[i] for i in range(size)]); by = {}
        for i, t in enumerate(texts):
            t = t.strip().rstrip(")").strip()
            if len(t) == 1 and t in s2_run.LETTERS: by.setdefault(t, []).append(i)
        st = _MLX[cfg["model"]] = (model, hf, mx, by)
    model, hf, mx, by = st; prompt, shown = s2_run.logprob_prompt(payload); ids = hf.encode(prompt)
    logits = model(mx.array([ids]))[0, -1, :]; p = np.array(mx.softmax(logits.astype(mx.float32), axis=-1), dtype=np.float64)
    mass = [float(p[by.get(s2_run.LETTERS[i], [])].sum()) for i in range(len(shown))]; tot = sum(mass)
    if not tot > 0: raise ValueError("no probability on any option letter")
    raw = dict(zip(shown, mass)); best = int(np.argmax(p))
    return [raw[o] / tot for o in options], dict(model=cfg["model"], option_letter_probabilities=mass, top_token=hf.decode([best]), top_token_probability=float(p[best])), dict(model_reported=cfg["model"], option_letter_mass=tot, prompt_tokens=len(ids))

def setup(study):
    base = read_json(S2 / "models.json"); extra = read_json(HERE / "models_extra.json") if (HERE / "models_extra.json").exists() else {}
    clash = [k for k in extra if k in base and not k.startswith("_")]
    if clash: raise SystemExit(f"models_extra.json must not redefine frozen entries: {clash}")
    merged = dict(base); merged.update({k: v for k, v in extra.items() if not k.startswith("_")})
    (HERE / "_merged").mkdir(exist_ok=True); write_json(HERE / "_merged" / "models.json", merged)
    s2_run.HERE = HERE / "_merged"; s2_run.ASK["openai_chat"] = ask_openai_chat; s2_run.ASK["openai_verbal"] = ask_openai_verbal; s2_run.ASK["anthropic_verbal"] = ask_anthropic_verbal; s2_run.ASK["mlx_logprob"] = ask_mlx_logprob
    if study == "s3": s2_run.DESIGN = HERE / "design"; s2_run.RUNS = HERE / "runs"
    return merged

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("study", choices=["s2", "s3"]); ap.add_argument("cmd", choices=["probe", "run", "status", "keycheck"]); ap.add_argument("model")
    ap.add_argument("--condition"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--attempt-margin", type=float, help="raise the cap on attempts (default 1.05 of the planned calls) for a post hoc source; record the reason in CHANGES_AFTER_FREEZE.md")
    a = ap.parse_args(); models = setup(a.study)
    if a.attempt_margin:
        if a.model in read_json(S2 / "models.json"): raise SystemExit("the attempt cap of a pre-specified model is not changed")
        s2_run.ATTEMPT_MARGIN = a.attempt_margin
    if a.model not in models: raise SystemExit(f"unknown model '{a.model}'; known: {sorted(k for k in models if not k.startswith('_'))}")
    if a.cmd == "probe": s2_run.probe(a.model)
    elif a.cmd == "keycheck": print(json.dumps(s2_run.key_report(models[a.model]), ensure_ascii=False, indent=1))
    elif a.cmd == "run": s2_run.run(a.model, a.condition, a.limit)
    else:
        st = s2_run.Store(a.model); _, jobs = s2_run.planned(models[a.model]); ok = lambda v: all(x == x for x in v)
        rows = [json.loads(x) for (x,) in st.db.execute("SELECT probs FROM responses")]; d = []
        for x, y in st.db.execute("SELECT a.probs, b.probs FROM responses a JOIN responses b ON a.request_id = b.request_id WHERE a.rep = 0 AND b.rep = 1"):
            x, y = json.loads(x), json.loads(y)
            if ok(x) and ok(y): d.append(max(abs(u - v) for u, v in zip(x, y)))
        print(dict(planned=len(jobs), stored=len(rows), attempts=st.n_attempts(), abstained=sum(not ok(v) for v in rows),
                   repeated_requests=len(d), repeat_difference_median=float(np.median(d)) if d else None, repeat_difference_max=float(max(d)) if d else None))
