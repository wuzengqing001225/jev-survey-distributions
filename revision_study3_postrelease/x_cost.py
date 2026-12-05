"""Token use of the responses stored so far for one model, and a projection to the full schedule.
  python3 x_cost.py s2|s3 <model> [--in USD_per_million_input] [--out USD_per_million_output]
Prices are not known to this script; pass the current ones. Reasoning tokens are counted inside the output tokens."""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import x_run, s2_run
ap = argparse.ArgumentParser(); ap.add_argument("study", choices=["s2", "s3"]); ap.add_argument("model"); ap.add_argument("--in", dest="pin", type=float); ap.add_argument("--out", dest="pout", type=float); a = ap.parse_args()
models = x_run.setup(a.study); cfg = models[a.model]; st = s2_run.Store(a.model); n = tin = tout = treason = 0
for (blob,) in st.db.execute("SELECT response_json FROM responses"):
    u = (json.loads(blob) or {}).get("usage") or {}
    if not u: continue
    n += 1; tin += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0; tout += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
    treason += ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
if not n: raise SystemExit("no stored responses with token usage for " + a.model)
one = len(s2_run.planned(dict(cfg, deterministic=True))[1]); three = len(s2_run.planned(dict(cfg, deterministic=False))[1])
print(f"{a.model}: {n} stored responses; per response: input {tin / n:.0f} tokens, output {tout / n:.0f} tokens (of which reasoning {treason / n:.0f})")
for label, k in (("one response per request", one), ("three responses per request", three)):
    line = f"  {label}: {k} calls, about {tin / n * k / 1e6:.2f}M input and {tout / n * k / 1e6:.2f}M output tokens"
    if a.pin is not None and a.pout is not None: line += f" -> about ${(tin / n * k * a.pin + tout / n * k * a.pout) / 1e6:.2f}"
    print(line)
