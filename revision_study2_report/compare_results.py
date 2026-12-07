"""After rerunning the analysis in a clone, compare every regenerated JSON result with the committed version.
  python3 revision_study2_report/compare_results.py        (run from the repository root)
Prints, for each file git reports as modified, the largest absolute difference between corresponding numbers and
whether anything other than a number differs."""
import json, math, subprocess, sys
def walk(a, b, out):
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        for k in a: walk(a[k], b[k], out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b): walk(x, y, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not (a == b or (math.isnan(a) and math.isnan(b))): out["n"] += 1; out["max"] = max(out["max"], abs(a - b))
    elif a != b: out["other"] += 1
files = [l[3:] for l in subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout.splitlines() if l.startswith(" M")]
worst = 0.0; other = 0
for f in files:
    if not f.endswith(".json"): print(f, ": not a JSON result file"); other += 1; continue
    old = json.loads(subprocess.run(["git", "show", "HEAD:" + f], capture_output=True, text=True).stdout); new = json.load(open(f))
    o = dict(n=0, max=0.0, other=0); walk(old, new, o); worst = max(worst, o["max"]); other += o["other"]
    print(f"{f}: {o['n']} numbers differ, largest difference {o['max']:.3g}, non-numeric differences {o['other']}")
print(f"{len(files)} modified files; largest numeric difference {worst:.3g}; non-numeric differences {other}")
sys.exit(1 if other or worst > 1e-9 else 0)
