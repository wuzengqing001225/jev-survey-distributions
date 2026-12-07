"""Study 2 analysis for a probability source added after the freeze that may decline some requests.
  python3 x_analyze.py <model>
Requests stored as abstentions (NaN) are removed; a task with any removed request is reported as missing and left out
(`allow_partial`). The frozen s2_analyze.py does the rest and writes ../revision_study2/results/<model>/."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "revision_study2"))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)          # the frozen s2_common.py expects ../../Data/opinionqa/human_resp; this only redirects where the public CSVs are read from
import numpy as np, s2_analyze as A
raw = A.load_probs
def load(model):
    p = raw(model); bad = [k for k, v in p.items() if not np.all(np.isfinite(v[:3]))]
    print(f"{model}: {len(bad)} of {len(p)} requests declined by the model and removed")
    return {k: v for k, v in p.items() if k not in bad}
A.load_probs = load
if __name__ == "__main__":
    s = A.analyze(sys.argv[1], allow_partial=True); print("tasks not analyzed:", len(s["units_missing"]), s["units_missing"][:20]); A.show(s)
