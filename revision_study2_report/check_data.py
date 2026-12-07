"""Check that the survey files in use are the ones the Study 2 design was drawn from.
  python3 check_data.py
Compares the sha256 of each wave's responses.csv with the value recorded in ../revision_study2/design/frame.json
before any model request. A re-exported or updated file changes the row order and therefore the seeded split."""
import json, sys
from pathlib import Path
S2 = Path(__file__).resolve().parent.parent / "revision_study2"; sys.path.insert(0, str(S2))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)
want = json.loads((S2 / "design" / "frame.json").read_text(encoding="utf-8"))["raw_sha256"]; bad = 0
print("survey files read from:", _s2c.DATA)
for w, h in sorted(want.items()):
    p = _s2c.DATA / f"American_Trends_Panel_{w}" / "responses.csv"
    state = "missing" if not p.exists() else ("ok" if _s2c.sha_file(p) == h else "DIFFERENT FILE")
    bad += state != "ok"; print(f"  {w}: {state}")
sys.exit(1 if bad else 0)
