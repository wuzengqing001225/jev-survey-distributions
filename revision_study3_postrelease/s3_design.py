"""Study 3 design: post-release check on Pew ATP Wave 203. No model call is made here.
  python3 s3_design.py            -> design/sample.json, design/requests.json, design/schedule.json
  python3 s3_design.py --freeze=<public commit>   -> design/FROZEN.json (after the design is committed publicly)
Request texts and request construction are imported unchanged from the frozen Study 2 code."""
import datetime as dt, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"; sys.path.insert(0, str(S2))
import s2_requests as R
from s2_common import read_json, write_json, sha_file
DESIGN = HERE / "design"; SEED = 20261212; PERIOD = "November 2026"; REPEATS = 3
FILES = ["sample.json", "requests.json", "schedule.json"]

def build():
    src = read_json(HERE / "items_w203.json"); items = {i["id"]: i for i in src["items"]}; rng = random.Random(SEED); units = []
    for base in ("all", "form1", "form2"):                       # a pair shares respondents: both asked of everyone, or both on the same form
        ids = sorted(i for i in items if items[i]["base"] == base); rng.shuffle(ids)
        while len(ids) >= 2:
            a, b = ids.pop(), ids.pop(); units.append(dict(id=f"P{len(units) + 1:02d}", wave="W203", base=base, items=[a, b]))
        for a in ids: units.append(dict(id=f"S{len(units) + 1:02d}", wave="W203", base=base, items=[a]))      # leftover item: margin only
    for u in units: u["catalog"] = {i: dict(question=items[i]["question"], options=items[i]["options"]) for i in u["items"]}
    sample = dict(seed=SEED, source=src["source"], items_sha256=sha_file(HERE / "items_w203.json"), units=units)
    reqs = []
    for u in units:
        for key, target, given in R.specs(u):
            reqs.append(dict(id=f"{u['id']}|masked|{key}", unit=u["id"], condition="primary", variant="masked", key=key, target=target, given=[[i, v] for i, v in given],
                             options=u["catalog"][target]["options"], repeats=REPEATS, payload=R.payload(u, target, given, "masked", PERIOD)))
    jobs = [[r["id"], k] for r in reqs for k in range(REPEATS)]; random.Random(SEED + 1).shuffle(jobs)
    DESIGN.mkdir(exist_ok=True); write_json(DESIGN / "sample.json", sample); write_json(DESIGN / "requests.json", dict(sample_sha256=sha_file(DESIGN / "sample.json"), unverified_dates=[], requests=reqs))
    write_json(DESIGN / "schedule.json", dict(seed=SEED + 1, jobs=jobs))
    print(f"{len(units)} units ({sum(len(u['items']) == 2 for u in units)} pairs), {len(reqs)} requests, {len(jobs)} calls for a hosted model; {len(reqs) + min(30, len(reqs))} for a deterministic one")
    for u in units: print(" ", u["id"], u["base"], u["items"])

if __name__ == "__main__":
    commit = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--freeze=")), None)
    if commit is None:
        if (DESIGN / "FROZEN.json").exists(): raise SystemExit("Design is frozen; not rebuilding.")
        build()
    else:
        if (DESIGN / "FROZEN.json").exists(): raise SystemExit("Already frozen.")
        code = {p.name: sha_file(p) for p in sorted(HERE.glob("*.py"))}
        write_json(DESIGN / "FROZEN.json", dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), public_commit=commit, sha256={f.split(".")[0]: sha_file(DESIGN / f) for f in FILES},
                   items_sha256=sha_file(HERE / "items_w203.json"), protocol_sha256=sha_file(HERE / "PROTOCOL_S3.md"), code_sha256=code, study2_request_code_sha256=sha_file(S2 / "s2_requests.py")))
        print("Frozen.")
