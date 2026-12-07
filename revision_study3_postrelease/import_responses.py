"""Rebuild the response stores from the exported files, so that every analysis can be rerun without calling a model.
  python3 import_responses.py [<folder with the exported files>]        default: ../revision_responses
Reads study2_<source>.jsonl.gz and study3_<source>.jsonl.gz, checks each file against MANIFEST.json (sha256 and count),
and writes ../revision_study2/runs/<source>/responses.sqlite3 and runs/<source>/responses.sqlite3 in the layout the
analysis code reads. The small run records under run_records/ are copied back next to the stores. An existing store
is never overwritten: delete it first if you want to rebuild it."""
import gzip, hashlib, json, shutil, sqlite3, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"
src = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else HERE.parent / "revision_responses"
man = json.loads((src / "MANIFEST.json").read_text(encoding="utf-8")); base = dict(study2=S2 / "runs", study3=HERE / "runs")
for name, rec in sorted(man.items()):
    f = src / name; blob = f.read_bytes()
    if hashlib.sha256(blob).hexdigest() != rec["sha256"]: raise SystemExit(f"{name}: sha256 does not match MANIFEST.json")
    rows = [json.loads(x) for x in gzip.decompress(blob).decode("utf-8").splitlines() if x]
    if len(rows) != rec["responses"]: raise SystemExit(f"{name}: {len(rows)} responses, MANIFEST.json says {rec['responses']}")
    d = base[rec["study"]] / rec["source"]; db = d / "responses.sqlite3"
    if db.exists(): print("kept existing", db); continue
    d.mkdir(parents=True, exist_ok=True); con = sqlite3.connect(db)
    con.execute("CREATE TABLE responses (request_id TEXT, rep INTEGER, payload_sha TEXT, probs TEXT, request_json TEXT, response_json TEXT, meta TEXT, ts TEXT, PRIMARY KEY (request_id, rep))")
    con.execute("CREATE TABLE attempts (n INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, rep INTEGER, status TEXT, ts TEXT)")
    dump = lambda o: json.dumps(o, ensure_ascii=False)
    con.executemany("INSERT INTO responses VALUES (?,?,?,?,?,?,?,?)", [(r["request_id"], r["rep"], r["payload_sha256"], dump(r["probabilities"]), dump(r["request"]), dump(r["response"]), dump(r["meta"]), r["utc"]) for r in rows])
    con.commit(); con.close(); print("wrote", db, len(rows))
rr = src / "run_records"
if rr.exists():
    for j in sorted(rr.glob("*/*/*.json")):
        t = base[j.parts[-3]] / j.parts[-2] / j.name
        if not t.exists(): t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(j, t)
