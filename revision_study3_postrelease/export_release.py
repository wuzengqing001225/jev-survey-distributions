"""Export the stored model responses to plain files for the public repository (the SQLite stores are not tracked).
  python3 export_release.py <output folder>
Writes one gzip JSON-lines file per study and source (request id, repeat, probabilities, request and raw response,
recorded revision, time), the small run records (probe.json, status.json, server_info.json) under run_records/, and
MANIFEST.json with counts and sha256. No credential is ever stored in the stores; the export also refuses to write a
file that contains the content of any key file named in the model configuration. import_responses.py is the inverse."""
import gzip, hashlib, json, sqlite3, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"
out = Path(sys.argv[1]).expanduser(); out.mkdir(parents=True, exist_ok=True); man = {}
cfgs = dict(json.loads((S2 / "models.json").read_text())); cfgs.update(json.loads((HERE / "models_extra.json").read_text()))
secrets = []
for c in cfgs.values():
    if isinstance(c, dict) and c.get("key_file"):
        p = Path(c["key_file"]).expanduser()
        if p.exists(): secrets += [x.strip() for x in p.read_text(errors="replace").split() if len(x.strip()) >= 16]
for study, base in (("study2", S2 / "runs"), ("study3", HERE / "runs")):
    for d in sorted(base.iterdir()):
        db = d / "responses.sqlite3"
        if not db.exists(): continue
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True); lines = []
        for rid, rep, sha, probs, req, resp, meta, ts in con.execute("SELECT request_id, rep, payload_sha, probs, request_json, response_json, meta, ts FROM responses ORDER BY request_id, rep"):
            lines.append(json.dumps(dict(request_id=rid, rep=rep, payload_sha256=sha, probabilities=json.loads(probs), request=json.loads(req), response=json.loads(resp), meta=json.loads(meta), utc=ts), ensure_ascii=False))
        blob = ("\n".join(lines) + "\n").encode("utf-8")
        if any(s.encode() in blob for s in secrets): raise SystemExit(f"refusing to export {d.name}: a credential string was found")
        f = out / f"{study}_{d.name}.jsonl.gz"
        with gzip.GzipFile(f, "wb", mtime=0) as g: g.write(blob)
        man[f.name] = dict(study=study, source=d.name, responses=len(lines), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), revision=(cfgs.get(d.name) or {}).get("revision"))
        print(f.name, len(lines))
    for d in sorted(base.iterdir()):                                      # run records: probe, status, server self-report
        for j in sorted(d.glob("*.json")):
            if j.name == "last_invalid_response.json": continue
            blob = j.read_bytes()
            if any(s.encode() in blob for s in secrets): raise SystemExit(f"refusing to export {j}: a credential string was found")
            t = out / "run_records" / study / d.name / j.name; t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(blob)
(out / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
