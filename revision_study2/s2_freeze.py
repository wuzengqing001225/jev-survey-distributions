"""Record the hashes of the design files. Run once, after the protocol and design are committed publicly and
before the first study call. s2_run.py refuses to collect when the files no longer match."""
import datetime as dt, sys
from s2_common import *
files = ["sample.json", "requests.json", "schedule.json", "frame.json", "excluded_items.json", "field_periods.json"]
if (DESIGN / "FROZEN.json").exists() and "--force" not in sys.argv: raise SystemExit("Already frozen.")
if read_json(DESIGN / "requests.json")["unverified_dates"]: raise SystemExit("requests.json was built with unverified field periods; verify them and rebuild first.")
commit = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--commit=")), None)
if not commit: raise SystemExit("Pass --commit=<public commit hash or URL of the protocol>.")
code = {p.name: sha_file(p) for p in sorted(HERE.glob("s2_*.py"))}
write_json(DESIGN / "FROZEN.json", dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), public_commit=commit,
           sha256={k.split(".")[0]: sha_file(DESIGN / k) for k in files[:3]}, all_design_sha256={k: sha_file(DESIGN / k) for k in files},
           code_sha256=code, protocol_sha256=sha_file(HERE / "PROTOCOL.md"), models_sha256=sha_file(HERE / "models.json")))
print("Frozen.")
