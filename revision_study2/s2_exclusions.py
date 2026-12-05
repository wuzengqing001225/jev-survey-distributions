"""Rebuild design/excluded_items.json: every survey item whose identifier appears in a file of this project that
predates Study 2 (earlier requests, analyses, releases). Run once, before s2_frame.py."""
import os, re
from s2_common import *

ROOTS = ["Data/experiments", "work", "发布", "论文/IEEE_Access/reproducibility"]
SKIP_DIRS = {"revision_study2"}                      # this study's own files must not feed its exclusion list
SKIP_EXT = (".zip", ".gz", ".png", ".pdf", ".pyc")

if __name__ == "__main__":
    keys = {k for w in waves() for k in catalog(w)}
    pat = re.compile(rb"[A-Za-z0-9_]+_W\d{2,3}"); seen = set(); n = 0; unreadable = []
    for root in ROOTS:
        for dp, dn, fn in os.walk(ROOT / root):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                p = Path(dp) / f
                if p.is_symlink(): continue                      # regular files only, so the list is the same on every machine
                try:
                    if f.endswith(SKIP_EXT) or p.stat().st_size > 80_000_000: continue
                    blob = p.read_bytes()
                except OSError:
                    unreadable.append(str(p.relative_to(ROOT))); continue
                n += 1
                seen.update(m.decode() for m in set(pat.findall(blob)) if m.decode() in keys)
    write_json(DESIGN / "excluded_items.json", dict(
        rule="Item identifier appears in any regular file under " + ", ".join(ROOTS) + " (excluding work/revision_study2), i.e. in an earlier request, analysis or release of this project.",
        items=sorted(seen)))
    print(len(seen), "excluded items from", n, "files;", len(unreadable), "unreadable:", unreadable)
