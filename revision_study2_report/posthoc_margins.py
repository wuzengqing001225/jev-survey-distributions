"""Post hoc (not in PROTOCOL.md): what is the model's association worth when BOTH human margins are known?
This is the data-fusion setting: two surveys give the margins of A and B, and only the association is missing.
 - independence: r(a) h(b), the conventional conditional-independence completion;
 - raked model: the model's own joint u(a)q(b|a), or r(a)q(b|a), adjusted by iterative proportional fitting to the
   reference margins of A and B (this keeps the model's odds ratios and removes its level error);
 - oracle: the full-cohort human table raked to the same margins (association known exactly).
Margins come from the reference half; all tables are scored against the evaluation half. Writes posthoc_margins.json."""
import json, sys
from pathlib import Path
import numpy as np
S2 = Path(__file__).resolve().parent.parent / "revision_study2"; sys.path.insert(0, str(S2))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)          # the frozen s2_common.py expects ../../Data/opinionqa/human_resp; this only redirects where the public CSVs are read from
import s2_analyze as A
from s2_common import DESIGN, read_json, write_json, tv
EXTRA = [a for a in sys.argv[1:] if not a.startswith("-")]          # sources added after the freeze: results go to a separate file
MODELS = EXTRA or ["jev", "kev-27b", "openjev-27b"]
class _N(dict):
    def __missing__(self, m): return 1 if m in ("kev-27b", "openjev-27b") else 3      # local deterministic models have one response
NREP = _N()
sample = read_json(DESIGN / "sample.json"); units = [u for u in sample["units"] if u["id"][0] in "BM"]; H = {u["id"]: A.Human(u) for u in units}
def rake(T, ra, rb, it=200):
    T = np.clip(np.asarray(T, float), 1e-9, None).copy()
    for _ in range(it):
        T *= (ra / T.sum(1))[:, None]; T *= (rb / T.sum(0))[None, :]
    return T
l2 = lambda p, q: float(((p - q) ** 2).sum()); med = lambda x: float(np.median(x)); out = dict(note=__doc__)
def boot_share(flags, by, rng, B=2000):
    ids = sorted(set(by)); idx = {k: [i for i, b in enumerate(by) if b == k] for k in ids}; f = np.array(flags, float); s = []
    for _ in range(B):
        pick = rng.choice(len(ids), len(ids)); s.append(np.mean(np.concatenate([f[idx[ids[j]]] for j in pick])))
    return [float(np.quantile(s, .025)), float(np.quantile(s, .975))]
rng = np.random.default_rng(20261211)
for m in MODELS:
    probs = A.load_probs(m); rows = []
    for u in units:
        pr = A.getter(probs, u, "masked", nrep=NREP[m]); a, b = u["items"]; h = H[u["id"]]; kA, kB = h.k
        cBA = np.stack([pr(f"c|{b}|{a}={v}") for v in range(kA)]); cAB = np.stack([pr(f"c|{a}|{b}={v}") for v in range(kB)])
        for cond, ref, ev, full in ((cBA, h.ref, h.ev, h.full), (cAB, h.ref.T, h.ev.T, h.full.T)):
            ra, rb = ref.sum(1), ref.sum(0); ind = np.outer(ra, rb); mod = rake(ra[:, None] * cond, ra, rb); orc = rake(full, ra, rb)
            rows.append(dict(unit=u["id"], kind=u["id"][0], tv_ind=tv(ind, ev), tv_mod=tv(mod, ev), tv_orc=tv(orc, ev), l2_ind=l2(ind, ev), l2_mod=l2(mod, ev), tv_raw=tv(ra[:, None] * cond, ev)))
    def pack(R):
        f = lambda k: np.array([r[k] for r in R]); beats = f("l2_mod") < f("l2_ind")
        closed = (f("tv_ind") - f("tv_mod")) / np.clip(f("tv_ind") - f("tv_orc"), 1e-9, None)
        return dict(n_directions=len(R), tv_unadjusted_conditional=med(f("tv_raw")), tv_independence=med(f("tv_ind")), tv_raked_model=med(f("tv_mod")), tv_oracle_association=med(f("tv_orc")),
                    share_raked_model_beats_independence=float(beats.mean()), share_ci95=boot_share(beats, [r["unit"] for r in R], rng),
                    median_tv_gain_over_independence=med(f("tv_ind") - f("tv_mod")), share_raked_model_worse_by_more_than_1pt_tv=float(np.mean(f("tv_mod") - f("tv_ind") > .01)), share_better_by_more_than_1pt_tv=float(np.mean(f("tv_ind") - f("tv_mod") > .01)))
    out[m] = dict(all_pairs=pack(rows), binary_pairs=pack([r for r in rows if r["kind"] == "B"]), multicategory_pairs=pack([r for r in rows if r["kind"] == "M"]))
    # binary pairs with a detectable human association
    det = {k for k, v in read_json(S2 / "results" / m / "units.json").items() if k[0] == "B" and not (v["logor_human_ci"][0] <= 0 <= v["logor_human_ci"][1])}
    out[m]["binary_pairs_detectable_association"] = pack([r for r in rows if r["unit"] in det]); out[m]["binary_pairs_no_detectable_association"] = pack([r for r in rows if r["kind"] == "B" and r["unit"] not in det])
write_json(Path(__file__).resolve().parent / ("posthoc_margins_extra_" + "_".join(EXTRA) + ".json" if EXTRA else "posthoc_margins.json"), out)
r = lambda o: round(o, 3) if isinstance(o, float) else ({k: r(v) for k, v in o.items()} if isinstance(o, dict) else ([r(x) for x in o] if isinstance(o, list) else o))
for m in MODELS:
    print("==", m)
    for k, v in out[m].items(): print("  ", k, json.dumps(r(v)))
