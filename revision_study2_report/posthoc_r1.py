"""Post hoc analyses added in revision (not in PROTOCOL.md; label as post hoc):
(i) split-half noise floor: TV and log-odds-ratio difference between the two human halves;
(ii) ONE-parameter recalibration of the conditional probabilities fitted on the reference half
     (association scale lambda only, level unchanged), per task and as one global lambda per model;
     and the other one-parameter choice (level shift delta only).
Writes posthoc_r1.json."""
import json, sys
from pathlib import Path
import numpy as np
S2 = Path(__file__).resolve().parent.parent / "revision_study2"; sys.path.insert(0, str(S2))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)          # the frozen s2_common.py expects ../../Data/opinionqa/human_resp; this only redirects where the public CSVs are read from
import s2_analyze as A
from s2_common import DESIGN, read_json, write_json, tv, logit, expit, log_or
EXTRA = [a for a in sys.argv[1:] if not a.startswith("-")]          # sources added after the freeze: results go to a separate file
MODELS = EXTRA or ["jev", "kev-27b", "openjev-27b"]
class _N(dict):
    def __missing__(self, m): return 1 if m in ("kev-27b", "openjev-27b") else 3      # local deterministic models have one response
NREP = _N()
sample = read_json(DESIGN / "sample.json"); units = [u for u in sample["units"]]; H = {u["id"]: A.Human(u) for u in units}
L = np.round(np.arange(0, 3.0001, 0.05), 2); D = np.round(np.arange(-2, 2.0001, 0.05), 2)
med = lambda x: float(np.median(x)); out = dict(note=__doc__)

# (i) split-half floor on pairs (same tables the model is scored on) and triples
sh_tv, sh_or, sh_tv_m, sh_tv_t = [], [], [], []
for u in units:
    h = H[u["id"]]; d = tv(h.ref, h.ev)
    if u["id"][0] == "B": sh_tv.append(d); sh_or.append(abs(log_or(h.ref) - log_or(h.ev)))
    elif u["id"][0] == "M": sh_tv_m.append(d)
    else: sh_tv_t.append(d)
out["split_half"] = dict(binary_pairs=dict(n=len(sh_tv), tv_median=med(sh_tv), tv_q95=float(np.quantile(sh_tv, .95)), abs_logor_difference_median=med(sh_or), abs_logor_difference_q95=float(np.quantile(sh_or, .95))),
                         all_pairs_tv_median=med(sh_tv + sh_tv_m), multicategory_pairs_tv_median=med(sh_tv_m), triples_tv_median=med(sh_tv_t))

def directions(m):
    probs = A.load_probs(m)
    for u in units:
        if u["id"][0] != "B": continue
        pr = A.getter(probs, u, "masked", nrep=NREP[m]); a, b = u["items"]; h = H[u["id"]]
        cBA = np.stack([pr(f"c|{b}|{a}={v}") for v in range(2)]); cAB = np.stack([pr(f"c|{a}|{b}={v}") for v in range(2)])
        yield u["id"], cBA[:, 0], h.ref, h.ev
        yield u["id"], cAB[:, 0], h.ref.T, h.ev.T
def table(r, q): return r[:, None] * np.stack([q, 1 - q], -1)
def fit(q0, ref, grid, mode):
    r = ref.sum(1); z = logit(q0); c = float((r * z).sum())
    q = expit(c + grid[:, None] * (z[None, :] - c)) if mode == "lambda" else expit(z[None, :] + grid[:, None])
    loss = ((r[None, :, None] * np.stack([q, 1 - q], -1) - ref[None]) ** 2).sum((1, 2)); i = int(np.argmin(loss)); return float(grid[i]), q[i], loss
for m in MODELS:
    rows = list(directions(m)); raw, lam_tv, del_tv, lams, dels, losses = [], [], [], [], [], []
    for _, q0, ref, ev in rows:
        r = ref.sum(1); raw.append(tv(table(r, q0), ev))
        l, ql, loss = fit(q0, ref, L, "lambda"); lams.append(l); lam_tv.append(tv(table(r, ql), ev)); losses.append(loss)
        d, qd, _ = fit(q0, ref, D, "delta"); dels.append(d); del_tv.append(tv(table(r, qd), ev))
    tot = np.sum(losses, 0); g = float(L[int(np.argmin(tot))]); glob = []
    for _, q0, ref, ev in rows:
        r = ref.sum(1); z = logit(q0); c = float((r * z).sum()); glob.append(tv(table(r, expit(c + g * (z - c))), ev))
    raw, lam_tv, del_tv, glob = map(np.array, (raw, lam_tv, del_tv, glob))
    out[m] = dict(n_directions=len(rows), tv_unrecalibrated_median=med(raw),
                  scale_only_per_task=dict(tv_median=med(lam_tv), lambda_median=med(lams), share_lambda_below_1=float(np.mean(np.array(lams) < 1)), share_tv_reduced_by_half=float(np.mean(lam_tv < .5 * raw)), median_share_of_error_removed=med(1 - lam_tv / raw)),
                  scale_only_one_global_lambda=dict(lambda_global=g, tv_median=med(glob), share_of_directions_improved=float(np.mean(glob < raw))),
                  level_only_per_task=dict(tv_median=med(del_tv), abs_delta_median=med(np.abs(dels)), median_share_of_error_removed=med(1 - del_tv / raw)))
write_json(Path(__file__).resolve().parent / ("posthoc_r1_extra_" + "_".join(EXTRA) + ".json" if EXTRA else "posthoc_r1.json"), out)
r = lambda o: round(o, 3) if isinstance(o, float) else ({k: r(v) for k, v in o.items()} if isinstance(o, dict) else o)
for k, v in out.items():
    if k != "note": print(k, json.dumps(r(v)))
