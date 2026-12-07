"""A1 noise floor (human half vs human half) and A4 sensitivity of primary gains to the reference/evaluation split."""
from common import *
S = 2000
rng = np.random.default_rng(20261204)
cases = build_cases()
out = {}
masks = {}
for c in cases:
    key = (c["wave"], c["n_raw"])
    if key not in masks:
        m = np.zeros((S, c["n_raw"]), bool)
        for s in range(S):
            m[s, rng.permutation(c["n_raw"])[: c["n_raw"] // 2]] = True
        masks[key] = m
for c in cases:
    pr = probs(c); M = masks[(c["wave"], c["n_raw"])]
    rec = {k: [] for k in ("noise_tv", "noise_l2", "noise_dlogor", "tv_ctrl", "tv_trt", "l2_ctrl", "l2_trt", "gain", "dlogor_model")}
    for s in range(S):
        Href, Hev, _, _ = tables(c, M[s])
        r = anchor_of(c, Href)
        t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
        rec["noise_tv"].append(tv(Href, Hev)); rec["noise_l2"].append(((Href - Hev) ** 2).sum())
        lh = np.log(odds(assoc_table(c, Hev)))
        rec["noise_dlogor"].append(abs(np.log(odds(assoc_table(c, Href))) - lh))
        rec["dlogor_model"].append(abs(np.log(odds(assoc_table(c, t1))) - lh))
        rec["tv_ctrl"].append(tv(t0, Hev)); rec["tv_trt"].append(tv(t1, Hev))
        rec["l2_ctrl"].append(((t0 - Hev) ** 2).sum()); rec["l2_trt"].append(((t1 - Hev) ** 2).sum())
        rec["gain"].append(primary_gain(c, pr, Href, Hev))
    res = {}
    for k, v in rec.items():
        v = np.array(v)
        res[k] = dict(mean=float(v.mean()), sd=float(v.std()), q025=float(np.quantile(v, .025)), q50=float(np.median(v)),
                      q95=float(np.quantile(v, .95)), q975=float(np.quantile(v, .975)))
    g = np.array(rec["gain"]); res["gain"]["share_positive"] = float((g > 0).mean())
    # original split (or full sample for W92)
    Href, Hev, nr, ne = tables(c, c["orig_ref"])
    res["orig_gain"] = float(primary_gain(c, pr, Href, Hev)); res["n_ref"] = nr; res["n_ev"] = ne
    if Href is not None:
        r = anchor_of(c, Href)
        res["orig"] = dict(noise_tv=float(tv(Href, Hev)), tv_ctrl=float(tv(gen(c, cond(c, pr, r, 0), r), Hev)),
                           tv_trt=float(tv(gen(c, cond(c, pr, r, 1), r), Hev)),
                           noise_dlogor=float(abs(np.log(odds(assoc_table(c, Href))) - np.log(odds(assoc_table(c, Hev))))))
    out[c["name"]] = res
(OUT / "a1_a4_splits.json").write_text(json.dumps(out, indent=1))
print(f"{'case':14s} | A1 noise TV mean [q95] | model TV ctrl / trt (mean over splits) | noise |dlogOR| mean [q95] vs model | A4 gain orig, mean [2.5,97.5], P(>0)")
for k, r in out.items():
    print(f"{k:14s} | {100*r['noise_tv']['mean']:4.1f} [{100*r['noise_tv']['q95']:4.1f}] | {100*r['tv_ctrl']['mean']:5.1f} / {100*r['tv_trt']['mean']:5.1f} | "
          f"{r['noise_dlogor']['mean']:.2f} [{r['noise_dlogor']['q95']:.2f}] vs {r['dlogor_model']['mean']:.2f} | "
          f"{r['orig_gain']:+.4f}, {r['gain']['mean']:+.4f} [{r['gain']['q025']:+.4f},{r['gain']['q975']:+.4f}], {r['gain']['share_positive']:.3f}")
