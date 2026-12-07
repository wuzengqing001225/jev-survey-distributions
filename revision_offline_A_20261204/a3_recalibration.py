"""A3: one-parameter recalibration of Jev conditionals, fitted on linked reference data, scored on the evaluation half.
S: logit interpolation between the control prediction (lam=0) and the conditional prediction (lam=1).
T: temperature scaling of the conditional predictions (lam=1 unchanged, lam=0 -> 50/50).
Fit target is the paper's primary score for that comparison, computed on reference data.
Small-n fits use n iid respondents from the weighted reference half."""
from common import *
GRID = np.round(np.arange(-1, 3.0001, 0.01), 2)
NFIT = [25, 50, 100, 200, 500]
RDRAW = 1000
rng = np.random.default_rng(20261206)
cases = build_cases()
w92_split = {}
out = {}
for c in cases:
    refmask = c["orig_ref"]
    if refmask is None:
        key = c["n_raw"]
        if key not in w92_split:
            m = np.zeros(key, bool); m[np.random.default_rng(929292).permutation(key)[: key // 2]] = True; w92_split[key] = m
        refmask = w92_split[key]
    Href, Hev, nr, ne = tables(c, refmask); pr = probs(c); r = anchor_of(c, Href)
    indiv = c["kind"] == "sex" or (c["kind"] == "pair" and c["sub"] == "w92")
    lh = np.log(odds(assoc_table(c, Hev)))
    res = dict(score="respondent-level binary Brier" if indiv else "joint Brier")
    def score(cnd, H):
        return indiv_brier(c, cnd, H) if indiv else brier(gen(c, cnd, r), H)
    ctrl = cond(c, pr, r, 0, "S"); trt = cond(c, pr, r, 1, "S")
    res["eval_loss_control"] = float(score(ctrl, Hev)); res["eval_loss_treatment"] = float(score(trt, Hev))
    res["eval_loss_full_reference_table"] = None if indiv else float(brier(Href, Hev))
    res["tv_control"] = float(tv(gen(c, ctrl, r), Hev)); res["tv_treatment"] = float(tv(gen(c, trt, r), Hev))
    store = {}
    draws = {n: rng.multinomial(n, Href, size=RDRAW) for n in NFIT}
    for variant in ("S", "T"):
        cnds = [cond(c, pr, r, l, variant) for l in GRID]
        tabs = np.stack([gen(c, x, r) for x in cnds])                       # (G, K)
        ev_loss = np.array([score(x, Hev) for x in cnds])
        ev_tv = tv(tabs, Hev[None]); ev_or = np.abs(np.log(odds(np.stack([assoc_table(c, t) for t in tabs]))) - lh)
        # loss is linear in the fit table: loss[g] = const[g] + coef[g] . H
        if indiv:
            per = np.stack([np.stack([1 + x**2 + (1 - x)**2 - 2 * x, 1 + x**2 + (1 - x)**2 - 2 * (1 - x)], -1).reshape(-1) for x in cnds])
            const = np.zeros(len(GRID)); coef = per
        else:
            const = 1 + (tabs**2).sum(1); coef = -2 * tabs
        def fit(H):  # H (..., K)
            return np.argmin(const + H @ coef.T, axis=-1)
        g = int(fit(Href))
        v = dict(lambda_full_reference=float(GRID[g]), eval_loss=float(ev_loss[g]), eval_tv=float(ev_tv[g]), eval_dlogor=float(ev_or[g]),
                 gain_vs_control=float(res["eval_loss_control"] - ev_loss[g]), gain_vs_treatment=float(res["eval_loss_treatment"] - ev_loss[g]),
                 oracle_lambda_on_eval=float(GRID[int(np.argmin(ev_loss))]), small_n={})
        for n in NFIT:
            cnt = draws[n]
            Hn = (cnt + 0.5) / (n + 0.5 * c["K"])
            gi = fit(Hn)
            store[(variant, n)] = ((const + Hn @ coef.T)[np.arange(RDRAW), gi], ev_tv[gi], ev_loss[gi])
            v["small_n"][n] = dict(lambda_mean=float(GRID[gi].mean()), lambda_sd=float(GRID[gi].std()), eval_tv_mean=float(ev_tv[gi].mean()),
                                   eval_loss_mean=float(ev_loss[gi].mean()), eval_dlogor_mean=float(ev_or[gi].mean()))
        res[variant] = v
    res["select_S_or_T_on_fit_sample"] = {}
    for n in NFIT:
        (fs, tvs_, ls_), (ft, tvt_, lt_) = store[("S", n)], store[("T", n)]
        pick_t = ft < fs
        res["select_S_or_T_on_fit_sample"][n] = dict(eval_tv_mean=float(np.where(pick_t, tvt_, tvs_).mean()),
            eval_loss_mean=float(np.where(pick_t, lt_, ls_).mean()), share_T=float(pick_t.mean()))
    out[c["name"]] = res
(OUT / "a3_recalibration.json").write_text(json.dumps(out, indent=1))
B = json.loads((OUT / "a2_baselines.json").read_text())
print("Primary-score losses on evaluation half; lambda fitted on full reference half; TV in %.")
print(f"{'case':14s} | loss ctrl   trt  | S: lam  loss  TV  | T: lam  loss  TV  | TV ctrl trt | recal(select)@25 50 100 200 500 | baseline@50 100 200 500")
for k, r in out.items():
    s, t = r["S"], r["T"]; b = B[k]["curve"]
    print(f"{k:14s} | {r['eval_loss_control']:.4f} {r['eval_loss_treatment']:.4f} | {s['lambda_full_reference']:5.2f} {s['eval_loss']:.4f} {100*s['eval_tv']:4.1f} | "
          f"{t['lambda_full_reference']:5.2f} {t['eval_loss']:.4f} {100*t['eval_tv']:4.1f} | {100*r['tv_control']:4.1f} {100*r['tv_treatment']:4.1f} | "
          + " ".join(f"{100*r['select_S_or_T_on_fit_sample'][n]['eval_tv_mean']:5.1f}" for n in NFIT) + " | "
          + " ".join(f"{100*b[str(n)]['tv_mean']:5.1f}" for n in (50, 100, 200, 500)))
