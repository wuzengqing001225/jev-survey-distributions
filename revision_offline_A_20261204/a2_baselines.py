"""A2: same-information baseline (uniform completion) and linked-sample baselines.
A linked-sample baseline draws n iid respondents from the weighted reference half, estimates the conditional
table given the anchor with Jeffreys smoothing (0.5 per cell), and combines it with the same anchor Jev received."""
from common import *
RDRAW = 4000
NS = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000]
rng = np.random.default_rng(20261205)
cases = build_cases()
w92_split = {}
def crossing(ns, vals, target):
    """smallest n (log-linear interpolation) at which the decreasing curve vals reaches target"""
    if vals[0] <= target: return f"<{ns[0]}"
    for i in range(1, len(ns)):
        if vals[i] <= target:
            x0, x1 = np.log(ns[i - 1]), np.log(ns[i])
            f = (vals[i - 1] - target) / (vals[i - 1] - vals[i])
            return float(np.exp(x0 + f * (x1 - x0)))
    return f">{ns[-1]}"
out = {}
for c in cases:
    refmask = c["orig_ref"]
    if refmask is None:  # W92 has no split in the paper: fixed analysis split for the baseline comparison
        key = c["n_raw"]
        if key not in w92_split:
            m = np.zeros(key, bool); m[np.random.default_rng(929292).permutation(key)[: key // 2]] = True; w92_split[key] = m
        refmask = w92_split[key]
    Href, Hev, nr, ne = tables(c, refmask); pr = probs(c); r = anchor_of(c, Href)
    nA, nR = c["nA"], c["K"] // c["nA"]
    t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
    unif = (r[:, None] * np.full((nA, nR), 1 / nR)).reshape(-1)
    lh = np.log(odds(assoc_table(c, Hev)))
    def summarize(T):
        return dict(tv=float(tv(T, Hev)), l2=float(((T - Hev) ** 2).sum()), dlogor=float(abs(np.log(odds(assoc_table(c, T))) - lh)))
    res = dict(n_ref=nr, n_ev=ne, jev_control=summarize(t0), jev_treatment=summarize(t1), uniform_same_information=summarize(unif),
               full_reference_linked=summarize(Href), curve={})
    cur_tv, cur_l2, cur_or = [], [], []
    for n in NS:
        cnt = rng.multinomial(n, Href, size=RDRAW).reshape(RDRAW, nA, nR)
        cnd = (cnt + 0.5) / (cnt.sum(-1, keepdims=True) + 0.5 * nR)
        est = (r[None, :, None] * cnd).reshape(RDRAW, -1)
        tvs = tv(est, Hev[None]); l2 = ((est - Hev[None]) ** 2).sum(-1)
        at = np.stack([assoc_table(c, e) for e in est]); dor = np.abs(np.log(odds(at)) - lh)
        res["curve"][n] = dict(tv_mean=float(tvs.mean()), tv_q90=float(np.quantile(tvs, .9)), l2_mean=float(l2.mean()), dlogor_mean=float(dor.mean()),
                               p_beats_jev_trt_tv=float((tvs < res["jev_treatment"]["tv"]).mean()))
        cur_tv.append(tvs.mean()); cur_l2.append(l2.mean()); cur_or.append(dor.mean())
    best = "jev_treatment" if res["jev_treatment"]["l2"] <= res["jev_control"]["l2"] else "jev_control"
    res["n_equiv"] = {arm: dict(tv=crossing(NS, cur_tv, res[arm]["tv"]), l2=crossing(NS, cur_l2, res[arm]["l2"]),
                                dlogor=crossing(NS, cur_or, res[arm]["dlogor"])) for arm in ("jev_control", "jev_treatment")}
    res["better_arm_by_l2"] = best
    out[c["name"]] = res
(OUT / "a2_baselines.json").write_text(json.dumps(out, indent=1))
f = lambda x: f"{x:6.0f}" if isinstance(x, float) else f"{x:>6s}"
print("TV in % of probability mass; n_eq = linked respondents at which the baseline's mean error equals Jev's")
print(f"{'case':14s} | unif | Jev ctrl trt | full-ref | base n=50 100 200 500 | n_eq(TV) ctrl trt | n_eq(L2) ctrl trt | n_eq(|dlogOR|) trt")
for k, r in out.items():
    cu = r["curve"]; ne = r["n_equiv"]
    print(f"{k:14s} | {100*r['uniform_same_information']['tv']:4.1f} | {100*r['jev_control']['tv']:5.1f} {100*r['jev_treatment']['tv']:5.1f} | {100*r['full_reference_linked']['tv']:4.1f} | "
          f"{100*cu[50]['tv_mean']:5.1f} {100*cu[100]['tv_mean']:5.1f} {100*cu[200]['tv_mean']:5.1f} {100*cu[500]['tv_mean']:5.1f} | "
          f"{f(ne['jev_control']['tv'])} {f(ne['jev_treatment']['tv'])} | {f(ne['jev_control']['l2'])} {f(ne['jev_treatment']['l2'])} | {f(ne['jev_treatment']['dlogor'])}")
