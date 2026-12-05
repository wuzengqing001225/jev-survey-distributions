"""Study 2 analysis. Reads the frozen sample, cached model responses and the public survey CSVs.
  python3 s2_analyze.py <model> [--allow-partial]
Writes results/<model>/units.json and results/<model>/summary.json and prints the pre-specified summaries.
All quantities are defined in PROTOCOL.md section 5."""
import argparse, itertools, sqlite3, sys
from s2_common import *

SPLIT_SEED = 20261209
B_FLOOR, B_OR, R_LINKED, B_UNITS = 200, 400, 400, 2000
N_GRID = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000]
CLEAN_WAVES = {"W26", "W32", "W42", "W50", "W82"}          # never used in any earlier request of this project
D_GRID = np.round(np.arange(-2, 2.0001, 0.05), 2); L_GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
VARIANT_NAMES = ("masked", "named", "reversed", "para1", "para2")

def load_probs(model):
    db = sqlite3.connect((RUNS / model / "responses.sqlite3").as_uri() + "?mode=ro", uri=True); out = {}
    for rid, rep, probs in db.execute("SELECT request_id, rep, probs FROM responses ORDER BY request_id, rep"):
        out.setdefault(rid, []).append(json.loads(probs))
    return {k: np.array(v, float) for k, v in out.items()}

def two_decimals(probs):
    """every stored response rounded to two decimals and renormalized (the precision of the coarsest interface)"""
    out = {}
    for k, v in probs.items():
        r = np.round(v, 2); s = r.sum(-1, keepdims=True); out[k] = np.where(s > 0, r / np.where(s > 0, s, 1), v)
    return out

def interface_precision(probs):
    """how finely the interface reports probabilities, and how often a value sits at the edge where rounding matters most"""
    allv = np.concatenate([v.ravel() for v in probs.values()]); rows = [r for v in probs.values() for r in v]
    return dict(share_responses_with_at_most_two_decimals=float(np.mean([bool(np.all(np.abs(r * 100 - np.round(r * 100)) < 1e-6)) for r in rows])),
                share_probabilities_at_most_0p01_or_at_least_0p99=float(np.mean((allv <= .01 + 1e-9) | (allv >= .99 - 1e-9))),
                logit_clip=P_CLIP, n_responses=len(rows))

class Human:
    """weighted human tables for one unit: full complete-case cohort, reference half and evaluation half"""
    def __init__(self, unit, weighted=True, seed=None):
        w = unit["wave"]; self.k = [len(unit["catalog"][x]["options"]) for x in unit["items"]]
        self.codes = [codes(w, x, unit["catalog"][x]["options"]) for x in unit["items"]]; self.w = weights(w) if weighted else np.ones(len(weights(w)))
        self.m = np.all([c >= 0 for c in self.codes], axis=0); ref = split_mask(w, len(self.w), SPLIT_SEED if seed is None else seed)
        self.full = joint(self.codes, self.k, self.w, self.m); self.ref = joint(self.codes, self.k, self.w, self.m & ref); self.ev = joint(self.codes, self.k, self.w, self.m & ~ref)
        self.n_ref, self.n_ev = int((self.m & ref).sum()), int((self.m & ~ref).sum())
        idx = np.flatnonzero(self.m); self._flat = np.zeros(len(idx), int)
        for c, k in zip(self.codes, self.k): self._flat = self._flat * k + c[idx]
        self._w = self.w[idx]
    def boot(self, n, rng):
        """joint table of n respondents resampled with replacement from the complete-case cohort"""
        i = rng.integers(0, len(self._flat), n); t = np.bincount(self._flat[i], weights=self._w[i], minlength=int(np.prod(self.k))).astype(float)
        return (t / t.sum()).reshape(self.k)

def crossing(ns, vals, target):
    """smallest n (log-linear interpolation) at which the decreasing error curve reaches target"""
    if vals[0] <= target: return float(ns[0])
    for i in range(1, len(ns)):
        if vals[i] <= target:
            f = (vals[i - 1] - target) / (vals[i - 1] - vals[i]); return float(np.exp(np.log(ns[i - 1]) + f * (np.log(ns[i]) - np.log(ns[i - 1]))))
    return float("inf")

def anchored_pair(u_t, cond, Href, Hev):
    """anchor = first axis. separate: r x u(target); conditional: r x q(target|anchor); uniform: r x 1/k"""
    r = Href.sum(1); k = Hev.shape[1]
    J0, J1, JU = r[:, None] * u_t[None, :], r[:, None] * cond, r[:, None] * np.full((1, k), 1 / k)
    return dict(tv_sep=tv(J0, Hev), tv_cond=tv(J1, Hev), tv_unif=tv(JU, Hev), l2_sep=l2(J0, Hev), l2_cond=l2(J1, Hev), l2_unif=l2(JU, Hev))

def floor_and_linked(H, tv_target, rng):
    """direction A -> B. Oracle floor: true conditional table with independent anchor and evaluation samples.
    Linked-respondent equivalent: number of iid linked respondents whose Jeffreys-smoothed conditional table,
    combined with the same anchor, has mean TV equal to tv_target (sampling error matched to the model's error)."""
    cond_full = H.full / H.full.sum(1, keepdims=True); fl = []
    for _ in range(B_FLOOR):
        hr, he = H.boot(H.n_ref, rng), H.boot(H.n_ev, rng)
        fl.append(tv(hr.sum(1)[:, None] * cond_full, he))
    r = H.ref.sum(1); kA, kB = H.ref.shape; curve = []
    for n in N_GRID:
        cnt = rng.multinomial(n, H.ref.reshape(-1), size=R_LINKED).reshape(R_LINKED, kA, kB)
        cnd = (cnt + 0.5) / (cnt.sum(-1, keepdims=True) + 0.5 * kB)
        curve.append(float(np.mean(0.5 * np.abs(r[None, :, None] * cnd - H.ev[None]).sum((1, 2)))))
    return dict(floor_mean=float(np.mean(fl)), floor_q95=float(np.quantile(fl, .95)), n_equivalent_tv=crossing(N_GRID, curve, tv_target),
                linked_tv_by_n={str(n): c for n, c in zip(N_GRID, curve) if n in (50, 100, 200, 500)})

def recalibrate(cond0, Href, Hev):
    """two-parameter logit recalibration of binary conditionals, fitted on the reference half by joint squared error:
    logit q'(b|a) = centre + delta + lam * (logit q(b|a) - centre), centre = anchor-weighted mean logit.
    lam multiplies the conditional log odds ratio (lam < 1: the model's association is too strong); delta shifts the level."""
    r = Href.sum(1); z = logit(cond0); c = float((r * z).sum()); best = (np.inf, 0.0, 1.0)
    for d in D_GRID:
        q = expit(c + d + L_GRID[:, None] * (z[None, :] - c))                    # (lam, anchor)
        J = r[None, :, None] * np.stack([q, 1 - q], -1)
        loss = ((J - Href[None]) ** 2).sum((1, 2)); i = int(np.argmin(loss))
        if loss[i] < best[0]: best = (float(loss[i]), float(d), float(L_GRID[i]))
    q = expit(c + best[1] + best[2] * (z - c)); J = r[:, None] * np.stack([q, 1 - q], -1)
    return dict(delta=best[1], lam=best[2], tv_recal=tv(J, Hev))

def pair_readouts(unit, pr, rng, heavy=True, **hkw):
    """pr(key) -> probability vector over the target's options (unit catalog order)"""
    A, B = unit["items"]; H = Human(unit, **hkw); kA, kB = H.k
    uA, uB = pr(f"u|{A}"), pr(f"u|{B}")
    cBA = np.stack([pr(f"c|{B}|{A}={v}") for v in range(kA)])       # rows a: q(b|a)
    cAB = np.stack([pr(f"c|{A}|{B}={v}") for v in range(kB)])       # rows b: q(a|b)
    P1, P2 = uA[:, None] * cBA, (uB[:, None] * cAB).T               # the model's own joint, built in the two possible orders
    hA, hB = H.full.sum(1), H.full.sum(0)
    out = dict(n_ref=H.n_ref, n_ev=H.n_ev, marg_err=[tv(uA, hA), tv(uB, hB)],
               bayes_tv=tv(P1, P2), totprob_gap=[tv(uB, uA @ cBA), tv(uA, uB @ cAB)],
               own_joint_tv=[tv(P1, H.full), tv(P2, H.full)])
    d1, d2 = anchored_pair(uB, cBA, H.ref, H.ev), anchored_pair(uA, cAB, H.ref.T, H.ev.T)
    out["anchored"] = {k: [d1[k], d2[k]] for k in d1}
    if kA == 2 and kB == 2:
        lo = [min(cBA[:, 0]), min(cAB[:, 0])]; hi = [max(cBA[:, 0]), max(cAB[:, 0])]; d = [uB[0], uA[0]]
        out["range_violation"] = [float(max(0, d[i] - hi[i], lo[i] - d[i])) for i in range(2)]
        m1 = float(logit(cBA[0, 0]) - logit(cBA[1, 0])); m2 = float(logit(cAB[0, 0]) - logit(cAB[1, 0])); lh = log_or(H.full)
        out.update(logor_human=lh, logor_model=[m1, m2], logor_direction_gap=abs(m1 - m2))
        if heavy:
            bs = np.array([log_or(H.boot(H.n_ref + H.n_ev, rng)) for _ in range(B_OR)]); ci = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
            out.update(logor_human_ci=ci, logor_within_human_ci=[bool(ci[0] <= x <= ci[1]) for x in (m1, m2)])
            out["recal"] = [recalibrate(cBA[:, 0], H.ref, H.ev), recalibrate(cAB[:, 0], H.ref.T, H.ev.T)]
    if heavy: out["floor_linked"] = floor_and_linked(H, d1["tv_cond"], rng)
    return out

def triple_readouts(unit, pr, rng, heavy=True, **hkw):
    it = unit["items"]; H = Human(unit, **hkw)
    U = [pr(f"u|{x}")[0] for x in it]
    C1 = {(i, j): [pr(f"c|{it[i]}|{it[j]}={v}")[0] for v in range(2)] for i, j in itertools.permutations(range(3), 2)}   # P(xi=0 | xj=v)
    C2 = {}
    for k in range(3):
        y, z = [i for i in range(3) if i != k]
        C2[k] = [[pr(f"c|{it[k]}|{it[y]}={v},{it[z]}={w}")[0] for w in range(2)] for v in range(2)]                    # P(xk=0 | xy=v, xz=w), y<z
    bern = lambda p0, x: p0 if x == 0 else 1 - p0
    def last(k, i, vi, j, vj):
        return C2[k][vi][vj] if i < j else C2[k][vj][vi]
    def chain(order, first=None, sequential=True):
        """joint table on axes (x0,x1,x2) generated in the given order; first = anchor distribution of the first item"""
        i, j, k = order; T = np.zeros((2, 2, 2))
        for x in itertools.product(range(2), repeat=3):
            p = (bern(U[i], x[i]) if first is None else first[x[i]]) * bern(C1[(j, i)][x[i]], x[j])
            T[x] = p * bern(last(k, i, x[i], j, x[j]) if sequential else C1[(k, i)][x[i]], x[k])
        return T
    orders = list(itertools.permutations(range(3))); own = {o: chain(o) for o in orders}
    otv = [tv(own[a], own[b]) for a, b in itertools.combinations(orders, 2)]
    marg = lambda T, i: T.sum(tuple(a for a in range(3) if a != i))
    tp = []
    for k, i in itertools.permutations(range(3), 2):
        j = 3 - k - i
        for v in range(2):
            tp.append(abs(C1[(k, i)][v] - sum(bern(C1[(j, i)][v], xj) * last(k, i, v, j, xj) for xj in range(2))))
    out = dict(n_ref=H.n_ref, n_ev=H.n_ev, marg_err=[abs(U[i] - marg(H.full, i)[0]) for i in range(3)], order_tv_max=max(otv), order_tv_mean=float(np.mean(otv)),
               own_joint_tv=[tv(own[o], H.full) for o in orders], totprob_gap_mean=float(np.mean(tp)), totprob_gap_max=float(max(tp)))
    seq, sep, unif, gain, pair_tv = [], [], [], [], []
    for o in orders:
        i = o[0]; r = marg(H.ref, i)
        Ts, Ti = chain(o, r, True), chain(o, r, False); seq.append(tv(Ts, H.ev)); sep.append(tv(Ti, H.ev)); gain.append(l2(Ti, H.ev) - l2(Ts, H.ev))
        shape = [1, 1, 1]; shape[i] = 2; unif.append(tv(np.broadcast_to(r.reshape(shape) / 4, (2, 2, 2)), H.ev))
    for i in range(3):
        j, k = [a for a in range(3) if a != i]; r = marg(H.ref, i)
        pair_tv.append(tv(chain((i, j, k), r), chain((i, k, j), r)))
    out["anchored"] = dict(tv_seq=seq, tv_sep=sep, tv_unif=unif, l2_gain_seq_over_sep=gain, order_tv_same_anchor=pair_tv)
    if heavy:
        cf = H.full / H.full.sum((1, 2), keepdims=True); fl = []
        for _ in range(B_FLOOR):
            hr, he = H.boot(H.n_ref, rng), H.boot(H.n_ev, rng)
            fl.append(tv(hr.sum((1, 2))[:, None, None] * cf, he))
        out["floor"] = dict(floor_mean=float(np.mean(fl)), floor_q95=float(np.quantile(fl, .95)))
    return out

def unit_readouts(unit, pr, rng, heavy=True, **hkw):
    return triple_readouts(unit, pr, rng, heavy, **hkw) if unit["kind"] == "triples" else pair_readouts(unit, pr, rng, heavy, **hkw)

def getter(probs, unit, variant, rep=None, nrep=None):
    def pr(key):
        v = probs[f"{unit['id']}|{variant}|{key}"]
        if rep is not None: return v[min(rep, len(v) - 1)]
        return v[:nrep].mean(0) if nrep else v.mean(0)
    return pr

def stat(x, rng):
    x = np.array([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0: return None
    bs = np.median(x[rng.integers(0, len(x), (B_UNITS, len(x)))], axis=1)
    return dict(n=int(len(x)), mean=float(x.mean()), q25=float(np.percentile(x, 25)), median=float(np.median(x)), q75=float(np.percentile(x, 75)),
                max=float(x.max()), median_ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
def share(flags, rng):
    f = np.array([bool(v) for v in flags], float)
    if len(f) == 0: return None
    bs = f[rng.integers(0, len(f), (B_UNITS, len(f)))].mean(1)
    return dict(n=int(len(f)), share=float(f.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])

def summarize(units, res, per_rep, rng):
    """pre-specified estimands (PROTOCOL.md section 5). Errors and TV are fractions (0.05 = 5 points / 5% of probability mass)."""
    S = {}
    def sel(clean=None):
        return [u["id"] for u in units if u["id"] in res and (clean is None or (u["wave"] in CLEAN_WAVES) == clean)]
    flat = lambda ids, f: [v for i in ids for v in np.atleast_1d(f(res[i]))]
    for name, ids in (("all", sel()), ("waves_never_used_before", sel(True)), ("waves_used_before", sel(False))):
        bp, pairs, tr = [i for i in ids if i[0] == "B"], [i for i in ids if i[0] in "BM"], [i for i in ids if i[0] == "T"]
        fl = [i for i in pairs if "floor_linked" in res[i]]; rc = [i for i in bp if "recal" in res[i]]
        s = {}
        s["E1_marginal_error"] = stat(flat(ids, lambda r: r["marg_err"]), rng)
        s["E1_share_marginal_error_over_10pts"] = share([v > .10 for v in flat(ids, lambda r: r["marg_err"])], rng)
        s["E2_tv_conditional"] = stat(flat(pairs, lambda r: r["anchored"]["tv_cond"]), rng)
        s["E2_tv_separate"] = stat(flat(pairs, lambda r: r["anchored"]["tv_sep"]), rng)
        s["E2_tv_uniform"] = stat(flat(pairs, lambda r: r["anchored"]["tv_unif"]), rng)
        s["E2_share_conditional_beats_separate_L2"] = share([a < b for i in pairs for a, b in zip(res[i]["anchored"]["l2_cond"], res[i]["anchored"]["l2_sep"])], rng)
        s["E2_share_conditional_beats_uniform_L2"] = share([a < b for i in pairs for a, b in zip(res[i]["anchored"]["l2_cond"], res[i]["anchored"]["l2_unif"])], rng)
        s["E2_oracle_floor_tv"] = stat([res[i]["floor_linked"]["floor_mean"] for i in fl], rng)
        s["E2_share_above_floor_q95"] = share([res[i]["anchored"]["tv_cond"][0] > res[i]["floor_linked"]["floor_q95"] for i in fl], rng)
        s["E6_n_equivalent_tv"] = stat([min(res[i]["floor_linked"]["n_equivalent_tv"], N_GRID[-1]) for i in fl], rng)
        s["E3_abs_logor_error"] = stat([abs(m - res[i]["logor_human"]) for i in bp for m in res[i]["logor_model"]], rng)
        s["E3_share_within_human_ci"] = share([f for i in bp if "logor_within_human_ci" in res[i] for f in res[i]["logor_within_human_ci"]], rng)
        s["E3_share_same_sign"] = share([np.sign(m) == np.sign(res[i]["logor_human"]) for i in bp for m in res[i]["logor_model"]], rng)
        # the same summaries restricted to pairs whose human association is distinguishable from zero
        det = [i for i in bp if "logor_human_ci" in res[i] and (res[i]["logor_human_ci"][0] > 0 or res[i]["logor_human_ci"][1] < 0)]
        s["E3_share_pairs_with_detectable_human_association"] = share([i in det for i in bp if "logor_human_ci" in res[i]], rng)
        s["E3_detectable_abs_logor_error"] = stat([abs(m - res[i]["logor_human"]) for i in det for m in res[i]["logor_model"]], rng)
        s["E3_detectable_share_within_human_ci"] = share([f for i in det for f in res[i]["logor_within_human_ci"]], rng)
        s["E3_detectable_share_same_sign"] = share([np.sign(m) == np.sign(res[i]["logor_human"]) for i in det for m in res[i]["logor_model"]], rng)
        s["E3_detectable_ratio_model_to_human_logor"] = stat([m / res[i]["logor_human"] for i in det for m in res[i]["logor_model"]], rng)
        x = np.array([res[i]["logor_human"] for i in bp for _ in (0, 1)]); y = np.array([m for i in bp for m in res[i]["logor_model"]])
        if len(x) > 2 and (x ** 2).sum() > 0:
            bs = []
            for _ in range(B_UNITS):
                j = rng.integers(0, len(x), len(x)); bs.append(float((x[j] * y[j]).sum() / max((x[j] ** 2).sum(), 1e-12)))
            s["E3_slope_model_on_human_logor"] = dict(slope=float((x * y).sum() / (x ** 2).sum()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
        s["E7_recal_lambda"] = stat([d["lam"] for i in rc for d in res[i]["recal"]], rng)
        s["E7_share_lambda_below_1"] = share([d["lam"] < 1 for i in rc for d in res[i]["recal"]], rng)
        s["E7_tv_after_recalibration"] = stat([d["tv_recal"] for i in rc for d in res[i]["recal"]], rng)
        s["E4_bayes_tv"] = stat([res[i]["bayes_tv"] for i in pairs], rng)
        s["E4_totprob_gap"] = stat(flat(pairs, lambda r: r["totprob_gap"]), rng)
        s["E4_share_range_violation"] = share([v > 0 for i in bp for v in res[i]["range_violation"]], rng)
        s["E4_share_bayes_tv_over_5pct_in_every_repeat"] = share([min(r[i]["bayes_tv"] for r in per_rep) > .05 for i in pairs], rng)
        s["E4_logor_direction_gap"] = stat([res[i]["logor_direction_gap"] for i in bp], rng)
        s["E4_own_joint_tv"] = stat(flat(pairs, lambda r: r["own_joint_tv"]), rng)
        s["E5_order_tv_max"] = stat([res[i]["order_tv_max"] for i in tr], rng)
        s["E5_share_order_tv_max_over_5pct_in_every_repeat"] = share([min(r[i]["order_tv_max"] for r in per_rep) > .05 for i in tr], rng)
        s["E5_order_tv_same_anchor"] = stat(flat(tr, lambda r: r["anchored"]["order_tv_same_anchor"]), rng)
        s["E5_triple_totprob_gap"] = stat([res[i]["totprob_gap_mean"] for i in tr], rng)
        s["E5_share_sequential_beats_separate_L2"] = share([g > 0 for i in tr for g in res[i]["anchored"]["l2_gain_seq_over_sep"]], rng)
        s["E5_tv_sequential"] = stat(flat(tr, lambda r: r["anchored"]["tv_seq"]), rng); s["E5_tv_separate"] = stat(flat(tr, lambda r: r["anchored"]["tv_sep"]), rng)
        s["E5_tv_uniform"] = stat(flat(tr, lambda r: r["anchored"]["tv_unif"]), rng)
        s["E5_oracle_floor_tv"] = stat([res[i]["floor"]["floor_mean"] for i in tr if "floor" in res[i]], rng)
        S[name] = s
    return S

def sensitivity(units, probs, nrep, rng, n_splits=20):
    """the main medians and shares under equal respondent weights, under alternative reference/evaluation splits, and with
    every model output rounded to two decimals"""
    def pack(res):
        pairs = [r for k, r in res.items() if k[0] in "BM"]; bp = [r for k, r in res.items() if k[0] == "B"]; tr = [r for k, r in res.items() if k[0] == "T"]
        med = lambda rs, f: float(np.median([v for r in rs for v in np.atleast_1d(f(r))])) if rs else None
        shr = lambda flags: float(np.mean(flags)) if len(flags) else None
        return dict(E1_marginal_error_median=med(list(res.values()), lambda r: r["marg_err"]), E2_tv_conditional_median=med(pairs, lambda r: r["anchored"]["tv_cond"]),
                    E2_share_conditional_beats_separate_L2=shr([a < b for r in pairs for a, b in zip(r["anchored"]["l2_cond"], r["anchored"]["l2_sep"])]),
                    E2_share_conditional_beats_uniform_L2=shr([a < b for r in pairs for a, b in zip(r["anchored"]["l2_cond"], r["anchored"]["l2_unif"])]),
                    E3_abs_logor_error_median=med(bp, lambda r: [abs(m - r["logor_human"]) for m in r["logor_model"]]),
                    E5_tv_sequential_median=med(tr, lambda r: r["anchored"]["tv_seq"]),
                    E5_share_sequential_beats_separate_L2=shr([g > 0 for r in tr for g in r["anchored"]["l2_gain_seq_over_sep"]]))
    go = lambda P=probs, **kw: pack({u["id"]: unit_readouts(u, getter(P, u, "masked", nrep=nrep), rng, heavy=False, **kw) for u in units})
    alt = [go(seed=SPLIT_SEED + 1 + s) for s in range(n_splits)]
    return dict(primary=go(), equal_weight=go(weighted=False), rounded_two_decimals=go(two_decimals(probs)),
                alternative_splits_min_max={k: [min(a[k] for a in alt), max(a[k] for a in alt)] for k in alt[0] if alt[0][k] is not None}, n_alternative_splits=n_splits)

def substudies(sample, probs, rng):
    units = {u["id"]: u for u in sample["units"]}; out = {}; rows = []; ul = {}
    # prompt variants: spread of the same probability across request wordings versus across repeated identical requests
    for uid in sample["substudy"]["prompt_variant_pairs"]:
        u = units[uid]; keys = sorted(k.split("|", 2)[2] for k in probs if k.startswith(uid + "|masked|"))
        if not keys or not all(f"{uid}|{v}|{k}" in probs for k in keys for v in VARIANT_NAMES): continue
        for key in keys:
            m = {v: float(probs[f"{uid}|{v}|{key}"][:3].mean(0)[0]) for v in VARIANT_NAMES}; rep = probs[f"{uid}|masked|{key}"][:3, 0]
            rows.append(dict(variant_range=max(m.values()) - min(m.values()), repeat_range=float(rep.max() - rep.min()),
                             named_minus_masked=m["named"] - m["masked"], reversed_minus_masked=m["reversed"] - m["masked"]))
        read = {v: unit_readouts(u, getter(probs, u, v, nrep=3), rng, heavy=False) for v in VARIANT_NAMES}
        ul[uid] = {v: dict(marg_err=float(np.mean(r["marg_err"])), bayes_tv=r["bayes_tv"], own_joint_tv=float(np.mean(r["own_joint_tv"])),
                           logor_model=float(np.mean(r["logor_model"]))) for v, r in read.items()}
    if rows:
        out["prompt_variants"] = dict(n_probabilities=len(rows), n_units=len(ul), variant_range=stat([r["variant_range"] for r in rows], rng),
            repeat_range=stat([r["repeat_range"] for r in rows], rng), abs_reversed_minus_masked=stat([abs(r["reversed_minus_masked"]) for r in rows], rng),
            abs_named_minus_masked=stat([abs(r["named_minus_masked"]) for r in rows], rng))
        out["named_minus_masked"] = dict(marginal_error=stat([ul[i]["named"]["marg_err"] - ul[i]["masked"]["marg_err"] for i in ul], rng),
                                         own_joint_tv=stat([ul[i]["named"]["own_joint_tv"] - ul[i]["masked"]["own_joint_tv"] for i in ul], rng),
                                         bayes_tv=stat([ul[i]["named"]["bayes_tv"] - ul[i]["masked"]["bayes_tv"] for i in ul], rng))
        out["unit_level"] = ul
    # repeats: is the mean of three responses close to the mean of twenty?
    rr = []
    for uid in sample["substudy"]["repeat_pairs"]:
        for k in [k for k in probs if k.startswith(uid + "|masked|")]:
            v = probs[k][:, 0]
            if len(v) >= 20: rr.append(dict(sd=float(v[:20].std(ddof=1)), d=float(abs(v[:3].mean() - v[:20].mean())), rg=float(v[:20].max() - v[:20].min())))
    if rr: out["repeats"] = dict(n_probabilities=len(rr), sd_across_20=stat([r["sd"] for r in rr], rng), abs_mean3_minus_mean20=stat([r["d"] for r in rr], rng), range_across_20=stat([r["rg"] for r in rr], rng))
    two = [float(np.abs(v[0] - v[1]).max()) for v in probs.values() if len(v) >= 2]
    if two: out["identical_request_first_two_responses_max_abs_diff"] = stat(two, rng)
    return out

def dev_followup(probs):
    """exploratory: requested anchor shares for the development cases, next to the shares implied by the published conditionals"""
    rows = {k: float(v.mean(0)[0]) for k, v in probs.items() if k.startswith("dev|")}
    p = HERE.parent / "revision_offline_A_20261204" / "results" / "a5c_implied_anchor.json"
    if not rows or not p.exists(): return dict(requested_first_option=rows)
    imp = read_json(p); joined = []
    for e in imp:
        nm = e["case"].split()                     # e.g. ["W54","FINANCEb"] or ["W29","DIFF1E","sex=0"]
        if nm[0] == "W29":
            hit = [v for k, v in rows.items() if k.startswith("dev|55|c|") and k.endswith("SEX=" + nm[2][-1])]
        else:
            hit = [v for k, v in rows.items() if "|u|" in k and f"|pair={nm[1]}_{nm[0]}" in k]
        if hit: joined.append(dict(case=e["case"], requested_anchor_share=hit[0], implied_anchor_share=e["implied_anchor"], human_anchor_share=e["human_anchor_weighted"]))
    return dict(requested_first_option=rows, anchor_comparison=joined)

def analyze(model, allow_partial=False):
    sample = read_json(DESIGN / "sample.json"); probs = load_probs(model); rng = np.random.default_rng(20261210)
    reqs = [r for r in read_json(DESIGN / "requests.json")["requests"] if r["condition"] == "primary"]
    have = [len(probs[r["id"]]) for r in reqs if r["id"] in probs]
    if not have: raise SystemExit("No primary responses stored for " + model)
    nrep = min(3, min(have)); res, per_rep, missing = {}, [{}, {}, {}], []
    for u in sample["units"]:
        ids = [r["id"] for r in reqs if r["unit"] == u["id"]]
        if not all(i in probs for i in ids): missing.append(u["id"]); continue
        res[u["id"]] = unit_readouts(u, getter(probs, u, "masked", nrep=nrep), rng)
        for k in range(3): per_rep[k][u["id"]] = unit_readouts(u, getter(probs, u, "masked", rep=min(k, nrep - 1)), rng, heavy=False)
    if missing and not allow_partial: raise SystemExit(f"{len(missing)} units lack responses (use --allow-partial to summarize the rest).")
    summary = dict(model=model, units_analyzed=len(res), units_missing=missing, repeats_used=nrep, design_sha256=sha_file(DESIGN / "sample.json"),
                   interface=interface_precision(probs), estimands=summarize(sample["units"], res, per_rep, rng), sensitivity=sensitivity([u for u in sample["units"] if u["id"] in res], probs, nrep, rng),
                   substudies=substudies(sample, probs, rng), dev_followup=dev_followup(probs))
    out = RESULTS / model; write_json(out / "units.json", res); write_json(out / "summary.json", summary)
    return summary

def show(summary):
    e = summary["estimands"]["all"]; f = lambda d, k="median", s=100: "n/a" if d is None else f"{s*d[k]:.1f}"
    print(f"{summary['model']}: {summary['units_analyzed']} units, {summary['repeats_used']} response(s) per request")
    print(f"  E1 marginal error, median {f(e['E1_marginal_error'])} pts; share above 10 pts {f(e['E1_share_marginal_error_over_10pts'],'share')}%")
    print(f"  E2 anchored pairs, median TV: conditional {f(e['E2_tv_conditional'])}% | separate {f(e['E2_tv_separate'])}% | uniform {f(e['E2_tv_uniform'])}% | oracle floor {f(e['E2_oracle_floor_tv'])}%")
    print(f"     conditional beats separate in {f(e['E2_share_conditional_beats_separate_L2'],'share')}% and uniform in {f(e['E2_share_conditional_beats_uniform_L2'],'share')}% of directions; above the floor's 95th percentile in {f(e['E2_share_above_floor_q95'],'share')}% of pairs")
    sl = e.get("E3_slope_model_on_human_logor"); sl = "n/a" if not sl else f"{sl['slope']:.2f}"
    print(f"  E3 association: median |log OR error| {f(e['E3_abs_logor_error'],'median',1)}; within human 95% interval {f(e['E3_share_within_human_ci'],'share')}%; same sign {f(e['E3_share_same_sign'],'share')}%; slope on human log OR {sl}")
    d = e.get("E3_detectable_share_same_sign")
    if d: print(f"     pairs with a detectable human association ({f(e['E3_share_pairs_with_detectable_human_association'],'share')}% of pairs): same sign {f(d,'share')}%; within human interval {f(e['E3_detectable_share_within_human_ci'],'share')}%; median model/human log OR ratio {f(e['E3_detectable_ratio_model_to_human_logor'],'median',1)}")
    print(f"  E4 coherence: median two-order TV {f(e['E4_bayes_tv'])}%; total-probability gap {f(e['E4_totprob_gap'])} pts; range violations {f(e['E4_share_range_violation'],'share')}%; model-only joint TV {f(e['E4_own_joint_tv'])}%")
    print(f"  E5 triples: median max order TV {f(e['E5_order_tv_max'])}%; same-anchor order TV {f(e['E5_order_tv_same_anchor'])}%; sequential beats separate in {f(e['E5_share_sequential_beats_separate_L2'],'share')}%")
    print(f"     median TV: sequential {f(e['E5_tv_sequential'])}% | separate {f(e['E5_tv_separate'])}% | uniform {f(e['E5_tv_uniform'])}% | oracle floor {f(e['E5_oracle_floor_tv'])}%")
    print(f"  E6 linked-respondent equivalent (TV), median {f(e['E6_n_equivalent_tv'],'median',1)}   E7 association scale lambda, median {f(e['E7_recal_lambda'],'median',1)}; TV after recalibration {f(e['E7_tv_after_recalibration'])}%")
    z = summary["sensitivity"]; g = lambda d, k: "n/a" if d.get(k) is None else f"{100*d[k]:.1f}"
    print(f"  sensitivity, median conditional TV: primary {g(z['primary'],'E2_tv_conditional_median')}% | equal weights {g(z['equal_weight'],'E2_tv_conditional_median')}% | "
          f"{z['n_alternative_splits']} other splits {100*z['alternative_splits_min_max']['E2_tv_conditional_median'][0]:.1f}-{100*z['alternative_splits_min_max']['E2_tv_conditional_median'][1]:.1f}%")
    i = summary["interface"]
    print(f"  interface: {100*i['share_responses_with_at_most_two_decimals']:.0f}% of responses have at most two decimals; {100*i['share_probabilities_at_most_0p01_or_at_least_0p99']:.1f}% of probabilities are <=0.01 or >=0.99; "
          f"rounded to two decimals: conditional TV {g(z['rounded_two_decimals'],'E2_tv_conditional_median')}%, median |log OR error| {'n/a' if z['rounded_two_decimals'].get('E3_abs_logor_error_median') is None else format(z['rounded_two_decimals']['E3_abs_logor_error_median'], '.2f')} (primary {'n/a' if z['primary'].get('E3_abs_logor_error_median') is None else format(z['primary']['E3_abs_logor_error_median'], '.2f')})")
    s = summary["substudies"]
    if "prompt_variants" in s: print(f"  prompt variants: median range across wordings {f(s['prompt_variants']['variant_range'])} pts vs across repeats {f(s['prompt_variants']['repeat_range'])} pts")
    if "repeats" in s: print(f"  repeats: median SD over 20 responses {f(s['repeats']['sd_across_20'])} pts; |mean of 3 - mean of 20| {f(s['repeats']['abs_mean3_minus_mean20'])} pts")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--allow-partial", action="store_true"); a = ap.parse_args()
    show(analyze(a.model, a.allow_partial))
