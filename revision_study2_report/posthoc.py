"""Exploratory summaries computed AFTER the Study 2 outputs were seen. None of these is pre-specified in PROTOCOL.md;
they must be labelled post hoc wherever they are reported. Reads ../revision_study2/results and runs; writes posthoc.json."""
import collections, itertools, json, sys
from pathlib import Path
import numpy as np
S2 = Path(__file__).resolve().parent.parent / "revision_study2"; sys.path.insert(0, str(S2))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)          # the frozen s2_common.py expects ../../Data/opinionqa/human_resp; this only redirects where the public CSVs are read from
import s2_analyze as A, s2_common as C
from s2_common import DESIGN, RESULTS, read_json, write_json, tv, load_rows
MODELS = ["jev", "kev-27b", "openjev-27b"]; NREP = {"jev": 3, "kev-27b": 1, "openjev-27b": 1}
sample = read_json(DESIGN / "sample.json"); units = {u["id"]: u for u in sample["units"]}; out = dict(note=__doc__)

# 1. who was asked each sampled item (all respondents, a random questionnaire form, or a filtered subset)
cls, asked_share = {}, {}
for u in sample["units"]:
    rows = load_rows(u["wave"]); fcols = [c for c in rows[0] if c.upper().startswith("FORM")]
    for item in u["items"]:
        opts = set(u["catalog"][item]["options"]); vals = [r[item] for r in rows]
        asked = np.array([v in opts or v in C.NONSUBSTANTIVE for v in vals]); kind = "filtered"
        if asked.mean() >= .9: kind = "all"
        else:
            for fc in fcols:
                f = np.array([r[fc] for r in rows]); keep = [x for x in set(f) if asked[f == x].mean() >= .9]
                if keep and asked[~np.isin(f, keep)].mean() <= .1: kind = "form"; break
        cls[item] = kind; asked_share[item] = float(asked.mean())
ucls = {k: ("unfiltered" if all(cls[i] != "filtered" for i in u["items"]) else "has_filtered") for k, u in units.items()}
out["item_coverage"] = dict(rule="asked >= 90% of the wave: all; else explained by a FORM variable (>= 90% inside, <= 10% outside): form; else filtered",
                            items=dict(collections.Counter(cls.values())), units=dict(collections.Counter(ucls.values())))

# 2. human-only baselines
H = {k: A.Human(u) for k, u in units.items()}
def margins(k):
    T = H[k].full; return [T.sum(tuple(i for i in range(T.ndim) if i != ax)) for ax in range(T.ndim)]
ue = np.array([tv(m, np.ones(len(m)) / len(m)) for k in units for m in margins(k)])
out["uniform_marginal_baseline"] = dict(n_items=len(ue), median_tv=float(np.median(ue)), share_above_10pts=float(np.mean(ue > .10)))
nopt = {k: [len(m) for m in margins(k)] for k in units}; kk = np.array([n for k in units for n in nopt[k]])
out["uniform_marginal_baseline"]["by_kind"] = dict(binary=dict(n=int((kk == 2).sum()), median_tv=float(np.median(ue[kk == 2]))), multi=dict(n=int((kk > 2).sum()), median_tv=float(np.median(ue[kk > 2]))))
out["item_n_options"] = nopt

med = lambda x: float(np.median(x)) if len(x) else None
per_model = {}; marg = {}; lor = {}
for m in MODELS:
    R = read_json(RESULTS / m / "units.json"); probs = A.load_probs(m); d = {}
    B = {k: v for k, v in R.items() if k[0] == "B"}; P = {k: v for k, v in R.items() if k[0] in "BM"}; T = {k: v for k, v in R.items() if k[0] == "T"}
    # margins of binary items
    hm, pm = [], []
    for k, u in units.items():
        pr = A.getter(probs, u, "masked", nrep=NREP[m])
        for item, h in zip(u["items"], margins(k)):
            if len(h) == 2: hm.append(h[0]); pm.append(float(pr(f"u|{item}")[0]))
    hm, pm = np.array(hm), np.array(pm); marg[m] = pm; sl = np.polyfit(hm - .5, pm - .5, 1)
    d["binary_margins"] = dict(n=len(hm), pearson_r=float(np.corrcoef(hm, pm)[0, 1]), share_on_human_majority_side=float(np.mean((pm > .5) == (hm > .5))), median_abs_error=med(abs(pm - hm)),
                               median_abs_error_of_one_half=med(abs(.5 - hm)), slope_model_on_human_centered=float(sl[0]), intercept=float(sl[1]),
                               median_distance_from_half_model=med(abs(pm - .5)), median_distance_from_half_human=med(abs(hm - .5)))
    # association
    lh = np.array([v["logor_human"] for v in B.values() for _ in v["logor_model"]]); lm = np.array([x for v in B.values() for x in v["logor_model"]]); lor[m] = lm
    det = np.array([not (v["logor_human_ci"][0] <= 0 <= v["logor_human_ci"][1]) for v in B.values() for _ in v["logor_model"]])
    same = np.sign(lm) == np.sign(lh)
    d["association"] = dict(n_directions=len(lm), pearson_r=float(np.corrcoef(lh, lm)[0, 1]), median_abs_logor_model=med(abs(lm)), median_abs_logor_human=med(abs(lh)),
        detectable=dict(n=int(det.sum()), weaker_same_sign=float(np.mean(same[det] & (abs(lm[det]) < abs(lh[det])))), stronger_same_sign=float(np.mean(same[det] & (abs(lm[det]) >= abs(lh[det])))),
                        opposite_sign=float(np.mean(~same[det])), median_abs_model=med(abs(lm[det])), median_abs_human=med(abs(lh[det]))),
        not_detectable=dict(n=int((~det).sum()), median_abs_model=med(abs(lm[~det])), median_abs_human=med(abs(lh[~det]))))
    lam = np.array([x["lam"] for v in B.values() for x in v["recal"]])
    d["lambda"] = dict(share_zero=float(np.mean(lam == 0)), share_at_grid_bound_3=float(np.mean(lam == 3)), median_detectable=med(lam[det]), share_below_1_detectable=float(np.mean(lam[det] < 1)),
                       share_at_bound_detectable=float(np.mean(lam[det] == 3)), median_not_detectable=med(lam[~det]), share_zero_not_detectable=float(np.mean(lam[~det] == 0)))
    rv = np.array([x for v in B.values() for x in v["range_violation"]])
    d["range_violation_size"] = dict(n=len(rv), share_any=float(np.mean(rv > 0)), share_over_1pt=float(np.mean(rv > .01)), share_over_2pt=float(np.mean(rv > .02)), share_over_5pt=float(np.mean(rv > .05)), median_among_violations=med(rv[rv > 0]))
    g = lambda D, f: np.array([x for v in D.values() for x in np.atleast_1d(f(v))])
    tc, ts, tu = (g(P, lambda r, n=n: r["anchored"][n]) for n in ("tv_cond", "tv_sep", "tv_unif")); ne = g(P, lambda r: r["floor_linked"]["n_equivalent_tv"])
    d["pairs"] = dict(median_tv_gain_sep_minus_cond=med(ts - tc), share_cond_tv_below_5pct=float(np.mean(tc < .05)), share_cond_worse_than_uniform_tv=float(np.mean(tc > tu)),
                      n_equivalent=dict(share_at_grid_floor_5=float(np.mean(ne <= 5)), share_below_50=float(np.mean(ne < 50)), share_below_100=float(np.mean(ne < 100)), share_300_or_more=float(np.mean(ne >= 300)), share_at_grid_top_2000=float(np.mean(ne >= 2000))))
    for kind, name in (("B", "binary_pairs"), ("M", "multicategory_pairs")):
        Q = {k: v for k, v in R.items() if k[0] == kind}; a = lambda n: g(Q, lambda r: r["anchored"][n])
        d[name] = dict(n=len(Q), median_tv_cond=med(a("tv_cond")), median_tv_sep=med(a("tv_sep")), median_tv_unif=med(a("tv_unif")), share_cond_beats_sep_l2=float(np.mean(a("l2_cond") < a("l2_sep"))),
                       share_cond_beats_unif_l2=float(np.mean(a("l2_cond") < a("l2_unif"))), median_n_equivalent=med(g(Q, lambda r: r["floor_linked"]["n_equivalent_tv"])), median_marginal_error=med(g(Q, lambda r: r["marg_err"])))
    # sensitivity to filtered items
    for st in ("unfiltered", "has_filtered"):
        ids = [k for k in R if ucls[k] == st]; Pp = {k: R[k] for k in ids if k[0] in "BM"}; Tt = {k: R[k] for k in ids if k[0] == "T"}
        me = np.array([e for k in R for i, e in zip(units[k]["items"], R[k]["marg_err"]) if (cls[i] != "filtered") == (st == "unfiltered")]); a = lambda n: g(Pp, lambda r: r["anchored"][n])
        d["coverage_" + st] = dict(n_items=len(me), n_pairs=len(Pp), n_triples=len(Tt), E1_median=med(me), E1_share_over_10pts=float(np.mean(me > .10)), E2_tv_cond=med(a("tv_cond")), E2_tv_sep=med(a("tv_sep")), E2_tv_unif=med(a("tv_unif")),
            share_cond_beats_sep=float(np.mean(a("l2_cond") < a("l2_sep"))), share_cond_beats_unif=float(np.mean(a("l2_cond") < a("l2_unif"))), n_equivalent=med(g(Pp, lambda r: r["floor_linked"]["n_equivalent_tv"])),
            two_order_tv=med(g(Pp, lambda r: r["bayes_tv"])), E5_tv_seq=med(g(Tt, lambda r: r["anchored"]["tv_seq"])), E5_tv_unif=med(g(Tt, lambda r: r["anchored"]["tv_unif"])))
    per_model[m] = d
out["models"] = per_model
# 3. agreement between models
hm_all = np.array([h[0] for k in units for h in margins(k) if len(h) == 2]); cm = {}
for a, b in itertools.combinations(MODELS, 2):
    cm[f"{a} vs {b}"] = dict(r_margins=float(np.corrcoef(marg[a], marg[b])[0, 1]), r_signed_margin_errors=float(np.corrcoef(marg[a] - hm_all, marg[b] - hm_all)[0, 1]), r_log_odds_ratios=float(np.corrcoef(lor[a], lor[b])[0, 1]),
                             median_abs_margin_difference=med(abs(marg[a] - marg[b])))
out["between_models"] = cm
avg = np.mean([marg[m] for m in MODELS], 0); out["mean_of_three_models_margin"] = dict(median_abs_error=med(abs(avg - hm_all)))
write_json(Path(__file__).resolve().parent / "posthoc.json", out)
r = lambda o: round(o, 3) if isinstance(o, float) else ({k: r(v) for k, v in o.items()} if isinstance(o, dict) else o)
print(json.dumps(r({k: v for k, v in out.items() if k != "note"}), indent=1))
