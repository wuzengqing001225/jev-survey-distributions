"""Study 3 readouts (Pew ATP Wave 203, fielded after the releases of Jev 1.14.0 and Kev-27B).
  python3 s3_analyze.py <model> [<model> ...]      -> results/<model>.json and a printed summary
Only published answer shares exist for this wave, so the readouts are:
 M1  error of the population-only probability against the published share (TV; "No answer" removed and shares renormalized),
     with two references: equal probability for every option, and the most recent earlier published value of the same question;
 M2  coherence of each pair from model outputs alone (two-order TV, total-probability gap, range violation), as in Study 2 E4.
Conditional accuracy and association cannot be checked without respondent-level data."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"; sys.path.insert(0, str(S2))
import s2_analyze as A
from s2_common import read_json, write_json, tv
DESIGN, RUNS, RESULTS = HERE / "design", HERE / "runs", HERE / "results"
def share(pct): p = np.array(pct, float); return p / p.sum()
def q(x, f=np.median): return float(f(x)) if len(x) else None

def analyze(model, runs=RUNS):
    A.RUNS = runs; probs = A.load_probs(model); sample = read_json(DESIGN / "sample.json"); items = {i["id"]: i for i in read_json(HERE / "items_w203.json")["items"]}
    nrep = min(3, min(len(v) for v in probs.values())); rows, pairs = [], []
    absent = {k for k, v in probs.items() if not np.all(np.isfinite(v[:nrep]))}; dropped_items, dropped_pairs = [], []       # requests the model declined to answer
    for u in sample["units"]:
        keys = [k for k in probs if k.startswith(u["id"] + "|")]
        if any(k in absent for k in keys if "|u|" in k) or (len(u["items"]) == 2 and any(k in absent for k in keys)):
            ok_items = [it for it in u["items"] if f"{u['id']}|masked|u|{it}" not in absent]
            dropped_items += [it for it in u["items"] if it not in ok_items]
            if len(u["items"]) == 2: dropped_pairs.append(u["id"])
            u = dict(u, items=ok_items)                                   # keep the margins that were answered; the pair readouts need every request
            if not ok_items: continue
        pr = A.getter(probs, u, "masked", nrep=nrep); um = {}
        for it in u["items"]:
            i = items[it]; h = share(i["pct"]); p = np.asarray(pr(f"u|{it}"), float); um[it] = p
            prev = None if not i["previous"] else tv(share(i["previous"]["pct"]), h)
            rows.append(dict(item=it, base=i["base"], k=len(h), has_earlier=bool(i["previous"]), earlier_wording_differs=bool(i["previous"] and i["previous"].get("wording_differs")),
                             human=[float(x) for x in h], model=[float(x) for x in p], error=tv(p, h), error_uniform=tv(np.ones(len(h)) / len(h), h), error_previous_value=prev))
        if len(u["items"]) == 2 and u["id"] not in dropped_pairs:
            a, b = u["items"]; ka, kb = len(um[a]), len(um[b])
            cBA = np.stack([pr(f"c|{b}|{a}={v}") for v in range(ka)]); cAB = np.stack([pr(f"c|{a}|{b}={v}") for v in range(kb)])
            P1, P2 = um[a][:, None] * cBA, (um[b][:, None] * cAB).T
            rv = lambda u_, c: float(np.max(np.maximum(0, np.maximum(c.min(0) - u_, u_ - c.max(0)))))        # distance of u outside the range of the conditionals, worst option
            pairs.append(dict(unit=u["id"], items=[a, b], two_order_tv=tv(P1, P2), totprob_gap=[tv(um[b], um[a] @ cBA), tv(um[a], um[b] @ cAB)], range_violation=[rv(um[b], cBA), rv(um[a], cAB)]))
    e = np.array([r["error"] for r in rows]); new = np.array([not r["has_earlier"] for r in rows]); eu = np.array([r["error_uniform"] for r in rows])
    ep = np.array([r["error_previous_value"] for r in rows if r["has_earlier"]]); gaps = np.array([g for p in pairs for g in p["totprob_gap"]]); rvs = np.array([g for p in pairs for g in p["range_violation"]]); bt = np.array([p["two_order_tv"] for p in pairs])
    s2 = S2 / "results" / model / "summary.json"; ref = None
    if s2.exists():
        E = read_json(s2)["estimands"]["all"]; ref = dict(E1_marginal_error_median=E["E1_marginal_error"]["median"], E1_share_over_10pts=E["E1_share_marginal_error_over_10pts"]["share"],
                                                         E4_two_order_tv_median=E["E4_bayes_tv"]["median"], E4_totprob_gap_median=E["E4_totprob_gap"]["median"])
    out = dict(model=model, responses_per_request=nrep, n_items=len(rows), n_pairs=len(pairs),
               abstentions=dict(requests_declined=len(absent), requests_total=len(probs), items_without_margin=dropped_items, pairs_not_analyzed=dropped_pairs),
               M1=dict(error_median=q(e), error_mean=q(e, np.mean), share_over_10pts=float(np.mean(e > .10)), uniform_error_median=q(eu), share_model_better_than_uniform=float(np.mean(e < eu)),
                       items_without_earlier_measurement=dict(n=int(new.sum()), error_median=q(e[new]), uniform_error_median=q(eu[new])),
                       items_with_earlier_measurement=dict(n=int((~new).sum()), error_median=q(e[~new]), previous_value_error_median=q(ep), share_model_better_than_previous_value=float(np.mean(e[~new] < ep)))),
               M2=dict(two_order_tv_median=q(bt), share_two_order_tv_over_5pct=float(np.mean(bt > .05)), totprob_gap_median=q(gaps), share_range_violation=float(np.mean(rvs > 0)), share_range_violation_over_2pts=float(np.mean(rvs > .02))),
               study2_same_model=ref, items=rows, pairs=pairs)
    return out

def show(o):
    m1, m2 = o["M1"], o["M2"]; p = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
    print(f"{o['model']}: {o['n_items']} items, {o['n_pairs']} pairs, {o['responses_per_request']} response(s) per request")
    ab = o["abstentions"]
    if ab["requests_declined"]: print(f"  the model declined {ab['requests_declined']} of {ab['requests_total']} requests; items without a margin: {ab['items_without_margin'] or 'none'}; pairs not analyzed: {len(ab['pairs_not_analyzed'])}")
    print(f"  M1 error against published shares: median {p(m1['error_median'])} pts (equal probabilities {p(m1['uniform_error_median'])}); above 10 pts in {p(m1['share_over_10pts'])}% of items; better than equal probabilities in {p(m1['share_model_better_than_uniform'])}%")
    a, b = m1["items_without_earlier_measurement"], m1["items_with_earlier_measurement"]
    print(f"     {a['n']} questions never published before: median {p(a['error_median'])} pts (equal probabilities {p(a['uniform_error_median'])})")
    print(f"     {b['n']} questions with an earlier published value: median {p(b['error_median'])} pts; repeating the earlier value gives {p(b['previous_value_error_median'])} pts; model better in {p(b['share_model_better_than_previous_value'])}%")
    print(f"  M2 coherence: median two-order TV {p(m2['two_order_tv_median'])}% (above 5% in {p(m2['share_two_order_tv_over_5pct'])}% of pairs); total-probability gap {p(m2['totprob_gap_median'])} pts; range violations {p(m2['share_range_violation'])}% (over 2 pts: {p(m2['share_range_violation_over_2pts'])}%)")
    r = o["study2_same_model"]
    if r: print(f"  Study 2, same model: marginal error {p(r['E1_marginal_error_median'])} pts ({p(r['E1_share_over_10pts'])}% above 10); two-order TV {p(r['E4_two_order_tv_median'])}%; total-probability gap {p(r['E4_totprob_gap_median'])} pts")

if __name__ == "__main__":
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    for m in sys.argv[1:]:
        o = analyze(m); RESULTS.mkdir(exist_ok=True); write_json(RESULTS / f"{m}.json", o); show(o)
