"""Post hoc (not in PROTOCOL.md): 95% intervals for the Study 2 summaries that resample TASKS.
  python3 cluster_ci.py [<model> ...]        default: jev kev-27b openjev-27b; results are merged into cluster_ci.json
The frozen s2_analyze.py computes its intervals by resampling the listed values one by one: the two directions of a pair,
the six orders of a triple and the items of a task are drawn separately. Values from one task are not independent, so the
report uses the intervals computed here instead: tasks are drawn with replacement within task type (triples, binary pairs,
multi-category pairs; 2,000 draws) and every summary is recomputed by the frozen summarize() on each draw. Point estimates
are those of the frozen analysis and are checked to agree. Also written: the range of each summary when one survey wave
at a time is left out (tasks from one wave share respondents), and task-level intervals for the request-wording summaries."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "revision_study3_postrelease"))
import x_analyze                                   # sets the data location and removes declined requests; imports the frozen code
import s2_analyze as A
from s2_common import DESIGN, RESULTS, read_json, write_json
B = 2000
def value(d): return None if d is None else d.get("median", d.get("share", d.get("slope")))
def point(units, res, per_rep):
    b = A.B_UNITS; A.B_UNITS = 1
    try: return {k: value(v) for k, v in A.summarize(units, res, per_rep, np.random.default_rng(0))["all"].items()}
    finally: A.B_UNITS = b
def run(model):
    sample = read_json(DESIGN / "sample.json"); S = read_json(RESULTS / model / "summary.json"); res = read_json(RESULTS / model / "units.json")
    units = [u for u in sample["units"] if u["id"] in res]; probs = A.load_probs(model); nrep = S["repeats_used"]; r0 = np.random.default_rng(0)
    per_rep = [{u["id"]: A.unit_readouts(u, A.getter(probs, u, "masked", rep=min(k, nrep - 1)), r0, heavy=False) for u in units} for k in range(3)]
    base = point(units, res, per_rep); frozen = {k: value(v) for k, v in S["estimands"]["all"].items()}
    bad = [k for k in frozen if frozen[k] is not None and abs(frozen[k] - base[k]) > 1e-9]
    assert not bad, f"point estimates differ from the frozen summary: {bad}"
    rng = np.random.default_rng(20261213); strata = {t: [u for u in units if u["id"][0] == t] for t in "TBM"}; draws = {k: [] for k in base}
    for b in range(B):
        uu, rr, pp = [], {}, [{}, {}, {}]
        for t, us in strata.items():
            for n, j in enumerate(rng.integers(0, len(us), len(us))):
                u = us[j]; nid = f"{u['id']}~{n}"; uu.append(dict(u, id=nid)); rr[nid] = res[u["id"]]
                for k in range(3): pp[k][nid] = per_rep[k][u["id"]]
        for k, v in point(uu, rr, pp).items():
            if v is not None: draws[k].append(v)
    ci = {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in draws.items() if len(v) == B}
    waves = sorted({u["wave"] for u in units}); loo = {k: [] for k in base}
    for w in waves:
        keep = [u for u in units if u["wave"] != w]
        for k, v in point(keep, {u["id"]: res[u["id"]] for u in keep}, [{u["id"]: p[u["id"]] for u in keep} for p in per_rep]).items():
            if v is not None: loo[k].append(v)
    loo = {k: [float(min(v)), float(max(v))] for k, v in loo.items() if len(v) == len(waves)}
    # request wording: one row per requested probability, resampled by pair
    rows = {}
    for uid in sample["substudy"]["prompt_variant_pairs"]:
        keys = sorted(k.split("|", 2)[2] for k in probs if k.startswith(uid + "|masked|"))
        if not keys or not all(f"{uid}|{v}|{k}" in probs for k in keys for v in A.VARIANT_NAMES): continue
        for key in keys:
            m = {v: float(probs[f"{uid}|{v}|{key}"][:3].mean(0)[0]) for v in A.VARIANT_NAMES}; rep = probs[f"{uid}|masked|{key}"][:3, 0]
            rows.setdefault(uid, []).append(dict(variant_range=max(m.values()) - min(m.values()), repeat_range=float(rep.max() - rep.min()),
                                                 abs_reversed_minus_masked=abs(m["reversed"] - m["masked"]), abs_named_minus_masked=abs(m["named"] - m["masked"])))
    pv = {}
    if rows:
        ids = sorted(rows); names = list(rows[ids[0]][0])
        for nm in names:
            assert abs(np.median([r[nm] for i in ids for r in rows[i]]) - S["substudies"]["prompt_variants"][nm]["median"]) < 1e-9, nm
            bs = [np.median([r[nm] for j in rng.integers(0, len(ids), len(ids)) for r in rows[ids[j]]]) for _ in range(B)]
            pv[nm] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    return dict(draws=B, resampled="tasks, with replacement, within task type", n_tasks={t: len(us) for t, us in strata.items()}, estimands=ci,
                leave_one_wave_out=dict(n_waves=len(waves), min_max=loo), prompt_variants=pv)
if __name__ == "__main__":
    out = HERE / "cluster_ci.json"; old = read_json(out) if out.exists() else {}
    for m in (sys.argv[1:] or ["jev", "kev-27b", "openjev-27b"]):
        old[m] = run(m); e = old[m]["estimands"]; print(m, "conditional beats separate:", [round(100 * x, 1) for x in e["E2_share_conditional_beats_separate_L2"]], "| E1 median:", [round(100 * x, 1) for x in e["E1_marginal_error"]])
    write_json(out, old)
