"""Compute the retained association readouts and classical identification bounds."""

from pathlib import Path
import argparse, itertools, json, csv
import numpy as np
from reproduce_primary import collect, table, read, equal
from distribution_diagnostics import arrays, odds, variants

HERE = Path(__file__).resolve().parent


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    old = read(HERE / "evidence/primary_inputs.json")["cases"]
    d = read(output / "distribution_diagnostics.json")
    rows = []
    labels = [
        "Corporate profit",
        "Government size",
        "Federal health coverage",
        "Labor unions",
        "Retirement account",
        "Medical-bill debt",
        "Public education",
        "Political division",
        "Parenting similarity",
        "Workplace similarity",
    ]
    for c in old:
        if c["kind"] not in ["same_mean", "joint", "sex"]:
            continue
        _, ev = collect(c, data_dir)
        m = len(c["targets"])
        hh = table(ev, np.arange(len(ev)), m, c["kind"] == "sex")
        vs, _ = arrays(c)
        for j, t in enumerate(c["targets"]):
            if c["kind"] == "sex":
                h = hh[j]
                human = h.sum(0)
                jointXA = h.sum(-1)
                qs = [
                    next(
                        q
                        for q in c["queries"]
                        if q["target"] == t
                        and q["level"] == "XA"
                        and q["x"] == x
                        and q["a"] == a
                    )
                    for x, a in itertools.product(range(2), repeat=2)
                ]
                vv = np.stack([vs[q["key"]] for q in qs])
                allv = variants(vv).reshape(-1, 2, 2, 2)
                model = (jointXA[..., None] * vv.mean(1).reshape(2, 2, 2)).sum(0)
                varied = (jointXA[None, ..., None] * allv).sum(1)
                scope = "AB pooled over sex, using evaluation X,A composition; descriptive reconstruction, not an A-only generator"
            else:
                human = hh[j].reshape(2, 2)
                ha = human.sum(-1)
                qs = [
                    next(
                        q
                        for q in c["queries"]
                        if q["target"] == t
                        and (
                            q.get("option_index") == a
                            if c["kind"] == "same_mean"
                            else q.get("mode") == a
                        )
                    )
                    for a in range(2)
                ]
                vv = np.stack([vs[q["key"]] for q in qs])
                model = ha[:, None] * vv.mean(1)
                varied = ha[None, :, None] * variants(vv)
                scope = "AB; model OR depends only on q(B|A), A weights cancel"
            vr = varied[:, 0, 0] * varied[:, 1, 1] / (varied[:, 0, 1] * varied[:, 1, 0])
            ho = odds(human)
            mo = odds(model)
            rows.append(
                {
                    "case": c["wave"] + " " + labels[len(rows)],
                    "source": c["id"],
                    "target": t,
                    "human_OR": ho,
                    "model_OR": mo,
                    "model_OR_span": [float(vr.min()), float(vr.max())],
                    "human_log_OR": float(np.log(ho)),
                    "model_log_OR": float(np.log(mo)),
                    "human_table": human.tolist(),
                    "model_table": model.tolist(),
                    "scope": scope,
                }
            )
    for t in d["triples"]:
        r = t["association"][0]
        ho = r["human_OR"]
        mo = r["sequential_OR"]
        rows.append(
            {
                "case": t["name"],
                "source": t["task"]["source"],
                "target": "BC",
                "human_OR": ho,
                "model_OR": mo,
                "model_OR_span": r["sequential_OR_collected_span"],
                "human_log_OR": float(np.log(ho)),
                "model_log_OR": float(np.log(mo)),
                "human_table": t["human_BC"],
                "model_table": t["predicted_BC_independent_sequential"][1],
                "scope": "BC pooled over A; sequential generation with reference A, unlike pair AB comparison",
            }
        )
    assert len(rows) == 13
    bounds = []
    for t in d["triples"]:
        h = np.array(t["human_joint8"]).reshape(2, 2, 2)
        bc = h.sum(0)
        b = bc[0].sum()
        c = bc[:, 0].sum()
        a = h.sum((1, 2))
        b_a = h.sum(2)[:, 0] / a
        c_a = h.sum(1)[:, 0] / a
        lo = float(np.sum(a * np.maximum(0, b_a + c_a - 1)))
        hi = float(np.sum(a * np.minimum(b_a, c_a)))
        cia = float(np.sum(a * b_a * c_a))
        direct = sum(h[i, 0, :].sum() * h[i, :, 0].sum() / h[i].sum() for i in range(2))
        equal(cia, direct, "CIA algebra")
        assert lo - 1e-12 <= bc[0, 0] <= hi + 1e-12
        model = []
        for name, p in zip(
            ["separate", "sequential"], t["predicted_BC_independent_sequential"]
        ):
            p = np.array(p)
            pb = p[0].sum()
            pc = p[:, 0].sum()
            model.append(
                {
                    "rule": name,
                    "both": float(p[0, 0]),
                    "B": float(pb),
                    "C": float(pc),
                    "own_marginal_product": float(pb * pc),
                    "own_margin_frechet": [
                        float(max(0, pb + pc - 1)),
                        float(min(pb, pc)),
                    ],
                    "both_error_pp": float(100 * (p[0, 0] - bc[0, 0])),
                }
            )
        bounds.append(
            {
                "case": t["name"],
                "human_B": float(b),
                "human_C": float(c),
                "human_both": float(bc[0, 0]),
                "human_marginal_product": float(b * c),
                "human_margin_frechet": [float(max(0, b + c - 1)), float(min(b, c))],
                "human_AB_AC_conditional_frechet": [lo, hi],
                "human_AB_AC_CIA": cia,
                "models": model,
                "information_scope": "Human B/C margins, and especially human AB/AC tables, add information unavailable to original generators. Not equal-budget baselines; plug-in identification ranges, not sampling intervals.",
            }
        )
    z = {
        "posthoc": True,
        "associations": rows,
        "identification_bounds": bounds,
        "units": "13 heterogeneous readouts, overlapping selected tasks; not iid, not a task-rate sample. Human ORs are empirical point descriptions.",
        "new_API_calls": 0,
    }
    (output / "information_bounds.json").write_text(json.dumps(z, indent=2) + "\n")
    with (output / "all13_associations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "human_OR",
                "model_OR",
                "model_OR_low_observed",
                "model_OR_high_observed",
                "scope",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["case"],
                    r["human_OR"],
                    r["model_OR"],
                    *r["model_OR_span"],
                    r["scope"],
                ]
            )
    print(
        json.dumps(
            {
                "ORs": [
                    {k: r[k] for k in ["case", "human_OR", "model_OR"]} for r in rows
                ],
                "Finance2": bounds[1],
            },
            indent=2,
        )
    )
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.data_dir, a.output)
