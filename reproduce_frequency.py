"""Rebuild human frequency bands and anchored-pair distribution errors."""

from pathlib import Path
import argparse, json
import numpy as np
from reproduce_primary import (
    read,
    collect,
    vectors,
    check,
    equal,
    roots,
    table,
    joint_arms,
)

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=HERE / "evidence/primary_inputs.json")
    args = p.parse_args()
    assets = read(args.assets)
    expected = read(HERE / "evidence/frequency_reference.json")
    byid = {c["id"]: c for c in assets["cases"]}
    outcomes = []
    generator = []
    for ident in ["49", "50", "55"]:
        case = byid[ident]
        ref, ev = collect(case, args.data_dir)
        v = vectors(case)
        w = ev[:, 0]
        nums = []
        dens = []
        qq = []
        m = len(case["targets"])
        for query in case["queries"]:
            j = case["targets"].index(query["target"])
            mask = (ev[:, 2] >= 0) & (ev[:, 3 + j] >= 0)
            if case["kind"] == "sex":
                level = query["level"]
                if level in ["X", "XA"]:
                    mask &= ev[:, 1] == query["x"]
                if level == "XA":
                    mask &= ev[:, 2] == query["a"]
            else:
                level = "P" if query["mode"] == "unconditional" else "A"
                if level == "A":
                    mask &= ev[:, 2] == query["mode"]
            den = w * mask
            dens.append(den)
            nums.append(den * (ev[:, 3 + j] == 0))
            qq.append(v[query["key"]][0])
        num, den, q = np.stack(nums, 1), np.stack(dens, 1), np.array(qq)
        n = len(ev)
        h = num.sum(0) / den.sum(0)
        psi = (num - h * den) / den.mean(0)
        se = np.sqrt((psi * psi).sum(0) / (n * (n - 1)))
        rng = np.random.default_rng(20261101 + int(case["wave"][1:]))
        maxs = []
        for start in range(0, 5000, 100):
            ii = rng.integers(0, n, size=(100, n))
            hb = num[ii].sum(1) / den[ii].sum(1)
            check(np.isfinite(hb).all(), "Empty bootstrap group")
            maxs.extend(np.max(np.abs(hb - h) / se, axis=1))
        crit = float(np.quantile(maxs, 1 - 0.05 / 3, method="higher"))
        exp = next(z for z in expected["waves"] if z["wave"] == case["wave"])
        equal(crit, exp["critical_max_standardized_error"], "Raw critical value")
        lo = np.maximum(0, h - crit * se)
        hi = np.minimum(1, h + crit * se)
        bounds = np.stack(
            [
                np.maximum(np.maximum(lo - q, q - hi), 0),
                np.maximum(np.abs(lo - q), np.abs(hi - q)),
            ],
            1,
        )
        for j, c in enumerate(exp["coordinate_details"]):
            equal(h[j], c["human_first"], "Raw human mean")
            equal(se[j], c["ratio_se"], "Raw ratio SE")
            equal(q[j], c["model_first"], "Raw cached probability")
            equal(
                bounds[j],
                c["simultaneous_absolute_error_bounds"],
                "Raw simultaneous bounds",
            )
        outcomes.append(
            {
                "source": ident,
                "wave": case["wave"],
                "coordinates": len(q),
                "critical": crit,
                "all_mean_SE_model_and_bound_checks": True,
            }
        )
        if case["kind"] == "joint":
            # Fixed four already evaluated pairs, all cells retained.
            from reproduce_primary import parse_joint

            u, cq = parse_joint(case, v)
            ra = roots(ref, np.arange(len(ref)), m)
            human = table(ev, np.arange(len(ev)), m)
            pred = joint_arms(ra, u, cq)
            for j, t in enumerate(case["targets"]):
                p0, p1 = pred[j, 0], pred[j, 2]
                hh = human[j]
                generator.append(
                    {
                        "source": ident,
                        "target": t,
                        "original_Brier_gain": case["expected"]["pairs"][j]["gain"],
                        "human_joint": hh.tolist(),
                        "independent_joint": p0.tolist(),
                        "conditional_joint": p1.tolist(),
                        "joint_TV_independent_conditional": [
                            float(abs(p0 - hh).sum() / 2),
                            float(abs(p1 - hh).sum() / 2),
                        ],
                        "maximum_cell_error_independent_conditional": [
                            float(abs(p0 - hh).max()),
                            float(abs(p1 - hh).max()),
                        ],
                    }
                )
        print(ident, "raw26-coordinate ranges replayed", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fidelity_raw_rebuilt.json").write_text(
        json.dumps(
            {
                "simultaneous": outcomes,
                "generator_fidelity": generator,
                "stage": "Original range reproduction plus post-hoc descriptive full-generator readout",
                "new_API_calls": 0,
                "new_fits": 0,
                "descriptive_readout_no_new_intervals_or_acceptance": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
