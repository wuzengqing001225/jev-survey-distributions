"""Reconstruct the post hoc equal-margin joint comparison for four fixed pairs."""

from pathlib import Path
import argparse
import itertools
import json
import numpy as np
from reproduce_primary import collect, table, roots, vectors, parse_joint, joint_arms, loss, read, equal
from distribution_diagnostics import arrays

HERE = Path(__file__).resolve().parent
NBOOT = 5000
SEED = 20261026


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for case in read(HERE / "evidence/primary_inputs.json")["cases"]:
        if case["id"] not in ["49", "50"]:
            continue
        ref, ev = collect(case, data_dir)
        m = len(case["targets"])
        u, q = parse_joint(case, vectors(case))
        r = roots(ref, np.arange(len(ref)), m)
        h = table(ev, np.arange(len(ev)), m)
        p = joint_arms(r, u, q)
        cells = p.reshape(m, 3, 2, 2)
        equal(cells[:, 1].sum(-1), cells[:, 2].sum(-1), "A margins differ")
        equal(cells[:, 1].sum(-2), cells[:, 2].sum(-2), "B margins differ")
        scores = loss(p, h)
        gain = scores[:, 1] - scores[:, 2]
        # Independent respondent-level score calculation verifies the cell score.
        for j in range(m):
            valid = (ev[:, 2] >= 0) & (ev[:, 3 + j] >= 0)
            labels = (2 * ev[valid, 2] + ev[valid, 3 + j]).astype(int)
            outcomes = np.eye(4)[labels]
            direct = ((p[j, 1] - outcomes) ** 2).sum(-1) - ((p[j, 2] - outcomes) ** 2).sum(-1)
            equal(np.average(direct, weights=ev[valid, 0]), gain[j], "Respondent score differs")
        rng = np.random.default_rng(SEED)
        boot = []
        for start in range(0, NBOOT, 100):
            ri = rng.integers(0, len(ref), size=(100, len(ref)))
            ei = rng.integers(0, len(ev), size=(100, len(ev)))
            pp = joint_arms(roots(ref, ri, m), u, q)
            ss = loss(pp, table(ev, ei, m))
            boot.extend(ss[..., 1] - ss[..., 2])
        boot = np.asarray(boot)
        intervals = np.quantile(boot, [0.025, 0.975], axis=0).T
        cached, _ = arrays(case)
        ranges = []
        for j, target in enumerate(case["targets"]):
            qs = [next(x for x in case["queries"] if x["target"] == target and x["mode"] == a) for a in range(2)]
            variants = np.array([np.stack(x) for x in itertools.product(*(cached[z["key"]] for z in qs))])
            pp = joint_arms(np.broadcast_to(r[j], (len(variants), 2)), np.broadcast_to(u[j], (len(variants), 2)), variants)
            ss = loss(pp, np.broadcast_to(h[j], (len(variants), 4)))
            gg = ss[:, 1] - ss[:, 2]
            ranges.append([float(gg.min()), float(gg.max())])
        results.append({
            "source": case["id"], "wave": case["wave"],
            "summary": {"gain": float(gain.mean()), "respondent_interval95": np.quantile(boot.mean(-1), [0.025, 0.975]).tolist(), "collected_output_range": np.mean(ranges, axis=0).tolist()},
            "pairs": [{"target": target, "gain": float(gain[j]), "respondent_interval95": intervals[j].tolist(), "collected_output_range": ranges[j]} for j, target in enumerate(case["targets"])],
        })
    result = {"comparison": "K=r(A)m(B) versus J1=r(A)q(B|A), m(B)=sum_A r(A)q(B|A)",
              "scope": "Post hoc, same fixed cases and probabilities; both predicted margins agree; no human target labels fit a forecast",
              "respondent_resamples": NBOOT, "seed": SEED, "model_calls": 0, "cases": results}
    (output / "matched_mean_pairs_rebuilt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.output)
