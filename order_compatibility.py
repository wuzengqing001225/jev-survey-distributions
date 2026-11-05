"""Compare completion orders without linked human target-answer labels."""

from pathlib import Path
import argparse, itertools, json, numpy as np
from sensitivity_core import race_trees, combinations

HERE = Path(__file__).resolve().parent


def check_case(export, family):
    qs = export["queries"]
    src = []
    for q in qs:
        if q["family"] == family and q["frame"] == "rich":
            opts = export["catalog"][q["target"]]["options"]
            v = []
            for c in export["cached"][q["key"]]:
                a = np.array(
                    [
                        c["response"]["answers"]["answer"]["probabilities"][o]
                        for o in opts
                    ]
                )
                v.append(a / a.sum())
            src.append(v)
    src = np.array(src)
    assert src.shape == (12, 3, 2)
    root = np.array(
        export["expected"]["reference_A"]
        if family == "race"
        else export["expected"]["finance2_reference_A"]
    )
    v = src.mean(1)
    pp = race_trees(root, v)
    D = float(abs(pp[1] - pp[2]).sum() / 2)
    perA = (
        abs(pp[1].reshape(2, 2, 2) - pp[2].reshape(2, 2, 2)).sum((1, 2)) / 2 / root
    ).tolist()
    assert abs(D - root @ np.array(perA)) < 1e-12
    lo, hi = 1.0, 0.0
    fc = combinations(src[4:8])
    rc = combinations(src[8:12])
    for shared in combinations(src[:4]):
        f = np.concatenate([np.broadcast_to(shared, (81, 4, 2)), fc], axis=1)
        rv = np.concatenate(
            [
                np.broadcast_to(shared, (81, 4, 2)),
                np.broadcast_to(v[4:8], (81, 4, 2)),
                rc,
            ],
            axis=1,
        )
        pf = race_trees(root, f)[:, 1]
        pr = race_trees(root, rv)[:, 2]
        dd = abs(pf[:, None, :] - pr[None, :, :]).sum(-1) / 2
        lo = min(lo, float(dd.min()))
        hi = max(hi, float(dd.max()))
    whole = []
    for j in range(3):
        p = race_trees(root, src[:, j])
        whole.append(float(abs(p[1] - p[2]).sum() / 2))
    expected = (
        export["expected"]["forward_reverse_TV"]
        if family == "race"
        else export["expected"]["finance2"]["order_TV"]
    )
    assert abs(D - expected) < 1e-10
    return {
        "case": "Race" if family == "race" else "Finance2",
        "reference_A": root.tolist(),
        "conditional_order_TV_each_A": perA,
        "population_weighted_order_TV": D,
        "collected_output_TV_span": [lo, hi],
        "three_whole_repeat_TVs": whole,
        "at_least_one_path_TV_error_lower_bound": D / 2,
    }


def run(output):
    a = json.loads((HERE / "evidence/sensitivity_inputs.json").read_text())
    b = json.loads((HERE / "evidence/additional_control_inputs.json").read_text())
    z = {
        "cases": [check_case(a, "race"), check_case(b, "finance2")],
        "scope": "No linked human B/C validation labels read. Conditional discrepancies use only cached model probabilities. Population-weighted discrepancies additionally use the supplied empirical A marginal. Finite-output spans are descriptive,not future-model intervals.",
        "mathematics": "For any common target H,TV(P,H)+TV(Q,H)>=TV(P,Q);at least one path has error>=D/2. Both paths within tolerance epsilon requires D<=2epsilon. One accurate chosen path need not agree with an inaccurate alternative;small D does not prove either accurate.",
        "new_API_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "order_compatibility.json").write_text(json.dumps(z, indent=2) + "\n")
    print(json.dumps(z, indent=2))
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.output)
