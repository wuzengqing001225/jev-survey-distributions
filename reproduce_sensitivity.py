"""Rebuild the fixed order and source-cue sensitivity comparisons."""

from pathlib import Path
import argparse, json, numpy as np
from reproduce_validation import inputs, check, equal
from sensitivity_core import run

HERE = Path(__file__).resolve().parent


def main(data_dir, output):
    cases = json.loads((HERE / "evidence/validation_inputs.json").read_text())["cases"]
    race = next(x for x in cases if x["kind"] == "new")
    work = next(x for x in cases if x["kind"] == "context")
    ref, ev, _ = inputs(race, data_dir)
    _, we, _ = inputs(work, data_dir)
    z = json.loads((HERE / "evidence/sensitivity_inputs.json").read_text())
    qs = z["queries"]
    vv = []
    for q in qs:
        opts = z["catalog"][q["target"]]["options"]
        vals = []
        inst = q["payload"]["questions"]["answer"]["instructions"]
        known = q["payload"]["state"]["known_answers"]
        check(
            inst["survey_item_id"] not in [x["survey_item_id"] for x in known],
            "Target answer leakage",
        )
        check(
            list(q["payload"]["questions"]["answer"]["criteria"]) == opts,
            "Prompt labels changed",
        )
        for cached in z["cached"][q["key"]]:
            check(cached["request"] == q["payload"], "Request changed")
            resp = cached["response"]
            check(resp["model"] == "jev-1.14.0", "Wrong model")
            p = resp["answers"]["answer"]["probabilities"]
            check(set(p) == set(opts), "Bad labels")
            v = np.array([p[o] for o in opts])
            check(
                np.isfinite(v).all()
                and (v >= 0).all()
                and (v <= 1).all()
                and abs(v.sum() - 1) <= 0.01000001,
                "Bad vector",
            )
            vals.append(v / v.sum())
        check(len(vals) == 3, "Missing repeats")
        vv.append(vals)
    check(len(qs) == 32, "Missing requests")
    res = run(qs, np.array(vv), ref, ev, we)
    keys = [
        "race_losses",
        "race_arm_gains",
        "race_arm_gains95",
        "race_gain_spans",
        "workplace_gains",
        "workplace_gain95",
        "workplace_gain_spans",
        "reference_A",
        "human_joint8",
        "race_joint_trees",
        "race_TV_to_human",
        "forward_reverse_TV",
    ]
    for k in keys:
        equal(res[k], z["expected"][k], k)
    for k, v in res["primary_contrasts"].items():
        for m, x in v.items():
            equal(x, z["expected"]["primary_contrasts"][k][m], k + "/" + m)
    for i, r in enumerate(res["whole_repeats"]):
        for k, v in r.items():
            equal(v, z["expected"]["whole_repeats"][i][k], "Whole repeat " + k)
    # An independent direct-record calculation for every Race arm verifies
    # the flattened pattern order, score sign and both same-frame baselines.
    w = ev[:, 0]
    label = (4 * ev[:, 2] + 2 * ev[:, 3] + ev[:, 4]).astype(int)
    losses = []
    for joint in np.array(res["race_joint_trees"]):
        losses.append(
            float(np.average(1 + joint @ joint - 2 * joint[label], weights=w))
        )
    equal(losses, res["race_losses"], "Independent record scores")
    equal(
        [losses[0] - losses[1], losses[0] - losses[2], losses[3] - losses[4]],
        res["race_arm_gains"],
        "Independent arm gains",
    )
    res.update(
        new_API_calls=0,
        bootstrap_draws_replayed=5000,
        validation="Public raw hashes/splits/cohorts and all32cached requests,means,points,ranges and output spans match;no private row selectors or API/config imports.",
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "targeted_sensitivity_rebuilt.json").write_text(
        json.dumps(res, indent=2) + "\n"
    )
    print(
        "Targeted96-call controls rebuilt from public CSVs and sanitized cache;all frozen numerical results match.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.data_dir, a.output)
