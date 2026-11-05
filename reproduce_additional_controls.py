"""Rebuild positive-case source controls and the financial order comparison."""

from pathlib import Path
import argparse, json, numpy as np
from reproduce_primary import collect, check, equal
from additional_controls_core import run

HERE = Path(__file__).resolve().parent


def main(data_dir, output):
    z = json.loads((HERE / "evidence/additional_control_inputs.json").read_text())
    old = json.loads((HERE / "evidence/primary_inputs.json").read_text())["cases"]
    pair = next(x for x in old if x["id"] == "49")
    fin = next(x for x in old if x["id"] == "65")
    pr, pe = collect(pair, data_dir)
    fr, fe = collect(fin, data_dir)
    vv = []
    for q in z["queries"]:
        opts = z["catalog"][q["target"]]["options"]
        vals = []
        inst = q["payload"]["questions"]["answer"]["instructions"]
        check(
            inst["survey_item_id"]
            not in [
                k["survey_item_id"] for k in q["payload"]["state"]["known_answers"]
            ],
            "Leak",
        )
        for c in z["cached"][q["key"]]:
            check(c["request"] == q["payload"], "Request changed")
            o = c["response"]
            check(o["model"] == "jev-1.14.0", "Model changed")
            p = o["answers"]["answer"]["probabilities"]
            check(set(p) == set(opts), "Labels")
            a = np.array([p[x] for x in opts])
            check(
                np.isfinite(a).all()
                and (a >= 0).all()
                and (a <= 1).all()
                and abs(a.sum() - 1) <= 0.01000001,
                "Probabilities",
            )
            vals.append(a / a.sum())
        check(len(vals) == 3, "Repeat count")
        vv.append(vals)
    check(len(vv) == 24, "Request count")
    res = run(z["queries"], np.array(vv), pr, pe, fr, fe)

    def compare(a, b, path=""):
        if isinstance(a, dict):
            for k, v in a.items():
                compare(v, b[k], path + "/" + k)
        elif isinstance(a, (list, int, float)):
            try:
                equal(a, b, path)
            except (TypeError, ValueError):
                check(a == b, path)
        else:
            check(a == b, path)

    compare(res, z["expected"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "positive_source_order_rebuilt.json").write_text(
        json.dumps(res, indent=2) + "\n"
    )
    print(
        "All72responses,public cohort/splits,points,bootstrap ranges and collected-output spans rebuilt.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.data_dir, a.output)
