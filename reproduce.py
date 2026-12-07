"""Reconstruct the manuscript tables and optional figures without live inference."""

from pathlib import Path
import csv
import argparse, json, os, subprocess, sys
import numpy as np
from verify_release import verify

HERE = Path(__file__).resolve().parent


def compare(actual, expected, path="result"):
    if isinstance(expected, dict):
        for k, v in expected.items():
            compare(actual[k], v, path + "/" + k)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError(path + " length")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, path + "/" + str(i))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not np.isclose(actual, expected, atol=1e-10, rtol=0):
            raise AssertionError(path + " numerical mismatch")
    elif actual != expected:
        raise AssertionError(path + " mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder containing the five external survey-wave directories.",
    )
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--figures", action="store_true")
    args = p.parse_args()
    verify()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.data_dir.is_dir():
        p.error("The external human_resp directory does not exist.")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    scripts = [
        "reproduce_primary.py",
        "reproduce_frequency.py",
        "reproduce_validation.py",
        "distribution_diagnostics.py",
        "matched_mean_pairs.py",
        "information_bounds.py",
        "reproduce_sensitivity.py",
        "association_intervals.py",
        "reproduce_additional_controls.py",
        "order_compatibility.py",
    ]
    for name in scripts:
        subprocess.run(
            [
                sys.executable,
                str(HERE / name),
                "--data-dir",
                str(args.data_dir.resolve()),
                "--output",
                str(out),
            ],
            check=True,
            env=env,
        )
    primary = json.loads((out / "main_table_rebuilt.json").read_text())
    with (out / "main_brier_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "input_block",
                "gain",
                "respondent_low95",
                "respondent_high95",
                "evaluation_rows",
            ]
        )
        for row in primary["cases"]:
            writer.writerow(
                [row["id"], row["gain"], *row["range95"], row["evaluation_rows"]]
            )
    frequency = json.loads((out / "fidelity_raw_rebuilt.json").read_text())
    with (out / "generator_fidelity.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["input_block", "target", "separate_TV", "conditional_TV", "Brier_gain"]
        )
        for row in frequency["generator_fidelity"]:
            writer.writerow(
                [
                    row["source"],
                    row["target"],
                    *row["joint_TV_independent_conditional"],
                    row["original_Brier_gain"],
                ]
            )
    ref = json.loads((HERE / "evidence/reference_results.json").read_text())
    for name, expected in ref.items():
        actual = json.loads((out / (name + ".json")).read_text())
        compare(actual, expected, name)
    if args.figures:
        from distribution_diagnostics import make_figures
        from association_intervals import plot

        figures = out / "figures"
        figures.mkdir(exist_ok=True)
        make_figures(
            json.loads((out / "distribution_diagnostics.json").read_text()), figures
        )
        plot(json.loads((out / "association_intervals.json").read_text()), figures)
    status = {
        "version": "1.0.0",
        "all_reconstruction_checks_passed": True,
        "external_survey_data_used": True,
        "model_API_calls": 0,
        "new_model_observations": 0,
        "reference_result_tolerance": 1e-10,
        "figures_generated": args.figures,
        "tables_and_diagnostics": [x.stem for x in out.glob("*.json")],
    }
    (out / "reproduction_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
        "Reproduction complete. All retained reference checks passed. No model API was called."
    )


if __name__ == "__main__":
    main()
