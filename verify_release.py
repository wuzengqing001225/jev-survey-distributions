"""Check release integrity and cached hypothetical model requests,without human data."""

from pathlib import Path
import hashlib, json, math

HERE = Path(__file__).resolve().parent


def verify():
    m = json.loads((HERE / "manifest.json").read_text())
    for record in m["files"]:
        path = HERE / record["path"]
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise RuntimeError("Release file changed or missing: " + record["path"])
    groups = []
    for name in ["primary_inputs.json", "validation_inputs.json"]:
        groups.extend(json.loads((HERE / "evidence" / name).read_text())["cases"])
    for name in ["sensitivity_inputs.json", "additional_control_inputs.json"]:
        groups.append(json.loads((HERE / "evidence" / name).read_text()))
    observations = 0
    for group in groups:
        for q in group["queries"]:
            opts = group["catalog"][q["target"]]["options"]
            stored = group["cached"][q["key"]]
            if len(stored) != 3:
                raise RuntimeError("Expected three collected responses per request.")
            for item in stored:
                if item["request"] != q["payload"]:
                    raise RuntimeError(
                        "Cached request differs from its catalog request."
                    )
                response = item["response"]
                if response["model"] != "jev-1.14.0":
                    raise RuntimeError("Pinned model version mismatch.")
                prob = response["answers"]["answer"]["probabilities"]
                if set(prob) != set(opts):
                    raise RuntimeError("Option-label mismatch.")
                vals = [float(prob[o]) for o in opts]
                if (
                    not all(math.isfinite(v) and 0 <= v <= 1 for v in vals)
                    or abs(sum(vals) - 1) > 0.01000001
                ):
                    raise RuntimeError("Invalid probability vector.")
                observations += 1
    print(
        f"Release hashes and {observations} cached responses verified. No human CSV or model key was used."
    )
    return observations


if __name__ == "__main__":
    verify()
