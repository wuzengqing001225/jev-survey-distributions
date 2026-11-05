"""Rebuild historical-context and racial-attitude validation comparisons."""

from pathlib import Path
import argparse, csv, hashlib, itertools, json
import numpy as np

HERE = Path(__file__).resolve().parent
CELLS = list(itertools.product(range(2), repeat=3))


def read(p):
    return json.loads(p.read_text())


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def equal(a, b, msg):
    check(np.allclose(a, b, atol=1e-10, rtol=0), msg)


def ci(x, alpha=0.05):
    return np.quantile(x, [alpha / 2, 1 - alpha / 2], axis=0)


def kish(w):
    return float(w.sum() ** 2 / (w @ w))


def inputs(case, data_dir):
    raw = data_dir / ("American_Trends_Panel_" + case["wave"]) / "responses.csv"
    check(
        hashlib.sha256(raw.read_bytes()).hexdigest() == case["raw_sha256"],
        "Raw CSV hash mismatch",
    )
    n = case["raw_rows"]
    rank = sorted(
        range(n),
        key=lambda i: hashlib.sha256(
            f"{case['split_seed']}|{case['split_id']}|{case['raw_sha256']}:{i}".encode()
        ).hexdigest(),
    )
    refs = set(rank[: n // 2])
    catalog = case["catalog"]
    keys = case["cohort_keys"]
    reference = []
    evaluation = []
    with raw.open(encoding="utf-8-sig", newline="") as f:
        total = 0
        for i, row in enumerate(csv.DictReader(f)):
            total += 1
            if not all(row[k] in catalog[k]["options"] for k in keys):
                continue
            if case["kind"] == "context" and row["SEX"] not in ["Male", "Female"]:
                continue
            w = float(row["WEIGHT_" + case["wave"]])
            check(np.isfinite(w) and w > 0, "Bad survey weight")
            a = catalog[keys[0]]["options"].index(row[keys[0]])
            if i in refs:
                reference.append((w, a))
                continue
            x = ["Male", "Female"].index(row["SEX"]) if case["kind"] == "context" else 0
            b, c = [catalog[k]["options"].index(row[k]) for k in keys[1:]]
            evaluation.append((w, x, a, b, c))
    check(total == n, "Raw row count mismatch")
    ref, ev = np.array(reference), np.array(evaluation)
    check(
        len(ref) == case["expected"]["reference_people"]
        and len(ev) == case["expected"]["evaluation_people"],
        "Eligibility count mismatch",
    )
    vectors = []
    for q in case["queries"]:
        vals = []
        options = catalog[q["target"]]["options"]
        check(
            list(q["payload"]["questions"]["answer"]["criteria"]) == options,
            "Prompt options mismatch",
        )
        check(
            q["target"]
            not in [
                z.get("survey_item_id") for z in q["payload"]["state"]["known_answers"]
            ],
            "Target answer leaked",
        )
        for stored in case["cached"][q["key"]]:
            check(stored["request"] == q["payload"], "Cached request mismatch")
            obj = stored["response"]
            check(obj["model"] == "jev-1.14.0", "Wrong response model")
            prob = obj["answers"]["answer"]["probabilities"]
            check(set(prob) == set(options), "Response labels mismatch")
            v = np.array([prob[o] for o in options])
            check(
                np.isfinite(v).all()
                and (v >= 0).all()
                and (v <= 1).all()
                and abs(v.sum() - 1) <= 0.01000001,
                "Invalid probability",
            )
            vals.append(v / v.sum())
        check(len(vals) == 3, "Expected three original outputs")
        vectors.append(vals)
    return ref, ev, np.array(vectors)


def rebuild(case, data_dir):
    ref, ev, allv = inputs(case, data_dir)
    v = allv.mean(1)
    w = ev[:, 0]
    x, a, b, c = ev[:, 1:].astype(int).T
    e = case["expected"]
    rng = np.random.default_rng(20261102)
    out = {
        "kind": case["kind"],
        "reference_people": len(ref),
        "evaluation_people": len(ev),
        "evaluation_Kish": kish(w),
        "raw_reconstruction": True,
    }
    equal(out["evaluation_Kish"], e["evaluation_Kish"], "Kish mismatch")
    if case["kind"] == "context":
        deltas = []
        for framing in ["original", "explicit"]:
            ux = np.zeros((2, 2))
            qx = np.zeros((2, 2, 2))
            for qi, q in enumerate(case["queries"]):
                if q["framing"] != framing:
                    continue
                if q["level"] == "X":
                    ux[q["x"]] = v[qi]
                else:
                    qx[q["x"], q["a"]] = v[qi]
            deltas.append(2 * (ux[x, 1 - c] ** 2 - qx[x, a, 1 - c] ** 2))
        d = np.array(deltas)
        point = np.average(d, weights=w, axis=1)
        boot = []
        for _ in range(0, 5000, 100):
            ii = rng.integers(0, len(w), (100, len(w)))
            ww = w[ii]
            boot.extend(
                np.stack([(d[j, ii] * ww).sum(1) / ww.sum(1) for j in range(2)], 1)
            )
        boot = np.array(boot)
        equal(point, e["gains"], "Context points mismatch")
        equal(ci(boot), e["gain95"], "Context95 mismatch")
        equal(ci(boot, 0.025), e["gain97_5"], "Context97.5 mismatch")
        equal(
            ci(boot[:, 1] - boot[:, 0]),
            e["interaction95_secondary"],
            "Interaction mismatch",
        )
        out.update(
            gains=point.tolist(),
            gain95=ci(boot).tolist(),
            gain97_5=ci(boot, 0.025).tolist(),
            interaction95_secondary=ci(boot[:, 1] - boot[:, 0]).tolist(),
        )
    else:
        qb = np.empty((2, 2))
        qc = np.empty((2, 2))
        qbc = np.empty((2, 2, 2))
        for qi, q in enumerate(case["queries"]):
            aa, bb = q["a"], q["b"]
            if q["target"] == case["cohort_keys"][1]:
                qb[aa] = v[qi]
            elif bb is None:
                qc[aa] = v[qi]
            else:
                qbc[aa, bb] = v[qi]
        mix = np.einsum("ab,abc->ac", qb, qbc)

        def root(idx):
            rw = ref[idx, 0]
            r0 = (rw * (ref[idx, 1] == 0)).sum(-1) / rw.sum(-1)
            return np.stack([r0, 1 - r0], -1)

        def trees(rr):
            independent = np.stack(
                [rr[..., aa] * qb[aa, bb] * qc[aa, cc] for aa, bb, cc in CELLS], -1
            )
            matched = np.stack(
                [rr[..., aa] * qb[aa, bb] * mix[aa, cc] for aa, bb, cc in CELLS], -1
            )
            sequential = np.stack(
                [rr[..., aa] * qb[aa, bb] * qbc[aa, bb, cc] for aa, bb, cc in CELLS], -1
            )
            return np.stack([independent, matched, sequential], -2)

        labels = 4 * a + 2 * b + c

        def human(idx):
            ew = w[idx]
            return np.stack(
                [(ew * (labels[idx] == k)).sum(-1) / ew.sum(-1) for k in range(8)], -1
            )

        def contrasts(pred, h):
            loss = 1 + (pred * pred).sum(-1) - 2 * (pred * h[..., None, :]).sum(-1)
            return np.stack(
                [
                    loss[..., 0] - loss[..., 2],
                    loss[..., 0] - loss[..., 1],
                    loss[..., 1] - loss[..., 2],
                ],
                -1,
            )

        rr = root(np.arange(len(ref)))
        pred = trees(rr)
        h = human(np.arange(len(w)))
        g = contrasts(pred, h)
        dc = 2 * (qc[a, 1 - c] ** 2 - qbc[a, b, 1 - c] ** 2)
        lg = np.log(qbc[a, b, c] / qc[a, c])
        equal(lg, np.log(pred[2, labels] / pred[0, labels]), "Log identity mismatch")
        boot = []
        bridge = []
        for _ in range(0, 5000, 100):
            ri = rng.integers(0, len(ref), (100, len(ref)))
            ei = rng.integers(0, len(w), (100, len(w)))
            boot.extend(contrasts(trees(root(ri)), human(ei)))
            ew = w[ei]
            bridge.extend(
                np.stack(
                    [
                        (dc[ei] * ew).sum(1) / ew.sum(1),
                        (lg[ei] * ew).sum(1) / ew.sum(1),
                    ],
                    -1,
                )
            )
        boot = np.array(boot)
        bridge = np.array(bridge)
        equal(rr, e["reference_A"], "Reference root mismatch")
        equal(h, e["human_joint8"], "Human joint mismatch")
        equal(g, e["contrasts"], "Joint contrasts mismatch")
        equal(ci(boot), e["contrasts95"], "Joint95 mismatch")
        equal(ci(boot[:, 0], 0.025), e["primary97_5"], "Joint97.5 mismatch")
        equal(
            np.average(dc, weights=w),
            e["conditional_C_Brier_gain_secondary"],
            "Conditional gain mismatch",
        )
        equal(
            ci(bridge[:, 0]),
            e["conditional_C_Brier_gain95_secondary"],
            "Conditional95 mismatch",
        )
        equal(
            np.average(lg, weights=w),
            e["conditional_and_joint_log_gain_secondary"],
            "Log gain mismatch",
        )
        equal(ci(bridge[:, 1]), e["log_gain95_secondary"], "Log95 mismatch")
        out.update(
            contrasts=g.tolist(),
            contrasts95=ci(boot).tolist(),
            primary97_5=ci(boot[:, 0], 0.025).tolist(),
            conditional_C_Brier_gain_secondary=float(np.average(dc, weights=w)),
            conditional_C_Brier_gain95_secondary=ci(bridge[:, 0]).tolist(),
            log_gain_secondary=float(np.average(lg, weights=w)),
            log_gain95_secondary=ci(bridge[:, 1]).tolist(),
        )
    out["bootstrap_draws_replayed"] = 5000
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cases = read(HERE / "evidence/validation_inputs.json")["cases"]
    rows = [rebuild(c, a.data_dir) for c in cases]
    (a.output / "new_validation_rebuilt.json").write_text(
        json.dumps(
            {
                "client_date": "2026-11-02",
                "cases": rows,
                "checks": "Raw hashes,cohort/split,request/options/model,means,points,all prespecified95/97.5 ranges and log bridge;not survey-design or task-general validation",
                "new_API_calls": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Both Nov2 comparisons reconstructed independently from public raw CSVs and cached responses.",
        flush=True,
    )


if __name__ == "__main__":
    main()
