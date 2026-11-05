"""Rebuild the six primary comparisons from user-supplied survey CSVs and cached model responses."""

from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np

HERE = Path(__file__).resolve().parent
NBOOT = 5000


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def equal(x, y, msg):
    check(np.allclose(x, y, atol=1e-10, rtol=0), msg)


def ci(x):
    return np.quantile(np.asarray(x), [0.025, 0.975], axis=0)


def vectors(case):
    out = {}
    for q in case["queries"]:
        opts = case["catalog"][q["target"]]["options"]
        vv = []
        for stored in case["cached"][q["key"]]:
            check(stored["request"] == q["payload"], "Cached request differs")
            obj = stored["response"]
            check(obj["model"] == "jev-1.14.0", "Model version differs")
            probs = obj["answers"]["answer"]["probabilities"]
            check(set(probs) == set(opts), "Response labels differ")
            v = np.array([probs[k] for k in opts], dtype=float)
            check(
                np.isfinite(v).all()
                and (v >= 0).all()
                and abs(v.sum() - 1) <= 0.01000001,
                "Invalid vector",
            )
            vv.append(v / v.sum())
        check(len(vv) == 3, "Expected three cached repeats")
        out[q["key"]] = np.mean(vv, axis=0)
    return out


def collect(case, data_dir):
    wave = case["wave"]
    raw = data_dir / ("American_Trends_Panel_" + wave) / "responses.csv"
    check(sha(raw) == case["raw_sha256"], "Raw CSV hash differs for" + wave)
    n = case["raw_rows"]
    if case["split_id"] is None:
        refs = set()
    else:
        rank = sorted(
            range(n),
            key=lambda i: hashlib.sha256(
                f'{case["split_seed"]}|{case["split_id"]}|{case["raw_sha256"]}:{i}'.encode()
            ).hexdigest(),
        )
        refs = set(rank[: n // 2])
    cat = case["catalog"]
    keys = [case["root"]] + case["targets"]
    ref, ev = [], []
    with raw.open(encoding="utf-8-sig", newline="") as f:
        total = 0
        for i, row in enumerate(csv.DictReader(f)):
            total += 1
            isref = i in refs
            vals = []
            for k in keys:
                value = row[k]
                check(
                    value in cat[k]["options"] + cat[k]["non_binary_codes"] + [""],
                    "Unknown survey code",
                )
                if isref and k != case["root"]:
                    vals.append(0 if value in cat[k]["options"] else -1)
                else:
                    vals.append(
                        cat[k]["options"].index(value)
                        if value in cat[k]["options"]
                        else -1
                    )
            if case["kind"] in ["sex", "triple"] and min(vals) < 0:
                continue
            x = -1
            if case["kind"] == "sex":
                if row["SEX"] not in ["Male", "Female"]:
                    continue
                x = ["Male", "Female"].index(row["SEX"])
            w = float(row["WEIGHT_" + wave])
            check(np.isfinite(w) and w > 0, "Invalid weight")
            # Reference target categories are discarded: only eligibility affects forecasts.
            bb = [-2 if v >= 0 else -1 for v in vals[1:]] if isref else vals[1:]
            record = (w, x, vals[0], *bb)
            (ref if isref else ev).append(record)
    check(total == n, "Raw row count differs")
    return np.array(ref), np.array(ev)


def table(d, idx, m, sex=False):
    # d:weight,x,a,b0,...; separate pair masks survive assigned-row resampling.
    w = d[idx, 0]
    a = d[idx, 2]
    x = d[idx, 1]
    result = []
    for j in range(m):
        b = d[idx, 3 + j]
        valid = (a >= 0) & (b >= 0)
        cells = []
        if sex:
            for xx in range(2):
                for aa in range(2):
                    for bb in range(2):
                        cells.append(
                            (w * (x == xx) * (a == aa) * (b == bb) * valid).sum(-1)
                        )
            h = np.stack(cells, -1)
            h = h / h.sum(-1, keepdims=True)
            result.append(h.reshape(h.shape[:-1] + (2, 2, 2)))
        else:
            for aa in range(2):
                for bb in range(2):
                    cells.append((w * (a == aa) * (b == bb) * valid).sum(-1))
            h = np.stack(cells, -1)
            result.append(h / h.sum(-1, keepdims=True))
    return np.stack(result, -4 if sex else -2)


def roots(ref, idx, m):
    w = ref[idx, 0]
    a = ref[idx, 2]
    out = []
    for j in range(m):
        mask = (a >= 0) & (ref[idx, 3 + j] == -2)
        den = (w * mask).sum(-1)
        check((den > 0).all(), "Empty reference pair")
        r0 = (w * mask * (a == 0)).sum(-1) / den
        out.append(np.stack([r0, 1 - r0], -1))
    return np.stack(out, -2)


def loss(p, h):
    return 1 + (p * p).sum(-1) - 2 * (p * h[..., None, :]).sum(-1)


def joint_arms(r, u, q):
    p0 = r[..., :, None] * u[..., None, :]
    p1 = r[..., :, None] * q
    mean = (r[..., :, None] * q).sum(-2)
    pk = r[..., :, None] * mean[..., None, :]
    return np.stack([p0, pk, p1], -3).reshape(r.shape[:-1] + (3, 4))


def parse_joint(case, v):
    u = []
    q = []
    for target in case["targets"]:
        queries = [z for z in case["queries"] if z["target"] == target]
        u.append(v[next(z["key"] for z in queries if z["mode"] == "unconditional")])
        q.append(
            [v[next(z["key"] for z in queries if z["mode"] == a)] for a in range(2)]
        )
    return np.array(u), np.array(q)


def analyze(case, data_dir):
    v = vectors(case)
    ref, ev = collect(case, data_dir)
    kind = case["kind"]
    expected = case["expected"]
    m = len(case["targets"])
    boot = []
    extra = {}
    if kind == "same_mean":
        q = np.array(
            [
                [
                    v[
                        next(
                            z["key"]
                            for z in case["queries"]
                            if z["target"] == t and z["option_index"] == a
                        )
                    ]
                    for a in range(2)
                ]
                for t in case["targets"]
            ]
        )

        def gains(h):
            h = h.reshape(h.shape[:-1] + (2, 2))
            ha = h.sum(-1)
            mix = (ha[..., None] * q).sum(-2)
            l0 = 1 + (mix * mix).sum(-1) - 2 * (h.sum(-2) * mix).sum(-1)
            l1 = (h * (1 + (q * q).sum(-1)[..., None] - 2 * q)).sum((-2, -1))
            return l0 - l1

        h = table(ev, np.arange(len(ev)), m)
        point = gains(h)
        rng = np.random.default_rng(case["bootstrap_seed"])
        for start in range(0, NBOOT, 100):
            ei = rng.integers(0, len(ev), size=(100, len(ev)))
            boot.extend(gains(table(ev, ei, m)))
        value = float(point.mean())
        interval = ci(np.array(boot).mean(-1))
        equal(value, expected["mean_gain"], "W92 mean")
        equal(
            interval,
            expected["human_person_bootstrap95_conditional_on_model_means"],
            "W92 interval",
        )
        for j, pair in enumerate(expected["pairs"]):
            equal(point[j], pair["gain"], "W92 pair")
    elif kind == "joint":
        u, q = parse_joint(case, v)
        r = roots(ref, np.arange(len(ref)), m)
        h = table(ev, np.arange(len(ev)), m)
        ls = loss(joint_arms(r, u, q), h)
        point = ls[..., 0] - ls[..., 2]
        rng = np.random.default_rng(case["bootstrap_seed"])
        for start in range(0, NBOOT, 100):
            ri = rng.integers(0, len(ref), size=(100, len(ref)))
            ei = rng.integers(0, len(ev), size=(100, len(ev)))
            ls2 = loss(joint_arms(roots(ref, ri, m), u, q), table(ev, ei, m))
            boot.extend(ls2[..., 0] - ls2[..., 2])
        value = float(point.mean())
        interval = ci(np.array(boot).mean(-1))
        equal(value, expected["primary_mean_gain"], "Joint mean")
        equal(
            interval,
            expected["two_sample_person_bootstrap95_conditional_on_model_means"],
            "Joint interval",
        )
        for j, pair in enumerate(expected["pairs"]):
            equal(point[j], pair["gain"], "Joint pair")
        extra["reference_A"] = r.tolist()
    elif kind == "sex":
        px = []
        qx = []
        p0 = []
        for t in case["targets"]:

            def key(level, x, a):
                return next(
                    z["key"]
                    for z in case["queries"]
                    if z["target"] == t
                    and z["level"] == level
                    and z["x"] == x
                    and z["a"] == a
                )

            p0.append(v[key("P", None, None)])
            px.append([v[key("X", x, None)] for x in range(2)])
            qx.append([[v[key("XA", x, a)] for a in range(2)] for x in range(2)])
        p0, px, qx = map(np.array, [p0, px, qx])

        def gains(h):
            l0 = (
                h * (1 + (px * px).sum(-1)[..., None, None] - 2 * px[..., :, None, :])
            ).sum((-3, -2, -1))
            l1 = (h * (1 + (qx * qx).sum(-1)[..., None] - 2 * qx)).sum((-3, -2, -1))
            return l0 - l1

        h = table(ev, np.arange(len(ev)), m, True)
        point = gains(h)
        rng = np.random.default_rng(case["bootstrap_seed"])
        for start in range(0, NBOOT, 100):
            _ = rng.integers(
                0, len(ref), size=(100, len(ref))
            )  # preserve original draw order
            ei = rng.integers(0, len(ev), size=(100, len(ev)))
            boot.extend(gains(table(ev, ei, m, True)))
        value = float(point.mean())
        interval = ci(np.array(boot).mean(-1))
        exp = expected["layer2_residual_personal_information"]
        equal(value, exp["mean_gain"], "W29 mean")
        equal(interval, exp["human95_fixed_model_means"], "W29 interval")
        human = h / h.sum(-1, keepdims=True)
        extra["maximum_population_TV"] = float(
            np.abs(p0[:, 0] - h.sum((-3, -2))[:, 0]).max()
        )
        extra["maximum_XA_TV"] = float(np.abs(qx[..., 0] - human[..., 0]).max())
        equal(
            extra["maximum_population_TV"],
            expected["layer1_population_fidelity"]["maximum_TV"],
            "W29 P error",
        )
        equal(
            extra["maximum_XA_TV"],
            expected["layer2_absolute_conditional_fidelity"]["maximum_TV"],
            "W29 XA error",
        )
    elif kind == "triple":
        allv = np.array([v[z["key"]] for z in case["queries"]])
        qb, qc, qs = allv[:2], allv[2:4], allv[4:].reshape(2, 2, 2)

        def rdist(d, ix):
            w = d[ix, 0]
            r0 = (w * (d[ix, 2] == 0)).sum(-1) / w.sum(-1)
            return np.stack([r0, 1 - r0], -1)

        def hdist(d, ix):
            w = d[ix, 0]
            labels = 4 * d[ix, 2] + 2 * d[ix, 3] + d[ix, 4]
            hh = np.stack([(w * (labels == k)).sum(-1) for k in range(8)], -1)
            return hh / hh.sum(-1, keepdims=True)

        def arms(rr):
            mix = (qb[..., None] * qs).sum(-2)
            x0 = rr[..., :, None, None] * qb[:, :, None] * qc[:, None, :]
            x1 = rr[..., :, None, None] * qb[:, :, None] * qs
            xk = rr[..., :, None, None] * qb[:, :, None] * mix[:, None, :]
            return np.stack([x0, xk, x1], -4).reshape(rr.shape[:-1] + (3, 8))

        def bridge(hh):
            cells = hh.reshape(hh.shape[:-1] + (2, 2, 2))
            ds = np.stack(
                [
                    2 * (qc[a, 1 - c] ** 2 - qs[a, b, 1 - c] ** 2)
                    for a in range(2)
                    for b in range(2)
                    for c in range(2)
                ]
            )
            dl = np.stack(
                [
                    np.log(qs[a, b, c] / qc[a, c])
                    for a in range(2)
                    for b in range(2)
                    for c in range(2)
                ]
            )
            return np.stack([(hh * ds).sum(-1), (hh * dl).sum(-1)], -1)

        rr = rdist(ref, np.arange(len(ref)))
        hh = hdist(ev, np.arange(len(ev)))
        pred = arms(rr)
        ls = loss(pred, hh)
        point = np.array([ls[0] - ls[2], ls[0] - ls[1], ls[1] - ls[2]])
        br = bridge(hh)
        rng = np.random.default_rng(case["bootstrap_seed"])
        bbridge = []
        for start in range(0, NBOOT, 100):
            ri = rng.integers(0, len(ref), size=(100, len(ref)))
            ei = rng.integers(0, len(ev), size=(100, len(ev)))
            tr = hdist(ev, ei)
            lp = loss(arms(rdist(ref, ri)), tr)
            boot.extend(
                np.stack(
                    [
                        lp[..., 0] - lp[..., 2],
                        lp[..., 0] - lp[..., 1],
                        lp[..., 1] - lp[..., 2],
                    ],
                    -1,
                )
            )
            bbridge.extend(bridge(tr))
        boot = np.array(boot)
        bbridge = np.array(bbridge)
        value = float(point[0])
        interval = ci(boot[:, 0])
        for j, key in enumerate(
            [
                "primary_writeback_gain",
                "C_share_movement_gain",
                "matched_dependence_gain",
            ]
        ):
            equal(point[j], expected["contrasts"][key]["gain"], "Triple point")
            equal(
                ci(boot[:, j]),
                expected["contrasts"][key]["person_bootstrap95_fixed_model"],
                "Triple range",
            )
        exb = case["bridge"]
        equal(br[0], exb["primary_binary_C_Brier_gain"], "Bridge point")
        equal(
            ci(bbridge[:, 0]),
            exb["primary_person_bootstrap95_fixed_model"],
            "Bridge range",
        )
        equal(br[1], exb["conditional_C_log_gain"], "Log point")
        equal(
            ci(bbridge[:, 1]),
            exb["conditional_C_log_gain_person_bootstrap95_fixed_model"],
            "Log range",
        )
        extra = {
            "losses": ls.tolist(),
            "decomposition": point.tolist(),
            "bridge_gain": br.tolist(),
            "BC_cells_human_independent_writeback": [
                x.sum(0).tolist()
                for x in [
                    hh.reshape(2, 2, 2),
                    pred[0].reshape(2, 2, 2),
                    pred[2].reshape(2, 2, 2),
                ]
            ],
        }
    else:
        raise RuntimeError("Unknown kind")
    if kind in ["same_mean", "joint", "sex"]:
        task_intervals = []
        for j, pair in enumerate(expected["pairs"]):
            field = {
                "same_mean": "human_person_bootstrap95",
                "joint": "two_sample_person_bootstrap95_conditional_on_model_means",
                "sex": "actual_gain_human95",
            }[kind]
            task_ci = ci(np.asarray(boot)[:, j])
            equal(
                task_ci, pair[field], "Individual task interval:" + case["targets"][j]
            )
            task_intervals.append(
                {
                    "target": case["targets"][j],
                    "gain": float(point[j]),
                    "range95": task_ci.tolist(),
                }
            )
        extra["individual_task_intervals_verified_from_raw"] = task_intervals
    counts = []
    for j in range(m):
        valid = (ev[:, 2] >= 0) & (ev[:, 3 + j] >= 0)
        counts.append(int(valid.sum()))
    return {
        "id": case["id"],
        "reference_rows": len(ref),
        "evaluation_rows": len(ev),
        "pair_complete_counts": counts,
        "gain": value,
        "range95": np.asarray(interval).tolist(),
        "all_point_and_range_checks_passed": True,
        "extra": extra,
        "bootstrap_recomputed": NBOOT,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-dir", type=Path, required=True, help="OpinionQA human_resp directory"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=HERE / "evidence/primary_inputs.json")
    args = p.parse_args()
    assets = read(args.assets)
    output = []
    for case in assets["cases"]:
        result = analyze(case, args.data_dir)
        output.append(result)
        print(
            case["id"],
            "raw CSV/cache points and5000-draw intervals verified",
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "main_table_rebuilt.json").write_text(
        json.dumps(
            {
                "cases": output,
                "new_API_calls": 0,
                "coverage": "Main Brier table40/49/50/55/64/65,all triple decomposition and bridge ranges,raw W29fidelity and application cells;fixed historical iid-person resampling only.",
                "not_complex_survey_coverage_validation": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
