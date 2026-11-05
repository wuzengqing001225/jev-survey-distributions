"""Rebuild distribution and association diagnostics from cached responses and survey CSVs."""

from pathlib import Path
import argparse, csv, hashlib, itertools, json
import numpy as np
from reproduce_primary import collect, table, roots, read, equal, check
from reproduce_validation import inputs as new_inputs

HERE = Path(__file__).resolve().parent
CELLS = list(itertools.product(range(2), repeat=3))


def arrays(c):
    out = {}
    raw = {}
    for q in c["queries"]:
        opts = c["catalog"][q["target"]]["options"]
        vv = []
        rr = []
        for item in c["cached"][q["key"]]:
            check(item["request"] == q["payload"], "Cached request changed")
            obj = item["response"]
            check(obj["model"] == "jev-1.14.0", "Wrong model")
            p = np.array([obj["answers"]["answer"]["probabilities"][o] for o in opts])
            check(
                np.isfinite(p).all()
                and (p >= 0).all()
                and (p <= 1).all()
                and abs(p.sum() - 1) <= 0.01000001,
                "Bad vector",
            )
            rr.append(p)
            vv.append(p / p.sum())
        check(len(vv) == 3, "Expected three collected repeats")
        out[q["key"]] = np.array(vv)
        raw[q["key"]] = np.array(rr)
    return out, raw


def brier(p, h):
    return 1 + (p * p).sum(-1) - 2 * (p * h).sum(-1)


def bounds(x):
    return [float(np.min(x)), float(np.max(x))]


def sign_scope(span):
    return (
        "all_collected_combinations_positive"
        if span[0] > 0
        else (
            "all_collected_combinations_negative"
            if span[1] < 0
            else "collected_combinations_span_zero"
        )
    )


def odds(t):
    t = np.asarray(t)
    if np.any(t <= 0):
        return None
    return float(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]))


def raw_triple(ref, ev, acol):
    r0 = np.average(ref[:, acol] == 0, weights=ref[:, 0])
    root = np.array([r0, 1 - r0])
    a, b, c = ev[:, 2:5].astype(int).T
    h = np.bincount(4 * a + 2 * b + c, weights=ev[:, 0], minlength=8) / ev[:, 0].sum()
    # A different calculation through two conditional observed shares verifies the
    # collapsed cross-product odds ratio without using a stored human table.
    conditional = [
        np.average(c[b == bb] == 0, weights=ev[b == bb, 0]) for bb in range(2)
    ]
    direct = (conditional[0] / (1 - conditional[0])) / (
        conditional[1] / (1 - conditional[1])
    )
    equal(direct, odds(h.reshape(2, 2, 2).sum(0)), "Person/cell OR mismatch")
    return root, h


def triple(root, v):
    qb = v[..., :2, :]
    qc = v[..., 2:4, :]
    qs = v[..., 4:, :].reshape(v.shape[:-2] + (2, 2, 2))
    j0 = root[..., :, None, None] * qb[..., :, :, None] * qc[..., :, None, :]
    j1 = root[..., :, None, None] * qb[..., :, :, None] * qs
    return np.stack([j0, j1], -4).reshape(v.shape[:-2] + (2, 8))


def variants(vs):
    return np.array([np.stack(x) for x in itertools.product(*[v for v in vs])])


def writecsv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(data_dir, output, figures=False):
    output.mkdir(parents=True, exist_ok=True)
    old = read(HERE / "evidence/primary_inputs.json")["cases"]
    extra = read(HERE / "evidence/validation_inputs.json")["cases"]
    allcases = old + extra
    means = {}
    vectors = {}
    raws = {}
    variation = []
    catalog = {}
    payloads = set()
    for i, c in enumerate(allcases):
        name = c.get("id", c["kind"])
        v, raw = arrays(c)
        vectors[name] = v
        raws[name] = raw
        means[name] = {k: x.mean(0) for k, x in v.items()}
        catalog.update(c["catalog"])
        for q in c["queries"]:
            rr = raw[q["key"]]
            variation.append(
                {
                    "source": name,
                    "query": q["key"],
                    "range_first_option_pp": float(100 * np.ptp(rr[:, 0])),
                    "all_on_0_01_grid": bool(
                        np.allclose(rr * 100, np.round(rr * 100), atol=1e-8)
                    ),
                }
            )
            payloads.add(
                hashlib.sha256(
                    json.dumps(q["payload"], sort_keys=True).encode()
                ).hexdigest()
            )
    data = {}
    tasks = []
    summaries = []
    associations = []
    triples = []
    for c in old:
        ident = c["id"]
        ref, ev = collect(c, data_dir)
        data[ident] = (ref, ev)
        m = len(c["targets"])
        v = vectors[ident]
        mv = means[ident]
        block = []
        repeat = []
        if c["kind"] == "same_mean":
            hh = table(ev, np.arange(len(ev)), m).reshape(m, 2, 2)
            for j, t in enumerate(c["targets"]):
                qs = [
                    next(
                        q
                        for q in c["queries"]
                        if q["target"] == t and q["option_index"] == a
                    )
                    for a in range(2)
                ]
                vv = np.stack([v[q["key"]] for q in qs])
                h = hh[j]
                ha = h.sum(-1)

                def score(q):
                    mix = (ha[None, :, None] * q).sum(-2)
                    l0 = brier(mix, h.sum(0))
                    l1 = ((1 + (q * q).sum(-1)[..., None] - 2 * q) * h).sum((-2, -1))
                    return l0 - l1

                vg = score(variants(vv))
                point = float(score(vv.mean(1)[None])[0])
                rep = score(vv.transpose(1, 0, 2))
                e = c["expected"]["pairs"][j]
                equal(point, e["gain"], "W92 task gain")
                block.append(bounds(vg))
                repeat.append(rep)
                tasks.append(
                    {
                        "source": ident,
                        "wave": c["wave"],
                        "task": t,
                        "score_categories": 2,
                        "gain": point,
                        "conditional_person_interval95": e["human_person_bootstrap95"],
                        "observed_output_point_range": bounds(vg),
                        "three_whole_repeat_gains": rep.tolist(),
                        "people": e["complete_cases"],
                    }
                )
        elif c["kind"] == "joint":
            hh = table(ev, np.arange(len(ev)), m)
            rr = roots(ref, np.arange(len(ref)), m)
            for j, t in enumerate(c["targets"]):
                qs = [
                    next(
                        q
                        for q in c["queries"]
                        if q["target"] == t and q["mode"] == mode
                    )
                    for mode in ["unconditional", 0, 1]
                ]
                vv = np.stack([v[q["key"]] for q in qs])
                h = hh[j]

                def score(q):
                    p0 = (rr[j, :, None] * q[..., 0, None, :]).reshape(-1, 4)
                    p1 = (rr[j, :, None] * q[..., 1:, :]).reshape(-1, 4)
                    return brier(p0, h) - brier(p1, h)

                vg = score(variants(vv))
                point = float(score(vv.mean(1)[None])[0])
                rep = score(vv.transpose(1, 0, 2))
                e = c["expected"]["pairs"][j]
                equal(point, e["gain"], "Pair gain")
                block.append(bounds(vg))
                repeat.append(rep)
                tasks.append(
                    {
                        "source": ident,
                        "wave": c["wave"],
                        "task": t,
                        "score_categories": 4,
                        "gain": point,
                        "conditional_person_interval95": e[
                            "two_sample_person_bootstrap95_conditional_on_model_means"
                        ],
                        "observed_output_point_range": bounds(vg),
                        "three_whole_repeat_gains": rep.tolist(),
                        "people": e["evaluation_complete"],
                    }
                )
        elif c["kind"] == "sex":
            hh = table(ev, np.arange(len(ev)), m, True)
            for j, t in enumerate(c["targets"]):
                qs = [
                    next(
                        q
                        for q in c["queries"]
                        if q["target"] == t and q["level"] == "X" and q["x"] == x
                    )
                    for x in range(2)
                ] + [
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
                vv = np.stack([v[q["key"]] for q in qs])
                h = hh[j]

                def score(q):
                    x = q[..., :2, :]
                    xa = q[..., 2:, :].reshape(q.shape[:-2] + (2, 2, 2))
                    lx = (
                        h
                        * (
                            1
                            + (x * x).sum(-1)[..., None, None]
                            - 2 * x[..., :, None, :]
                        )
                    ).sum((-3, -2, -1))
                    la = (h * (1 + (xa * xa).sum(-1)[..., None] - 2 * xa)).sum(
                        (-3, -2, -1)
                    )
                    return lx - la

                vg = score(variants(vv))
                point = float(score(vv.mean(1)[None])[0])
                rep = score(vv.transpose(1, 0, 2))
                e = c["expected"]["pairs"][j]
                equal(point, e["actual_gain"], "W29 task gain")
                block.append(bounds(vg))
                repeat.append(rep)
                tasks.append(
                    {
                        "source": ident,
                        "wave": c["wave"],
                        "task": t,
                        "score_categories": 2,
                        "gain": point,
                        "conditional_person_interval95": e["actual_gain_human95"],
                        "observed_output_point_range": bounds(vg),
                        "three_whole_repeat_gains": rep.tolist(),
                        "people": c["expected"]["evaluation_people"],
                    }
                )
                for x in range(2):
                    q = vv.mean(1)[2:].reshape(2, 2, 2)[x]
                    hm = h[x] / h[x].sum()
                    cond = hm / hm.sum(-1, keepdims=True)
                    associations.append(
                        {
                            "source": "W29",
                            "target": t,
                            "sex": ["Male", "Female"][x],
                            "A_question": c["catalog"][c["root"]]["question"],
                            "A_options": c["catalog"][c["root"]]["options"],
                            "B_options": c["catalog"][t]["options"],
                            "baseline_model_first": float(vv.mean(1)[x, 0]),
                            "conditional_model_first": q[:, 0].tolist(),
                            "conditional_human_first": cond[:, 0].tolist(),
                            "human_OR": odds(hm),
                            "model_OR": odds(q),
                            "OR_definition": "Odds of B first option given A first versus A second;A shares cancel.",
                            "descriptive_posthoc": True,
                        }
                    )
                    qa = vv[2:].reshape(2, 2, 3, 2)[x]
                    qvar = variants(qa)
                    av = qvar[:, 0, 0] * qvar[:, 1, 1] / (qvar[:, 0, 1] * qvar[:, 1, 0])
                    associations[-1]["model_OR_collected_span"] = bounds(av)
        elif c["kind"] == "triple":
            e = c["expected"]
            root, h = raw_triple(ref, ev, 2)
            equal(root, e["reference_A"], "Raw reference root changed")
            equal(h, e["human_joint8"], "Raw human triple changed")
            vv = np.stack([v[q["key"]] for q in c["queries"]])
            name = "Finance1" if ident == "64" else "Finance2"
            row = triple_readout(
                name,
                ident,
                c,
                root,
                h,
                vv,
                e["contrasts"]["primary_writeback_gain"]["gain"],
                e["contrasts"]["primary_writeback_gain"][
                    "person_bootstrap95_fixed_model"
                ],
                len(ev),
            )
            tasks.append(row["task"])
            triples.append(row)
            block = [row["task"]["observed_output_point_range"]]
            repeat = [row["task"]["three_whole_repeat_gains"]]
        if block:
            point = float(np.mean([z["gain"] for z in tasks if z["source"] == ident]))
            span = np.mean(block, axis=0).tolist()
            reps = np.mean(repeat, axis=0).tolist()
            summaries.append(
                {
                    "source": ident,
                    "mean_gain": point,
                    "observed_output_point_range": span,
                    "three_whole_repeat_mean_gains": reps,
                    "observed_direction": sign_scope(span),
                    "meaning": "Extrema over independent choices among collected query outputs, fixed people/root. Not a probability distribution of future requests.",
                }
            )

    # The new Race task and the targeted framing check are separate material uses.
    for c in extra:
        ref, ev, vv = new_inputs(c, data_dir)
        name = c["kind"]
        e = c["expected"]
        if name == "new":
            root, h = raw_triple(ref, ev, 1)
            equal(root, e["reference_A"], "Raw Race root changed")
            equal(h, e["human_joint8"], "Raw Race human table changed")
            row = triple_readout(
                "Race",
                "66",
                c,
                root,
                h,
                vv,
                e["contrasts"][0],
                [e["contrasts95"][0][0], e["contrasts95"][1][0]],
                len(ev),
            )
            row["task"]["conditional_person_interval97_5"] = e["primary97_5"]
            tasks.append(row["task"])
            triples.append(row)
            summaries.append(
                {
                    "source": "66",
                    "mean_gain": row["task"]["gain"],
                    "observed_output_point_range": row["task"][
                        "observed_output_point_range"
                    ],
                    "three_whole_repeat_mean_gains": row["task"][
                        "three_whole_repeat_gains"
                    ],
                    "observed_direction": sign_scope(
                        row["task"]["observed_output_point_range"]
                    ),
                }
            )
        else:
            framing = []
            w = ev[:, 0]
            x, a, bc = ev[:, 1].astype(int), ev[:, 2].astype(int), ev[:, 4].astype(int)
            h = np.array(
                [
                    sum(w[(x == xx) & (a == aa) & (bc == bb)]) / w.sum()
                    for xx, aa, bb in CELLS
                ]
            ).reshape(2, 2, 2)
            for fr in ["original", "explicit"]:
                qs = [q for q in c["queries"] if q["framing"] == fr]
                indices = [c["queries"].index(q) for q in qs]
                vlocal = vv[indices]

                def gain(q):
                    ux = np.stack(
                        [
                            q[
                                ...,
                                next(
                                    i
                                    for i, z in enumerate(qs)
                                    if z["level"] == "X" and z["x"] == xx
                                ),
                                :,
                            ]
                            for xx in range(2)
                        ],
                        -2,
                    )
                    xa = np.stack(
                        [
                            q[
                                ...,
                                next(
                                    i
                                    for i, z in enumerate(qs)
                                    if z["level"] == "XA"
                                    and z["x"] == xx
                                    and z["a"] == aa
                                ),
                                :,
                            ]
                            for xx, aa in itertools.product(range(2), repeat=2)
                        ],
                        -2,
                    ).reshape(q.shape[:-2] + (2, 2, 2))
                    return (
                        h
                        * (
                            1
                            + (ux * ux).sum(-1)[..., None, None]
                            - 2 * ux[..., :, None, :]
                        )
                    ).sum((-3, -2, -1)) - (
                        h * (1 + (xa * xa).sum(-1)[..., None] - 2 * xa)
                    ).sum(
                        (-3, -2, -1)
                    )

                pts = gain(variants(vlocal))
                framing.append(
                    {
                        "frame": fr,
                        "observed_output_point_range": bounds(pts),
                        "mean_gain": float(gain(vlocal.mean(1)[None])[0]),
                    }
                )
            equal(
                [x["mean_gain"] for x in framing], e["gains"], "Framing means changed"
            )
            summaries.append(
                {
                    "source": "55_context",
                    "frames": framing,
                    "explicit_interval97_5": [e["gain97_5"][0][1], e["gain97_5"][1][1]],
                }
            )

    expected = read(HERE / "evidence/frequency_reference.json")
    coords = []
    for wave in expected["waves"]:
        ident = {"W54": "49", "W41": "50", "W29": "55"}[wave["wave"]]
        for d in wave["coordinate_details"]:
            case = next(c for c in old if c["id"] == ident)
            q = next(q for q in case["queries"] if q["key"] == d["key"])
            v = vectors[ident][q["key"]]
            equal(v.mean(0)[0], d["model_first"], "Figure coordinate model mismatch")
            ev = data[ident][1]
            j = case["targets"].index(q["target"])
            mask = (ev[:, 2] >= 0) & (ev[:, 3 + j] >= 0)
            if case["kind"] == "sex":
                if q["level"] in ["X", "XA"]:
                    mask &= ev[:, 1] == q["x"]
                if q["level"] == "XA":
                    mask &= ev[:, 2] == q["a"]
            elif q["mode"] != "unconditional":
                mask &= ev[:, 2] == q["mode"]
            equal(
                np.average(ev[mask, 3 + j] == 0, weights=ev[mask, 0]),
                d["human_first"],
                "Raw human figure coordinate mismatch",
            )
            coords.append(
                {**d, "wave": wave["wave"], "model_repeat_first_range": bounds(v[:, 0])}
            )
    allranges = np.array([x["range_first_option_pp"] for x in variation])
    legacy = np.array(
        [
            x["range_first_option_pp"]
            for x in variation
            if x["source"] in ["40", "49", "50", "55", "64", "65"]
        ]
    )
    output_data = {
        "client_date": "2026-11-03",
        "stage": "Post-hoc descriptive distribution analysis",
        "new_API_calls": 0,
        "new_bootstrap_draws": 0,
        "units": {
            "reported_task_comparisons": len(tasks),
            "unique_items": len(catalog),
            "waves": len({c["wave"] for c in allcases}),
            "study_query_repeat_groups": len(variation),
            "unique_payloads": len(payloads),
            "cached_successful_responses": 3 * len(variation),
            "task_sample_is_random": False,
            "tasks_overlap": True,
        },
        "output_variation": {
            "within_three_repeats_all_groups_median_range_pp": float(
                np.median(allranges)
            ),
            "within_three_repeats_all_groups_max_range_pp": float(allranges.max()),
            "legacy_six_sources_median_range_pp": float(np.median(legacy)),
            "legacy_six_sources_max_range_pp": float(legacy.max()),
            "all_reported_probabilities_on_0_01_grid": all(
                x["all_on_0_01_grid"] for x in variation
            ),
            "groups": variation,
        },
        "tasks": tasks,
        "study_summaries": summaries,
        "triples": triples,
        "W29_associations": associations,
        "coordinates": coords,
        "question_catalog": catalog,
        "request_example": next(c for c in old if c["id"] == "49")["queries"][1][
            "payload"
        ],
        "interpretation": "Participant intervals condition on collected mean probabilities. Output spans are observed sensitivity only. ORs are descriptive,not causal;collapsed and A-stratified quantities differ. No task-frequency estimate or future-model confidence.",
    }
    check(len(tasks) == 13 and len(coords) == 26, "Missing retained tasks/coordinates")
    (output / "distribution_diagnostics.json").write_text(
        json.dumps(output_data, ensure_ascii=False, indent=2) + "\n"
    )
    flat = []
    for t in tasks:
        flat.append(
            {
                "source": t["source"],
                "task": t["task"],
                "categories": t["score_categories"],
                "gain": t["gain"],
                "person_low95": t["conditional_person_interval95"][0],
                "person_high95": t["conditional_person_interval95"][1],
                "observed_min": t["observed_output_point_range"][0],
                "observed_max": t["observed_output_point_range"][1],
                "people": t["people"],
            }
        )
    writecsv(output / "all13_task_readouts.csv", flat)
    orrows = []
    for t in triples:
        for d in t["association"]:
            orrows.append(
                {
                    "comparison": t["name"],
                    "stratum": d["stratum"],
                    "human_OR": d["human_OR"],
                    "independent_OR": d["independent_OR"],
                    "sequential_OR": d["sequential_OR"],
                }
            )
    writecsv(output / "BC_odds_ratios.csv", orrows)
    if figures:
        make_figures(output_data, output)
    print(
        json.dumps(
            {
                "units": output_data["units"],
                "output_variation": {
                    k: v
                    for k, v in output_data["output_variation"].items()
                    if k != "groups"
                },
                "study_summaries": summaries,
                "collapsed_ORs": [
                    x for x in orrows if x["stratum"] == "collapsed_over_A"
                ],
            },
            indent=2,
        )
    )
    return output_data


def triple_readout(name, ident, c, root, h, vv, gain, ci, n):
    pred = triple(root, vv.mean(1))
    g = brier(pred[0], h) - brier(pred[1], h)
    equal(g, gain, "Triple primary changed")
    var = variants(vv)
    pv = triple(root, var)
    vg = brier(pv[:, 0], h) - brier(pv[:, 1], h)
    rep = triple(root, vv.transpose(1, 0, 2))
    rg = brier(rep[:, 0], h) - brier(rep[:, 1], h)
    hm = h.reshape(2, 2, 2)
    pm = pred.reshape(2, 2, 2, 2)
    bc = hm.sum(0)
    pb = pm.sum(1)
    ors = []
    ors.append(
        {
            "stratum": "collapsed_over_A",
            "human_OR": odds(bc),
            "independent_OR": odds(pb[0]),
            "sequential_OR": odds(pb[1]),
        }
    )
    for a in range(2):
        ors.append(
            {
                "stratum": f"A={a}",
                "human_OR": odds(hm[a]),
                "independent_OR": odds(pm[0, a]),
                "sequential_OR": odds(pm[1, a]),
            }
        )
    vp = pv.reshape(-1, 2, 2, 2, 2)
    for rec, st in zip(ors, [None, 0, 1]):
        xx = vp.sum(2) if st is None else vp[:, :, st]
        vo = xx[:, :, 0, 0] * xx[:, :, 1, 1] / (xx[:, :, 0, 1] * xx[:, :, 1, 0])
        rec["independent_OR_collected_span"] = bounds(vo[:, 0])
        rec["sequential_OR_collected_span"] = bounds(vo[:, 1])
    opts = c["catalog"]
    abc = [c["root"]] + c["targets"] if "root" in c else c["cohort_keys"]
    qBC = vv.mean(1)[4:].reshape(2, 2, 2)
    manual = np.array(
        [root[a] * vv.mean(1)[a, b] * qBC[a, b, cc] for a, b, cc in CELLS]
    )
    equal(manual, pred[1], "Manual branches differ")
    return {
        "name": name,
        "task": {
            "source": ident,
            "wave": c["wave"],
            "task": name,
            "score_categories": 8,
            "gain": float(g),
            "conditional_person_interval95": ci,
            "observed_output_point_range": bounds(vg),
            "three_whole_repeat_gains": rg.tolist(),
            "people": n,
        },
        "human_joint8": h.tolist(),
        "predicted_joint8_independent_sequential": pred.tolist(),
        "human_BC": bc.tolist(),
        "predicted_BC_independent_sequential": pb.tolist(),
        "association": ors,
        "A_B_C": abc,
        "item_wording": {k: opts[k] for k in abc},
        "joint_TV_independent_sequential": (abs(pred - h).sum(-1) / 2).tolist(),
        "C_share_error_pp": (
            100 * abs(pm.sum((1, 2))[:, 0] - hm.sum((0, 1))[0])
        ).tolist(),
        "observed_output_range": bounds(vg),
    }


def make_figures(d, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {"W54": "#55786A", "W41": "#A78645", "W29": "#9B4D5B"}
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    ax.plot([0, 100], [0, 100], color="0.5", ls="--", lw=0.8, zorder=0)
    for c in d["coordinates"]:
        x = 100 * c["human_first"]
        y = 100 * c["model_first"]
        lo, hi = np.array(c["human_simultaneous_band"]) * 100
        yl, yh = np.array(c["model_repeat_first_range"]) * 100
        ax.errorbar(
            x,
            y,
            xerr=[[x - lo], [hi - x]],
            yerr=[[y - yl], [yh - y]],
            fmt="o" if c["level"] == "P" else "^",
            color=colors[c["wave"]],
            ms=4.7,
            lw=0.65,
            alpha=0.8,
            capsize=1.5,
        )
    ax.set(
        xlim=(-2, 102),
        ylim=(-2, 102),
        xlabel="Survey answer share (%)",
        ylabel="Mean model answer probability (%)",
    )
    ax.grid(alpha=0.08)
    handles = [
        Line2D([], [], color=v, marker="o", ls="", label=k) for k, v in colors.items()
    ] + [
        Line2D([], [], color="0.3", marker="o", ls="", label="Population only"),
        Line2D(
            [], [], color="0.3", marker="^", ls="", label="Given recorded information"
        ),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2, fontsize=8)
    c = max(d["coordinates"], key=lambda x: x["absolute_error"])
    ax.annotate(
        "Largest error: 42.7 pp\nWorkplace similarity\nWomen, traditional values",
        xy=(100 * c["human_first"], 100 * c["model_first"]),
        xytext=(60, 5),
        fontsize=7.7,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#202020"},
        color="#202020",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        ha="left",
    )
    for ext in ["pdf", "png"]:
        fig.savefig(out / ("human_model_shares." + ext), dpi=260)
    plt.close(fig)
    fig, axs = plt.subplots(3, 3, figsize=(6.8, 6.2), layout="constrained")
    for row, t in enumerate(d["triples"]):
        mats = [np.array(t["human_BC"])] + [
            np.array(x) for x in t["predicted_BC_independent_sequential"]
        ]
        ors = t["association"][0]
        for col, (mat, label, orkey) in enumerate(
            zip(
                mats,
                ["Human", "Separate", "Sequential"],
                ["human_OR", "independent_OR", "sequential_OR"],
            )
        ):
            ax = axs[row, col]
            im = ax.imshow(mat * 100, vmin=0, vmax=60, cmap="Blues", aspect="auto")
            labels = {
                "Finance1": (
                    ["Yes", "No"],
                    ["Yes", "No"],
                    "Medical-bill debt",
                    "Retirement account",
                ),
                "Finance2": (
                    ["Yes", "No"],
                    ["Yes", "No"],
                    "Car loan",
                    "Credit-card debt",
                ),
                "Race": (
                    ["Unique\nexperiences", "Commonalities"],
                    ["Good", "Bad"],
                    "Improvement focus",
                    "Race relations",
                ),
            }[t["name"]]
            ax.set_xticks([0, 1], labels[0])
            ax.set_yticks([0, 1], labels[1])
            ax.set_xlabel(labels[2], fontsize=8)
            ax.set_ylabel(labels[3], fontsize=8)
            ax.tick_params(length=0, labelsize=7)
            for i, j in itertools.product(range(2), repeat=2):
                ax.text(
                    j,
                    i,
                    f"{100*mat[i,j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if mat[i, j] > 0.35 else "black",
                )
            ax.set_title(f"{t['name']} | {label}\nOR = {ors[orkey]:.2f}", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.65, pad=0.025, label="BC share (%)")
    for ext in ["pdf", "png"]:
        fig.savefig(out / ("BC_joint_patterns." + ext), dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args()
    run(a.data_dir, a.output, a.figures)
