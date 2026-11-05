"""Rebuild pointwise human odds-ratio intervals for retained comparisons and strata."""

from pathlib import Path
import argparse, json, csv, numpy as np
from reproduce_primary import collect, table, read, equal, check
from reproduce_validation import inputs

HERE = Path(__file__).resolve().parent
SEED = 2026110407
NBOOT = 5000


def OR(h):
    check(np.all(h > 0), "Zero cell in OR resample:no pseudocount or silent filtering")
    return h[..., 0, 0] * h[..., 1, 1] / (h[..., 0, 1] * h[..., 1, 0])


def interval(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def triple_table(ev, ix):
    w = ev[ix, 0]
    a = ev[ix, 2].astype(int)
    b = ev[ix, 3].astype(int)
    c = ev[ix, 4].astype(int)
    cells = np.stack(
        [
            (w * (a == aa) * (b == bb) * (c == cc)).sum(-1)
            for aa in range(2)
            for bb in range(2)
            for cc in range(2)
        ],
        -1,
    )
    return (
        cells.reshape(cells.shape[:-1] + (2, 2, 2)) / w.sum(-1)[..., None, None, None]
    )


def run(data_dir, output, figures=False):
    output.mkdir(parents=True, exist_ok=True)
    base = read(output / "information_bounds.json")
    raw = read(HERE / "evidence/primary_inputs.json")["cases"]
    extra = read(HERE / "evidence/validation_inputs.json")["cases"]
    lookup = {}
    strata = []
    rows = []
    rng = np.random.default_rng(SEED)
    for c in raw:
        _, ev = collect(c, data_dir)
        m = len(c["targets"])
        kind = c["kind"]
        is_sex = kind == "sex"
        boots = []
        sb = []
        if kind == "triple":
            h = triple_table(ev, np.arange(len(ev)))
            point = OR(h.sum(-3))
            strat = OR(h)
        else:
            h = table(ev, np.arange(len(ev)), m, is_sex)
            if is_sex:
                point = OR(h.sum(-3))
                strat = OR(h)
            else:
                point = OR(h.reshape(m, 2, 2))
        for start in range(0, NBOOT, 100):
            ix = rng.integers(0, len(ev), (100, len(ev)))
            if kind == "triple":
                hh = triple_table(ev, ix)
                boots.extend(OR(hh.sum(-3)))
                sb.extend(OR(hh))
            else:
                hh = table(ev, ix, m, is_sex)
                if is_sex:
                    boots.extend(OR(hh.sum(-3)))
                    sb.extend(OR(hh))
                else:
                    boots.extend(OR(hh.reshape(100, m, 2, 2)))
        ci = interval(np.array(boots))
        if kind == "triple":
            lookup[(c["id"], "BC")] = (float(point), ci.tolist())
            si = interval(np.array(sb))
            for a in range(2):
                strata.append(
                    {
                        "source": c["id"],
                        "target": "BC",
                        "stratum": "A=" + str(a),
                        "human_OR": float(strat[a]),
                        "human_OR95": si[:, a].tolist(),
                    }
                )
        else:
            for j, t in enumerate(c["targets"]):
                lookup[(c["id"], t)] = (float(point[j]), ci[:, j].tolist())
            if is_sex:
                si = interval(np.array(sb))
                for j, t in enumerate(c["targets"]):
                    for x in range(2):
                        strata.append(
                            {
                                "source": c["id"],
                                "target": t,
                                "stratum": ["Male", "Female"][x],
                                "human_OR": float(strat[j, x]),
                                "human_OR95": si[:, j, x].tolist(),
                            }
                        )
        print("Human OR bootstrap rebuilt for source" + c["id"], flush=True)
    c = next(x for x in extra if x["kind"] == "new")
    _, ev, _ = inputs(c, data_dir)
    h = triple_table(ev, np.arange(len(ev)))
    boots = []
    sb = []
    for start in range(0, NBOOT, 100):
        ix = rng.integers(0, len(ev), (100, len(ev)))
        hh = triple_table(ev, ix)
        boots.extend(OR(hh.sum(-3)))
        sb.extend(OR(hh))
    lookup[("66", "BC")] = (float(OR(h.sum(-3))), interval(boots).tolist())
    si = interval(np.array(sb))
    for a in range(2):
        strata.append(
            {
                "source": "66",
                "target": "BC",
                "stratum": "A=" + str(a),
                "human_OR": float(OR(h)[a]),
                "human_OR95": si[:, a].tolist(),
            }
        )
    for i, row in enumerate(base["associations"]):
        p, ci = lookup[(row["source"], row["target"])]
        equal(p, row["human_OR"], "Empirical OR changed")
        row = {
            **row,
            "number": i + 1,
            "human_OR95": ci,
            "human_log_OR95": np.log(ci).tolist(),
            "model_log_OR_span": np.log(row["model_OR_span"]).tolist(),
        }
        rows.append(row)
    result = {
        "posthoc": True,
        "seed": SEED,
        "draws_per_source": NBOOT,
        "sources_resampled": 7,
        "new_API_calls": 0,
        "associations": rows,
        "human_strata": strata,
        "zero_cells_or_discarded_resamples": 0,
        "interval_scope": "Pointwise nominal95 iid-person weighted percentile intervals on selected cohort records. Common rows resampled across targets within a source. Not simultaneous,survey-design,task-selection or future-model coverage. Output spans fixed people/composition/root and collected outputs,not CI.",
    }
    (output / "association_intervals.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (output / "all13_associations_with_human_intervals.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "number",
                "case",
                "human_OR",
                "human_low95",
                "human_high95",
                "model_OR",
                "model_collected_low",
                "model_collected_high",
                "scope",
            ]
        )
        for row in rows:
            w.writerow(
                [
                    row["number"],
                    row["case"],
                    row["human_OR"],
                    *row["human_OR95"],
                    row["model_OR"],
                    *row["model_OR_span"],
                    row["scope"],
                ]
            )
    if figures:
        plot(result, output)
    print(
        json.dumps(
            {
                "human_intervals": [
                    {k: x[k] for k in ["case", "human_OR95", "model_OR_span"]}
                    for x in rows
                ]
            },
            indent=2,
        )
    )
    return result


def plot(d, out):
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
        }
    )
    fig, (ax, key) = plt.subplots(
        1,
        2,
        figsize=(7.0, 5.0),
        gridspec_kw={"width_ratios": [3.5, 2.1]},
        layout="constrained",
    )
    key.axis("off")
    colors = {
        "40": "#3B506B",
        "49": "#55786A",
        "50": "#A78645",
        "55": "#9B4D5B",
        "64": "#55786A",
        "65": "#55786A",
        "66": "#72628D",
    }
    ax.plot([-3.7, 2.9], [-3.7, 2.9], ls="--", color=".5", lw=0.8)
    ax.axvline(0, color=".65", lw=0.6)
    ax.axhline(0, color=".65", lw=0.6)
    offsets = {
        1: (5, 5),
        2: (-13, -2),
        3: (5, -10),
        4: (5, 5),
        5: (5, -6),
        6: (5, -9),
        7: (5, 3),
        8: (5, 3),
        9: (-18, 10),
        10: (8, -12),
        11: (5, 6),
        12: (5, -9),
        13: (5, 5),
    }
    for row in d["associations"]:
        x = row["human_log_OR"]
        y = row["model_log_OR"]
        xl, xh = row["human_log_OR95"]
        yl, yh = row["model_log_OR_span"]
        shape = (
            "s"
            if row["source"] in ["64", "65", "66"]
            else ("^" if row["source"] == "55" else "o")
        )
        ax.errorbar(
            x,
            y,
            xerr=[[x - xl], [xh - x]],
            yerr=[[y - yl], [yh - y]],
            fmt=shape,
            ms=4.5,
            color=colors[row["source"]],
            capsize=1.6,
            lw=0.7,
        )
        if row["number"] in [9, 10]:
            label = "9 Parenting" if row["number"] == 9 else "10 Workplace"
            shift = (32, 5) if row["number"] == 9 else (-30, -17)
            ax.annotate(
                label,
                (x, y),
                xytext=shift,
                textcoords="offset points",
                ha="left" if row["number"] == 9 else "right",
                va="center",
                fontsize=7.2,
                color="#202020",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#202020",
                    "lw": 0.9,
                    "mutation_scale": 7,
                    "shrinkA": 2,
                    "shrinkB": 3,
                },
                zorder=5,
            )
        else:
            ax.annotate(
                str(row["number"]),
                (x, y),
                xytext=offsets[row["number"]],
                textcoords="offset points",
                fontsize=7.5,
            )
    ax.set(
        xlim=(-3.6, 2.8),
        ylim=(-3.6, 2.8),
        xlabel="Human association (log odds ratio)",
        ylabel="Model association (log odds ratio)",
        aspect="equal",
    )
    ax.grid(alpha=0.08)
    names = [
        "W92 Corporate profit",
        "W92 Government size",
        "W92 Federal health",
        "W92 Labor unions",
        "W54 Retirement",
        "W54 Medical debt",
        "W41 Public education",
        "W41 Political division",
        "W29 Parenting",
        "W29 Workplace",
        "W54 Finance1: BC",
        "W54 Finance2: BC",
        "W43 Race: BC",
    ]
    key.text(
        0, 0.97, "Question pairs / answer pairs", va="top", weight="bold", fontsize=9
    )
    for i, (row, name) in enumerate(zip(d["associations"], names)):
        key.text(
            0,
            0.91 - i * 0.045,
            f"{i+1}. {name}",
            fontsize=7.7,
            color=colors[row["source"]],
            va="top",
        )
    key.text(
        0,
        0.29,
        "Dashed line: equal associations\nZero: no association (OR = 1)\n\nHorizontal bars: human 95% intervals\nVertical bars: collected model ranges\n\nCircles: AB pairs\nTriangles: AB pooled over sex\nSquares: BC pooled over A",
        fontsize=7.1,
        va="top",
        linespacing=1.3,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(out / ("all13_log_OR." + ext), dpi=280)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figures", action="store_true")
    a = p.parse_args()
    run(a.data_dir, a.output, a.figures)
