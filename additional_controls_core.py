"""Compute paired source-cue and order contrasts from supplied probabilities and survey arrays."""

import itertools, numpy as np
from sensitivity_core import race_trees, combinations, loss, span
from reproduce_primary import roots, table

SEED = 20261105


def ci(x, alpha=0.05):
    return np.quantile(x, [alpha / 2, 1 - alpha / 2], axis=0).tolist()


def pair_trees(r, v):
    u = v[..., ::3, :]
    q = np.stack([v[..., 3 * j + 1 : 3 * j + 3, :] for j in range(2)], axis=-3)
    p0 = r[..., :, :, None] * u[..., :, None, :]
    p1 = r[..., :, :, None] * q
    return np.stack(
        [p0.reshape(p0.shape[:-2] + (4,)), p1.reshape(p1.shape[:-2] + (4,))], -2
    )


def pair_gain(r, h, v):
    pp = pair_trees(r, v)
    return loss(pp[..., 0, :], h) - loss(pp[..., 1, :], h)


def pair_views(r, h, v):
    pp = pair_trees(r, v)
    return {
        "gain": pair_gain(r, h, v).tolist(),
        "joint_TV": (abs(pp - h[..., None, :]).sum(-1) / 2).tolist(),
        "unconditional_first": v[::3, 0].tolist(),
        "human_first": h.reshape(2, 2, 2).sum(-2)[:, 0].tolist(),
        "joint_tables": pp.tolist(),
    }


def order_views(r, h, v):
    pp = race_trees(r, v)
    ls = loss(pp, h)
    return {
        "losses": ls.tolist(),
        "gains": (ls[0] - ls[1:]).tolist(),
        "joint_TV": (abs(pp - h).sum(-1) / 2).tolist(),
        "order_TV": float(abs(pp[1] - pp[2]).sum() / 2),
        "joint_trees": pp.tolist(),
    }


def run(queries, vectors, pair_ref, pair_ev, fin_ref, fin_ev, nboot=5000):
    v = np.array(vectors)
    means = v.mean(1)

    def vv(fr, vec=means):
        return np.stack(
            [
                vec[i]
                for i, q in enumerate(queries)
                if q["family"] == "pair" and q["frame"] == fr
            ],
            -2,
        )

    finidx = [i for i, q in enumerate(queries) if q["family"] == "finance2"]
    fv = means[finidx]
    pr = roots(pair_ref, np.arange(len(pair_ref)), 2)
    ph = table(pair_ev, np.arange(len(pair_ev)), 2)

    def rr(ix):
        w = fin_ref[ix, 0]
        p = (w * (fin_ref[ix, 2] == 0)).sum(-1) / w.sum(-1)
        return np.stack([p, 1 - p], -1)

    fl = (4 * fin_ev[:, 2] + 2 * fin_ev[:, 3] + fin_ev[:, 4]).astype(int)

    def hh(ix):
        w = fin_ev[ix, 0]
        return np.stack([(w * (fl[ix] == j)).sum(-1) / w.sum(-1) for j in range(8)], -1)

    fr = rr(np.arange(len(fin_ref)))
    fh = hh(np.arange(len(fin_ev)))
    pv = [pair_views(pr, ph, vv(x)) for x in ["rich", "masked"]]
    ov = order_views(fr, fh, fv)
    point = [
        float(np.mean(pv[1]["gain"]) - np.mean(pv[0]["gain"])),
        float(ov["gains"][1] - ov["gains"][0]),
    ]
    # Independent person/cell loss identity for all order arms.
    for pp, l in zip(ov["joint_trees"], ov["losses"]):
        pp = np.array(pp)
        direct = np.average(1 + pp @ pp - 2 * pp[fl], weights=fin_ev[:, 0])
        assert abs(direct - l) < 1e-10
    rng = np.random.default_rng(SEED)
    bp = []
    bpair = []
    bfin = []
    for start in range(0, nboot, 100):
        ri = rng.integers(0, len(pair_ref), (100, len(pair_ref)))
        ei = rng.integers(0, len(pair_ev), (100, len(pair_ev)))
        r2 = rng.integers(0, len(fin_ref), (100, len(fin_ref)))
        e2 = rng.integers(0, len(fin_ev), (100, len(fin_ev)))
        rb = roots(pair_ref, ri, 2)
        hb = table(pair_ev, ei, 2)
        pg = np.stack([pair_gain(rb, hb, vv(x)) for x in ["rich", "masked"]], -2)
        trees = race_trees(rr(r2), fv)
        ls = loss(trees, hh(e2)[:, None, :])
        fg = ls[:, 0, None] - ls[:, 1:]
        bp.extend(
            np.stack([pg[:, 1].mean(-1) - pg[:, 0].mean(-1), fg[:, 1] - fg[:, 0]], -1)
        )
        bpair.extend(pg)
        bfin.extend(fg)
    bp, bpair, bfin = map(np.array, [bp, bpair, bfin])
    sp = []
    for frname in ["rich", "masked"]:
        ii = [
            i
            for i, q in enumerate(queries)
            if q["family"] == "pair" and q["frame"] == frname
        ]
        src = v[ii]
        per = []
        # Disjoint target payloads permit independent extrema for the mean.
        for j in range(2):
            cv = combinations(src[j * 3 : j * 3 + 3])
            u = cv[:, 0]
            q = cv[:, 1:]
            p0 = (pr[j, :, None] * u[:, None, :]).reshape(-1, 4)
            p1 = (pr[j, :, None] * q).reshape(-1, 4)
            per.append(span(loss(p0, ph[j]) - loss(p1, ph[j])))
        sp.append(per)
    fsrc = v[finidx]
    forward = combinations(fsrc[:8])
    fpt = race_trees(fr, forward)
    fg = loss(fpt[:, 0], fh) - loss(fpt[:, 1], fh)
    revsrc = np.concatenate([fsrc[:4], fsrc[8:]], axis=0)
    rev = combinations(revsrc)
    padded = np.concatenate(
        [rev[:, :4], np.broadcast_to(fv[4:8], (len(rev), 4, 2)), rev[:, 4:]], axis=1
    )
    rpt = race_trees(fr, padded)
    rg = loss(rpt[:, 0], fh) - loss(rpt[:, 2], fh)
    delta = []
    dist = []
    fc = combinations(fsrc[4:8])
    rc = combinations(fsrc[8:12])
    for shared in combinations(fsrc[:4]):
        f = np.concatenate([np.broadcast_to(shared, (81, 4, 2)), fc], axis=1)
        rev = np.concatenate(
            [
                np.broadcast_to(shared, (81, 4, 2)),
                np.broadcast_to(fv[4:8], (81, 4, 2)),
                rc,
            ],
            axis=1,
        )
        pf = race_trees(fr, f)[:, 1]
        prv = race_trees(fr, rev)[:, 2]
        lf = loss(pf, fh)
        lr = loss(prv, fh)
        delta.extend([float(lf.min() - lr.max()), float(lf.max() - lr.min())])
        d = abs(pf[:, None, :] - prv[None, :, :]).sum(-1) / 2
        dist.extend([float(d.min()), float(d.max())])
    reps = []
    for rep in range(3):
        pp = [pair_views(pr, ph, vv(x, v[:, rep])) for x in ["rich", "masked"]]
        oo = order_views(fr, fh, v[finidx, rep])
        reps.append(
            {
                "pair_mean_gains": [float(np.mean(x["gain"])) for x in pp],
                "finance2_gains": oo["gains"],
                "order_TV": oo["order_TV"],
                "primary_contrasts": [
                    float(np.mean(pp[1]["gain"]) - np.mean(pp[0]["gain"])),
                    float(oo["gains"][1] - oo["gains"][0]),
                ],
            }
        )
    ps = [
        float(np.mean(np.array(sp[1])[:, 0]) - np.mean(np.array(sp[0])[:, 1])),
        float(np.mean(np.array(sp[1])[:, 1]) - np.mean(np.array(sp[0])[:, 0])),
    ]
    primary = {
        name: {
            "estimate": point[j],
            "conditional_person95": ci(bp[:, j]),
            "conditional_person97_5": ci(bp[:, j], 0.025),
            "collected_output_span": ps if j == 0 else span(delta),
        }
        for j, name in enumerate(
            [
                "W54_mask_minus_named_mean_pair_gain",
                "Finance2_reverse_minus_forward_gain",
            ]
        )
    }
    return {
        "seed": SEED,
        "bootstrap_replicates": nboot,
        "primary_contrasts": primary,
        "pair_frame_order": ["rich", "masked"],
        "pair_readouts": pv,
        "pair_gain95": np.quantile(bpair, [0.025, 0.975], axis=0)
        .transpose(1, 2, 0)
        .tolist(),
        "pair_mean_gain95": [ci(bpair[:, j].mean(-1)) for j in range(2)],
        "pair_gain_spans": sp,
        "finance2": ov,
        "finance2_gain95": np.quantile(bfin, [0.025, 0.975], axis=0).T.tolist(),
        "finance2_gain_spans": [span(fg), span(rg)],
        "finance2_order_TV_span": span(dist),
        "label_free_at_least_one_order_TV_error_lower_bound": ov["order_TV"] / 2,
        "whole_repeats": reps,
        "pair_reference_A": pr.tolist(),
        "human_pairs": ph.tolist(),
        "finance2_reference_A": fr.tolist(),
        "finance2_human_joint8": fh.tolist(),
        "people": {
            "pair_assigned_evaluation": len(pair_ev),
            "finance2_evaluation": len(fin_ev),
            "finance2_reference": len(fin_ref),
        },
        "scope": "Targeted reused-material sensitivity;local pre-call Brier contrasts,posthoc diagnostics,no external registration,no task rates,no identification of memory or future-output variance.",
    }
