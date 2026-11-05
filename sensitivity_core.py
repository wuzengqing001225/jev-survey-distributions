"""Compute joint completion trees and respondent/output sensitivity readouts."""

import itertools
import numpy as np

SEED = 20261104
CELLS = list(itertools.product(range(2), repeat=3))


def equal(a, b, msg):
    if not np.allclose(a, b, atol=1e-10, rtol=0):
        raise RuntimeError(msg)


def ci(x, alpha=0.05):
    return np.quantile(x, [alpha / 2, 1 - alpha / 2], axis=0).tolist()


def span(x):
    return [float(np.min(x)), float(np.max(x))]


def loss(p, h):
    return 1 + (p * p).sum(-1) - 2 * (p * h).sum(-1)


def params(queries, v, family, frame):
    out = {}
    for i, q in enumerate(queries):
        if q["family"] == family and q["frame"] == frame:
            out[(q["branch"], q.get("x"), q.get("a"), q.get("given"))] = v[..., i, :]
    return out


def race_vectors(q):
    return np.stack(
        [
            q[(branch, None, a, g)]
            for branch, a, g in [("B_A", a, None) for a in range(2)]
            + [("C_A", a, None) for a in range(2)]
            + [("C_AB", a, b) for a, b in itertools.product(range(2), repeat=2)]
            + (
                [("B_AC", a, c) for a, c in itertools.product(range(2), repeat=2)]
                if ("B_AC", None, 0, 0) in q
                else []
            )
        ],
        -2,
    )


def race_trees(r, v):
    qb = v[..., :2, :]
    qc = v[..., 2:4, :]
    qcb = v[..., 4:8, :].reshape(v.shape[:-2] + (2, 2, 2))
    separate = np.stack(
        [r[..., a] * qb[..., a, b] * qc[..., a, c] for a, b, c in CELLS], -1
    )
    forward = np.stack(
        [r[..., a] * qb[..., a, b] * qcb[..., a, b, c] for a, b, c in CELLS], -1
    )
    result = [separate, forward]
    if v.shape[-2] == 12:
        qbc = v[..., 8:12, :].reshape(v.shape[:-2] + (2, 2, 2))
        result.append(
            np.stack(
                [r[..., a] * qc[..., a, c] * qbc[..., a, c, b] for a, b, c in CELLS], -1
            )
        )
    return np.stack(result, -2)


def race_gains(r, h, rich, masked):
    p = race_trees(r, rich)
    m = race_trees(r, masked)
    l = np.stack([loss(p[..., i, :], h) for i in range(3)], -1)
    lm = np.stack([loss(m[..., i, :], h) for i in range(2)], -1)
    # Fwd/rev shares the same separate baseline within the rich frame.
    arms = np.stack(
        [l[..., 0] - l[..., 1], l[..., 0] - l[..., 2], lm[..., 0] - lm[..., 1]], -1
    )
    return (
        arms,
        np.stack([l[..., 1] - l[..., 2], arms[..., 2] - arms[..., 0]], -1),
        p,
        m,
    )


def workplace_deltas(q, ev):
    x, a, y = ev[:, 1].astype(int), ev[:, 2].astype(int), ev[:, 4].astype(int)
    ux = np.stack([q[("X", xx, None, None)] for xx in range(2)], -2)
    xa = np.stack(
        [q[("XA", xx, aa, None)] for xx, aa in itertools.product(range(2), repeat=2)],
        -2,
    ).reshape(ux.shape[:-2] + (2, 2, 2))
    return 2 * (ux[..., x, 1 - y] ** 2 - xa[..., x, a, 1 - y] ** 2)


def combinations(v):
    return np.array([np.stack(z) for z in itertools.product(*v)])


def run(queries, vectors, ref, ev, work_ev, nboot=5000):
    # ref: (w,A); ev/work_ev:(w,X,A,B,C). Same raw cohorts as studies55/66.
    v = np.asarray(vectors)
    means = v.mean(1)
    rr = lambda idx: np.stack(
        [np.average(ref[idx, 1] == a, weights=ref[idx, 0], axis=-1) for a in range(2)],
        -1,
    )
    r = rr(np.arange(len(ref)))
    w = ev[:, 0]
    lab = (4 * ev[:, 2] + 2 * ev[:, 3] + ev[:, 4]).astype(int)

    def human(ii):
        ew = w[ii]
        return np.stack(
            [(ew * (lab[ii] == j)).sum(-1) / ew.sum(-1) for j in range(8)], -1
        )

    h = human(np.arange(len(ev)))
    rich = race_vectors(params(queries, means, "race", "rich"))
    masked = race_vectors(params(queries, means, "race", "masked"))
    arms, prim, p, m = race_gains(r, h, rich, masked)
    wd = np.stack(
        [
            workplace_deltas(params(queries, means, "workplace", fr), work_ev)
            for fr in ["rich", "masked"]
        ],
        -1,
    )
    wg = np.average(wd, axis=0, weights=work_ev[:, 0])
    primary = np.array([prim[0], wg[1] - wg[0], prim[1]])
    # Independent direct-person scoring checks all three actual joint trees.
    for i in range(3):
        equal(
            np.average(1 + (p[i] * p[i]).sum() - 2 * p[i, lab], weights=w),
            loss(p[i], h),
            "Person/table loss mismatch",
        )
    repeat = []
    for k in range(3):
        vk = v[:, k]
        a, b, _, _ = race_gains(
            r,
            h,
            race_vectors(params(queries, vk, "race", "rich")),
            race_vectors(params(queries, vk, "race", "masked")),
        )
        ww = np.array(
            [
                np.average(
                    workplace_deltas(params(queries, vk, "workplace", fr), work_ev),
                    weights=work_ev[:, 0],
                )
                for fr in ["rich", "masked"]
            ]
        )
        repeat.append(
            {
                "race_arm_gains": a.tolist(),
                "workplace_arm_gains": ww.tolist(),
                "primary_contrasts": [float(b[0]), float(ww[1] - ww[0]), float(b[1])],
            }
        )
    rng = np.random.default_rng(SEED)
    bp = []
    ba = []
    bw = []
    for _ in range(0, nboot, 100):
        ri = rng.integers(0, len(ref), (100, len(ref)))
        ei = rng.integers(0, len(ev), (100, len(ev)))
        wi = rng.integers(0, len(work_ev), (100, len(work_ev)))
        rb = rr(ri)
        hb = human(ei)
        ab, pb, _, _ = race_gains(rb, hb, rich, masked)
        ww = work_ev[wi, 0]
        wb = (wd[wi] * ww[..., None]).sum(1) / ww.sum(1)[:, None]
        bp.extend(np.stack([pb[:, 0], wb[:, 1] - wb[:, 0], pb[:, 1]], -1))
        ba.extend(ab)
        bw.extend(wb)
    bp, ba, bw = map(np.array, [bp, ba, bw])
    # Finite observed-output spans, preserving shared B|A and C|A across orders.
    rv = race_vectors(params(queries, v.transpose(1, 0, 2), "race", "rich")).transpose(
        1, 0, 2
    )
    mv = race_vectors(
        params(queries, v.transpose(1, 0, 2), "race", "masked")
    ).transpose(1, 0, 2)
    fvar = combinations(rv[:8])
    fpt = race_trees(r, fvar)
    fg = loss(fpt[:, 0], h) - loss(fpt[:, 1], h)
    rsource = np.concatenate([rv[:4], rv[8:]], axis=0)
    rvar = combinations(rsource)
    # Place arbitrary positive forward conditionals solely to use common indexing.
    padded = np.concatenate(
        [
            rvar[..., :4, :],
            np.broadcast_to(rich[4:8], rvar.shape[:-2] + (4, 2)),
            rvar[..., 4:, :],
        ],
        -2,
    )
    rpt = race_trees(r, padded)
    rg = loss(rpt[:, 0], h) - loss(rpt[:, 2], h)
    mvar = combinations(mv)
    mpt = race_trees(r, mvar)
    mg = loss(mpt[:, 0], h) - loss(mpt[:, 1], h)
    orderlo = []
    orderhi = []
    for shared in combinations(rv[:4]):
        vf = np.concatenate(
            [np.broadcast_to(shared, (81, 4, 2)), combinations(rv[4:8])], axis=1
        )
        vr = np.concatenate(
            [
                np.broadcast_to(shared, (81, 4, 2)),
                np.broadcast_to(rich[4:8], (81, 4, 2)),
                combinations(rv[8:12]),
            ],
            axis=1,
        )
        lf = loss(race_trees(r, vf)[:, 1], h)
        lr = loss(race_trees(r, vr)[:, 2], h)
        orderlo.append(lf.min() - lr.max())
        orderhi.append(lf.max() - lr.min())
    workspans = []
    for fr in ["rich", "masked"]:
        qq = [q for q in queries if q["family"] == "workplace" and q["frame"] == fr]
        ii = [queries.index(q) for q in qq]
        xv = combinations(v[ii])
        g = []
        for z in xv:
            qmap = {
                (q["branch"], q.get("x"), q.get("a"), q.get("given")): z[j]
                for j, q in enumerate(qq)
            }
            g.append(np.average(workplace_deltas(qmap, work_ev), weights=work_ev[:, 0]))
        workspans.append(span(g))
    observed_primary = [
        [float(min(orderlo)), float(max(orderhi))],
        [workspans[1][0] - workspans[0][1], workspans[1][1] - workspans[0][0]],
        [float(mg.min() - fg.max()), float(mg.max() - fg.min())],
    ]
    names = [
        "race_reverse_minus_forward_gain",
        "workplace_mask_minus_rich_increment",
        "race_mask_minus_rich_writeback_gain",
    ]
    fullci = np.quantile(bp, [0.05 / 6, 1 - 0.05 / 6], axis=0).T
    return {
        "analysis_version": "2026-11-04",
        "reference_people": len(ref),
        "race_evaluation_people": len(ev),
        "workplace_evaluation_people": len(work_ev),
        "primary_contrasts": {
            name: {
                "estimate": float(primary[i]),
                "conditional_person95": ci(bp[:, i]),
                "conditional_person98_333": fullci[i].tolist(),
                "collected_output_span": observed_primary[i],
            }
            for i, name in enumerate(names)
        },
        "race_arm_order": [
            "rich_separate",
            "rich_forward",
            "rich_reverse",
            "masked_separate",
            "masked_forward",
        ],
        "race_losses": [float(loss(p[i], h)) for i in range(3)]
        + [float(loss(m[i], h)) for i in range(2)],
        "race_arm_gains": arms.tolist(),
        "race_arm_gains95": np.quantile(ba, [0.025, 0.975], axis=0).T.tolist(),
        "race_gain_spans": [span(fg), span(rg), span(mg)],
        "workplace_frame_order": ["rich", "masked"],
        "workplace_gains": wg.tolist(),
        "workplace_gain95": np.quantile(bw, [0.025, 0.975], axis=0).T.tolist(),
        "workplace_gain_spans": workspans,
        "whole_repeats": repeat,
        "reference_A": r.tolist(),
        "human_joint8": h.tolist(),
        "race_joint_trees": np.concatenate([p, m], axis=0).tolist(),
        "race_TV_to_human": (
            abs(np.concatenate([p, m], axis=0) - h).sum(-1) / 2
        ).tolist(),
        "forward_reverse_TV": float(abs(p[1] - p[2]).sum() / 2),
        "original_human_data_reused": True,
        "scope": "Targeted reused-material sensitivity;conditional fixed-model-mean nominal person intervals;three-primary Bonferroni only;not external preregistration,model-noise CI,task-general inference or memory identification.",
    }
