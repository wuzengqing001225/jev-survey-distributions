"""A5 check: whose weights? Pair and W29 total-probability gaps in A5 used HUMAN anchor shares (u(a) was never requested).
Weight-free readouts: (1) is the less-conditioned forecast inside the range of the conditional forecasts (required for ANY P(A))?
(2) the anchor share P(a=0) that would make the model coherent, compared with the human share."""
from common import *
import itertools
cases = build_cases(); out = []
def implied(d, q0, q1):   # d = P*q0 + (1-P)*q1
    return (d - q1) / (q0 - q1)
print(f"{'case':14s} {'direct':>7s} {'cond(a0)':>8s} {'cond(a1)':>8s} | inside range? min gap pp [over outputs] | implied P(a0) [range] | human P(a0) weighted / equal")
for c in cases:
    if c["kind"] == "triple" or (c["kind"] == "pair" and c["sub"] == "w92"): continue
    groups = [(c["u"], c["q"][0], c["q"][1], None)] if c["kind"] == "pair" else [(c["px"][x], c["q"][2*x], c["q"][2*x+1], x) for x in range(2)]
    for d3, q03, q13, x in groups:
        d, q0, q1 = d3.mean(), q03.mean(), q13.mean()
        lo, hi = min(q0, q1), max(q0, q1); mingap = max(0, d - hi, lo - d)
        gaps, imps = [], []
        for i, j, k in itertools.product(range(3), repeat=3):
            l2, h2 = min(q03[j], q13[k]), max(q03[j], q13[k]); gaps.append(max(0, d3[i] - h2, l2 - d3[i])); imps.append(implied(d3[i], q03[j], q13[k]))
        hw = {}
        for wt in (True, False):
            Href, Hev, _, _ = tables(c, c["orig_ref"], weighted=wt)
            if c["kind"] == "pair": hw[wt] = anchor_of(c, Href)[0]
            else:
                H3 = Hev.reshape(2, 2, 2); hw[wt] = H3[x, 0].sum() / H3[x].sum()
        nm = c["name"] + ("" if x is None else f" sex={x}")
        out.append(dict(case=nm, direct=float(d), cond=[float(q0), float(q1)], inside_range=bool(mingap == 0), min_gap_pp=float(100*mingap),
                        min_gap_range_pp=[float(100*min(gaps)), float(100*max(gaps))], implied_anchor=float(implied(d, q0, q1)),
                        implied_anchor_range=[float(min(imps)), float(max(imps))], human_anchor_weighted=float(hw[True]), human_anchor_equal=float(hw[False])))
        print(f"{nm:20s} {100*d:5.1f} {100*q0:8.1f} {100*q1:8.1f} | {'yes' if mingap==0 else 'NO ':3s} {100*mingap:4.1f} [{100*min(gaps):.1f},{100*max(gaps):.1f}] | "
              f"{implied(d,q0,q1):5.2f} [{min(imps):.2f},{max(imps):.2f}] | {hw[True]:.2f} / {hw[False]:.2f}")
(OUT / "a5c_implied_anchor.json").write_text(json.dumps(out, indent=1))
