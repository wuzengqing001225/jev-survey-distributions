from common import *
cases = build_cases()
paper = {"W92 BUSPROFIT":0.0740,"W92 GOVSIZE1":0.0275,"W92 GOVTHC":0.0402,"W92 INSTN":0.0246,"W54 FINANCEb":0.0258,"W54 DEBTe":0.0048,
         "W41 HAPPENf":0.0604,"W41 HAPPENj":0.0332,"W29 DIFF1C":0.0012,"W29 DIFF1E":-0.2530,"Finance1":-0.0013,"Finance2":-0.0003,"Race":-0.0309}
for c in cases:
    Href, Hev, nr, ne = tables(c, c["orig_ref"])
    pr = probs(c)
    g = primary_gain(c, pr, Href, Hev)
    line = f"{c['name']:14s} n_ref={nr:5d} n_ev={ne:5d} gain={g:+.4f} paper={paper[c['name']]:+.4f}"
    if Href is not None:
        r = anchor_of(c, Href)
        t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
        line += f"  TV ctrl={100*tv(t0,Hev):.1f} trt={100*tv(t1,Hev):.1f}  OR h={odds(assoc_table(c,Hev)):.3f} m={odds(assoc_table(c,t1)):.3f}"
    print(line)
