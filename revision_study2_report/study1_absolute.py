"""Absolute losses behind the 13 primary gains of the selected cases, in the original comparison of each case.
Writes study1_absolute.json: the primary Brier score of the control and of the treatment (their difference is the
published gain), and the joint TV of both completions against the evaluation respondents. No model is called."""
import json, sys
from pathlib import Path
RPT = Path(__file__).resolve().parent; sys.path.insert(0, str(RPT.parent / "revision_offline_A_20261204"))
from common import *
def primary_losses(case, pr, Href, Hev):
    k = case["kind"]
    if k == "pair" and case["sub"] == "w92":
        a = anchor_of(case, Hev); return indiv_brier(case, cond(case, pr, a, 0), Hev), indiv_brier(case, cond(case, pr, a, 1), Hev)
    if k == "sex": return indiv_brier(case, cond(case, pr, None, 0), Hev), indiv_brier(case, cond(case, pr, None, 1), Hev)
    r = anchor_of(case, Href); return brier(gen(case, cond(case, pr, r, 0), r), Hev), brier(gen(case, cond(case, pr, r, 1), r), Hev)
out = {}; ex = json.loads((RPT.parent / "revision_offline_A_20261204" / "results" / "a5_a6_existing.json").read_text())["absolute"]
for c in build_cases():
    Href, Hev, nr, ne = tables(c, c["orig_ref"]); pr = probs(c); b0, b1 = primary_losses(c, pr, Href, Hev)
    assert abs((b0 - b1) - primary_gain(c, pr, Href, Hev)) < 1e-12
    w = ex[c["name"]]["weighted"]; assert abs(w["primary_gain"] - (b0 - b1)) < 1e-9
    out[c["name"]] = dict(brier_control=float(b0), brier_treatment=float(b1), gain=float(b0 - b1), tv_control=w["tv"]["control"], tv_treatment=w["tv"]["treatment"], tv_uniform=w["tv"]["uniform"],
                          logor_human=w["logor"]["human"], logor_treatment=w["logor"]["treatment"], n_ref=nr, n_ev=ne)
    print(f"{c['name']:14s} Brier {b0:.4f} -> {b1:.4f} (gain {b0-b1:+.4f}) | joint TV {100*w['tv']['control']:.1f} -> {100*w['tv']['treatment']:.1f}")
(RPT / "study1_absolute.json").write_text(json.dumps(out, indent=1) + "\n")
