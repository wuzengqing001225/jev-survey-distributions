"""A5 supplement: weighted vs equal-weight human targets for population-only shares and pair generators."""
from common import *
cases = build_cases(); out = {}
print("population-only first-option share (%): model | human weighted | human equal-weight | error weighted / equal (pp)")
for c in cases:
    pr = probs(c); row = {}
    for wt in (True, False):
        Href, Hev, _, _ = tables(c, c["orig_ref"], weighted=wt)
        key = "weighted" if wt else "equal"
        hb = assoc_table(c, Hev)[:, 0].sum() if c["kind"] != "triple" else None
        row[key] = dict(human_target_share=None if hb is None else float(hb))
        if Href is not None:
            r = anchor_of(c, Href); t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
            row[key].update(anchor=r.tolist(), tv_control=float(tv(t0, Hev)), tv_treatment=float(tv(t1, Hev)),
                            or_human=float(odds(assoc_table(c, Hev))), or_treatment=float(odds(assoc_table(c, t1))),
                            cond_human=(Hev.reshape(c["nA"], -1)[:, 0] / Hev.reshape(c["nA"], -1).sum(1)).tolist() if c["kind"] != "triple" else None)
    out[c["name"]] = row
    m = c["u"].mean() if c.get("u") is not None else (c["P"].mean() if c.get("P") is not None else None)
    if m is not None:
        hw, he = row["weighted"]["human_target_share"], row["equal"]["human_target_share"]
        print(f"{c['name']:14s} {100*m:5.1f} | {100*hw:5.1f} | {100*he:5.1f} | {100*abs(m-hw):5.1f} / {100*abs(m-he):5.1f}")
print("joint TV (%) control/treatment and OR human vs model: weighted || equal-weight")
for k, r in out.items():
    if "tv_control" in r["weighted"]:
        w, e = r["weighted"], r["equal"]
        print(f"{k:14s} {100*w['tv_control']:5.1f}/{100*w['tv_treatment']:5.1f} OR {w['or_human']:.2f} vs {w['or_treatment']:.2f} || {100*e['tv_control']:5.1f}/{100*e['tv_treatment']:5.1f} OR {e['or_human']:.2f} vs {e['or_treatment']:.2f}")
c = next(z for z in cases if z["name"] == "W54 FINANCEb")
print("W54 retirement | savings yes/no: model", c["q"].mean(1).round(3), "human weighted", np.round(out["W54 FINANCEb"]["weighted"]["cond_human"], 3), "equal", np.round(out["W54 FINANCEb"]["equal"]["cond_human"], 3),
      "anchor w/e", np.round(out["W54 FINANCEb"]["weighted"]["anchor"], 3), np.round(out["W54 FINANCEb"]["equal"]["anchor"], 3))
c = next(z for z in cases if z["name"] == "W29 DIFF1E")
print("W29 workplace cond human weighted", np.round(out["W29 DIFF1E"]["weighted"]["cond_human"], 3), "equal", np.round(out["W29 DIFF1E"]["equal"]["cond_human"], 3), "model", c["q"].mean(1).round(3))
(OUT / "a5b_weights.json").write_text(json.dumps(out, indent=1))
