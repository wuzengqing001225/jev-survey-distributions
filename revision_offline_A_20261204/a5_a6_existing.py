"""A5: coherence of existing requests, same-quantity prompt variants, equal-weight results, absolute losses, full tables.
A6: numerical check of the Brier decomposition and concordance of Brier gain with other readouts."""
from common import *
import itertools
cases = build_cases(); byname = {c["name"]: c for c in cases}
out = {"coherence": [], "prompt_variants": {}, "unweighted": {}, "absolute": {}, "tables": {}, "concordance": [], "decomposition": {}}
S = json.loads((REL / "sensitivity_inputs.json").read_text()); A = json.loads((REL / "additional_control_inputs.json").read_text())
V = json.loads((REL / "validation_inputs.json").read_text()); ctx = next(z for z in V["cases"] if z["kind"] == "context")

# ---------- A5a total-probability coherence ----------
def rng3(f, arrs):
    """point at mean probabilities and min/max over all combinations of the collected responses"""
    vals = [f(*[a[..., i] if False else None for a in arrs])] if False else []
    idx = [range(3)] * sum(a.shape[0] if a.ndim == 2 else 1 for a in arrs)
    flat = [a if a.ndim == 2 else a[None] for a in arrs]
    rows = np.concatenate(flat, 0)                       # (nreq, 3)
    for combo in itertools.product(range(3), repeat=rows.shape[0]):
        vals.append(f(rows[np.arange(rows.shape[0]), combo]))
    return float(f(rows.mean(1))), float(min(vals)), float(max(vals))
def add(case, what, direct, implied, human, lo, hi):
    out["coherence"].append(dict(case=case, quantity=what, direct=direct, implied=implied, gap_pp=100 * (direct - implied),
                                 gap_range_pp=[100 * lo, 100 * hi], human=human))
for c in cases:
    Href, Hev, _, _ = tables(c, c["orig_ref"])
    if c["kind"] == "pair" and c["sub"] == "anchored":
        r = anchor_of(c, Href); hb = Hev.reshape(2, 2).sum(0)[0]
        f = lambda v: v[0] - (r * v[1:3]).sum()
        g, lo, hi = rng3(f, [c["u"], c["q"]])
        add(c["name"], "u(b) vs sum_a r(a)q(b|a)", float(c["u"].mean()), float((r * c["q"].mean(1)).sum()), float(hb), lo, hi)
    if c["kind"] == "sex":
        H3 = Hev.reshape(2, 2, 2); px_h = H3.sum((1, 2)); pa_x = H3.sum(2) / H3.sum((1, 2))[:, None]; hb = H3.sum((0, 1))[0]
        f = lambda v: v[0] - (px_h * v[1:3]).sum()
        g, lo, hi = rng3(f, [c["P"], c["px"]])
        add(c["name"], "P(b) vs sum_x P(x)q(b|x)", float(c["P"].mean()), float((px_h * c["px"].mean(1)).sum()), float(hb), lo, hi)
        for x in range(2):
            f = lambda v, x=x: v[0] - (pa_x[x] * v[1:3]).sum()
            g, lo, hi = rng3(f, [c["px"][x], c["q"][2 * x:2 * x + 2]])
            add(c["name"], f"q(b|sex={x}) vs sum_a P(a|x)q(b|x,a)", float(c["px"][x].mean()), float((pa_x[x] * c["q"][2 * x:2 * x + 2].mean(1)).sum()),
                float((H3[x, :, 0].sum() / H3[x].sum())), lo, hi)
    if c["kind"] == "triple":
        H3 = Hev.reshape(2, 2, 2)
        for a in range(2):
            def f(v):
                qb, qc, qs0, qs1 = v
                return qc - (qb * qs0 + (1 - qb) * qs1)
            g, lo, hi = rng3(f, [c["qb"][a], c["qc"][a], c["qs"][2 * a], c["qs"][2 * a + 1]])
            qb, qs = c["qb"][a].mean(), c["qs"][2 * a:2 * a + 2].mean(1)
            add(c["name"], f"qC(c|a={a}) vs sum_b qB(b|a)qC(c|a,b)", float(c["qc"][a].mean()), float(qb * qs[0] + (1 - qb) * qs[1]),
                float(H3[a, :, 0].sum() / H3[a].sum()), lo, hi)
def kp(src, key):
    q = next(z for z in src["queries"] if z["key"] == key); opts = src["catalog"][q["target"]]["options"]
    return np.array([(lambda pr: pr[opts[0]] / sum(pr[o] for o in opts))(s["response"]["answers"]["answer"]["probabilities"]) for s in src["cached"][key]])
# reverse-order coherence from the matched order batches (Race: sensitivity; Finance2: additional controls)
for nm, src, pre in (("Race (order batch)", S, "race|rich|{}|None|{}|{}"), ("Finance2 (order batch)", A, "finance2|{}|{}|{}")):
    Hev = tables(byname[nm.split(" ")[0]], byname[nm.split(" ")[0]]["orig_ref"])[1].reshape(2, 2, 2)
    for a in range(2):
        qb, qc = kp(src, pre.format("B_A", a, None)), kp(src, pre.format("C_A", a, None))
        qcab = np.stack([kp(src, pre.format("C_AB", a, b)) for b in range(2)]); qbac = np.stack([kp(src, pre.format("B_AC", a, k)) for k in range(2)])
        f = lambda v: v[1] - (v[0] * v[2] + (1 - v[0]) * v[3])
        g, lo, hi = rng3(f, [qb, qc, qcab])
        add(nm, f"qC(c|a={a}) vs sum_b qB(b|a)qC(c|a,b)", float(qc.mean()), float(qb.mean() * qcab[0].mean() + (1 - qb.mean()) * qcab[1].mean()),
            float(Hev[a, :, 0].sum() / Hev[a].sum()), lo, hi)
        f = lambda v: v[0] - (v[1] * v[2] + (1 - v[1]) * v[3])
        g, lo, hi = rng3(f, [qb, qc, qbac])
        add(nm, f"qB(b|a={a}) vs sum_c qC(c|a)qB(b|a,c)", float(qb.mean()), float(qc.mean() * qbac[0].mean() + (1 - qc.mean()) * qbac[1].mean()),
            float(Hev[a, 0, :].sum() / Hev[a].sum()), lo, hi)
    if nm.startswith("Finance2"):   # R4: car-loan prevalence under the two orders
        c = byname["Finance2"]; r = anchor_of(c, tables(c, c["orig_ref"])[0])
        fw = sum(r[a] * (kp(src, pre.format("B_A", a, None)).mean() * kp(src, pre.format("C_AB", a, 0)).mean() + (1 - kp(src, pre.format("B_A", a, None)).mean()) * kp(src, pre.format("C_AB", a, 1)).mean()) for a in range(2))
        rv = sum(r[a] * kp(src, pre.format("C_A", a, None)).mean() for a in range(2))
        out["finance2_car_loan_share_by_order"] = dict(forward=float(fw), reverse=float(rv), human=float(Hev[:, :, 0].sum()))

# ---------- A5b the same quantity under different request variants ----------
P = json.loads((REL / "primary_inputs.json").read_text()); pc = {str(z["id"]): z for z in P["cases"]}
vraw = next(z for z in V["cases"] if z["kind"] == "new")
def pv(label, entries):
    out["prompt_variants"][label] = {k: dict(mean=float(v.mean()), responses=[float(x) for x in v]) for k, v in entries.items()}
    m = [v.mean() for v in entries.values()]; out["prompt_variants"][label]["spread_pp"] = float(100 * (max(m) - min(m)))
for a in range(2):
    pv(f"retirement | savings={a}", {"pair request": kp(pc["49"], f"FINANCEb_W54|{a}"), "triple-cohort request (Finance1)": kp(pc["64"], f"FINANCEb_W54|A{a}|BNone"),
        "pair + dates, named": kp(A, f"pair|rich|0|{a}"), "pair + dates, masked": kp(A, f"pair|masked|0|{a}")})
    pv(f"medical debt | savings={a}", {"pair request": kp(pc["49"], f"DEBTe_W54|{a}"), "triple-cohort request (Finance1)": kp(pc["64"], f"DEBTe_W54|A{a}|BNone"),
        "pair + dates, named": kp(A, f"pair|rich|1|{a}"), "pair + dates, masked": kp(A, f"pair|masked|1|{a}")})
pv("retirement, population only", {"pair request": kp(pc["49"], "FINANCEb_W54|unconditional"), "pair + dates, named": kp(A, "pair|rich|0|unconditional"), "pair + dates, masked": kp(A, "pair|masked|0|unconditional")})
pv("medical debt, population only", {"pair request": kp(pc["49"], "DEBTe_W54|unconditional"), "pair + dates, named": kp(A, "pair|rich|1|unconditional"), "pair + dates, masked": kp(A, "pair|masked|1|unconditional")})
for x in range(2):
    pv(f"workplace | sex={x}", {"original": kp(pc["55"], f"DIFF1E_W29|X|{x}|None"), "context original (repeat)": kp(ctx, f"original|DIFF1E_W29|X|{x}|None"),
        "explicit history": kp(ctx, f"explicit|DIFF1E_W29|X|{x}|None"), "explicit, named batch": kp(S, f"workplace|rich|X|{x}|None|None"), "explicit, masked": kp(S, f"workplace|masked|X|{x}|None|None")})
    for a in range(2):
        pv(f"workplace | sex={x}, traditional={a}", {"original": kp(pc["55"], f"DIFF1E_W29|XA|{x}|{a}"), "context original (repeat)": kp(ctx, f"original|DIFF1E_W29|XA|{x}|{a}"),
            "explicit history": kp(ctx, f"explicit|DIFF1E_W29|XA|{x}|{a}"), "explicit, named batch": kp(S, f"workplace|rich|XA|{x}|{a}|None"), "explicit, masked": kp(S, f"workplace|masked|XA|{x}|{a}|None")})
B_, C_ = "RACESURV10_W43", "RACESURV16_W43"
for a in range(2):
    pv(f"race relations | A={a}", {"original": kp(vraw, f"{B_}|A{a}|BNone"), "repeat batch": kp(S, f"race|rich|B_A|None|{a}|None"), "masked": kp(S, f"race|masked|B_A|None|{a}|None")})
    pv(f"improvement focus | A={a}", {"original": kp(vraw, f"{C_}|A{a}|BNone"), "repeat batch": kp(S, f"race|rich|C_A|None|{a}|None"), "masked": kp(S, f"race|masked|C_A|None|{a}|None")})
    for b in range(2):
        pv(f"improvement focus | A={a}, B={b}", {"original": kp(vraw, f"{C_}|A{a}|B{b}"), "repeat batch": kp(S, f"race|rich|C_AB|None|{a}|{b}"), "masked": kp(S, f"race|masked|C_AB|None|{a}|{b}")})

# ---------- A5c equal weights, absolute losses, tables; A6 concordance ----------
for c in cases:
    pr = probs(c)
    row = {}
    for wt in (True, False):
        Href, Hev, nr, ne = tables(c, c["orig_ref"], weighted=wt)
        g = primary_gain(c, pr, Href, Hev)
        d = dict(primary_gain=float(g), human_table=Hev.tolist())
        if Href is not None:
            r = anchor_of(c, Href)
            t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
        else:   # W92: full sample, own A margin (no split in the paper)
            r = anchor_of(c, Hev); t0, t1 = gen(c, cond(c, pr, r, 0), r), gen(c, cond(c, pr, r, 1), r)
        nR = c["K"] // c["nA"]; unif = (r[:, None] * np.full((c["nA"], nR), 1 / nR)).reshape(-1)
        lh = np.log(odds(assoc_table(c, Hev)))
        d.update(control_table=t0.tolist(), treatment_table=t1.tolist(),
                 joint_brier=dict(control=float(brier(t0, Hev)), treatment=float(brier(t1, Hev)), uniform=float(brier(unif, Hev)),
                                  human_floor=float(1 - (Hev**2).sum()), reference_half=None if Href is None else float(brier(Href, Hev))),
                 l2=dict(control=float(((t0 - Hev)**2).sum()), treatment=float(((t1 - Hev)**2).sum())),
                 tv=dict(control=float(tv(t0, Hev)), treatment=float(tv(t1, Hev)), uniform=float(tv(unif, Hev))),
                 logor=dict(human=float(lh), control=float(np.log(odds(assoc_table(c, t0)))), treatment=float(np.log(odds(assoc_table(c, t1))))),
                 n_ref=nr, n_ev=ne)
        at_h, at0, at1 = assoc_table(c, Hev), assoc_table(c, t0), assoc_table(c, t1)
        d["cell00_error_pp"] = dict(control=float(100 * (at0[0, 0] - at_h[0, 0])), treatment=float(100 * (at1[0, 0] - at_h[0, 0])))
        d["target_share_error_pp"] = dict(control=float(100 * (at0[:, 0].sum() - at_h[:, 0].sum())), treatment=float(100 * (at1[:, 0].sum() - at_h[:, 0].sum())))
        # identity check: Brier = L2 + (1 - ||H||^2)
        assert abs(brier(t1, Hev) - (((t1 - Hev)**2).sum() + 1 - (Hev**2).sum())) < 1e-12
        row["weighted" if wt else "equal_weight"] = d
    out["absolute"][c["name"]] = row
    w_, e_ = row["weighted"], row["equal_weight"]
    out["unweighted"][c["name"]] = dict(gain_weighted=w_["primary_gain"], gain_equal=e_["primary_gain"], tv_trt_weighted=w_["tv"]["treatment"], tv_trt_equal=e_["tv"]["treatment"])
    out["concordance"].append(dict(case=c["name"], primary_gain=w_["primary_gain"], joint_l2_gain=w_["l2"]["control"] - w_["l2"]["treatment"],
        tv_gain_pp=100 * (w_["tv"]["control"] - w_["tv"]["treatment"]),
        logor_error_reduction=abs(w_["logor"]["control"] - w_["logor"]["human"]) - abs(w_["logor"]["treatment"] - w_["logor"]["human"]),
        cell00_abs_error_reduction_pp=abs(w_["cell00_error_pp"]["control"]) - abs(w_["cell00_error_pp"]["treatment"]),
        target_share_abs_error_reduction_pp=abs(w_["target_share_error_pp"]["control"]) - abs(w_["target_share_error_pp"]["treatment"])))
# R4: the abstract example (men, traditional values, workplace similar), evaluation half
c = byname["W29 DIFF1E"]; ev = c["elig"] & ~c["orig_ref"]; code = c["code"]; w = c["w"]
sel = ev & (code // 2 == 0)       # sex=0 (Male), a=0 (describes me well)
hit = sel & (code % 2 == 0)
out["abstract_example"] = dict(n_cell=int(sel.sum()), n_similar=int(hit.sum()), equal_weight_share=float(hit.sum() / sel.sum()),
    weighted_share=float(w[hit].sum() / w[sel].sum()), kish_n=float(w[sel].sum()**2 / (w[sel]**2).sum()), model=float(c["q"][0].mean()))
# Race form
rows = load_wave("W43"); import collections
out["race_form"] = {f"{k[0]}|B asked={k[1]}": v for k, v in collections.Counter((r_["FORM_W43"], r_["RACESURV10_W43"] != "") for r_ in rows).items()}
(OUT / "a5_a6_existing.json").write_text(json.dumps(out, indent=1))

print("== A5a total-probability coherence (first-option share, %; gap = direct - implied, range over collected-output combinations)")
for r in out["coherence"]:
    print(f"{r['case']:22s} {r['quantity']:40s} direct={100*r['direct']:5.1f} implied={100*r['implied']:5.1f} gap={r['gap_pp']:+6.1f} [{r['gap_range_pp'][0]:+6.1f},{r['gap_range_pp'][1]:+6.1f}] human={100*r['human']:5.1f}")
print("Finance2 car-loan share by order:", {k: round(100 * v, 1) for k, v in out["finance2_car_loan_share_by_order"].items()})
print("== A5b same quantity, different request variants (mean first-option %, spread in pp)")
for k, v in out["prompt_variants"].items():
    print(f"{k:38s} spread={v['spread_pp']:5.1f} | " + "; ".join(f"{n}={100*x['mean']:.1f}" for n, x in v.items() if n != 'spread_pp'))
print("== A5c equal weights"); 
for k, v in out["unweighted"].items(): print(f"{k:14s} gain weighted={v['gain_weighted']:+.4f} equal={v['gain_equal']:+.4f} | TV trt weighted={100*v['tv_trt_weighted']:.1f} equal={100*v['tv_trt_equal']:.1f}")
print("abstract example:", out["abstract_example"]); print("race form:", out["race_form"])
print("== absolute joint Brier (weighted): human floor | reference half | control | treatment | uniform")
for k, v in out["absolute"].items():
    j = v["weighted"]["joint_brier"]; print(f"{k:14s} {j['human_floor']:.4f} | {j['reference_half'] if j['reference_half'] is None else round(j['reference_half'],4)} | {j['control']:.4f} | {j['treatment']:.4f} | {j['uniform']:.4f}")
print("== A6 concordance: primary gain | joint L2 gain | TV gain pp | |logOR| error reduction | cell(0,0) abs err reduction pp | target share abs err reduction pp")
for r in out["concordance"]:
    print(f"{r['case']:14s} {r['primary_gain']:+.4f} | {r['joint_l2_gain']:+.4f} | {r['tv_gain_pp']:+6.1f} | {r['logor_error_reduction']:+.2f} | {r['cell00_abs_error_reduction_pp']:+6.1f} | {r['target_share_abs_error_reduction_pp']:+6.1f}")
