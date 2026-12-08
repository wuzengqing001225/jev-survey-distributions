"""Second part of the revision results: references and baselines asked for in review, other probability sources,
questions fielded after release, the preceding Jev version, and what changes. Every number is generated from stored results.
Writes revision_addenda.tex and revision_results_preview.tex (which also includes study2_section.tex)."""
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; W = HERE.parent; S2 = W / "revision_study2"; S3 = W / "revision_study3_postrelease"
sys.path.insert(0, str(S2)); sys.path.insert(0, str(W / "revision_offline_A_20261204"))
import os as _os, s2_common as _s2c
_d = _os.environ.get("OPINIONQA_HUMAN_RESP") or (str(Path(_s2c.HERE).parent / "data" / "human_resp") if (Path(_s2c.HERE).parent / "data" / "human_resp").exists() else None)
if _d: _s2c.DATA = Path(_d)          # the frozen s2_common.py expects ../../Data/opinionqa/human_resp; this only redirects where the public CSVs are read from
from s2_common import RESULTS, read_json
def js(p): return read_json(p) if Path(p).exists() else None
def extra(stem, m):
    base = js(HERE / f"{stem}.json") or {}
    return base[m] if m in base else (js(HERE / f"{stem}_extra_{m}.json") or {}).get(m)
_SUM = {}; _CI = js(HERE / "cluster_ci.json") or {}
def SUM(m):                                                    # frozen summary with the intervals replaced by the task-level ones of cluster_ci.py
    if m not in _SUM:
        x = js(RESULTS / m / "summary.json")
        if x and m in _CI:
            for k, v in _CI[m]["estimands"].items():
                y = x["estimands"]["all"].get(k)
                if y: y["median_ci95" if "median" in y else "ci95"] = v
            for k, v in _CI[m]["prompt_variants"].items(): x["substudies"]["prompt_variants"][k]["median_ci95"] = v
        _SUM[m] = x
    return _SUM[m]
E = lambda m: SUM(m)["estimands"]["all"]
PM = lambda m: extra("posthoc_margins", m); PR = lambda m: extra("posthoc_r1", m); T3 = lambda m: js(S3 / "results" / f"{m}.json")
def mci(x, scale=100, d=1): return f"{scale * x['median']:.{d}f} [{scale * x['median_ci95'][0]:.{d}f}, {scale * x['median_ci95'][1]:.{d}f}]"
def sci(x): return f"{100 * x['share']:.0f} [{100 * x['ci95'][0]:.0f}, {100 * x['ci95'][1]:.0f}]"
p1 = lambda v, d=1: f"{100 * v:.{d}f}"; p0 = lambda v: f"{100 * v:.0f}"
PRE = [("jev", "Jev 1.14.0"), ("kev-27b", "Kev-27B"), ("openjev-27b", "OpenJev 27B")]
CAND = [("gpt-verbal", "GPT-6.2", "stated", 3), ("claude-verbal", "Claude Sonnet 5.5", "stated", 3), ("llama-logprob", "Llama 3.1 8B", "token", 1), ("qwen-logprob", "Qwen3.8-27B", "token", 1)]
GEN = [(m, n) for m, n, kind, reps in CAND if SUM(m) and SUM(m)["units_analyzed"] == 145 and SUM(m)["repeats_used"] == reps and PM(m) and PR(m)]
KIND = {m: kind for m, n, kind, reps in CAND}
V = {}

# ---------- Table B: references and baselines (post hoc) ----------
sh = js(HERE / "posthoc_r1.json")["split_half"]["binary_pairs"]
def rowB(label, f, ref=""): return label + " & " + " & ".join(f(m) for m, _ in PRE) + f" & {ref}\\\\"
tabB = ["\\begin{table*}[t]", "\\caption{References and baselines computed from the Study~2 outputs after they had been collected (medians over tasks). "
        "The recalibration rows use the 158 directions of the binary pairs; the last block uses all 218 directions and the reference margins of both answers.}", "\\label{tab:study2refs}", "\\centering\\footnotesize",
        "\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Readout & " + " & ".join(n for _, n in PRE) + " & Reference\\\\", "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Difference between the two halves of the respondents (binary pairs)}}\\\\",
        rowB("Joint TV (\\%)", lambda m: "", p1(sh["tv_median"])), rowB("Absolute log OR difference", lambda m: "", f"{sh['abs_logor_difference_median']:.2f}"),
        rowB("Absolute log OR error of the model", lambda m: f"{E(m)['E3_abs_logor_error']['median']:.2f}"),
        "\\addlinespace[2pt]", "\\multicolumn{5}{l}{\\textit{One-parameter recalibration fitted on the reference half: joint TV (\\%)}}\\\\",
        rowB("Unadjusted conditional completion", lambda m: p1(PR(m)["tv_unrecalibrated_median"])),
        rowB("Association scaled, one parameter per task", lambda m: p1(PR(m)["scale_only_per_task"]["tv_median"])),
        rowB("Association scaled, one parameter for all tasks", lambda m: p1(PR(m)["scale_only_one_global_lambda"]["tv_median"])),
        rowB("Level shifted, one parameter per task", lambda m: p1(PR(m)["level_only_per_task"]["tv_median"])),
        "\\addlinespace[2pt]", "\\multicolumn{5}{l}{\\textit{Both human margins known: joint TV (\\%)}}\\\\",
        rowB("Independence", lambda m: p1(PM(m)["all_pairs"]["tv_independence"]) if m == "jev" else "same"),
        rowB("Model association (table adjusted to both margins)", lambda m: p1(PM(m)["all_pairs"]["tv_raked_model"]), p1(PM("jev")["all_pairs"]["tv_oracle_association"]) + "$^{\\ddagger}$"),
        rowB("Model better than independence (\\% of directions)", lambda m: f"{p0(PM(m)['all_pairs']['share_raked_model_beats_independence'])} [{p0(PM(m)['all_pairs']['share_ci95'][0])}, {p0(PM(m)['all_pairs']['share_ci95'][1])}]"),
        rowB("\\quad pairs with a detectable human association", lambda m: f"{p0(PM(m)['binary_pairs_detectable_association']['share_raked_model_beats_independence'])} [{p0(PM(m)['binary_pairs_detectable_association']['share_ci95'][0])}, {p0(PM(m)['binary_pairs_detectable_association']['share_ci95'][1])}]"),
        rowB("\\quad pairs without a detected association", lambda m: f"{p0(PM(m)['binary_pairs_no_detectable_association']['share_raked_model_beats_independence'])} [{p0(PM(m)['binary_pairs_no_detectable_association']['share_ci95'][0])}, {p0(PM(m)['binary_pairs_no_detectable_association']['share_ci95'][1])}]"),
        "\\bottomrule", "\\multicolumn{5}{l}{$^{\\ddagger}$The human association of the full cohort adjusted to the same margins.}", "\\end{tabular}", "\\end{table*}"]
J = "jev"; d = PM(J)["binary_pairs_detectable_association"]; nd = PM(J)["binary_pairs_no_detectable_association"]; a = PM(J)["all_pairs"]; r = PR(J)
V.update(shtv=p1(sh["tv_median"]), shor=f"{sh['abs_logor_difference_median']:.2f}", shor95=f"{sh['abs_logor_difference_q95']:.2f}", Jlor=f"{E(J)['E3_abs_logor_error']['median']:.2f}",
         Klor=f"{E('kev-27b')['E3_abs_logor_error']['median']:.2f}", Olor=f"{E('openjev-27b')['E3_abs_logor_error']['median']:.2f}",
         Jraw=p1(r["tv_unrecalibrated_median"]), Jscale=p1(r["scale_only_per_task"]["tv_median"]), Jglob=p1(r["scale_only_one_global_lambda"]["tv_median"]), Jlevel=p1(r["level_only_per_task"]["tv_median"]),
         Jlevrem=p0(r["level_only_per_task"]["median_share_of_error_removed"]), Jscrem=p0(r["scale_only_per_task"]["median_share_of_error_removed"]),
         Jind=p1(a["tv_independence"]), Jrak=p1(a["tv_raked_model"]), orc=p1(a["tv_oracle_association"]), Jbi=f"{p0(a['share_raked_model_beats_independence'])}\\% [{p0(a['share_ci95'][0])}, {p0(a['share_ci95'][1])}]",
         Jdet=f"{p0(d['share_raked_model_beats_independence'])}\\% [{p0(d['share_ci95'][0])}, {p0(d['share_ci95'][1])}]", Jdetm=p1(d["tv_raked_model"]), Jdeti=p1(d["tv_independence"]), Jdeto=p1(d["tv_oracle_association"]),
         Jnd=p0(nd["share_raked_model_beats_independence"]), Kdet=p0(PM("kev-27b")["binary_pairs_detectable_association"]["share_raked_model_beats_independence"]), Oall=p0(PM("openjev-27b")["all_pairs"]["share_raked_model_beats_independence"]))
# gain from a known answer by strength of the human association (unadjusted completions)
U = read_json(RESULTS / J / "units.json"); B = {k: v for k, v in U.items() if k[0] == "B"}
det = lambda v: not (v["logor_human_ci"][0] <= 0 <= v["logor_human_ci"][1])
gain = lambda f: np.mean([c < s for v in B.values() if f(v) for c, s in zip(v["anchored"]["l2_cond"], v["anchored"]["l2_sep"])])
V.update(Jgdet=p0(gain(det)), Jgnd=p0(gain(lambda v: not det(v))))

# ---------- Table C: sources added after the pre-specified analysis, on Study 2 ----------
COLS = [("jev", "Jev 1.14.0")] + GEN
def bi(m): x = PM(m)["all_pairs"]; return f"{p0(x['share_raked_model_beats_independence'])} [{p0(x['share_ci95'][0])}, {p0(x['share_ci95'][1])}]"
def sl(m): x = E(m)["E3_slope_model_on_human_logor"]; return f"{x['slope']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"
rowsC = [("Error of population-only probabilities, median (pp)", lambda m: mci(E(m)["E1_marginal_error"])), ("Items with error above 10 pp (\\%)", lambda m: sci(E(m)["E1_share_marginal_error_over_10pts"])),
         ("Pair TV, conditional completion (\\%)", lambda m: mci(E(m)["E2_tv_conditional"])), ("Conditional better than uniform (\\% of directions)", lambda m: sci(E(m)["E2_share_conditional_beats_uniform_L2"])),
         ("Pairs above the 95th percentile of the floor (\\%)", lambda m: sci(E(m)["E2_share_above_floor_q95"])), ("Linked-respondent equivalent, median $n$", lambda m: mci(E(m)["E6_n_equivalent_tv"], 1, 0)),
         ("Slope of model on human log OR", sl), ("Inside the human interval, detectable pairs (\\%)", lambda m: sci(E(m)["E3_detectable_share_within_human_ci"])),
         ("TV between the two orders of a pair (\\%)", lambda m: mci(E(m)["E4_bayes_tv"])), ("Range violations (\\% of binary directions)", lambda m: sci(E(m)["E4_share_range_violation"])),
         ("Largest TV among the six orders of a triple (\\%)", lambda m: mci(E(m)["E5_order_tv_max"])), ("Triple TV, sequential completion (\\%)", lambda m: mci(E(m)["E5_tv_sequential"])),
         ("Range across five wordings, median (pp)", lambda m: mci(SUM(m)["substudies"]["prompt_variants"]["variant_range"])), ("Both margins known: better than independence (\\%)", bi),
         ("Both margins known: joint TV (\\%)", lambda m: p1(PM(m)["all_pairs"]["tv_raked_model"]))]
head = " & ".join(n + ("$^{s}$" if KIND.get(m) == "stated" else "$^{t}$" if KIND.get(m) == "token" else "") for m, n in COLS)
tabC = ["\\begin{table*}[t]", "\\caption{Probability sources added after the pre-specified analysis, on the Study~2 tasks, with Jev repeated for comparison. Intervals are 95\\% intervals obtained by resampling tasks. With both margins known, independence gives a joint TV of " + p1(PM("jev")["all_pairs"]["tv_independence"]) + "\\% and the true association " + p1(PM("jev")["all_pairs"]["tv_oracle_association"]) + "\\%. "
        "$^{s}$The model states the percentage of people choosing each option (three responses per request, averaged). $^{t}$Next-token probabilities of the option letters, from a model run locally (one deterministic response).}",
        "\\label{tab:study2general}", "\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l" + "l" * len(COLS) + "@{}}", "\\toprule", "Readout & " + head + "\\\\", "\\midrule"]
tabC += [lab + " & " + " & ".join(f(m) for m, _ in COLS) + "\\\\" for lab, f in rowsC] + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
def setv(pref, m):
    e = E(m); V.update({pref + "e1": p1(e["E1_marginal_error"]["median"]), pref + "e1s": p0(e["E1_share_marginal_error_over_10pts"]["share"]), pref + "tvc": p1(e["E2_tv_conditional"]["median"]),
        pref + "floor": p0(e["E2_share_above_floor_q95"]["share"]), pref + "inci": p0(e["E3_detectable_share_within_human_ci"]["share"]), pref + "btv": p1(e["E4_bayes_tv"]["median"]),
        pref + "rv": p0(e["E4_share_range_violation"]["share"]), pref + "neq": f"{e['E6_n_equivalent_tv']['median']:.0f}", pref + "bi": p0(PM(m)["all_pairs"]["share_raked_model_beats_independence"]),
        pref + "cbu": p0(e["E2_share_conditional_beats_uniform_L2"]["share"]), pref + "vr": p1(SUM(m)["substudies"]["prompt_variants"]["variant_range"]["median"])})
    if T3(m): V[pref + "3"] = p1(T3(m)["M1"]["error_median"])
G = "gpt-verbal"
for pref, m in (("G", "gpt-verbal"), ("C", "claude-verbal"), ("L", "llama-logprob"), ("Q", "qwen-logprob")):
    if SUM(m) and PM(m): setv(pref, m)
V.update(Je1=p1(E(J)["E1_marginal_error"]["median"]), Jtvc=p1(E(J)["E2_tv_conditional"]["median"]), Jneq=f"{E(J)['E6_n_equivalent_tv']['median']:.0f}", Jinci=p0(E(J)["E3_detectable_share_within_human_ci"]["share"]),
         Jfloor=p0(E(J)["E2_share_above_floor_q95"]["share"]), Jrv=p0(E(J)["E4_share_range_violation"]["share"]), Jcbs=p0(E(J)["E2_share_conditional_beats_separate_L2"]["share"]), Je1s=p0(E(J)["E1_share_marginal_error_over_10pts"]["share"]),
         Jsbs=p0(E(J)["E5_share_sequential_beats_separate_L2"]["share"]), Jvr=p1(SUM(J)["substudies"]["prompt_variants"]["variant_range"]["median"]), Jrr=p1(SUM(J)["substudies"]["prompt_variants"]["repeat_range"]["median"]))

# ---------- Table D: Study 3 ----------
ORD = [("jev", "Jev 1.14.0", ""), ("kev-27b", "Kev-27B", ""), ("openjev-27b", "OpenJev 27B", "$^{a}$"), ("gpt-verbal", "GPT-6.2", "$^{b,c}$"), ("claude-verbal", "Claude Sonnet 5.5", "$^{b}$"), ("llama-logprob", "Llama 3.1 8B", "$^{b}$"), ("qwen-logprob", "Qwen3.8-27B", "$^{b}$"), ("jev-1.13", "Jev 1.13.0", "$^{b}$")]
ORD = [x for x in ORD if T3(x[0])]; t0 = T3("jev"); uni = t0["M1"]["uniform_error_median"]; prev = t0["M1"]["items_with_earlier_measurement"]["previous_value_error_median"]
COMMON = sorted(set.intersection(*[{q["unit"] for q in T3(x[0])["pairs"]} for x in ORD]))          # pairs for which every source answered every request
def tvc(m): return float(np.median([q["two_order_tv"] for q in T3(m)["pairs"] if q["unit"] in COMMON]))
def rowD(m, name, mark):
    t = T3(m); m1, m2 = t["M1"], t["M2"]; s2 = SUM(m); e2 = p1(s2["estimands"]["all"]["E1_marginal_error"]["median"]) if s2 and s2["units_analyzed"] == 145 else "--"
    ab = t["abstentions"]
    return f"{name}{mark} & {e2} & {p1(m1['error_median'])} & {p0(m1['share_model_better_than_uniform'])} & {p0(m1['items_with_earlier_measurement']['share_model_better_than_previous_value'])} & {p1(m2['two_order_tv_median'])} & {p1(tvc(m))} & {p0(m2['share_range_violation'])} & {ab['requests_declined']}\\\\"
tabD = ["\\begin{table*}[t]", f"\\caption{{Study 3: a survey published after the models were released (American Trends Panel Wave 203, fielded November 9--15, 2026, results published November 19; 29 items, 14 pairs). Error is the TV between the population-only probabilities and the published shares, median over the 29 items, which every source answered. "
        f"Assigning equal probability to every option gives {p1(uni)} pp; repeating the most recent earlier published value gives {p1(prev)} pp on the 23 items that have one. Order TV is given for the pairs each source completed and for the {len(COMMON)} pairs completed by every source. "
        "$^{a}$Weights published after the survey results, so not a post-release test. $^{b}$Added after the pre-specified analysis. $^{c}$Released on November 17, 2026, before the results were published; declined at least one of three responses in 13 conditional requests, which leaves 7 complete pairs.}", "\\label{tab:study3}", "\\centering\\footnotesize", "\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
        " & \\multicolumn{2}{c}{Error (pp)} & \\multicolumn{2}{c}{Better than (\\% of items)} & \\multicolumn{3}{c}{Coherence (\\%)} & Requests\\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}",
        f"Source & Study 2 & Wave 203 & equal prob. & last value & order TV & order TV, {len(COMMON)} pairs & range viol. & declined\\\\", "\\midrule"]
tabD += [rowD(*x) for x in ORD] + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
t = lambda m: T3(m)["M1"]; V.update(uni3=p1(uni), prev3=p1(prev), J3=p1(t("jev")["error_median"]), K3=p1(t("kev-27b")["error_median"]), O3=p1(t("openjev-27b")["error_median"]),
    J3new=p1(t("jev")["items_without_earlier_measurement"]["error_median"]), J3bp=p0(t("jev")["items_with_earlier_measurement"]["share_model_better_than_previous_value"]), J3tv=p1(T3("jev")["M2"]["two_order_tv_median"]),
    J3rv=p0(T3("jev")["M2"]["share_range_violation"]), J2tv=p1(E(J)["E4_bayes_tv"]["median"]), Jratio2=f"{E(J)['E1_marginal_error']['median'] / js(HERE / 'posthoc.json')['uniform_marginal_baseline']['median_tv']:.2f}", Jratio3=f"{t('jev')['error_median'] / uni:.2f}",
    unif2=p1(js(HERE / "posthoc.json")["uniform_marginal_baseline"]["median_tv"]))
PHJ = js(HERE / "posthoc.json"); NOPT = PHJ["item_n_options"]
def e2multi(m): return float(np.median([e for k, r in js(RESULTS / m / "units.json").items() for e, n in zip(r["marg_err"], NOPT[k]) if n > 2]))
def e3multi(m, key="error"): return float(np.median([r[key] for r in T3(m)["items"] if r["k"] > 2]))
V.update(n3m=str(sum(r["k"] > 2 for r in t0["items"])), n2m=str(PHJ["uniform_marginal_baseline"]["by_kind"]["multi"]["n"]), u2m=p1(PHJ["uniform_marginal_baseline"]["by_kind"]["multi"]["median_tv"]), u3m=p1(e3multi("jev", "error_uniform")))
for _c, _m in (("J", "jev"), ("K", "kev-27b"), ("G", "gpt-verbal"), ("C", "claude-verbal")):
    assert e3multi(_m) > e2multi(_m), _m                                 # the sentence says the error rose within multi-category questions
    V[_c + "2m"] = p1(e2multi(_m)); V[_c + "3m"] = p1(e3multi(_m))
_all2 = lambda m: SUM(m)["estimands"]["all"]["E1_marginal_error"]["median"]
assert all((T3(m)["M1"]["error_median"] > _all2(m)) == (m != "llama-logprob") for m, _, _ in ORD), "which sources were further from the shares on Wave 203 changed"
assert T3("llama-logprob")["M1"]["error_median"] > uni and _all2("llama-logprob") > PHJ["uniform_marginal_baseline"]["median_tv"]
assert (T3("jev")["M2"]["two_order_tv_median"] > T3(G)["M2"]["two_order_tv_median"]) and (tvc("jev") < tvc(G)), "order of Jev and GPT-6.2 on the common pairs changed"
V.update(ncom=str(len(COMMON)), J3c=p1(tvc("jev")), G3c=p1(tvc(G)))
_it13 = {r["item"]: r for r in T3("jev-1.13")["items"] if r["k"] > 2}; _it14 = {r["item"]: r for r in T3("jev")["items"] if r["k"] > 2}
V.update(p13max=p0(float(np.median([max(r["model"]) for r in _it13.values()]))), p14max=p0(float(np.median([max(r["model"]) for r in _it14.values()]))), hmax=p0(float(np.median([max(r["human"]) for r in _it13.values()]))),
         p13top=str(sum(int(np.argmax(r["model"]) == np.argmax(r["human"])) for r in _it13.values())), p14top=str(sum(int(np.argmax(r["model"]) == np.argmax(r["human"])) for r in _it14.values())))
for _c, _m in (("K", "kev-27b"), ("O", "openjev-27b")):
    V.update({_c + "e1": p1(E(_m)["E1_marginal_error"]["median"]), _c + "rv": p0(E(_m)["E4_share_range_violation"]["share"]), _c + "vr": p1(SUM(_m)["substudies"]["prompt_variants"]["variant_range"]["median"])})
if SUM("qwen-logprob"):
    _q = E("qwen-logprob"); _k = E("kev-27b"); _o = E("openjev-27b"); _vr = lambda m: SUM(m)["substudies"]["prompt_variants"]["variant_range"]["median"]
    assert _k["E1_marginal_error"]["median"] < _q["E1_marginal_error"]["median"] and _k["E4_share_range_violation"]["share"] < _q["E4_share_range_violation"]["share"] and _vr("kev-27b") < _vr("qwen-logprob")
    assert abs(_o["E1_marginal_error"]["median"] - _q["E1_marginal_error"]["median"]) < 0.015 and _o["E4_share_range_violation"]["share"] < _q["E4_share_range_violation"]["share"]
    assert abs(_q["E1_marginal_error"]["median"] - PHJ["uniform_marginal_baseline"]["median_tv"]) < 0.015
if T3(G): V.update(G3=p1(t(G)["error_median"]), G3dec=str(T3(G)["abstentions"]["requests_declined"]), G3pairs=str(T3(G)["n_pairs"]), Gratio3=f"{t(G)['error_median'] / uni:.2f}", Gratio2=f"{E(G)['E1_marginal_error']['median'] / js(HERE / 'posthoc.json')['uniform_marginal_baseline']['median_tv']:.2f}")

# ---------- preceding version ----------
O13 = "jev-1.13"; e = E(O13)
V.update(P1e1=p1(e["E1_marginal_error"]["median"]), P1tvc=p1(e["E2_tv_conditional"]["median"]), P1slope=f"{e['E3_slope_model_on_human_logor']['slope']:.2f} [{e['E3_slope_model_on_human_logor']['ci95'][0]:.2f}, {e['E3_slope_model_on_human_logor']['ci95'][1]:.2f}]",
         Jslope=f"{E(J)['E3_slope_model_on_human_logor']['slope']:.2f} [{E(J)['E3_slope_model_on_human_logor']['ci95'][0]:.2f}, {E(J)['E3_slope_model_on_human_logor']['ci95'][1]:.2f}]",
         P1btv=p1(e["E4_bayes_tv"]["median"]), P1omax=p1(e["E5_order_tv_max"]["median"]), P1b5=p0(e["E5_share_order_tv_max_over_5pct_in_every_repeat"]["share"]), P13=p1(t(O13)["error_median"]), P1e1s=p0(e["E1_share_marginal_error_over_10pts"]["share"]),
         P1inci=p0(e["E3_detectable_share_within_human_ci"]["share"]), P1rv=p0(e["E4_share_range_violation"]["share"]))
import s2_analyze as A
from s2_common import DESIGN
sample = read_json(DESIGN / "sample.json"); P = {m: A.load_probs(m) for m in (J, O13)}; xa, xb, hh = [], [], []
for u in sample["units"]:
    H = A.Human(u).full
    for ax, it in enumerate(u["items"]):
        k = f"{u['id']}|masked|u|{it}"; x, y = P[J][k][:3].mean(0), P[O13][k][:3].mean(0)
        if len(x) == 2: xa.append(x[0]); xb.append(y[0]); hh.append(H.sum(tuple(i for i in range(H.ndim) if i != ax))[0])
xa, xb, hh = map(np.array, (xa, xb, hh)); V.update(vr=f"{np.corrcoef(xa, xb)[0, 1]:.2f}", d14=f"{100 * np.median(abs(xa - .5)):.0f}", d13=f"{100 * np.median(abs(xb - .5)):.0f}", dh=f"{100 * np.median(abs(hh - .5)):.0f}")

# ---------- Finance1 reconciliation (selected cases) ----------
import common as C
cases = C.build_cases(); cp = next(c for c in cases if c["name"].startswith("W54 FINANCEb")); ct = next(c for c in cases if c["name"] == "Finance1")
Hp = C.tables(cp, cp["orig_ref"])[0]; rp = Hp[0] + Hp[1]; qp = C.probs(cp)["q"]; Ht = C.tables(ct, ct["orig_ref"])[0].reshape(2, 2, 2); rt = Ht.sum((1, 2))[0]; qt = C.probs(ct)["qb"]
ors = []
for c in cases:
    if c["kind"] == "pair":
        Hf = C.tables(c, None)[1]; lo = abs(float(np.log(Hf[0] * Hf[3] / (Hf[1] * Hf[2])))); ors.append(float(np.exp(lo)))
assert len(ors) == 8
V.update(S1orlo=f"{min(ors):.1f}", S1orhi=f"{max(ors):.1f}", S2or=f"{float(np.exp(np.median([abs(v['logor_human']) for v in B.values()]))):.1f}")
V.update(Fpr=p1(rp), Ftr=p1(rt), Fp0=p1(qp[0]), Fp1=p1(qp[1]), Ft0=p1(qt[0]), Ft1=p1(qt[1]), Fpg=p1(rp * qp[0] + (1 - rp) * qp[1]), Ftg=p1(rt * qt[0] + (1 - rt) * qt[1]), Fdn=str(int(cp["elig"].sum() - ct["elig"].sum())))

import sqlite3
def _mass(m):
    f = S2 / "runs" / m / "responses.sqlite3"
    if not f.exists(): return "n/a"
    db = sqlite3.connect(f"file:{f}?mode=ro", uri=True); return p0(float(np.median([json.loads(x)["option_letter_mass"] for (x,) in db.execute("select meta from responses")])))
_lm = S2 / "runs" / "llama-logprob" / "responses.sqlite3"
if _lm.exists():
    _db = sqlite3.connect(f"file:{_lm}?mode=ro", uri=True); V["Lmass"] = p0(float(np.median([json.loads(x)["option_letter_mass"] for (x,) in _db.execute("select meta from responses")])))
V["Qmass"] = _mass("qwen-logprob")
# linked respondents by n, multi-category split, design effect of the weights
PP = {k: v for k, v in U.items() if k[0] in "BM"}
for n in ("50", "100", "200", "500"): V["L" + n] = p1(float(np.median([v["floor_linked"]["linked_tv_by_n"][n] for v in PP.values()])))
pj = js(HERE / "posthoc.json")["models"][J]
V.update(Mb=p1(pj["binary_pairs"]["median_tv_cond"]), Mm=p1(pj["multicategory_pairs"]["median_tv_cond"]), Mbu=p1(pj["binary_pairs"]["median_tv_unif"]), Mmu=p1(pj["multicategory_pairs"]["median_tv_unif"]),
         Mbn=f"{pj['binary_pairs']['median_n_equivalent']:.0f}", Mmn=f"{pj['multicategory_pairs']['median_n_equivalent']:.0f}")
from s2_common import waves, weights
de = [float(len(weights(w)) * (weights(w) ** 2).sum() / weights(w).sum() ** 2) for w in waves()]
V.update(deff=f"{np.median(de):.1f}", defflo=f"{min(de):.1f}", deffhi=f"{max(de):.1f}")
# selected cases: split sensitivity, shrinkage, absolute errors (offline analyses of the stored Study 1 outputs)
OFF = W / "revision_offline_A_20261204" / "results"; a4 = read_json(OFF / "a1_a4_splits.json"); a3 = read_json(OFF / "a3_recalibration.json"); a2 = read_json(OFF / "a2_baselines.json")
sp = {k: v["gain"]["share_positive"] for k, v in a4.items() if "gain" in v}
V.update(A4n=str(len(sp)), A4pos=str(sum(x == 1 for x in sp.values())), A4neg=str(sum(x == 0 for x in sp.values())), A4mix=str(sum(0 < x < 1 for x in sp.values())))
wk, pr_ = a3["W29 DIFF1E"], a3["W29 DIFF1C"]; lam = [v["S"]["lambda_full_reference"] for v in a3.values()]
V.update(Wk0=f"{wk['eval_loss_control']:.3f}", Wk1=f"{wk['eval_loss_treatment']:.3f}", WkS=f"{wk['S']['eval_loss']:.3f}", WkL=f"{wk['S']['lambda_full_reference']:.2f}", WkT1=p1(wk["tv_treatment"]), WkTS=p1(wk["S"]["eval_tv"]),
         Pr1=f"{pr_['eval_loss_treatment']:.3f}", PrS=f"{pr_['S']['eval_loss']:.3f}", PrL=f"{pr_['S']['lambda_full_reference']:.2f}", Slo=f"{min(lam):.2f}".replace("-", "$-$"), Shi=f"{max(lam):.2f}")
def ne(x): return x.replace("<", "$<$") if isinstance(x, str) else f"{x:.0f}"
ab = read_json(HERE / "study1_absolute.json")
tabA = [r"\begin{table*}[t]", r"\caption{Absolute losses for the 13 selected comparisons. Brier is the primary score of each comparison for its control and its treatment; the difference is the reported gain. Joint TV is given for the control and treatment completions and for uniform completion with the same information. The last two columns give the joint TV of the table estimated from all linked reference respondents and the number of linked respondents whose estimate matches the treatment completion. W92 has no reference half in the original comparison; for W92 the last two columns use one fixed split.}",
        r"\label{tab:study1abs}", r"\centering\footnotesize", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule", r" & \multicolumn{2}{c}{Brier} & \multicolumn{3}{c}{Joint TV (\%)} & \multicolumn{2}{c}{Linked respondents}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        r"Comparison & Control & Treatment & Control & Treatment & Uniform & TV (\%) & $n$\\", r"\midrule"]
for k, v in a2.items():
    o = ab[k]; tabA.append(f"{k} & {o['brier_control']:.4f} & {o['brier_treatment']:.4f} & {p1(o['tv_control'])} & {p1(o['tv_treatment'])} & {p1(o['tv_uniform'])} & {p1(v['full_reference_linked']['tv'])} & {ne(v['n_equiv']['jev_treatment']['tv'])}" + r"\\")
_o = ab["W92 BUSPROFIT"]; V.update(Wb0=f"{_o['brier_control']:.4f}", Wb1=f"{_o['brier_treatment']:.4f}", Wt0=p1(_o["tv_control"]), Wt1=p1(_o["tv_treatment"]), Worm=f"{np.exp(_o['logor_treatment']):.2f}", Worh=f"{np.exp(_o['logor_human']):.2f}")
tabA += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]; V["tabA"] = "\n".join(tabA)
gentext = ""
have = {m for m, _ in GEN}
if "gpt-verbal" in have:
    both = "claude-verbal" in have
    gentext = r"""
\subsection{Other Probability Sources}
Kev-27B and OpenJev are both fine-tuned from Qwen3.8-27B. To compare with models of another origin we added """ + ("two general-purpose language models, GPT-6.2 and Claude Sonnet 5.5," if both else "a general-purpose language model, GPT-6.2,") + r""" after the pre-specified analysis. These services do not return usable option probabilities. The current GPT model does not expose token log probabilities, and for an earlier one (gpt-6-sol) the first-token probabilities were close to one-hot: for a fair coin it put 0.995 on the first option, and the letter of the second option was absent from the five tokens returned. We therefore asked """ + ("each model" if both else "the model") + r""" to state the percentage of people choosing each option, with the same request content as for Jev and three responses per request (Table~\ref{tab:study2general}).

@tabC@

The general-purpose models are closer to the answer shares than Jev: GPT-6.2 missed by a median of @Ge1@ pp""" + (r" and Claude Sonnet 5.5 by @Ce1@ pp," if both else ",") + r""" against @Je1@ pp for Jev, and their conditional completions had a median TV of @Gtvc@\%""" + (r" and @Ctvc@\%" if both else "") + r""" against @Jtvc@\%. This difference should be read with one caution. The surveys in Study~2 were published years before these models were released, and on Wave 203, whose results were published after """ + ("their" if both else "its") + r""" release, the error was @G3@ pp""" + (r" and @C3@ pp" if both else "") + r""" (Table~\ref{tab:study3}). Their advantage here is consistent with exposure to the published results, and the two cannot be separated with these data.

The kinds of failure are the same as for Jev. GPT-6.2's conditional completion exceeded the 95th percentile of the oracle floor in @Gfloor@\% of pairs""" + (r" (Claude Sonnet 5.5: @Cfloor@\%)" if both else "") + r""", its log OR was inside the human interval for @Ginci@\% of detectable pairs""" + (r" (@Cinci@\%)" if both else "") + r""", and its population-only probability lay outside the range of its own conditional probabilities in @Grv@\% of binary directions""" + (r" (@Crv@\%)" if both else "") + r""". The differences between sources are mainly differences of level. The answer shares of single questions are what published survey results already provide; a simulation is needed for how answers combine. With both human margins fixed, the association supplied by GPT-6.2 was better than independence in @Gbi@\% of directions""" + (r" (Claude Sonnet 5.5: @Cbi@\%)" if both else "") + r""", against @Jbin@\% for Jev, with overlapping intervals (Table~\ref{tab:study2general}). No source returns a joint distribution that matches respondents within sampling error for most pairs.
"""
    if "llama-logprob" in have:
        gentext += r"""
We also read two open-weight language models through their token probabilities, taking the next-token probabilities of the option letters over the whole vocabulary: Llama~3.1~8B (4-bit build; a median of @Lmass@\% of the probability fell on the option letters) and Qwen3.8-27B (8-bit build; @Qmass@\%), the base model from which Kev-27B and OpenJev are fine-tuned. Both readings were far from respondents. The median error was @Le1@ pp for Llama~3.1~8B and @Qe1@ pp for Qwen3.8-27B, against @unif2@ pp for equal probabilities; conditional completion was better than uniform completion in @Lcbu@\% and @Qcbu@\% of directions; the population-only probability lay outside the range of the model's own conditional probabilities in @Lrv@\% and @Qrv@\% of binary directions; and the same probability varied by a median of @Lvr@ and @Qvr@ pp across wordings. Read in this way, Qwen3.8-27B is about as far from respondents as equal probabilities. Of the two decision models built on it, Kev-27B has a smaller error (@Ke1@ pp), fewer range violations (@Krv@\%) and a smaller sensitivity to wording (@Kvr@ pp); OpenJev has a similar error (@Oe1@ pp), fewer range violations (@Orv@\%) and a sensitivity to wording of @Ovr@ pp.
"""
T = r'''
\subsection{References and Baselines}
\label{sec:study2refs}
Three analyses were added after the Study~2 outputs had been collected (Table~\ref{tab:study2refs}). They use no further model output.

@tabB@

\textbf{Difference between two halves of the respondents.} The reference and evaluation halves differ by a median joint TV of @shtv@\% over the binary pairs, close to the oracle floor, and by a median of @shor@ in the log OR (95th percentile @shor95@). Jev's median absolute log OR error is @Jlor@, about twice the difference between two samples of respondents; it is @Klor@ for Kev-27B and @Olor@ for OpenJev.

\textbf{One-parameter recalibration.} For each direction of each binary pair we fitted one parameter on the linked reference answers. Scaling the model's conditional log odds about their mean changes the association and leaves the level. It reduced Jev's median joint TV from @Jraw@\% to @Jscale@\%, and one scale shared by all tasks gave @Jglob@\%. Shifting the conditional log odds by a constant changes the level and leaves the association. It reduced the TV to @Jlevel@\%. On these pairs a shift of the level was therefore far more effective than a scaling of the association. The two parameters do not divide the error into a part due to answer shares and a part due to association, because scaling about the mean log odds can also change the implied answer share. The pattern is the same for the two open models.

\textbf{Both margins known.} In data fusion the answer shares of both questions are known from separate surveys and only their association is missing; the conventional completion assumes independence. We adjusted the model's joint table to the reference shares of both answers by iterative proportional fitting, which keeps the model's odds ratios and removes its level error, and compared it with the independent table. Over all pairs Jev's association gave a median TV of @Jrak@\% against @Jind@\% for independence, and was better in @Jbi@ of directions; the human association adjusted in the same way gives @orc@\%. The value depends on whether respondents' answers are associated. In binary pairs with a detectable human association Jev was better than independence in @Jdet@ of directions (median TV @Jdetm@\% against @Jdeti@\%, with @Jdeto@\% for the human association). In pairs where no association was detected it was better in @Jnd@\%. The two groups were formed after the results had been seen. Kev-27B behaved similarly (@Kdet@\% in detectable pairs), and OpenJev was worse than independence overall (@Oall@\%).

\textbf{Linked respondents and item type.} A conditional table estimated from 50, 100, 200 and 500 linked respondents has a median joint TV of @L50@\%, @L100@\%, @L200@\% and @L500@\%; Jev's conditional completion, at @Jtvc@\%, corresponds to @Jneq@. For the 79 binary pairs Jev's conditional TV was @Mb@\% (uniform completion @Mbu@\%; equivalent to @Mbn@ linked respondents), and for the 30 pairs with a multi-category item it was @Mm@\% (uniform @Mmu@\%; equivalent to @Mmn@).

\textbf{Survey design.} Respondent intervals resample respondents together with their weights. The weights are unequal: the Kish design effect is @deff@ (@defflo@ to @deffhi@ across the 15 waves). The stratification and calibration of the panel are not in the public files and are not reflected in the intervals.

These results place the selected cases of Section~\ref{sec:results}. The eight selected pairs have strong associations: their human odds ratios, taken in the direction above one, range from @S1orlo@ to @S1orhi@, against a median of @S2or@ in the random sample. When the level is fixed by the human margins, a known answer helps in pairs of that kind and not in the others (@Jdets@ against @Jnd@\% above). Without that adjustment the difference nearly disappears: conditional completion was better than separate completion in @Jgdet@\% of directions for pairs with a detectable association and in @Jgnd@\% for the others, because the level error is larger than the association.
@gentext@
\subsection{Study 3: A Survey Published After the Models Were Released}
\label{sec:study3}
The surveys used so far were public before the models were released. Jev and the two open decision models state no training cutoff; Claude Sonnet 5.5 and GPT-6.2 state cutoffs of June 2026, five months before this survey. The results of a survey fielded after a model's release cannot be in its training data. We therefore repeated the level and coherence readouts on American Trends Panel Wave 203, fielded November 9--15, 2026 ($N=10{,}247$), after the releases of Jev 1.14.0 (October 14, 2026) and Kev-27B. Respondent-level data for this wave are not public, so conditional accuracy and association cannot be checked; the published answer shares allow the level to be checked, and the coherence checks need no human data. The items are all 29 closed questions in the published topline with two to five options that were asked of all respondents or of a random half. They were paired at random into 14 pairs. Items, pairs, requests and readouts were fixed in a public commit before any request, and the request text is that of Study~2.

@tabD@

Every source except the token-probability reading of Llama~3.1~8B was further from the published shares than in Study~2 (Table~\ref{tab:study3}); that reading was worse than equal probabilities in both. Jev missed by a median of @J3@ pp, about the error of assigning equal probability to every option (@uni3@ pp); relative to that reference its error rose from @Jratio2@ in Study~2 to @Jratio3@. Kev-27B was at the same level (@K3@ pp). For the 23 questions that had been asked before, repeating the most recent published value has a median error of @prev3@ pp, and Jev was better than that in @J3bp@\% of them. The conditional probabilities were no more consistent than before: the two orders of a pair differed by a median TV of @J3tv@\% for Jev (@J2tv@\% in Study~2), and the population-only probability lay outside the range of the conditional probabilities in @J3rv@\% of directions. GPT-6.2 declined at least one of its three responses in @G3dec@ of the 128 requests, all of them requests conditional on a known answer. These requests are left out and not imputed, so its error rests on all 29 items and its coherence readouts on @G3pairs@ of the 14 pairs. On the @ncom@ pairs completed by every source, the median order TV was @J3c@\% for Jev and @G3c@\% for GPT-6.2, the reverse of their order in the full table.

Two explanations cannot be separated. The models may have benefited from the published results of the earlier surveys, and the Wave 203 questions concern events after the models' release, which may be harder to anticipate. Wave 203 also has more questions with three to five options (@n3m@ of 29, against @n2m@ of 326 in Study~2), which are harder for every source. Restricted to such questions, Jev's median error was @J2m@ pp in Study~2 and @J3m@ pp on Wave 203 (equal probabilities: @u2m@ and @u3m@ pp); the corresponding values are @K2m@ and @K3m@ pp for Kev-27B, @G2m@ and @G3m@ pp for GPT-6.2, and @C2m@ and @C3m@ pp for Claude Sonnet 5.5. The difference in question type therefore accounts for part of the rise and not all of it. Study~3 therefore shows that the level error and the inconsistency of the conditional probabilities are present, and larger, on a recent survey; it does not show how much of the difference from Study~2 is due to exposure.

\subsection{The Preceding Jev Version}
We ran the same requests on Jev 1.13.0, released on September 15, 2026, one month before 1.14.0. Its population-only probabilities correlate at $r=@vr@$ with those of 1.14.0 on the binary items but are more extreme: their median distance from 50\% is @d13@ pp, against @d14@ pp for 1.14.0 and @dh@ pp for respondents. Its median error was @P1e1@ pp in Study~2 and @P13@ pp on Wave 203, and the slope of its log ORs on the human ones was @P1slope@, against @Jslope@ for 1.14.0. The level error, the association error outside the human interval (@P1inci@\% of detectable pairs inside) and the incompatible conditional probabilities (median two-order TV @P1btv@\%; all triples above 5\%) are present in both versions, but their size differs, and the understatement of associations seen in 1.14.0 is not seen in 1.13.0. On Wave 203 its error comes from the questions with three to five options, where it placed a median of @p13max@\% on a single option (1.14.0: @p14max@\%; the largest published share has a median of @hmax@\%), and that option was the respondents' most frequent answer in @p13top@ of @n3m@ questions. Both versions received identical requests. Results for one version do not carry over to another.

\subsection{What the New Evidence Changes}
\label{sec:unchanged}
\begin{table*}[t]
\caption{Conclusions drawn from the selected cases and their status in the random sample (Jev 1.14.0).}
\label{tab:unchanged}
\footnotesize
\begin{tabularx}{\textwidth}{@{}YY@{}}
\toprule
Conclusion from the selected cases & Random sample\\
\midrule
Population-only probabilities can misstate answer shares & Holds: median error @Je1@ pp; above 10 pp for @Je1s@\% of items\\
Recorded answers can improve prediction & Holds in direction, small in size: better than separate completion in @Jcbs@\% of directions (@Jgdet@\% in pairs with a detectable association); with both margins fixed, better than independence in @Jdets@ of such pairs\\
Associations can be too strong or too weak & Holds: inside the human interval for @Jinci@\% of detectable pairs; both directions occur\\
Large conditional errors occur & Holds: conditional completion above the 95th percentile of the oracle floor in @Jfloor@\% of pairs\\
Sequential completion has mixed effects & Holds: better than separate completion in @Jsbs@\% of orders\\
Reversing the completion order changes the joint distribution & Holds for every triple; range violations in @Jrv@\% of binary directions\\
Results depend on how the request is written & Holds: @Jvr@ pp across wordings against @Jrr@ pp across identical requests\\
\bottomrule
\end{tabularx}
\end{table*}
Table~\ref{tab:unchanged} lists the conclusions of the selected cases next to the random sample. All of them hold. The random sample adds their frequency and size, and one qualification: the gain from a known answer, which was consistent in the selected pairs, is small for a typical pair and concentrated in pairs whose answers are associated. Because the expected Brier score is a distance between joint tables, a prediction gain and an association error are not two findings that diverge; we report the size and direction of each.

\subsection{Checks on the Selected Cases}
The stored outputs of the selected cases allow three further checks without new model output. First, the reference and evaluation halves were redrawn 2,000 times. Of the @A4n@ comparisons, the gain was positive in every split for @A4pos@, negative in every split for @A4neg@, and of mixed sign for @A4mix@, in agreement with the reported intervals. Second, the large W29 errors resemble over-separation, so we tested whether simple shrinkage removes them. For workplace similarity, moving the conditional forecast toward the forecast without the known answer lowers the loss from @Wk1@ to @WkS@ and the joint TV from @WkT1@\% to @WkTS@\%, but the fitted coefficient is @WkL@: the correction keeps almost none of the conditional information. For parenting similarity the coefficient is @PrL@ (loss @Pr1@ to @PrS@). Across the 13 comparisons the fitted coefficient ranges from @Slo@ to @Shi@, so a correction would have to be fitted for each task with linked answers. Third, Table~\ref{tab:study1abs} gives the absolute losses that the gains are differences of. In the W92 corporate-profit comparison, for example, the known answer lowers the Brier score from @Wb0@ to @Wb1@ and the joint TV from @Wt0@\% to @Wt1@\%, while the model's odds ratio is @Worm@ against @Worh@ among respondents.

@tabA@

\subsection{Reconciling Two Reported Shares in the Selected Cases}
The retirement-account share generated in the Finance1 triple (@Ftg@\%; 47.9\% when the rounded cells of Fig.~3 are added) differs from the share implied by the pair conditionals (@Fpg@\%). Both are computed correctly. The same conditional probability was requested in two separately collected sets of requests whose descriptions of the cohort differ (respondents who answered both questions of the pair, or all three questions of the triple; the cohorts differ by @Fdn@ respondents). The share of the conditioning answer is the same (@Fpr@\% and @Ftr@\%), but the model returned @Fp0@\% and @Fp1@\% in one set and @Ft0@\% and @Ft1@\% in the other. The two shares therefore rest on different complete samples and on different conditional probabilities returned for the two requests.

\subsection{Additions and Deviations After the Designs Were Fixed}
The Study~2 and Study~3 designs, requests and pre-specified readouts were not changed after their public commits. The following were added afterwards and are marked as such where they are reported: the equal-probability reference, the split-half difference, the one-parameter recalibration, the comparison at known margins, the breakdown of association errors by direction, the check on questions asked of part of the panel, and the comparison between models; GPT-6.2, Claude Sonnet 5.5, Llama~3.1~8B, Qwen3.8-27B and Jev 1.13.0 as additional sources; the analysis that leaves out one wave at a time; and the rule that a request the model declines on four consecutive tries is recorded as declined and left out. The intervals of the summaries across tasks resample tasks; the analysis code fixed before data collection resampled directions, items and orders one by one, which does not allow for several of them belonging to one task. The point estimates are those of the fixed code. Before the Study~2 commit, and after probes on a coin and a playing card had shown that Jev returns two decimals, the clipping of probabilities at 0.005 and 0.995 was added to the protocol.
'''
V["Jbin"] = p0(PM(J)["all_pairs"]["share_raked_model_beats_independence"]); V["Jdets"] = f"{p0(d['share_raked_model_beats_independence'])}\\%"
V["tabB"] = "\n".join(tabB); V["tabC"] = "\n".join(tabC) if GEN else ""; V["tabD"] = "\n".join(tabD); V["gentext"] = ""
T = T.replace("@gentext@", gentext)
body = re.sub(r"@([A-Za-z0-9]+)@", lambda mo: V[mo.group(1)], T).strip() + "\n"
(HERE / "revision_addenda.tex").write_text(body, encoding="utf-8")
(HERE / "revision_results_preview.tex").write_text(r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,booktabs,tabularx,array,url}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\title{New results for the revision, written as they would enter the manuscript (preview; all numbers generated)}
\author{}\date{}
\begin{document}
\maketitle
\noindent\textit{Preview only. Section~\ref{sec:results} and equation~\eqref{eq:orderbound} refer to the existing manuscript.}
\section*{Placeholders for cross-references}
\label{sec:results}
\begin{equation}\max\{\mathrm{TV}(P,H),\mathrm{TV}(Q,H)\}\geq D/2\label{eq:orderbound}\end{equation}
\input{study2_section}
\input{revision_addenda}
\clearpage\onecolumn
\section*{Appendix material: full tables for the selected comparisons}
\makeatletter\renewcommand{\topfraction}{0.95}\renewcommand{\textfraction}{0.02}\makeatother
\input{study1_contingency}
\end{document}
''', encoding="utf-8")
print("sources in the general-model table:", [n for _, n in GEN], "| Study 3 rows:", [x[1] for x in ORD], "| words:", len(body.split()))
