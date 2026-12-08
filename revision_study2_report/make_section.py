"""Build the Study 2 draft section and tables from the stored summaries, so that no number is typed by hand.
Reads ../revision_study2/results/<model>/summary.json and ./posthoc.json; writes study2_section.tex and study2_preview.tex."""
import json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; S2 = HERE.parent / "revision_study2"; sys.path.insert(0, str(S2))
from s2_common import DESIGN, RESULTS, RUNS, read_json, sha_file
M = [("J", "jev", "Jev 1.14.0"), ("K", "kev-27b", "Kev-27B"), ("O", "openjev-27b", "OpenJev 27B")]
S = {m: read_json(RESULTS / m / "summary.json") for _, m, _ in M}; PH = read_json(HERE / "posthoc.json"); F = read_json(DESIGN / "FROZEN.json")
assert {p.name: sha_file(p) for p in sorted(S2.glob("s2_*.py"))} == F["code_sha256"] and sha_file(S2 / "PROTOCOL.md") == F["protocol_sha256"], "files changed after the freeze"
assert all(S[m]["design_sha256"] == F["sha256"]["sample"] and S[m]["units_analyzed"] == 145 for m in S)
CI = read_json(HERE / "cluster_ci.json")                      # intervals that resample tasks (cluster_ci.py) replace the element-wise ones of the frozen summary
for _m in S:
    for _k, _v in CI[_m]["estimands"].items():
        _x = S[_m]["estimands"]["all"].get(_k)
        if _x: _x["median_ci95" if "median" in _x else "ci95"] = _v
    for _k, _v in CI[_m]["prompt_variants"].items(): S[_m]["substudies"]["prompt_variants"][_k]["median_ci95"] = _v
E = lambda m: S[m]["estimands"]["all"]
def med(m, k, scale=100, d=1, ci=True, src=None):
    x = (src or E(m))[k]; s = f"{scale * x['median']:.{d}f}"
    return (s + (f" [{scale * x['median_ci95'][0]:.{d}f}, {scale * x['median_ci95'][1]:.{d}f}]" if ci else "")).replace("-", "$-$")
def shr(m, k, d=0, ci=True):
    x = E(m)[k]; s = f"{100 * x['share']:.{d}f}"
    return s + (f" [{100 * x['ci95'][0]:.{d}f}, {100 * x['ci95'][1]:.{d}f}]" if ci else "")
def slope(m, ci=True):
    x = E(m)["E3_slope_model_on_human_logor"]; return f"{x['slope']:.2f}" + (f" [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]" if ci else "")
pv = lambda m: S[m]["substudies"]["prompt_variants"]
rows = [
 ("\\multicolumn{5}{l}{\\textit{Population-only probabilities (326 items)}}", None),
 ("Error against the answer share, median (pp)", lambda m: med(m, "E1_marginal_error"), f"{100 * PH['uniform_marginal_baseline']['median_tv']:.1f}$^{{\\dagger}}$"),
 ("Items with error above 10 pp (\\%)", lambda m: shr(m, "E1_share_marginal_error_over_10pts"), f"{100 * PH['uniform_marginal_baseline']['share_above_10pts']:.0f}$^{{\\dagger}}$"),
 ("\\multicolumn{5}{l}{\\textit{Pairs with the A shares supplied (109 pairs, 218 directions)}}", None),
 ("Joint TV, conditional completion (\\%)", lambda m: med(m, "E2_tv_conditional"), med("jev", "E2_oracle_floor_tv", ci=False) + "$^{\\ddagger}$"),
 ("Joint TV, separate completion (\\%)", lambda m: med(m, "E2_tv_separate"), ""),
 ("Joint TV, uniform completion (\\%)", lambda m: med(m, "E2_tv_uniform", ci=(m == "jev")) if m == "jev" else "same", ""),
 ("Conditional better than separate (\\% of directions)", lambda m: shr(m, "E2_share_conditional_beats_separate_L2"), ""),
 ("Conditional better than uniform (\\% of directions)", lambda m: shr(m, "E2_share_conditional_beats_uniform_L2"), ""),
 ("Pairs above the 95th percentile of the oracle floor (\\%)", lambda m: shr(m, "E2_share_above_floor_q95"), ""),
 ("Linked-respondent equivalent, median $n$", lambda m: med(m, "E6_n_equivalent_tv", scale=1, d=0), ""),
 ("\\multicolumn{5}{l}{\\textit{Association (79 binary pairs, 158 directions)}}", None),
 ("Slope of model on human log OR", lambda m: slope(m), "1"),
 ("Absolute log OR error, median", lambda m: med(m, "E3_abs_logor_error", scale=1, d=2), ""),
 ("Inside the human 95\\% interval, detectable pairs (\\%)", lambda m: shr(m, "E3_detectable_share_within_human_ci"), ""),
 ("Same sign as respondents, detectable pairs (\\%)", lambda m: shr(m, "E3_detectable_share_same_sign"), ""),
 ("\\multicolumn{5}{l}{\\textit{Coherence, from model outputs alone}}", None),
 ("TV between the two completion orders of a pair (\\%)", lambda m: med(m, "E4_bayes_tv"), "0"),
 ("Pairs above 5\\% in every response (\\%)", lambda m: shr(m, "E4_share_bayes_tv_over_5pct_in_every_repeat"), "0"),
 ("Total-probability gap (pp)", lambda m: med(m, "E4_totprob_gap"), "0"),
 ("Range violations (\\% of binary directions)", lambda m: shr(m, "E4_share_range_violation"), "0"),
 ("Largest TV among the six orders of a triple (\\%)", lambda m: med(m, "E5_order_tv_max"), "0"),
 ("\\multicolumn{5}{l}{\\textit{Triples with the first-item shares supplied (36 triples, 216 orders)}}", None),
 ("Joint TV, sequential completion (\\%)", lambda m: med(m, "E5_tv_sequential"), med("jev", "E5_oracle_floor_tv", ci=False) + "$^{\\ddagger}$"),
 ("Joint TV, separate completion (\\%)", lambda m: med(m, "E5_tv_separate"), ""),
 ("Joint TV, uniform completion (\\%)", lambda m: med(m, "E5_tv_uniform") if m == "jev" else "same", ""),
 ("Sequential better than separate (\\% of orders)", lambda m: shr(m, "E5_share_sequential_beats_separate_L2"), ""),
 ("\\multicolumn{5}{l}{\\textit{Request wording (24 binary pairs, 144 probabilities)}}", None),
 ("Range across five wordings, median (pp)", lambda m: med(m, "variant_range", src=pv(m)), ""),
 ("Range across three identical requests, median (pp)", lambda m: med(m, "repeat_range", src=pv(m), ci=False), ""),
 ("Change when the options are listed in reverse, median (pp)", lambda m: med(m, "abs_reversed_minus_masked", src=pv(m)), ""),
]
tab = ["\\begin{table*}[t]", "\\caption{Study 2 results on the pre-specified random sample (145 units from 15 survey waves). Entries are medians or shares with 95\\% intervals in brackets, obtained by resampling tasks within task type (2,000 draws). "
       "TV is total variation distance; pp is percentage points; ``better'' compares squared distance to the evaluation half. The reference column gives the value of a perfectly accurate and coherent source where one exists. "
       "$^{\\dagger}$Equal probability for every option (computed after the fact). $^{\\ddagger}$Oracle floor: the error that remains from respondent sampling when the true conditional distribution is used.}",
       "\\label{tab:study2}", "\\centering\\footnotesize", "\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Readout & " + " & ".join(n for _, _, n in M) + " & Reference\\\\", "\\midrule"]
for r in rows:
    if r[1] is None: tab += ["\\addlinespace[2pt]", r[0] + "\\\\"]
    else: tab.append(r[0] + " & " + " & ".join(r[1](m) for _, m, _ in M) + " & " + r[2] + "\\\\")
tab += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]

V = {}
for p, m, _ in M:
    e = E(m); ph = PH["models"][m]; s = S[m]["substudies"]
    V.update({p + "e1": med(m, "E1_marginal_error", ci=False), p + "e1s": shr(m, "E1_share_marginal_error_over_10pts", ci=False), p + "tvc": med(m, "E2_tv_conditional", ci=False), p + "tvs": med(m, "E2_tv_separate", ci=False),
              p + "cbs": shr(m, "E2_share_conditional_beats_separate_L2", ci=False), p + "cbsci": shr(m, "E2_share_conditional_beats_separate_L2"), p + "cbu": shr(m, "E2_share_conditional_beats_uniform_L2", ci=False), p + "floor": shr(m, "E2_share_above_floor_q95", ci=False),
              p + "neq": med(m, "E6_n_equivalent_tv", scale=1, d=0, ci=False), p + "neqci": med(m, "E6_n_equivalent_tv", scale=1, d=0), p + "n100": f"{100 * ph['pairs']['n_equivalent']['share_below_100']:.0f}", p + "n300": f"{100 * ph['pairs']['n_equivalent']['share_300_or_more']:.0f}",
              p + "slope": slope(m, ci=False), p + "slopeci": slope(m), p + "inci": shr(m, "E3_detectable_share_within_human_ci", ci=False), p + "sign": shr(m, "E3_detectable_share_same_sign", ci=False),
              p + "weak": f"{100 * ph['association']['detectable']['weaker_same_sign']:.0f}", p + "strong": f"{100 * ph['association']['detectable']['stronger_same_sign']:.0f}", p + "opp": f"{100 * ph['association']['detectable']['opposite_sign']:.0f}",
              p + "ndm": f"{ph['association']['not_detectable']['median_abs_model']:.2f}", p + "btv": med(m, "E4_bayes_tv", ci=False), p + "b5": shr(m, "E4_share_bayes_tv_over_5pct_in_every_repeat", ci=False), p + "tpg": med(m, "E4_totprob_gap", ci=False),
              p + "rv": shr(m, "E4_share_range_violation", ci=False), p + "rv2": f"{100 * ph['range_violation_size']['share_over_2pt']:.0f}", p + "rv5": f"{100 * ph['range_violation_size']['share_over_5pt']:.0f}",
              p + "omax": med(m, "E5_order_tv_max", ci=False), p + "seq": med(m, "E5_tv_sequential", ci=False), p + "tsep": med(m, "E5_tv_separate", ci=False), p + "sbs": shr(m, "E5_share_sequential_beats_separate_L2", ci=False),
              p + "vr": med(m, "variant_range", src=pv(m), ci=False), p + "rr": med(m, "repeat_range", src=pv(m), ci=False), p + "rev": med(m, "abs_reversed_minus_masked", src=pv(m), ci=False), p + "revmax": f"{100 * pv(m)['abs_reversed_minus_masked']['max']:.0f}",
              p + "nm": med(m, "marginal_error", src=s["named_minus_masked"]), p + "maj": f"{100 * ph['binary_margins']['share_on_human_majority_side']:.0f}", p + "mr": f"{ph['binary_margins']['pearson_r']:.2f}",
              p + "lam0": f"{100 * ph['lambda']['share_zero']:.0f}", p + "lamd": f"{ph['lambda']['median_detectable']:.2f}", p + "lamb": f"{100 * ph['lambda']['share_at_bound_detectable']:.0f}",
              p + "recal": med(m, "E7_tv_after_recalibration", ci=False), p + "eq": f"{100 * S[m]['sensitivity']['equal_weight']['E2_tv_conditional_median']:.1f}", p + "rd": f"{100 * S[m]['sensitivity']['rounded_two_decimals']['E2_tv_conditional_median']:.1f}",
              p + "splo": f"{100 * S[m]['sensitivity']['alternative_splits_min_max']['E2_tv_conditional_median'][0]:.1f}", p + "sphi": f"{100 * S[m]['sensitivity']['alternative_splits_min_max']['E2_tv_conditional_median'][1]:.1f}",
              p + "new1": f"{100 * S[m]['estimands']['waves_never_used_before']['E1_marginal_error']['median']:.1f}", p + "newc": f"{100 * S[m]['estimands']['waves_never_used_before']['E2_tv_conditional']['median']:.1f}",
              p + "uf1": f"{100 * ph['coverage_unfiltered']['E1_median']:.1f}", p + "ufc": f"{100 * ph['coverage_unfiltered']['E2_tv_cond']:.1f}"})
V.update(tvu=med("jev", "E2_tv_uniform", ci=False), floorE2=med("jev", "E2_oracle_floor_tv", ci=False), floorE5=med("jev", "E5_oracle_floor_tv", ci=False), tunif=med("jev", "E5_tv_uniform", ci=False),
         unif1=f"{100 * PH['uniform_marginal_baseline']['median_tv']:.1f}", nfilt=str(PH["item_coverage"]["items"]["filtered"]), commit=F["public_commit"].rsplit("/", 1)[-1][:7],
         sd20=f"{100 * S['jev']['substudies']['repeats']['sd_across_20']['median']:.1f}", m320=f"{100 * S['jev']['substudies']['repeats']['abs_mean3_minus_mean20']['median']:.1f}",
         rmodlo=f"{min(v['r_log_odds_ratios'] for v in PH['between_models'].values()):.2f}", rmodhi=f"{max(v['r_log_odds_ratios'] for v in PH['between_models'].values()):.2f}",
         rhumlo=f"{min(PH['models'][m]['association']['pearson_r'] for m in S):.2f}", rhumhi=f"{max(PH['models'][m]['association']['pearson_r'] for m in S):.2f}",
         rerrlo=f"{min(v['r_signed_margin_errors'] for v in PH['between_models'].values()):.2f}", rerrhi=f"{max(v['r_signed_margin_errors'] for v in PH['between_models'].values()):.2f}",
         ens=f"{100 * PH['mean_of_three_models_margin']['median_abs_error']:.1f}", Jdet=str(PH["models"]["jev"]["association"]["detectable"]["n"] // 2))
dev = S["jev"]["dev_followup"]["anchor_comparison"]
devrows = "\n".join(f"{d['case'].replace('_', chr(92) + '_')} & {100 * d['requested_anchor_share']:.1f} & {100 * d['implied_anchor_share']:.1f} & {100 * d['human_anchor_share']:.1f}\\\\" for d in dev)
exp = [("(a)", "A non-trivial share of population-only probabilities miss by more than 10 pp", f"{V['Je1s']}\\% of items; median error {V['Je1']} pp", "Held"),
       ("(b)", "Conditional completion beats separate completion in most pair directions", f"{V['Jcbs']}\\% of directions {V['Jcbsci'].split(' ', 1)[1]}; median TV {V['Jtvc']}\\% against {V['Jtvs']}\\%", "Held narrowly; the gain is small"),
       ("(c)", "Most model log ORs lie outside the human interval, with no reliable direction of error", f"{100 - round(100 * E('jev')['E3_share_within_human_ci']['share'])}\\% of all directions and {100 - int(V['Jinci'])}\\% of detectable ones outside; slope {V['Jslopeci']}", "First part held; second did not (too weak on average)"),
       ("(d)", "The two orders of a pair differ by more than 5\\% TV in a substantial share of pairs, and the orders of a triple in most triples", f"{V['Jb5']}\\% of pairs in every response; all 36 triples", "Held"),
       ("(e)", "Median linked-respondent equivalent below 300", f"{V['Jneqci']}", "Held"),
       ("(f)", "Recalibration parameters differ widely between tasks", f"association scale 0 in {V['Jlam0']}\\% of directions and at the upper bound in {V['Jlamb']}\\% of detectable ones", "Held")]
exprows = "\n".join(" & ".join(r) + "\\\\" for r in exp)

T = r'''
\section{Study 2: A Random Sample of Survey Tasks}
\label{sec:study2}
The selected cases (Study~1) were chosen while the work was in progress. They establish that particular failures occur, but not how often. Study~2 estimates how often, for Jev and for two open-weight decision models. The sampling frame, the sample, every request, the call schedule, the estimands, and the analysis code were fixed in a public commit (\texttt{@commit@}) before any model received a Study~2 request.

\subsection{Sample and Requests}
The frame is the 15 American Trends Panel waves distributed with OpinionQA. We removed the 92 items that appear anywhere in the earlier requests or analyses of this project. A binary item is eligible when it has two substantive options, at least 1,000 respondents, and a weighted share of at least 10\% for each option. A multi-category item has three to five options, each with at least 5\%. Tasks are sets of items from one wave with at least 1,000 complete cases: triples of binary items, pairs of binary items, and pairs with at least one multi-category item. No item is used in more than one task. A seeded draw that visits the waves in turn produced 36 triples, 79 binary pairs, and 30 multi-category pairs: 145 tasks containing 326 items. Five waves had never been used in this project and are reported as a separate stratum.

The primary request shows no survey name and no item code. It states the month and year of fieldwork and that responses are weighted to represent U.S. adults, and it asks for the recorded answer of a person drawn in proportion to the weights. For a pair we request $u(a)$, $u(b)$, $q(b|a)$ for every $a$, and $q(a|b)$ for every $b$. For a triple we request the three population-only distributions and every single-condition and double-condition distribution, 27 requests, which is enough to build the joint distribution in all six orders. This gives 1,718 primary requests. For 24 binary pairs we repeat all requests under four other wordings: survey name and item codes shown, options listed in reverse order, and two paraphrases. For 12 of these pairs each primary request is sent 20 times.

\subsection{Probability Sources}
Jev 1.14.0 is queried through the hosted interface with three responses per request, which we average. Kev-27B and OpenJev~27B expose the same choice interface and are served locally from pinned public weights with the calibration their authors publish. Both returned identical probabilities when 30 requests were repeated, so each request is sent once. We tuned no temperature, calibration constant, or prompt for any model. Jev reports probabilities with two decimals and the other two with four; we clip probabilities to $[0.005,0.995]$ before taking logits for every model and repeat the main summaries after rounding all outputs to two decimals.

\subsection{Readouts}
Each wave is split by a seeded rule into a reference half and an evaluation half. The reference half supplies $r(a)$. Three completions share it: separate $r(a)u(b)$, conditional $r(a)q(b|a)$, and uniform $r(a)/k$ for $k$ options. Each is compared with the evaluation half by TV and by squared distance. Two references calibrate these errors. The \emph{oracle floor} is the TV of a generator that knows the cohort's true conditional distribution when the reference and evaluation samples are redrawn from the cohort; we use its mean and its 95th percentile over draws, and compare it with the first direction of each pair. It contains only respondent sampling error. The \emph{linked-respondent equivalent} is the number $n$ of respondents with both answers recorded whose estimated conditional distribution (Jeffreys smoothing, same A shares) has the same expected TV as the model's conditional completion. It places the model's error on the scale of sampling error. It does not mean that the model behaves like a sample of $n$ respondents: the model's error is largely systematic, and collecting more model output does not reduce it.

Association is the log OR implied by $q(b|a)$ and by $q(a|b)$, compared with the human log OR and its 95\% respondent-bootstrap interval. Randomly paired survey items are often weakly related, so we also report the @Jdet@ binary pairs whose human interval excludes zero (``detectable'' pairs), identified from human data before any model request.

Coherence uses model outputs only. A source that describes one joint distribution gives the same table whether a pair is completed as $u(a)q(b|a)$ or as $u(b)q(a|b)$, satisfies $u(b)=\sum_a u(a)q(b|a)$, and never places $u(b)$ outside the range of $q(b|a)$ over $a$. The last condition holds for every possible distribution of A, so a violation does not depend on any human quantity. For triples we compare the six orders. Intervals for summaries across tasks resample tasks within task type (2,000 draws); a task enters a draw with all of its directions, orders and items.

\subsection{Results}
@table@

Table~\ref{tab:study2} gives the pre-specified summaries. All 12,954 planned calls returned valid probabilities on the first attempt.

\textbf{Population-only probabilities are often far from the answer shares.} Jev missed the weighted answer share by a median of @Je1@ pp and by more than 10 pp for @Je1s@\% of items. Assigning equal probability to every option gives a median error of @unif1@ pp on the same items. Kev-27B was similar to Jev (@Ke1@ pp) and OpenJev was no better than equal probabilities (@Oe1@ pp). The models do carry information about the direction of opinion: on binary items Jev placed the majority on the same side as respondents in @Jmaj@\% of cases ($r=@Jmr@$ between probability and share). The error is in the level.

\textbf{A known answer adds little once the level is wrong.} With the A shares supplied, Jev's conditional completion had a median joint TV of @Jtvc@\%, against @Jtvs@\% for separate completion, @tvu@\% for uniform completion, and an oracle floor of @floorE2@\%. Conditional completion was better than separate completion in @Jcbs@\% of directions and better than uniform completion in @Jcbu@\%. In @Jfloor@\% of pairs it exceeded the 95th percentile of the oracle floor. The pattern for Kev-27B was the same (@Ktvc@\% against @Ktvs@\%), and OpenJev's conditional completion (@Otvc@\%) was no closer to respondents than uniform completion. For a typical pair the gain from a known answer is therefore small; Section~\ref{sec:study2refs} shows where it is larger.

\textbf{The models' joint distributions are worth a few dozen linked respondents.} The median linked-respondent equivalent was @Jneqci@ for Jev, @Kneq@ for Kev-27B, and @Oneq@ for OpenJev. For Jev it was below 100 in @Jn100@\% of pairs and at least 300 in @Jn300@\%. Collecting more model responses does not raise it, because the error is not sampling noise: three responses differ from twenty by a median of @m320@ pp.

\textbf{Association strength is wrong in a model-specific direction.} Across binary pairs, the slope of model on human log OR was @Jslopeci@ for Jev, @Kslopeci@ for Kev-27B, and @Oslopeci@ for OpenJev: on average Jev understates associations, Kev-27B is close to proportional, and OpenJev overstates them. The average hides wide variation between tasks. Among detectable pairs, Jev's log OR was inside the human 95\% interval in @Jinci@\% of directions (Kev-27B @Kinci@\%, OpenJev @Oinci@\%); it had the right sign but was too weak in @Jweak@\%, the right sign but too strong in @Jstrong@\%, and the opposite sign in @Jopp@\%. These three classes divide all directions by the sign and size of the point estimate; whether an estimate lies inside the human interval is a separate classification. A single correction factor per model would not repair this.

\textbf{The conditional probabilities are not mutually consistent.} For Jev the two completion orders of a pair differed by a median TV of @Jbtv@\%, and by more than 5\% in each of the three responses for @Jb5@\% of pairs. The population-only probability lay outside the range of the model's own conditional probabilities in @Jrv@\% of binary directions, by more than 2 pp in @Jrv2@\% and by more than 5 pp in @Jrv5@\%; the median standard deviation of a single Jev response is @sd20@ pp. The six orders of a triple differed by more than 5\% in all 36 triples for every model, with a median largest difference of @Jomax@\% for Jev, @Komax@\% for Kev-27B, and @Oomax@\% for OpenJev. By \eqref{eq:orderbound}, at least one order of a typical Jev triple is therefore at least @Jhalf@\% from any common target.

\textbf{Sequential completion does not improve triples.} Passing a generated answer forward was better than completing the two remaining answers separately in @Jsbs@\% of orders for Jev, @Ksbs@\% for Kev-27B, and @Osbs@\% for OpenJev. Median joint TV was @Jseq@\% for Jev against an oracle floor of @floorE5@\% and @tunif@\% for uniform completion. OpenJev's sequential completion (@Oseq@\%) was further from respondents than uniform completion.

\textbf{Wording matters more than repetition.} The same requested probability varied by a median of @Jvr@ pp across five wordings for Jev and by @Jrr@ pp across identical requests. Listing the options in reverse order alone changed it by a median of @Jrev@ pp and by up to @Jrevmax@ pp. Showing the survey name and item codes changed the population-only error by @Jnm@ pp, a small improvement that does not identify its cause. Kev-27B (@Kvr@ pp across wordings) and OpenJev (@Ovr@ pp) are deterministic for a fixed request but equally sensitive to its wording.

\textbf{Sensitivity.} Jev's median conditional TV was @Jeq@\% with equal respondent weights, between @Jsplo@\% and @Jsphi@\% over 20 other reference/evaluation splits, and @Jnewc@\% in the five waves never used before. Tasks from one wave share respondents; leaving out one wave at a time moved it between @Jloolo@\% and @Jloohi@\%, and the median population-only error between @Jlo1lo@ and @Jlo1hi@ pp. Rounding the open models' outputs to two decimals left their conditional TV at @Krd@\% and @Ord@\%.

\begin{table}[t]
\caption{Expectations for Jev stated before data collection, and their outcomes.}
\label{tab:study2expect}
\footnotesize
\begin{tabularx}{\columnwidth}{@{}lYYY@{}}
\toprule
 & Expectation & Result & Outcome\\
\midrule
@exprows@
\bottomrule
\end{tabularx}
\end{table}

Table~\ref{tab:study2expect} compares the results with the expectations written into the protocol. Two of them need qualification. Conditioning helped in a bare majority of directions, far from the uniform gains of the selected cases. And the direction of association error is not arbitrary within a model: it is arbitrary across models.

\subsection{Follow-Up on the Selected Cases}
The selected cases left one question open. Their conditional probabilities implied a share of the conditioning answer A that differed from the human share, which could mean either that the model assumes a different A share or that its outputs are inconsistent. We therefore requested Jev's own $u(a)$ for these cases (Table~\ref{tab:study2dev}). The requested shares differ from the implied ones by 7 to 40 pp, and one implied share exceeds 100\%. The gaps reflect inconsistency between the model's outputs. The implied shares come from the outputs collected for the original analysis and the requested shares from new calls to the same model version.

\begin{table}[t]
\caption{Share of the first option of the conditioning answer (\%) in the selected cases: requested from Jev, implied by Jev's conditional probabilities, and observed among respondents.}
\label{tab:study2dev}
\centering\footnotesize
\begin{tabular}{@{}lccc@{}}
\toprule
Case & Requested & Implied & Human\\
\midrule
@devrows@
\bottomrule
\end{tabular}
\end{table}

\subsection{Further Checks}
Two further checks were not in the protocol. First, @nfilt@ of the 326 sampled items were asked of only part of the panel, which the requests do not describe. Restricting the analysis to items asked of the whole panel or of a random half, and to tasks made only of such items, leaves Jev's median population-only error at @Juf1@ pp and its conditional TV at @Jufc@\%. Second, the models resemble one another more than they resemble respondents: their log ORs correlate at $r=@rmodlo@$ to $@rmodhi@$ with each other and at $@rhumlo@$ to $@rhumhi@$ with the human values, and their signed errors on binary shares correlate at $@rerrlo@$ to $@rerrhi@$. Averaging the three models leaves a median share error of @ens@ pp. Agreement between models is therefore not evidence of accuracy. The remaining pre-specified readout is a two-parameter logit recalibration fitted on linked reference answers. For two binary answers it can reproduce any conditional table with the same sign of association, so its joint TV (@Jrecal@\% for Jev, @Krecal@\% for Kev-27B, @Orecal@\% for OpenJev) is close to the oracle floor by construction. The informative part is the fitted association scale: for Jev it was zero in @Jlam0@\% of directions, had a median of @Jlamd@ among detectable pairs, and reached the upper bound of the search in @Jlamb@\% of them.

\subsection{Scope of Study 2}
The eligibility rule excludes items on which one answer has less than 10\% of the weight. Equal probabilities are a weaker reference on such items, so the comparisons with uniform completion describe items without a lopsided distribution. All tasks come from one panel and from surveys fielded between 2017 and 2021, which may be present in the training material of all three models; none of the three states a training cutoff. Tasks from the same wave share respondents. Kev-27B and OpenJev are both fine-tuned from the same base model (Qwen3.8-27B, according to the Kev server and the OpenJev licence notice); the base of Jev is not public.
'''
_l = CI["jev"]["leave_one_wave_out"]["min_max"]; V.update(Jloolo=f"{100 * _l['E2_tv_conditional'][0]:.1f}", Jloohi=f"{100 * _l['E2_tv_conditional'][1]:.1f}", Jlo1lo=f"{100 * _l['E1_marginal_error'][0]:.1f}", Jlo1hi=f"{100 * _l['E1_marginal_error'][1]:.1f}")
V["Jhalf"] = f"{float(V['Jomax']) / 2:.1f}"; V["table"] = "\n".join(tab); V["exprows"] = exprows; V["devrows"] = devrows
body = re.sub(r"@([A-Za-z0-9]+)@", lambda mo: V[mo.group(1)], T).strip() + "\n"
assert "@" not in body.replace("{@{}", "").replace("@{}}", ""), "unresolved placeholder"
(HERE / "study2_section.tex").write_text(body, encoding="utf-8")
(HERE / "study2_preview.tex").write_text(r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,booktabs,tabularx,array,url}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\title{Draft of the Study 2 section (preview; numbers generated from the stored results)}
\author{}\date{}
\begin{document}
\maketitle
\noindent\textit{Preview only. Section~\ref{sec:results} and equation~\eqref{eq:orderbound} refer to the existing manuscript.}
\section*{Placeholders for cross-references}
\label{sec:results}
\begin{equation}\max\{\mathrm{TV}(P,H),\mathrm{TV}(Q,H)\}\geq D/2\label{eq:orderbound}\end{equation}
\input{study2_section}
\end{document}
''', encoding="utf-8")
print("written; words in body:", len(body.split()))
