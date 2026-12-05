# Study 3 protocol: questions fielded after the models were released

Status: DRAFT until committed to the public repository; `python3 s3_design.py --freeze=<commit>` records the hashes and
`x_run.py s3 run` refuses to request any model output before that.

## Purpose
Two reviewers asked whether the survey answers could have been in the models' training data, and whether a survey
released after training could be added. No model in this study states a training cutoff. A survey fielded after a
model's public release is necessarily outside its training data. Study 3 uses such a survey.

## Data
Pew Research Center American Trends Panel Wave 203, fielded November 9-15, 2026 (N=10,247), published topline
(`PP_2026.11.19_post-midterm-attitudes_topline.pdf`, sha256 in `items_w203.json`). Release dates: Jev 1.14.0 on
2026-10-14 (press coverage of the vendor announcement); Kev-27B reports 2026-10-01. Both precede fieldwork. The OpenJev
weights were published after the topline, so OpenJev is reported separately and is not counted as a post-release test.
For the hosted model we rely on the pinned version string `jev-1.14.0` denoting unchanged weights.

Respondent-level data for this wave are not public. Only the published answer shares are available.

## Items (`make_items.py`, `items_w203.json`)
Every closed-ended question in the topline with published percentages for this wave, two to five substantive options,
asked of all respondents or of a random questionnaire form: 29 items. Questions with a filtered base are excluded.
Question wording and percentages come from the topline (the transcribed percentages were checked by program against
the text of the PDF: 29 of 29 agree); the order of the answer options follows the published questionnaire for the wave.
Six items have no earlier published measurement of the same question; for the others the most recent earlier value
printed in the topline is recorded (all earlier values predate 2026-10-14).

## Requests (`s3_design.py`, seed 20261212)
The Study 2 primary request text is used unchanged (no survey name, no item code, field period "November 2026").
Items are paired at random within the group that shares respondents (all respondents, form 1, form 2): 14 pairs and one
single item. For a pair the requests are u(a), u(b), q(b|a) for every a and q(a|b) for every b: 128 requests.
Hosted models: three responses per request, averaged. Deterministic local models: one response, plus a second for 30
requests.

## Readouts (`s3_analyze.py`)
M1. Error of the population-only probability against the published share ("No answer" removed, shares renormalized;
    TV for more than two options). Summaries: median; share above 10 points; the same for the six questions never
    published before. References: equal probability for every option; for questions asked before, the most recent
    earlier published value (a forecast available to anyone before the models were released).
M2. Coherence from model outputs alone, as in Study 2 E4: TV between u(a)q(b|a) and u(b)q(a|b); total-probability gap;
    share of directions in which u(b) lies outside the range of q(b|a).
The same summaries from Study 2 are shown next to them for each model.

## What this study can and cannot show
It tests two of the Study 2 findings (level error, incoherent conditional outputs) on questions that cannot have been
seen in training. It cannot test conditional accuracy or association, which need linked answers. Published shares are
whole percentages with a sampling error of about 1.4 points. The questions concern events after the models' release
(the 2026 midterm result), so a larger error than in Study 2 may reflect unfamiliar events as well as the absence of
recall; a similar error would indicate that recall did not drive the Study 2 results. Twenty-nine items and fourteen
pairs give wide uncertainty; results are reported as counts and medians without tests.

## Additional probability sources (post hoc, `models_extra.json`)
Sources added after the Study 2 freeze (an earlier Jev version; a general-purpose language model read through first-token
log probabilities) run the frozen Study 2 requests through `x_run.py s2` and the Study 3 requests through `x_run.py s3`.
They are reported as additions made after the Study 2 results were known.
