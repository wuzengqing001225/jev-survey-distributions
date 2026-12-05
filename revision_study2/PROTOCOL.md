# Study 2 protocol: pre-specified random sample of survey tasks

Status: DRAFT until committed to the public repository. The commit hash is recorded in `design/FROZEN.json`
by `s2_freeze.py`, and `s2_run.py` refuses to request any model output before that file exists or after a
design file has changed.

## 1. Purpose

Study 1 (the 13 comparisons of the submitted manuscript) selected its cases adaptively. It shows that certain
failures occur but not how often. Study 2 estimates how often they occur on a random sample of survey tasks,
for more than one probability source, with every selection and analysis rule fixed before any model output for
these tasks exists.

Study 1 results informed the choice of readouts below. No Study 2 item has been sent to any model by this
project. The analyst has read the wording of the sampled items but no model output for them.

## 2. Sampling frame and sample (`s2_frame.py`, seed 20261207)

Source: the 15 American Trends Panel waves distributed with OpinionQA (file hashes in `design/frame.json`).

Excluded: every item whose identifier appears in any earlier request, analysis or release file of this project
(92 items, `design/excluded_items.json`, rebuilt by `s2_exclusions.py`).

Eligible binary item: exactly two answer options other than "Refused"; at least 1,000 respondents chose one of
them; each option has a weighted share of at least 10%.
Eligible multi-category item: three to five such options; at least 1,000 respondents; each option at least 5%.

Units, all within one wave, each item used at most once in the whole sample:
- binary triple: three binary items, at least 1,000 complete cases, every cell of each pairwise 2x2 table has at
  least 25 respondents;
- binary pair: two binary items, at least 1,000 complete cases, every cell has at least 25 respondents;
- multi-category pair: two items of which at least one is multi-category, at least 1,000 complete cases.

Draw: waves are visited round-robin in a seeded random order; within a wave candidate units are visited in a
seeded random order and accepted when they satisfy the rules and reuse no item. Per-wave quotas: 3 triples,
8 binary pairs, 3 multi-category pairs. Overall targets: 36, 100, 30. Triples are drawn first, then binary pairs,
then multi-category pairs. Item order inside a unit is randomized.

Result on 2026-12-04: 36 triples, 79 binary pairs (the frame is exhausted before 100), 30 multi-category pairs;
145 units from 15 waves. Five waves (W26, W32, W42, W50, W82) were never used in any earlier request of this
project and are reported as a separate stratum.

Substudies, drawn from the sampled binary pairs with the same seed: 24 pairs for prompt variants, of which 12
also receive 20 repeated requests.

## 3. Requests (`s2_requests.py`, schedule seed 20261208)

Target quantity: the weighted distribution of recorded answers among the unit's complete cases (respondents who
gave a listed option to every item of the unit). The request states that responses are weighted to represent
U.S. adults and that a person is drawn in proportion to the survey weights.

Primary condition ("masked"): no survey name and no item code; the month and year of fieldwork are given.
For a pair (A, B) the requests are u(A), u(B), q(B | A=a) for every a, and q(A | B=b) for every b.
For a triple they are the three margins, the twelve single-condition probabilities q(Xi | Xj=v), and the twelve
double-condition probabilities q(Xi | Xj=v, Xk=w): 27 requests, enough to build the joint distribution in all six
generation orders.

Prompt variants (24 pairs, all six requests each): "named" (survey name and item codes shown), "reversed"
(answer options listed in reverse order), "para1" and "para2" (two rewordings of the population description and
instruction). Exact texts are in `s2_requests.py`.

Hosted models: three responses per request; 20 per primary request on the 12-pair repeat subsample. Requests are
issued in a seeded random order. The development follow-up of Section 8 may be run first as a live check of the
interface, because it does not touch the sampled tasks. Local models whose output is a deterministic forward pass: one response per
request, plus a second response for 30 requests to verify determinism.

Counts: 1,718 primary requests, 576 variant requests; 8,226 calls for a hosted model including the 40
development follow-up requests of Section 8.

## 4. Probability sources (`models.json`)

- **Jev 1.14.0**, hosted Choice interface (TypeSafe), model string `jev-1.14.0`; a response that reports another
  version is rejected.
- **Kev-27B** (open weights, Apache-2.0): Hub repository `jaredpalmer/kev-27b`, tag `v1.0` (resolved commit
  `af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf`; the server reports the base model `Qwen/Qwen3.8-27B`), served locally with the
  authors' server (`python -m kev.serve`, repository `github.com/jaredpalmer/kev` at commit
  `0588f85f17efe63b02b759afce26e2a40e5fad52`) in bf16 through MLX on an Apple Silicon machine with 128 GB of memory.
  The calibration temperature stored in the checkpoint is used (model card: 1.32); `KEV_TEMPERATURE` is not set.
- **OpenJev 27B** (open weights, CC BY-NC 4.0): the 8-bit MLX text-only build `openjev/openjev-MLX` at commit
  `ddbabafe9fbf296d767a91ad99717752530a3927`, served with the authors' helper (`helper/shim_mlx.py` and
  `helper/shim.py` from `openjev/openjev` at commit `1c341f65bfe5d50fdb935c71e9739c9e0938d6c4`) and the constants
  published with that build: READOUT_T=0.85, READOUT_NOUL_T=1.829074, READOUT_NOUL_BIAS=0, READOUT_TARGETED=1,
  READOUT_INSTR_STYLE=pyrepr, SHIM_STAGGER=1.

The two open models were chosen on 2026-12-05, before any of them had received any request from this project,
because each documents a TypeSafe-style choice interface that returns option probabilities, has public weights
with 27B parameters, and can be served on the available machine. They were not chosen on
any result.

All three sources receive the same request content. The adapters differ only in transport: Jev and Kev receive the
state as a JSON object, OpenJev receives the same object serialized as JSON text, and each receives its own model
name. This project tunes no temperature, calibration constant or prompt for any model; each is used as published.
The resolved commit of the weights and of the server code is written into `models.json` before the freeze and is
copied into every stored response, together with what each server reports about itself (`info_paths`).

Substitution rule for Kev-27B. Its authors describe the 96-128 GB Apple Silicon path as expected but not measured.
If the server cannot load the model or `s2_run.py probe kev-27b` fails on this machine, Kev-9B (`jaredpalmer/kev-9b`,
tag `v1.0`, entry `kev-9b`) replaces it. The substitution is decided before any Study 2 request is sent to either
Kev model and is reported. Outcome on 2026-12-05: Kev-27B loaded (MLX, bfloat16) and passed the probe, as did
OpenJev and Jev; the substitution is not used.

Determinism rule for local models. A local model is collected with one response per request plus a second response
for 30 requests. If any probability differs by more than 0.001 between the two responses (`s2_run.py status`), the
model is re-collected with the hosted schedule (three responses per request, 20 on the repeat subsample) and treated
like a hosted model in every readout.

No language model read through token log probabilities is included in the pre-specified set. If one is added
later it is reported as a post hoc addition.

A model may be dropped only for a technical reason recorded before its outputs are analyzed (cannot be served,
fails the probe, returns invalid probabilities); it is never dropped because of its results. The open models are
not independent replications of each other or of Jev where they share a base model or training data; the base
model each set of authors states is reported next to the results.

## 5. Readouts (`s2_analyze.py`)

Every unit has a seeded half split of its wave into a reference half and an evaluation half (seed 20261209).
"Anchor" means the weighted margin of one item estimated on the reference half. TV is total variation distance.
The mean of the first three responses is used for hosted models.

Interface precision. The probes of 2026-12-05 (a coin and a playing card; no survey content) showed that Jev
returns probabilities with two decimals while Kev and OpenJev return four. For every model, probabilities are
clipped to [0.005, 0.995] (half of Jev's rounding unit) before any logit is taken (E3, E4 direction gap, E7). The
share of responses with at most two decimals and the share of probabilities at or beyond 0.01 / 0.99 are reported
per model, and the main summaries are recomputed with every model's outputs rounded to two decimals, so that a
difference between models cannot be an effect of reporting precision alone.

E1 Marginal error. |u(X) - human share| on the full complete-case cohort (TV for multi-category items).
   Summary: median; share of items above 10 points.

E2 Anchored pair completion, both directions. Three generators with the same anchor r(a):
   separate r(a)u(b), conditional r(a)q(b|a), uniform r(a)/k. Error: TV and squared distance to the evaluation half.
   Summaries: median TV of each; share of directions where conditional beats separate, and beats uniform, in
   squared distance; share of pairs whose conditional TV exceeds the 95th percentile of the oracle floor.
   Oracle floor: TV obtained by the true conditional table (full cohort) with an independently resampled anchor
   and evaluation sample of the same sizes (respondent bootstrap, 200 draws).

E3 Association (binary pairs). Model log odds ratio from q(b|a) and from q(a|b); human log odds ratio on the full
   cohort with a 95% respondent-bootstrap interval. Summaries: median absolute error; share inside the human
   interval; share with the human sign; through-origin slope of model on human log odds ratios (1 = neither
   amplified nor attenuated on average).
   Associations between randomly drawn items are often weak: among the 79 sampled pairs the median human
   |log odds ratio| is 0.38 and 53% have a 95% interval that excludes zero (computed from human data only, before
   any model request). The share with the human sign, the share inside the human interval, the absolute error and
   the ratio of model to human log odds ratio are therefore also reported for the pairs with a detectable human
   association, and sign agreement is interpreted on that subset.

E4 Coherence, computed from model outputs alone.
   Two-order TV: distance between u(a)q(b|a) and u(b)q(a|b).
   Total-probability gap: |u(b) - sum_a u(a)q(b|a)|, and the symmetric quantity.
   Range violation: u(b) lies outside the range of q(b|a) over a (impossible for any anchor distribution).
   Direction gap: |log OR from q(b|a) - log OR from q(a|b)|.
   Model-only joint error: TV between u(a)q(b|a) and the human joint table (no human input at all).
   Summaries: medians; share of pairs whose two-order TV exceeds 5% in each single response as well as in the mean.

E5 Triples. Joint tables built from model outputs alone in all six orders: maximum and mean pairwise TV.
   With a human anchor on the first item: TV between the two orders that share the anchor; sequential completion
   r(i)q(j|i)q(k|i,j) versus separate completion r(i)q(j|i)q(k|i) versus uniform, against the evaluation half;
   share of the six orders in which sequential beats separate in squared distance. Total-probability gap
   |q(k|i) - sum_j q(j|i)q(k|i,j)|. Oracle floor as in E2.

E6 Linked-respondent equivalent. The number n of independent linked respondents (drawn from the weighted
   reference half; conditional table smoothed by 0.5 per cell; same anchor) at which the mean TV equals the
   model's conditional TV. It is the sample size at which sampling error matches the model's error. It depends on
   the metric and is reported for TV; more calls to the model do not change it.

E7 Recalibration (binary pairs). Two parameters fitted on the reference half by squared distance:
   logit q'(b|a) = c + delta + lambda (logit q(b|a) - c), with c the anchor-weighted mean logit, lambda >= 0.
   lambda multiplies the conditional log odds ratio (lambda < 1: association too strong). Summaries: median
   lambda, share below 1, TV after recalibration on the evaluation half. This uses linked reference labels that
   the unrecalibrated generators do not receive.

All summaries are reported for every model, for all units, and separately for the five never-used waves.

Substudies. Prompt variants: for each requested probability, the range across the five wordings and the range
across three identical requests; named-minus-masked differences in E1, model-only joint error and two-order TV
(a lower error with the survey named is evidence that explicit identification helps; it does not identify memory).
Repeats: standard deviation over 20 responses and |mean of 3 - mean of 20|.

## 6. Uncertainty

Three sources are reported separately and never merged into one interval.
Respondents: bootstrap of respondents within a unit (human intervals, oracle floor), survey weights retained,
independent-person resampling; the complex survey design is not available in the public files.
Model output: repeated identical requests (hosted models).
Tasks: bootstrap over units (2,000 draws) for every cross-unit summary; units in the same wave share respondents,
so results are also shown by wave stratum.
Sensitivity analyses: the main medians and shares of E1, E2, E3 and E5 are recomputed with equal respondent weights,
with 20 alternative reference/evaluation splits (minimum and maximum reported), and with model outputs rounded to
two decimals (Section 5).

## 7. Expectations stated in advance

From Study 1 we expect, for Jev: (a) a non-trivial share of margins off by more than 10 points; (b) conditional
completion better than separate completion in most pair directions; (c) most model log odds ratios outside the
human interval, with no reliable direction of error; (d) two-order TV above 5% in a substantial share of pairs and
order TV above 5% in most triples; (e) a median linked-respondent equivalent below 300; (f) recalibration
parameters that differ widely between units. Each statement can fail; all results are reported whichever way
they fall.

## 8. Not part of the confirmatory analysis

Development follow-up: 40 requests on the Study 1 cases (anchor margins u(a) and reverse conditionals) built from
the original named request templates. They test whether the gaps found offline reflect incoherence or a different
implied anchor share. They reuse Study 1 material and are exploratory.
Anything not listed in Section 5 is exploratory and will be labelled so.

## 9. Budget and stopping

One pass over the frozen schedule per model. At most two retries after a transport error, HTTP 429 or 5xx; a hard
cap of 105% of the planned calls; any other error stops the run. No unit, variant or model is added after
results are seen. Deviations are recorded in this file with date and reason.
