# Revision materials (December 2026)

This file describes what was added to the repository for the revised manuscript. The files described in `README.md`
(the 13 selected comparisons, called Study 1 below) are unchanged in content and still reproduce with `reproduce.py`.

## What was added

| folder | content | calls a model? |
|---|---|---|
| `revision_study2/` | Study 2: a random sample of 145 tasks (326 questions, 15 ATP waves) drawn by a seeded program. Protocol, design, request text and analysis code were committed here before the first Study 2 request (commit `d3570a5`, freeze record `4a27100`). | only `s2_run.py` |
| `revision_study3_postrelease/` | Study 3: 29 questions from ATP Wave 203 (fielded 9-15 November 2026), committed before the first request (commit `78ac3de`, freeze record `dd1125e`). Also the runner and analysis wrapper for probability sources added later (`x_run.py`, `x_analyze.py`), and `CHANGES_AFTER_FREEZE.md`. | only `x_run.py` |
| `revision_offline_A_20261204/` | Post hoc analyses of the 13 selected comparisons (split-half difference, references, recalibration, coherence checks). | no |
| `revision_study2_report/` | Post hoc analyses of Study 2 and the programs that write every number of the revised text and tables from stored results. | no |
| `revision_responses/` | Every stored model response of Studies 2 and 3 as gzip JSON-lines (request, raw response, probabilities, recorded model version, time), the run records, and `MANIFEST.json` with counts and sha256. | no |

The design folders and the frozen code are byte-identical to the commits named above; `design/FROZEN.json` in each study
lists the hashes, and the runners refuse to request model output if a design file differs. Everything decided after a
freeze is listed in `revision_study3_postrelease/CHANGES_AFTER_FREEZE.md` and is labelled post hoc where it is reported.

## Probability sources

| name | model and version | how the probabilities are obtained | fixed before the results? | responses per request |
|---|---|---|---|---|
| `jev` | jev-1.14.0, hosted | option probabilities returned by the Choice interface | yes | 3 |
| `kev-27b` | jaredpalmer/kev-27b v1.0 (commit af0e6d55), run locally | same interface | yes | 1 (deterministic), second response for 30 requests |
| `openjev-27b` | openjev/openjev-MLX (commit ddbabafe), run locally | same interface | yes | 1 (deterministic), second response for 30 requests |
| `jev-1.13` | jev-1.13.0, hosted | same interface | no, added afterwards | 3 |
| `gpt-verbal` | gpt-6.2-sol, hosted | the model states a percentage for each option (reasoning effort low) | no, added afterwards | 3 |
| `claude-verbal` | claude-sonnet-5-5, hosted | the model states a percentage for each option (reasoning not requested; the service returned a reasoning block in 7% of Study 2 and 32% of Study 3 responses) | no, added afterwards | 3 |
| `llama-logprob` | Meta-Llama-3.1-8B-Instruct, 4-bit MLX build (commit 241a666d), run locally | next-token probabilities of the option letters | no, added afterwards | 1 (deterministic) |
| `qwen-logprob` | Qwen3.8-27B, 8-bit MLX build (commit 1159008f), the base model of Kev-27B and OpenJev, run locally | next-token probabilities of the option letters | no, added afterwards | 1 (deterministic) |

Exact settings are in `revision_study2/models.json` and `revision_study3_postrelease/models_extra.json`; the version
string and settings recorded with each response are in `revision_responses/`. `run_records/study2/gpt/probe.json` is a
four-request example of first-token probabilities from gpt-6-sol; no study was run with it. Responses were collected on
5 and 6 December 2026 (UTC); those of `qwen-logprob` on 8 December. Requests that a model declined are stored as NaN (Python's `json` reads this) and are
never imputed.

## Reproducing the reported numbers without calling a model

Python 3.12 with NumPy. The survey files are not distributed here (see "Survey data").

```bash
export OPINIONQA_HUMAN_RESP=/path/to/human_resp        # or place the folder at data/human_resp (ignored by git)
python3 revision_study2_report/check_data.py           # the 15 files are the ones the design was drawn from
python3 revision_study3_postrelease/import_responses.py   # rebuild the response stores from revision_responses/

cd revision_offline_A_20261204
for s in a0_verify a1_a4_splits a1b_floor_check a2_baselines a3_recalibration a5_a6_existing a5b_weights a5c_implied_anchor; do python3 $s.py; done

cd ../revision_study3_postrelease
for m in jev kev-27b openjev-27b jev-1.13 gpt-verbal claude-verbal llama-logprob qwen-logprob; do python3 x_analyze.py $m; done
python3 s3_analyze.py jev kev-27b openjev-27b jev-1.13 gpt-verbal claude-verbal llama-logprob qwen-logprob

cd ../revision_study2_report
python3 posthoc.py
python3 posthoc_r1.py;      for m in jev-1.13 gpt-verbal claude-verbal llama-logprob qwen-logprob; do python3 posthoc_r1.py $m; done
python3 posthoc_margins.py; for m in jev-1.13 gpt-verbal claude-verbal llama-logprob qwen-logprob; do python3 posthoc_margins.py $m; done
python3 cluster_ci.py jev kev-27b openjev-27b jev-1.13 gpt-verbal claude-verbal llama-logprob qwen-logprob   # intervals that resample tasks; a few minutes
python3 study1_absolute.py
python3 make_section.py && python3 make_addenda.py && python3 make_contingency.py
```

The order matters: the Study 2 analysis reads one file written by the offline analyses. `x_analyze.py <name>` runs the
frozen `s2_analyze.py` unchanged; it only lets the location of the survey files be set and removes declined requests.
(Called directly, the frozen code expects the survey files at `../../Data/opinionqa/human_resp` relative to
`revision_study2/`, which is the authors' layout.) The committed `results/` folders and `.tex`/`.csv` files are the
authors' outputs. Running the commands above in a fresh copy of this repository (7 December 2026, on macOS and on
Linux) reproduced every generated `.tex` and `.csv` file byte for byte. Result files written on the other system
differ only in the last digits of some floating-point values; `revision_study2_report/compare_results.py` reports the
largest difference after a rerun.

`python3 revision_study2/s2_test.py` runs the whole Study 2 chain on synthetic data with a mock server and needs
neither survey files nor a key.

## Collecting the responses again

`python3 revision_study3_postrelease/x_run.py s2|s3 probe|run|status <name>`. A key is read from the environment
variable or the file named in the model configuration and is sent only in the request header; it is never printed or
stored. Hosted models may change or be withdrawn; the two hosted Jev versions are addressed by a version string and we
cannot verify from outside that the weights behind a string are unchanged. Setup of the two local decision models is in
`revision_study2/MODELS_SETUP.md`.

## Survey data

- Studies 1 and 2: American Trends Panel waves 26, 27, 29, 32, 34, 36, 41, 42, 43, 45, 49, 50, 54, 82 and 92 in the
  OpinionQA release (`human_resp/American_Trends_Panel_W<wave>/{info.csv,metadata.csv,responses.csv}`); access
  instructions at https://github.com/tatsu-lab/opinions_qa . The sha256 of each `responses.csv` used is recorded in
  `revision_study2/design/frame.json`. The original datasets are published by Pew Research Center
  (https://www.pewresearch.org/american-trends-panel-datasets/, one page per wave); the OpinionQA files are a processed
  export of them, so files rebuilt from the Pew originals need not be byte-identical.
- Study 3: the published topline of ATP Wave 203 (Pew Research Center, 19 November 2026). Question wording, published
  percentages and the sha256 of the PDF are in `revision_study3_postrelease/items_w203.json`. Respondent-level data for
  this wave were not public when the study was run.

No respondent-level record is included in this repository. The stored requests contain the wording and answer options
of the sampled questions, and the result files contain weighted answer shares computed from the survey files; rights in
the survey materials remain with their holders (see `THIRD_PARTY_NOTICES.md`). Model outputs are included as collected.

## Scope of what is pre-specified

Pre-specified: the Study 2 sample, requests, estimands E1-E7 and the three models `jev`, `kev-27b`, `openjev-27b`; the
Study 3 questions, pairs, requests and readouts. Not pre-specified: the five sources added afterwards, the intervals that resample tasks (`cluster_ci.py`; the frozen code
resampled directions, items and orders one by one), the analyses in
`revision_offline_A_20261204/` and `revision_study2_report/posthoc*.py`, and the changes listed in
`CHANGES_AFTER_FREEZE.md`. The protocols were committed to this public repository before the first request
of each study.
