# Jev survey distributions

Reproduction code for **Can Model Answer Probabilities Represent Survey Populations? Conditional Prediction and Joint Validity in Jev Survey Simulation**.

The package examines population answer shares, prediction given recorded
answers, and joint completion using generated answers. It reconstructs the
reported fixed-case estimates from cached Jev Choice responses and separately
obtained human survey CSVs. It makes no model API calls and requires no key.

## Quick start without human target labels

Use Python 3.12. Install the numerical dependency and verify the release files:

```bash
python -m pip install -r requirements.txt
python verify_release.py
python order_compatibility.py --output results
```

The last command reconstructs the Race and Finance2 order discrepancies using
bundled model responses and the supplied A marginal. It needs no linked human
B/C labels. It does not certify accuracy or identify the worse completion path.
The within-A discrepancy uses model outputs alone; the population-weighted
quantity additionally uses the supplied human A marginal.

## Full reproduction

Obtain the original OpinionQA human response files under the provider's terms.
The upstream access instructions are at
https://github.com/tatsu-lab/opinions_qa . The original datasets are published by
Pew Research Center (https://www.pewresearch.org/american-trends-panel-datasets/);
the page of each wave used here is listed in evidence/data_sources.json.
The five directories must have this
structure under a folder that you supply:

```text
human_resp/
  American_Trends_Panel_W29/responses.csv
  American_Trends_Panel_W41/responses.csv
  American_Trends_Panel_W43/responses.csv
  American_Trends_Panel_W54/responses.csv
  American_Trends_Panel_W92/responses.csv
```

Place downloads outside the tracked release or in the ignored data/ folder.
File hashes in evidence/data_sources.json are checked before analysis. They
are essential because the frozen reference/evaluation assignment depends on
the original row order. A re-exported or updated file is not silently accepted.

```bash
python reproduce.py --data-dir /path/to/human_resp --output results
```

For the three manuscript figures:

```bash
python -m pip install -r requirements-figures.txt
python reproduce.py --data-dir /path/to/human_resp --output results --figures
```

The full command reconstructs the primary Brier points and original bootstrap
intervals, all 26 frequency coordinates and simultaneous bands, pair joint
errors, all 13 association readouts and 10 human strata, classical bounds, and
the order/source controls. It compares the retained numerical results with
bundled reference results. Replaying bootstrap draws adds no observations.
Output JSON/CSV files and optional figures are written only to the chosen
output directory. Completion is reported in reproduction_status.json.

## Files

- reproduce.py: unified entry point and reference-result checks.
- reproduce_primary.py and reproduce_frequency.py: main scores and shares.
- reproduce_validation.py: historical-context and Race comparisons.
- distribution_diagnostics.py, information_bounds.py, association_intervals.py:
  distribution, identification and descriptive association results.
- reproduce_sensitivity.py and reproduce_additional_controls.py: the two
  fixed sensitivity batches. The two *_core.py files contain shared algebra.
- matched_mean_pairs.py: post hoc joint prediction with both modeled margins fixed.
- order_compatibility.py: order discrepancy without linked target labels.
- verify_release.py and manifest.json: release integrity and file checks.
- evidence/: only the model observations, minimal design inputs, aggregate
  reference results and external-data provenance used by these entries.

The stable input-block identifiers are 40=W92 pairs, 49=W54 pairs, 50=W41 pairs,
55=W29 gender opinions, 64=Finance1, 65=Finance2, and66=Race. They identify analysis
blocks, not respondents or independent task draws.

## Interpretation

The survey tasks were selected rather than randomly sampled. Respondent
intervals retain survey weights under independent-person resampling and hold
the collected model probabilities fixed. They do not include the full survey
design or future service variation. Collected-output spans are descriptive
sensitivity ranges. Odds-ratio and identification-bound diagnostics are post
hoc. Local pre-call plans are not external preregistration. The reported
results concern the pinned jev-1.14.0 Choice interface and these binary cases.

## Licensing and privacy

Project code is MIT-licensed. External survey data are not included and are not
covered by MIT. Limited survey wording in the cached requests retains the
original holders' rights. Read THIRD_PARTY_NOTICES.md before obtaining or
reusing data. No credential, account file, local respondent list, raw microdata,
private path, internal research log, or manuscript draft is part of this release.

## Revision materials

The studies added for the revised manuscript are described in REVISION_README.md.
