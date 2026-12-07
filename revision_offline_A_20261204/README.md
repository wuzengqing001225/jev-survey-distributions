# Offline analyses of the 13 selected comparisons (4 December 2026)

No model is called. Inputs are the public survey CSVs and the Jev responses stored in `../evidence/`.
Everything here is a post hoc analysis of data that had already been used, and is labelled as such where it is reported.
`README_zh.md` holds the authors' working notes in Chinese, including two corrections made on the same day.

Run in this folder (survey files: see `../REVISION_README.md`):

    python3 a0_verify.py          # the 13 primary gains agree with the manuscript to four decimals
    python3 a1_a4_splits.py       # difference between two random halves of the respondents; 2,000 random reference/evaluation splits
    python3 a1b_floor_check.py    # error of a generator that knows the true conditional table (the lower limit set by sampling)
    python3 a2_baselines.py       # equal-probability completion; n linked respondents and the equivalent sample size
    python3 a3_recalibration.py   # one-parameter recalibration fitted on the reference half
    python3 a5_a6_existing.py     # total-probability check, same quantity requested in two ways, equal weights, absolute loss, full tables, Brier decomposition
    python3 a5b_weights.py        # weighted and unweighted human targets
    python3 a5c_implied_anchor.py # first-question share implied by the model's own conditional answers

Results are written to `results/*.json`.

Conventions
- W92 has no reference/evaluation split in the manuscript; `a2` and `a3` use one fixed split for it (seed 929292).
- Linked-respondent reference: n respondents drawn with replacement from the weighted reference half; conditional table
  with Jeffreys smoothing (0.5 per cell), multiplied by the same first-question shares that the model completion uses.
- The recalibration is fitted to the comparison's primary score on the reference half and scored on the evaluation half.
  It uses linked answers that the original completion did not have.
- Odds ratios: AB for pairs; AB pooled over gender for W29; BC pooled over A for the triples.

Two statements from the first pass were corrected and should be read as follows
- The half-to-half difference is the error of a reference built from all linked respondents, not the lower limit for a
  perfect generator. That limit (`a1b_floor_check.json`) is smaller by a factor of about 1.2 to 1.3. Of the four anchored
  pairs, only W41 political division is within it.
- The total-probability check for the pairs and for W29 used the human first-question share, because the model's own
  share had not been requested. The only weight-free result is W54 retirement accounts, where the direct prediction lies
  outside the range of the two conditional predictions. The model's own shares were later requested in Study 2
  (`dev_followup` in `../revision_study2/results/jev/summary.json`).
