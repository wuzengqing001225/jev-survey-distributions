# Revision results, written as they would enter the manuscript

Nothing here changes the frozen studies in `../revision_study2` and `../revision_study3_postrelease`.

- `make_section.py` -> `study2_section.tex`: the random-sample study (design, pre-specified results, expectations, follow-up
  on the selected cases, further checks, scope).
- `make_addenda.py` -> `revision_addenda.tex`: references and baselines asked for in review, general-purpose models,
  questions fielded after release (Study 3), the preceding Jev version, the table of unchanged conclusions, the Finance1
  reconciliation, and the list of additions after the designs were fixed.
- `revision_results_preview.tex`: both parts in a plain two-column layout (not the journal class); build with pdflatex.
- Every number in the two .tex files is generated from stored results; `make_section.py` stops if a frozen file changed.
- Post hoc computations: `posthoc.py`, `posthoc_r1.py`, `posthoc_margins.py` (pass a model name to add a post-freeze source).

To refresh after a new source finishes (for example claude-verbal on Study 2):
    python3 ../revision_study3_postrelease/x_analyze.py claude-verbal
    python3 posthoc_margins.py claude-verbal && python3 posthoc_r1.py claude-verbal
    python3 make_section.py && python3 make_addenda.py && pdflatex revision_results_preview && pdflatex revision_results_preview

Added on 8 December 2026: `cluster_ci.py` (intervals that resample tasks, leave-one-wave-out ranges; `cluster_ci.json`) and
`study1_absolute.py` (absolute losses of the 13 selected comparisons; `study1_absolute.json`). Both generators read these files.
