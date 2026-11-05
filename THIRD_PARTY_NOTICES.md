# Third-party data and materials

## Pew Research Center / OpinionQA

The analyses use American Trends Panel releases distributed through OpinionQA:

- Dataset paper: https://proceedings.mlr.press/v202/santurkar23a.html
- Author repository and data access instructions: https://github.com/tatsu-lab/opinions_qa
- Pew terms: https://www.pewresearch.org/about/terms-and-conditions/
- Upstream licensing clarification: https://github.com/tatsu-lab/opinions_qa/issues/2

Copyright in survey materials remains with Pew Research Center and other
applicable rights holders. The upstream authors distinguish the survey data's
Pew terms from the Apache licensing of their own processing materials. In
particular, the general Pew dataset clause explicitly excludes ATP datasets,
which have their own applicable terms. Do not treat the entire survey release
as MIT-licensed or infer redistribution rights from public download access.

Original respondent CSVs, respondent identifiers, individual response vectors,
and questionnaire PDFs are not included. Obtain the five required CSVs from
the original providers under their applicable access and reuse terms. Each
file's required checksum and source page are in evidence/data_sources.json.
Do not commit the downloaded CSVs to this repository.

Bundled human summary statistics are derived research outputs, not original
respondent records. Applicable source-data terms continue to apply; the code
license grants no additional rights over source or survey-derived materials.

The cached hypothetical requests and small item catalogs retain only wording
and answer options for the studied items. These are limited research excerpts,
not a replacement distribution of the survey corpus. Their original rights
and applicable terms remain in force; the MIT license does not cover these
third-party excerpts. Attribution and source links are retained here and in
the data provenance. No Pew endorsement is implied. Pew Research Center bears
no responsibility for the analyses or interpretations presented here.

## Jev observations

The package includes option probabilities collected for this study and the
hypothetical group requests that elicited them. It contains no model weights,
API client, API credential, account configuration, or live inference command.
Jev and TypeSafe remain the names of their respective products and owners.

## Project code

The reproduction and visualization code was written for this study. Its MIT
license applies to the project code and original documentation, not to external
survey materials or dependencies. NumPy and Matplotlib retain their own
licenses and are installed separately.
