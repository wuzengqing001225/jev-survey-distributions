# Changes to this folder after the Study 3 freeze

Design files (`design/`, `items_w203.json`) are unchanged; `x_run.py s3 run` verifies that.

- 2026-12-06, `x_run.py`, backend `openai_verbal` (post hoc source `gpt-verbal` only): the reply parser now accepts percent signs,
  quoted numbers and keys written as "(A)"; an unusable reply is saved to `last_invalid_response.json` and reported with its
  finish reason; the token limit is doubled after a reply cut off by the limit. Reason: one request returned a reply the first
  parser could not read and the error message did not show it. Requests, prompts and the pre-specified models are unaffected.
- 2026-12-06, `x_run.py` (`openai_verbal`), `s3_analyze.py`, new `x_analyze.py`: gpt-6.2-sol answered some Wave 203 requests with
  a JSON object of nulls on each of four tries. Such a request is now stored as an abstention (NaN, with the raw reply) and the run
  continues. An abstention is never imputed: the item or pair is left out of the readouts and the number of abstentions is reported.
  `x_run.py status` reports abstentions and the median difference between repeated responses. The pre-specified models are unaffected.
- 2026-12-06, `models_extra.json`: `gpt-verbal` switched from one to three responses per request. The rule was stated before the
  data were seen: three responses if repeated requests differ by a median of more than 1 point. Observed: 3 points on Wave 203
  (28 repeated requests), 1 point on Study 2 (30 repeated requests; at the threshold, raised as well for comparability with Jev).
- 2026-12-06, post hoc source `jev-1.13`, Study 2 requests: two runner processes were started on the same store by mistake. They
  fetched 448 request/repeat pairs twice (the later response replaced the earlier one; both are valid responses to the same
  request), so the cap of 105% of the planned calls was reached with 33 of 8,226 responses missing. `x_run.py` gained
  `--attempt-margin` (refused for pre-specified models) and the remaining 33 were collected with a margin of 1.07.
- 2026-12-06, `x_run.py`: backend `anthropic_verbal` and source `claude-verbal` added (Reviewer 5 names Claude). Same prompt, parser and
  abstention rule as `openai_verbal`. A reply in words only, with no number, now also counts as a decline (both verbal backends).
- 2026-12-06, `x_run.py`: backend `mlx_logprob` and source `llama-logprob` added (Reviewer 1 names an open-weight LLM read through
  token probabilities). It uses the completion prompt already defined in the frozen `s2_run.py` and the whole vocabulary.
- 2026-12-07, note on `claude-verbal`: the configuration text stored with each response says "no extended thinking". Precisely: the
  requests did not ask for reasoning, and the service returned a reasoning block (empty text with a signature) in 565 of 8,226
  Study 2 responses and 122 of 384 Study 3 responses. The stored responses are unchanged.
- 2026-12-07, `revision_study2_report/`: text of the generated sections revised (release and cutoff dates of the added models,
  comparison within multi-category questions, joint TV at known margins added to the table of added sources). No stored response
  and no pre-specified readout changed.
