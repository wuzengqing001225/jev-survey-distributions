# Study 2 code (revision experiments)

Standard library + NumPy. Nothing here calls a model except `s2_run.py`.

    python3 s2_test.py                     # offline end-to-end test in a temporary sandbox (synthetic data, mock server)
    python3 s2_exclusions.py               # items used earlier in this project -> design/excluded_items.json
    python3 s2_frame.py                    # sampling frame and seeded sample -> design/frame.json, design/sample.json
    python3 s2_requests.py                 # all requests and the call schedule (needs verified field periods)
    #  ... fill models.json, commit PROTOCOL.md + design/ publicly ...
    python3 s2_freeze.py --commit=<hash>   # lock the design
    python3 s2_run.py probe jev            # four harmless requests: key, response format, precision, repeat agreement
    python3 s2_run.py run jev --condition dev_followup   # live check on the old development cases (120 calls)
    python3 s2_run.py run jev              # everything else; rerunning resumes from the cache
    python3 s2_analyze.py jev

Before freezing:
1. Field periods in design/field_periods.json were checked against the Pew field dates on 2026-12-05.
2. Start the two open models (MODELS_SETUP.md), run `probe` on each, and replace every FILL_IN in models.json with
   the commit printed on this machine. The adapter settings were written from the public documentation of the
   models and have not been run against a live server.
3. Commit PROTOCOL.md, the s2_*.py files and design/ to the public repository.

The API key is read from the TYPESAFE_API_KEY environment variable or from the file named in models.json.
It is sent only in the Authorization header and is never printed, logged or stored.
