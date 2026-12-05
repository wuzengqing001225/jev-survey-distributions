# Serving the two open decision models on this Mac (Apple Silicon, 128 GB)

Status of this file: the commands below were assembled on 2026-12-05 from the public pages listed under each
model. They have NOT been run by the author of this file. Where a line here differs from the model's own page,
the model's page is right. Both servers execute third-party code and download large files; read the pages first.
Both bind to 127.0.0.1 by default. Run one model at a time (Kev-27B needs roughly 65 GB of memory in bf16
according to its card, OpenJev 8-bit roughly 28 GB).

Keep the models outside the paper repository, for example in `~/models`.

## 1. OpenJev 27B, 8-bit MLX build  (models.json entry: `openjev-27b`, port 3000)

Source pages: https://huggingface.co/openjev/openjev-MLX and https://huggingface.co/openjev/openjev/blob/main/serve/SERVE.md
Download size: about 28.6 GB. Weights licence: CC BY-NC 4.0 (research use, attribution).

    mkdir -p ~/models/openjev && cd ~/models/openjev
    uv venv mlx --python 3.12
    uv pip install --python mlx/bin/python "mlx==0.32.2" "mlx-lm==0.31.3" "transformers==5.17.0" "openai==3.16.2" "huggingface-hub==1.32.0"
    mlx/bin/hf download openjev/openjev-MLX --revision ddbabafe9fbf296d767a91ad99717752530a3927 --local-dir openjev-MLX
    mlx/bin/hf download openjev/openjev helper/shim.py helper/shim_mlx.py --revision 1c341f65bfe5d50fdb935c71e9739c9e0938d6c4 --local-dir openjev-api

Start the server (one line; the variables must be on the same line as the command):

    TOKENIZER=openjev-MLX SHIM_MODEL=openjev-MLX READOUT_T=0.85 READOUT_NOUL_T=1.829074 READOUT_NOUL_BIAS=0 READOUT_TARGETED=1 READOUT_INSTR_STYLE=pyrepr SHIM_STAGGER=1 mlx/bin/python openjev-api/helper/shim_mlx.py --helper openjev-api/helper/shim.py --model openjev-MLX --port 3000

In a second terminal, from `work/revision_study2`:

    python3 s2_run.py probe openjev-27b

Nothing needs to be filled in for this entry: both commits are already pinned in models.json.

## 2. Kev-27B  (models.json entry: `kev-27b`, port 8008)

Source pages: https://github.com/jaredpalmer/kev and https://huggingface.co/jaredpalmer/kev-27b
Download size: about 51 GB (card: "51.3 GB checkpoint"). Licence: Apache-2.0. Needs Python 3.12 or 3.13 and `uv`.
The authors state that a 96-128 GB Mac is expected to work but has not been measured.

    cd ~/models
    git clone https://github.com/jaredpalmer/kev.git && cd kev
    git rev-parse HEAD                       # -> "git commit FILL_IN" in the runtime field of kev-27b
    uv sync --extra serve
    uv run --extra serve python -m kev.serve --run jaredpalmer/kev-27b@v1.0 --port 8008

The `@v1.0` form follows the `@v1-lora` example on the model card; the README says every Kev repository has a
`v1.0` tag. If the server rejects it, start without `@v1.0` and note that in models.json.

Resolved commit of the weights, if the server uses the default Hugging Face cache (not stated on the pages):

    ls ~/.cache/huggingface/hub/models--jaredpalmer--kev-27b/snapshots/     # -> "resolved commit FILL_IN"

Then:

    python3 s2_run.py probe kev-27b

If the model cannot be loaded or the probe fails, the protocol's substitution rule applies: stop the server and
start Kev-9B on the same port, then fill in and probe the `kev-9b` entry.

    uv run --extra serve python -m kev.serve --run jaredpalmer/kev-9b@v1.0 --port 8008
    ls ~/.cache/huggingface/hub/models--jaredpalmer--kev-9b/snapshots/
    python3 s2_run.py probe kev-9b

## 3. What to check in the probe output

- `probe ok: {'Heads': ..., 'Tails': ...}`: the response format is understood.
- `values as returned`: the number of decimals the interface returns. OpenJev documents 4 decimals. The Kev
  README example shows 2 decimals; whether that is the real output or only the README's display is not stated.
  Two decimals would limit every log-odds readout and must be reported.
- `same request sent 3 times: max abs difference`: should be 0 for a deterministic forward pass.
- `request with one known answer and four options`: the known answer is "Red", so nearly all probability should
  be on Hearts and Diamonds. If it is spread over four suits, the model is not reading `known_answers` in the
  format it is sent, and the adapter needs to change before the freeze.
- `server self-report`: saved to `runs/<model>/probe.json`.

## 4. Order of work

    python3 s2_run.py probe jev
    python3 s2_run.py probe openjev-27b
    python3 s2_run.py probe kev-27b
    # replace every FILL_IN in models.json for the models that will be run; commit; then
    python3 s2_freeze.py --commit=<public commit>
    python3 s2_run.py run jev --condition dev_followup
    python3 s2_run.py run jev
    python3 s2_run.py run openjev-27b        # 2,364 requests, one response each
    python3 s2_run.py run kev-27b
    python3 s2_run.py status openjev-27b     # repeat_check: determinism rule of PROTOCOL.md Section 4
    python3 s2_analyze.py jev                # likewise for the other two
