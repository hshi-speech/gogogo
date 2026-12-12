#!/usr/bin/env bash
# Path B: MOSS-Transcribe-Diarize end-to-end run on the 6 recordings (separate venv envs/moss/venv).
# Setup (once):
#   ~/.local/bin/uv venv --python 3.11 envs/moss/venv
#   git clone https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git envs/moss/src
#   ~/.local/bin/uv pip install --python envs/moss/venv/bin/python --index-url https://pypi.org/simple \
#     --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
#     torch==2.9.1 torchaudio==2.9.1 -e envs/moss/src
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-moss_transcribe_diarize__e2e}
FILES=${FILES:-"20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"}
envs/moss/venv/bin/python -m mtasr.e2e.moss_transcribe $FILES --run-name "$RUN" "$@" 2>&1 \
  | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self" | tee logs/${RUN}.log
# score this run only (main venv); summary goes inside the run dir
.venv/bin/python -m mtasr.cli eval "results/$RUN" --out "results/$RUN" --summary-name summary
