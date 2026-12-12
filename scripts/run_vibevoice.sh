#!/usr/bin/env bash
# VibeVoice-ASR (microsoft/VibeVoice-ASR-HF, native transformers) end-to-end run on the 6 recordings
# (separate venv envs/vibevoice/venv). Whole recording in one pass, greedy decoding.
# Setup (once):
#   ~/.local/bin/uv venv --python 3.11 envs/vibevoice/venv
#   ~/.local/bin/uv pip install --python envs/vibevoice/venv/bin/python --index-url https://pypi.org/simple \
#     --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
#     torch==2.9.1 torchaudio==2.9.1 "transformers>=5.3.0" accelerate soundfile librosa huggingface_hub
#   envs/vibevoice/venv/bin/python -c "from huggingface_hub import snapshot_download; \
#     snapshot_download('microsoft/VibeVoice-ASR-HF', revision='f22241c2062b3b25272bf117397e03d73381037a')"
# Smoke test (60 s excerpt, writes results/vibevoice_asr__e2e_smoke/ only):
#   envs/vibevoice/venv/bin/python -m mtasr.e2e.vibevoice_asr 20260909-1_D1 --run-name vibevoice_asr__e2e --excerpt 0 60
# Full run:  bash scripts/run_vibevoice.sh            (extra args are passed through, e.g. --hotwords "...")
# Needs ~18 GB for weights+excerpt, ~21 GB expected for a 26 min recording (KV cache for ~45k tokens).
set -euo pipefail
cd "$(dirname "$0")/.."
MIN_FREE_MIB=${MIN_FREE_MIB:-24000}
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE" -lt "$MIN_FREE_MIB" ]; then
  echo "only ${FREE} MiB GPU memory free (< ${MIN_FREE_MIB}); refusing to start (override MIN_FREE_MIB=...)" >&2
  exit 1
fi
RUN=${RUN:-vibevoice_asr__e2e}
SYSTEM=${SYSTEM:-vibevoice_asr}
FILES=${FILES:-"20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"}
mkdir -p logs
envs/vibevoice/venv/bin/python -m mtasr.e2e.vibevoice_asr $FILES --run-name "$RUN" --system-name "$SYSTEM" "$@" 2>&1 \
  | grep --line-buffered -v -E "HTTP Request|Loading weights|friendly reminder|seem to have been set" | tee logs/${RUN}.log
# score this run only (main venv); summary goes inside the run dir
.venv/bin/python -m mtasr.cli eval "results/$RUN" --out "results/$RUN" --summary-name summary
