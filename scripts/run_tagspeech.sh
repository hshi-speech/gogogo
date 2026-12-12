#!/usr/bin/env bash
# AudenAI/TagSpeech-Alimeeting end-to-end run on the 6 recordings (separate venv envs/tagspeech/venv).
# Stage A (tagspeech venv, GPU ~15.5-16.5 GB): ~30 s chunks, batched greedy decoding -> results/<run>/<rec>/raw_output.json
# Stage B (main venv, ~1 GB GPU): cross-chunk speaker linking (ERes2NetV2) -> hyps/<system>/<rec>.jsonl
# Setup (once):
#   git clone https://github.com/AudenAI/Auden.git envs/tagspeech/src && git -C envs/tagspeech/src checkout 2f78687c446a946ff09e2ffd4335125b82baec32
#   ~/.local/bin/uv venv --python 3.11 envs/tagspeech/venv
#   ~/.local/bin/uv pip install --python envs/tagspeech/venv/bin/python --index-url https://pypi.org/simple \
#     --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
#     torch==2.9.1 torchaudio==2.9.1 transformers==4.57.1 accelerate soundfile soxr "numpy<2" huggingface_hub sentencepiece
#   ~/.local/bin/uv pip install --python envs/tagspeech/venv/bin/python --index-url https://pypi.org/simple -e ./envs/tagspeech/src
#     (editable: the non-editable wheel misses auden/models/zipformer/{modules,utils}, which lack __init__.py; k2 is
#      replaced by a pure-torch shim inside mtasr/e2e/tagspeech_asr.py)
#   envs/tagspeech/venv/bin/python -I -c "from huggingface_hub import snapshot_download; \
#     snapshot_download('AudenAI/TagSpeech-Alimeeting', revision='aec75b40a0d74a6258fc103524b28dc785bd096c')"
# Excerpt test (writes results/<run>_smoke/ only):
#   envs/tagspeech/venv/bin/python -m mtasr.e2e.tagspeech_asr 20260915-6_R1 --run-name tagspeech_asr__e2e --excerpt-s 300 300
#   .venv/bin/python -m mtasr.e2e.tagspeech_link results/tagspeech_asr__e2e_smoke/20260915-6_R1_300_300s.json
#   .venv/bin/python scripts/score_tagspeech_excerpt.py results/tagspeech_asr__e2e_smoke/*.linked.json
set -euo pipefail
cd "$(dirname "$0")/.."
MIN_FREE_MIB=${MIN_FREE_MIB:-18432}
WAIT=${WAIT:-1}
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge "$MIN_FREE_MIB" ] && break
  if [ "$WAIT" != "1" ]; then
    echo "only ${FREE} MiB GPU memory free (< ${MIN_FREE_MIB}); refusing to start" >&2; exit 1
  fi
  echo "$(date +%T) only ${FREE} MiB free (< ${MIN_FREE_MIB}); waiting 60 s" >&2
  sleep 60
done
RUN=${RUN:-tagspeech_asr__e2e}
SYSTEM=${SYSTEM:-tagspeech_asr}
FILES=${FILES:-"20260915-6_R1 20260915-6_D1 20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1"}
mkdir -p logs
envs/tagspeech/venv/bin/python -m mtasr.e2e.tagspeech_asr $FILES --run-name "$RUN" --system-name "$SYSTEM" "$@" 2>&1 \
  | grep --line-buffered -v -E "Warning|warnings.warn|torch_dtype" | tee logs/${RUN}.log
raws=()
for f in $FILES; do raws+=("results/$RUN/$f/raw_output.json"); done
.venv/bin/python -m mtasr.e2e.tagspeech_link "${raws[@]}" --system-name "$SYSTEM" 2>&1 | grep -v -E "Warning|pkg_resources" | tee -a logs/${RUN}.log
