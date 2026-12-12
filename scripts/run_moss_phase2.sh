#!/usr/bin/env bash
# Phase 2 round 1: MOSS decoding diversity runs (sequential, one GPU job at a time).
# Each run: hyps/<name>/ + results/<name>/ ; raw outputs cached in results/<name>/<id>/raw_output.json
set -uo pipefail
cd "$(dirname "$0")/.."
FILES=${FILES:-"20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"}
P=envs/moss/venv/bin/python
mkdir -p logs/phase2
run() {  # name, flags...
  local name=$1; shift
  if [ -f results/$name/.done ]; then echo "[skip] $name done"; return; fi
  echo "[$(date +%T)] START $name $*"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
  local t0=$(date +%s)
  $P -m mtasr.e2e.moss_transcribe $FILES --run-name $name --system-name $name --confidence "$@" 2>&1 \
    | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self|deprecated|Loading weights" \
    > logs/phase2/$name.log
  local rc=${PIPESTATUS[0]}
  echo "[$(date +%T)] END $name rc=$rc wall=$(( $(date +%s) - t0 ))s"
  [ $rc -eq 0 ] && echo "$(( $(date +%s) - t0 ))" > results/$name/.done
}
S="--do-sample --top-p 0.95 --top-k 50 --max-new-tokens 40000"  # top_k 50 = transformers default made explicit
run moss__greedy_conf
run moss__sampleT0.7_s0 $S --temperature 0.7 --seed 0
run moss__sampleT0.7_s1 $S --temperature 0.7 --seed 1
run moss__sampleT0.7_s2 $S --temperature 0.7 --seed 2
run moss__chunk600 --chunk-s 600 --chunk-overlap-s 30
# beam: 4 beams on a 26-min file needs ~4x45k tokens of KV cache (~20 GB) -> over the 12 GB budget; use 2
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free" -gt 16000 ]; then run moss__beam2 --num-beams 2; else echo "[skip] moss__beam2: only ${free} MiB free"; fi
run moss__sampleT0.7_s3 $S --temperature 0.7 --seed 3
run moss__sampleT0.7_s4 $S --temperature 0.7 --seed 4
run moss__chunk300 --chunk-s 300 --chunk-overlap-s 20
run moss__sampleT1.0_s0 $S --temperature 1.0 --seed 0
echo "[$(date +%T)] ALL DONE"
