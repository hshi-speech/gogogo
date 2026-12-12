#!/usr/bin/env bash
# Nemotron-3-Diarization over the 6 ear1 recordings (offline + low-latency streaming), one recording per
# process, waiting while the shared GPU has < 8 GB free. Outputs: results/phase2/diar_guided/{rttm,frames}/
# Usage: bash scripts/run_nemotron_diar.sh [offline|stream|all]
set -u
cd "$(dirname "$0")/.."
PY=envs/nemotron_diar/venv/bin/python
WHAT=${1:-all}
RECS="20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"
mkdir -p logs/phase2
wait_gpu() {
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 8192 ] && return
    echo "[$(date +%T)] GPU free ${free} MiB < 8 GB, waiting 60 s"; sleep 60
  done
}
modes=""
[ "$WHAT" = offline -o "$WHAT" = all ] && modes="$modes offline"
[ "$WHAT" = stream -o "$WHAT" = all ] && modes="$modes stream"
for m in $modes; do
  log=logs/phase2/nemotron_${m}.log
  for r in $RECS; do
    wait_gpu
    echo "=== $(date +%F_%T) $m $r" >> "$log"
    $PY -m mtasr.diar.nemotron_run --rec "$r" --mode "$m" >> "$log" 2>&1 || echo "FAILED $m $r" >> "$log"
  done
done
