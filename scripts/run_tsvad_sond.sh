#!/usr/bin/env bash
# R19: SOND target-speaker VAD over the 6 ear1 recordings, one recording per process, waiting while the shared
# GPU has < 8 GB free. Outputs: results/phase2/diar_guided/{rttm,frames}/sond/. Log: logs/phase2/r19_tsvad.log
set -u
cd "$(dirname "$0")/.."
PY=envs/sond/venv/bin/python
RECS="20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"
mkdir -p logs/phase2
log=logs/phase2/r19_tsvad.log
for r in $RECS; do
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 8192 ] && break
    echo "[$(date +%T)] GPU free ${free} MiB < 8 GB, waiting 60 s" >> "$log"; sleep 60
  done
  echo "=== $(date +%F_%T) $r" >> "$log"
  PYTHONPATH=. PYTHONWARNINGS=ignore $PY -m mtasr.diar.tsvad_run run --rec "$r" 2>&1 | grep -v -E "Warning|h5py|rotary|pip install" >> "$log" || echo "FAILED $r" >> "$log"
done
