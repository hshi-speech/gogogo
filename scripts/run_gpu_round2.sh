#!/usr/bin/env bash
# Phase 2 round 2 GPU queue (sequential, one job at a time). Launch only when no VibeVoice job is running.
#  1. frozen MOSS on the near-identity front-end views (lufs23 rest, peaknorm, wpe20, wpe10_blk30) = TTA-style
#     label variants for the variant ensemble (R2-A ext.), then the low-priority views (frcrn_mix50, mossformergan)
#  2. three more MOSS sampling runs (s3, s4, s5) for R2-A ext.
# Idempotent: moss_on_wav skips finished outputs; sampling runs skip on results/<name>/.done.
set -uo pipefail
cd "$(dirname "$0")/.."
FILES=${FILES:-"20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"}
P=envs/moss/venv/bin/python
mkdir -p logs/phase2 logs/frontend
log() { echo "[$(date +%T)] $*"; }
wait_vibevoice() { while pgrep -f "mtasr.e2e.vibevoice_asr|run_full_wait.sh" >/dev/null; do log "vibevoice running/queued, waiting"; sleep 120; done; sleep 60; }
run_sample() {  # name seed
  local name=$1 seed=$2
  if [ -f results/$name/.done ]; then log "[skip] $name done"; return; fi
  wait_vibevoice
  log "START $name"; local t0=$(date +%s)
  $P -m mtasr.e2e.moss_transcribe $FILES --run-name $name --system-name $name --confidence \
     --do-sample --top-p 0.95 --top-k 50 --max-new-tokens 40000 --temperature 0.7 --seed $seed 2>&1 \
    | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self|deprecated|Loading weights" \
    > logs/phase2/$name.log
  local rc=${PIPESTATUS[0]}
  log "END $name rc=$rc wall=$(( $(date +%s) - t0 ))s"
  [ $rc -eq 0 ] && echo "$(( $(date +%s) - t0 ))" > results/$name/.done
}
run_views() {  # manifest
  wait_vibevoice
  log "START frontend views $1"; local t0=$(date +%s)
  $P -m mtasr.e2e.moss_on_wav --manifest "$1" 2>&1 \
    | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self" >> logs/frontend/moss_frontend.log
  log "END frontend views rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - t0 ))s"
}
# near-identity views first (first 21 remaining jobs of the r2 manifest), then samples, then low-priority views
head -n 24 configs/phase2/moss_frontend_manifest_r2.jsonl > configs/phase2/moss_frontend_manifest_r2a.jsonl
tail -n 12 configs/phase2/moss_frontend_manifest_r2.jsonl > configs/phase2/moss_frontend_manifest_r2b.jsonl
run_views configs/phase2/moss_frontend_manifest_r2a.jsonl
run_sample moss__sampleT0.7_s3 3
run_sample moss__sampleT0.7_s4 4
run_sample moss__sampleT0.7_s5 5
run_views configs/phase2/moss_frontend_manifest_r2b.jsonl
log "ROUND2 GPU QUEUE DONE"
