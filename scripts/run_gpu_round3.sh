#!/usr/bin/env bash
# Round 3 GPU tail: after the round-2 queue, run the deferred MOSS beam-2 decode (R3-B). Idempotent.
set -uo pipefail
cd "$(dirname "$0")/.."
FILES=${FILES:-"20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1"}
P=envs/moss/venv/bin/python
log() { echo "[$(date +%T)] $*"; }
until grep -q "ROUND2 GPU QUEUE DONE" logs/phase2/gpu_round2.log 2>/dev/null; do sleep 180; done
while pgrep -f "mtasr.e2e.tagspeech_asr|mtasr.e2e.vibevoice_asr" >/dev/null; do log "E2E job running, waiting"; sleep 120; done
name=moss__beam2
if [ -f results/$name/.done ]; then log "[skip] $name done"; else
  log "START $name"; t0=$(date +%s)
  $P -m mtasr.e2e.moss_transcribe $FILES --run-name $name --system-name $name --confidence --num-beams 2 --max-new-tokens 40000 2>&1 \
    | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self|deprecated|Loading weights" > logs/phase2/$name.log
  rc=${PIPESTATUS[0]}; log "END $name rc=$rc wall=$(( $(date +%s) - t0 ))s"
  [ $rc -eq 0 ] && echo "$(( $(date +%s) - t0 ))" > results/$name/.done
fi
log "ROUND3 GPU TAIL DONE"
