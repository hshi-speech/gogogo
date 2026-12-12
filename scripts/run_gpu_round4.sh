#!/usr/bin/env bash
# Round 4 (R3-F): after the round-3 tail, frozen MOSS on the 5 new near-identity TTA views
# (gain_m6, gain_p6, noise40, wpe10_blk60, lufs20; views built on CPU by scripts/build_frontend_views.py),
# then rescore the front-end table and rerun the variant ensemble on the 11-view TTA pool. Idempotent.
set -uo pipefail
cd "$(dirname "$0")/.."
P=envs/moss/venv/bin/python
MAN=configs/phase2/moss_frontend_manifest_r4.jsonl
POOL=moss_transcribe_diarize,moss__fe-wpe10,moss__fe-wpe20,moss__fe-wpe10_blk30,moss__fe-lufs23,moss__fe-peaknorm,moss__fe-gain_m6,moss__fe-gain_p6,moss__fe-noise40,moss__fe-wpe10_blk60,moss__fe-lufs20
VE=results/phase2/moss_variant_ens
mkdir -p logs/phase2 logs/frontend
log() { echo "[$(date +%T)] $*"; }
log "waiting for ROUND3 GPU TAIL DONE"
until grep -q "ROUND3 GPU TAIL DONE" logs/phase2/gpu_round3.log 2>/dev/null; do sleep 180; done
log "round3 done"
while pgrep -f "mtasr.e2e.vibevoice_asr|mtasr.e2e.tagspeech_asr|clean_seg_asr|FireRed" >/dev/null; do
  log "other ASR job running, waiting"; sleep 120; done
log "START frontend views $MAN"; t0=$(date +%s)
$P -m mtasr.e2e.moss_on_wav --manifest "$MAN" 2>&1 \
  | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self" >> logs/frontend/moss_frontend.log
log "END frontend views rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - t0 ))s"
log "ROUND4 GPU QUEUE DONE"
# ---- scoring / ensemble (variant_ens embed uses the small speaker embedder on cuda for the new variants)
.venv/bin/python scripts/score_frontend.py > logs/phase2/score_frontend_r4.log 2>&1
log "score_frontend rc=$?"
# keep the tta6 summary files: run() rewrites the top-level files of $VE
if [ ! -d $VE/pool_tta6_v1 ] && grep -q '"wpe20"' $VE/meta.json 2>/dev/null && ! grep -q '"noise40"' $VE/meta.json; then
  mkdir -p $VE/pool_tta6_v1 && cp $VE/{loso.csv,meta.json,relabel_ORACLE.csv,results.csv,results.md,selection_criteria.csv,criterion_trust.csv} $VE/pool_tta6_v1/ 2>/dev/null
  log "snapshot tta6 summaries -> $VE/pool_tta6_v1"
fi
{ .venv/bin/python -m mtasr.ensemble.variant_ens embed --pool $POOL && .venv/bin/python -m mtasr.ensemble.variant_ens run --pool $POOL; } \
  > logs/phase2/variant_ens_tta11.log 2>&1
log "variant_ens rc=$?"
log "ROUND4 CPU DONE"
