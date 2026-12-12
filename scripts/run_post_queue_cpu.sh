#!/usr/bin/env bash
# After the GPU queues: (1) when sampling seeds s3-s5 exist, re-run the MOSS-variant ensemble (R2-A-ext re-test);
# (2) when beam2 exists, score it and refresh the curated final report. CPU (+ <1 GB GPU for ERes2NetV2 embeddings).
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date +%T)] $*"; }
until [ -f results/moss__sampleT0.7_s5/.done ]; do sleep 300; done
log "s3-s5 present: re-running variant_ens"
.venv/bin/python -m mtasr.ensemble.variant_ens embed > logs/phase2/variant_ens_s35.log 2>&1 && \
.venv/bin/python -m mtasr.ensemble.variant_ens run >> logs/phase2/variant_ens_s35.log 2>&1
log "variant_ens rc=$?"
until [ -f results/moss__beam2/.done ]; do sleep 300; done
log "beam2 present: scoring + final report"
.venv/bin/python -m mtasr.ensemble.moss_family --jobs 12 > logs/phase2/moss_family_beam2.log 2>&1
.venv/bin/python scripts/score_frontend.py > logs/phase2/score_frontend_final.log 2>&1
.venv/bin/python scripts/phase2_final_report.py > logs/phase2/final_report_rerun.log 2>&1
log "POST QUEUE CPU DONE rc=$?"
