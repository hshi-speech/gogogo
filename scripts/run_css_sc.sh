#!/usr/bin/env bash
# R11-A: NOTSOFAR-1 single-channel CSS on the 6 ear1 recordings (one process per recording).
# Env: envs/notsofar/venv (torch 2.9.1+cu128). Waits while < 8 GB GPU memory is free.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=envs/notsofar/venv/bin/python
mkdir -p logs/phase2
for rec in 20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 8192 ] && break
    echo "$(date +%T) only ${free} MiB free, waiting" ; sleep 60
  done
  $PY mtasr/frontend/css_sc.py --rec "$rec" "$@" 2>&1 | tee "logs/phase2/css_sc_${rec}.log"
done
# dev diagnostics (main .venv)
.venv/bin/python -m mtasr.frontend.css_sc_diag 2>&1 | tee logs/phase2/css_sc_diag.log
# R11-B (results/phase2/css_sc/PREREG.md): re-transcription from CSS streams
.venv/bin/python -m mtasr.ensemble.ovl_css choice
.venv/bin/python -m mtasr.ensemble.ovl_css sets
.venv/bin/python -m mtasr.ensemble.ovl_css extract
for rec in 20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1; do
  .venv/bin/python -m mtasr.ensemble.ovl_css asr --key "$rec"
done 2>&1 | tee logs/phase2/css_sc_asr.log
[ "$(ls results/phase2/css_sc/asr/css/*/*.json | wc -l)" = 12 ] && date -Iseconds > results/phase2/css_sc/asr/.done
.venv/bin/python -m mtasr.ensemble.ovl_css feas 2>&1 | tee logs/phase2/css_sc_feas.log
python3 -c "import json,sys; sys.exit(0 if json.load(open('results/phase2/css_sc/feas.json'))['gate_pass'] else 1)" \
  && .venv/bin/python -m mtasr.ensemble.ovl_css family
.venv/bin/python -m mtasr.ensemble.ovl_css direct 2>&1 | tee logs/phase2/css_sc_direct.log
.venv/bin/python -m mtasr.ensemble.ovl_css report
