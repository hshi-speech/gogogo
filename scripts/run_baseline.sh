#!/usr/bin/env bash
# One-shot baseline: prepare data -> run CAM++ diarization + Paraformer on all files -> evaluate.
# Usage: bash scripts/run_baseline.sh [extra args for `run`, e.g. --num-speakers oracle]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p logs
$PY -m mtasr.cli prepare
$PY -m mtasr.cli run --all --config configs/baseline.yaml "$@" 2>&1 | tee logs/run_baseline_$(date +%Y%m%d_%H%M%S).log
$PY -m mtasr.cli eval --all
