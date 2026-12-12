#!/usr/bin/env bash
# Phase 2 / C2: frozen MOSS on every cached front-end view (idempotent; skips finished outputs).
#   bash scripts/run_moss_frontend.sh [manifest]
set -uo pipefail
cd "$(dirname "$0")/.."
MAN=${1:-configs/phase2/moss_frontend_manifest.jsonl}
envs/moss/venv/bin/python -m mtasr.e2e.moss_on_wav --manifest "$MAN" 2>&1 \
  | grep --line-buffered -v -E "HTTP Request|Warning|prepare_inputs_for_generation|func\(self"
