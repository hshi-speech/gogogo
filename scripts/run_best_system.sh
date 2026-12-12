#!/usr/bin/env bash
# Packaged best system moss-fefuse__v6-F2-w3 (docs/best_system_pipeline.md). Runs from any cwd.
#   scripts/run_best_system.sh --wav <file.wav ...|dir> --out <dir> [--jobs N] [--reuse-moss <hyps dir>]
#                              [--no-fusion] [--no-text-steps] [--score --ref-dir <dir>]
#   scripts/run_best_system.sh compare --out <dir> --ref-system <hyps dir>     # segment-by-segment equality check
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" -m mtasr.pipeline.best_system "$@"
