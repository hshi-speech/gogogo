#!/usr/bin/env bash
# Phase-1 ensemble analysis: export -> score -> complementarity -> fusion -> error analysis.
# Idempotent: re-run whenever new result dirs / hyps appear. Usage: bash scripts/phase1_run_all.sh [--jobs N]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
JOBS=16
if [[ "${1:-}" == "--jobs" ]]; then JOBS="$2"; fi
mkdir -p logs results/phase1
LOG=logs/phase1_run_all.log
# meeteval prints harmless 'Assuming sort=False ...' / collar warnings; keep them out of the console
filter() { grep -v -e "Assuming sort=False" -e "mean word length" -e "UserWarning" -e "warnings.warn" || true; }
{
echo "== phase1 $(date -Is)"
echo "== 1/5 export";          $PY -m mtasr.ensemble.export
echo "== 2/5 score";           $PY -m mtasr.ensemble.score --jobs "$JOBS"
echo "== 3/5 complementarity"; $PY -m mtasr.ensemble.complementarity --jobs "$JOBS"
echo "== 4/5 fusion";          $PY -m mtasr.ensemble.fusion --jobs "$JOBS"
echo "== 5/5 error analysis";  $PY -m mtasr.ensemble.error_analysis
} 2>&1 | filter | tee "$LOG"
cat <<MSG

Tables:
  results/phase1/systems_{D1,R1}.{md,csv}, systems_all.csv, equivalence_check.{md,csv}
  results/phase1/pairwise_oracle_{D1,R1}.{md,csv,png}, complementarity.md, complementarity_{D1,R1}.json
  results/phase1/missing_speakers_{D1,R1}.csv, error_jaccard_{all,ovl,nonovl}_{D1,R1}.csv
  results/phase1/fusion_{D1,R1}.{md,csv}, fusion_{D1,R1}_mean.csv, fusion_{D1,R1}_pairwise_summary.csv,
  results/phase1/fusion_all_runs.csv, fusion_anchors.json, fusion_alignment.md, fusion/
  results/phase1/speaker_alignment_{D1,R1}.csv, coverage_{D1,R1}.csv
Docs: docs/phase1_README.md, docs/phase1_complementarity.md, docs/phase1_fusion.md, docs/phase1_error_analysis.md
Log:  $LOG
MSG
