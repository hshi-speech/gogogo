#!/usr/bin/env bash
# SS / TSE enhancement experiment matrix (diarizer funasr_campplus, ASR paraformer, 6 files each).
# Usage: bash scripts/run_enhance.sh [step ...]     (no args = steps 1-4)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
run() {  # run <logname> <args...>
  local name=$1; shift
  echo "=== $name: $*"
  /usr/bin/time -f "$name wall %e s" $PY -m mtasr.cli run --all --config configs/baseline.yaml "$@" \
      > "logs/enh_${name}.log" 2>&1 || echo "FAILED: $name (see logs/enh_${name}.log)"
  tail -1 "logs/enh_${name}.log"
}
steps=${*:-1 2 3 4}
for s in $steps; do
  case $s in
    1) run ovl_mossformer2 --enhance overlap_ss --separator mossformer2_ss16k ;;
    2) run ovl_sepformer2 --enhance overlap_ss --separator sepformer_libri2mix ;;
    3) run ovl_sepformer3 --enhance overlap_ss --separator sepformer_libri3mix ;;
    4) run tse_ssselect_mossformer2 --enhance tse --tse ss_select --separator mossformer2_ss16k ;;
    5) run ovl_${BEST_SS}_primsep --enhance overlap_ss --separator "$BEST_SS" --primary-source separated ;;
    6) run ovl_${BEST_SS}_nonew --enhance overlap_ss --separator "$BEST_SS" --new-speakers off ;;
    7) run best_oracle $BEST_ARGS --num-speakers oracle ;;
    8) run tse_wesep --enhance tse --tse wesep ;;
    9) run ovl_convtasnet --enhance overlap_ss --separator convtasnet_libri2mix16k ;;
    10) run ovl_${BEST_SS}_strict --enhance overlap_ss --separator "$BEST_SS" --beat-owner on --tau-known 0.5 --tau-new 0.4 ;;
  esac
done
