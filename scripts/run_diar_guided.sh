#!/usr/bin/env bash
# Diarizer-guided re-attribution: M2 embeddings (GPU, cached), grids + LOSO + hyps (CPU), threshold-combined LOSO, report.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY -m mtasr.ensemble.diar_guided der diarizen_v2 diarizen_v2_nmoss nemotron3 nemotron3@t0.4 nemotron3@t0.3 nemotron3_stream > logs/phase2/diar_guided_der.log 2>&1
$PY -m mtasr.ensemble.diar_guided embed diarizen_v2 diarizen_v2_nmoss nemotron3 nemotron3@t0.4 nemotron3@t0.3 nemotron3_stream > logs/phase2/diar_guided_embed.log 2>&1
for m in diarizen_v2 diarizen_v2_nmoss nemotron3 nemotron3@t0.4 nemotron3@t0.3 nemotron3_stream; do
  $PY -m mtasr.ensemble.diar_guided run "$m" > "logs/phase2/diar_guided_run_${m}.log" 2>&1; echo "run $m exit $?"
done
$PY -m mtasr.ensemble.diar_guided combine nemotron3-thr nemotron3 nemotron3@t0.4 nemotron3@t0.3 > logs/phase2/diar_guided_combine_nemotron3.log 2>&1
$PY -m mtasr.ensemble.diar_guided combine diarizen-both diarizen_v2 diarizen_v2_nmoss > logs/phase2/diar_guided_combine_diarizen.log 2>&1
$PY -m mtasr.ensemble.diar_guided report diarizen_v2 diarizen_v2_nmoss nemotron3 nemotron3@t0.4 nemotron3@t0.3 nemotron3_stream > logs/phase2/diar_guided_report.log 2>&1
echo all done
