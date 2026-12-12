#!/usr/bin/env bash
# Same as run_diar_guided.sh on the beam2 MOSS decode (primary anchors since 2026-12-12 late: beam2 = moss__beam2,
# best2 = moss-reattr2-beam2__split_A-raw-cos-m0.05).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SEG="--segments moss__beam2 --anchors beam2=moss__beam2,best2=moss-reattr2-beam2__split_A-raw-cos-m0.05"
MODELS="nemotron3 nemotron3@t0.4 nemotron3@t0.3 diarizen_v2 diarizen_v2_nmoss nemotron3_stream"
$PY -m mtasr.ensemble.diar_guided embed $MODELS $SEG > logs/phase2/diar_guided_beam2_embed.log 2>&1; echo "embed exit $?"
while pgrep -f "run_diar_guided.sh" >/dev/null; do sleep 20; done    # CPU: do not overlap with the greedy pipeline
for m in $MODELS; do
  $PY -m mtasr.ensemble.diar_guided run "$m" $SEG > "logs/phase2/diar_guided_beam2_run_${m}.log" 2>&1; echo "run $m exit $?"
done
$PY -m mtasr.ensemble.diar_guided combine nemotron3-thr nemotron3 nemotron3@t0.4 nemotron3@t0.3 $SEG > logs/phase2/diar_guided_beam2_combine_nemotron3.log 2>&1; echo "combine exit $?"
$PY -m mtasr.ensemble.diar_guided combine diarizen-both diarizen_v2 diarizen_v2_nmoss $SEG > logs/phase2/diar_guided_beam2_combine_diarizen.log 2>&1
echo all done
