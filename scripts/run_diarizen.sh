#!/usr/bin/env bash
# DiariZen (BUT-FIT/diarizen-wavlm-large-s80-md-v2) on the 6 ear1 recordings, one process per recording.
cd "$(dirname "$0")/.."
for rec in 20260909-1_D1 20260909-1_R1 20260909-6_D1 20260909-6_R1 20260915-6_D1 20260915-6_R1; do
  envs/diarizen/venv/bin/python mtasr/diar/diarizen_run.py "$rec" "$@" > "logs/phase2/diar_guided_diarizen_${rec}.log" 2>&1
  echo "$rec exit $?"
done
