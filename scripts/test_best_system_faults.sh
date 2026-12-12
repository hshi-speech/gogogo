#!/usr/bin/env bash
# Fault-injection test of the packaged best system on the 3-min synthetic file (tests/best_system/excerpt3min_48k.flac).
# A complete base run is made once (or reused), then every case runs on a copy of its work dir with one fault
# injected through the test-only hook BEST_SYSTEM_FAULT (mtasr/pipeline/best_system.py: fault()) or a corrupted file.
# Each case must finish with exit code 0, produce <rec>.jsonl, and record the expected degradation in summary.json.
#   scripts/test_best_system_faults.sh [base_out_dir]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/scripts/run_best_system.sh"
WAV="$ROOT/tests/best_system/excerpt3min_48k.flac"
REC=excerpt3min_48k
BASE=${1:-$(mktemp -d "${TMPDIR:-/tmp}/best_system_faults.XXXXXX")/base}
mkdir -p "$BASE"
if [ ! -f "$BASE/$REC.jsonl" ]; then
  echo "base run -> $BASE"; "$RUN" --wav "$WAV" --out "$BASE" > "$BASE.log" 2>&1 || { echo "base run failed"; exit 1; }
fi
PASS=0; FAIL=0
check() {  # name out expect_regex [expect_system] [expect_exit]
  local name=$1 out=$2 rx=$3 sys=${4:-} ex=${5:-0} rc=$6
  local ok=1 msg=""
  [ "$rc" = "$ex" ] || { ok=0; msg="exit $rc != $ex"; }
  if [ "$ex" = 0 ]; then
    [ -s "$out/$REC.jsonl" ] || [ -f "$out/$REC.jsonl" ] || { ok=0; msg="$msg no output"; }
  fi
  local fb
  fb=$("$ROOT/.venv/bin/python" -c "import json,sys; d=json.load(open(sys.argv[1]))['recordings'][sys.argv[2]]; print(d['output_system'], '|', ' || '.join(d['fallbacks']))" "$out/summary.json" "$REC" 2>/dev/null || echo "no summary")
  echo "$fb" | grep -qE "$rx" || { ok=0; msg="$msg degradation not recorded"; }
  [ -z "$sys" ] || echo "$fb" | grep -q "^$sys " || { ok=0; msg="$msg system != $sys"; }
  if [ $ok = 1 ]; then PASS=$((PASS+1)); echo "PASS $name: $fb" | cut -c1-260; else FAIL=$((FAIL+1)); echo "FAIL $name ($msg): $fb" | cut -c1-300; fi
}
case_run() {  # name fault "stages to invalidate" [extra files to delete (relative to work/REC)]
  local name=$1 fault=$2 stages=$3 extra=${4:-}
  local out; out="$(dirname "$BASE")/$name"
  rm -rf "$out"; mkdir -p "$out"; cp -a "$BASE/work" "$out/"
  for s in $stages; do rm -f "$out/work/$REC/$s/done.json"; done
  for f in $extra; do rm -rf "$out/work/$REC/$f"; done
  BEST_SYSTEM_FAULT=$fault "$RUN" --wav "$WAV" --out "$out" > "$out.log" 2>&1
  echo $?
}
D=$(dirname "$BASE")
rc=$(case_run vibevoice_oom vibevoice "vibevoice"); check vibevoice_oom "$D/vibevoice_oom" "vibevoice: error.*6 voters" moss-fefuse__v6-F2-w3 0 $rc
rc=$(case_run tse_crash tse "fe_extract"); check tse_crash "$D/tse_crash" "DEGRADED.*raw-crop" moss-r18__compose-insample 0 $rc
rc=$(case_run sep_crash sep "fe_extract"); check sep_crash "$D/sep_crash" "DEGRADED.*raw-crop" moss-r18__compose-insample 0 $rc
rc=$(case_run nemotron_fail nemotron "nemotron" "nemotron/frames nemotron/rttm"); check nemotron_fail "$D/nemotron_fail" "nemotron: error.*vestigial-split.*DEGRADED" "" 0 $rc
rc=$(case_run qwen3_worker_fail asr:qwen3asr "asr_seg" "asr_seg/qwen3asr-pad0.2 asr_seg/qwen3asr-pad0.2-ovl80"); check qwen3_worker_fail "$D/qwen3_worker_fail" "asr_seg: error.*text steps 4 and 5 skipped" moss-diarg__nemotron3__beam2__M3-diar+c0.05 0 $rc
# corrupted caches: a research ASR cache JSON and a done.json
out="$D/corrupt_cache"; rm -rf "$out"; mkdir -p "$out"; cp -a "$BASE/work" "$out/"
f=$(ls "$out/work/$REC/asr_seg/fireredasr2-pad0.2/"*.json | head -1); echo '{"sig": [1, 2' > "$f"
echo 'garbage' > "$out/work/$REC/text_rover/done.json"
"$RUN" --wav "$WAV" --out "$out" > "$out.log" 2>&1; rc=$?
check corrupt_cache "$out" "asr_seg: corrupted cache.*text_rover: corrupted done.json" moss-r18__compose-insample 0 $rc
"$RUN" compare --out "$out" --ref-system "$BASE" | grep -q "ALL IDENTICAL" && echo "  (corrupt_cache output identical to the base run)" || { echo "  corrupt_cache output differs from base"; FAIL=$((FAIL+1)); }
# two devices in one stereo file -> refused (no output, exit 1)
out="$D/two_devices"; rm -rf "$out"
"$RUN" --wav "$ROOT/tests/best_system/two_devices_stereo60s.wav" --out "$out" > "$out.log" 2>&1; rc=$?
if [ $rc = 1 ] && grep -q "REFUSED" "$out.log" && [ ! -f "$out/two_devices_stereo60s.jsonl" ]; then PASS=$((PASS+1)); echo "PASS two_devices: refused ($(grep -o 'min inter-channel correlation [-0-9.]*' "$out.log" | head -1))"; else FAIL=$((FAIL+1)); echo "FAIL two_devices (rc $rc)"; fi
# parameter change -> that stage and everything downstream recomputed (hash), output still produced
out="$D/param_change"; rm -rf "$out"; mkdir -p "$out"; cp -a "$BASE/work" "$out/"
sed 's/  diar_min_share: 0.015 /  diar_min_share: 0.02  /' "$ROOT/configs/best_system.yaml" > "$out.yaml"
"$RUN" --wav "$WAV" --out "$out" --config "$out.yaml" > "$out.log" 2>&1; rc=$?
n=$(grep -c "parameters / inputs changed" "$out.log"); started=$(grep ' START' "$out.log" | awk '{print $5}' | tr '\n' ' ')
if [ $rc = 0 ] && [ "$n" -ge 1 ] && echo "$started" | grep -q speakers && ! echo "$started" | grep -qE "(^| )(moss|nemotron|embed) "; then PASS=$((PASS+1)); echo "PASS param_change: recomputed: $started"; else FAIL=$((FAIL+1)); echo "FAIL param_change (rc $rc, recomputed: $started)"; fi
echo "fault tests: $PASS passed, $FAIL failed (outputs under $D)"
[ $FAIL = 0 ]
