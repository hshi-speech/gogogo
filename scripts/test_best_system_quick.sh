#!/usr/bin/env bash
# Fast regression test of the packaged best system: the full default pipeline, cold (MOSS, Nemotron, ERes2Net, M3,
# FireRed / Qwen3 1-best and 5-best, WeSep, MossFormer2, VibeVoice, fusion) on a 3-min dev excerpt
# (tests/best_system/excerpt3min_48k.flac = 20260909-1_R1 300-480 s, stereo 48 kHz FLAC), then a segment-by-segment
# comparison with the stored expected output tests/best_system/expected/excerpt3min_48k.jsonl.  A few minutes on an
# idle RTX 5090 (waits for GPU memory like the pipeline).
#   scripts/test_best_system_quick.sh [out_dir]          # default out: a new temp dir
#   scripts/test_best_system_quick.sh --update [out_dir] # store the result as the new expected output
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPDATE=0
[ "${1:-}" = "--update" ] && { UPDATE=1; shift; }
OUT=${1:-$(mktemp -d "${TMPDIR:-/tmp}/best_system_quick.XXXXXX")}
EXP="$ROOT/tests/best_system/expected"
t0=$(date +%s)
"$ROOT/scripts/run_best_system.sh" --wav "$ROOT/tests/best_system/excerpt3min_48k.flac" --out "$OUT" > "$OUT.log" 2>&1 \
  || { echo "QUICK TEST FAILED: pipeline error (log $OUT.log)"; exit 1; }
echo "pipeline: $(( $(date +%s) - t0 )) s, out $OUT"
FB=$("$ROOT/.venv/bin/python" -c "import json,sys; d=json.load(open(sys.argv[1])); print(' || '.join(x for r in d['recordings'].values() for x in r['fallbacks'] if 'OOM' not in x))" "$OUT/summary.json")
if [ -n "$FB" ]; then echo "QUICK TEST FAILED: degraded run ($FB)"; exit 1; fi
if [ $UPDATE = 1 ]; then
  mkdir -p "$EXP"; cp "$OUT/excerpt3min_48k.jsonl" "$EXP/"; echo "expected output updated"; exit 0
fi
if "$ROOT/scripts/run_best_system.sh" compare --out "$OUT" --ref-system "$EXP" | tee "$OUT.compare.txt" | grep -q "ALL IDENTICAL"; then
  echo "QUICK TEST PASSED (identical to $EXP)"
else
  cat "$OUT.compare.txt"; echo "QUICK TEST FAILED: output differs from $EXP"; exit 1
fi
