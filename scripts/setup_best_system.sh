#!/usr/bin/env bash
# Recreate the environment of the packaged best system (docs/best_system_pipeline.md) from envs/manifest/.
#   scripts/setup_best_system.sh                 # = --dry-run: print every command, change nothing
#   scripts/setup_best_system.sh --check [--quick]   # verify the CURRENT installation against the manifest
#   scripts/setup_best_system.sh --install       # really create missing venvs / download missing models
#                                                #   (never touches an existing venv / model dir; remove it first)
# Manifest: envs/manifest/<venv>.freeze.txt (exact package pins + python version, written by
# `.venv/bin/python -m mtasr.pipeline.manifest write`) and envs/manifest/models.json (repo id, revision, sha256 of every
# model file, git commits of the cloned sources).
# Index: the private default uv index of this machine must not be used -> explicit --index-url (PyPI + CUDA 12.8 wheels).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE=dry-run; QUICK=""
for x in "$@"; do
  case "$x" in
    --dry-run) MODE=dry-run ;; --check) MODE=check ;; --install) MODE=install ;; --quick) QUICK=--quick ;;
    *) echo "unknown option $x" >&2; exit 2 ;;
  esac
done
UV=${UV:-$HOME/.local/bin/uv}
IDX="--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match"
MAN=envs/manifest

if [ "$MODE" = check ]; then
  exec .venv/bin/python -m mtasr.pipeline.manifest check $QUICK
fi

run() {  # print, and execute only in install mode
  echo "+ $*"
  if [ "$MODE" = install ]; then eval "$@"; fi
}
venv() {  # name, path
  local name=$1 path=$2 pyver
  pyver=$(sed -n 's/^# python \([0-9.]*\).*/\1/p' $MAN/$name.freeze.txt | head -1)
  if [ -x "$path/bin/python" ]; then echo "# venv $name exists at $path (left untouched)"; [ "$MODE" = dry-run ] || return 0; echo "#   would run if missing:"; fi
  run "$UV venv --python ${pyver%.*} $path"
  # editable / git entries are installed from the cloned sources below; everything else is pinned
  run "grep -v -E '^(#|-e )|@ file:' $MAN/$name.freeze.txt > /tmp/${name}.req.txt"   # local sources installed below
  run "$UV pip install --python $path/bin/python $IDX -r /tmp/${name}.req.txt"
}
gitc() {  # name, url, dir
  local commit
  commit=$(.venv/bin/python -c "import json;print([g['commit'] for g in json.load(open('$MAN/models.json'))['git'] if g['name']=='$1'][0])" 2>/dev/null || echo HEAD)
  if [ -d "$3/.git" ]; then echo "# $1 exists at $3 (left untouched)"; [ "$MODE" = dry-run ] || return 0; echo "#   would run if missing:"; fi
  run "git clone $2 $3 && git -C $3 checkout $commit"
}

echo "### mode: $MODE  (root $ROOT)"
echo "### 1. sources"
gitc moss_src https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git envs/moss/src
gitc fireredasr2_src "$(git -C envs/fireredasr2/src remote get-url origin 2>/dev/null || echo https://github.com/FireRedTeam/FireRedASR2S.git)" envs/fireredasr2/src
gitc wesep https://github.com/wenet-e2e/wesep.git envs/wesep_src/repo
gitc wespeaker https://github.com/wenet-e2e/wespeaker.git envs/wesep_src/wespeaker
echo "### 2. venvs (exact pins from $MAN/*.freeze.txt)"
venv main .venv
venv moss envs/moss/venv
run "$UV pip install --python envs/moss/venv/bin/python $IDX --no-deps -e envs/moss/src   # (no-op if installed)"
venv nemotron_diar envs/nemotron_diar/venv
venv fireredasr2 envs/fireredasr2/venv
run "$UV pip install --python envs/fireredasr2/venv/bin/python $IDX --no-deps envs/fireredasr2/src   # (no-op if installed)"
venv qwen3asr envs/qwen3asr/venv
venv vibevoice envs/vibevoice/venv
echo "### 3. models (repo + revision from $MAN/models.json)"
HFDL='.venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2], **({\"local_dir\": sys.argv[3]} if len(sys.argv) > 3 else {})))"'
MSDL='.venv/bin/python -c "import sys; from modelscope.hub.snapshot_download import snapshot_download as s; print(s(sys.argv[1]))"'
.venv/bin/python - "$MAN/models.json" <<'EOF' > /tmp/best_system_models.txt
import json, sys
for e in json.load(open(sys.argv[1]))["models"]:
    print("\t".join([e["kind"], e["repo"], e["revision"], e["path"]]))
EOF
while IFS=$'\t' read -r kind repo rev path; do
  path="${path/#\~/$HOME}"
  if [ -e "$path" ]; then echo "# $repo present at $path (left untouched)"; [ "$MODE" = dry-run ] || continue; echo "#   would run if missing:"; fi
  case "$kind" in
    hf) run "$HFDL $repo $rev" ;;
    hf-local) run "$HFDL $repo $rev $path" ;;
    modelscope) run "$MSDL $repo" ;;
    url) run "mkdir -p $path && curl -L $repo | tar xz -C $path" ;;
  esac
done < /tmp/best_system_models.txt
echo "### 4. verify"
run ".venv/bin/python -m mtasr.pipeline.manifest check $QUICK"
[ "$MODE" = dry-run ] && echo "### dry run: nothing was changed (use --install to execute, --check to verify)"
exit 0
