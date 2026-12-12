# DiariZen + diarizer-guided re-attribution of MOSS segments — reproduction

Results: `results/phase2/diar_guided/results.md`. Code: `mtasr/diar/diarizen_run.py` (DiariZen worker, separate venv),
`mtasr/ensemble/diar_guided.py` (methods M1/M2/M3, ORACLE, LOSO, reports; main `.venv`).

## 1. DiariZen environment (once)
```bash
bash envs/diarizen/install.sh        # clones nothing; expects envs/diarizen/src = git clone --recurse-submodules https://github.com/BUTSpeechFIT/DiariZen (commit 844f5555)
```
`install.sh` creates `envs/diarizen/venv` (uv, Python 3.10.20) with torch/torchaudio 2.7.1+cu128, numpy 1.26.4,
DiariZen's requirements (minus jupyterlab/pre-commit/onnxruntime-gpu/pesq/pystoi/tensorboard), `pip install -e src` and the vendored
`src/pyannote-audio` (3.1.1) editable. All uv calls use
`--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match`.

## 2. DiariZen on the 6 recordings (GPU, ~1.5 min / recording, peak 3.0 GB)
```bash
bash scripts/run_diarizen.sh         # -> results/phase2/diar_guided/{rttm,frames,meta}/diarizen_v2{,_nmoss}/<rec>.*  (cached)
```
Model `BUT-FIT/diarizen-wavlm-large-s80-md-v2` (snapshot 027b3e22), batch 8, per-process GPU cap 6 GB, waits while < 8 GB free.
`diarizen_v2_nmoss` = speaker count constrained to MOSS's own count (reference-free).

## 3. Everything downstream (dev DER, M2 embeddings, grids, LOSO, hyps, tables)
```bash
bash scripts/run_diar_guided.sh
```
which runs, in order:
```bash
.venv/bin/python -m mtasr.ensemble.diar_guided der   <models...>     # ORACLE/dev: der.csv, ORACLE_ref_speaker_coverage.csv
.venv/bin/python -m mtasr.ensemble.diar_guided embed <models...>     # GPU ≤ 3 GB: ERes2Net-aug on diarizer-clean frames -> emb/<model>/
.venv/bin/python -m mtasr.ensemble.diar_guided run   <model>         # grid (28 configs x 2 anchors) + ORACLE + LOSO + hyps -> runs/<model>/
.venv/bin/python -m mtasr.ensemble.diar_guided combine <tag> <models...>   # LOSO over several runs (activity threshold as a parameter)
.venv/bin/python -m mtasr.ensemble.diar_guided report <models...>    # tables_methods.md, results.csv
```
A model is a directory name under `results/phase2/diar_guided/rttm/` (same layout for any diarizer); `<dir>@t<thr>` re-binarises
the saved frame posteriors at threshold `thr` (e.g. `nemotron3@t0.4`). Scoring: `scripts/score_systems.py --out <dir> <systems>`
(the module `mtasr.ensemble.p2score` is what `diar_guided` calls).

Primary anchors since the beam-2 update (beam2 = `moss__beam2`, best2 = `moss-reattr2-beam2__split_A-raw-cos-m0.05`):
```bash
bash scripts/run_diar_guided_beam2.sh   # same steps with --segments moss__beam2 --anchors beam2=...,best2=... -> runs/<model>__moss__beam2/
```
(`--segments <decode>` switches the shared segment set and re-points reattr2's embedding caches via `reattr2_anchor.configure`;
`--anchors tag=system,...` names the label systems on those segments.)

## 4. Tables and headline systems
```bash
.venv/bin/python -m mtasr.ensemble.diar_guided report <run dirs...>      # tables_methods.md, results.csv
.venv/bin/python scripts/diar_guided_tables.py > results/phase2/diar_guided/summary_tables.md
.venv/bin/python scripts/score_systems.py --out results/phase2/diar_guided/check \
    moss-reattr2-beam2__split_A-raw-cos-m0.05 moss-diarg__nemotron3__beam2__loso-M3 moss-diarg__nemotron3__best2__loso-M1
```
Nemotron-3 RTTM/frames come from the other agent (`results/phase2/diar_guided/{rttm,frames}/nemotron3*`).

## 5. Adopted candidate only: `moss-diarg__nemotron3__beam2__M3-diar+c0.05`
Prerequisites: MOSS beam-2 decode `hyps/moss__beam2/` and its ERes2NetV2 / ERes2Net-aug segment caches (`reattr2_anchor`), and the
Nemotron-3 offline outputs `results/phase2/diar_guided/{rttm,frames}/nemotron3/` (other agent's run, threshold 0.5). Then one command
(CPU only, ~2 min; M3 uses the reattr2 segment-embedding caches, not the M2 masked ones; writes the fixed hyps dir, the M3→M1 chain hyps and their LOSO):
```bash
.venv/bin/python -m mtasr.ensemble.diar_guided chain nemotron3 beam2 --segments moss__beam2 --anchors beam2=moss__beam2,best2=moss-reattr2-beam2__split_A-raw-cos-m0.05 && .venv/bin/python scripts/score_systems.py --out results/phase2/diar_guided/check_M3 'moss-diarg__nemotron3__beam2__M3-diar+c0.05'
```
(`chain` writes `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05/` = M3-diar+c0.05 on the beam2 labels; the full grid incl. M2 needs
`diar_guided embed nemotron3 <same flags>` (GPU ≤ 3 GB, ~1.5 min) then `diar_guided run nemotron3 <same flags>`.)
