# Best system as one inference pipeline (`moss-r18__compose-insample`)

`mtasr/pipeline/best_system.py` packages the current best speaker-attributed ASR system `moss-r18__compose-insample`
(D1 31.18 / R1 31.41 on dev) = the round-14 system `moss-r14a__V7-F2-w3` (31.27 / 31.49; the round-12 system
`moss-fefuse__v6-F2-w3` of BEST_SYSTEM_D1.md / BEST_SYSTEM_R1.md, EXPERIMENT_LEDGER §0, docs/phase2_report.md §1, plus
VibeVoice-ASR v2 as a 7th voter in the stage-5 fusion, R14-A `mtasr/ensemble/r14.py`) in which FireRedASR2-AED and
Qwen3-ASR contribute their beam-5 5-best lists as character confusion networks instead of their 1-best strings in both
text steps (R18 `mtasr/ensemble/r18.py`, config `CN-n5` for clean + dom80 and for the remaining overlapped segments).
It runs on new recordings without any reference. All parameters are frozen (`configs/best_system.yaml`); there is no tuning, no LOSO and no
cross-recording information at inference: every file is processed on its own (D1 and R1 are separate recordings).

## Usage

```bash
scripts/run_best_system.sh --wav <file.wav ...|dir> --out <dir> [--jobs N] [--reuse-moss <hyps dir>] \
                           [--reuse-vibevoice <hyps dir>] [--onebest | --nbest-cn] [--no-vibevoice] [--no-fusion] \
                           [--no-text-steps] [--schedule per-recording|stage-major] [--no-self-overlap] \
                           [--allow-downmix] [--no-textgrid] [--score --ref-dir <dir>] [--config configs/best_system.yaml]
scripts/run_best_system.sh compare --out <dir> --ref-system <hyps dir>   # segment-by-segment equality check
scripts/run_best_system.sh health-baseline --out <dev run>               # dev ranges for the health diagnostics
scripts/test_best_system_quick.sh [out]        # 3-min cold regression test vs tests/best_system/expected/
scripts/test_best_system_faults.sh [base_out]  # fault-injection / degradation tests on the same 3-min file
scripts/setup_best_system.sh [--dry-run|--check [--quick]|--install]   # recreate / verify venvs + models
```

* `--wav`: audio files and/or directories (non-recursive; `.wav .flac .mp3 .m4a .ogg .opus ...`). Recording id =
  basename without extension (must be unique). Any sample rate / channel count; converted with the project's
  `mtasr.data.resample_16k` (ffmpeg `-ac 1 -ar 16000 -sample_fmt s16`) into `<out>/work/<rec>/audio16k.wav`.
* `--jobs N`: CPU stages run for N recordings in parallel; GPU stages always run one recording at a time.
* `--config`: default `configs/best_system.yaml`.
* `--reuse-moss DIR`: take `DIR/<rec>.jsonl` (MOSS beam-2 output in the project schema) instead of decoding;
  `--reuse-vibevoice DIR` likewise for VibeVoice-ASR v2 (e.g. `hyps/vibevoice_asr-v2`).
* `--onebest`: 1-best FireRed / Qwen3 voters (`text_fusion: onebest`) → round-14 system `moss-r14a__V7-F2-w3`
  (31.27 / 31.49); saves the n-best stage (≈ 3.6–6.3 min per 26-min recording). `--nbest-cn` (= the config default
  `text_fusion: nbest_cn`) → `moss-r18__compose-insample`. If the n-best stage fails the fusion falls back to 1-best.
* `--no-vibevoice`: stage 5 with the 6 round-12 voters → round-12 system `moss-fefuse__v6-F2-w3` (31.30 / 31.62);
  saves the VibeVoice decode (≈ 4 min and ≈ 19.5 GB GPU per 26-min recording). Also used automatically (logged as a
  fallback) if the VibeVoice stage fails.
* `--no-fusion`: stop after stage 4 → round-7 system `moss-asrens2__ovldom__B-dom80` (31.81 / 31.99 on dev).
  `--no-text-steps`: stop after stage 3 → round-4 system `moss-diarg__nemotron3__beam2__M3-diar+c0.05`
  (32.44 / 32.33), i.e. no FireRedASR2 / Qwen3-ASR / WeSep / MossFormer2 at all. Use a fresh `--out` (the final
  files are rewritten from the work dir, so re-using the same `--out` is also fine and costs nothing).
* `--schedule stage-major`: the FireRed / Qwen3 workers run as persistent servers (each model loaded once per stage
  for all recordings; see "Scheduling"); default `per-recording` (one worker process per recording and set).
* `--no-self-overlap`: optional R3-C constraint (`reattr3.centroid_step_noselfovl`, tol 0.2 s): the centroid step of
  stage 3 never moves a segment onto a speaker who already covers that time. Off by default (not adopted in R3-C:
  +0.12 / −0.02 pp). On 20260909-6_R1 it reduces same-speaker self-overlap from 19.0 s to 5.8 s (24 moves blocked);
  self-overlap that MOSS itself produced is not removed. Toggling it recomputes only stage 3 and its downstream.
* `--allow-downmix`: downmix multichannel input even when its channels are not near-identical (see "Input checks").
* `--no-textgrid`: do not write `<rec>.TextGrid`.
* `--score --ref-dir DIR`: only then is a reference read; `DIR/<rec>.jsonl` (project schema, e.g. `hyps/reference`),
  `DIR/<rec>.json` (`data/refs` format), `DIR/<rec>.TextGrid` or `DIR/<session>/<device>.TextGrid`. Scorer:
  `mtasr.ensemble.score.score_hyps` (the function `scripts/score_systems.py` / `p2score` wrap) → `<out>/score.md`,
  `score.json` (per recording + mean per device + overall).

The run is resumable: each stage writes `<out>/work/<rec>/<stage>/done.json` and is skipped when it exists and is
still valid (see "Cache validity"; delete a stage dir, or its `done.json`, to force a recompute). Logs: `<out>/pipeline.log`,
`logs/phase2/best_system_<out-name>.log`, per stage `<out>/work/<rec>/<stage>/stage.log`.

## Stages

| # | stage dir | what | code (unchanged research module) | venv | GPU |
|---|---|---|---|---|---|
| 0 | `audio` | → 16 kHz mono `audio16k.wav` | `mtasr.data.resample_16k` | `.venv` | – |
| 1 | `moss` | MOSS-Transcribe-Diarize 0.9B, beam 2, max 40000 new tokens, token confidences, whole file in one pass | `mtasr.e2e.moss_transcribe` (CLI, wav-path input) | `envs/moss/venv` | peak 10–12.35 GB (waits for ≥ 14 GB free) |
| 1b | `moss_link` | long-recording fallback only (else no-op): chunked MOSS speakers → Nemotron speakers | `asr_ens.nemolink` (= `asr_ens r6d-link`) | `.venv` | – |
| 2 | `nemotron` | Nemotron-3-Diarization offline, threshold 0.5, ≤ 8 speakers → 10 ms activity (`frames/nemotron3/*.npz`, rttm) | `mtasr.diar.nemotron_run.main` via `mtasr.pipeline.venv_stages` (output root / audio loader re-pointed) | `envs/nemotron_diar/venv` | 0.6 GB |
| 3a | `embed` | ERes2Net-aug (`iic/speech_eres2net_sv_zh-cn_16k-common`) embeddings of every MOSS segment (full / non-overlapped) | `reattr2_anchor.embed_aug` | `.venv` | ≈ 1 GB |
| 3b | `speakers` | **M3** count-guided split/merge + centroid re-attribution m0.05 → **round-4 system** | `diar_guided.m3` (config `M3-diar+c0.05`, = `diar_guided chain`) | `.venv` | – |
| 4a | `asr_seg` | FireRedASR2-AED and Qwen3-ASR-1.7B on (i) non-overlapped segments ≥ 1 s, (ii) overlapped segments ≥ 1 s with one Nemotron speaker alone ≥ 80 %; crops padded 0.2 s | `asr_ens.run_worker`, `asr_ens2.run_worker(..., "ovl80")` → `clean_seg_workers/*` | `envs/fireredasr2/venv`, `envs/qwen3asr/venv` | ≤ 6 GB |
| 4b | `text_rover` | agreement char-ROVER, MOSS weight 1.5 vs FR 1 + QW 1 (`rover3w1.5-L1` + `B-dom80`) → **round-7 system** | `asr_ens2.fuse` + `asr_ens.with_texts` (= `asr_ens2.r7b` for one recording) | `.venv` | – |
| 5a | `fe_extract` | remaining overlapped segments ≥ 1 s (set S): WeSep BSRNN TSE (`envs/wesep_model`, own-speaker enrolment from Nemotron-single-speaker segments, ≤ 40 s) and MossFormer2_SS_16K separation (stream picked by ERes2Net-aug cosine to the enrolment), crops ± 0.3 s | `ovl_retx.cmd_extract` (uses `ovl_tse.enrol_segments`, `tse.wesep`, `separation.mossformer2`) | `.venv` (WeSep source in `envs/wesep_src`, MossFormer2 via `clearvoice`) | ≤ 2 GB |
| 5b | `fe_asr` | FireRed + Qwen3 on raw / tse / sep crops (6 voters) | `ovl_retx.run_asr` | ASR venvs | ≤ 6 GB |
| 5c | `asr_nbest` | FireRed beam 5 / 5-best and Qwen3 beam 5 / 5-best (sum log-probs per hypothesis) on the clean, dom80 and S raw / tse / sep crops; only the decodes `CN-n5` reads are run (no greedy full-vocabulary pass) | `r18.run_one` with the R18 workers `clean_seg_workers/{fireredasr2,qwen3asr}_nbest_worker.py` (unchanged; `r18.DECODES` restricted to `5:5` / `b5n5`) | ASR venvs | ≤ 5.9 GB |
| 5d | `vibevoice` | VibeVoice-ASR v2 (`microsoft/VibeVoice-ASR-HF` rev f22241c, whole file, greedy, loop recovery, repetition penalty 1.05, latent-noise seed 0; = `hyps/vibevoice_asr-v2`) | `mtasr.e2e.vibevoice_asr` (CLI, wav-path input) | `envs/vibevoice/venv` | ≈ 19.5 GB (needs 22 GB free) |
| 5e | `fusion` | default (`nbest_cn`): `r18.build(CN-n5, CN-n5)` = posterior-weighted 5-best confusion networks of FireRed and Qwen3 (and VibeVoice 1-best on S) vs MOSS weight 1.5 (clean + dom80, replaces the stage-4 text) and 3 (S) → **final system**; `--onebest`: weighted char-ROVER, MOSS weight 3 vs the 6 voters + VibeVoice weight 1 (`V7-F2-w3`; VibeVoice speakers mapped onto Nemotron, it abstains on a segment without a mapped VibeVoice segment → the 6-voter vote) → **final system**; with `--no-vibevoice` MOSS w3 vs 6 voters (`v6-F2-w3`) | `r14.a_seg` / `r14.vv_info` (= `r14 a`, `a_build` for one recording), resp. `fe_fusion.seg_outputs`; `ovl_retx.with_texts` | `.venv` | – |

How the research modules are reused: they hard-code the dev layout (`hyps/<system>/<rec>.jsonl`,
`data/ear1_16k/<session>/<dev>.wav`, `results/phase2/...` caches). Each stage therefore runs in its own process
that calls `best_system.bind(ws)`, which re-points those module-level path constants (`HYPS_ROOT`, `WAV16_ROOT`,
`diar_guided.OUT`, `reattr2.EMB_NEW`, `asr_ens.BCACHE`, `ovl_retx.OUT/AUDIO/ASR`, ...) at the recording's work dir,
and then calls the modules' own functions with an internal key `<rec>_audio`. A per-recording `_sandbox/` holds
symlinks in the layout the modules expect (`hyps/<system>` → the stage dirs, `wav16/<rec>/audio.wav` →
`audio16k.wav`). No research file was modified. Note that the new package `mtasr/pipeline/` shadows the legacy module `mtasr/pipeline.py`, so
`mtasr/pipeline/__init__.py` loads that file and re-exports all its names (`write_outputs`, `run`, `read_rttm`, ...),
keeping every existing `import mtasr.pipeline` working. At start-up the pipeline checks that every frozen constant
in `configs/best_system.yaml` marked *(checked)* equals the research module's value and refuses to run otherwise.

## Parameters (`configs/best_system.yaml`, logged into `<out>/config_used.json` and the log)

Text fusion `nbest_cn` (r18 `CN-n5`, both classes; MOSS weights 1.5 / 3) · MOSS beam 2, max new tokens 40000, bf16, confidence on; long-recording fallback above 32 min or on a token-limit hit
(600 s chunks, 30 s overlap, greedy) · Nemotron offline, threshold 0.5 · M3-diar+c0.05: vestigial speaker < 1 % chars,
**Nemotron speakers with ≥ 1.5 % of its speech time counted (`speakers.diar_min_share`, research default 3 %)**,
new speaker = segments with dominant-share ≥ 0.5, centroid margin 0.05, movable segments ≥ 0.6 s non-overlapped,
centroids from segments ≥ 1.5 s · text ROVER: L = 1 s, pad 0.2 s, dom80 = 0.8, weights 1.5 / 1 / 1, k_min 1, worker
batches FR (8, 120 s) / QW (16, 240 s) · fusion: v7 voters (v6 + VibeVoice-ASR v2 weight 1), MOSS weight 3, min 1 s,
crop ± 0.3 s, enrolment ≥ 1 s segments with ≥ 90 % single-speaker frames, ≤ 40 s, TSE windows 10 s + 1 s cross-fade
· VibeVoice: repetition penalty 1.05, loop recovery on, seed 0 · GPU: MOSS waits for ≥ 14 GB free (peak 12.35 GB on
20260909-6_R1), VibeVoice for ≥ 22 GB (peak 19.4 GB), the ASR / TSE workers for ≥ 8 GB.

**M3 merge guard (pre-registered robustness rule, F39; `speakers.merge_guard`).** In the external validation
(`results/phase2/external/results.md`: AISHELL-4 7-speaker and AliMeeting 2–3-speaker sessions) Nemotron counted 6
speakers on two 7-speaker sessions, and M3 then merged a correct MOSS speaker away: on A4-L-R004S06C01 a speaker that
was 99.8 % one real person holding 14 % of the characters (cpCER 8.69 → 35.65). The merge branch of M3 is therefore
guarded (`best_system.m3_guarded`, which calls `diar_guided.m3` unchanged and only undoes merges): a MOSS speaker that
M3 merges because no Nemotron channel matches it is merged only if (a) its ERes2Net-aug centroid has cosine
≥ `min_centroid_cos` = 0.70 with the target speaker's centroid (same voice), or (b) it holds < `stray_char_share` =
1.5 % of the recording's characters (stray-sized); otherwise it keeps its own label. Splits are unchanged. The
threshold was chosen from the four known merges: the one legitimate dev merge (20260915-6_R1, an over-split MOSS
label, S05 → S03: cos **0.824**, 4.0 % of the characters) and the AISHELL ones (A4-L-R004S06C01 S03 → S08: cos
**0.553**, 14.0 %; A4-L-R004S01C01 S07 → S03: cos **0.387**, 1.49 %; A4-L-R004S02C01: no merge — M3 takes no action there, Nemotron's 7th channel holds 1.1 % < `diar_min_share`). Different real AISHELL speakers
reach at most 0.62 against each other, so 0.70 lies between "different people" (≤ 0.62) and the over-split dev case
(0.82). Note: the S01C01 speaker holds 1.49 % of the characters, just under the prescribed 1.5 % stray limit, so the
rule still merges it (kept as pre-registered, not tuned on the outcome; a 1.0 % limit would have kept it). Every
decision (speaker, target, cosine, share) is in `summary.json` (`stages.speakers.info.m3.merge_guard`) and flagged in
`health.md`.

Why `diar_min_share` = 0.015 and not the research 0.03: test-set safety against small real speakers. An audit showed
that 0.01–0.03 give byte-identical dev outputs (so the dev reproduction target is unchanged; verified below) while
0.05 merges away real speakers with 3.3–4 % speech share; a real small speaker between 1.5 and 3 % would be merged at
0.03. The opposite risk is untested: a spurious tiny Nemotron channel (1.5–3.3 % of its speech) could now cause a false
split. A cached speakers stage computed with another value is recomputed automatically (with all later stages).

## Outputs (`<out>/`)

* `<rec>.jsonl` — project schema (`session, device, speaker, start, end, text, confidence, system, provenance`);
  `session`/`device` from the id when it matches `<session>_<D1|R1>`, else `session = <rec>`, `device = ""`.
  `text` is the normalised text of the text steps (as in the dev hyps); `provenance` keeps the research provenance
  (original MOSS label, text before each change) plus `pipeline`, `recording`, `stage_system`.
* `<rec>.rttm` (every segment with positive duration), `<rec>.speakers.txt` (one block per speaker, time-ordered).
* `<rec>.TextGrid` — Praat long-format TextGrid, one IntervalTier per speaker, the layout of the dev references
  (`ear1/<session>/<mic>.TextGrid`). A tier cannot hold overlapping intervals, so same-speaker segments that overlap in
  time are merged into one interval (texts joined in time order; the per-speaker character order is unchanged).
  Round trip verified: the cpCER of the TextGrid re-read with `mtasr.data.load_reference` equals the cpCER of
  `<rec>.jsonl` exactly on all 6 dev recordings (`score.md` reports it whenever `--score` is used).
* `summary.json` — per recording: output system, input audio facts, per stage status / wall time / GPU peak /
  details (MOSS tokens and max-token flag, Nemotron speaker count, M3 action, segment-set sizes, enrolment seconds),
  segment and speaker counts, characters changed by step 4 and by step 5, fallbacks and warnings.
* `health.md` + `summary.json["recordings"][rec]["health"]` — reference-free health diagnostics (see below).
* `work/<rec>/...` — all intermediates (resumable cache), `config_used.json`, `pipeline.log`, `score.md` (if `--score`).

## Robustness, degradation paths and cache validity

* Any number of speakers: Nemotron (≤ 8) decides the count; M3, the enrolment and the fusion code have no fixed
  speaker number (new speakers are named `D<k>`).
* Empty sets never crash: no clean / dom80 segment → empty ASR cache, no worker launched; no remaining overlapped
  segment, or none whose speaker has an enrolment → stages 5a–5c `skipped` and stage 5 keeps the stage-4 text.
* A speaker without usable enrolment (< 1 s of Nemotron-single-speaker segments ≥ 1 s): its overlapped segments are
  not extracted and keep the MOSS text, exactly as R10-A (`ovl_retx.cmd_extract`); logged. (Raw-only voters would be
  equivalent: 2 raw voters can never outweigh MOSS weight 3.)
* **Defined degradation paths** — a failing step never aborts the run; every degradation is listed in
  `summary.json["recordings"][rec]["fallbacks"]` and as a `FALLBACK/DEGRADATION` flag in `health.md`:

| failure | path taken | output system |
|---|---|---|
| MOSS fails / returns nothing | no output for this recording (MOSS is the only text source); other recordings continue | – |
| Nemotron fails or finds no speaker | speaker step = round-2 rule (`reattr2` vestigial split on ERes2NetV2 + ERes2Net-aug centroid moves m0.05, `split+A-raw-cos-m0.05`), no M3; no dom80 set (no single-speaker evidence); stage 5 skipped (no enrolment); flagged `DEGRADED` | final name, clean-segment text steps only |
| ERes2Net-aug embedding OOM above the research module's own 2.5 GB cap (`reattr2_anchor.GPU_CAP_GB`) while the device has room (long MOSS segments, e.g. 4 × 20 s) | the embed stage halves its batch size in-process (4 → 2 → 1; the embedder batches only equal-length crops, so no embedding changes) and records `oom_module_cap`; only an OOM with the device itself full goes to the retry below | unchanged |
| a FireRed / Qwen3 worker fails in stage 4 | text steps 4 and 5 skipped (both need both ASRs) | round-4 system |
| … in stage 5 (`fe_asr`) | stage 5 skipped | round-7 system |
| … in the n-best stage | 1-best fusion | `moss-r14a__V7-F2-w3` |
| WeSep TSE or MossFormer2 crashes | stage 5 on the overlapped segments with the raw-crop voters only (+ VibeVoice) | final name, `DEGRADED` |
| VibeVoice fails (e.g. OOM) | stage 5 with the 6 round-12 voters (1-best) | `moss-fefuse__v6-F2-w3` |
| CUDA out of memory in any GPU stage with the device full (GPU shared with other jobs) | the stage is retried up to `gpu.oom_retries` = 3 times after `gpu.oom_retry_wait_s` = 120 s; then the path above | – |
| a cache file of a stage does not parse (JSON / JSONL / NPZ) or its `done.json` is corrupted | the corrupted files are deleted and the stage recomputed | unchanged |
| multichannel input with non-identical channels | refused (see "Input checks") | – |

  The failures are exercised by `scripts/test_best_system_faults.sh` through the test-only hook
  `BEST_SYSTEM_FAULT=<vibevoice|tse|sep|nemotron|asr:fireredasr2|asr:qwen3asr>` (makes that step fail; an ASR fault
  points the worker at `/bin/false`, i.e. a real non-zero worker exit) and by corrupting cache files.
* **Cache validity.** Every `done.json` stores a hash of the stage's effective parameters (its config section, the
  voter set / text fusion / flags that affect it, the input file's path, size and mtime, the content hash of a
  reused MOSS / VibeVoice file) chained with the hashes (and non-normal result status, e.g. `degraded`) of the stages
  it depends on. When the hash changes the stage and, through the chain, everything downstream is recomputed;
  a `done.json` without a hash (written by an older version) is recomputed. Research-level caches inside a stage (ASR worker
  outputs, embeddings) are additionally signature-checked by the research code itself, so a recomputed stage reuses
  them when its inputs are unchanged.
* **Long recordings (fallback, never active on dev).** MOSS decodes the whole file in one pass with at most 40000
  new tokens; on dev beam-2 generated 13.8 k–24.7 k tokens per 26-min recording (530–950 tokens / min, so the limit
  corresponds to ≈ 42–75 min of meeting speech). If the 16 kHz audio is longer than
  `moss.long_fallback.long_audio_limit_s` (default 1920 s = 32 min; no whole-file decode is attempted) **or** the
  whole-file decode stops at `max_new_tokens`, stage 1 decodes in 600 s chunks with 30 s overlap — the
  `moss__chunk600` mode of `moss_transcribe` (R1-A4: greedy, chunk speakers linked by Hungarian overlap) — and
  stage `moss_link` maps each chunk's speakers onto the Nemotron speakers (`asr_ens.nemolink`, R6-D). Stages 3–5
  then run unchanged. Dev evidence (R6-D): ≈ 2 pp cpCER worse than whole-file decoding on D1. Logged loudly
  (`fallbacks`, `stages.moss.info.long_fallback`, `health.moss_long_fallback_used`, a `health.md` flag;
  `whole_file_hit_max_new_tokens` records a token-limit hit).
  *How to set the threshold*: the stress test `results/phase2/stress/results.md` (another agent; not available when
  this was written) decodes ≈ 52-min files whole. If it shows that whole-file decoding fails by **memory** (OOM)
  before the token limit, set `long_audio_limit_s` just below the longest duration that decoded without OOM (whole
  file is better by ≈ 2 pp whenever it fits). If it fails by the **token limit** (hit at ≈ 42–75 min depending on
  speech density), raising `max_new_tokens` is not validated; keep `long_audio_limit_s` ≈ 40 min so that dense files
  never reach the limit (the automatic fallback after a token-limit hit costs a wasted whole-file decode). If it
  succeeds at 52 min, raise the threshold to ≈ 55 min. The value is a config entry; changing it invalidates only
  stage 1 and downstream.
* M3's minimum Nemotron speech share is `speakers.diar_min_share` (passed to `diar_guided.m3`).

## Input checks

* Multichannel input: the inter-channel correlation is computed on the first `audio.channel_check_s` = 180 s
  (ffmpeg decode at 16 kHz with the original channels); if any pair of channels correlates below
  `audio.min_channel_corr` = 0.9 the recording is **refused** (no downmix, no output, exit code 1): the file may hold
  two devices (e.g. D1 and R1) which must be processed as separate recordings (D1/R1 independence). Split the channels
  into separate files, or pass `--allow-downmix` to force it. Identical-channel stereo (e.g. a mono recording saved as
  stereo) is downmixed as before.
* Informational level checks on the 16 kHz audio (in `health.md`, never changing any output): fraction of clipped
  samples (|x| ≥ 0.999; flag > 0.1 %), RMS and peak level in dBFS (flag RMS < −45 dBFS), DC offset (flag |mean| > 0.01).

## Scheduling

* `per-recording` (default): every stage runs as one process per recording (stages in order; GPU stages one
  recording at a time; CPU stages parallel with `--jobs`). Each FireRed / Qwen3 worker call is a fresh process that
  loads its model: on the 6 dev recordings 120 worker calls (stage-4 ASR 24, stage-5 ASR 36, n-best 60).
* `stage-major`: for each ASR stage the FireRed and Qwen3 workers run as **persistent servers**
  (`mtasr/pipeline/worker_server.py`, in the workers' own venvs) that load each model once and process the jobs of all
  recordings. The research run functions are unchanged; inside the stage processes their `subprocess` module is
  replaced by a shim that hands the worker command to the server; the server calls the unchanged worker `main()`,
  memoises the model loader and restores the attributes the workers mutate (Qwen3 `max_inference_batch_size`,
  `model.generate`), so every job sees the same model state, batches and decoding as a fresh process. The per-job
  "wait until N GB free" checks of the research code are disabled in this mode (the servers already hold their
  memory; the orchestrator waits for `gpu.min_free_gb_servers` = 12 GB before starting a stage's servers).
* Measured on the 6 dev recordings (all ASR worker stages recomputed from scratch, MOSS / VibeVoice reused):
  **identical outputs** (6/6 `moss-r18__compose-insample`) and **all 120 worker caches bit-identical** to the
  per-recording ones (`results/phase2/best_system_sched/stage-major`). Worker overhead (process wall − decode − GPU
  wait = Python start, imports, model load, crop loading), summed over the 120 calls: **694 s per-recording** (idle GPU,
  model loads 329 s) **vs 59 s stage-major** (model loads 21 s) → **≈ 10.6 min saved per 6 recordings (≈ 1.8 min per
  recording, ≈ 30 % of the ASR-worker time, ≈ 6–9 % of a full recording's run time)**. The end-to-end wall clocks of
  this session (stage-major 2,503 s for the three ASR stages of 6 recordings) cannot be compared directly, because
  other agents' jobs shared the GPU throughout and inflated decode times by 1.5–2.5×; the overhead measure is
  independent of that. MOSS, Nemotron, ERes2Net, WeSep / MossFormer2 and VibeVoice still load once per recording
  (their loads are ≈ 5–20 s against minutes of decoding).
* Decision: the saving is real but moderate, so the **default stays `per-recording`**; use `--schedule stage-major`
  for batches of many recordings (outputs are identical).

## Health diagnostics (reference-free; informational, never change any output)

After the outputs are written, a separate uncached step (`_health`, per recording, CPU) computes into
`summary.json["recordings"][rec]["health"]` and `<out>/health.md`: Nemotron / MOSS / final speaker counts and
|Nemotron − MOSS|; M3 action (split / merge / none) and the number of segments M3 relabelled (M3 re-run without its
centroid post-step); number of centroid moves; segment count, summed and union speech duration (and its share of
the audio); characters changed by stage 4 on clean segments, stage 4 on dom80 segments and stage 5 (absolute and as
a fraction of all MOSS characters); same-speaker self-overlap seconds; adjacent same-speaker duplicate texts, echoes
(identical text on an overlapping segment of another speaker), empty-text segments; per-stage wall time and RTF;
whether the long-recording fallback was used and whether the whole-file decode hit the token limit. Each value is
printed next to the dev mean / range from `results/phase2/validation/health_baseline.json` if that file exists, else
from `configs/best_system_health_dev.json` (written from the dev check run by
`scripts/run_best_system.sh health-baseline --out results/phase2/best_system_check`; keys `metrics.<name>.{mean,min,max}`).
Flags (informational, `INFO` / `WARNING`): |Nemotron − MOSS speakers| = 1 (INFO) or ≥ 2 (WARNING); M3 merged a MOSS
speaker holding ≥ 3 % of the characters (WARNING) or a speaker whose centroid is dissimilar to the target's (merged as
stray-sized; WARNING); the merge guard kept a speaker (INFO); a length-independent value outside the dev range (speech
share of the audio, self-overlap share, VibeVoice coverage: WARNING; text-change fractions below the dev range: INFO —
other corpora need fewer edits — above it: WARNING; > 2× the dev maximum: WARNING); total RTF > 2× the dev maximum;
long-recording fallback used; token limit hit; VibeVoice voter not used; every fallback / degradation (with its cause,
e.g. "CUDA OOM, device full (GPU shared with other jobs)" vs "allocation above a module memory cap"). Absolute speaker
counts are no longer range-flagged (they fired on every non-4-speaker recording); absolute counts (seconds,
characters, segments, moves, duplicates) are shown only.

Dev values (6 recordings): Nemotron 4 speakers everywhere; MOSS 4 (5 on 20260915-6_R1); M3 split on 20260909-1_R1
(20 segments) and 20260909-6_D1 (133), merge on 20260915-6_R1 (11); centroid moves 0–111; changed characters
stage 4 clean 1.1–3.4 %, stage 4 dom80 1.2–2.1 %, stage 5 1.0–5.0 % of all characters; self-overlap 0–19 s.

## Dev reproduction (proof of correctness)

Inputs: symlinks `results/phase2/best_system_check_inputs/<session>_<D1|R1>.wav` → `ear1/<session>/<D1|R1>.{WAV,wav}`
(the raw 48 kHz files; the pipeline resamples them itself). MOSS and VibeVoice outputs reused (`--reuse-moss
hyps/moss__beam2 --reuse-vibevoice hyps/vibevoice_asr-v2`; both were also reproduced cold, see 2.), everything else
computed by the pipeline. `scripts/run_best_system.sh compare` checks start, end, text and speaker labels segment by
segment (labels are identical, not only up to a permutation). Final state (all re-run and compared with the final
code and config):

| run dir (`results/phase2/…`) | flags | reproduces | D1 / R1 | result |
|---|---|---|---|---|
| `best_system_check` | (default, `nbest_cn`) | `hyps/moss-r18__compose-insample` | 31.18 / 31.41 | 6/6 IDENTICAL (3,515 segments) |
| `best_system_check_r14` | `--onebest` | `hyps/moss-r14a__V7-F2-w3` | 31.27 / 31.49 | 6/6 IDENTICAL |
| `best_system_check_v6` | `--no-vibevoice` | `hyps/moss-fefuse__v6-F2-w3` | 31.30 / 31.62 | 6/6 IDENTICAL |
| `best_system_check_r7` | `--no-fusion` | `hyps/moss-asrens2__ovldom__B-dom80` | 31.81 / 31.99 | 6/6 IDENTICAL |
| `best_system_check_r4` | `--no-text-steps` | `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` | 32.44 / 32.33 | 6/6 IDENTICAL |

1. Every intermediate is identical to the research caches as well: resampled audio (byte-identical to
   `data/ear1_16k`), Nemotron posteriors, ERes2Net-aug embeddings, round-4 labels, all FireRed / Qwen3 1-best
   outputs on the clean / dom80 sets, round-7 hyps, WeSep / MossFormer2 crops (PCM bit-identical, 1,238 segments × 2),
   stream selections, the 6 voter transcripts, and all 60 n-best caches (beam-5 5-best texts **and** cumulative
   log-probs bit-identical to `results/phase2/r18/asr/`). No nondeterminism was observed in any model on this machine.
2. **Cold run** on the shortest dev recording, 20260909-6_R1 (25.8 min) → `results/phase2/best_system_cold/`: the
   fresh MOSS beam-2 decode equals `hyps/moss__beam2` exactly (899 segments incl. confidences) and the fresh
   VibeVoice-ASR v2 decode equals `hyps/vibevoice_asr-v2` exactly (412 segments); the round-14 output is identical to
   `hyps/moss-r14a__V7-F2-w3`. Wall time: round-12 part 18 min 31 s in one cold command (MOSS 866 s, Nemotron 5 s,
   embeddings 15 s, M3 0.4 s, stage-4 ASR 40 s, TSE + separation 64 s, stage-5 ASR 119 s); VibeVoice 374 s (load 20 s +
   decode 351 s under GPU contention; 234 s on dev); n-best stage 241 s on this recording → **full cold run of the
   default system ≈ 28.7 min** (≈ 26.5 min on an idle GPU).
3. **n-best stage**: only the beam-5 decodes are run (`r18.DECODES` restricted to FireRed `5:5`, Qwen3 `b5n5`), so the
   greedy full-vocabulary log-softmax pass of the R18 Qwen3 worker (the 12.4 GB peak) is never executed: peak
   ≤ 5.9 GB over all 60 worker calls (beam batches ≤ 2 crops / 40 s as in R18). The 1-best voters of the round-14
   path are the existing 1-best caches, unchanged. Extra wall time 216–377 s per recording (mean 254 s; the 377 s
   recording ran while other jobs shared the GPU), i.e. ≈ +4 min rather than the expected +7 min, because the beam-3
   and greedy decodes of R18 are not needed for `CN-n5`.

## External sessions (merge guard and embed fix; `results/phase2/best_system_external_guard/`)

Re-run of stages 3–5 (`--onebest`, i.e. the round-14 system the external validation used) on the six external
sessions from a copy of the external run's caches (`results/phase2/external/run_full`; MOSS, Nemotron, VibeVoice
reused), references only for scoring. "Before" = round 14 as reported in `results/phase2/external/results.md`.

| session | MOSS beam 2 alone | before (round 14) | after (merge guard, embed fix) | what changed |
|---|---|---|---|---|
| A4-L-R004S06C01 | 8.69 | 34.44 | **7.19** | guard kept S03 (14.0 %, cos 0.553 < 0.70); 7 speakers, DER 15.83 → 2.60 |
| A4-L-R004S01C01 | 16.95 | 17.65 | 17.65 | S07 (1.49 % < 1.5 %, cos 0.387) still merged as stray-sized (flagged WARNING) |
| A4-L-R004S02C01 | 18.79 | 18.79 (embed OOM → MOSS fallback) | **18.15** | embed batch 4 → 2 after OOM above the 2.5 GB module cap (22.7 GB free); full chain runs; M3 no action |
| ALI-R8008-M8017 | 6.56 | 5.83 | 5.83 | unchanged (no M3 action) |
| ALI-R8009-M8024 | 4.23 | 3.73 | 3.73 | unchanged |
| ALI-R8009-M8027 | 4.67 | 4.14 | 4.14 | unchanged |
| mean AISHELL-4 (3) | 14.81 | 23.63 | **14.33** | |
| mean all 6 | 9.98 | 14.10 | **9.45** | |

No session is worse; the dev reproduction of all five systems stays byte-identical with the guard enabled (the
only dev merge, 20260915-6_R1 S05 → S03, has cos 0.824 and is kept). The guard is therefore the default.

## Synthetic robustness tests (`results/phase2/best_system_synth*`, inputs in `results/phase2/best_system_synth_inputs/`)

| input | what it tests | result |
|---|---|---|
| `short_stereo44k.wav` (50 s excerpt, stereo, 44.1 kHz, no `_D1/_R1` suffix) | short file, format, id | 3 speakers (Nemotron 3, MOSS 3, M3 split+merge), 7 segments; no usable enrolment (< 1 s) → stages 5a–5b `skipped`, fusion keeps the round-7 text; `device` = "" |
| `excerpt3min_48k.flac` (3 min, stereo, 48 kHz FLAC) | format, 3 speakers | 3 / 3 / 3 speakers, 52 segments, 20 overlapped segments fused with 7 voters (VibeVoice covers 85 %) |
| `three_sessions_9min.wav` (3 × 3 min of the three sessions = 12 different people) | many speakers | MOSS 9 speakers, Nemotron 5, final 5 (M3 merges); health flags `|Nemotron − MOSS| = 4`; one speaker without enrolment → its 3 segments keep the MOSS text |
| `near_silence20s.wav` (20 s pink noise) | empty sets | MOSS returns no segment → M3 not applicable → output = empty MOSS system (fallback logged), no crash |
| `three_sessions_9min.wav` with a test-only config (limit 5 min, 240 s chunks) | long-recording fallback | whole-file decode not attempted, 3 chunks, chunk speakers linked to 5 Nemotron speakers, stages 3–5 unchanged; flagged `LONG-RECORDING FALLBACK USED` in log, `summary.json` and `health.md` |

## Runtime per 26-min recording (RTX 5090, GPU otherwise idle)

MOSS beam-2 7.4–15.2 min (442–911 s on dev, peak 10–12.35 GB) + VibeVoice-ASR v2 ≈ 3–4.3 min (175–257 s, peak
19.4 GB; saved by `--no-vibevoice`) + n-best stage ≈ 3.6–6.3 min (216–377 s, ≤ 5.9 GB; saved by `--onebest`) + all other
stages ≈ 3–3.7 min (Nemotron 5 s, embeddings 11–14 s, stage-4 ASR 40–63 s, extraction 29–64 s, stage-5 ASR 73–119 s)
→ **≈ 18–29 min per recording (RTF ≈ 0.7–1.1)** with the default schedule.

## Portability (`scripts/setup_best_system.sh`, `envs/manifest/`)

* `envs/manifest/<venv>.freeze.txt` — exact package pins (`uv pip freeze`) and Python version of the six venvs used
  (`main` = `.venv`, `moss`, `nemotron_diar`, `fireredasr2`, `qwen3asr`, `vibevoice`); `envs/manifest/models.json` —
  every model (repo id, revision, local path, size and sha256 of every file: MOSS 1.83 GB, Nemotron 0.40 GB,
  VibeVoice 16.67 GB, MossFormer2 0.67 GB, FireRedASR2-AED 4.73 GB, Qwen3-ASR 4.70 GB, ERes2Net-aug, ERes2NetV2 (only
  for the Nemotron-failure path), WeSep `bsrnn_ecapa_vox1`) and the commits of the cloned sources (MOSS, wesep,
  wespeaker). Written by `.venv/bin/python -m mtasr.pipeline.manifest write`.
* `scripts/setup_best_system.sh` (default `--dry-run`): prints every command that recreates the venvs from the pins
  (`uv venv` + `uv pip install` with an explicit PyPI / CUDA-12.8 index), clones the sources at their commits and
  downloads every model at its revision; `--install` executes them but never touches an existing venv / model dir;
  `--check [--quick]` verifies the current installation against the manifest (sha256, or sizes only).

## Tests

* `scripts/test_best_system_quick.sh [out]` — fast regression test: the full default pipeline, cold, on a 3-min dev
  excerpt (`tests/best_system/excerpt3min_48k.flac` = 20260909-1_R1 300–480 s, stereo 48 kHz FLAC; 3 speakers,
  52 segments, 20 overlapped segments fused), compared segment by segment with
  `tests/best_system/expected/excerpt3min_48k.jsonl`; fails on any difference and also on a degraded run (any
  fallback). Stage compute ≈ 6–7 min (quick2: MOSS 54 s, Nemotron 5 s, embeddings 14 s, stage-4 ASR 49 s,
  extraction 25 s, stage-5 ASR 83 s, n-best 164 s, VibeVoice ≈ 1 min); on the shared GPU of this session the two
  runs took 17–31 min wall because VibeVoice waited for 22 GB free and stages were retried after OOMs caused by other
  jobs. Two independent cold runs (`results/phase2/best_system_tests/quick1`, `quick2`) gave identical outputs:
  **QUICK TEST PASSED**. `--update` stores a
  new expected output after an intended change.
* `scripts/test_best_system_faults.sh [base]` — on the same file (base run reused), one case per failure, each on a
  copy of the base work dir; every case must exit 0 (except the refusal), produce an output and record the expected
  degradation in `summary.json`:

| case | injected | expected path | result |
|---|---|---|---|
| `vibevoice_oom` | `BEST_SYSTEM_FAULT=vibevoice` | 6 voters, 1-best → `moss-fefuse__v6-F2-w3` | PASS |
| `tse_crash` / `sep_crash` | WeSep `extract` / MossFormer2 `_separate_window` raise | raw-crop voters on S (CD n-best unchanged) | PASS / PASS |
| `nemotron_fail` | `BEST_SYSTEM_FAULT=nemotron` | round-2 vestigial split + centroids, no dom80, no stage 5 | PASS |
| `qwen3_worker_fail` | Qwen3 worker = `/bin/false` (non-zero exit) | text steps skipped → round-4 system | PASS |
| `corrupt_cache` | truncated ASR cache JSON + garbage `done.json` | both stages recomputed; output identical to the base run | PASS |
| `two_devices` | 60 s stereo file with D1 / R1 of 20260909-1 as the two channels | refused (min inter-channel correlation 0.008), no output, exit 1 | PASS |
| `param_change` | `diar_min_share` 0.015 → 0.02 in a config copy | `speakers` and all downstream stages recomputed (hash), nothing upstream | PASS |

  Result: **8 passed, 0 failed**; in `corrupt_cache` the recomputed output is identical to the base run (`results/phase2/best_system_tests/faults*`).
* Manifest check: `scripts/setup_best_system.sh --check` (full sha256 of 29.8 GB of model files, 6 venv pin lists,
  4 source commits): INSTALLATION OK on this machine; `--dry-run` prints the full recreation recipe.

## Known limits

* Eligibility of the external models must be checked for the evaluation: MOSS-Transcribe-Diarize (OpenMOSS),
  Nemotron-3-Diarization (OpenMDW 1.1), ERes2Net-aug (ModelScope 3D-Speaker), FireRedASR2-AED and Qwen3-ASR-1.7B
  (Apache-2.0), WeSep BSRNN `bsrnn_ecapa_vox1` (trained on VoxCeleb1, English) and MossFormer2_SS_16K (WSJ0-2mix
  style). If FireRed / Qwen3 are not eligible use `--no-text-steps` (round 4); if only the separation models are not,
  use `--no-fusion` (round 7).
* External validation (`results/phase2/external/results.md`; AISHELL-4 7-speaker, first 30 min, and AliMeeting
  2–3-speaker sessions, channel 0): the text steps transfer (round 4 → 7 improves 5/5 recordings, round 7 → 12 4/5)
  while the VibeVoice voter is null there (round 12 → 14 ± 0.03), so `--no-vibevoice` is a safe cost saver. The
  speaker-count step (M3) was harmful on 2 of the 2 AISHELL sessions where it acted (fixed by the merge guard, see
  above; results under "External sessions"). Absolute numbers on AISHELL-4 / AliMeeting are in-domain for MOSS and
  Nemotron (both list these corpora in their training data; MOSS reproduces their transcription conventions) and do
  not predict new-domain performance.
* All dev evidence comes from 3 sessions (4–5 speakers, 26 min, Mandarin gaming chat, two microphones). Nemotron gave
  exactly 4 speakers on every dev recording; its counting with 2–3 or ≥ 5 main speakers is untested on real data (the
  pipeline handles any count up to 8 without error, see the synthetic tests).
* The 40000-token limit and the 32-min whole-file limit (above): the chunked fallback is ≈ 2 pp worse (R6-D) and was
  only exercised on a synthetic 9-min file with a test config.
* VibeVoice-ASR v2 alone is far worse than MOSS (63 / 51 cpCER) and only acts as a 7th voter; where it has no
  segment mapped onto the anchor speaker's Nemotron speaker it abstains and the vote is the 6-voter vote (on dev it
  covers 34–84 % of the fused segments). If its stage fails, stage 5 falls back to the 6 voters (logged).
* `diar_min_share` 0.015 (above): the risk of a false split from a tiny spurious Nemotron channel is untested.
* Health flags are heuristics against a 6-recording baseline (all dev recordings have 4 Nemotron speakers, so any
  other count is flagged); only length-independent metrics are range-checked.
* Outputs depend on the exact model snapshots and library versions in the venvs (bit-exact reproduction was verified
  on this machine only).

