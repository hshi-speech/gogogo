# mt-asr — speaker-attributed Chinese conversational ASR on EAR-1

Research code for **speaker-attributed ASR** ("who said what") on EAR-1, a set of far-field recordings of Mandarin
multi-party conversations with heavy overlap (two devices per session: `D1`, `R1`). The final system is a
**MOSS-anchored multi-stage ensemble**. It keeps the end-to-end MOSS-Transcribe-Diarize output as the anchor and
corrects speaker labels and text only where independent systems agree.

Metric: cpCER (concatenated minimum-permutation character error rate), averaged over the 3 dev sessions.

| system | D1 cpCER | R1 cpCER |
|---|---|---|
| best cascade (DOVER-Lap + SenseVoice) | 57.88 | 54.74 |
| MOSS-Transcribe-Diarize alone (greedy) | 38.72 | 37.83 |
| **this pipeline (round 18, in-sample)** | **31.18** | **31.41** |

Leave-one-session-out (LOSO): 31.21 (D1) / 31.44 (R1). Per-recording numbers, LOSO results, DER and caveats are in
[`BEST_SYSTEM_D1.md`](BEST_SYSTEM_D1.md) and [`BEST_SYSTEM_R1.md`](BEST_SYSTEM_R1.md). There are only three dev
sessions, so treat the gains as provisional.

## Pipeline

1. **MOSS-Transcribe-Diarize 0.9B**, frozen, beam search 2, whole recording in one pass. Output: speaker-labelled
   segments (the anchor).
2. **Nemotron-3-Diarization**, run independently, gives per-speaker activity at 10 ms.
3. **Count-guided split/merge (M3).** The MOSS speakers are aligned to the Nemotron speakers. Unmatched MOSS speakers
   are merged into another speaker, and unmatched Nemotron speakers become new speakers.
4. **Centroid re-attribution.** ERes2Net-aug speaker embeddings. A non-overlapped segment moves to another speaker's
   centroid only if it beats its own by a cosine margin of 0.05.
5. **Confusion-network ROVER.** FireRedASR2-AED and Qwen3-ASR-1.7B each re-decode the segments as 5-best lists. MOSS
   text changes only where both systems agree against it. This step covers clean segments and overlapped segments
   that have one dominant speaker.
6. **7-voter multi-front-end fusion** on the remaining overlapped segments. The voters are FireRed and Qwen3, each run
   on three versions of the audio (raw, WeSep target-speaker extraction, MossFormer2 separation), plus VibeVoice-ASR
   as the 7th voter. A weighted character ROVER is used, with MOSS at weight 3.

Labels and times come from steps 1–4. Steps 5–6 change text only. Each stage is documented in
[`docs/best_system_pipeline.md`](docs/best_system_pipeline.md).

## Running it

```bash
scripts/setup_best_system.sh               # dry run: print what would be installed
scripts/setup_best_system.sh --check       # verify venvs + model checksums against envs/manifest/ (--quick = sizes only)
scripts/setup_best_system.sh --install     # create missing venvs / download missing models

scripts/run_best_system.sh --wav <wav files or dir> --out <out dir>
scripts/run_best_system.sh --wav <dir> --out <dir> --score --ref-dir <reference dir>   # also score
```

Each recording gets `<rec>.jsonl` (segments with speaker, start, end and text), `<rec>.TextGrid`, and a
`health.md` with sanity flags.

Fallback flags give smaller systems when a component is not available:

| flag | system | D1 / R1 cpCER |
|---|---|---|
| (default) | round 18, n-best confusion networks | 31.18 / 31.41 |
| `--onebest` | round 14, 1-best voters | 31.27 / 31.49 |
| `--no-vibevoice` | round 12, 6-voter fusion | 31.30 / 31.62 |
| `--no-fusion` | round 7, no step 6 | 31.81 / 31.99 |
| `--no-text-steps` | round 4, labels only (steps 1–4) | 32.44 / 32.33 |

Other options: `--jobs N`, `--reuse-moss <hyps dir>`, `--allow-downmix` (two-device stereo is refused by default),
and `--no-textgrid`. Recordings longer than 32 min are decoded in 600 s chunks and linked through Nemotron.

## Requirements

- Linux and one NVIDIA GPU of RTX 5090 class with **≥ 24 GB**. Peak use is about 19.5 GB (VibeVoice). A 26-min
  recording takes about 27 min on an idle RTX 5090.
- Python 3.11 with `uv`. The main venv is `.venv` (`pyproject.toml`, `requirements.txt`). Each external model has its
  own venv under `envs/<name>/venv`. Exact pins are in `envs/manifest/*.freeze.txt`.
- **Model weights are not in this repository.** `envs/manifest/models.json` lists repo id, revision and sha256 for
  every file. The pipeline expects the weights in the Hugging Face cache (`~/.cache/huggingface/hub`), the
  ModelScope cache (`~/.cache/modelscope/hub`), and `envs/models/` / `envs/wesep_model/`. It also expects
  third-party source checkouts at `envs/moss/src`, `envs/fireredasr2/src` and `envs/wesep_src/`. Paths in the
  manifest assume the repository is cloned at `~/mt-asr`. `setup_best_system.sh --install` creates all of these.
- **Data is not included.** The EAR-1 dev recordings and references were kept under `ear1/<session>/<mic>.{wav,TextGrid}`,
  with 16 kHz copies in `data/ear1_16k/` and JSON references in `data/refs/`. Research outputs go to `hyps/` and
  `results/`. The packaged pipeline itself needs only `--wav` and, for scoring, `--ref-dir`.

### External models and licences

| model | role | licence |
|---|---|---|
| MOSS-Transcribe-Diarize (OpenMOSS) | anchor E2E transcription + diarization | Apache-2.0 |
| Nemotron-3-Diarization (NVIDIA) | speaker activity / count | OpenMDW 1.1 |
| FireRedASR2-AED | ROVER / fusion voter | Apache-2.0 |
| Qwen3-ASR-1.7B | ROVER / fusion voter | Apache-2.0 |
| ERes2Net / ERes2NetV2 (3D-Speaker, ModelScope) | speaker embeddings | Apache-2.0 |
| WeSep BSRNN (`bsrnn_ecapa_vox1`) | target-speaker extraction | Apache-2.0 |
| MossFormer2_SS_16K | blind separation | Apache-2.0 |
| VibeVoice-ASR (Microsoft) | 7th fusion voter | MIT |

The following were used only in closed experiments and are **not** part of the pipeline: DiariZen (CC BY-NC),
USEF-TSE (CC BY-NC) and the NOTSOFAR CSS models (CC BY 4.0). Check each model's licence before any use.

## Repository layout

```
mtasr/        Python package: e2e (MOSS, VibeVoice, ...), diarization, ensemble (all experiment steps),
              pipeline (packaged best system, manifest), frontend, asr, data, metrics, textnorm
scripts/      run / setup / scoring scripts (run_best_system.sh, setup_best_system.sh, score_systems.py, ...)
configs/      pipeline config (best_system.yaml), health baseline, Phase-1 configs
docs/         pipeline description and per-topic reports
envs/manifest pinned package lists and model checksums
results/phase2/<topic>/   pre-registrations (PREREG.md) and summary tables (results.md / *.csv) of each experiment
```

## Experiment ledger

- [`EXPERIMENT_LEDGER.md`](EXPERIMENT_LEDGER.md): every experiment, chronologically, with its pre-registered
  decision rule and outcome.
- [`BEST_SYSTEM_D1.md`](BEST_SYSTEM_D1.md), [`BEST_SYSTEM_R1.md`](BEST_SYSTEM_R1.md): the current best system per
  track, how to reproduce it, and its history.
- [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md): what did not work and why.
- [`NEXT_EXPERIMENTS.md`](NEXT_EXPERIMENTS.md): open ideas.

## What did not work (short list)

Details are in [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).

- Cascades (VAD/diarization + Paraformer / SenseVoice / Whisper): about 55–68 cpCER, far behind E2E MOSS.
  Separation or TSE front-ends feeding a cascade never helped (F1).
- Uniform-vote fusion over many systems (F3). Replacing MOSS text with any single front-end + ASR (F28). Searching
  the fusion space directly (F36).
- Re-clustering MOSS speakers with embeddings (F8). Moving labels of *overlapped* segments (F23). DiariZen or SOND as
  the label source (F22, F38).
- Reference-free selection among MOSS decodes (F13, F21). MOSS confidence gating (F10).
- Homophone correction (F17), hotword biasing (F32), text-LLM arbitration (F37), and weaker or LLM-decoder ASR voters
  (F26, F30).
- Separation / extraction systems as complete self-segmented pipelines (F40).
