# NVIDIA diarizers on ear1 (Nemotron-3-Diarization) + Kalda multi-speaker embeddings check

All DER / overlap numbers below are **dev analysis (reference-aware, ORACLE)**: references are used only
for scoring, never for producing the outputs. No training. D1 and R1 are processed and scored independently.
Outputs (shared layout for `mtasr/ensemble/diar_guided.py`):
`results/phase2/diar_guided/rttm/{nemotron3,nemotron3_stream}/<rec>.rttm` and
`results/phase2/diar_guided/frames/{nemotron3,nemotron3_stream}/<rec>.npz` (`t0`=0, `hop`=0.01,
`probs` float32 [T,K] sigmoid posteriors of the K channels that are active at least once, `speakers` = `spk<channel>`
matching the RTTM; per-recording `<rec>.meta.json` with timing). Machine-readable: `nvidia_results.csv`.

## 1. What ran / what did not

| model | status | licence | how loaded |
|---|---|---|---|
| `nvidia/Nemotron-3-Diarization` offline (`nemotron3`) | **ran**, 6/6 recordings | OpenMDW 1.1 (commercial + non-commercial; not gated) | Transformers-native `AutoModelForAudioFrameClassification` + `AutoProcessor` (card snippet), no `trust_remote_code` |
| `nvidia/Nemotron-3-Diarization` streaming (`nemotron3_stream`) | **ran**, 6/6 | same | card's Transformers streaming loop, `processor.set_streaming_mode("low_latency")` (1.04 s latency) |
| `nvidia/diar_streaming_sortformer_4spk-v2.1` (`sortformer_v21`) | **not run** (by rule) | CC-BY-NC-4.0 ("other" on HF) | needs NeMo (`.nemo` checkpoint only, no Transformers port); NeMo was not needed for Nemotron and the card asks for Python >= 3.12 + `nemo-toolkit[asr]` (heavy), so skipped. Would also be capped at 4 speakers (20260915-6 has 5). |
| Kalda et al. IS2025 multi-speaker embeddings | **unavailable: no pretrained checkpoint** | repo has **no licence file** | see section 5 |

Install facts: venv `envs/nemotron_diar/venv` (uv, Python 3.11.x), torch 2.9.1+cu128, torchaudio 2.9.1+cu128,
transformers 5.27.1 (first PyPI line with native `nemotron3_diarization`; checkpoint config was written with
5.18.0.dev0), accelerate 1.16.0, soundfile 0.14.0, pyannote.metrics 4.3.0. Checkpoint: HF `model.safetensors`
(~100 M params, fp32), revision of 2026-11-10. Audio: `data/ear1_16k/<session>/<mic>.wav` (the project's 16 kHz mono
resample, `mtasr.data.WAV16_ROOT`).

Inference settings (from the card / config, nothing tuned):
* offline: whole recording in one forward; the model chunks internally with CHUNK_LEN 340, RIGHT_CONTEXT 40, FIFO 40,
  SPKCACHE 264, UPDATE_PERIOD 300 (80 ms frames, 30.4 s buffer).
* streaming low_latency: CHUNK 9, RIGHT_CONTEXT 4, FIFO 264, SPKCACHE 264, UPDATE 222.
* binarisation = card's `processor.extract_speaker_dict` rule: sigmoid > 0.5, no median filter / min duration / padding.
  Output frame rate 10 ms (logits are upsampled from 80 ms encoder frames inside the model).

GPU cost (RTX 5090, shared): offline 1.9–2.1 s inference per 26-min recording (~0.2 GPU-min total for 6 recordings,
plus ~1.5 s model load each), peak 0.57 GB allocated. Streaming 80–102 s per recording (~9.0 GPU-min total, mostly
per-chunk Python overhead at 2,200 steps), peak 0.40 GB. All runs well under the 6 GB cap.

## 2. Headline: device macro (unweighted mean over the 3 sessions), dev/ORACLE
DER = pyannote.metrics via `mtasr.evaluate.compute_der` (collar 0.25, overlap scored), all in %.
Overlap recall = share of reference overlapped time (>= 2 ref speakers, 10 ms grid, no collar) where the system has
>= 2 speakers active; overlap precision = share of the system's >= 2-speaker time that is reference overlap.
MOSS is rescored with the same code from `hyps/moss_transcribe_diarize` and reproduces 26.65 / 28.99.

| system | device | DER | miss | FA | confusion | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | D1 | 26.65 | 16.65 | 3.27 | 6.74 | 34.39 | 84.31 |
| moss_transcribe_diarize | R1 | 28.99 | 14.63 | 4.85 | 9.51 | 39.41 | 79.07 |
| nemotron3 | D1 | 25.93 | 21.34 | 2.16 | 2.42 | 29.76 | 90.35 |
| nemotron3 | R1 | 27.48 | 22.96 | 1.88 | 2.64 | 27.09 | 90.54 |
| nemotron3_stream | D1 | 26.53 | 21.74 | 2.22 | 2.58 | 29.04 | 90.19 |
| nemotron3_stream | R1 | 29.85 | 23.57 | 1.88 | 4.40 | 26.12 | 89.81 |


**Nemotron-3 offline: 25.93 (D1) / 27.48 (R1) vs MOSS 26.65 / 28.99** (-0.72 / -1.51 pp). Error profile is very
different: confusion drops from 6.7 / 9.5 to 2.4 / 2.6 %, but miss is higher (21–23 % vs 15–17 %) and overlap recall is
lower (30 / 27 % vs 34 / 39 %), with higher overlap precision (90 %). It is better than MOSS on the hard session
20260909-6 (40.97 vs 49.13 D1, 44.24 vs 51.52 R1, mostly confusion 6.6 vs 17.7 / 20.6) and worse on 20260915-6
(24.26 vs 18.44 D1, 25.83 vs 22.67 R1, extra miss). Streaming (1.04 s) costs +0.6 / +2.4 pp (R1 20260909-6 confusion
6.7 -> 11.6).

## 3. Comparison with DiariZen (`diarizen_v2`, partial: 4/6 recordings existed at scoring time)
Same 2 sessions (20260909-1, 20260909-6) only:

| system | device | DER | miss | FA | confusion | ovl_recall |
|---|---|---|---|---|---|---|
| diarizen_v2 | D1 | 34.58 | 12.95 | 5.85 | 15.78 | 45.37 |
| diarizen_v2 | R1 | 36.00 | 14.43 | 6.30 | 15.28 | 39.71 |
| moss_transcribe_diarize | D1 | 30.75 | 16.11 | 4.78 | 9.86 | 37.38 |
| moss_transcribe_diarize | R1 | 32.15 | 12.89 | 7.16 | 12.10 | 46.12 |
| nemotron3 | D1 | 26.77 | 20.16 | 3.10 | 3.50 | 32.50 |
| nemotron3 | R1 | 28.30 | 21.91 | 2.68 | 3.71 | 30.43 |
| nemotron3_stream | D1 | 27.54 | 20.63 | 3.19 | 3.73 | 31.50 |
| nemotron3_stream | R1 | 31.49 | 22.57 | 2.66 | 6.27 | 29.46 |


## 4. Per-recording table (dev/ORACLE)

| system | recording | DER | miss | FA | confusion | n_ref_spk | n_hyp_spk | ref_ovl_s | hyp_ovl_s | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | 20260909-1_D1 | 12.38 | 7.46 | 2.88 | 2.04 | 4 | 4 | 200.86 | 103.48 | 42.65 | 82.79 |
| nemotron3 | 20260909-1_D1 | 12.57 | 11.60 | 0.54 | 0.43 | 4 | 4 | 200.86 | 64.33 | 30.62 | 95.60 |
| nemotron3_stream | 20260909-1_D1 | 12.49 | 11.56 | 0.47 | 0.46 | 4 | 4 | 200.86 | 62.92 | 29.79 | 95.10 |
| diarizen_v2 | 20260909-1_D1 | 12.85 | 8.00 | 1.08 | 3.77 | 4 | 3 | 200.86 | 82.18 | 37.22 | 90.98 |
| moss_transcribe_diarize | 20260909-1_R1 | 12.78 | 6.69 | 2.47 | 3.62 | 4 | 4 | 200.86 | 116.47 | 44.62 | 76.96 |
| nemotron3 | 20260909-1_R1 | 12.36 | 11.09 | 0.52 | 0.75 | 4 | 4 | 200.86 | 66.18 | 31.35 | 95.15 |
| nemotron3_stream | 20260909-1_R1 | 12.53 | 10.98 | 0.58 | 0.97 | 4 | 4 | 200.86 | 64.47 | 30.33 | 94.49 |
| diarizen_v2 | 20260909-1_R1 | 17.20 | 10.33 | 3.05 | 3.82 | 4 | 3 | 200.86 | 63.12 | 27.01 | 85.95 |
| moss_transcribe_diarize | 20260909-6_D1 | 49.13 | 24.76 | 6.68 | 17.68 | 4 | 4 | 461.56 | 199.17 | 32.10 | 74.38 |
| nemotron3 | 20260909-6_D1 | 40.97 | 28.72 | 5.66 | 6.58 | 4 | 4 | 461.56 | 196.93 | 34.38 | 80.57 |
| nemotron3_stream | 20260909-6_D1 | 42.59 | 29.70 | 5.90 | 6.99 | 4 | 4 | 461.56 | 191.22 | 33.21 | 80.16 |
| diarizen_v2 | 20260909-6_D1 | 56.31 | 17.91 | 10.62 | 27.78 | 4 | 3 | 461.56 | 347.56 | 53.52 | 71.08 |
| moss_transcribe_diarize | 20260909-6_R1 | 51.52 | 19.09 | 11.84 | 20.59 | 4 | 4 | 461.56 | 338.13 | 47.61 | 64.99 |
| nemotron3 | 20260909-6_R1 | 44.24 | 32.72 | 4.84 | 6.68 | 4 | 4 | 461.56 | 166.45 | 29.50 | 81.81 |
| nemotron3_stream | 20260909-6_R1 | 50.46 | 34.15 | 4.74 | 11.56 | 4 | 4 | 461.56 | 162.82 | 28.59 | 81.03 |
| diarizen_v2 | 20260909-6_R1 | 54.81 | 18.52 | 9.54 | 26.74 | 4 | 3 | 461.56 | 331.28 | 52.40 | 73.01 |
| moss_transcribe_diarize | 20260915-6_D1 | 18.44 | 17.72 | 0.24 | 0.48 | 5 | 4 | 392.21 | 116.36 | 28.41 | 95.75 |
| nemotron3 | 20260915-6_D1 | 24.26 | 23.70 | 0.30 | 0.26 | 5 | 4 | 392.21 | 100.37 | 24.28 | 94.89 |
| nemotron3_stream | 20260915-6_D1 | 24.52 | 23.95 | 0.27 | 0.30 | 5 | 4 | 392.21 | 99.24 | 24.12 | 95.30 |
| moss_transcribe_diarize | 20260915-6_R1 | 22.67 | 18.11 | 0.23 | 4.33 | 5 | 5 | 392.21 | 107.00 | 25.99 | 95.28 |
| nemotron3 | 20260915-6_R1 | 25.83 | 25.06 | 0.29 | 0.48 | 5 | 4 | 392.21 | 84.57 | 20.41 | 94.67 |
| nemotron3_stream | 20260915-6_R1 | 26.57 | 25.59 | 0.32 | 0.66 | 5 | 4 | 392.21 | 81.16 | 19.43 | 93.90 |


Speaker counts: Nemotron hypothesises 4 speakers on every recording (offline and streaming). It is exact on 20260909-1
and 20260909-6 (4 ref) and under-counts 20260915-6 by one (5 ref; the 5th is the < 1 % backchannel speaker). MOSS: 4/4/4
(D1), 4/4/5 (R1). DiariZen v2: 3 on all 4 scored recordings.

### Threshold sensitivity (dev/ORACLE, NOT used for the outputs; device macros)
Re-binarising the saved posteriors (channels kept = those active at 0.5, so a channel only above 0.3 would be
missed; thr 0.5 reproduces the RTTM exactly). A lower threshold trades miss for FA and raises overlap recall; the
best value is reference-selected, so it is only a pointer for the downstream consumer of `probs`:

| system | device | DER | miss | FA | confusion | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|
| nemotron3@thr0.3 | D1 | 25.07 | 16.99 | 5.29 | 2.80 | 40.39 | 84.65 |
| nemotron3@thr0.3 | R1 | 26.56 | 17.51 | 5.48 | 3.58 | 39.35 | 81.76 |
| nemotron3@thr0.4 | D1 | 25.03 | 18.95 | 3.26 | 2.82 | 35.16 | 87.89 |
| nemotron3@thr0.4 | R1 | 26.45 | 20.16 | 3.04 | 3.25 | 32.98 | 86.37 |
| nemotron3@thr0.5 | D1 | 25.93 | 21.34 | 2.16 | 2.42 | 29.76 | 90.35 |
| nemotron3@thr0.5 | R1 | 27.48 | 22.96 | 1.88 | 2.64 | 27.09 | 90.54 |
| nemotron3@thr0.6 | D1 | 27.48 | 24.04 | 1.66 | 1.78 | 24.50 | 91.26 |
| nemotron3@thr0.6 | R1 | 29.15 | 26.21 | 1.25 | 1.69 | 21.68 | 91.90 |
| nemotron3_stream@thr0.3 | D1 | 25.73 | 16.89 | 5.95 | 2.90 | 40.77 | 84.02 |
| nemotron3_stream@thr0.3 | R1 | 29.46 | 17.29 | 6.75 | 5.42 | 39.20 | 80.68 |
| nemotron3_stream@thr0.4 | D1 | 25.77 | 19.18 | 3.64 | 2.95 | 34.84 | 87.27 |
| nemotron3_stream@thr0.4 | R1 | 29.01 | 20.11 | 3.70 | 5.19 | 32.68 | 85.20 |
| nemotron3_stream@thr0.5 | D1 | 26.53 | 21.74 | 2.22 | 2.58 | 29.04 | 90.19 |
| nemotron3_stream@thr0.5 | R1 | 29.85 | 23.57 | 1.88 | 4.40 | 26.12 | 89.81 |
| nemotron3_stream@thr0.6 | D1 | 28.11 | 24.64 | 1.53 | 1.94 | 23.60 | 91.60 |
| nemotron3_stream@thr0.6 | R1 | 32.18 | 28.15 | 1.11 | 2.92 | 19.88 | 92.36 |

## 5. Kalda et al. (Interspeech 2025) "Diarization-Guided Multi-Speaker Embeddings"
Repository (now `github.com/joonaskalda/multi-speaker-embedding`, the old URL redirects; last push 2025-11-11):
files are only `README.md`, `environment.yml`, `requirements.txt`, `train_segmentation.py`, `train_embeddings.py`,
`joint_model.png`. **No GitHub releases or tags, no checkpoint links in the README** (its inference example loads
`"path/to/model.ckpt"`, to be produced by the training scripts), and no Hugging Face model by the author or under
the paper's name. **No licence file** (GitHub reports licence = none), so even the code is all-rights-reserved by
default. Using it would require training a WavLM+LSTM segmentation model and the embedding model on VoxCeleb +
diarization corpora (+ MUSAN/RIR) with a forked pyannote (`joonaskalda/pyannote-audio@dgmse`, torch 2.2), which is out
of scope (no training). Stopped on this item: no embeddings extracted, `results/phase2/diar_guided/emb/kalda/` not
created, no quality number.

## 6. Limits / notes
* Raw card post-processing only (threshold 0.5, no smoothing); the posteriors are saved so the consumer can choose.
* Nemotron's miss (~21–23 %) is the dominant error. Part of this may be reference-side: TextGrid utterances include
  within-utterance pauses (the card evaluates on forced-alignment references for this reason), which inflates miss
  for any frame-accurate system. MOSS's segment-level timestamps behave more like the references.
* Speakers are Sortformer arrival-order channels per recording (spk0 = first speaker to talk), independent between
  D1 and R1 and between modes.
* Streaming frames: last frame of each recording is dropped by the model's last-chunk handling (T = expected - 1).
* Files: worker `mtasr/diar/nemotron_run.py`, evaluator `mtasr/diar/nvidia_eval.py` (run with `.venv`), launcher
  `scripts/run_nemotron_diar.sh [offline|stream|all]` (waits for >= 8 GB free GPU, one recording per process, cached),
  logs `logs/phase2/nemotron_offline.log`, `logs/phase2/nemotron_stream.log` (20260909-1_D1 offline was a manual
  first run; its meta is in `frames/nemotron3/20260909-1_D1.meta.json`).
