# R7 — more / stronger voters for the clean-segment char-ROVER (R7-A) and the overlapped extension (R7-B)

## Summary and verdicts (pre-registered rule: family LOSO ≤ 32.22 / 32.22 on both tracks, no recording worse than the adopted best by > 0.3 pp)

| experiment | LOSO D1 / R1 | worst recording vs adopted | verdict |
|---|---|---|---|
| R7-A F1 rover3 {MOSS 1.5, FR or QW, Step-Audio-2} (2 configs) | 32.36 / 32.27 | 20260909-1_D1 +0.73 | NOT ADOPTED |
| R7-A F2 k-of-n against MOSS over {FR, QW, SA (, SV)} (4) | 32.39 / 32.30 | 20260909-1_D1 +0.69 | NOT ADOPTED |
| R7-A F3 CER-rank weights (4; per-fold ranks) | 32.28 / 32.19 | 20260909-1_D1 +0.31 | NOT ADOPTED (D1 over by 0.06, worst +0.31) |
| **R7-B** adopted rule also on overlapped segments with a ≥ 80 % single dominant Nemotron speaker ({dom80, dom90}) | **31.81 / 31.99** | 20260915-6_R1 −0.02 (every recording better or equal) | **ADOPT** → `hyps/moss-asrens2__ovldom__B-dom80` (LOSO picks dom80 in all 3 folds, so LOSO = in-sample) |

New best: `moss-asrens2__ovldom__B-dom80`: D1 **31.81** (28.88 / 47.51 / 19.05), R1 **31.99** (27.90 / 53.06 / 15.01);
speaker-agnostic CER 33.08 / 31.14 (adopted 33.46 / 31.32); CER_ovl 36.91 / 35.10 (adopted 37.31 / 35.33);
labels, times and DER unchanged. Re-scored with `scripts/score_systems.py` (`scored/`): identical.

## Interpretation

**Models.** Only one of the three candidate voters could run within the brief's limits. FireRedASR2-LLM has 18.9 GB of
weights, above the 10 GB cap. Kimi-Audio-7B-Instruct needs 19.5 GB for its bf16 LLM alone, above the 20 GB GPU cap. Step-Audio-2-mini
(Apache-2.0) ran on all 584 clean segments: 7.1 min of decoding, RTF 0.15, peak 16.9 GB. It is a **much weaker voter on
this data**: pooled clean-segment CER 45.9 vs MOSS 25.5, FR 28.5, QW 29.9, SenseVoice 35.2. Two reasons. (i) 5 greedy
repetition loops; one 2 s segment emits 「研究」 128 times. These alone add about 11 pp pooled. Excluding them by a reference-free
length flag (SA chars > 2 × MOSS chars + 10; `sa_loops.json`) gives 34.8, level with SenseVoice. (ii) It switches into a dialect mode (`<四川>` on 49 of 112 segments of
20260909-1_R1) and paraphrases game jargon (B小 → 必修二, 拱门 → 过门). This is the same domain failure F20 described,
but stronger. It is close to MOSS only on 20260915-6_R1 (17.8 vs 16.9). The decoding was the official example's (greedy,
fresh GenerationConfig) and was fixed before scoring. No repetition penalty was added afterwards.

**R7-A: adding a weak voter dilutes the agreement signal.** Replacing either partner in the adopted pair with SA
(F1) gives changes with ORACLE accuracy 0.50–0.51, against 0.56 for FR+QW. This is a coin flip and loses 0.5–0.7 pp on
20260909-1, where MOSS leads most. F2 with SA as a third voter: `2of3` changes more characters (879) at lower accuracy
(0.53). `3of3` and `3of4` (unanimity among the other voters) are more precise (0.58–0.59, net −58 / −98 window errors).
Because they demand more agreement, they fire less, and in-sample they tie the adopted config: 32.24 / 32.19 vs 32.19 / 32.13.
F3: the CER ranks were identical in every fold (MOSS > FR > QW > SV > SA), so the weights did not depend on the fold.
`V5-lin` reproduces the adopted cpCER in-sample (32.22 / 32.12). Its LOSO composite loses 20260909-1_D1 by 0.31 pp,
because the fold that holds out 20260909-1 selects `V5-lin` and `V5-lin` changes 290 characters there at accuracy 0.48.
None of the 10 R7-A configs beats the adopted one on both tracks in-sample. The R7 hypothesis ("more voters raise the
precision and count of correct agreements") holds only for unanimity rules, and only on precision. Their count of
correct changes drops, so the net effect is flat. A useful extra voter must be roughly as accurate as FR/QW and
independent of them. Step-Audio-2-mini is neither on this data.

**R7-B: the clean-segment rule transfers to Nemotron-dominated overlapped segments.** About 80 % of the remaining
error is in overlapped segments. 477 of the 1725 overlapped anchor segments ≥ 1 s have a single active Nemotron
speaker on ≥ 80 % of their frames (only 115 at ≥ 90 %). On 447 of the 477 (94 %) the dominant Nemotron speaker is the
segment's own Hungarian-mapped speaker; all 30 mismatches are on 20260909-6. On these segments the FR+QW agreement
rule changes 710 more characters than the adopted system (on the added segments only), with ORACLE accuracy 0.52–0.65 per recording
(306 / 194 segments improved / worsened over the whole system vs 155 / 112 for the adopted one). The gain is −0.38 / −0.14 pp
in-sample, LOSO identical. It is spread over all six recordings: 20260915-6_D1 −0.63, 20260909-6_R1 −0.35, 20260909-6_D1 −0.25,
20260909-1_D1 −0.24, 20260909-1_R1 −0.04, 20260915-6_R1 −0.02. The ≥ 90 % control is smaller (32.18 / 32.08) because it
covers only a quarter of the segments. It is not more accurate: 0.47–0.79 on 13–33 segments per recording. The 0.8
threshold was fixed before scoring, and dom80 wins every fold. A MOSS "overlapped" segment is often overlapped only at
its edges. When Nemotron sees one speaker for ≥ 80 % of it, the crop is effectively clean speech with a short tail
from another speaker. The edge words of that tail are what the 0.2 s pad and the overlap mark were guarding against, and
the agreement rule rarely acts on them. This is the first text-level gain on overlapped segments (F23 had closed only
label-level operations).

**Caveats.** Three sessions only. Gain −0.38 / −0.14, and the R1 part is small (two of three R1 recordings within
−0.04). The adopted rule is unchanged, only its segment set grows, but the dominance threshold is one more choice
(two-config family). FireRedASR2-AED and Qwen3-ASR are the same external models as in R6-B: open Apache-2.0 weights,
benchmark eligibility unverified. If they are not eligible, the fallback is still the round-4 system (32.44 / 32.33).


## Adopted best (comparison point)

| recording | cpCER | CER |
|---|---|---|
| 20260909-1_D1 | 29.12 | 29.62 |
| 20260909-1_R1 | 27.94 | 29.08 |
| 20260909-6_D1 | 47.76 | 47.91 |
| 20260909-6_R1 | 53.41 | 46.45 |
| 20260915-6_D1 | 19.68 | 22.84 |
| 20260915-6_R1 | 15.03 | 18.44 |

## Install facts and GPU

| model (priority) | HF repo @ revision | licence | weights | status | why / facts |
|---|---|---|---|---|---|
| 1. FireRedASR2-LLM | `FireRedTeam/FireRedASR2-LLM` @ 2c5e0f41 | Apache-2.0 | 18.87 GB (Qwen2-7B-Instruct 15.2 GB + encoder/adapter `model.pth.tar` 3.6 GB); vLLM port `vllm/FireRedASR2-LLM-vllm` 33.5 GB | **SKIPPED** | > 10 GB weight cap of the brief (checked via the HF API, not downloaded) |
| 2. Step-Audio-2-mini | `stepfun-ai/Step-Audio-2-mini` @ e36fdd5d | Apache-2.0 | 16.6 GB downloaded (LLM + audio encoder; `token2wav/` 1.2 GB excluded — not needed for text output) | **RAN** | venv `envs/stepaudio2/venv` (python 3.11, torch 2.9.1+cu128, transformers 4.49.0 as pinned by the Step-Audio2 README, librosa 0.11.0); weights `envs/models/Step-Audio-2-mini` (HF download 30 s); worker `mtasr/ensemble/clean_seg_workers/stepaudio2_worker.py` (chat template + mel front-end copied from github.com/stepfun-ai/Step-Audio2 `stepaudio2.py` / `utils.py`; official ASR system prompt 「请记录下你所听到的语音内容。」, greedy, max 256 new tokens, batch 1, bf16, SDPA attention); output begins with a language/dialect tag (`<中文>`, `<四川>`, `<上海>` …) which is stripped and kept in the cache's `confidence` field |
| 3. Kimi-Audio-7B-Instruct | `moonshotai/Kimi-Audio-7B-Instruct` @ 9a82a84c | MIT (Qwen2.5-derived parts Apache-2.0) | 42.6 GB repo; text path needs the LLM 19.5 GB bf16 + Whisper-large-v3 encoder 3.1 GB + `THUDM/glm-4-voice-tokenizer` | **SKIPPED** | the LLM alone is 19.5 GB in bf16, so a text-only load exceeds the ≤ 20 GB GPU budget before activations; the HF modeling code (`modeling_moonshot_kimia.py`) imports flash-attn (requirements pin flash_attn 2.7.4 / torch 2.6) — not attempted |
| reused | FireRedASR2-AED, Qwen3-ASR-1.7B, SenseVoice-Small | Apache-2.0 / Apache-2.0 / FunASR model licence | cached R6-B outputs on the clean set; FireRed + Qwen3 re-run on the R7-B dominated-overlap crops | | |


| model | set | kind | runs | segs | audio_min | decode_min | process_min | RTF | peak_alloc_gb |
|---|---|---|---|---|---|---|---|---|---|
| stepfun-ai/Step-Audio-2-mini | clean | smoke | 1 | 8 | 0.40 | 0.06 | 0.15 | 0.15 | 16.74 |
| stepfun-ai/Step-Audio-2-mini | clean | full | 6 | 584 | 46.23 | 7.11 | 7.49 | 0.15 | 16.90 |
| FireRedTeam/FireRedASR2-AED | ovl80 | full | 6 | 477 | 43.68 | 0.98 | 1.62 | 0.02 | 5.88 |
| Qwen/Qwen3-ASR-1.7B | ovl80 | full | 6 | 477 | 43.68 | 0.31 | 0.79 | 0.01 | 5.56 |

## Speaker-agnostic CER on the clean-segment set (ORACLE/dev; anchor segments overlapping no other segment, ≥ 1 s; reference chars in the segment's time span; MOSS = anchor beam2 text)

| group | n_seg | ref_chars | MOSS | FR | QW | SV | SA |
|---|---|---|---|---|---|---|---|
| 20260909-1 D1 | 139 | 3008 | 25.57 | 33.01 | 34.51 | 41.26 | 51.99 |
| 20260909-1 R1 | 112 | 2522 | 21.93 | 28.27 | 30.49 | 37.19 | 66.26 |
| 20260909-6 D1 | 128 | 1496 | 45.39 | 45.86 | 48.40 | 51.87 | 68.45 |
| 20260909-6 R1 | 105 | 1227 | 39.45 | 36.76 | 39.36 | 47.92 | 47.51 |
| 20260915-6 D1 | 51 | 2429 | 19.14 | 19.56 | 20.05 | 25.48 | 32.28 |
| 20260915-6 R1 | 49 | 2577 | 16.88 | 17.66 | 17.77 | 19.56 | 17.81 |
| 20260909-1 pooled | 251 | 5530 | 23.91 | 30.85 | 32.68 | 39.40 | 58.50 |
| 20260909-6 pooled | 233 | 2723 | 42.71 | 41.76 | 44.33 | 50.09 | 59.02 |
| 20260915-6 pooled | 100 | 5006 | 17.98 | 18.58 | 18.88 | 22.43 | 24.83 |
| all D1 | 318 | 6933 | 27.59 | 31.07 | 32.44 | 38.02 | 48.64 |
| all R1 | 266 | 6326 | 23.27 | 25.59 | 27.03 | 32.09 | 42.89 |
| all pooled | 584 | 13259 | 25.53 | 28.46 | 29.86 | 35.19 | 45.89 |

Voter ranks used by F3 (1 = best): all: {'MOSS': 1, 'FR': 2, 'QW': 3, 'SV': 4, 'SA': 5}; train(-20260909-1): {'MOSS': 1, 'FR': 2, 'QW': 3, 'SV': 4, 'SA': 5}; train(-20260909-6): {'MOSS': 1, 'FR': 2, 'QW': 3, 'SV': 4, 'SA': 5}; train(-20260915-6): {'MOSS': 1, 'FR': 2, 'QW': 3, 'SV': 4, 'SA': 5}

## R7-A families

#### F1 rover3 with the new model: in-sample, all configs (cpCER %, per recording; changes vs the round-4 text anchor; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-fr+sa | 32.36 | 32.27 | 33.65 | 31.49 | 29.85 | 28.46 | 47.51 | 53.49 | 19.70 | 14.86 | 0.73 | 283 | 617 | 126/101 | -18 | 0.51 |
| F1-qw+sa | 32.46 | 32.32 | 33.76 | 31.54 | 29.69 | 28.59 | 47.86 | 53.53 | 19.82 | 14.84 | 0.65 | 295 | 683 | 113/127 | 4 | 0.50 |

Config specs (MOSS weight, voter weights, k_min): `F1-fr+sa` = 1.5, {FR: 1, SA: 1}, 1; `F1-qw+sa` = 1.5, {QW: 1, SA: 1}, 1

#### F1 rover3 with the new model: LOSO composite (`hyps/moss-asrens2__f1__loso`)

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F1-fr+sa | 29.85 | 29.12 | 0.73 | 30.35 | 29.62 | 80 | 186 | 29 | 36 | 26 |
| 20260909-1_R1 | F1-fr+sa | 28.46 | 27.94 | 0.52 | 29.58 | 29.08 | 57 | 131 | 23 | 24 | 13 |
| 20260909-6_D1 | F1-fr+sa | 47.51 | 47.76 | -0.25 | 47.75 | 47.91 | 52 | 100 | 27 | 15 | -18 |
| 20260909-6_R1 | F1-fr+sa | 53.49 | 53.41 | 0.08 | 46.64 | 46.45 | 38 | 68 | 17 | 10 | -13 |
| 20260915-6_D1 | F1-fr+sa | 19.70 | 19.68 | 0.02 | 22.85 | 22.84 | 33 | 72 | 18 | 9 | -21 |
| 20260915-6_R1 | F1-fr+sa | 14.86 | 15.03 | -0.17 | 18.26 | 18.44 | 23 | 60 | 12 | 7 | -5 |

LOSO mean: **D1 32.36 / R1 32.27** (adopted 32.22 / 32.22); worst recording vs adopted +0.73 pp → **NOT ADOPTED**.

#### F2 k-of-n against MOSS: in-sample, all configs (cpCER %, per recording; changes vs the round-4 text anchor; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2-2of3 | 32.33 | 32.22 | 33.62 | 31.42 | 29.81 | 28.47 | 47.56 | 53.37 | 19.62 | 14.81 | 0.69 | 344 | 879 | 145/115 | -60 | 0.53 |
| F2-3of3 | 32.27 | 32.21 | 33.55 | 31.42 | 29.35 | 28.22 | 47.73 | 53.56 | 19.73 | 14.86 | 0.28 | 197 | 365 | 97/69 | -58 | 0.58 |
| F2-2of4 | 32.46 | 32.30 | 33.73 | 31.52 | 29.98 | 28.55 | 47.61 | 53.40 | 19.78 | 14.97 | 0.86 | 414 | 1244 | 157/159 | -19 | 0.51 |
| F2-3of4 | 32.24 | 32.19 | 33.49 | 31.40 | 29.45 | 28.26 | 47.62 | 53.56 | 19.63 | 14.75 | 0.33 | 264 | 535 | 125/82 | -98 | 0.59 |

Config specs (MOSS weight, voter weights, k_min): `F2-2of3` = 1.5, {FR: 1, QW: 1, SA: 1}, 2; `F2-3of3` = 2.5, {FR: 1, QW: 1, SA: 1}, 3; `F2-2of4` = 1.5, {FR: 1, QW: 1, SA: 1, SV: 1}, 2; `F2-3of4` = 2.5, {FR: 1, QW: 1, SA: 1, SV: 1}, 3

#### F2 k-of-n against MOSS: LOSO composite (`hyps/moss-asrens2__f2__loso`)

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F2-2of3 | 29.81 | 29.12 | 0.69 | 30.30 | 29.62 | 95 | 276 | 32 | 41 | 18 |
| 20260909-1_R1 | F2-2of3 | 28.47 | 27.94 | 0.53 | 29.57 | 29.08 | 75 | 209 | 29 | 31 | 10 |
| 20260909-6_D1 | F2-3of4 | 47.62 | 47.76 | -0.14 | 47.77 | 47.91 | 43 | 81 | 22 | 8 | -25 |
| 20260909-6_R1 | F2-3of4 | 53.56 | 53.41 | 0.15 | 46.66 | 46.45 | 34 | 53 | 16 | 4 | -17 |
| 20260915-6_D1 | F2-3of3 | 19.73 | 19.68 | 0.04 | 22.88 | 22.84 | 24 | 46 | 15 | 6 | -19 |
| 20260915-6_R1 | F2-3of3 | 14.86 | 15.03 | -0.17 | 18.27 | 18.44 | 18 | 46 | 10 | 6 | -6 |

LOSO mean: **D1 32.39 / R1 32.30** (adopted 32.22 / 32.22); worst recording vs adopted +0.69 pp → **NOT ADOPTED**.

#### F3 CER-rank weights: in-sample, all configs (cpCER %, per recording; changes vs the round-4 text anchor; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F3-V4-lin | 32.29 | 32.17 | 33.57 | 31.37 | 29.49 | 28.19 | 47.71 | 53.51 | 19.68 | 14.82 | 0.37 | 283 | 604 | 127/96 | -74 | 0.56 |
| F3-V4-inv | 32.27 | 32.21 | 33.55 | 31.42 | 29.35 | 28.22 | 47.73 | 53.56 | 19.73 | 14.86 | 0.28 | 197 | 365 | 97/69 | -58 | 0.58 |
| F3-V5-lin | 32.22 | 32.12 | 33.50 | 31.33 | 29.43 | 27.98 | 47.57 | 53.38 | 19.67 | 14.99 | 0.31 | 366 | 950 | 163/126 | -99 | 0.55 |
| F3-V5-inv | 32.25 | 32.21 | 33.51 | 31.41 | 29.33 | 28.24 | 47.73 | 53.62 | 19.68 | 14.78 | 0.31 | 231 | 436 | 111/71 | -86 | 0.60 |

Config specs (MOSS weight, voter weights, k_min): `F3-V4-lin` = 4, {FR: 3, QW: 2, SA: 1}, 1; `F3-V4-inv` = 1, {FR: 0.5, QW: 0.333333, SA: 0.25}, 1; `F3-V5-lin` = 5, {FR: 4, QW: 3, SA: 1, SV: 2}, 1; `F3-V5-inv` = 1, {FR: 0.5, QW: 0.333333, SA: 0.2, SV: 0.25}, 1

#### F3 CER-rank weights: LOSO composite (`hyps/moss-asrens2__f3__loso`)

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F3-V5-lin | 29.43 | 29.12 | 0.31 | 29.94 | 29.62 | 99 | 290 | 41 | 43 | -9 |
| 20260909-1_R1 | F3-V5-lin | 27.98 | 27.94 | 0.04 | 29.11 | 29.08 | 77 | 205 | 35 | 25 | -25 |
| 20260909-6_D1 | F3-V5-inv | 47.73 | 47.76 | -0.03 | 47.87 | 47.91 | 35 | 62 | 18 | 8 | -16 |
| 20260909-6_R1 | F3-V5-inv | 53.62 | 53.41 | 0.20 | 46.66 | 46.45 | 29 | 43 | 15 | 3 | -16 |
| 20260915-6_D1 | F3-V5-lin | 19.67 | 19.68 | -0.01 | 22.83 | 22.84 | 37 | 109 | 20 | 11 | -24 |
| 20260915-6_R1 | F3-V5-lin | 14.99 | 15.03 | -0.04 | 18.39 | 18.44 | 33 | 105 | 13 | 16 | 7 |

LOSO mean: **D1 32.28 / R1 32.19** (adopted 32.22 / 32.22); worst recording vs adopted +0.31 pp → **NOT ADOPTED**.

F3 fold weights identical to the all-session weights in every fold; selections {'20260909-1': 'F3-V5-lin', '20260909-6': 'F3-V5-inv', '20260915-6': 'F3-V5-lin'}.

## R7-B overlapped segments with a dominant Nemotron speaker

Adopted system reproduced exactly on the clean set before extension (mismatching segments per recording: {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}).

#### R7-B: in-sample, all configs (cpCER %, per recording; changes vs the round-4 text anchor; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-dom80 | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | -0.02 | 637 | 1546 | 306/194 | -244 | 0.58 |
| B-dom90 | 32.18 | 32.08 | 33.40 | 31.28 | 29.21 | 27.87 | 47.83 | 53.30 | 19.49 | 15.07 | 0.09 | 400 | 980 | 184/130 | -123 | 0.56 |

#### R7-B: LOSO composite (`hyps/moss-asrens2__ovldom__loso`)

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | B-dom80 | 28.88 | 29.12 | -0.24 | 29.36 | 29.62 | 123 | 341 | 59 | 43 | -53 |
| 20260909-1_R1 | B-dom80 | 27.90 | 27.94 | -0.04 | 29.08 | 29.08 | 120 | 269 | 56 | 40 | -32 |
| 20260909-6_D1 | B-dom80 | 47.51 | 47.76 | -0.25 | 47.64 | 47.91 | 109 | 232 | 55 | 28 | -39 |
| 20260909-6_R1 | B-dom80 | 53.06 | 53.41 | -0.35 | 45.91 | 46.45 | 106 | 199 | 48 | 26 | -49 |
| 20260915-6_D1 | B-dom80 | 19.05 | 19.68 | -0.63 | 22.24 | 22.84 | 99 | 293 | 55 | 23 | -78 |
| 20260915-6_R1 | B-dom80 | 15.01 | 15.03 | -0.02 | 18.42 | 18.44 | 80 | 212 | 33 | 34 | 7 |

LOSO mean: **D1 31.81 / R1 31.99** (adopted 32.22 / 32.22); worst recording vs adopted -0.02 pp → **ADOPT**.

#### R7-B: ORACLE accuracy of the changes on the added overlapped segments only (vs the adopted system)

| cfg | recording | n_added_segs | o_improved | o_worse | o_equal | o_net | o_changed | O_acc |
|---|---|---|---|---|---|---|---|---|
| B-dom80 | 20260909-1_D1 | 66 | 21 | 11 | 5 | -22 | 94 | 0.62 |
| B-dom80 | 20260909-1_R1 | 77 | 22 | 17 | 8 | -9 | 96 | 0.55 |
| B-dom80 | 20260909-6_D1 | 87 | 27 | 6 | 14 | -26 | 109 | 0.62 |
| B-dom80 | 20260909-6_R1 | 103 | 25 | 17 | 16 | -25 | 118 | 0.61 |
| B-dom80 | 20260915-6_D1 | 76 | 35 | 14 | 11 | -55 | 182 | 0.65 |
| B-dom80 | 20260915-6_R1 | 68 | 21 | 17 | 9 | -4 | 111 | 0.52 |
| B-dom90 | 20260909-1_D1 | 14 | 3 | 4 | 2 | 1 | 23 | 0.48 |
| B-dom90 | 20260909-1_R1 | 13 | 2 | 1 | 2 | -4 | 14 | 0.64 |
| B-dom90 | 20260909-6_D1 | 33 | 8 | 5 | 3 | 1 | 39 | 0.49 |
| B-dom90 | 20260909-6_R1 | 27 | 5 | 4 | 3 | -1 | 21 | 0.52 |
| B-dom90 | 20260915-6_D1 | 15 | 7 | 1 | 2 | -18 | 31 | 0.79 |
| B-dom90 | 20260915-6_R1 | 13 | 4 | 3 | 0 | 1 | 16 | 0.47 |

## Verdicts (rule: family LOSO ≤ 32.22 / 32.22 and no recording worse than the adopted best by > 0.3 pp)

| experiment | LOSO_D1 | LOSO_R1 | worst_rec_delta | verdict |
|---|---|---|---|---|
| F1 rover3 with the new model | 32.36 | 32.27 | 0.73 | NOT ADOPTED |
| F2 k-of-n against MOSS | 32.39 | 32.30 | 0.69 | NOT ADOPTED |
| F3 CER-rank weights | 32.28 | 32.19 | 0.31 | NOT ADOPTED |
| R7-B dominated-overlap extension | 31.81 | 31.99 | -0.02 | ADOPT |

## Pre-registration (verbatim, written before scoring)


Adopted best (the comparison point): `hyps/moss-asrens__cleanrover__rover3w1.5-L1` — D1 32.19 / R1 32.13 in-sample,
family LOSO 32.22 / 32.22; per recording D1 29.12 / 47.76 / 19.68, R1 27.94 / 53.41 / 15.03.
Text anchor for all voting: `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` (labels, times unchanged; only text).

**Adoption rule (every family):** a config replaces the adopted best only if its family-LOSO cpCER (shared parameters
across D1/R1; held-out session = both devices; selection on the other two sessions by mean D1+R1 cpCER over their 4
recordings, ties → grid order) is ≤ 32.22 on D1 **and** ≤ 32.22 on R1, **and** no recording of the LOSO composite is
worse than the adopted best's in-sample per-recording cpCER by > 0.3 pp. The adopted config is not a member of any
family. Families are fixed here; no config is added after seeing results.

## Voters
MOSS = anchor text (beam2). FR = FireRedASR2-AED (cached R6-B), QW = Qwen3-ASR-1.7B (cached R6-B), SV = SenseVoice-Small
(cached R6-B), SA = **Step-Audio-2-mini** (new; chat interface with the official ASR instruction
"请记录下你所听到的语音内容。", greedy, bf16; leading language/dialect tag such as `<中文>` stripped). All on exactly the
R6-B crops: anchor segments overlapping no other anchor segment, ≥ 1 s, ± 0.2 s pad (584 segments).
Not run: **FireRedASR2-LLM** (HF `FireRedTeam/FireRedASR2-LLM`, Apache-2.0, but 18.9 GB of weights incl. Qwen2-7B-Instruct
> the 10 GB cap); **Kimi-Audio-7B-Instruct** (MIT/Apache, but the LLM alone is 19.5 GB bf16 + Whisper-large-v3 encoder +
GLM-4-voice tokenizer > the 20 GB GPU cap; modeling code expects flash-attn). So "new model A" = SA and there is no
model B; where the brief's family needs a 4th non-MOSS voter, SV is used.

Voting = `asr_ens.vote` (char ROVER on the MOSS backbone, Levenshtein star alignment, weighted plurality per slot and
gap, ties → MOSS, a non-MOSS winner needs ≥ k_min supporting voters; self-tested equal to `seg_fusion.rover`).
Min segment length L = 1 s throughout.

## R7-A families
- **F1** rover3, MOSS w 1.5 vs two voters including the new model (k_min 1): `F1-fr+sa`, `F1-qw+sa` (2 configs).
- **F2** MOSS w = k − 0.5 vs all other voters (each 1.0), k_min = k (a change needs ≥ k voters on the same alternative
  and net support k above MOSS's own voters): `F2-2of3` {FR,QW,SA} k=2; `F2-3of3` {FR,QW,SA} k=3; `F2-2of4`
  {FR,QW,SA,SV} k=2; `F2-3of4` {FR,QW,SA,SV} k=3 (4 configs).
- **F3** rank weights (fixed rule): voters ranked by pooled speaker-agnostic CER on the clean-segment set (R3-D
  time-window target, ≥ 1 s); rank 1 = best. `lin`: w = n + 1 − rank; `inv`: w = 1 / rank; k_min 1, ties → MOSS.
  Voter sets V4 = {MOSS, FR, QW, SA}, V5 = V4 + SV. Configs `F3-V4-lin`, `F3-V4-inv`, `F3-V5-lin`, `F3-V5-inv` (4).
  The rank uses references: in-sample rows use all three sessions; in the LOSO composite each fold's ranks come
  from its two training sessions only (configs rebuilt per fold), so the held-out session never informs its weights.

## R7-B overlapped extension
Adopted rule `rover3w1.5` {MOSS 1.5, FR, QW} applied to the clean ≥ 1 s segments (as adopted) **plus** anchor segments
that overlap another anchor segment, last ≥ 1 s, and have a single dominant Nemotron-3 speaker: share of the segment's
10 ms frames on which exactly one Nemotron speaker is active (posterior > 0.5, offline frames
`results/phase2/diar_guided/frames/nemotron3/`) ≥ 0.8 (`B-dom80`, the config) or ≥ 0.9 (`B-dom90`, the control). FR
and QW transcribe the new crops (same pad 0.2). The dominant speaker is not required to match the segment's own
speaker (as specified). Family = {B-dom80, B-dom90}; same adoption rule.

## Reported
In-sample and LOSO per family and per recording; changed characters; speaker-agnostic CER of the output; ORACLE change
accuracy (asr_ens.oracle_changes, dev only); per-model speaker-agnostic CER on the clean-segment set per session
(dev). Official scorer (`scripts/score_systems.py`) re-scores the LOSO composites and best configs.


