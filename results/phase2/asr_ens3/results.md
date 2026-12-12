# R8 — FireRedASR2-LLM as a stronger voter (R8-A) and front-ends for the auxiliary components (R8-B)

## Summary and verdicts (pre-registered rule: family LOSO ≤ 31.81 / 31.99 on both tracks, no recording worse than the adopted best by > 0.3 pp)

| experiment | in-sample D1 / R1 | family LOSO D1 / R1 | worst recording vs adopted (LOSO) | verdict |
|---|---|---|---|---|
| R8-A F1 rover3w1.5 {FireRed-LLM, Qwen3} | 31.88 / 32.07 | 31.88 / 32.07 | 20260909-1_D1 +0.37 | NOT ADOPTED |
| R8-A F2 2-of-3 / 3-of-3 {FireRed-AED, FireRed-LLM, Qwen3} against MOSS | 2of3 31.84 / 32.07; **3of3 31.75 / 31.97** | 31.98 / 32.19 (the fold holding out 20260909-1 picks 2of3) | 20260909-1_D1 +0.68 | NOT ADOPTED |
| R8-A F3 rover3w1.5 {FireRed-LLM, FireRed-AED} | 31.93 / 32.13 | 31.93 / 32.13 | 20260909-1_D1 +0.76 | NOT ADOPTED |
| R8-B B1a Nemotron-3 on wpe10 | 31.65 / 32.03 | 31.81 / 32.00 (folds: swap, raw, swap) | +0.02 | NOT ADOPTED (R1 over by 0.01) |
| R8-B B1b Nemotron-3 on peaknorm | 31.84 / 32.78 | = adopted (raw every fold) | — | NO CHANGE (swap never chosen) |
| R8-B B2 ERes2Net-aug centroid embeddings from wpe10 | 31.75 / 32.06 | = adopted (raw every fold) | — | NO CHANGE |
| R8-B B3a FireRed-AED + Qwen3 crops from wpe10 | 31.87 / 32.09 | = adopted (raw every fold) | — | NO CHANGE |
| R8-B B3b FireRed-AED + Qwen3 crops from peaknorm | 31.81 / 31.95 | 31.88 / 32.01 (folds: swap, raw, raw) | 20260909-1_D1 +0.19 | NOT ADOPTED |

**The adopted best `moss-asrens2__ovldom__B-dom80` (31.81 / 31.99) stays.** Nothing in R8 passes the rule. Official
re-scoring with `scripts/score_systems.py` (`scored/`) gives the same numbers.

## Interpretation

**FireRedASR2-LLM installs and runs, but on this data it is not a stronger voter.** The already-installed `fireredasr2s`
package supports the LLM variant, so nothing new was installed. Weights are 18.9 GB, the download took 42 s, and
install plus smoke test took about 10 min. Decoding was the model default (beam 3, repetition penalty 3.0) in bf16, peak
17.3 GB. The 1,061 crops took 11.3 min of decoding (14.3 min with model loads). No segment hit the length guard, no
segment tripped the reference-free loop flag, and no output was empty. On the adopted segment set (dev) the speaker-agnostic CER is:

| set (pooled over 6 recordings) | MOSS | FireRed-AED | Qwen3 | FireRed-LLM |
|---|---|---|---|---|
| clean (584 seg) | 25.53 | 28.46 | 29.86 | 28.71 |
| ovl80 (477 seg) | 30.81 | 32.60 | 33.50 | 32.59 |
| both | 28.25 | 30.59 | 31.73 | 30.71 |
| both, 20260909-1 / 20260909-6 / 20260915-6 | 26.38 / 46.02 / 21.94 | 33.84 / 45.80 / 22.13 | 34.97 / 46.86 / 23.32 | 34.01 / 45.48 / 22.41 |

FireRed-LLM is level with FireRed-AED (+0.1 pooled), better than Qwen3, and still behind MOSS by 2.5 pp. As in R6-B it
is best relative to MOSS on 20260909-6 (45.5 vs 46.0). The public-benchmark edge of the LLM over the AED (2.89 vs 3.05
Mandarin) does not carry over to this far-field gaming chat. Its errors are also strongly correlated with the AED's.
Both share the same Conformer encoder family and training data, so the {FL, FR} pair (F3) agrees against MOSS
too often: 2,202 changed characters at ORACLE accuracy 0.54. Swapping FL in for FR next to Qwen3 (F1) gives accuracy
0.57, which matches the adopted pair, but the changes land differently. F1 loses 0.37 pp on 20260909-1_D1, where MOSS
leads most, and gains on 20260909-6_D1. Net it is +0.07 / +0.08.

The one config that beats the adopted best in-sample on both tracks is **unanimity 3-of-3 (F2-3of3: 31.75 / 31.97)**.
Its changes are the most precise of any R6–R8 rule: 1,094 characters at accuracy 0.62 versus 0.58 for the adopted
rule. Five of six recordings improve; 20260909-6_R1 is +0.09. This is the R7-A pattern again: more agreement means
fewer but more precise changes. Here the third voter is good enough that the precision gain slightly outweighs the
lost recall, which Step-Audio-2 was not. But the F2 family is {2of3, 3of3}. The fold that holds out 20260909-1 selects
2of3 on the other two sessions, and 2of3 costs +0.68 on 20260909-1_D1. So the family LOSO is 31.98 / 32.19 and fails.
The gain of 3-of-3 alone is −0.06 / −0.02 in-sample, which is within noise. It is not adopted, and the pre-registered
family is not narrowed after seeing results.

**R8-B: front-ends on the auxiliary components do not help.** This matches F14 for MOSS.
- *B1 Nemotron on wpe10.* Mean DER on the view is 27.28 vs 26.70 raw (dev), with 4 speakers on every recording. M3 then
  makes a different split on 20260909-6_D1 (47.51 → 47.01, −0.50). The ovl80 set also shifts slightly: 30 new segments,
  mostly on 20260909-6_R1, and 20260909-6_R1 gets +0.09. In-sample this is 31.65 / 32.03 and wins D1 only. The LOSO
  composite takes the swap for the two folds where it ties and raw for 20260909-6, so the result is 31.81 / 32.00. It
  fails R1 by 0.01. This is the same single-decision lottery on 20260909-6_D1 seen throughout (R3-F, F21).
- *B1 Nemotron on peaknorm.* Mean DER is lower (26.14), but on 20260915-6_R1 one of the 4 Nemotron channels falls under
  the 3 % speech share. M3 then merges a real speaker (3 hyp speakers vs 5 reference), and that recording goes 15.01 → 17.43.
  Raw is chosen in every fold. Nemotron is not gain-invariant, and peak normalisation changes its speaker count.
- *B2 centroid embeddings from wpe10 crops.* Only 12 segments change label (20260909-6 only): −0.19 on D1, +0.20 on R1.
  Raw is chosen in every fold. WPE leaves the audio almost unchanged (corr ≥ 0.998, F14), so the embeddings barely move.
- *B3 voter crops.* With wpe10, FireRed-AED and Qwen3 get very slightly worse on the set (clean 28.54 / 29.71 vs
  28.46 / 29.86). The ROVER makes changes at accuracy 0.42 vs the adopted best: +0.06 / +0.10, and raw is chosen in every fold.
  With peaknorm, Qwen3 improves slightly and FireRed-AED gets worse on 20260909-1 (clean 32.3 vs 30.9). In-sample this is
  31.81 / 31.95, a tie and −0.04. The fold that holds out 20260909-1 picks peaknorm, which costs +0.19 there, so LOSO is
  31.88 / 32.01 and fails.

**Bottom line for the user's question.** Front-ends on the auxiliary models give only ±0.1–0.5 pp per-recording
swings, none of which survive LOSO. The largest effect is a harmful one: peak normalisation changes Nemotron's speaker
count on one recording. The adopted pipeline's "no front-end anywhere" stays.

**Caveats.** Three sessions only. Each R8-B swap is its own 2-config family, so five comparisons were made, and the B1a
near-pass (R1 +0.01) should be read in that light. FireRed-LLM was decoded once with its documented default and bf16
weights; fp32 does not fit the cap. Apache-2.0 weights; benchmark eligibility is unverified, as for FireRed-AED / Qwen3.


## Adopted best (comparison point, `hyps/moss-asrens2__ovldom__B-dom80`)

| recording | cpCER | CER |
|---|---|---|
| 20260909-1_D1 | 28.88 | 29.36 |
| 20260909-1_R1 | 27.90 | 29.08 |
| 20260909-6_D1 | 47.51 | 47.64 |
| 20260909-6_R1 | 53.06 | 45.91 |
| 20260915-6_D1 | 19.05 | 22.24 |
| 20260915-6_R1 | 15.01 | 18.42 |

## Install facts and GPU

| model | HF repo @ revision | licence | weights | environment | facts |
|---|---|---|---|---|---|
| FireRedASR2-LLM | `FireRedTeam/FireRedASR2-LLM` @ 2c5e0f41 | Apache-2.0 (Qwen2-7B-Instruct inside: Apache-2.0) | 18.87 GB (Qwen2-7B-Instruct 15.2 GB safetensors + `model.pth.tar` 3.63 GB = Conformer encoder 0.71 B + adapter 22 M + LoRA r64 161 M; `asr_encoder.pth.tar` holds only args); HF download 42 s to `envs/models/FireRedASR2-LLM` | existing `envs/fireredasr2/venv` (fireredasr2s 0.0.1 already implements `asr_type="llm"`; torch 2.10.0+cu128, transformers 5.1.0, peft 0.22.0) — no new venv, nothing installed | worker `mtasr/ensemble/clean_seg_workers/fireredasr2llm_worker.py`; decoding = model default (beam 3, repetition_penalty 3.0, llm_length_penalty 1.0, temperature 1.0, batch 1, eager attention); bf16 via the package's `use_half` (fp32 7B ≈ 30 GB > cap); per-process GPU cap 26 GB; peak alloc 17.3 GB; model load ≈ 13–18 s (LLM materialised in fp32 on CPU, then cast); time to install + smoke test ≈ 10 min |
| reused | FireRedASR2-AED, Qwen3-ASR-1.7B | Apache-2.0 | cached raw-crop outputs (R6-B / R7-B); re-run on view crops for B3 and on extra ovl80 segments for B1 | own venvs | |
| reused | Nemotron-3-Diarization (`nvidia/Nemotron-3-Diarization`, OpenMDW 1.1) | | | `envs/nemotron_diar/venv` | run on view audio through `aux_frontend nemo-worker` (= `nemotron_run.main` with only the wav loader swapped); ≈ 2 s / recording, 0.56 GB |
| reused | ERes2Net-aug (`iic/speech_eres2net_sv_zh-cn_16k-common`) | | | main `.venv` | wpe10 crops, cap 2.5 GB, ≈ 50 s for 6 recordings |


| model | set | view | kind | runs | segs | audio_min | decode_min | process_min | RTF | peak_alloc_gb | hit_len_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FireRedTeam/FireRedASR2-LLM | clean | raw | full | 6 | 584 | 46.23 | 4.80 | 6.31 | 0.10 | 17.31 | 0 |
| FireRedTeam/FireRedASR2-AED | clean | wpe10 | full | 6 | 584 | 46.23 | 1.84 | 2.83 | 0.04 | 5.98 | 0 |
| FireRedTeam/FireRedASR2-AED | ovl80 | wpe10 | full | 6 | 477 | 43.68 | 1.80 | 2.65 | 0.04 | 5.88 | 0 |
| FireRedTeam/FireRedASR2-LLM | ovl80 | raw | full | 6 | 477 | 43.68 | 6.51 | 7.98 | 0.15 | 17.29 | 0 |
| Qwen/Qwen3-ASR-1.7B | clean | wpe10 | full | 6 | 584 | 46.23 | 0.50 | 1.20 | 0.01 | 5.55 | 0 |
| Qwen/Qwen3-ASR-1.7B | ovl80 | wpe10 | full | 6 | 477 | 43.68 | 0.57 | 1.11 | 0.01 | 5.56 | 0 |
| FireRedTeam/FireRedASR2-AED | clean | peaknorm | full | 6 | 584 | 46.23 | 2.09 | 2.93 | 0.05 | 5.98 | 0 |
| FireRedTeam/FireRedASR2-AED | ovl80 | peaknorm | full | 6 | 477 | 43.68 | 2.46 | 3.27 | 0.06 | 5.88 | 0 |
| Qwen/Qwen3-ASR-1.7B | clean | peaknorm | full | 6 | 584 | 46.23 | 0.55 | 1.10 | 0.01 | 5.55 | 0 |
| Qwen/Qwen3-ASR-1.7B | ovl80 | peaknorm | full | 6 | 477 | 43.68 | 0.47 | 1.03 | 0.01 | 5.56 | 0 |
| FireRedTeam/FireRedASR2-AED | ovl80x-nemotron3_wpe10 | raw | full | 4 | 30 | 1.69 | 0.10 | 0.60 | 0.06 | 5.11 | 0 |
| Qwen/Qwen3-ASR-1.7B | ovl80x-nemotron3_wpe10 | raw | full | 4 | 30 | 1.69 | 0.08 | 0.45 | 0.05 | 4.61 | 0 |
| FireRedTeam/FireRedASR2-AED | ovl80x-nemotron3_peaknorm | raw | full | 6 | 77 | 7.73 | 0.39 | 1.13 | 0.05 | 5.87 | 0 |
| Qwen/Qwen3-ASR-1.7B | ovl80x-nemotron3_peaknorm | raw | full | 6 | 77 | 7.73 | 0.17 | 0.74 | 0.02 | 5.53 | 0 |

## R8-A: speaker-agnostic CER on the adopted segment set (ORACLE/dev; reference chars in the segment's time span; MOSS = anchor beam2 text; FR = FireRedASR2-AED, QW = Qwen3-ASR-1.7B, FL = FireRedASR2-LLM)

| set | group | n_seg | ref_chars | MOSS | FR | QW | FL |
|---|---|---|---|---|---|---|---|
| clean | 20260909-1 D1 | 139 | 3008 | 25.57 | 33.01 | 34.51 | 33.88 |
| clean | 20260909-1 R1 | 112 | 2522 | 21.93 | 28.27 | 30.49 | 29.34 |
| clean | 20260909-6 D1 | 128 | 1496 | 45.39 | 45.86 | 48.40 | 45.12 |
| clean | 20260909-6 R1 | 105 | 1227 | 39.45 | 36.76 | 39.36 | 36.59 |
| clean | 20260915-6 D1 | 51 | 2429 | 19.14 | 19.56 | 20.05 | 20.09 |
| clean | 20260915-6 R1 | 49 | 2577 | 16.88 | 17.66 | 17.77 | 16.92 |
| clean | 20260909-1 pooled | 251 | 5530 | 23.91 | 30.85 | 32.68 | 31.81 |
| clean | 20260909-6 pooled | 233 | 2723 | 42.71 | 41.76 | 44.33 | 41.28 |
| clean | 20260915-6 pooled | 100 | 5006 | 17.98 | 18.58 | 18.88 | 18.46 |
| clean | all D1 | 318 | 6933 | 27.59 | 31.07 | 32.44 | 31.47 |
| clean | all R1 | 266 | 6326 | 23.27 | 25.59 | 27.03 | 25.69 |
| clean | all pooled | 584 | 13259 | 25.53 | 28.46 | 29.86 | 28.71 |
| ovl80 | 20260909-1 D1 | 66 | 1276 | 31.43 | 38.24 | 40.13 | 38.71 |
| ovl80 | 20260909-1 R1 | 77 | 1592 | 30.90 | 40.70 | 38.82 | 37.88 |
| ovl80 | 20260909-6 D1 | 87 | 1283 | 53.08 | 54.17 | 52.14 | 54.25 |
| ovl80 | 20260909-6 R1 | 103 | 1607 | 45.99 | 45.99 | 46.92 | 45.61 |
| ovl80 | 20260915-6 D1 | 76 | 4077 | 27.42 | 26.74 | 29.02 | 27.59 |
| ovl80 | 20260915-6 R1 | 68 | 4239 | 21.35 | 21.89 | 23.10 | 22.08 |
| ovl80 | 20260909-1 pooled | 143 | 2868 | 31.14 | 39.61 | 39.40 | 38.25 |
| ovl80 | 20260909-6 pooled | 190 | 2890 | 49.13 | 49.62 | 49.24 | 49.45 |
| ovl80 | 20260915-6 pooled | 144 | 8316 | 24.33 | 24.27 | 26.00 | 24.78 |
| ovl80 | all D1 | 229 | 6636 | 33.15 | 34.25 | 35.62 | 34.89 |
| ovl80 | all R1 | 248 | 7438 | 28.72 | 31.12 | 31.61 | 30.55 |
| ovl80 | all pooled | 477 | 14074 | 30.81 | 32.60 | 33.50 | 32.59 |
| both | 20260909-1 D1 | 205 | 4284 | 27.31 | 34.57 | 36.18 | 35.32 |
| both | 20260909-1 R1 | 189 | 4114 | 25.40 | 33.08 | 33.71 | 32.64 |
| both | 20260909-6 D1 | 215 | 2779 | 48.94 | 49.69 | 50.13 | 49.33 |
| both | 20260909-6 R1 | 208 | 2834 | 43.15 | 41.99 | 43.65 | 41.71 |
| both | 20260915-6 D1 | 127 | 6506 | 24.33 | 24.05 | 25.67 | 24.79 |
| both | 20260915-6 R1 | 117 | 6816 | 19.66 | 20.29 | 21.08 | 20.13 |
| both | 20260909-1 pooled | 394 | 8398 | 26.38 | 33.84 | 34.97 | 34.01 |
| both | 20260909-6 pooled | 423 | 5613 | 46.02 | 45.80 | 46.86 | 45.48 |
| both | 20260915-6 pooled | 244 | 13322 | 21.94 | 22.13 | 23.32 | 22.41 |
| both | all D1 | 547 | 13569 | 30.31 | 32.63 | 34.00 | 33.14 |
| both | all R1 | 514 | 13764 | 26.21 | 28.58 | 29.50 | 28.31 |
| both | all pooled | 1061 | 27333 | 28.25 | 30.59 | 31.73 | 30.71 |

FireRedASR2-LLM length guard / loop check per recording (hit_cap = generation reached the package's max_new_tokens = adapter frames; long_flag = > 2 × MOSS chars + 10; empty = no output):

| recording | set | n_seg | hit_cap | long_flag | empty |
|---|---|---|---|---|---|
| 20260909-1_D1 | clean | 139 | 0 | 0 | 0 |
| 20260909-1_D1 | ovl80 | 66 | 0 | 0 | 0 |
| 20260909-1_R1 | clean | 112 | 0 | 0 | 0 |
| 20260909-1_R1 | ovl80 | 77 | 0 | 0 | 0 |
| 20260909-6_D1 | clean | 128 | 0 | 0 | 0 |
| 20260909-6_D1 | ovl80 | 87 | 0 | 0 | 0 |
| 20260909-6_R1 | clean | 105 | 0 | 0 | 0 |
| 20260909-6_R1 | ovl80 | 103 | 0 | 0 | 0 |
| 20260915-6_D1 | clean | 51 | 0 | 0 | 0 |
| 20260915-6_D1 | ovl80 | 76 | 0 | 0 | 0 |
| 20260915-6_R1 | clean | 49 | 0 | 0 | 0 |
| 20260915-6_R1 | ovl80 | 68 | 0 | 0 | 0 |

## R8-A families (segment set = clean + ovl80 for every config)

Adopted system rebuilt from the caches before voting: mismatching segments per recording {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}.

#### R8-A F1 rover3w1.5 {FL, QW}: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-fl+qw | 31.88 | 32.07 | 33.22 | 31.22 | 29.25 | 28.18 | 47.20 | 53.13 | 19.20 | 14.92 | 0.37 | 641 | 1575 | 303/206 | -207 | 0.57 | 168/183 | 37 | 0.48 |

Config specs (MOSS weight, voter weights, k_min): `F1-fl+qw` = 1.5, {FL: 1, QW: 1}, 1

#### R8-A F1 rover3w1.5 {FL, QW}: LOSO composite (`hyps/moss-asrens3__f1__loso`; folds select {'20260909-1': 'F1-fl+qw', '20260909-6': 'F1-fl+qw', '20260915-6': 'F1-fl+qw'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F1-fl+qw | 29.25 | 28.88 | 0.37 | 29.76 | 29.36 | 127 | 334 |
| 20260909-1_R1 | F1-fl+qw | 28.18 | 27.90 | 0.28 | 29.37 | 29.08 | 122 | 299 |
| 20260909-6_D1 | F1-fl+qw | 47.20 | 47.51 | -0.31 | 47.49 | 47.64 | 107 | 231 |
| 20260909-6_R1 | F1-fl+qw | 53.13 | 53.06 | 0.07 | 45.96 | 45.91 | 105 | 190 |
| 20260915-6_D1 | F1-fl+qw | 19.20 | 19.05 | 0.15 | 22.41 | 22.24 | 100 | 312 |
| 20260915-6_R1 | F1-fl+qw | 14.92 | 15.01 | -0.10 | 18.32 | 18.42 | 80 | 209 |

LOSO mean: **D1 31.88 / R1 32.07** (adopted 31.81 / 31.99); worst recording vs adopted +0.37 pp → **NOT ADOPTED**.

#### R8-A F2 k-of-3 {FR, FL, QW} against MOSS: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2-2of3 | 31.84 | 32.07 | 33.14 | 31.17 | 29.56 | 28.48 | 47.16 | 52.91 | 18.82 | 14.81 | 0.68 | 726 | 2103 | 344/236 | -231 | 0.55 | 185/176 | 13 | 0.49 |
| F2-3of3 | 31.75 | 31.97 | 33.05 | 31.10 | 28.87 | 27.82 | 47.34 | 53.15 | 19.04 | 14.94 | 0.10 | 521 | 1094 | 271/143 | -254 | 0.62 | 115/105 | -10 | 0.51 |

Config specs (MOSS weight, voter weights, k_min): `F2-2of3` = 1.5, {FR: 1, FL: 1, QW: 1}, 2; `F2-3of3` = 2.5, {FR: 1, FL: 1, QW: 1}, 3

#### R8-A F2 k-of-3 {FR, FL, QW} against MOSS: LOSO composite (`hyps/moss-asrens3__f2__loso`; folds select {'20260909-1': 'F2-2of3', '20260909-6': 'F2-3of3', '20260915-6': 'F2-3of3'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F2-2of3 | 29.56 | 28.88 | 0.68 | 30.05 | 29.36 | 146 | 516 |
| 20260909-1_R1 | F2-2of3 | 28.48 | 27.90 | 0.58 | 29.62 | 29.08 | 144 | 415 |
| 20260909-6_D1 | F2-3of3 | 47.34 | 47.51 | -0.18 | 47.56 | 47.64 | 86 | 168 |
| 20260909-6_R1 | F2-3of3 | 53.15 | 53.06 | 0.10 | 45.99 | 45.91 | 87 | 147 |
| 20260915-6_D1 | F2-3of3 | 19.04 | 19.05 | -0.01 | 22.24 | 22.24 | 89 | 223 |
| 20260915-6_R1 | F2-3of3 | 14.94 | 15.01 | -0.07 | 18.33 | 18.42 | 71 | 156 |

LOSO mean: **D1 31.98 / R1 32.19** (adopted 31.81 / 31.99); worst recording vs adopted +0.68 pp → **NOT ADOPTED**.

#### R8-A F3 rover3w1.5 {FL, FR}: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F3-fl+fr | 31.93 | 32.13 | 33.24 | 31.20 | 29.64 | 28.55 | 47.15 | 52.91 | 19.02 | 14.95 | 0.76 | 723 | 2202 | 328/253 | -182 | 0.54 | 228/251 | 62 | 0.48 |

Config specs (MOSS weight, voter weights, k_min): `F3-fl+fr` = 1.5, {FL: 1, FR: 1}, 1

#### R8-A F3 rover3w1.5 {FL, FR}: LOSO composite (`hyps/moss-asrens3__f3__loso`; folds select {'20260909-1': 'F3-fl+fr', '20260909-6': 'F3-fl+fr', '20260915-6': 'F3-fl+fr'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | F3-fl+fr | 29.64 | 28.88 | 0.76 | 30.13 | 29.36 | 146 | 497 |
| 20260909-1_R1 | F3-fl+fr | 28.55 | 27.90 | 0.65 | 29.68 | 29.08 | 131 | 391 |
| 20260909-6_D1 | F3-fl+fr | 47.15 | 47.51 | -0.37 | 47.32 | 47.64 | 133 | 374 |
| 20260909-6_R1 | F3-fl+fr | 52.91 | 53.06 | -0.15 | 45.55 | 45.91 | 123 | 276 |
| 20260915-6_D1 | F3-fl+fr | 19.02 | 19.05 | -0.03 | 22.26 | 22.24 | 102 | 398 |
| 20260915-6_R1 | F3-fl+fr | 14.95 | 15.01 | -0.06 | 18.37 | 18.42 | 88 | 266 |

LOSO mean: **D1 31.93 / R1 32.13** (adopted 31.81 / 31.99); worst recording vs adopted +0.76 pp → **NOT ADOPTED**.

## R8-B — front-ends for the auxiliary components only (MOSS keeps raw audio and the `moss__beam2` decode)

Reproduction checks with raw inputs (label mismatches per recording, must be 0): {'B1 raw M3+c labels == anchor': {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}, 'B2 raw M3 + centroid == anchor': {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}}

#### B1 dev: Nemotron-3 offline DER (collar 0.25, overlap scored) and speaker count per view (ORACLE/dev)

| recording | system | DER | miss | FA | confusion | n_spk | n_spk_ge3pct | n_ref_spk | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | nemotron3 | 12.57 | 11.60 | 0.54 | 0.43 | 4 | 4 | 4 | 30.72 | 95.53 |
| 20260909-1_D1 | nemotron3_wpe10 | 12.56 | 11.55 | 0.54 | 0.47 | 4 | 4 | 4 | 31.14 | 95.32 |
| 20260909-1_D1 | nemotron3_peaknorm | 12.28 | 11.40 | 0.48 | 0.40 | 4 | 4 | 4 | 30.35 | 96.23 |
| 20260909-1_R1 | nemotron3 | 12.36 | 11.09 | 0.52 | 0.75 | 4 | 4 | 4 | 31.04 | 95.15 |
| 20260909-1_R1 | nemotron3_wpe10 | 12.37 | 11.07 | 0.55 | 0.75 | 4 | 4 | 4 | 30.85 | 94.11 |
| 20260909-1_R1 | nemotron3_peaknorm | 11.75 | 10.47 | 0.49 | 0.78 | 4 | 4 | 4 | 30.34 | 95.64 |
| 20260909-6_D1 | nemotron3 | 40.97 | 28.72 | 5.66 | 6.58 | 4 | 4 | 4 | 34.47 | 80.55 |
| 20260909-6_D1 | nemotron3_wpe10 | 41.46 | 29.09 | 5.55 | 6.81 | 4 | 4 | 4 | 34.39 | 80.87 |
| 20260909-6_D1 | nemotron3_peaknorm | 42.02 | 29.03 | 5.51 | 7.48 | 4 | 4 | 4 | 33.93 | 80.93 |
| 20260909-6_R1 | nemotron3 | 44.24 | 32.73 | 4.84 | 6.68 | 4 | 4 | 4 | 29.57 | 81.80 |
| 20260909-6_R1 | nemotron3_wpe10 | 47.28 | 34.51 | 4.45 | 8.31 | 4 | 4 | 4 | 27.72 | 82.71 |
| 20260909-6_R1 | nemotron3_peaknorm | 45.52 | 34.23 | 3.75 | 7.54 | 4 | 4 | 4 | 26.63 | 84.59 |
| 20260915-6_D1 | nemotron3 | 24.26 | 23.70 | 0.30 | 0.26 | 4 | 4 | 5 | 24.37 | 94.91 |
| 20260915-6_D1 | nemotron3_wpe10 | 24.23 | 23.64 | 0.31 | 0.28 | 4 | 4 | 5 | 24.64 | 94.79 |
| 20260915-6_D1 | nemotron3_peaknorm | 22.64 | 22.14 | 0.24 | 0.26 | 4 | 4 | 5 | 24.47 | 95.86 |
| 20260915-6_R1 | nemotron3 | 25.83 | 25.06 | 0.29 | 0.48 | 4 | 4 | 5 | 20.51 | 94.65 |
| 20260915-6_R1 | nemotron3_wpe10 | 25.80 | 25.00 | 0.31 | 0.49 | 4 | 4 | 5 | 20.72 | 94.25 |
| 20260915-6_R1 | nemotron3_peaknorm | 22.64 | 22.26 | 0.16 | 0.22 | 4 | 3 | 5 | 16.69 | 95.91 |

Mean over the 6 recordings:

| system | DER | miss | FA | confusion | n_spk |
|---|---|---|---|---|---|
| nemotron3 | 26.70 | 22.15 | 2.02 | 2.53 | 4.00 |
| nemotron3_peaknorm | 26.14 | 21.59 | 1.77 | 2.78 | 4.00 |
| nemotron3_wpe10 | 27.28 | 22.48 | 1.95 | 2.85 | 4.00 |

B1a Nemotron-3 on wpe10: per-recording facts {"20260909-1_D1": {"label_changes": 0, "n_ovl80": 65, "n_ovl80_raw": 66, "n_extra": 0}, "20260909-1_R1": {"label_changes": 0, "n_ovl80": 74, "n_ovl80_raw": 77, "n_extra": 2}, "20260909-6_D1": {"label_changes": 64, "n_ovl80": 84, "n_ovl80_raw": 87, "n_extra": 5}, "20260909-6_R1": {"label_changes": 0, "n_ovl80": 94, "n_ovl80_raw": 103, "n_extra": 21}, "20260915-6_D1": {"label_changes": 0, "n_ovl80": 75, "n_ovl80_raw": 76, "n_extra": 0}, "20260915-6_R1": {"label_changes": 0, "n_ovl80": 69, "n_ovl80_raw": 68, "n_extra": 2}}

#### R8-B B1a Nemotron-3 on wpe10: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 0.00 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |
| nemo-wpe10 | 31.65 | 32.03 | 33.10 | 31.19 | 28.88 | 27.91 | 47.01 | 53.15 | 19.05 | 15.03 | 0.10 | 626 | 1516 | 301/192 | -235 | 0.58 | 14/17 | 9 | 0.45 |

#### R8-B B1a Nemotron-3 on wpe10: LOSO composite (`hyps/moss-auxfe__b1-nemo-wpe10__loso`; folds select {'20260909-1': 'nemo-wpe10', '20260909-6': 'raw', '20260915-6': 'nemo-wpe10'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | nemo-wpe10 | 28.88 | 28.88 | 0.00 | 29.36 | 29.36 | 123 | 341 |
| 20260909-1_R1 | nemo-wpe10 | 27.91 | 27.90 | 0.01 | 29.05 | 29.08 | 118 | 264 |
| 20260909-6_D1 | raw | 47.51 | 47.51 | 0.00 | 47.64 | 47.64 | 109 | 232 |
| 20260909-6_R1 | raw | 53.06 | 53.06 | 0.00 | 45.91 | 45.91 | 106 | 199 |
| 20260915-6_D1 | nemo-wpe10 | 19.05 | 19.05 | 0.00 | 22.24 | 22.24 | 98 | 290 |
| 20260915-6_R1 | nemo-wpe10 | 15.03 | 15.01 | 0.02 | 18.45 | 18.42 | 81 | 212 |

LOSO mean: **D1 31.81 / R1 32.00** (adopted 31.81 / 31.99); worst recording vs adopted +0.02 pp → **NOT ADOPTED**.

B1b Nemotron-3 on peaknorm: per-recording facts {"20260909-1_D1": {"label_changes": 0, "n_ovl80": 69, "n_ovl80_raw": 66, "n_extra": 4}, "20260909-1_R1": {"label_changes": 0, "n_ovl80": 88, "n_ovl80_raw": 77, "n_extra": 13}, "20260909-6_D1": {"label_changes": 69, "n_ovl80": 87, "n_ovl80_raw": 87, "n_extra": 10}, "20260909-6_R1": {"label_changes": 0, "n_ovl80": 103, "n_ovl80_raw": 103, "n_extra": 18}, "20260915-6_D1": {"label_changes": 0, "n_ovl80": 89, "n_ovl80_raw": 76, "n_extra": 13}, "20260915-6_R1": {"label_changes": 32, "n_ovl80": 87, "n_ovl80_raw": 68, "n_extra": 19}}

#### R8-B B1b Nemotron-3 on peaknorm: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 0.00 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |
| nemo-peaknorm | 31.84 | 32.78 | 33.09 | 31.14 | 28.88 | 27.87 | 47.58 | 53.04 | 19.06 | 17.43 | 2.42 | 669 | 1614 | 316/207 | -238 | 0.57 | 21/24 | 6 | 0.47 |

#### R8-B B1b Nemotron-3 on peaknorm: LOSO composite (`hyps/moss-auxfe__b1-nemo-peaknorm__loso`; folds select {'20260909-1': 'raw', '20260909-6': 'raw', '20260915-6': 'raw'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | raw | 28.88 | 28.88 | 0.00 | 29.36 | 29.36 | 123 | 341 |
| 20260909-1_R1 | raw | 27.90 | 27.90 | 0.00 | 29.08 | 29.08 | 120 | 269 |
| 20260909-6_D1 | raw | 47.51 | 47.51 | 0.00 | 47.64 | 47.64 | 109 | 232 |
| 20260909-6_R1 | raw | 53.06 | 53.06 | 0.00 | 45.91 | 45.91 | 106 | 199 |
| 20260915-6_D1 | raw | 19.05 | 19.05 | 0.00 | 22.24 | 22.24 | 99 | 293 |
| 20260915-6_R1 | raw | 15.01 | 15.01 | 0.00 | 18.42 | 18.42 | 80 | 212 |

LOSO mean: **D1 31.81 / R1 31.99** (adopted 31.81 / 31.99); worst recording vs adopted +0.00 pp → **NO CHANGE (LOSO keeps the raw baseline in every fold)**.

B2 ERes2Net-aug centroid embeddings from wpe10: per-recording facts {"20260909-1_D1": {"label_changes": 0}, "20260909-1_R1": {"label_changes": 0}, "20260909-6_D1": {"label_changes": 8}, "20260909-6_R1": {"label_changes": 4}, "20260915-6_D1": {"label_changes": 0}, "20260915-6_R1": {"label_changes": 0}}

#### R8-B B2 ERes2Net-aug centroid embeddings from wpe10: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 0.00 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |
| emb-wpe10 | 31.75 | 32.06 | 33.08 | 31.14 | 28.88 | 27.90 | 47.32 | 53.26 | 19.05 | 15.01 | 0.20 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |

#### R8-B B2 ERes2Net-aug centroid embeddings from wpe10: LOSO composite (`hyps/moss-auxfe__b2-emb-wpe10__loso`; folds select {'20260909-1': 'raw', '20260909-6': 'raw', '20260915-6': 'raw'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | raw | 28.88 | 28.88 | 0.00 | 29.36 | 29.36 | 123 | 341 |
| 20260909-1_R1 | raw | 27.90 | 27.90 | 0.00 | 29.08 | 29.08 | 120 | 269 |
| 20260909-6_D1 | raw | 47.51 | 47.51 | 0.00 | 47.64 | 47.64 | 109 | 232 |
| 20260909-6_R1 | raw | 53.06 | 53.06 | 0.00 | 45.91 | 45.91 | 106 | 199 |
| 20260915-6_D1 | raw | 19.05 | 19.05 | 0.00 | 22.24 | 22.24 | 99 | 293 |
| 20260915-6_R1 | raw | 15.01 | 15.01 | 0.00 | 18.42 | 18.42 | 80 | 212 |

LOSO mean: **D1 31.81 / R1 31.99** (adopted 31.81 / 31.99); worst recording vs adopted +0.00 pp → **NO CHANGE (LOSO keeps the raw baseline in every fold)**.

#### R8-B B3a FireRed-AED + Qwen3 crops from wpe10: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 0.00 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |
| voters-wpe10 | 31.87 | 32.09 | 33.11 | 31.23 | 28.99 | 28.11 | 47.50 | 53.18 | 19.13 | 14.99 | 0.21 | 643 | 1567 | 300/204 | -207 | 0.57 | 42/56 | 37 | 0.42 |

#### R8-B B3a FireRed-AED + Qwen3 crops from wpe10: LOSO composite (`hyps/moss-auxfe__b3-voters-wpe10__loso`; folds select {'20260909-1': 'raw', '20260909-6': 'raw', '20260915-6': 'raw'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | raw | 28.88 | 28.88 | 0.00 | 29.36 | 29.36 | 123 | 341 |
| 20260909-1_R1 | raw | 27.90 | 27.90 | 0.00 | 29.08 | 29.08 | 120 | 269 |
| 20260909-6_D1 | raw | 47.51 | 47.51 | 0.00 | 47.64 | 47.64 | 109 | 232 |
| 20260909-6_R1 | raw | 53.06 | 53.06 | 0.00 | 45.91 | 45.91 | 106 | 199 |
| 20260915-6_D1 | raw | 19.05 | 19.05 | 0.00 | 22.24 | 22.24 | 99 | 293 |
| 20260915-6_R1 | raw | 15.01 | 15.01 | 0.00 | 18.42 | 18.42 | 80 | 212 |

LOSO mean: **D1 31.81 / R1 31.99** (adopted 31.81 / 31.99); worst recording vs adopted +0.00 pp → **NO CHANGE (LOSO keeps the raw baseline in every fold)**.

#### R8-B B3b FireRed-AED + Qwen3 crops from peaknorm: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that are right)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst_vs_adopted | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc | Oad_impr/worse | Oad_net_err | Oad_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 31.81 | 31.99 | 33.08 | 31.14 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 0.00 | 637 | 1546 | 306/194 | -244 | 0.58 | 0/0 | 0 | - |
| voters-peaknorm | 31.81 | 31.95 | 33.10 | 31.09 | 29.07 | 27.96 | 47.36 | 53.06 | 19.00 | 14.82 | 0.19 | 623 | 1536 | 303/184 | -251 | 0.58 | 104/97 | -7 | 0.51 |

#### R8-B B3b FireRed-AED + Qwen3 crops from peaknorm: LOSO composite (`hyps/moss-auxfe__b3-voters-peaknorm__loso`; folds select {'20260909-1': 'voters-peaknorm', '20260909-6': 'raw', '20260915-6': 'raw'})

| recording | selected | cpCER | adopted | delta | CER | adopted_CER | seg_changed | chars_changed |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | voters-peaknorm | 29.07 | 28.88 | 0.19 | 29.58 | 29.36 | 123 | 345 |
| 20260909-1_R1 | voters-peaknorm | 27.96 | 27.90 | 0.07 | 29.12 | 29.08 | 112 | 278 |
| 20260909-6_D1 | raw | 47.51 | 47.51 | 0.00 | 47.64 | 47.64 | 109 | 232 |
| 20260909-6_R1 | raw | 53.06 | 53.06 | 0.00 | 45.91 | 45.91 | 106 | 199 |
| 20260915-6_D1 | raw | 19.05 | 19.05 | 0.00 | 22.24 | 22.24 | 99 | 293 |
| 20260915-6_R1 | raw | 15.01 | 15.01 | 0.00 | 18.42 | 18.42 | 80 | 212 |

LOSO mean: **D1 31.88 / R1 32.01** (adopted 31.81 / 31.99); worst recording vs adopted +0.19 pp → **NOT ADOPTED**.

#### B3 dev: voter speaker-agnostic CER on the adopted set with wpe10 crops (ORACLE/dev; compare with the raw-crop R8-A table)

| set | group | n_seg | ref_chars | MOSS | FR | QW |
|---|---|---|---|---|---|---|
| clean | 20260909-1 pooled | 251 | 5530 | 23.91 | 30.92 | 32.46 |
| clean | 20260909-6 pooled | 233 | 2723 | 42.71 | 41.83 | 44.00 |
| clean | 20260915-6 pooled | 100 | 5006 | 17.98 | 18.68 | 18.90 |
| clean | all D1 | 318 | 6933 | 27.59 | 31.03 | 32.34 |
| clean | all R1 | 266 | 6326 | 23.27 | 25.81 | 26.83 |
| clean | all pooled | 584 | 13259 | 25.53 | 28.54 | 29.71 |
| ovl80 | 20260909-1 pooled | 143 | 2868 | 31.14 | 39.78 | 40.10 |
| ovl80 | 20260909-6 pooled | 190 | 2890 | 49.13 | 49.65 | 49.38 |
| ovl80 | 20260915-6 pooled | 144 | 8316 | 24.33 | 24.27 | 26.01 |
| ovl80 | all D1 | 229 | 6636 | 33.15 | 34.25 | 35.68 |
| ovl80 | all R1 | 248 | 7438 | 28.72 | 31.20 | 31.89 |
| ovl80 | all pooled | 477 | 14074 | 30.81 | 32.64 | 33.68 |
| both | 20260909-1 pooled | 394 | 8398 | 26.38 | 33.95 | 35.07 |
| both | 20260909-6 pooled | 423 | 5613 | 46.02 | 45.86 | 46.77 |
| both | 20260915-6 pooled | 244 | 13322 | 21.94 | 22.17 | 23.34 |
| both | all D1 | 547 | 13569 | 30.31 | 32.60 | 33.97 |
| both | all R1 | 514 | 13764 | 26.21 | 28.73 | 29.56 |
| both | all pooled | 1061 | 27333 | 28.25 | 30.65 | 31.75 |

#### B3 dev: voter speaker-agnostic CER on the adopted set with peaknorm crops (ORACLE/dev; compare with the raw-crop R8-A table)

| set | group | n_seg | ref_chars | MOSS | FR | QW |
|---|---|---|---|---|---|---|
| clean | 20260909-1 pooled | 251 | 5530 | 23.91 | 32.30 | 32.30 |
| clean | 20260909-6 pooled | 233 | 2723 | 42.71 | 41.50 | 43.63 |
| clean | 20260915-6 pooled | 100 | 5006 | 17.98 | 18.22 | 18.88 |
| clean | all D1 | 318 | 6933 | 27.59 | 31.82 | 32.22 |
| clean | all R1 | 266 | 6326 | 23.27 | 25.64 | 26.64 |
| clean | all pooled | 584 | 13259 | 25.53 | 28.87 | 29.56 |
| ovl80 | 20260909-1 pooled | 143 | 2868 | 31.14 | 42.33 | 39.02 |
| ovl80 | 20260909-6 pooled | 190 | 2890 | 49.13 | 49.52 | 49.79 |
| ovl80 | 20260915-6 pooled | 144 | 8316 | 24.33 | 23.93 | 25.61 |
| ovl80 | all D1 | 229 | 6636 | 33.15 | 35.11 | 35.34 |
| ovl80 | all R1 | 248 | 7438 | 28.72 | 30.99 | 31.50 |
| ovl80 | all pooled | 477 | 14074 | 30.81 | 32.93 | 33.31 |
| both | 20260909-1 pooled | 394 | 8398 | 26.38 | 35.72 | 34.59 |
| both | 20260909-6 pooled | 423 | 5613 | 46.02 | 45.63 | 46.80 |
| both | 20260915-6 pooled | 244 | 13322 | 21.94 | 21.78 | 23.08 |
| both | all D1 | 547 | 13569 | 30.31 | 33.43 | 33.75 |
| both | all R1 | 514 | 13764 | 26.21 | 28.53 | 29.26 |
| both | all pooled | 1061 | 27333 | 28.25 | 30.96 | 31.49 |

## Verdicts (rule: family LOSO ≤ 31.81 / 31.99 and no recording worse than the adopted best by > 0.3 pp)

| experiment | LOSO_D1 | LOSO_R1 | worst_rec_delta | verdict |
|---|---|---|---|---|
| R8-A F1 rover3w1.5 {FL, QW} | 31.88 | 32.07 | 0.37 | NOT ADOPTED |
| R8-A F2 k-of-3 {FR, FL, QW} against MOSS | 31.98 | 32.19 | 0.68 | NOT ADOPTED |
| R8-A F3 rover3w1.5 {FL, FR} | 31.93 | 32.13 | 0.76 | NOT ADOPTED |
| R8-B B1a Nemotron-3 on wpe10 | 31.81 | 32.00 | 0.02 | NOT ADOPTED |
| R8-B B1b Nemotron-3 on peaknorm | 31.81 | 31.99 | 0.00 | NO CHANGE (LOSO keeps the raw baseline in every fold) |
| R8-B B2 ERes2Net-aug centroid embeddings from wpe10 | 31.81 | 31.99 | 0.00 | NO CHANGE (LOSO keeps the raw baseline in every fold) |
| R8-B B3a FireRed-AED + Qwen3 crops from wpe10 | 31.81 | 31.99 | 0.00 | NO CHANGE (LOSO keeps the raw baseline in every fold) |
| R8-B B3b FireRed-AED + Qwen3 crops from peaknorm | 31.88 | 32.01 | 0.19 | NOT ADOPTED |

## Official scorer re-check (`scripts/score_systems.py`)

Mean cpCER per device from `results/phase2/asr_ens3/scored/results.csv` (full per-recording table in `scored/results.md`):

| system                                          |    D1 |    R1 |
|:------------------------------------------------|------:|------:|
| moss-asrens2__ovldom__B-dom80                   | 31.81 | 31.99 |
| moss-asrens3__f1__loso                          | 31.88 | 32.07 |
| moss-asrens3__f2__F2-2of3                       | 31.84 | 32.07 |
| moss-asrens3__f2__F2-3of3                       | 31.75 | 31.97 |
| moss-asrens3__f2__loso                          | 31.98 | 32.19 |
| moss-asrens3__f3__loso                          | 31.93 | 32.13 |
| moss-auxfe__b1-nemo-peaknorm__loso              | 31.81 | 31.99 |
| moss-auxfe__b1-nemo-peaknorm__nemo-peaknorm     | 31.84 | 32.78 |
| moss-auxfe__b1-nemo-wpe10__loso                 | 31.81 | 32    |
| moss-auxfe__b1-nemo-wpe10__nemo-wpe10           | 31.65 | 32.03 |
| moss-auxfe__b2-emb-wpe10__emb-wpe10             | 31.75 | 32.06 |
| moss-auxfe__b2-emb-wpe10__loso                  | 31.81 | 31.99 |
| moss-auxfe__b3-voters-peaknorm__loso            | 31.88 | 32.01 |
| moss-auxfe__b3-voters-peaknorm__voters-peaknorm | 31.81 | 31.95 |
| moss-auxfe__b3-voters-wpe10__loso               | 31.81 | 31.99 |
| moss-auxfe__b3-voters-wpe10__voters-wpe10       | 31.87 | 32.09 |
| moss_transcribe_diarize                         | 38.72 | 37.83 |


## Pre-registration (verbatim, written before scoring)


Adopted best (comparison point): `hyps/moss-asrens2__ovldom__B-dom80` — D1 31.81 / R1 31.99 in-sample = family LOSO;
per recording D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01 (20260909-1 / 20260909-6 / 20260915-6).
Pipeline: MOSS beam-2 (`hyps/moss__beam2`) → Nemotron-3 offline M3 count-guided split/merge → ERes2Net-aug centroid
moves (m0.05) [= `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05`, the label anchor] → char-ROVER `rover3w1.5`
(MOSS w 1.5, FireRedASR2-AED 1, Qwen3-ASR-1.7B 1, k_min 1, ties → MOSS) on the "clean + ovl80" segment set (anchor
segments ≥ 1 s overlapping no other anchor segment, plus overlapped anchor segments ≥ 1 s on which one Nemotron speaker
is alone on ≥ 80 % of the 10 ms frames; crops ± 0.2 s).

**Adoption rule (every family below):** a config replaces the adopted best only if its family-LOSO cpCER (parameters
shared across D1/R1; held-out session = both devices; selection on the other two sessions by mean D1+R1 cpCER over
their 4 recordings, ties → grid order) is ≤ 31.81 on D1 **and** ≤ 31.99 on R1, **and** no recording of the LOSO
composite is worse than the adopted best's per-recording cpCER by > 0.3 pp. Families are fixed here; no config is added
after seeing results. Scoring: `asr_ens.score_many` (p2score fast cpCER = meeteval cpWER on NFKC chars), LOSO composites
and the best configs re-scored with `scripts/score_systems.py`.

## R8-A — FireRedASR2-LLM as a stronger voter
Model: HF `FireRedTeam/FireRedASR2-LLM` @ 2c5e0f41 (Apache-2.0, 18.87 GB), run with the package already installed in
`envs/fireredasr2/venv` (fireredasr2s 0.0.1 supports `asr_type="llm"`; no new venv). Decoding fixed now = the
model's documented default (README Python API / `examples_infer/asr/inference_asr_llm.sh`): beam 3,
repetition_penalty 3.0, llm_length_penalty 1.0, temperature 1.0, batch 1; weights in bf16 (the package's `use_half`)
because fp32 does not fit the 26 GB cap. Length guard = the package's own cap max_new_tokens = number of adapter
frames (≈ 12.5 tokens / s); segments that hit it are counted and reported; additionally reported (not used for
decisions): segments with > 2 × MOSS chars + 10 (the R7-A loop flag). Special tokens removed; residual `<…>` tags
stripped. Crops: exactly the adopted clean + ovl80 set, pad 0.2 (cache
`results/phase2/clean_seg_asr/beam2/fireredasr2llm-pad0.2{,-ovl80}/`).

Voters: MOSS (anchor text), FR = FireRedASR2-AED (cached), FL = FireRedASR2-LLM (new), QW = Qwen3-ASR-1.7B (cached).
Voting = `asr_ens.vote` via `asr_ens2.fuse` (unchanged). Segment set = clean + ovl80 for every config.
- **F1** (1 config) `F1-fl+qw`: MOSS 1.5, {FL 1, QW 1}, k_min 1.
- **F2** (2 configs) `F2-2of3`: MOSS 1.5, {FR 1, FL 1, QW 1}, k_min 2; `F2-3of3`: MOSS 2.5, {FR, FL, QW each 1}, k_min 3.
- **F3** (1 config) `F3-fl+fr`: MOSS 1.5, {FL 1, FR 1}, k_min 1.
4 configs in total. The adopted config is not a member of any family (as in R7), so a 1-config family's LOSO equals
its in-sample value. Reported: in-sample and LOSO per recording, changed characters, ORACLE change accuracy (vs the
label anchor and vs the adopted best), output speaker-agnostic CER; per-model speaker-agnostic CER on the set per
session (dev; MOSS, FR, QW, FL; clean, ovl80 and both).

## R8-B — front-ends for the auxiliary components only (MOSS keeps the raw audio and its `moss__beam2` decode)
Views: the cached `data/frontend/wpe10/` (nara_wpe taps 10, delay 3, 3 iterations) and `data/frontend/peaknorm/`
(gain to −1 dBFS peak). Each swap replaces one component's input audio with the view, everything else unchanged,
and re-runs only the downstream steps. Each swap is its own 2-config family {raw (= the adopted best), swap}; the
same adoption rule applies (LOSO per fold picks raw or swap on the training sessions).
- **B1a / B1b** Nemotron-3 offline (same code, `mtasr.diar.nemotron_run` with only the audio path swapped) on
  `wpe10` / `peaknorm` audio → frames `results/phase2/diar_guided/frames/nemotron3_<view>/`. Downstream re-run: M3 +
  centroid (labels), the ovl80 dominance set (defined by Nemotron frames, so it follows the view's frames), ROVER
  rover3w1.5 with FR + QW on raw-audio crops (new ovl80 segments that are not in the raw cache are transcribed with
  the same workers; cached texts are reused per segment). Dev: Nemotron DER / speaker count on the view.
- **B2** ERes2Net-aug segment embeddings computed from `wpe10` crops (same code path as `reattr2_anchor.embed_aug`,
  GPU cap 2.5 GB) replace the raw-audio embeddings in the centroid step only (M3's vestigial-speaker dissolve and the
  ROVER are unchanged; the segment sets do not depend on labels).
- **B3a / B3b** FireRedASR2-AED + Qwen3-ASR crops taken from `wpe10` / `peaknorm` audio (same segment set, times,
  pad, workers, batch sizes) replace the raw-audio voter texts in the ROVER; labels unchanged.
5 swap families. Reported per swap: in-sample and family-LOSO cpCER per recording vs the adopted best, verdict.


