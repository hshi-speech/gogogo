# R3-D — stronger single-speaker ASR on MOSS's clean segments (+ cached-cascade by-product)

**Verdict: KILLED at the feasibility gate.** On 20260909-1 (D1+R1 pooled), clean (no overlap with any other MOSS segment) MOSS segments >= 2 s: MOSS text CER **23.6**, FireRedASR2-AED **30.4** (+6.8 pp), Qwen3-ASR-1.7B **31.8** (+8.2 pp); the kill criterion required a candidate to be >= 2 pp *better*. Both candidates are worse than MOSS in every length bin and on both devices (D1 25.1 / 31.8 / 33.6, R1 22.1 / 28.8 / 29.9), with pad 0.2 s and with pad 0 s, and with the time-window and the semi-global (window +-1 s, free ends) targets. Task 3 (all 6 recordings, conditional replacement, LOSO over L) was therefore not run. The cached-cascade by-product (task 4) on all 6 recordings is null: best LOSO variant (Paraformer+SenseVoice agreement, d=0.6) 34.18 / 36.47 vs 34.19 / 36.46.

## Setup

- Anchor: adopted best `moss-reattr2__split_A-raw-cos-m0.05` (34.19 / 36.46); its segment i = MOSS segment i (times and text identical, asserted). Clean segment = does not overlap any other MOSS segment of the recording. Replacement keeps speaker label and times.
- Candidate ASR input: 16 kHz mixture (`data/ear1_16k/<session>/<dev>.wav`), crop = segment +- pad (0.2 s primary, 0 s variant), clean segments >= 1.0 s only (268 segments on 20260909-1, both devices).
- Dev analysis (REFERENCE-AWARE, not a system): per-segment target = reference characters of all speakers whose uniformly-spread time falls inside [start, end] (time-ordered); CER = Levenshtein / target chars. `_sg` columns in `cer_by_length.csv` = semi-global distance against the reference chars in [start-1, end+1] (free prefix/suffix; robust to boundary jitter, same denominator). `ref_single_spk=True` rows restrict to segments whose span touches one reference speaker only. Text normalised with `mtasr/textnorm.py` (NFKC, lower, drop non L/N); no other post-editing.
- Cached cascades: `hyps/moss-seg__{paraformer,sensevoice,whisper_large_v3}` (round 1, pad 0.15 s; Whisper = faster-whisper large-v3 fp16, language zh, beam 5, initial prompt 「以下是普通话的句子。」, no previous-text conditioning, no VAD, hallucination filter).

## Models (open weights; eligibility for the benchmark unverified)

| model | HF id @ revision | licence | size | input | runtime | env |
|---|---|---|---|---|---|---|
| FireRedASR2-AED | `FireRedTeam/FireRedASR2-AED` @ `2304afed56eacfee6256dee5937ed22ffa0b64ec` (code: github FireRedTeam/FireRedASR2S @ `4e7d9aaf`) | Apache-2.0 | 1.15 B params (4.7 GB fp32 checkpoint) | 16 kHz mono, <= 60 s | fp32, beam 3, length penalty 0.6, no LM, batch 16 | `envs/fireredasr2/venv` (py3.11, torch 2.10.0+cu128, transformers 5.1.0; package installed as non-editable copy) |
| Qwen3-ASR-1.7B | `Qwen/Qwen3-ASR-1.7B` @ `7278e1e70fe206f11671096ffdd38061171dd6e5` (pip `qwen-asr==0.0.6`) | Apache-2.0 | 1.7 B params (4.7 GB bf16) | 16 kHz | bf16, transformers backend, language forced "Chinese", no context, batch <= 32 | `envs/qwen3asr/venv` (py3.11, torch 2.10.0+cu128, transformers 4.57.6) |

Choice rationale (vendor-reported, unverified here): FireRedASR2 model card, WenetSpeech test_meeting / test_net CER: FireRedASR2-LLM 4.32 / 4.44, FireRedASR2-AED 4.53 / 4.57, Qwen3-ASR-1.7B 5.88 / 4.97 (Whisper-large-v3 19.11 / 9.86 per Qwen's card). FireRedASR2-LLM (8B+, Qwen2-7B LLM) was not run: on vendor numbers it is only ~0.2 pp better than the AED, and the AED is already 6.8 pp behind MOSS here. Not chosen: FireRedASR v1 (superseded by v2), Fun-ASR-Nano-2512 (vendor-reported worse than Qwen3-ASR), SenseVoice-Large (no open weights found), Paraformer hotword (excluded by the brief).

GPU (RTX 5090, shared; never below 18 GB free, no waiting needed):

| model | pad | n_segs | audio_s | load_s | wall_s | process_wall_s | peak_mem_gb |
|---|---|---|---|---|---|---|---|
| FireRedTeam/FireRedASR2-AED | 0.2 | 268 | 1213.9 | 5.3 | 39.9 | 47.5 | 6.9 |
| Qwen/Qwen3-ASR-1.7B | 0.2 | 268 | 1213.9 | 1.4 | 14.6 | 20.5 | 7.0 |
| FireRedTeam/FireRedASR2-AED | 0.0 | 268 | 1106.7 | 5.2 | 37.8 | 45.5 | 6.8 |
| Qwen/Qwen3-ASR-1.7B | 0.0 | 268 | 1106.7 | 1.5 | 14.0 | 19.9 | 7.0 |

Peak = torch max allocated inside the worker. Total GPU wall incl. loading ~2.3 min (+ smoke test). CPU: feasibility + diagnostics ~1 min, by-product 86 s.

## 1. Feasibility: per-segment CER by length bin, 20260909-1 (D1+R1 pooled), pad 0.2 s

| bin | n_seg | ref_chars | moss | fireredasr2 | qwen3asr | paraformer | sensevoice | whisper_large_v3 |
|---|---|---|---|---|---|---|---|---|
| <1 | 38 | 103 | 56.3 | - | - | 78.6 | 61.2 | 100.0 |
| 1-2 | 80 | 621 | 33.7 | 44.8 | 46.4 | 51.5 | 54.3 | 79.1 |
| 2-3 | 49 | 573 | 32.1 | 39.4 | 42.6 | 49.9 | 56.2 | 74.9 |
| 3-5 | 61 | 1162 | 24.8 | 37.8 | 38.0 | 42.5 | 41.0 | 55.6 |
| >5 | 78 | 3283 | 21.7 | 26.1 | 27.7 | 33.1 | 34.1 | 48.7 |
| >=1 | 268 | 5639 | 24.7 | 31.9 | 33.4 | 38.8 | 40.0 | 56.1 |
| >=2 | 188 | 5018 | 23.6 | 30.4 | 31.8 | 37.2 | 38.2 | 53.3 |
| >=3 | 139 | 4445 | 22.5 | 29.2 | 30.4 | 35.6 | 35.9 | 50.5 |
| >=5 | 78 | 3283 | 21.7 | 26.1 | 27.7 | 33.1 | 34.1 | 48.7 |

Restricted to segments touching a single reference speaker:

| bin | n_seg | ref_chars | moss | fireredasr2 | qwen3asr | paraformer | sensevoice | whisper_large_v3 |
|---|---|---|---|---|---|---|---|---|
| <1 | 30 | 74 | 51.4 | - | - | 77.0 | 58.1 | 105.4 |
| 1-2 | 45 | 312 | 26.0 | 36.2 | 37.8 | 46.8 | 50.3 | 72.4 |
| 2-3 | 34 | 398 | 27.1 | 32.7 | 37.9 | 47.0 | 55.8 | 75.4 |
| 3-5 | 48 | 927 | 22.7 | 37.3 | 37.0 | 40.7 | 38.4 | 54.5 |
| >5 | 66 | 2785 | 18.8 | 22.3 | 25.0 | 30.4 | 31.0 | 44.1 |
| >=1 | 193 | 4422 | 20.9 | 27.4 | 29.6 | 35.2 | 36.1 | 51.1 |
| >=2 | 148 | 4110 | 20.5 | 26.7 | 29.0 | 34.3 | 35.0 | 49.5 |
| >=3 | 114 | 3712 | 19.8 | 26.1 | 28.0 | 33.0 | 32.8 | 46.7 |
| >=5 | 66 | 2785 | 18.8 | 22.3 | 25.0 | 30.4 | 31.0 | 44.1 |

Per device (all clean segments):

| bin | n_seg | ref_chars | moss | fireredasr2 | qwen3asr | paraformer | sensevoice | whisper_large_v3 | dev |
|---|---|---|---|---|---|---|---|---|---|
| <1 | 27 | 76 | 57.9 | - | - | 84.2 | 61.8 | 102.6 | D1 |
| 1-2 | 47 | 387 | 34.4 | 48.6 | 47.0 | 54.5 | 53.7 | 81.1 | D1 |
| 2-3 | 21 | 255 | 38.8 | 43.1 | 48.6 | 55.7 | 59.6 | 81.2 | D1 |
| 3-5 | 28 | 527 | 26.4 | 40.2 | 42.7 | 45.7 | 43.1 | 60.9 | D1 |
| >5 | 42 | 1801 | 22.8 | 27.7 | 28.8 | 34.5 | 35.0 | 50.8 | D1 |
| >=1 | 138 | 2970 | 26.3 | 34.0 | 35.4 | 40.9 | 41.0 | 59.2 | D1 |
| >=2 | 91 | 2583 | 25.1 | 31.8 | 33.6 | 38.9 | 39.1 | 55.9 | D1 |
| >=3 | 70 | 2328 | 23.6 | 30.5 | 32.0 | 37.1 | 36.9 | 53.1 | D1 |
| >=5 | 42 | 1801 | 22.8 | 27.7 | 28.8 | 34.5 | 35.0 | 50.8 | D1 |
| <1 | 11 | 27 | 51.9 | - | - | 63.0 | 59.3 | 92.6 | R1 |
| 1-2 | 33 | 234 | 32.5 | 38.5 | 45.3 | 46.6 | 55.1 | 75.6 | R1 |
| 2-3 | 28 | 318 | 26.7 | 36.5 | 37.7 | 45.3 | 53.5 | 69.8 | R1 |
| 3-5 | 33 | 635 | 23.5 | 35.7 | 34.2 | 39.8 | 39.4 | 51.2 | R1 |
| >5 | 36 | 1482 | 20.4 | 24.2 | 26.5 | 31.4 | 32.9 | 46.1 | R1 |
| >=1 | 130 | 2669 | 23.0 | 29.7 | 31.3 | 36.4 | 38.8 | 52.7 | R1 |
| >=2 | 97 | 2435 | 22.1 | 28.8 | 29.9 | 35.4 | 37.2 | 50.5 | R1 |
| >=3 | 69 | 2117 | 21.4 | 27.7 | 28.8 | 33.9 | 34.8 | 47.6 | R1 |
| >=5 | 36 | 1482 | 20.4 | 24.2 | 26.5 | 31.4 | 32.9 | 46.1 | R1 |

pad 0 s (pooled): FireRed / Qwen >= 2 s = 30.2 / 31.9 (pad 0.2: 30.4 / 31.8) -> padding does not matter.

Candidates have no segment < 1 s (not transcribed).

### Diagnostics (clean >= 2 s, 20260909-1, pooled; REFERENCE-AWARE)

| system | CER | S | D | I | CER_no_fillers |
|---|---|---|---|---|---|
| moss | 23.6 | 13.4 | 4.6 | 5.5 | 20.3 |
| fireredasr2 | 30.4 | 21.3 | 4.7 | 4.4 | 28.7 |
| qwen3asr | 31.8 | 22.5 | 5.3 | 4.0 | 30.5 |
| paraformer | 37.2 | 27.8 | 4.7 | 4.6 | 36.5 |
| sensevoice | 38.2 | 28.2 | 7.2 | 2.8 | 37.6 |
| whisper_large_v3 | 53.3 | 28.0 | 22.2 | 3.1 | 52.4 |
| ORACLE best-of {moss}+candidates | 20.6 | - | - | - | - |
| ORACLE best-of {moss,fireredasr2} | 21.2 | - | - | - | - |
| ORACLE best-of {moss,qwen3asr} | 22.1 | - | - | - | - |

- The gap is almost entirely **substitutions** (MOSS 13.4 vs 21.3 / 22.5); deletions are equal and the candidates even insert less. It survives dropping filler / 儿 / 哈 characters from both sides (20.3 vs 28.7 / 30.5), so it is not an annotation-convention artefact. Inspection: the candidates mis-hear the gaming jargon and casual phrasing MOSS gets right (A小 -> 哪小 / 一桥, 沙二 -> 大二 / 三二, 白小 -> 把一条 / 白小金); MOSS appears to be in-domain for this data.
- ORACLE per-segment best-of {MOSS, FireRed, Qwen}: 20.6 (-3.0 pp CER on 33 % of the session's reference chars (5018 of 15062) -> about 1 pp cpCER even with a perfect selector). Segments where FireRed and Qwen agree with each other (sim >= 0.8) but both disagree with MOSS (sim < 0.6): 1 segment -> no agreement-based selector exists.
- Direct cpCER check (replace all clean >= 2 s segments on this session, adopted best): 
| recording | model | L | n_replaced | best | replaced |
|---|---|---|---|---|---|
| 20260909-1_D1 | fireredasr2 | 2.00 | 91 | 29.77 | 31.99 |
| 20260909-1_D1 | qwen3asr | 2.00 | 91 | 29.77 | 32.56 |
| 20260909-1_R1 | fireredasr2 | 2.00 | 97 | 32.72 | 34.79 |
| 20260909-1_R1 | qwen3asr | 2.00 | 97 | 32.72 | 35.21 |

## 2. By-product: cached cascades on long clean segments only, adopted best, all 6 recordings

Variants (restricted to clean segments >= L, L in {1, 2, 3, 5}; LOSO = hold out one session with both devices, parameters shared across D1/R1, ties -> grid order):
- `cas-rover3w1.5`: char-ROVER {MOSS, Paraformer, SenseVoice}. With MOSS weight 2 the rule is a provable no-op (2 cascades agreeing tie with MOSS, ties -> MOSS; see R1-B2), so weight 1.5 = "replace a MOSS character where Paraformer and SenseVoice agree on another one".
- `cas-rover4w2`: same + Whisper, MOSS weight 2 (round-1 rover4, now restricted to long clean segments).
- `cas-agree`: replace MOSS text by Paraformer's when sim(Paraformer, SenseVoice) >= 0.8 and both have sim < d with MOSS, d in {0.6, 0.8} (LOSO over L x d).

### MEAN rows (in-sample per L, and LOSO composite)

| system | kind | device | cpCER | S | I | D | CER_nonovl | n_replaced | chars_new | chars_old |
|---|---|---|---|---|---|---|---|---|---|---|
| moss-reattr2__split_A-raw-cos-m0.05 | adopted best | D1 | 34.19 | 14.93 | 6.18 | 13.09 | 26.90 | 0 | 0 | 0 |
| moss-reattr2__split_A-raw-cos-m0.05 | adopted best | R1 | 36.46 | 15.46 | 7.03 | 13.96 | 26.43 | 0 | 0 | 0 |
| moss-best-asr__cas-rover3w1.5-L1 | in-sample | D1 | 34.82 | 15.60 | 5.81 | 13.42 | 28.67 | 229 | 5619 | 5788 |
| moss-best-asr__cas-rover3w1.5-L1 | in-sample | R1 | 36.88 | 16.06 | 6.67 | 14.14 | 27.31 | 165 | 4797 | 4931 |
| moss-best-asr__cas-rover3w1.5-L2 | in-sample | D1 | 34.69 | 15.44 | 5.89 | 13.35 | 28.50 | 153 | 5046 | 5183 |
| moss-best-asr__cas-rover3w1.5-L2 | in-sample | R1 | 36.81 | 16.01 | 6.68 | 14.12 | 27.12 | 135 | 4623 | 4748 |
| moss-best-asr__cas-rover3w1.5-L3 | in-sample | D1 | 34.68 | 15.36 | 5.95 | 13.36 | 28.40 | 119 | 4614 | 4738 |
| moss-best-asr__cas-rover3w1.5-L3 | in-sample | R1 | 36.77 | 15.89 | 6.75 | 14.13 | 27.03 | 110 | 4337 | 4449 |
| moss-best-asr__cas-rover3w1.5-L5 | in-sample | D1 | 34.63 | 15.31 | 6.01 | 13.31 | 28.25 | 78 | 3851 | 3948 |
| moss-best-asr__cas-rover3w1.5-L5 | in-sample | R1 | 36.72 | 15.77 | 6.84 | 14.10 | 27.02 | 70 | 3579 | 3665 |
| moss-best-asr__cas-rover3w1.5-loso | LOSO | D1 | 34.70 | 15.39 | 5.97 | 13.34 | 28.37 | 101 | 4281 | 4394 |
| moss-best-asr__cas-rover3w1.5-loso | LOSO | R1 | 36.79 | 15.89 | 6.79 | 14.12 | 27.12 | 97 | 4092 | 4194 |
| moss-best-asr__cas-rover4w2-L1 | in-sample | D1 | 34.25 | 14.93 | 5.88 | 13.43 | 27.09 | 145 | 4239 | 4392 |
| moss-best-asr__cas-rover4w2-L1 | in-sample | R1 | 36.42 | 15.44 | 6.78 | 14.20 | 26.27 | 104 | 3733 | 3856 |
| moss-best-asr__cas-rover4w2-L2 | in-sample | D1 | 34.24 | 14.95 | 5.95 | 13.33 | 27.12 | 105 | 3924 | 4040 |
| moss-best-asr__cas-rover4w2-L2 | in-sample | R1 | 36.42 | 15.46 | 6.79 | 14.17 | 26.22 | 92 | 3658 | 3772 |
| moss-best-asr__cas-rover4w2-L3 | in-sample | D1 | 34.27 | 14.98 | 5.99 | 13.30 | 27.13 | 88 | 3715 | 3816 |
| moss-best-asr__cas-rover4w2-L3 | in-sample | R1 | 36.42 | 15.45 | 6.81 | 14.16 | 26.20 | 83 | 3559 | 3665 |
| moss-best-asr__cas-rover4w2-L5 | in-sample | D1 | 34.25 | 14.98 | 6.03 | 13.24 | 27.08 | 62 | 3211 | 3289 |
| moss-best-asr__cas-rover4w2-L5 | in-sample | R1 | 36.46 | 15.49 | 6.86 | 14.11 | 26.26 | 58 | 3071 | 3154 |
| moss-best-asr__cas-rover4w2-loso | LOSO | D1 | 34.27 | 14.95 | 5.94 | 13.38 | 27.18 | 120 | 4060 | 4189 |
| moss-best-asr__cas-rover4w2-loso | LOSO | R1 | 36.42 | 15.44 | 6.78 | 14.20 | 26.24 | 100 | 3716 | 3838 |
| moss-best-asr__cas-agree-L1-d0.6 | in-sample | D1 | 34.15 | 15.01 | 6.10 | 13.03 | 27.04 | 13 | 123 | 129 |
| moss-best-asr__cas-agree-L1-d0.6 | in-sample | R1 | 36.48 | 15.50 | 7.02 | 13.96 | 26.43 | 8 | 66 | 70 |
| moss-best-asr__cas-agree-L1-d0.8 | in-sample | D1 | 34.43 | 15.29 | 6.10 | 13.04 | 27.53 | 40 | 681 | 690 |
| moss-best-asr__cas-agree-L1-d0.8 | in-sample | R1 | 36.51 | 15.59 | 6.97 | 13.95 | 26.54 | 25 | 379 | 391 |
| moss-best-asr__cas-agree-L2-d0.6 | in-sample | D1 | 34.16 | 15.00 | 6.12 | 13.04 | 26.92 | 5 | 81 | 86 |
| moss-best-asr__cas-agree-L2-d0.6 | in-sample | R1 | 36.46 | 15.49 | 7.02 | 13.95 | 26.44 | 4 | 42 | 44 |
| moss-best-asr__cas-agree-L2-d0.8 | in-sample | D1 | 34.41 | 15.25 | 6.12 | 13.04 | 27.45 | 20 | 535 | 541 |
| moss-best-asr__cas-agree-L2-d0.8 | in-sample | R1 | 36.50 | 15.57 | 6.98 | 13.95 | 26.55 | 18 | 335 | 343 |
| moss-best-asr__cas-agree-L3-d0.6 | in-sample | D1 | 34.17 | 14.93 | 6.16 | 13.08 | 26.90 | 2 | 44 | 49 |
| moss-best-asr__cas-agree-L3-d0.6 | in-sample | R1 | 36.45 | 15.48 | 7.02 | 13.95 | 26.43 | 3 | 36 | 38 |
| moss-best-asr__cas-agree-L3-d0.8 | in-sample | D1 | 34.41 | 15.17 | 6.16 | 13.09 | 27.43 | 15 | 467 | 474 |
| moss-best-asr__cas-agree-L3-d0.8 | in-sample | R1 | 36.48 | 15.56 | 6.98 | 13.94 | 26.50 | 11 | 263 | 270 |
| moss-best-asr__cas-agree-L5-d0.6 | in-sample | D1 | 34.19 | 14.93 | 6.18 | 13.09 | 26.90 | 0 | 0 | 0 |
| moss-best-asr__cas-agree-L5-d0.6 | in-sample | R1 | 36.46 | 15.46 | 7.03 | 13.96 | 26.43 | 0 | 0 | 0 |
| moss-best-asr__cas-agree-L5-d0.8 | in-sample | D1 | 34.38 | 15.10 | 6.19 | 13.09 | 27.31 | 7 | 320 | 319 |
| moss-best-asr__cas-agree-L5-d0.8 | in-sample | R1 | 36.50 | 15.52 | 7.01 | 13.96 | 26.53 | 4 | 146 | 150 |
| moss-best-asr__cas-agree-loso | LOSO | D1 | 34.18 | 14.96 | 6.14 | 13.07 | 26.92 | 4 | 71 | 76 |
| moss-best-asr__cas-agree-loso | LOSO | R1 | 36.47 | 15.49 | 7.02 | 13.96 | 26.43 | 7 | 63 | 66 |

### LOSO composites per recording (adopted best: 20260909-1_D1 29.77, 20260909-1_R1 32.72, 20260909-6_D1 52.58, 20260909-6_R1 55.69, 20260915-6_D1 20.23, 20260915-6_R1 20.96)

| system | recording | kind | cpCER | n_replaced | chars_new |
|---|---|---|---|---|---|
| moss-best-asr__cas-rover3w1.5-loso | 20260909-1_D1 | LOSO (sel L3) | 30.63 | 61 | 2060 |
| moss-best-asr__cas-rover3w1.5-loso | 20260909-1_R1 | LOSO (sel L3) | 33.51 | 60 | 1887 |
| moss-best-asr__cas-rover3w1.5-loso | 20260909-6_D1 | LOSO (sel L5) | 52.61 | 6 | 281 |
| moss-best-asr__cas-rover3w1.5-loso | 20260909-6_R1 | LOSO (sel L5) | 55.74 | 3 | 155 |
| moss-best-asr__cas-rover3w1.5-loso | 20260915-6_D1 | LOSO (sel L5) | 20.86 | 34 | 1940 |
| moss-best-asr__cas-rover3w1.5-loso | 20260915-6_R1 | LOSO (sel L5) | 21.11 | 34 | 2050 |
| moss-best-asr__cas-rover4w2-loso | 20260909-1_D1 | LOSO (sel L1) | 29.84 | 71 | 2003 |
| moss-best-asr__cas-rover4w2-loso | 20260909-1_R1 | LOSO (sel L1) | 32.53 | 56 | 1496 |
| moss-best-asr__cas-rover4w2-loso | 20260909-6_D1 | LOSO (sel L2) | 52.54 | 16 | 338 |
| moss-best-asr__cas-rover4w2-loso | 20260909-6_R1 | LOSO (sel L2) | 55.70 | 11 | 288 |
| moss-best-asr__cas-rover4w2-loso | 20260915-6_D1 | LOSO (sel L2) | 20.43 | 33 | 1719 |
| moss-best-asr__cas-rover4w2-loso | 20260915-6_R1 | LOSO (sel L2) | 21.01 | 33 | 1932 |
| moss-best-asr__cas-agree-loso | 20260909-1_D1 | LOSO (sel L1-d0.6) | 29.80 | 2 | 27 |
| moss-best-asr__cas-agree-loso | 20260909-1_R1 | LOSO (sel L1-d0.6) | 32.78 | 6 | 50 |
| moss-best-asr__cas-agree-loso | 20260909-6_D1 | LOSO (sel L3-d0.6) | 52.58 | 0 | 0 |
| moss-best-asr__cas-agree-loso | 20260909-6_R1 | LOSO (sel L3-d0.6) | 55.66 | 1 | 13 |
| moss-best-asr__cas-agree-loso | 20260915-6_D1 | LOSO (sel L2-d0.6) | 20.15 | 2 | 44 |
| moss-best-asr__cas-agree-loso | 20260915-6_R1 | LOSO (sel L2-d0.6) | 20.96 | 0 | 0 |

LOSO selections: `byproduct_loso_selection.json`. Restricting to long clean segments removes the short-segment damage of round 1 (rover4 in-sample is now within +-0.06 pp of the anchor instead of +0.26) but leaves no gain: the cascades are 11-27 pp worse than MOSS even on > 5 s clean segments (table 1), so character votes that overturn MOSS are wrong about as often as right. rover3 (two cascades out-voting MOSS) is clearly harmful (+0.4 to +0.6 pp). Agreement replacement fires on 0-40 segments and moves cpCER by <= 0.03 pp at d = 0.6 and hurts at d = 0.8.

## Files

- `mtasr/ensemble/clean_seg_asr.py` (CLI: `run`, `feasibility`, `systems`, `byproduct`; `diagnostics()`), workers `mtasr/ensemble/clean_seg_workers/{fireredasr2,qwen3asr}_worker.py` (standalone, run with `-I` in their venvs).
- `cer_by_length.csv` (pad 0.2), `cer_by_length_pad0.csv`, `feasibility_segments.csv` (per-segment errors, all systems), `diag_session1_*.csv/json`, `gpu_runs.jsonl`, `cache/<model>-pad<p>/<rec>.json` (candidate texts).
- `results.csv` (by-product: per recording + MEAN, in-sample and LOSO), `byproduct_per_recording.csv`, `byproduct_means.csv`.
- New hyps: `hyps/moss-best-asr__cas-{rover3w1.5,rover4w2}-L{1,2,3,5}`, `hyps/moss-best-asr__cas-agree-L{1,2,3,5}-d{0.6,0.8}`, and `-loso` composites. No `moss-best-asr__<model>-L*` hyps were written (task 3 not run, kill criterion).
