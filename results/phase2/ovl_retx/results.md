# R10-A — re-transcription of the anchor's own two-speaker overlapped segments (TSE / separation + FireRed / Qwen3 agreement)

## Verdict
**STOPPED at gate 2.** The ceiling is large: replacing the 1,248 S segments with perfect own-speaker text would give
**−6.35 pp on D1 and −6.29 pp on R1** (31.81 → 25.47, 31.99 → 25.70), so gate 1 passed. But FireRed and Qwen3 do not
become reliable on these segments after extraction. When both agree on a character that differs from MOSS, they are
right as often as wrong. Pooled agreement precision for agreed substitutions, scored against the own-speaker
reference, is **0.498 on tse and 0.480 on sep**, against 0.505 on the raw crop. The pre-registered threshold was 0.55.
So step 6 (the 8-config family and LOSO) was not run. No `hyps/moss-ovlretx__*` were written, and the adopted best stays
`moss-asrens2__ovldom__B-dom80` (31.81 / 31.99). In-sample = LOSO for the ceiling, which has no parameter.

## Reading
1. **S is large.** It holds 1,248 segments and 58.8 min of audio (602 / 703 / 644 / 777 / 429 / 375 s per recording).
   This is the real home of the overlapped error, unlike R9-A's 3.7 min. 10 segments of 20260915-6_D1 (speaker S04,
   no qualifying enrolment segment) were not extracted.
2. **WeSep TSE does almost nothing to these crops.** The ASR texts on the TSE output are identical to those on the raw
   crop for 47 % of the (segment, model) pairs. The speaker-margin gain is small: cos_own − cos_other goes from
   0.13 (raw) to 0.18 (tse). On 20260909-6, the hardest session, it moves 0.10 → 0.10 (D1) and 0.05 → 0.06 (R1). The
   only local checkpoint was trained on English VoxCeleb1 mixtures of two speakers, and on this data it behaves close
   to an identity (F1/F14 again). MossFormer2 changes the signal more: the stream's cosine drops overall (0.44 own),
   and the margin is larger on 20260909-1 / 20260915-6. But that makes the ASRs **worse**: pooled FR CER is 60.5 on
   sep vs 59.2 on raw, and 20260909-6 sep is 100.6 vs 91.6.
3. **On S both external ASRs are far behind MOSS.** Pooled segment CER against the own-speaker reference is
   MOSS 45.9 vs FR 58.6 / QW 57.5 on tse, 59.2 / 58.4 on raw and 60.5 / 58.7 on sep. That is a 12–15 pp gap, against
   a 3–4 pp gap on clean segments (R6-B). MOSS leads in every session and on every version. The closest case is
   20260915-6_R1 QW-tse at 31.4 vs 29.0.
4. **Agreement is a coin flip.** Agreed substitutions cover about 6–7 % of MOSS characters on every version. Their
   precision is 0.41–0.64 per recording and 0.48–0.50 pooled. Agreed insertions, which would be the "completion"
   lever, are worse: 0.19–0.25 pooled precision on own-speaker text. When both ASRs agree on extra characters, those
   characters are mostly the other speaker's words or hallucinations. Even the cosine-gated subset is below
   threshold: on segments with tse margin ≥ 0.1 (63 %), precision is 0.52 (sub) and 0.35 (ins). With the R6-B/R7-B
   all-speaker target, precision is 0.50–0.53, also below 0.55.
5. **Implication.** The 6.3 pp ceiling exists, but no local candidate source can reach it. On these mixtures, neither
   enrolment-conditioned extraction (WeSep, out of domain) nor blind 2-speaker separation (MossFormer2) produces audio
   on which off-the-shelf ASRs beat or usefully complement MOSS. Re-transcription of overlapped segments would need an
   in-domain Chinese TSE model (for example trained on AISHELL/AliMeeting-style mixtures, which is out of scope since
   there is no training here) or an ASR that is itself overlap-aware. This extends F20 / F27: on mixtures the
   agreement signal that worked on clean and dom80 segments is gone.

Rules respected: D1 and R1 were never combined, references were used only in ORACLE/dev rows, the family was not
extended or run after gate 2 failed, and no training was done. GPU use was ≈ 18 min of process time with peak
≤ 5.9 GB, one recording per process. The ≈ 9 min of extraction includes ERes2Net, WeSep and MossFormer2 loads
(tse 2.0 min, sep 4.8 min of compute). ASR took 9.3 min: FireRed 6.1, Qwen3 3.2.


## Step 1 — segment set S (reference-free)

S = anchor segments ≥ 1 s, overlapping another anchor segment, not in the R7-B dom80 set (single-dominant Nemotron share < 0.8). `S_no_other` = no overlapping segment of a different speaker.

| recording | n_segs | n_ovl | n_ovl_ge1s | n_dom80 | n_S | S_dur_s | S_dur_median | S_dur_max | S_moss_chars | S_no_other |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 478 | 312 | 228 | 66 | 162 | 602.00 | 2.81 | 13.80 | 2733 | 1 |
| 20260909-1_R1 | 482 | 361 | 294 | 77 | 217 | 703.30 | 2.33 | 14.00 | 3064 | 3 |
| 20260909-6_D1 | 943 | 706 | 377 | 87 | 290 | 644.40 | 1.63 | 16.50 | 2996 | 12 |
| 20260909-6_R1 | 899 | 759 | 502 | 103 | 399 | 776.70 | 1.56 | 10.50 | 3324 | 20 |
| 20260915-6_D1 | 366 | 305 | 179 | 76 | 103 | 428.80 | 2.10 | 16.50 | 2196 | 0 |
| 20260915-6_R1 | 347 | 284 | 145 | 68 | 77 | 375.10 | 3.13 | 16.50 | 1919 | 1 |

## Step 2 — ORACLE ceiling (reference-aware, dev) and gate 1

Each S segment's text := the own (cpCER-assigned) reference speaker's characters inside the segment span.

| recording | anchor | ceiling | anchor_CER | ceiling_CER |
|---|---|---|---|---|
| 20260909-1_D1 | 28.88 | 20.05 | 29.36 | 21.91 |
| 20260909-1_R1 | 27.90 | 18.35 | 29.08 | 20.20 |
| 20260909-6_D1 | 47.51 | 39.18 | 47.64 | 42.11 |
| 20260909-6_R1 | 53.06 | 44.11 | 45.91 | 43.32 |
| 20260915-6_D1 | 19.05 | 17.17 | 22.24 | 20.37 |
| 20260915-6_R1 | 15.01 | 14.64 | 18.42 | 17.63 |

Mean: anchor D1 31.81 / R1 31.99 → ceiling D1 25.47 / R1 25.70 (gain 6.35 / 6.29 pp). In-sample = LOSO (no parameter). **Gate 1 (≥ 1.0 pp): PASSED.**

## Step 3–4 — enrolment and extraction

| recording | n_S | n_extracted | audio_s | enrol_s | tse_s | sep_s | peak_gb |
|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 162 | 162 | 699.20 | S02:40.0 S01:40.0 S03:2.9 S04:1.4 | 10.00 | 27.70 | 1.70 |
| 20260909-1_R1 | 217 | 217 | 833.50 | S02:33.9 S03:1.8 S01:40.0 S04:3.8 | 11.80 | 36.10 | 1.72 |
| 20260909-6_D1 | 290 | 290 | 818.40 | S03:33.0 S02:30.1 S04:40.0 S01:10.1 | 13.30 | 76.40 | 1.93 |
| 20260909-6_R1 | 399 | 399 | 1016.10 | S03:40.0 S01:14.7 S02:19.2 S04:2.4 | 36.60 | 129.30 | 1.47 |
| 20260915-6_D1 | 103 | 93 | 460.50 | S03:38.2 S01:2.6 S02:40.0 | 14.90 | 25.20 | 1.93 |
| 20260915-6_R1 | 77 | 77 | 421.30 | S01:14.8 S02:40.0 S04:1.2 S03:19.2 | 12.10 | 14.00 | 1.93 |

### Leakage diagnostic (ERes2Net-aug cosine of the output to own vs other speaker's enrolment)

| recording | version | n | n_with_other | cos_own | cos_other | margin | share_margin_ge_0_1 | share_own_gt_other |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | raw | 162 | 161 | 0.65 | 0.41 | 0.24 | 0.74 | 0.79 |
| 20260909-1_D1 | sep | 162 | 161 | 0.54 | 0.32 | 0.23 | 0.75 | 0.86 |
| 20260909-1_D1 | tse | 162 | 161 | 0.67 | 0.36 | 0.30 | 0.82 | 0.85 |
| 20260909-1_R1 | raw | 217 | 214 | 0.61 | 0.39 | 0.22 | 0.71 | 0.81 |
| 20260909-1_R1 | sep | 217 | 214 | 0.49 | 0.22 | 0.26 | 0.86 | 0.90 |
| 20260909-1_R1 | tse | 217 | 214 | 0.64 | 0.33 | 0.31 | 0.83 | 0.89 |
| 20260909-6_D1 | raw | 290 | 278 | 0.62 | 0.52 | 0.10 | 0.51 | 0.74 |
| 20260909-6_D1 | sep | 290 | 278 | 0.46 | 0.39 | 0.07 | 0.38 | 0.75 |
| 20260909-6_D1 | tse | 290 | 278 | 0.62 | 0.52 | 0.10 | 0.50 | 0.76 |
| 20260909-6_R1 | raw | 399 | 379 | 0.51 | 0.46 | 0.05 | 0.40 | 0.60 |
| 20260909-6_R1 | sep | 399 | 379 | 0.35 | 0.30 | 0.06 | 0.40 | 0.66 |
| 20260909-6_R1 | tse | 399 | 379 | 0.51 | 0.46 | 0.06 | 0.42 | 0.63 |
| 20260915-6_D1 | raw | 93 | 86 | 0.59 | 0.39 | 0.19 | 0.58 | 0.66 |
| 20260915-6_D1 | sep | 93 | 86 | 0.43 | 0.22 | 0.21 | 0.74 | 0.91 |
| 20260915-6_D1 | tse | 93 | 86 | 0.61 | 0.36 | 0.24 | 0.66 | 0.71 |
| 20260915-6_R1 | raw | 77 | 76 | 0.59 | 0.42 | 0.16 | 0.59 | 0.66 |
| 20260915-6_R1 | sep | 77 | 76 | 0.51 | 0.20 | 0.31 | 0.87 | 0.93 |
| 20260915-6_R1 | tse | 77 | 76 | 0.64 | 0.30 | 0.33 | 0.87 | 0.92 |
| all | raw | 1238 | 1194 | 0.58 | 0.45 | 0.13 | 0.55 | 0.71 |
| all | sep | 1238 | 1194 | 0.44 | 0.30 | 0.15 | 0.58 | 0.79 |
| all | tse | 1238 | 1194 | 0.60 | 0.42 | 0.18 | 0.61 | 0.76 |

## Step 5 — feasibility (ORACLE/dev)

Segment CER (%) on S vs the own speaker's reference chars in [start, end]: MOSS = anchor text; FR / QW on raw crop, WeSep TSE output, MossFormer2 selected stream.

| group | n_seg | ref_chars | MOSS | FR_raw | QW_raw | FR_tse | QW_tse | FR_sep | QW_sep |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1 D1 | 162 | 2589 | 31.52 | 47.05 | 45.04 | 46.58 | 45.19 | 46.27 | 46.89 |
| 20260909-1 R1 | 217 | 2962 | 29.91 | 46.29 | 43.75 | 45.95 | 43.32 | 41.63 | 40.78 |
| 20260909-6 D1 | 290 | 2177 | 66.24 | 72.30 | 74.05 | 74.51 | 74.28 | 85.30 | 81.58 |
| 20260909-6 R1 | 399 | 2166 | 90.81 | 111.03 | 111.91 | 109.05 | 112.14 | 116.07 | 112.74 |
| 20260915-6 D1 | 93 | 1954 | 32.04 | 40.53 | 40.63 | 37.62 | 39.05 | 43.14 | 39.41 |
| 20260915-6 R1 | 77 | 1741 | 29.01 | 39.40 | 36.65 | 39.12 | 31.36 | 33.08 | 32.85 |
| 20260909-1 pooled | 379 | 5551 | 30.66 | 46.64 | 44.35 | 46.24 | 44.19 | 43.79 | 43.63 |
| 20260909-6 pooled | 689 | 4343 | 78.49 | 91.62 | 92.93 | 91.73 | 93.16 | 100.64 | 97.12 |
| 20260915-6 pooled | 170 | 3695 | 30.61 | 40.00 | 38.76 | 38.32 | 35.43 | 38.40 | 36.32 |
| all D1 | 545 | 6720 | 42.92 | 53.33 | 53.15 | 53.02 | 52.83 | 58.01 | 55.95 |
| all R1 | 693 | 6869 | 48.89 | 64.96 | 63.44 | 64.11 | 61.99 | 62.93 | 61.46 |
| all pooled | 1238 | 13589 | 45.93 | 59.21 | 58.36 | 58.63 | 57.46 | 60.50 | 58.74 |

Agreement of FR and QW against MOSS: `agree_sub_rate` = agreed-substitution slots / MOSS chars; precision = (changed − net) / (2·changed) with semi-global error vs own-speaker reference in [start−1, end+1] (`_own`) or all speakers' reference (`_allspk`, the R6-B / R7-B O_acc target).

| group | version | agree_sub_rate | n_agree_sub | prec_sub_own | prec_sub_allspk | n_agree_ins_chars | prec_ins_own | prec_ins_allspk |
|---|---|---|---|---|---|---|---|---|
| 20260909-1 D1 | raw | 0.07 | 187 | 0.45 | 0.48 | 33 | 0.17 | 0.30 |
| 20260909-1 D1 | tse | 0.06 | 177 | 0.46 | 0.48 | 23 | 0.17 | 0.24 |
| 20260909-1 D1 | sep | 0.08 | 209 | 0.44 | 0.47 | 23 | 0.24 | 0.30 |
| 20260909-1 R1 | raw | 0.06 | 190 | 0.44 | 0.46 | 12 | 0.21 | 0.42 |
| 20260909-1 R1 | tse | 0.07 | 205 | 0.41 | 0.43 | 18 | 0.31 | 0.31 |
| 20260909-1 R1 | sep | 0.09 | 266 | 0.47 | 0.47 | 43 | 0.28 | 0.26 |
| 20260909-6 D1 | raw | 0.06 | 188 | 0.56 | 0.56 | 69 | 0.23 | 0.28 |
| 20260909-6 D1 | tse | 0.07 | 207 | 0.53 | 0.53 | 58 | 0.24 | 0.28 |
| 20260909-6 D1 | sep | 0.07 | 201 | 0.44 | 0.49 | 39 | 0.13 | 0.19 |
| 20260909-6 R1 | raw | 0.07 | 227 | 0.56 | 0.55 | 91 | 0.12 | 0.31 |
| 20260909-6 R1 | tse | 0.06 | 215 | 0.55 | 0.55 | 58 | 0.16 | 0.23 |
| 20260909-6 R1 | sep | 0.10 | 322 | 0.48 | 0.50 | 114 | 0.13 | 0.17 |
| 20260915-6 D1 | raw | 0.03 | 71 | 0.56 | 0.60 | 18 | 0.64 | 0.64 |
| 20260915-6 D1 | tse | 0.04 | 78 | 0.58 | 0.60 | 22 | 0.57 | 0.55 |
| 20260915-6 D1 | sep | 0.05 | 98 | 0.56 | 0.56 | 27 | 0.56 | 0.43 |
| 20260915-6 R1 | raw | 0.03 | 67 | 0.44 | 0.61 | 35 | 0.07 | 0.21 |
| 20260915-6 R1 | tse | 0.03 | 49 | 0.53 | 0.58 | 11 | 0.18 | 0.27 |
| 20260915-6 R1 | sep | 0.04 | 68 | 0.64 | 0.61 | 10 | 0.65 | 0.50 |
| 20260909-1 pooled | raw | 0.07 | 377 | 0.45 | 0.47 | 45 | 0.18 | 0.33 |
| 20260909-1 pooled | tse | 0.07 | 382 | 0.43 | 0.45 | 41 | 0.23 | 0.27 |
| 20260909-1 pooled | sep | 0.08 | 475 | 0.46 | 0.47 | 66 | 0.27 | 0.27 |
| 20260909-6 pooled | raw | 0.07 | 415 | 0.56 | 0.55 | 160 | 0.17 | 0.29 |
| 20260909-6 pooled | tse | 0.07 | 422 | 0.54 | 0.54 | 116 | 0.20 | 0.26 |
| 20260909-6 pooled | sep | 0.08 | 523 | 0.46 | 0.50 | 153 | 0.13 | 0.18 |
| 20260915-6 pooled | raw | 0.03 | 138 | 0.50 | 0.61 | 53 | 0.26 | 0.36 |
| 20260915-6 pooled | tse | 0.03 | 127 | 0.56 | 0.59 | 33 | 0.44 | 0.45 |
| 20260915-6 pooled | sep | 0.04 | 166 | 0.59 | 0.58 | 37 | 0.58 | 0.45 |
| all D1 | raw | 0.06 | 446 | 0.51 | 0.53 | 120 | 0.28 | 0.34 |
| all D1 | tse | 0.06 | 462 | 0.51 | 0.52 | 103 | 0.30 | 0.33 |
| all D1 | sep | 0.07 | 508 | 0.47 | 0.50 | 89 | 0.29 | 0.29 |
| all R1 | raw | 0.06 | 484 | 0.50 | 0.52 | 138 | 0.12 | 0.29 |
| all R1 | tse | 0.06 | 469 | 0.49 | 0.50 | 87 | 0.20 | 0.25 |
| all R1 | sep | 0.08 | 656 | 0.49 | 0.50 | 167 | 0.20 | 0.21 |
| all pooled | raw | 0.06 | 930 | 0.50 | 0.53 | 258 | 0.19 | 0.31 |
| all pooled | tse | 0.06 | 931 | 0.50 | 0.51 | 190 | 0.25 | 0.29 |
| all pooled | sep | 0.07 | 1164 | 0.48 | 0.50 | 256 | 0.23 | 0.24 |

Subsets passing the cosine gate (cos_own − cos_other ≥ 0.1), pooled:

| version | n_seg_cosok | share | prec_sub_own | prec_ins_own | MOSS | FR | QW |
|---|---|---|---|---|---|---|---|
| tse | 775 | 0.63 | 0.52 | 0.35 | 35.83 | 44.10 | 43.21 |
| sep | 737 | 0.60 | 0.50 | 0.33 | 35.16 | 44.75 | 44.13 |

**Gate 2 (pooled own-speaker agreed-substitution precision ≥ 0.55 on tse or sep): FAILED** (raw 0.505, tse 0.498, sep 0.480).

## GPU

| step | runs | process_min | peak_gb |
|---|---|---|---|
| extract (ERes2Net + WeSep + MossFormer2) | 6 | 8.93 | 1.93 |
| asr FireRedTeam/FireRedASR2-AED raw | 6 | 2.03 | 5.89 |
| asr Qwen/Qwen3-ASR-1.7B raw | 6 | 1.10 | 5.55 |
| asr FireRedTeam/FireRedASR2-AED tse | 6 | 2.17 | 5.89 |
| asr Qwen/Qwen3-ASR-1.7B tse | 6 | 1.02 | 5.55 |
| asr FireRedTeam/FireRedASR2-AED sep | 6 | 1.93 | 5.89 |
| asr Qwen/Qwen3-ASR-1.7B sep | 6 | 1.04 | 5.55 |

## Pre-registration (verbatim, written before any number)


Written 2026-12-12 before any segment count, ceiling, extraction, ASR or score of this experiment was computed.

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording
D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01). Segment times and labels are those of the round-4 text anchor
`moss-diarg__nemotron3__beam2__M3-diar+c0.05` (index i identical). D1 and R1 are independent tracks; parameters shared;
LOSO = hold out one session (both devices), pick the config with the lowest mean cpCER over the other 4 recordings
(ties → family order) (`clean_seg_asr.loso_shared`). cpCER only through `p2score` / `scripts/score_systems.py`.
References are read only by the scorer, the ORACLE ceiling, the ORACLE/dev feasibility table and ORACLE accuracy columns.
Code: `mtasr/ensemble/ovl_retx.py`.

## 1. Segment set S (reference-free)
Anchor segments with duration ≥ 1 s that overlap another anchor segment (`clean_seg_asr.clean_flags` False) and are
NOT in the R7-B dom80 set (`asr_ens2.ovl_targets(key, 0.8)`), i.e. single-dominant Nemotron share < 0.8
(`asr_ens2.dominance`). Disjoint from the adopted text step by construction (checked: anchor text on S == round-4 text).
Reported: count and duration per recording.

## 2. ORACLE ceiling and GATE 1
Each S segment's text := the reference characters of the reference speaker that the cpCER assignment of the anchor
maps to the segment's speaker, inside [start, end] (proportional cut, `ovl_tse.ref_text_in`); unassigned speaker → "".
Score per recording. **Gate 1: continue only if the ceiling improves the anchor by ≥ 1.0 pp (mean over sessions) on
at least one track.**

## 3. Enrolment
Per anchor speaker s (Hungarian-mapped to Nemotron column k, `ovl_tse.nemo_map`): anchor segments of s ≥ 1 s on which
exactly one Nemotron speaker, k, is active on ≥ 90 % of frames, longest first, concatenated up to 40 s
(`ovl_tse.enrol_segments`, 16 kHz). ERes2Net-aug (`reattr2.ERes2NetAugEmbedder`) embedding of the enrolment.
Speakers without enrolment: their S segments keep the anchor text (counted).

## 4. Extraction (crop = [start − 0.3, end + 0.3] s, 16 kHz mixture)
- `tse`: WeSep BSRNN + ECAPA (`tse.wesep.WeSepTSE`, `envs/wesep_model`), enrolment waveform of the segment's own speaker.
- `sep`: MossFormer2_SS_16K 2-speaker separation of the crop (`separation.mossformer2`), the stream with the higher
  ERes2Net-aug cosine to the own enrolment kept (least-squares gain to the crop).
- `raw`: the unprocessed crop.
- "Other speaker" of a segment: anchor speaker (≠ own) of the overlapping anchor segment with the largest time overlap;
  if it has no enrolment → none. Leakage diagnostic: ERes2Net-aug cosine of each output (tse/sep/raw) to own vs other
  enrolment; reported as means and share with cos_own − cos_other ≥ 0.1.

## 5. ASR and feasibility (dev) — GATE 2
FireRedASR2-AED and Qwen3-ASR-1.7B (existing workers, own venvs, `asr_ens.WORKER_BATCH`) on each version; caches
`results/phase2/ovl_retx/asr/<version>/<model>/<rec>.json`.
Target (ORACLE/dev) for a segment = own-speaker reference chars (as in §2). Feasibility table per session, per device
and pooled: segment CER = Σ Levenshtein(text, target in [start, end]) / Σ |target| for MOSS (anchor text) and FR / QW on
raw / tse / sep. Agreement (per version): FR and QW are each Levenshtein-aligned to the MOSS characters
(`asr_ens.align`); an **agreed substitution** = slot where both give the same character ≠ MOSS's (deletions excluded);
an **agreed insertion** = gap where both insert the same non-empty string. Agreement rate = agreed-substitution slots /
MOSS chars. **Agreement precision** = per segment apply all agreed substitutions (resp. insertions) to the MOSS text,
error = semi-global edit distance (`clean_seg_asr.semiglobal`) to the own-speaker reference chars in [start − 1, end + 1];
precision = (changed − net) / (2 · changed), summed over segments (the R6-B / R7-B O_acc formula, with the own speaker's
reference instead of all speakers'). Also reported with the R6-B/R7-B all-speaker window target (comparability).
**Gate 2: run §6 only if, on `tse` or `sep`, the pooled (all 6 recordings) agreement precision of agreed substitutions
(own-speaker target) is ≥ 0.55.** Otherwise write the table and stop.

## 6. Family (8 configs, fixed order) — on S only, all other segments = anchor
Voting = `asr_ens.vote` star alignment on the MOSS backbone, MOSS weight 1.5, FR 1, QW 1 (a non-MOSS option needs
both voters):
1. `tse-sub`: substitutions only (`vote(..., sub_only=True)`), FR/QW from `tse` audio;
2. `tse-subins`: substitutions + insertions where both agree (deletions never applied);
3. `sep-sub`; 4. `sep-subins`: the same on `sep` audio;
5. `tse-sub-cos`; 6. `tse-subins-cos`: as 1/2, applied only on segments whose `tse` output has
   cos_own − cos_other ≥ 0.1 (no other speaker → gate passes);
7. `sep-sub-cos`; 8. `sep-subins-cos`: as 5/6 with the `sep` output's cosines.
Reported: in-sample and family-LOSO per recording, cpCER with S/I/D rates, changed and inserted characters,
ORACLE accuracy (own-speaker target as §5 and `asr_ens.oracle_changes`), speaker-agnostic CER of the output.
Hyps `hyps/moss-ovlretx__<cfg>` and `hyps/moss-ovlretx__loso`.

## 7. Adoption rule
The family-LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is
worse than the anchor by > 0.3 pp. The family is not extended after seeing results.

Note: the adopted "rover3w1.5" step (R6-B/R7-B) uses `asr_ens.vote(..., sub_only=False)`, i.e. agreed insertions and
deletions were already allowed there; on S the family above separates substitution-only and +insertion as specified.


