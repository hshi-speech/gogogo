# R20-A — additional independent extraction views on S for the CN fusion

Code `mtasr/ensemble/r20a.py`, extraction worker `mtasr/ensemble/r20a_workers/extract_worker.py`; logs `logs/phase2/r20a*.log`; caches `results/phase2/r20a/{audio,asr,extract}/`; pre-registration copied below. Adopted best `hyps/moss-r18__compose-insample`: D1 31.18 / R1 31.41 in-sample, LOSO 31.21 / 31.44.

**Interpretation.** Both new views are *independent* of the existing voters (error-set Jaccard 0.09–0.12 with MOSS and with every raw/TSE/sep voter) but far *weaker*: segment CER 70–77 on S against 57–61 for the raw/TSE/sep voters and 46 for MOSS, and their speaker-embedding margins (0.08 USEF, 0.11 SepFormer-WHAMR) are below even the raw crop's 0.14 — they remove energy without separating the own speaker (USEF is 8 kHz band-limited, SepFormer-WHAMR was trained on English WHAMR!). As voters they do what F35 predicted for weak independent views: the in-sample best config (`+ALL-w3`, 31.07 / 31.37) gains on the hard session 20260909-6 (−0.64 / −0.29) and loses on 20260915-6 (+0.26 / +0.02); the folds disagree (`+ALL-w3` / `ADO` / `+ALL-w3`) and the family LOSO is 31.28 / 31.47 against the adopted 31.21 / 31.44 with a worst recording of +0.26 — a fail on both tracks and on the per-recording guard. Precision of the changes is unchanged (0.60–0.64 vs 0.61) while 1.3–1.5× as many characters move. Conclusion: the three existing front-end views exhaust what independent *weak* views can add; a further view would have to be close to MOSS in quality on these mixtures, which no openly available extraction model is (F28, F29, F35).

## Views, installation, licences

**Install / licence facts.** WeSep model zoo: no checkpoint beyond the BSRNN-VoxCeleb1 one already used as `tse`. TD-SpeakerBeam 16 kHz (HF `wyz/librimix_tse_clean_2mix_training_td_speakerbeam_16k`, ESPnet, no licence on the card): runs in `envs/spkbeam/venv` but ignores the enrolment (output = mixture at −21…−24 dB, < 1 dB difference across enrolments) — dropped before any ASR. USEF-TSE (github ZBang/USEF-TSE, HF `ZBang/USEF-TSE`; TF-GridNet trained on WHAMR!, 8 kHz): **CC BY-NC 4.0 (non-commercial)** — view `usef`, `envs/usef_tse/venv`. SepFormer-WHAMR16k (HF `speechbrain/sepformer-whamr16k`, Apache-2.0): blind separator, stream chosen by ERes2Net-aug cosine to the enrolment — view `sfwhamr`, `envs/sepformer_whamr/venv`. Not set up: ConVoiFilter (Colab-only code), SpEx+ (8 kHz WSJ0, licence unclear), a Chinese-tuned SepFormer (no licence), MossFormer2-WHAMR (same architecture as the existing `sep` view). All new venvs: torch 2.9.1+cu128, installed with the project's uv index flags; no other venv touched. GPU: extraction 20–60 s per recording per view at ≤ 3.4 GB; 5-best decodes with the R18 n-best workers (FireRed ≤ 6 GB, Qwen3 small beam batches).

## Dev 1 — leakage: ERes2Net-aug cosine of the extracted audio to the own vs the other speaker's enrolment

Pooled over the 6 recordings (segments whose other speaker has an enrolment); raw / tse / sep from `ovl_retx/extract`:

| view | n | cos_own | cos_other | margin | share_margin_ge_0_1 |
|---|---|---|---|---|---|
| raw | 1194 | 0.58 | 0.45 | 0.14 | 0.55 |
| sep | 1194 | 0.44 | 0.30 | 0.14 | 0.58 |
| sfwhamr | 1194 | 0.30 | 0.19 | 0.11 | 0.50 |
| tse | 1194 | 0.60 | 0.42 | 0.18 | 0.61 |
| usef | 1194 | 0.26 | 0.18 | 0.08 | 0.42 |

Margin (cos_own − cos_other) per recording:

| recording | raw | sep | sfwhamr | tse | usef |
|---|---|---|---|---|---|
| 0909-1_D1 | 0.24 | 0.23 | 0.18 | 0.30 | 0.12 |
| 0909-1_R1 | 0.23 | 0.26 | 0.22 | 0.31 | 0.16 |
| 0909-6_D1 | 0.10 | 0.07 | 0.04 | 0.10 | 0.04 |
| 0909-6_R1 | 0.05 | 0.06 | 0.03 | 0.06 | 0.03 |
| 0915-6_D1 | 0.19 | 0.21 | 0.14 | 0.23 | 0.09 |
| 0915-6_R1 | 0.16 | 0.31 | 0.20 | 0.33 | 0.21 |

## Dev 2 — voter quality on S (1,238 segments, own-speaker reference in [start, end], ORACLE/dev)

`CER_top1` = first hypothesis of the beam-5 / 5-best list (the decode the CN uses; existing voters from the R18 caches), `CER_adopted_1best` = the adopted 1-best (FireRed beam 3, Qwen3 greedy), `same_text_as_raw` = share of segments whose top-1 equals the same model's top-1 on the raw crop; per-session columns = CER_top1.

| voter | CER_top1 | 0909-1 | 0909-6 | 0915-6 | CER_adopted_1best | CER_5best_oracle | same_text_as_raw |
|---|---|---|---|---|---|---|---|
| MOSS | 45.93 | 30.70 | 78.50 | 30.60 | - | - | - |
| FR_raw | 58.18 | 45.80 | 90.10 | 39.30 | 59.21 | 49.88 | 1.00 |
| FR_tse | 58.05 | 45.60 | 90.00 | 39.20 | 58.63 | 49.58 | 0.54 |
| FR_sep | 60.84 | 43.30 | 102.10 | 38.70 | 60.50 | 51.95 | 0.13 |
| QW_raw | 58.37 | 44.50 | 93.00 | 38.50 | 58.36 | 51.89 | 1.00 |
| QW_tse | 57.30 | 43.70 | 93.40 | 35.30 | 57.46 | 51.03 | 0.43 |
| QW_sep | 58.87 | 43.20 | 98.00 | 36.30 | 58.74 | 53.08 | 0.09 |
| FR_usef | 75.13 | 72.70 | 100.90 | 48.40 | - | 67.08 | 0.03 |
| QW_usef | 70.39 | 66.50 | 97.00 | 44.90 | - | 65.12 | 0.04 |
| FR_sfwhamr | 76.71 | 69.50 | 109.10 | 49.40 | - | 69.07 | 0.04 |
| QW_sfwhamr | 76.29 | 70.20 | 105.80 | 50.80 | - | 70.60 | 0.04 |

## Dev 3 — independence: Jaccard of error sets (R13-A definition: same reference position and same hypothesis output), all S

| voter | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | FR_usef | QW_usef | FR_sfwhamr | QW_sfwhamr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSS | 1.00 | 0.22 | 0.22 | 0.18 | 0.22 | 0.22 | 0.17 | 0.09 | 0.10 | 0.10 | 0.09 |
| FR_raw | 0.22 | 1.00 | 0.55 | 0.23 | 0.27 | 0.25 | 0.18 | 0.11 | 0.11 | 0.11 | 0.10 |
| FR_tse | 0.22 | 0.55 | 1.00 | 0.23 | 0.25 | 0.28 | 0.19 | 0.11 | 0.10 | 0.12 | 0.09 |
| FR_sep | 0.18 | 0.23 | 0.23 | 1.00 | 0.19 | 0.19 | 0.28 | 0.11 | 0.10 | 0.11 | 0.09 |
| QW_raw | 0.22 | 0.27 | 0.25 | 0.19 | 1.00 | 0.51 | 0.23 | 0.11 | 0.12 | 0.10 | 0.11 |
| QW_tse | 0.22 | 0.25 | 0.28 | 0.19 | 0.51 | 1.00 | 0.23 | 0.11 | 0.12 | 0.10 | 0.11 |
| QW_sep | 0.17 | 0.18 | 0.19 | 0.28 | 0.23 | 0.23 | 1.00 | 0.10 | 0.11 | 0.09 | 0.10 |
| FR_usef | 0.09 | 0.11 | 0.11 | 0.11 | 0.11 | 0.11 | 0.10 | 1.00 | 0.26 | 0.10 | 0.10 |
| QW_usef | 0.10 | 0.11 | 0.10 | 0.10 | 0.12 | 0.12 | 0.11 | 0.26 | 1.00 | 0.09 | 0.11 |
| FR_sfwhamr | 0.10 | 0.11 | 0.12 | 0.11 | 0.10 | 0.10 | 0.09 | 0.10 | 0.09 | 1.00 | 0.18 |
| QW_sfwhamr | 0.09 | 0.10 | 0.09 | 0.09 | 0.11 | 0.11 | 0.10 | 0.10 | 0.11 | 0.18 | 1.00 |

Summary (new voters first; existing voters for comparison, their mean is over the other 5):

| voter | mean_J_vs_existing_6 | mean_J_same_model | J_vs_MOSS |
|---|---|---|---|
| FR_usef | 0.11 | 0.11 | 0.09 |
| QW_usef | 0.11 | 0.12 | 0.10 |
| FR_sfwhamr | 0.11 | 0.11 | 0.10 |
| QW_sfwhamr | 0.10 | 0.11 | 0.09 |
| FR_raw | 0.30 | 0.39 | 0.22 |
| FR_tse | 0.30 | 0.39 | 0.22 |
| FR_sep | 0.23 | 0.23 | 0.18 |
| QW_raw | 0.29 | 0.37 | 0.22 |
| QW_tse | 0.29 | 0.37 | 0.22 |
| QW_sep | 0.22 | 0.23 | 0.17 |

## Fusion family (S class; CD fixed at the adopted CN-n5)

Reproduction check: `ADO` rebuilt here vs `moss-r18__compose-insample` → segments differing {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}.

In-sample; Δ vs the adopted system per recording:

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ADO | 31.18 | 31.41 | 28.48 (+0.00) | 27.15 (+0.00) | 46.48 (+0.00) | 52.24 (+0.00) | 18.57 (+0.00) | 14.83 (+0.00) | +0.00 | 13.80/4.71/12.68 | 15.33/4.11/11.97 | 0 |
| +usef | 31.17 | 31.40 | 28.47 (-0.01) | 27.31 (+0.16) | 46.28 (-0.20) | 52.01 (-0.23) | 18.75 (+0.18) | 14.86 (+0.03) | +0.18 | 13.63/4.38/13.16 | 15.21/3.95/12.23 | 551 |
| +sfwhamr | 31.21 | 31.45 | 28.48 (+0.00) | 27.30 (+0.15) | 46.38 (-0.10) | 52.10 (-0.14) | 18.77 (+0.20) | 14.95 (+0.12) | +0.20 | 13.75/4.49/12.97 | 15.17/4.02/12.26 | 469 |
| +ALL-w3 | 31.07 | 31.37 | 28.54 (+0.05) | 27.31 (+0.16) | 45.84 (-0.64) | 51.95 (-0.29) | 18.84 (+0.26) | 14.85 (+0.02) | +0.26 | 13.37/4.12/13.57 | 14.84/3.86/12.68 | 936 |
| +ALL-w4 | 31.20 | 31.35 | 28.39 (-0.09) | 27.22 (+0.07) | 46.28 (-0.20) | 51.95 (-0.29) | 18.93 (+0.36) | 14.86 (+0.03) | +0.36 | 13.73/4.32/13.15 | 14.99/4.01/12.34 | 754 |

Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6; selection on the other two sessions by the mean of D1 and R1, ties → family order):

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted | folds pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| family LOSO | 31.28 | 31.47 | 28.54 (+0.05) | 27.31 (+0.16) | 46.48 (+0.00) | 52.24 (+0.00) | 18.84 (+0.26) | 14.85 (+0.02) | +0.26 | 13.57/4.59/13.13 | 15.28/4.01/12.18 | 466 | +ALL-w3 / ADO / +ALL-w3 |

**Verdict**: family LOSO 31.28 / 31.47 vs 31.21 / 31.44, worst recording +0.26 pp → **FAIL — not adopted**

## Dev 4 — precision of the changes vs MOSS on S (ORACLE/dev, plain Levenshtein vs the own-speaker reference in [start, end], F34)

prec = (changed − net) / (2·changed); cells `prec (changed chars, net error change)`, net < 0 = fewer errors; `w(a,b]` = total voter weight of the winning option (support; anchor 3, or 4 for +ALL-w4).

| cfg | all | sub | ins | del | w(10,11] | w(3,4] | w(4,5] | w(5,6] | w(6,7] | w(7,8] | w(8,9] | w(9,10] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ADO | 0.606 (1437, -305) | 0.569 (867, -120) | 0.331 (83, +28) | 0.719 (487, -213) | — | 0.554 (460, -50) | 0.587 (398, -69) | 0.653 (453, -139) | 0.738 (126, -60) | — | — | — |
| +usef | 0.600 (1773, -355) | 0.556 (966, -109) | 0.355 (62, +18) | 0.678 (745, -265) | — | 0.484 (403, +13) | 0.597 (419, -81) | 0.612 (388, -87) | 0.713 (275, -117) | 0.645 (221, -64) | 0.754 (67, -34) | — |
| +sfwhamr | 0.602 (1687, -345) | 0.552 (970, -100) | 0.333 (54, +18) | 0.698 (663, -262) | — | 0.535 (391, -27) | 0.584 (405, -68) | 0.631 (405, -106) | 0.631 (263, -69) | 0.702 (163, -66) | 0.717 (60, -26) | — |
| +ALL-w3 | 0.611 (2061, -456) | 0.546 (1033, -96) | 0.429 (35, +5) | 0.683 (993, -364) | 0.667 (39, -13) | 0.533 (352, -23) | 0.593 (399, -74) | 0.596 (397, -76) | 0.660 (332, -106) | 0.676 (270, -95) | 0.701 (179, -72) | 0.688 (93, -35) |
| +ALL-w4 | 0.641 (1415, -398) | 0.577 (666, -103) | 0.523 (22, -1) | 0.703 (727, -295) | 0.667 (39, -13) | — | 0.594 (266, -50) | 0.611 (315, -70) | 0.646 (274, -80) | 0.695 (249, -97) | 0.701 (179, -72) | 0.688 (93, -35) |

By the support the new views give to the winning option (new = summed CN weight of the new voters; half = number of new views, i.e. half of their total weight):

| cfg | new=0 | new<half | new>=half |
|---|---|---|---|
| +usef | 0.542 (514, -43) | 0.562 (251, -31) | 0.640 (1008, -283) |
| +sfwhamr | 0.588 (553, -97) | 0.574 (305, -45) | 0.628 (829, -212) |
| +ALL-w3 | 0.560 (260, -31) | 0.580 (733, -117) | 0.648 (1068, -317) |
| +ALL-w4 | 0.618 (123, -29) | 0.610 (440, -97) | 0.662 (852, -276) |

+ALL-w3: precision by the existing 7 voters' support (rows, `(a,b]` = old weight + anchor) × the new views' support (columns):

| old | new<half | new=0 | new>=half |
|---|---|---|---|
| (3,4] | — | — | 0.700 (80, -32) |
| (4,5] | 0.508 (63, -1) | — | 0.621 (116, -28) |
| (5,6] | 0.521 (119, -5) | — | 0.631 (183, -48) |
| (6,7] | 0.572 (208, -30) | 0.481 (108, +4) | 0.658 (206, -65) |
| (7,8] | 0.581 (166, -27) | 0.588 (91, -16) | 0.636 (169, -46) |
| (8,9] | 0.674 (141, -49) | 0.647 (58, -17) | 0.669 (228, -77) |
| (9,10] | 0.667 (36, -12) | 0.833 (3, -2) | 0.773 (86, -47) |

Per recording (all S edits):

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 |
|---|---|---|---|---|---|---|
| +ALL-w3 | 0.55 (370, -36) | 0.56 (398, -48) | 0.66 (516, -170) | 0.65 (441, -131) | 0.62 (182, -42) | 0.59 (154, -29) |
| +ALL-w4 | 0.60 (241, -46) | 0.59 (276, -52) | 0.68 (365, -129) | 0.70 (301, -121) | 0.61 (132, -28) | 0.61 (100, -22) |
| +sfwhamr | 0.57 (297, -39) | 0.57 (329, -47) | 0.64 (398, -115) | 0.61 (371, -82) | 0.63 (157, -40) | 0.58 (135, -22) |
| +usef | 0.56 (318, -37) | 0.57 (341, -45) | 0.65 (434, -129) | 0.63 (387, -98) | 0.62 (161, -38) | 0.53 (132, -8) |
| ADO | 0.57 (253, -36) | 0.61 (271, -61) | 0.62 (354, -87) | 0.60 (325, -62) | 0.68 (134, -47) | 0.56 (100, -12) |

## GPU

| step | processes | process_min | audio_min | peak_gb | gpu_wait_min |
|---|---|---|---|---|---|
| extract usef | 6 | 4.40 | 70.80 | 3.38 | 7.00 |
| post usef | 6 | 1.30 | 0.00 | 3.68 | 0.00 |
| extract sfwhamr | 6 | 2.30 | 70.80 | 2.62 | 0.00 |
| post sfwhamr | 6 | 2.10 | 0.00 | 3.68 | 0.00 |
| asr usef FireRedTeam/FireRedASR2-AED | 6 | 5.60 | 70.80 | 6.68 | 0.00 |
| asr usef Qwen/Qwen3-ASR-1.7B | 6 | 8.20 | 70.80 | 5.84 | 0.00 |
| asr sfwhamr FireRedTeam/FireRedASR2-AED | 6 | 6.30 | 70.80 | 7.41 | 1.00 |
| asr sfwhamr Qwen/Qwen3-ASR-1.7B | 6 | 8.70 | 70.80 | 5.89 | 0.00 |
| TOTAL | 48 | 38.90 | - | 7.41 | 8.00 |

## Pre-registration (verbatim)

# R20-A pre-registration — additional independent extraction views on S for the CN fusion

Written 2026-12-12, after installing the candidates and running reference-free smoke tests on 5 crops of 20260909-1_D1,
**before any ASR decode on a new view and before any fusion output, precision or cpCER**. Known beforehand: all ledger
rows to R18, F28, F29, F34, F35, F36; `results/phase2/fe_fusion` (precision rises with the number of independent views).

**Adopted best** `hyps/moss-r18__compose-insample`: D1 31.18 / R1 31.41 in-sample, LOSO **31.21 / 31.44**; per recording
D1 28.48 / 46.48 / 18.57, R1 27.15 / 52.24 / 14.83. **Adoption rule**: family-LOSO ≤ 31.21 (D1) and ≤ 31.44 (R1) and no
recording of the LOSO system worse than the adopted best by > 0.3 pp. Protocol: D1 / R1 independent, never combined at
inference; one parameter set shared by both devices; LOSO = hold out one session (both devices), select on the other 4
recordings by their mean (`clean_seg_asr.loso_shared`, ties → family order as listed). References only in dev rows and the
scorer. No training. No family extension after results are seen.

## Candidates checked (availability, licence)
- WeSep model zoo: the ModelScope dataset `wenet/wesep_pretrained_models` holds one checkpoint only
  (`bsrnn_ecapa_vox1`, already used as `tse`); no TF-GridNet / DPCCN TSE checkpoint is published → none new.
- **TD-SpeakerBeam** 16 kHz, Libri2Mix-clean (HF `wyz/librimix_tse_clean_2mix_training_td_speakerbeam_16k`, ESPnet; no
  licence on the card; `last.ckpt` per its inference.yaml): installs and runs (venv `envs/spkbeam/venv`, espnet 202511),
  but the smoke probe shows it is **enrolment-insensitive** on this data: for 4 crops × 4 enrolments (own / other
  speakers) × {3 s, 40 s} × input gain {1, 10} the output differs from the mixture by −21…−24 dB with < 1 dB spread
  across enrolments, i.e. it returns the mixture whatever the target (the WeSep failure of F28, stronger). A copy of the
  raw view would only dilute the vote (F35) → **dropped before ASR**.
- **USEF-TSE** (github ZBang/USEF-TSE, HF `ZBang/USEF-TSE`), TF-GridNet trained on WHAMR! (noisy + reverberant WSJ0-2mix),
  **8 kHz**, **CC BY-NC 4.0** (research only). Enrolment-sensitive in the same probe (outputs differ by up to 7 dB across
  enrolments) → **view `usef`**.
- **SepFormer WHAMR! 16 kHz** (HF `speechbrain/sepformer-whamr16k`, Apache-2.0), blind 2-stream separator trained on a
  different corpus (WHAMR!) than MossFormer2 → **view `sfwhamr`**.
- Not set up: ConVoiFilter (code only in a Colab notebook), SpEx+ (8 kHz WSJ0-2mix, licence unclear),
  `AlvinLo62/sepformer-whamr16k-tuning-zh` (no licence / provenance), MossFormer2-WHAMR (same architecture as the
  existing sep view).

## Step 1 — extraction (GPU, one recording per process, ≤ 8 GB, wait while < 10 GB free)
Crops, ids and enrolments exactly as `ovl_retx` (1,238 S segments; crop = [start − 0.3, end + 0.3] s; enrolment =
concatenation of `ovl_tse.enrol_segments`, ≤ 40 s, ≥ 1 s; reproduced and asserted). Worker
`mtasr/ensemble/r20a_workers/extract_worker.py` in the view's own venv (`envs/usef_tse/venv`, `envs/sepformer_whamr/venv`,
torch 2.9.1+cu128). `usef`: crop and enrolment resampled to 8 kHz, output back to 16 kHz, least-squares gain vs the crop
(WeSep rule). `sfwhamr`: two streams, the one with the higher ERes2Net-aug cosine to the own enrolment is kept and scaled
by the least-squares gain (ovl_retx rule). Whole crops (≤ 17.6 s), no windowing. Cache `results/phase2/r20a/audio/<view>/<rec>/`.

## Step 2 — ASR
R18 n-best workers on each view: FireRedASR2-AED beam 5 / 5-best (`5:5`, batches 8 / 120 s), Qwen3-ASR-1.7B beam 5 /
5-best (`b5n5`, beam batches 2 / 40 s, greedy decode not run — it caused the 12.4 GB peak). Cache
`results/phase2/r20a/asr/<view>/<model>/<rec>.json` (R18 schema).

## Step 3 — fusion family (fixed, 5 configs; class S only, CD fixed at the adopted CN-n5)
Machinery = R18 F-CN: each FR / QW voter's merged 5-best list aligned to the MOSS base, hypothesis j votes with its
posterior π_j; VibeVoice 1-best weight 1; weighted plurality, ties → MOSS, sub + ins + del.

| config | S voters | MOSS anchor |
|---|---|---|
| `ADO` | adopted: FR, QW × {raw, tse, sep} (CN 5-best) + VV | 3 |
| `+usef` | ADO + FR_usef, QW_usef (CN 5-best) | 3 |
| `+sfwhamr` | ADO + FR_sfwhamr, QW_sfwhamr | 3 |
| `+ALL-w3` | ADO + both new views | 3 |
| `+ALL-w4` | ADO + both new views | 4 |

Reproduction check before scoring: `ADO` must equal `moss-r18__compose-insample` on every segment.
**Family LOSO** over the 5 configs (`hyps/moss-r20a__family-loso`); verdict under the rule above. In-sample results per
config and recording reported, labelled in-sample.

## Dev / ORACLE (no decision use)
- Segment CER vs the own-speaker reference in [start, end] (plain Levenshtein) for every voter: top-1 of the 5-best list,
  5-best oracle, share of segments whose text equals the same model's raw-crop text; existing voters also with their
  adopted 1-best (MOSS 45.9; existing views 57–61).
- Leakage: ERes2Net-aug cos(own enrolment) − cos(other speaker's enrolment) of the extracted audio, per view and recording,
  next to raw / tse / sep.
- Independence: Jaccard of error sets (R13-A / R14-A definition) between all voters and MOSS.
- Precision of the S changes vs MOSS (plain Levenshtein, F34) per config: by edit type, by support bin, by the support the
  new views give to the winning option, per recording; S / I / D rates of every system.
- GPU minutes.
