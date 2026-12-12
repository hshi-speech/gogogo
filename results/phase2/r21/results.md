# R21 — complete SS + single-speaker-ASR pipelines (P-TSE, P-CSS, P-MF2), standalone and fused with the adopted system

## Summary and interpretation

Code `mtasr/ensemble/r21.py`; logs `logs/phase2/r21_{gpu,standalone,a,b,c,score,report}.log`; GPU 56 process-minutes. TSE took 12 min, embeddings 2.5, Qwen3 12.7 and FireRed 28.8; every process stayed ≤ 6.4 GB. All numbers are dev; in-sample vs LOSO is stated on each one.

**Standalone pipelines (no parameters, so in-sample = LOSO).**
- **P-TSE with VAD segmentation fails as a system:** 181 / 185 (FireRed), 193 / 195 (Qwen3).
  - Insertions are 147–167 %.
  - WeSep BSRNN is close to an identity on this audio (F28). Each speaker's stream carries everyone's speech: Silero hears 55–85 min across the K streams of a ~20-min recording. "Stream = speaker" therefore copies the whole conversation onto every label.
- **P-TSE with nemoseg segmentation (own Nemotron activity ± 0.3 s)** is a real system.
  - FireRed 41.45 / 38.67 (DER 22 / 23); Qwen3 41.86 / 38.97.
  - This is about P1 + 2 pp (P1 Nemotron-RTTM FireRed cascade: 39.27 / 37.35). The TSE stream adds nothing over the mixture; the dilated segments add some cross-talk.
- **P-CSS:** 53.6 / 48.1. **P-MF2:** 50.7 / 48.1.
  - Both are deletion-dominated (D 19–29 %).
  - Embedding attribution abstains on 6–14 % of segments, but 35–42 % on the hard session 20260909-6 (median margin 0.06–0.08 there vs 0.22–0.31 elsewhere).
  - CSS stream 1 is empty in 5 / 6 recordings.
- All pipelines produce the right speaker count (4 / 4 / 4 / 4 / 3 / 4).
- Ranking: nemoseg TSE ≈ P1 < MF2 ≈ CSS ≪ VAD-TSE. The adopted system (31.18 / 31.41) is 7–22 pp better than any of them.

**Independence (ORACLE/dev).**
- Identical-error Jaccard of the new pipelines vs MOSS is 0.15–0.18 on CD and 0.12–0.14 on S. Vs the existing voters it is 0.12–0.27, and vs VibeVoice 0.07–0.08.
- TSE-fr vs TSE-qw is 0.27–0.40, as expected for the same stream and segmentation.
- The voters are independent but weak. On their covered S segments:
  - TSE: 71–73 vs MOSS 46.
  - CSS / MF2: 56–57 vs MOSS 33. They cover only the easier 54–57 % of S.
- Precision-by-support (plain Levenshtein, F34): a new pipeline agreeing raises the precision of the top non-MOSS option at every support level.
  - S, k_old = 4: 0.43 → 0.59 (TSE-fr).
  - S, k_old = 6: 0.51 → 0.70.
  - CD, k_old = 2: 0.53 → 0.62.
  - Alone they are poor: k_old = 0 gives 0.13–0.18.

**A (anchor-privileged, 1-best voters added to the adopted CN-n5 fusion).**
- The reproduction check is exact: 0 differing segments.
- 8 of 10 configs pass the 0.55 gate; CD-TSEfrqw (0.54) and CD-ALL (0.49) fail.
- **CD family fails:** LOSO 31.44 / 31.58, worst +0.74 on 20260909-1_D1. On clean / dom80 the adopted CN rule is already at 0.61 precision, and one more 1-best vote tips weak 2-vote edits through.
- **S family passes the pre-registered rule:** LOSO **31.12 / 31.35** vs 31.21 / 31.44, worst recording +0.09 (20260909-1_R1).
  - Every fold picks `S-TSEfrqw`.
  - It changes 536 characters vs the adopted system; ORACLE 175 better / 64 worse segments.
  - In-sample S configs are 31.11–31.17 / 31.35–31.40. Every one of them is ≤ the adopted 31.18 / 31.41 and the worst recording is ≤ +0.15, so the result does not hinge on one config.
- **CDxS composition fails:** 31.38 / 31.52, because of CD.
- Caveat: the gain is −0.06 / −0.06 in-sample and −0.09 / −0.09 vs the adopted LOSO. That is the same order as the fold noise seen in R13-A / R17-B / R18.
- Mechanism: the VAD-TSE transcript, mapped onto the anchor's segment by speaker label and time, is a re-decode of the overlapped speech with different boundaries and longer context than the anchor-cropped voters. It acts as one more independent "yes" vote on S edits that already have 4–6 supporters, which is the R12-A effect in a different form.
- Cost: about 41 GPU-min of TSE + VAD-stream ASR per 6 recordings for this voter (two ASRs on K × the speech).

**B (SS+ASR pipelines fused without MOSS).**
- Equal-weight ROVER of {TSE-fr, TSE-qw, CSS, MF2} on the Nemotron frame: **47.57 / 45.20**.
  - That is better than every input except nemoseg (not an input), but 16 / 14 pp behind the adopted system.
  - Deletions are 24–25 %. On 20260909-6, only 2–3 voters remain on most segments.
- The reference-free MBR picks the adopted system on 6 / 6 recordings, so `moss-r21__B-mbr` equals the adopted system. It formally meets the rule, but only as a tie; it is not an improvement.

**C (union where the anchor has no same-speaker segment).**
- VAD variant: +100 to +180 pp (it inserts the whole conversation under every label).
- Nemoseg variant: +4.8 to +8.8 pp on 20260909-6 (both devices) and +0.1 to +0.6 elsewhere.
- Family LOSO 32.90 / 33.42, worst +5.82 → **FAIL**. As in R15-C, the anchor's "missing" speaker time is mostly Nemotron false alarm or the other speaker's speech.

**Verdicts.**
- A-S (`moss-r21__loso-S`, S-TSEfrqw): **PASS** (31.12 / 31.35 LOSO, worst +0.09). It is a candidate for adoption; the gain is small and costs about 41 GPU-min. The ledger owner decides.
- A-CD: FAIL. A-CDxS: FAIL. C: FAIL.
- B-rover: no adoption claim (47.6 / 45.2). B-mbr: equals the adopted system (no change).
- As standalone systems, complete SS + single-speaker-ASR pipelines confirm F1 / F14 / F28 / F29. None of the available front-ends separates this audio. Their value is only as weak, independent votes.

`EXPERIMENT_LEDGER.md`, `FAILURE_ANALYSIS.md` and `BEST_SYSTEM_*.md` were not edited.


Adopted `moss-r18__compose-insample`: D1 31.18 / R1 31.41 in-sample, LOSO 31.21 / 31.44. All standalone numbers are in-sample with no tuned parameter (= their LOSO).

## Front-ends, segmentation, attribution (reference-free)

| recording | front_end | streams | vad_speech_min | vad_segs | nemoseg_min | enrol_s | no_stream | assigned | abstain_rate | median_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | tse | 4 | 76.40 | 1698 | 28.70 | S01:40.0 S02:40.0 S03:2.9 S04:1.4 |  |  |  |  |
| 20260909-1_D1 | css | 3 | 22.10 | 586 |  |  |  | 540.00 | 0.08 | 0.28 |
| 20260909-1_D1 | mf2 | 2 | 26.90 | 577 |  |  |  | 519.00 | 0.10 | 0.28 |
| 20260909-1_R1 | tse | 4 | 69.20 | 1542 | 28.60 | S01:40.0 S02:33.9 S03:1.8 S04:3.8 |  |  |  |  |
| 20260909-1_R1 | css | 3 | 22.40 | 605 |  |  |  | 569.00 | 0.06 | 0.31 |
| 20260909-1_R1 | mf2 | 2 | 28.10 | 632 |  |  |  | 578.00 | 0.09 | 0.29 |
| 20260909-6_D1 | tse | 4 | 78.40 | 1233 | 32.90 | S01:10.1 S02:30.1 S03:33.0 S04:40.0 |  |  |  |  |
| 20260909-6_D1 | css | 3 | 22.10 | 569 |  |  |  | 368.00 | 0.35 | 0.07 |
| 20260909-6_D1 | mf2 | 2 | 39.40 | 435 |  |  |  | 254.00 | 0.42 | 0.06 |
| 20260909-6_R1 | tse | 4 | 85.10 | 1176 | 30.40 | S01:14.7 S02:19.2 S03:40.0 S04:2.4 |  |  |  |  |
| 20260909-6_R1 | css | 3 | 22.20 | 603 |  |  |  | 392.00 | 0.35 | 0.08 |
| 20260909-6_R1 | mf2 | 2 | 40.70 | 512 |  |  |  | 297.00 | 0.42 | 0.06 |
| 20260915-6_D1 | tse | 3 | 55.00 | 612 | 28.90 | S01:2.6 S02:40.0 S03:38.2 | S04 |  |  |  |
| 20260915-6_D1 | css | 3 | 23.20 | 415 |  |  |  | 377.00 | 0.09 | 0.26 |
| 20260915-6_D1 | mf2 | 2 | 28.30 | 356 |  |  |  | 306.00 | 0.14 | 0.22 |
| 20260915-6_R1 | tse | 4 | 65.70 | 834 | 30.20 | S01:14.8 S02:40.0 S03:19.2 S04:1.2 |  |  |  |  |
| 20260915-6_R1 | css | 3 | 24.40 | 380 |  |  |  | 345.00 | 0.09 | 0.30 |
| 20260915-6_R1 | mf2 | 2 | 28.00 | 390 |  |  |  | 345.00 | 0.12 | 0.30 |

Nemotron speech per recording ≈ 20 min; TSE streams are one per enrolled speaker, so the summed VAD time of the TSE streams is K × the speech the VAD hears on a stream.

## Standalone SS+ASR pipelines (cpCER %, dev, in-sample = LOSO; no parameters)

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | S/I/D D1 | S/I/D R1 | CER D1/R1 | DER D1/R1 | #spk per rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ss-asr__tse-fr | 181.22 | 184.60 | 225.96 | 207.44 | 192.69 | 206.84 | 125.01 | 139.53 | 28.6/147.2/5.4 | 25.8/155.6/3.2 | 173.7/180.3 | 163.4/167.1 | 4 4 4 4 3 4 |
| ss-asr__tse-qw | 193.08 | 194.94 | 238.39 | 211.84 | 213.36 | 232.67 | 127.48 | 140.32 | 28.1/160.0/5.0 | 25.0/167.1/2.9 | 186.2/191.1 | 165.8/170.1 | 4 4 4 4 3 4 |
| ss-asr__tse-fr-nemoseg | 41.45 | 38.67 | 42.15 | 41.89 | 56.18 | 54.27 | 26.01 | 19.85 | 23.4/8.2/9.8 | 21.8/7.4/9.4 | 43.4/40.5 | 22.2/23.0 | 4 4 4 4 3 4 |
| ss-asr__tse-qw-nemoseg | 41.86 | 38.97 | 42.41 | 41.53 | 56.83 | 56.41 | 26.34 | 18.96 | 24.6/7.2/10.1 | 22.2/6.7/10.1 | 44.0/40.6 | 21.3/21.9 | 4 4 4 4 3 4 |
| ss-asr__css-fr | 53.56 | 48.14 | 51.23 | 51.23 | 70.73 | 70.20 | 38.73 | 23.00 | 21.2/3.1/29.3 | 18.5/4.1/25.6 | 51.8/45.3 | 38.8/36.6 | 4 4 4 4 3 4 |
| ss-asr__mf2-fr | 50.65 | 48.09 | 51.19 | 49.86 | 73.61 | 74.63 | 27.15 | 19.78 | 20.9/4.9/24.8 | 19.8/8.9/19.3 | 46.5/42.9 | 40.5/38.8 | 4 4 4 4 3 4 |

Reference points: adopted 31.18 / 31.41; MOSS alone 38.72 / ≈37; P1 Nemotron-segmented FireRed cascade 39.27 / 37.35. Re-scored with `scripts/score_systems.py` → `scored/standalone/`.

## A. Pipelines as 1-best voters in the adopted CN fusion

### Abstention per pipeline × class (no same-speaker segment ≥ 50 % overlap, or speaker unmapped)

| pipeline | cls | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled |
|---|---|---|---|---|---|---|---|---|
| css-fr | CD | 0.12 | 0.10 | 0.43 | 0.38 | 0.03 | 0.01 | 0.21 |
| css-fr | S | 0.19 | 0.18 | 0.57 | 0.65 | 0.19 | 0.27 | 0.43 |
| mf2-fr | CD | 0.17 | 0.11 | 0.54 | 0.45 | 0.06 | 0.02 | 0.26 |
| mf2-fr | S | 0.23 | 0.23 | 0.64 | 0.67 | 0.20 | 0.20 | 0.46 |
| tse-fr | CD | 0.04 | 0.07 | 0.12 | 0.08 | 0.06 | 0.03 | 0.07 |
| tse-fr | S | 0.04 | 0.07 | 0.11 | 0.04 | 0.20 | 0.20 | 0.09 |
| tse-qw | CD | 0.03 | 0.06 | 0.12 | 0.08 | 0.06 | 0.03 | 0.07 |
| tse-qw | S | 0.03 | 0.06 | 0.11 | 0.04 | 0.19 | 0.18 | 0.08 |

### Dev (ORACLE): segment CER vs own-speaker reference in [start, end] (%) on each pipeline's covered subset

**Class CD**

| pipeline | group | n_cov | n_all | MOSS | FR | QW | new | new (all, abst.=empty) |
|---|---|---|---|---|---|---|---|---|
| tse-fr | pooled | 984 | 1061 | 24.60 | 27.30 | 28.40 | 41.50 | 43.40 |
| tse-fr | D1 | 505 | 547 | 25.90 | 28.30 | 29.90 | 42.40 | 44.70 |
| tse-fr | R1 | 479 | 514 | 23.30 | 26.20 | 26.80 | 40.70 | 42.00 |
| tse-qw | pooled | 990 | 1061 | 24.60 | 27.30 | 28.40 | 43.00 | 44.70 |
| tse-qw | D1 | 508 | 547 | 25.90 | 28.30 | 29.90 | 43.80 | 46.00 |
| tse-qw | R1 | 482 | 514 | 23.40 | 26.30 | 26.90 | 42.20 | 43.30 |
| css-fr | pooled | 842 | 1061 | 21.90 | 24.50 | 25.80 | 43.50 | 46.70 |
| css-fr | D1 | 426 | 547 | 23.50 | 25.80 | 27.70 | 46.80 | 50.30 |
| css-fr | R1 | 416 | 514 | 20.40 | 23.20 | 23.90 | 40.20 | 43.10 |
| mf2-fr | pooled | 789 | 1061 | 21.70 | 24.20 | 25.50 | 39.70 | 44.10 |
| mf2-fr | D1 | 390 | 547 | 23.30 | 25.50 | 27.30 | 42.40 | 47.80 |
| mf2-fr | R1 | 399 | 514 | 20.10 | 22.90 | 23.80 | 37.20 | 40.30 |

**Class S**

| pipeline | group | n_cov | n_all | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV | new | new (all, abst.=empty) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tse-fr | pooled | 1133 | 1238 | 45.60 | 58.40 | 57.90 | 59.80 | 57.50 | 56.80 | 58.00 | 69.60 | 70.80 | 72.60 |
| tse-fr | D1 | 487 | 545 | 43.00 | 53.40 | 53.00 | 57.90 | 53.00 | 52.70 | 55.80 | 72.20 | 68.30 | 70.90 |
| tse-fr | R1 | 646 | 693 | 48.20 | 63.10 | 62.50 | 61.60 | 61.70 | 60.70 | 60.20 | 67.10 | 73.10 | 74.30 |
| tse-qw | pooled | 1140 | 1238 | 45.60 | 58.50 | 57.90 | 59.80 | 57.50 | 56.80 | 58.00 | 69.60 | 73.00 | 74.60 |
| tse-qw | D1 | 490 | 545 | 42.90 | 53.40 | 53.00 | 58.00 | 52.90 | 52.60 | 55.70 | 72.10 | 71.00 | 73.30 |
| tse-qw | R1 | 650 | 693 | 48.10 | 63.20 | 62.50 | 61.50 | 61.80 | 60.70 | 60.10 | 67.20 | 74.90 | 75.90 |
| css-fr | pooled | 704 | 1238 | 33.30 | 42.50 | 42.50 | 43.10 | 42.10 | 41.30 | 42.40 | 63.50 | 56.80 | 63.90 |
| css-fr | D1 | 331 | 545 | 33.60 | 41.20 | 40.90 | 45.10 | 41.40 | 41.20 | 43.90 | 66.70 | 57.80 | 64.50 |
| css-fr | R1 | 373 | 693 | 33.10 | 43.80 | 44.10 | 41.20 | 42.70 | 41.30 | 40.90 | 60.30 | 55.70 | 63.20 |
| mf2-fr | pooled | 664 | 1238 | 33.60 | 42.50 | 42.60 | 43.40 | 42.40 | 41.90 | 42.50 | 63.10 | 55.80 | 64.60 |
| mf2-fr | D1 | 303 | 545 | 33.90 | 41.70 | 41.30 | 45.80 | 41.70 | 41.70 | 43.90 | 66.00 | 55.70 | 65.00 |
| mf2-fr | R1 | 361 | 693 | 33.40 | 43.30 | 43.90 | 41.00 | 43.10 | 42.20 | 41.30 | 60.30 | 55.80 | 64.30 |

### Error overlap J_same (identical errors vs own-speaker reference) on each pipeline's covered subset

**Class CD**

| pipeline | MOSS | FR | QW | tse-fr | tse-qw | css-fr | mf2-fr |
|---|---|---|---|---|---|---|---|
| css-fr | 0.15 | 0.20 | 0.17 | 0.20 | 0.18 | - | 0.19 |
| mf2-fr | 0.16 | 0.22 | 0.17 | 0.25 | 0.20 | 0.20 | - |
| tse-fr | 0.17 | 0.27 | 0.18 | - | 0.40 | 0.20 | 0.23 |
| tse-qw | 0.18 | 0.19 | 0.25 | 0.39 | - | 0.17 | 0.19 |

**Class S**

| pipeline | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV | tse-fr | tse-qw | css-fr | mf2-fr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| css-fr | 0.12 | 0.15 | 0.15 | 0.13 | 0.12 | 0.12 | 0.11 | 0.08 | 0.13 | 0.11 | - | 0.14 |
| mf2-fr | 0.12 | 0.15 | 0.14 | 0.18 | 0.13 | 0.13 | 0.14 | 0.08 | 0.15 | 0.13 | 0.14 | - |
| tse-fr | 0.12 | 0.18 | 0.17 | 0.13 | 0.14 | 0.14 | 0.11 | 0.08 | - | 0.27 | 0.11 | 0.12 |
| tse-qw | 0.14 | 0.15 | 0.14 | 0.12 | 0.19 | 0.18 | 0.13 | 0.07 | 0.27 | - | 0.09 | 0.11 |

### Precision-by-support (ORACLE/dev, plain Levenshtein vs own-speaker reference in [start, end], F34)

Top non-MOSS option per slot / gap among the existing voters' 1-best (CD: FR, QW; S: 6 front-end voters + VV) and the new group; rows = support among the existing voters (k_old); cells = precision (changed chars) when the new group does / does not support the option. `old-only` = the same statistic without any new voter.

**CD** (old-only top option: precision 0.375, 6478 chars)

| new_group | k_old | new supports | new does not support |
|---|---|---|---|
| TSEfr | 0 | 0.164 (5355) |  |
| TSEfr | 1 | 0.421 (1524) | 0.261 (2481) |
| TSEfr | 2 | 0.616 (889) | 0.529 (580) |
| TSEqw | 0 | 0.152 (5492) |  |
| TSEqw | 1 | 0.400 (1403) | 0.275 (2547) |
| TSEqw | 2 | 0.618 (855) | 0.531 (622) |
| TSE | 0 | 0.171 (6703) |  |
| TSE | 1 | 0.388 (2210) | 0.238 (1557) |
| TSE | 2 | 0.614 (1058) | 0.478 (321) |
| CSS | 0 | 0.128 (6033) |  |
| CSS | 1 | 0.394 (1145) | 0.277 (2427) |
| CSS | 2 | 0.611 (724) | 0.538 (623) |
| MF2 | 0 | 0.138 (5279) |  |
| MF2 | 1 | 0.441 (1127) | 0.254 (2498) |
| MF2 | 2 | 0.628 (785) | 0.512 (514) |
| ANY | 0 | 0.145 (11168) |  |
| ANY | 1 | 0.382 (2574) | 0.216 (1080) |
| ANY | 2 | 0.609 (1230) | 0.410 (194) |

**S** (old-only top option: precision 0.260, 13138 chars)

| new_group | k_old | new supports | new does not support |
|---|---|---|---|
| TSEfr | 0 | 0.180 (2801) |  |
| TSEfr | 1 | 0.367 (617) | 0.140 (5314) |
| TSEfr | 2 | 0.449 (683) | 0.269 (2608) |
| TSEfr | 3 | 0.510 (435) | 0.342 (945) |
| TSEfr | 4 | 0.586 (303) | 0.434 (611) |
| TSEfr | 5 | 0.627 (220) | 0.512 (242) |
| TSEfr | 6 | 0.704 (243) | 0.510 (147) |
| TSEfr | 7 | 0.741 (83) | 0.690 (21) |
| TSEqw | 0 | 0.148 (2873) |  |
| TSEqw | 1 | 0.347 (532) | 0.144 (5477) |
| TSEqw | 2 | 0.459 (519) | 0.281 (2785) |
| TSEqw | 3 | 0.499 (355) | 0.356 (1029) |
| TSEqw | 4 | 0.535 (285) | 0.462 (635) |
| TSEqw | 5 | 0.658 (196) | 0.498 (266) |
| TSEqw | 6 | 0.696 (240) | 0.530 (150) |
| TSEqw | 7 | 0.762 (80) | 0.625 (24) |
| TSE | 0 | 0.173 (3984) |  |
| TSE | 1 | 0.350 (876) | 0.134 (4905) |
| TSE | 2 | 0.439 (929) | 0.255 (2216) |
| TSE | 3 | 0.481 (592) | 0.327 (765) |
| TSE | 4 | 0.553 (425) | 0.418 (485) |
| TSE | 5 | 0.621 (281) | 0.481 (181) |
| TSE | 6 | 0.698 (281) | 0.463 (109) |
| TSE | 7 | 0.745 (92) | 0.625 (12) |
| CSS | 0 | 0.136 (1996) |  |
| CSS | 1 | 0.299 (572) | 0.114 (4248) |
| CSS | 2 | 0.386 (463) | 0.266 (1643) |
| CSS | 3 | 0.437 (309) | 0.322 (754) |
| CSS | 4 | 0.524 (191) | 0.475 (417) |
| CSS | 5 | 0.673 (153) | 0.518 (190) |
| CSS | 6 | 0.698 (194) | 0.541 (110) |
| CSS | 7 | 0.725 (71) | 0.679 (28) |
| MF2 | 0 | 0.154 (1923) |  |
| MF2 | 1 | 0.270 (543) | 0.119 (4140) |
| MF2 | 2 | 0.446 (372) | 0.258 (1644) |
| MF2 | 3 | 0.479 (305) | 0.327 (711) |
| MF2 | 4 | 0.580 (206) | 0.409 (388) |
| MF2 | 5 | 0.592 (168) | 0.547 (161) |
| MF2 | 6 | 0.669 (189) | 0.602 (98) |
| MF2 | 7 | 0.720 (84) | 0.682 (11) |
| ANY | 0 | 0.166 (6070) |  |
| ANY | 1 | 0.309 (1528) | 0.118 (4355) |
| ANY | 2 | 0.413 (1291) | 0.246 (1963) |
| ANY | 3 | 0.453 (771) | 0.312 (608) |
| ANY | 4 | 0.543 (530) | 0.391 (380) |
| ANY | 5 | 0.613 (346) | 0.466 (133) |
| ANY | 6 | 0.682 (311) | 0.456 (91) |
| ANY | 7 | 0.733 (101) | 0.600 (5) |

### Per-config precision of its edits vs MOSS base (ORACLE/dev, plain Levenshtein) and gate (pooled ≥ 0.55); CHK = the adopted CN-n5 rule without any new voter

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| CD-TSEfr | 0.50 | 0.49 | 0.66 | 0.65 | 0.67 | 0.54 | 0.57 | 1929 | -256 | PASS |
| CD-TSEfrqw | 0.49 | 0.46 | 0.62 | 0.65 | 0.60 | 0.52 | 0.54 | 2424 | -187 | fail |
| CD-CSS | 0.55 | 0.50 | 0.64 | 0.65 | 0.63 | 0.55 | 0.57 | 1697 | -247 | PASS |
| CD-MF2 | 0.52 | 0.55 | 0.62 | 0.64 | 0.67 | 0.54 | 0.58 | 1730 | -266 | PASS |
| CD-ALL | 0.46 | 0.45 | 0.61 | 0.61 | 0.53 | 0.34 | 0.49 | 3034 | 84 | fail |
| S-TSEfr | 0.57 | 0.60 | 0.62 | 0.62 | 0.66 | 0.51 | 0.60 | 1664 | -342 | PASS |
| S-TSEfrqw | 0.57 | 0.58 | 0.62 | 0.62 | 0.66 | 0.58 | 0.60 | 1763 | -364 | PASS |
| S-CSS | 0.57 | 0.60 | 0.63 | 0.59 | 0.64 | 0.56 | 0.60 | 1564 | -320 | PASS |
| S-MF2 | 0.57 | 0.61 | 0.62 | 0.61 | 0.65 | 0.49 | 0.60 | 1577 | -318 | PASS |
| S-ALL | 0.55 | 0.57 | 0.63 | 0.63 | 0.64 | 0.56 | 0.60 | 1938 | -372 | PASS |
| CHK-CD | 0.59 | 0.57 | 0.61 | 0.67 | 0.70 | 0.54 | 0.61 | 1194 | -265 | adopted (reference) |
| CHK-S | 0.57 | 0.61 | 0.62 | 0.59 | 0.68 | 0.56 | 0.61 | 1437 | -305 | adopted (reference) |

Reproduction check (no new voter → adopted text; segments differing): {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}.

### Scores (cpCER %, Δ vs adopted per recording; in-sample configs and LOSO composites)

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars changed/inserted | picks | ORACLE better/worse segs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-r21__CD-TSEfr | in-sample | 31.30 | 31.51 | 29.23 (+0.74) | 27.61 (+0.45) | 46.26 (-0.22) | 52.06 (-0.18) | 18.41 (-0.16) | 14.87 (+0.04) | 0.74 | 13.71/4.54/13.06 | 15.40/3.99/12.13 | 957 | - | - |
| moss-r21__CD-CSS | in-sample | 31.23 | 31.49 | 28.69 (+0.21) | 27.50 (+0.35) | 46.17 (-0.31) | 52.14 (-0.10) | 18.84 (+0.26) | 14.83 (+0.00) | 0.35 | 13.59/4.60/13.04 | 15.43/3.97/12.09 | 817 | - | - |
| moss-r21__CD-MF2 | in-sample | 31.22 | 31.43 | 28.91 (+0.42) | 27.13 (-0.03) | 46.25 (-0.23) | 52.31 (+0.07) | 18.51 (-0.06) | 14.85 (+0.02) | 0.42 | 13.74/4.59/12.89 | 15.38/4.02/12.03 | 782 | - | - |
| moss-r21__loso-CD | LOSO | 31.44 | 31.58 | 29.23 (+0.74) | 27.61 (+0.45) | 46.25 (-0.23) | 52.31 (+0.07) | 18.84 (+0.26) | 14.83 (+0.00) | 0.74 | 13.77/4.62/13.05 | 15.50/4.03/12.05 | 873 | 20260909-1:CD-TSEfr 20260909-6:CD-MF2 20260915-6:CD-CSS | 156/175 |
| moss-r21__S-TSEfr | in-sample | 31.11 | 31.40 | 28.38 (-0.11) | 27.17 (+0.01) | 46.37 (-0.11) | 52.08 (-0.16) | 18.59 (+0.02) | 14.96 (+0.13) | 0.13 | 13.79/4.55/12.78 | 15.19/4.01/12.20 | 383 | - | - |
| moss-r21__S-TSEfrqw | in-sample | 31.12 | 31.35 | 28.35 (-0.13) | 27.25 (+0.09) | 46.40 (-0.08) | 51.98 (-0.26) | 18.62 (+0.04) | 14.81 (-0.02) | 0.09 | 13.74/4.49/12.89 | 15.16/3.98/12.21 | 536 | - | - |
| moss-r21__S-CSS | in-sample | 31.16 | 31.40 | 28.42 (-0.07) | 27.14 (-0.01) | 46.41 (-0.07) | 52.20 (-0.04) | 18.66 (+0.08) | 14.86 (+0.03) | 0.08 | 13.78/4.61/12.76 | 15.25/4.08/12.07 | 210 | - | - |
| moss-r21__S-MF2 | in-sample | 31.15 | 31.40 | 28.40 (-0.08) | 27.10 (-0.05) | 46.47 (-0.01) | 52.13 (-0.11) | 18.58 (+0.01) | 14.97 (+0.14) | 0.14 | 13.74/4.64/12.77 | 15.22/4.08/12.10 | 233 | - | - |
| moss-r21__S-ALL | in-sample | 31.17 | 31.40 | 28.51 (+0.03) | 27.30 (+0.15) | 46.37 (-0.11) | 51.97 (-0.27) | 18.64 (+0.06) | 14.93 (+0.10) | 0.15 | 13.78/4.35/13.04 | 15.07/3.96/12.37 | 765 | - | - |
| moss-r21__loso-S | LOSO | 31.12 | 31.35 | 28.35 (-0.13) | 27.25 (+0.09) | 46.40 (-0.08) | 51.98 (-0.26) | 18.62 (+0.04) | 14.81 (-0.02) | 0.09 | 13.74/4.49/12.89 | 15.16/3.98/12.21 | 536 | 20260909-1:S-TSEfrqw 20260909-6:S-TSEfrqw 20260915-6:S-TSEfrqw | 175/64 |
| moss-r21__loso-CDxS | LOSO | 31.38 | 31.52 | 29.08 (+0.60) | 27.70 (+0.54) | 46.17 (-0.31) | 52.06 (-0.18) | 18.88 (+0.31) | 14.81 (-0.02) | 0.60 | 13.71/4.40/13.27 | 15.32/3.91/12.29 | 1409 | 20260909-1:CD-TSEfr+S-TSEfrqw 20260909-6:CD-MF2+S-TSEfrqw 20260915-6:CD-CSS+S-TSEfrqw | 331/239 |

- family CD: LOSO D1 31.44 / R1 31.58 vs 31.21 / 31.44, worst recording +0.74 → **FAIL**
- family S: LOSO D1 31.12 / R1 31.35 vs 31.21 / 31.44, worst recording +0.09 → **PASS**
- family CDxS: LOSO D1 31.38 / R1 31.52 vs 31.21 / 31.44, worst recording +0.60 → **FAIL**

## B. SS+ASR pipelines fused without MOSS (equal-weight ROVER on the Nemotron frame) and MBR vs adopted

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | S/I/D D1 | S/I/D R1 | CER D1/R1 | DER D1/R1 | #spk per rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ss-asr__B-rover | 47.57 | 45.20 | 47.54 | 45.31 | 60.17 | 60.03 | 35.02 | 30.25 | 18.5/4.1/25.0 | 16.0/5.4/23.8 | 47.2/44.4 | 30.0/30.7 | 4 4 4 4 3 4 |
| moss-r21__B-mbr | 31.18 | 31.41 | 28.48 | 27.15 | 46.48 | 52.24 | 18.57 | 14.83 | 13.8/4.7/12.7 | 15.3/4.1/12.0 | 32.5/30.6 | 23.2/25.6 | 4 4 4 4 4 4 |

B-mbr picks (reference-free): 20260909-1_D1: adopted, 20260909-1_R1: adopted, 20260909-6_D1: adopted, 20260909-6_R1: adopted, 20260915-6_D1: adopted, 20260915-6_R1: adopted

Summed symmetric cp distance to the other 5 systems of the evidence set (lower = more central): 0909-1_D1: adopted 4.62, B-rover 4.80; 0909-1_R1: adopted 4.30, B-rover 4.38; 0909-6_D1: adopted 5.39, B-rover 5.97; 0909-6_R1: adopted 5.50, B-rover 6.41; 0915-6_D1: adopted 2.84, B-rover 3.16; 0915-6_R1: adopted 2.63, B-rover 3.02

B-rover voters per Nemotron segment: 0909-1_D1: 0→9, 1→6, 2→62, 3→85, 4→528; 0909-1_R1: 0→14, 1→9, 2→65, 3→69, 4→527; 0909-6_D1: 0→27, 1→24, 2→355, 3→177, 4→178; 0909-6_R1: 0→12, 1→10, 2→271, 3→145, 4→254; 0915-6_D1: 0→55, 1→12, 2→43, 3→47, 4→449; 0915-6_R1: 0→20, 1→17, 2→36, 3→39, 4→483

B-mbr vs the adoption rule: D1 31.18 / R1 31.41, worst +0.00 → **PASS**

## C. Union: P-TSE-fr segments ≥ 1 s where the adopted system has no segment of that speaker

| cfg | recording | inserted | inserted_chars | inserted_s |
|---|---|---|---|---|
| C-vad-t0.3 | 20260909-1_D1 | 923 | 13211 | 2691.27 |
| C-vad-t0.3 | 20260909-1_R1 | 809 | 11765 | 2372.00 |
| C-vad-t0.3 | 20260909-6_D1 | 698 | 11706 | 2944.78 |
| C-vad-t0.3 | 20260909-6_R1 | 655 | 12089 | 3099.27 |
| C-vad-t0.3 | 20260915-6_D1 | 305 | 10085 | 1801.81 |
| C-vad-t0.3 | 20260915-6_R1 | 408 | 12149 | 2239.02 |
| C-vad-t0.5 | 20260909-1_D1 | 980 | 14187 | 2957.87 |
| C-vad-t0.5 | 20260909-1_R1 | 859 | 12753 | 2618.42 |
| C-vad-t0.5 | 20260909-6_D1 | 832 | 14315 | 3692.99 |
| C-vad-t0.5 | 20260909-6_R1 | 791 | 14954 | 3869.96 |
| C-vad-t0.5 | 20260915-6_D1 | 321 | 10419 | 1878.80 |
| C-vad-t0.5 | 20260915-6_R1 | 423 | 12509 | 2317.98 |
| C-nemo-t0.3 | 20260909-1_D1 | 21 | 114 | 28.31 |
| C-nemo-t0.3 | 20260909-1_R1 | 19 | 100 | 29.24 |
| C-nemo-t0.3 | 20260909-6_D1 | 148 | 994 | 261.22 |
| C-nemo-t0.3 | 20260909-6_R1 | 233 | 1765 | 450.86 |
| C-nemo-t0.3 | 20260915-6_D1 | 16 | 109 | 23.14 |
| C-nemo-t0.3 | 20260915-6_R1 | 26 | 120 | 38.79 |
| C-nemo-t0.5 | 20260909-1_D1 | 29 | 189 | 44.38 |
| C-nemo-t0.5 | 20260909-1_R1 | 25 | 131 | 40.07 |
| C-nemo-t0.5 | 20260909-6_D1 | 212 | 1493 | 391.49 |
| C-nemo-t0.5 | 20260909-6_R1 | 276 | 2141 | 552.49 |
| C-nemo-t0.5 | 20260915-6_D1 | 25 | 168 | 39.74 |
| C-nemo-t0.5 | 20260915-6_R1 | 42 | 233 | 63.44 |

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars changed/inserted | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-r21__C-vad-t0.3 | in-sample | 166.95 | 166.94 | 196.55 (+168.07) | 176.28 (+149.13) | 184.27 (+137.79) | 188.32 (+136.08) | 120.04 (+101.47) | 136.21 (+121.37) | 168.07 | 18.11/144.01/4.83 | 17.78/145.52/3.63 | 71005 | - |
| moss-r21__C-vad-t0.5 | in-sample | 182.95 | 184.14 | 208.47 (+179.99) | 188.77 (+161.61) | 216.98 (+170.50) | 223.79 (+171.55) | 123.40 (+104.83) | 139.85 (+125.02) | 179.99 | 17.67/160.90/4.38 | 17.39/163.64/3.10 | 79137 | - |
| moss-r21__C-nemo-t0.3 | in-sample | 32.90 | 33.42 | 28.76 (+0.28) | 27.29 (+0.13) | 51.29 (+4.81) | 58.06 (+5.82) | 18.66 (+0.08) | 14.93 (+0.10) | 5.82 | 15.80/7.27/9.84 | 15.97/9.23/8.22 | 3202 | - |
| moss-r21__C-nemo-t0.5 | in-sample | 34.38 | 34.42 | 29.08 (+0.60) | 27.43 (+0.28) | 55.29 (+8.81) | 60.45 (+8.21) | 18.76 (+0.19) | 15.38 (+0.55) | 8.81 | 16.21/9.20/8.96 | 16.39/10.64/7.39 | 4355 | - |
| moss-r21__loso-C | LOSO | 32.90 | 33.42 | 28.76 (+0.28) | 27.29 (+0.13) | 51.29 (+4.81) | 58.06 (+5.82) | 18.66 (+0.08) | 14.93 (+0.10) | 5.82 | 15.80/7.27/9.84 | 15.97/9.23/8.22 | 3202 | 20260909-1:C-nemo-t0.3 20260909-6:C-nemo-t0.3 20260915-6:C-nemo-t0.3 |

Family C: LOSO D1 32.90 / R1 33.42 vs 31.21 / 31.44, worst +5.82 → **FAIL**

## GPU

Process minutes (wall incl. model load and GPU waits excluded) and peak memory per step: tse 12.2 min (peak 1.97 GB); emb 2.5 min (peak 4.08 GB); asr-Qwen/Qwen3-ASR-1.7B 12.7 min (peak 5.57 GB); asr-FireRedTeam/FireRedASR2-AED 28.8 min (peak 6.4 GB); total 56.2 min. VAD, mapping, fusion, scoring on CPU.

## Pre-registration (verbatim, written before any output)


Written 2026-12-12 19:10 JST, before any output of this experiment existed (no TSE stream, no VAD segment, no
transcript, no mapping, no dev statistic, no score). Known beforehand: all ledger numbers up to R20 (adopted
`moss-r18__compose-insample` D1 31.18 / R1 31.41 in-sample, family LOSO 31.21 / 31.44; per recording D1 28.48 / 46.48 /
18.57, R1 27.15 / 52.24 / 14.83; P1 Nemotron cascade 39.27 / 37.35; R1-C2 MOSS on MossFormer2 streams 62.7–92.2; R10-A,
R11-A/B/C, R12-A, R15, R20-A; F1 / F14 / F28 / F29 / F33 / F35). Two reference-free checks were run on 400 s of
20260909-1_D1 to fix the VAD input level (Silero speech time 258 s raw vs 336 s after RMS normalisation, Nemotron
speech share 74 % ≈ 297 s) — no transcript, no reference.

**Adoption rule**: a family's LOSO composite ≤ 31.21 (D1) and ≤ 31.44 (R1), and no recording of the LOSO composite worse
than the adopted system (in-sample, per recording) by > 0.3 pp. D1 / R1 independent tracks, never combined; one
parameter set shared by both devices; LOSO = hold out one session (both devices), pick on the other 4 recordings by mean
cpCER (`clean_seg_asr.loso_shared`, ties → config order as listed here). cpCER via `p2score` (library behind
`scripts/score_systems.py`); final hyps re-scored with `scripts/score_systems.py` into `scored/`. References only in
dev / ORACLE rows and the scorer. No training. No family extended after results are seen.
Code: `mtasr/ensemble/r21.py` (library reuse, nothing modified: asr_ens, clean_seg_asr, ovl_tse, ovl_retx, r17, r18,
pipeline_fusion, fe_fusion, fe_fusion2, diar_guided, reattr2, tse.wesep, p2score).

## Common inputs (reference-free)
- **Speaker set** = the adopted system's labels per recording (identical labels / times to the round-4 anchor and
  B-dom80). **Enrolment** per speaker = `ovl_tse.enrol_segments` (anchor segments ≥ 1 s that are ≥ 90 % Nemotron-single
  on the speaker's Hungarian-mapped Nemotron column, longest first, ≤ 40 s), audio cut from the mixture; speakers with
  < 1 s of enrolment get no stream / are no assignment target (as `ovl_retx`).
- **VAD** = Silero VAD 6.2.1 (MIT; local torch-hub copy, jit model, CPU) on the stream scaled to −30 dBFS RMS (VAD input
  only; streams with RMS < −90 dBFS have no speech): threshold 0.5, min speech 250 ms, min silence 300 ms, speech pad
  100 ms, max speech 15 s (Silero's own split); segments < 0.6 s dropped.
- **ASR** = the existing 1-best workers (`clean_seg_workers/fireredasr2_worker.py` beam 3, `qwen3asr_worker.py` greedy;
  own venvs; batch settings `asr_ens.WORKER_BATCH`), on the stream audio itself (no level change), pad 0. One recording per
  process; GPU check before each step (wait while < 10 GB free); ≤ 8 GB per process.
- Hyps: one segment per transcribed stream segment with non-empty normalised text; text as decoded.

## Pipelines (standalone systems, no parameters tuned)
- **P-TSE**: per enrolled speaker, WeSep BSRNN (`tse.wesep.WeSepTSE`, bsrnn_ecapa_vox1) over the whole recording in
  20 s windows advanced by 20 s with 2 s overlap and a linear cross-fade (wrapper's per-window least-squares gain) →
  `data/frontend/tse_wesep/<rec>/<spk>.wav`; stream = speaker.
  - segmentation **vad** (primary): VAD on the stream → `hyps/ss-asr__tse-fr`, `hyps/ss-asr__tse-qw`;
  - segmentation **nemoseg** (second variant): the speaker's own Nemotron activity (its Hungarian-mapped column,
    `ovl_tse.nemo_map`), dilated by 0.3 s on both sides, runs merged, ≥ 0.6 s, runs > 15 s split into equal pieces
    ≤ 15 s → `hyps/ss-asr__tse-fr-nemoseg`, `hyps/ss-asr__tse-qw-nemoseg`.
- **P-CSS**: the existing NOTSOFAR CSS streams `data/frontend/css_sc/<rec>/stream{0,1,2}.wav`; VAD per stream; each
  segment's stream audio embedded with ERes2Net-aug (`reattr2.ERes2NetAugEmbedder`), cosine to each enrolment embedding
  (mixture enrolment audio); assigned to the best speaker if best − second ≥ 0.05, else dropped (abstain); FireRed →
  `hyps/ss-asr__css-fr`.
- **P-MF2**: the round-1 MossFormer2 whole-file streams `data/frontend/ss2/<sess>/<dev>.s{1,2}.wav` (exist); same VAD /
  attribution / FireRed → `hyps/ss-asr__mf2-fr`.
- **Standalone report** (dev): cpCER, CER, DER, S/I/D, number of hypothesis speakers, per recording and D1 / R1 mean;
  VAD speech time, abstention of the embedding assignment, GPU minutes.

## Mapping onto the anchor (A, B)
Pipeline speaker label (an adopted label) → Nemotron column via the anchor's own label→column map
(`asr_ens.nemo_of(ANCHOR)`; labels without a column make their segments unmapped). Candidate text of pipeline p for
anchor segment i on column n_i: `asr_ens.candidates` (p's segments on n_i overlapping by ≥ 50 % of their own duration —
full text — or ≥ 50 % of the anchor segment — text clipped by uniform char spreading), concatenated in time order;
nothing qualifying = abstain (no vote). Classes as adopted: CD = clean ≥ 1 s + dom80, S = the 1,238 extracted
overlapped segments (`r17.classes` = `pipeline_fusion.classes`).

## A. Anchor-privileged per-class fusion with the adopted CN fusion (10 configs)
Adopted rule (R18 CN-n5): per segment, MOSS anchor weight w (CD 1.5, S 3), the FireRed / Qwen3 5-best confusion-network
voters (CD: FR, QW on the clean / dom80 crops; S: FR / QW × raw / tse / sep) + VV (S), weighted plurality per slot / gap,
ties → MOSS (`r18.votes_of` / `vote_detail`). Added: each listed pipeline's mapped candidate as a 1-best voter of weight 1
(abstaining pipelines do not vote). Sets X: `TSEfr` = {P-TSE-fr}; `TSEfrqw` = {P-TSE-fr, P-TSE-qw}; `CSS` = {P-CSS};
`MF2` = {P-MF2}; `ALL` = {P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} (P-TSE = the vad segmentation).
Configs, in this order: `CD-TSEfr`, `CD-TSEfrqw`, `CD-CSS`, `CD-MF2`, `CD-ALL` (S keeps the adopted text), `S-TSEfr`,
`S-TSEfrqw`, `S-CSS`, `S-MF2`, `S-ALL` (CD keeps the adopted text). Reproduction check: X = ∅ must reproduce
`moss-r18__compose-insample` on every segment.
**Dev (ORACLE, reported regardless of any gate)**: abstention per pipeline × class × recording; segment CER vs own-speaker
reference in [start, end] (`pipeline_fusion.oracle_own`, ctx 0) of each pipeline on its covered subset vs MOSS and the
existing voters' 1-best; error overlap J_same (`fe_fusion2.err_sets`) with MOSS and each existing voter on the covered
subset; precision-by-support: top non-MOSS option per slot / gap (`fe_fusion.top_edits`) among the existing voters'
1-best (+ VV on S) and the new group, split by support among the existing voters (k_old) × whether the new group supports
it, precision = (changed − net)/(2·changed) with **plain Levenshtein** vs the own-speaker reference in [start, end]
(F34); per-config precision of the config's edits vs MOSS base (same measure).
**Gate**: pooled per-config precision ≥ 0.55 on its class. Families: CD = gated CD configs, S = gated S configs (LOSO
selection within the family); composition CDxS per fold (the CD pick's CD texts + the S pick's S texts) if both families
have a gated config. Each family / the composition is tested with the adoption rule. Hyps `hyps/moss-r21__<cfg>`,
`hyps/moss-r21__loso-{CD,S,CDxS}`. Reported: in-sample + LOSO per recording, S/I/D, chars changed vs adopted, ORACLE
better / worse segments.

## B. SS+ASR pipelines fused without MOSS (in-sample; no tuned parameters)
Common frame = the Nemotron RTTM segments ≥ 0.6 s (R15 P1 frame, speaker N<k>). For each, the candidates of
{P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} by the mapping above (abstention = no vote); equal-weight medoid char-ROVER
(`fe_fusion.medoid_rover`); non-empty outputs → `hyps/ss-asr__B-rover`. Standalone score.
**B-mbr**: per recording choose between {adopted, B-rover} the one with the minimum summed symmetric reference-free cp
distance (meeteval cpWER on normalised characters with one system as pseudo-reference, averaged over both directions) to
the other systems of the evidence set {adopted, B-rover, P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} → `hyps/moss-r21__B-mbr`.
Selection is reference-free, so its in-sample score is also its LOSO score; tested with the adoption rule.

## C. Union where the anchor has no segment of that speaker
On top of the adopted system: each P-TSE-fr segment ≥ 1 s with non-empty text (speaker = its stream's label) is inserted
(times = the segment, text = its FireRed text) if the summed time overlap of the adopted segments with the same label is
< t × its duration. t ∈ {0.3, 0.5} (the requested family); the segmentation variant is not fixed by the request, so both
are included: configs in order `C-vad-t0.3`, `C-vad-t0.5`, `C-nemo-t0.3`, `C-nemo-t0.5` (family of 4, LOSO
`hyps/moss-r21__loso-C`). Reported: inserted segments / chars per recording, in-sample + LOSO per recording, S/I/D.

## Bookkeeping
GPU minutes from the per-process logs (`results/phase2/r21/gpu_runs.jsonl`); logs `logs/phase2/r21*.log`; results
`results.md`, `results.csv`. In-sample vs LOSO stated on every number.


