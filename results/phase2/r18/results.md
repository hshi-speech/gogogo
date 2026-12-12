# R18 — richer voter outputs (n-best lists, character confidences) for the text fusion

Code `mtasr/ensemble/r18.py`; workers `mtasr/ensemble/clean_seg_workers/{fireredasr2,qwen3asr}_nbest_worker.py`; logs `logs/phase2/r18*.log`; caches `results/phase2/r18/asr/`; pre-registration copied below. Adopted best `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO 31.29 / 31.54.

## Summary and interpretation

**Interfaces.** Both external ASRs can return n-best lists and character confidences, using new worker variants only. The existing workers are unchanged.
- **FireRedASR2-AED.** Its beam search already computes per-token probabilities but returns only their mean, and it supports nbest ≤ beam. A verbatim copy of the search returns the n-best list with per-token log-probs.
- **Qwen3-ASR-1.7B (transformers backend).** HF `generate` provides `output_logits` for greedy decoding, and `num_beams` / `num_return_sequences` / `compute_transition_scores` for beam decoding.
- **1-best equality.** FireRed b3n3 top-1 and Qwen3 greedy are string-identical to the adopted caches on all 4,775 crops × 2 models (0 mismatches). The adopted system rebuilt from the R18 caches equals `moss-r14a__V7-F2-w3` on every segment.
- **Not covered.** VibeVoice stays a 1-best voter: its decode needs 19.5 GB, above the cap. MOSS is the anchor (F10).
- **Cost.** 54 GPU process-minutes in total (FireRed 22.7, Qwen3 31.4), two models in parallel, about 35 min wall. A first Qwen3 launch was aborted after about 4 min (beam batches reached 8.2 GB of process memory) and re-run with smaller beam batches.
- **Cap breach.** One process (Qwen3, S-sep, 20260909-6_R1) peaked at 12.4 GB allocated, above the 8 GB cap. The likely cause is the stacked full-vocabulary greedy logits on a long batch. The GPU had no other tenant at the time. Any re-use of the worker should gather the token log-prob per step instead of stacking the logits.

**What the richer outputs contain.**
- **n-best lists** carry real headroom. The 5-best oracle is 2.2–4 pp (CD) and 6–9 pp (S) below the 1-best segment CER. The posterior-top hypothesis gains only 0.1–2.5 pp, so the list helps as a vote distribution, not as a re-ranker.
- **Character confidences** are informative for both models: AUC 0.71–0.74 for "character correct". FireRed characters with c < 0.5 are right 41 % (CD) / 29 % (S) of the time, against 89 % / 75 % for c ≥ 0.95. This is much better than MOSS's own confidence (AUC 0.60, F10).

**Fusion.**
- **F-CN (n-best confusion network)** is the only family that helps. It passes the rule on both classes and in the pre-registered composition.
  - CD family LOSO: 31.20 / 31.51.
  - S family LOSO: 31.27 / 31.42.
  - Composed LOSO: **31.21 / 31.44** against 31.29 / 31.54; worst recording +0.17 (20260909-1_D1). Every fold picks CN on both classes (n5 except CD in one fold).
  - Mechanism on CD: spreading each voter's single vote over its own alternatives makes an agreement against MOSS count fully only when both models are sure of it. Changes drop from 1,546 to 1,194 characters while precision rises from 0.579 to 0.611 (plain Levenshtein) and the net error change improves from −244 to −265.
  - On S it changes slightly more characters (1,437 vs 1,334) at about the same precision (0.606 vs 0.601).
- **F-CW and F-CNW (confidence weighting)** raise the precision of what they change (CD 0.61–0.63, S 0.62–0.63) but fail the rule.
  - Down-weighting every vote by p < 1 against a fixed MOSS anchor makes the rule more conservative overall. Correct low-confidence agreements are dropped too, so the net correction shrinks: CD −210 vs −244, S −261 vs −270.
  - γ = 2 removes many more correct edits; CD deletions become net harmful (+17).
  - These families would need the anchor weight re-tuned to the new vote scale. That was not pre-registered, and no family was extended.
- **Size of the gain.** It is small: −0.06 / −0.10 against the adopted in-sample, −0.08 / −0.10 against the adopted LOSO. It is spread over recordings rather than concentrated: 4 of 6 better, 20260909-1_D1 +0.17, 20260909-1_R1 −0.08, 20260909-6_D1 −0.30. That is the same order as the fold noise of R13-A / R17-B. The composition formally passes the adoption rule, but it costs two extra beam decodes per crop (about +40 GPU-min over the 6 dev recordings). Adopt it only if that cost is acceptable; the ledger owner should decide.

**Systems.**
- `hyps/moss-r18__compose-insample` = CN-n5 on CD + CN-n5 on S: 31.18 / 31.41 in-sample. This is the deployable configuration.
- `hyps/moss-r18__compose-loso`: 31.21 / 31.44.

**Not done.** Per the deliverables list, `EXPERIMENT_LEDGER.md`, `FAILURE_ANALYSIS.md` and `BEST_SYSTEM_*.md` were not edited.


## Step 1 — interfaces, 1-best equality, cost

1-best equality (FireRed b3n3 top-1 / Qwen3 g1 vs the adopted caches; `onebest_mismatch` = raw string, `_norm` = after normalisation), how often the top-1 of the n-best decodes differs from the adopted text (normalised), and the mean number of distinct normalised hypotheses per list:

| set | model | n | onebest_mismatch | onebest_mismatch_norm | top1_of_b3n3_differs_norm | distinct_norm_b3n3 | top1_of_b5n5_differs_norm | distinct_norm_b5n5 |
|---|---|---|---|---|---|---|---|---|
| S-raw | fireredasr2 | 1238 | 0 | 0 | 0 | 3.00 | 231 | 5.00 |
| S-raw | qwen3asr | 1238 | 0 | 0 | 277 | 2.46 | 283 | 3.82 |
| S-sep | fireredasr2 | 1238 | 0 | 0 | 0 | 3.00 | 233 | 5.00 |
| S-sep | qwen3asr | 1238 | 0 | 0 | 278 | 2.50 | 295 | 3.90 |
| S-tse | fireredasr2 | 1238 | 0 | 0 | 0 | 3.00 | 214 | 5.00 |
| S-tse | qwen3asr | 1238 | 0 | 0 | 291 | 2.50 | 293 | 3.91 |
| clean | fireredasr2 | 584 | 0 | 0 | 0 | 3.00 | 65 | 4.99 |
| clean | qwen3asr | 584 | 0 | 0 | 126 | 2.31 | 131 | 3.56 |
| dom80 | fireredasr2 | 477 | 0 | 0 | 0 | 3.00 | 69 | 5.00 |
| dom80 | qwen3asr | 477 | 0 | 0 | 112 | 2.35 | 112 | 3.62 |

GPU cost (one recording × crop set per process, both decodes of a model in one process):

| model | processes | crops | audio_min | process_min | decode_min | peak_gb |
|---|---|---|---|---|---|---|
| FireRedTeam/FireRedASR2-AED | 30 | 4775 | 302.40 | 22.70 | b3n3 8.2, b5n5 10.9 | 6.49 |
| Qwen/Qwen3-ASR-1.7B | 30 | 4775 | 302.40 | 31.40 | g1 3.0, b3n3 12.2, b5n5 13.5 | 12.36 |

Confidence-mapping fallbacks (token string ≠ final text, confidences carried by alignment): {'qwen3asr': 20}.

### Voter quality (ORACLE/dev)

Segment CER (%) vs the own-speaker reference in [start, end], pooled over the 6 recordings: adopted 1-best, the highest-posterior merged hypothesis of the n-best list (`top`), and the n-best oracle (best hypothesis in the list):

| cls | voter | n_seg | e_1best | e_top_n3 | e_oracle_n3 | e_top_n5 | e_oracle_n5 | distinct_n3 | distinct_n5 |
|---|---|---|---|---|---|---|---|---|---|
| CD | FR | 1061 | 27.80 | 27.67 | 25.33 | 27.52 | 23.86 | 3.00 | 5.00 |
| CD | QW | 1061 | 28.93 | 28.83 | 26.88 | 28.73 | 25.81 | 2.37 | 3.67 |
| S | FR_raw | 1238 | 59.21 | 58.02 | 53.24 | 56.73 | 49.88 | 3.00 | 5.00 |
| S | FR_tse | 1238 | 58.63 | 57.50 | 52.90 | 56.77 | 49.58 | 3.00 | 5.00 |
| S | FR_sep | 1238 | 60.50 | 58.61 | 54.88 | 57.89 | 51.95 | 3.00 | 5.00 |
| S | QW_raw | 1238 | 58.36 | 57.97 | 53.83 | 57.73 | 51.89 | 2.50 | 3.87 |
| S | QW_tse | 1238 | 57.46 | 56.92 | 53.26 | 56.93 | 51.03 | 2.52 | 3.94 |
| S | QW_sep | 1238 | 58.74 | 58.57 | 54.90 | 58.33 | 53.08 | 2.53 | 3.95 |

Character-confidence informativeness (1-best characters; correct = `equal` in the Levenshtein alignment to the reference):

| cls | model | n_chars | acc | auc | mean_conf | bins |
|---|---|---|---|---|---|---|
| CD | fireredasr2 | 26551 | 0.78 | 0.74 | 0.82 | 0-0.5: 0.13 of chars, acc 0.41; 0.5-0.8: 0.18 of chars, acc 0.69; 0.8-0.95: 0.23 of chars, acc 0.84; 0.95-1: 0.47 of chars, acc 0.89 |
| CD | qwen3asr | 26201 | 0.78 | 0.73 | 0.92 | 0-0.5: 0.04 of chars, acc 0.29; 0.5-0.8: 0.10 of chars, acc 0.54; 0.8-0.95: 0.10 of chars, acc 0.65; 0.95-1: 0.76 of chars, acc 0.85 |
| S | fireredasr2 | 49474 | 0.57 | 0.71 | 0.73 | 0-0.5: 0.23 of chars, acc 0.29; 0.5-0.8: 0.23 of chars, acc 0.53; 0.8-0.95: 0.23 of chars, acc 0.66; 0.95-1: 0.31 of chars, acc 0.75 |
| S | qwen3asr | 48991 | 0.57 | 0.72 | 0.88 | 0-0.5: 0.08 of chars, acc 0.17; 0.5-0.8: 0.15 of chars, acc 0.36; 0.8-0.95: 0.12 of chars, acc 0.45; 0.95-1: 0.65 of chars, acc 0.70 |

## Step 2 — fusion

Reproduction check: adopted rules rebuilt from the old caches and from the R18 1-best caches → segments differing from `moss-r14a__V7-F2-w3`: {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}. `moss-r18__ADO-ADO` is that rebuilt copy (the Δ reference below).

### Class CD (clean + dom80, FR + QW, MOSS 1.5)

In-sample (other class adopted); Δ vs the adopted system per recording:

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CN-n3 | 31.21 | 31.49 | 28.35 (+0.04) | 27.15 (-0.08) | 46.59 (-0.19) | 52.38 (+0.08) | 18.70 (-0.01) | 14.93 (-0.02) | 0.08 | 13.90/4.72/12.59 | 15.47/4.16/11.86 | 351 |
| CN-n5 | 31.17 | 31.48 | 28.35 (+0.04) | 27.22 (-0.01) | 46.55 (-0.23) | 52.39 (+0.10) | 18.60 (-0.11) | 14.83 (-0.12) | 0.10 | 13.85/4.75/12.57 | 15.44/4.18/11.86 | 494 |
| CW-g1 | 31.32 | 31.53 | 28.31 (+0.00) | 27.18 (-0.05) | 46.63 (-0.15) | 52.44 (+0.15) | 19.02 (+0.31) | 14.97 (+0.02) | 0.31 | 13.86/4.77/12.68 | 15.52/4.15/11.86 | 610 |
| CW-g2 | 31.74 | 31.65 | 28.85 (+0.54) | 27.41 (+0.17) | 47.04 (+0.26) | 52.62 (+0.33) | 19.33 (+0.62) | 14.92 (-0.03) | 0.62 | 14.06/5.08/12.60 | 15.83/4.19/11.63 | 1008 |
| CNW-n3 | 31.37 | 31.61 | 28.36 (+0.05) | 27.22 (-0.01) | 46.74 (-0.04) | 52.68 (+0.38) | 19.02 (+0.31) | 14.93 (-0.02) | 0.38 | 13.95/4.86/12.56 | 15.80/4.15/11.66 | 838 |

Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6):

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted | folds pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F-CN LOSO | 31.20 | 31.51 | 28.35 (+0.04) | 27.22 (-0.01) | 46.55 (-0.23) | 52.39 (+0.10) | 18.70 (-0.01) | 14.93 (-0.02) | 0.10 | 13.85/4.75/12.60 | 15.44/4.18/11.89 | 464 | CN-n5 / CN-n5 / CN-n3 |
| F-CW LOSO | 31.32 | 31.53 | 28.31 (+0.00) | 27.18 (-0.05) | 46.63 (-0.15) | 52.44 (+0.15) | 19.02 (+0.31) | 14.97 (+0.02) | 0.31 | 13.86/4.77/12.68 | 15.52/4.15/11.86 | 610 | CW-g1 / CW-g1 / CW-g1 |
| F-CNW LOSO | 31.37 | 31.61 | 28.36 (+0.05) | 27.22 (-0.01) | 46.74 (-0.04) | 52.68 (+0.38) | 19.02 (+0.31) | 14.93 (-0.02) | 0.38 | 13.95/4.86/12.56 | 15.80/4.15/11.66 | 838 | CNW-n3 / CNW-n3 / CNW-n3 |

- **CD F-CN**: LOSO 31.20 / 31.51 vs 31.29 / 31.54, worst recording +0.10 → **PASS**
- **CD F-CW**: LOSO 31.32 / 31.53 vs 31.29 / 31.54, worst recording +0.31 → **FAIL**
- **CD F-CNW**: LOSO 31.37 / 31.61 vs 31.29 / 31.54, worst recording +0.38 → **FAIL**

### Class S (S, 6 front-end voters + VV, MOSS 3)

In-sample (other class adopted); Δ vs the adopted system per recording:

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CN-n3 | 31.30 | 31.45 | 28.46 (+0.15) | 27.15 (-0.08) | 46.71 (-0.07) | 52.21 (-0.08) | 18.72 (+0.01) | 14.98 (+0.03) | 0.15 | 13.95/4.61/12.74 | 15.53/4.02/11.89 | 322 |
| CN-n5 | 31.27 | 31.42 | 28.43 (+0.12) | 27.17 (-0.07) | 46.71 (-0.07) | 52.14 (-0.15) | 18.68 (-0.03) | 14.95 (+0.00) | 0.12 | 13.86/4.62/12.79 | 15.42/4.03/11.97 | 391 |
| CW-g1 | 31.32 | 31.45 | 28.42 (+0.11) | 27.07 (-0.16) | 46.74 (-0.04) | 52.31 (+0.01) | 18.82 (+0.11) | 14.97 (+0.02) | 0.11 | 13.95/4.75/12.63 | 15.54/4.13/11.78 | 300 |
| CW-g2 | 31.50 | 31.57 | 28.62 (+0.31) | 27.37 (+0.13) | 46.93 (+0.15) | 52.40 (+0.11) | 18.94 (+0.23) | 14.94 (-0.01) | 0.31 | 14.00/4.93/12.57 | 15.59/4.27/11.71 | 576 |
| CNW-n3 | 31.32 | 31.44 | 28.35 (+0.04) | 27.11 (-0.12) | 46.74 (-0.04) | 52.28 (-0.01) | 18.88 (+0.17) | 14.94 (-0.01) | 0.17 | 13.94/4.78/12.61 | 15.54/4.14/11.77 | 464 |

Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6):

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted | folds pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F-CN LOSO | 31.27 | 31.42 | 28.43 (+0.12) | 27.17 (-0.07) | 46.71 (-0.07) | 52.14 (-0.15) | 18.68 (-0.03) | 14.95 (+0.00) | 0.12 | 13.86/4.62/12.79 | 15.42/4.03/11.97 | 391 | CN-n5 / CN-n5 / CN-n5 |
| F-CW LOSO | 31.32 | 31.45 | 28.42 (+0.11) | 27.07 (-0.16) | 46.74 (-0.04) | 52.31 (+0.01) | 18.82 (+0.11) | 14.97 (+0.02) | 0.11 | 13.95/4.75/12.63 | 15.54/4.13/11.78 | 300 | CW-g1 / CW-g1 / CW-g1 |
| F-CNW LOSO | 31.32 | 31.44 | 28.35 (+0.04) | 27.11 (-0.12) | 46.74 (-0.04) | 52.28 (-0.01) | 18.88 (+0.17) | 14.94 (-0.01) | 0.17 | 13.94/4.78/12.61 | 15.54/4.14/11.77 | 464 | CNW-n3 / CNW-n3 / CNW-n3 |

- **S F-CN**: LOSO 31.27 / 31.42 vs 31.29 / 31.54, worst recording +0.12 → **PASS**
- **S F-CW**: LOSO 31.32 / 31.45 vs 31.29 / 31.54, worst recording +0.11 → **FAIL**
- **S F-CNW**: LOSO 31.32 / 31.44 vs 31.29 / 31.54, worst recording +0.17 → **FAIL**

### Composition across classes (pre-registered: per fold each class's best of its 5 configs)

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars Δ vs adopted | folds pick (CD | S) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compose in-sample (CN-n5 + CN-n5) | 31.18 | 31.41 | 28.48 (+0.17) | 27.15 (-0.08) | 46.48 (-0.30) | 52.24 (-0.05) | 18.57 (-0.14) | 14.83 (-0.12) | 0.17 | 13.80/4.71/12.68 | 15.33/4.11/11.97 | 885 | - |
| compose LOSO | 31.21 | 31.44 | 28.48 (+0.17) | 27.15 (-0.08) | 46.48 (-0.30) | 52.24 (-0.05) | 18.67 (-0.04) | 14.93 (-0.02) | 0.17 | 13.80/4.71/12.70 | 15.33/4.10/12.00 | 855 | CN-n5 | CN-n5 / CN-n5 | CN-n5 / CN-n3 | CN-n5 |

- **composed**: LOSO 31.21 / 31.44 vs 31.29 / 31.54, worst recording +0.17 → **PASS**

### Precision of the changes vs MOSS, class CD (ORACLE/dev, plain Levenshtein, F34)

prec = (changed − net) / (2·changed) against the own-speaker reference in [start, end]; cells `prec (changed chars, net error change)`; net < 0 = fewer errors. `w(a,b]` = edits whose winning option had total voter weight in (a, b] (support; anchor weight 1.5).

| cfg | all | sub | ins | del | w(1.5,1.75] | w(1.75,2] |
|---|---|---|---|---|---|---|
| adopted | 0.579 (1546, -244) | 0.564 (886, -113) | 0.513 (150, -4) | 0.618 (510, -120) | — | 0.579 (1546, -244) |
| CN-n3 | 0.598 (1291, -252) | 0.581 (772, -125) | 0.532 (108, -7) | 0.640 (411, -115) | 0.547 (128, -12) | 0.603 (1163, -239) |
| CN-n5 | 0.611 (1194, -265) | 0.597 (718, -140) | 0.547 (95, -9) | 0.646 (381, -111) | 0.602 (147, -30) | 0.613 (1047, -236) |
| CW-g1 | 0.612 (936, -210) | 0.634 (450, -121) | 0.512 (80, -2) | 0.601 (406, -82) | 0.657 (454, -143) | 0.565 (482, -63) |
| CW-g2 | 0.568 (538, -73) | 0.654 (283, -87) | 0.524 (42, -2) | 0.460 (213, +17) | 0.536 (317, -23) | 0.611 (221, -49) |
| CNW-n3 | 0.626 (724, -182) | 0.651 (387, -117) | 0.564 (55, -7) | 0.598 (282, -55) | 0.635 (370, -100) | 0.613 (354, -80) |

### Precision of the changes vs MOSS, class S (ORACLE/dev, plain Levenshtein, F34)

prec = (changed − net) / (2·changed) against the own-speaker reference in [start, end]; cells `prec (changed chars, net error change)`; net < 0 = fewer errors. `w(a,b]` = edits whose winning option had total voter weight in (a, b] (support; anchor weight 3).

| cfg | all | sub | ins | del | w(3,4] | w(4,5] | w(5,6] | w(6,7] |
|---|---|---|---|---|---|---|---|---|
| adopted | 0.601 (1334, -270) | 0.570 (814, -114) | 0.294 (97, +40) | 0.732 (423, -196) | 0.553 (440, -47) | 0.601 (377, -76) | 0.630 (408, -106) | 0.734 (109, -51) |
| CN-n3 | 0.598 (1443, -284) | 0.564 (887, -113) | 0.300 (90, +36) | 0.723 (466, -208) | 0.556 (457, -51) | 0.570 (391, -55) | 0.640 (471, -132) | 0.730 (124, -57) |
| CN-n5 | 0.606 (1437, -305) | 0.569 (867, -120) | 0.331 (83, +28) | 0.719 (487, -213) | 0.554 (460, -50) | 0.587 (398, -69) | 0.653 (453, -139) | 0.738 (126, -60) |
| CW-g1 | 0.617 (1118, -261) | 0.598 (669, -131) | 0.307 (88, +34) | 0.729 (361, -165) | 0.588 (477, -84) | 0.623 (358, -88) | 0.643 (238, -68) | 0.778 (45, -25) |
| CW-g2 | 0.611 (832, -185) | 0.605 (530, -111) | 0.276 (67, +30) | 0.723 (235, -105) | 0.587 (416, -72) | 0.605 (252, -53) | 0.686 (148, -55) | 0.625 (16, -4) |
| CNW-n3 | 0.628 (1014, -259) | 0.606 (634, -134) | 0.339 (62, +20) | 0.728 (318, -145) | 0.620 (424, -102) | 0.612 (338, -76) | 0.641 (213, -60) | 0.769 (39, -21) |

Per recording (all edits):

| cls | cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 |
|---|---|---|---|---|---|---|---|
| CD | adopted | 0.57 (341, -48) | 0.55 (269, -26) | 0.58 (232, -38) | 0.61 (199, -45) | 0.63 (293, -79) | 0.52 (212, -8) |
| CD | CN-n3 | 0.57 (306, -45) | 0.58 (219, -33) | 0.59 (197, -36) | 0.66 (152, -50) | 0.67 (241, -80) | 0.52 (176, -8) |
| CD | CN-n5 | 0.59 (274, -47) | 0.57 (208, -28) | 0.61 (179, -39) | 0.67 (144, -48) | 0.70 (223, -90) | 0.54 (166, -13) |
| CD | CNW-n3 | 0.63 (149, -39) | 0.63 (95, -25) | 0.67 (92, -32) | 0.67 (85, -29) | 0.66 (162, -52) | 0.52 (141, -5) |
| CD | CW-g1 | 0.62 (168, -41) | 0.62 (130, -30) | 0.65 (136, -41) | 0.67 (127, -43) | 0.63 (202, -51) | 0.51 (173, -4) |
| CD | CW-g2 | 0.51 (77, -1) | 0.59 (60, -11) | 0.57 (71, -10) | 0.69 (67, -25) | 0.59 (125, -23) | 0.51 (138, -3) |
| S | adopted | 0.59 (226, -42) | 0.61 (241, -54) | 0.61 (331, -74) | 0.58 (320, -50) | 0.67 (123, -43) | 0.54 (93, -7) |
| S | CN-n3 | 0.57 (249, -36) | 0.61 (269, -61) | 0.61 (354, -78) | 0.59 (338, -61) | 0.66 (132, -43) | 0.52 (101, -5) |
| S | CN-n5 | 0.57 (253, -36) | 0.61 (271, -61) | 0.62 (354, -87) | 0.60 (325, -62) | 0.68 (134, -47) | 0.56 (100, -12) |
| S | CNW-n3 | 0.62 (163, -39) | 0.67 (187, -63) | 0.64 (243, -66) | 0.60 (239, -50) | 0.65 (107, -32) | 0.56 (75, -9) |
| S | CW-g1 | 0.59 (179, -34) | 0.67 (196, -65) | 0.64 (279, -76) | 0.59 (270, -47) | 0.66 (110, -35) | 0.52 (84, -4) |
| S | CW-g2 | 0.59 (119, -21) | 0.65 (140, -42) | 0.63 (207, -53) | 0.60 (215, -41) | 0.63 (87, -23) | 0.54 (64, -5) |

## Pre-registration (verbatim)

# R18 pre-registration — richer voter outputs (n-best lists, character confidences) for the text fusion

Written 2026-12-12 ≈ 16:05, while the step-1 GPU decodes were running and before any R18 fusion output, precision or
cpCER existed. Known beforehand: all ledger rows up to R17 (in particular R6-B, R7-B, R12-A, R13-A, R14-A, R16-A, R17),
F10 (MOSS confidence uninformative), F26, F30, F34, F35. Known from the step-1 smoke tests (20260909-1_D1, clean set
only, reference-free): the FireRed beam-3 / 3-best top hypothesis and its confidence equal the adopted cache on 139 / 139
segments; the Qwen3 greedy decode with log-probs equals the adopted cache on 139 / 139; the beam-5 FireRed top-1 differs
from the adopted text on 24 / 139 segments, the Qwen3 beam-3 / beam-5 top-1 differs from greedy (raw string) on 48 / 49.

**Adopted best** `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: family-LOSO composite ≤ 31.29 (D1) and ≤ 31.54
(R1), and no recording of that composite worse than the adopted best by > 0.3 pp.
Protocol: D1 / R1 independent tracks, never combined at inference; one parameter set shared by both devices; LOSO = hold
out one session (both devices), select on the other 4 recordings by the mean of the D1 mean and the R1 mean
(`clean_seg_asr.loso_shared`, ties → family order as listed). References only in dev / ORACLE rows and the scorer
(`p2score`, the library behind `scripts/score_systems.py`). No training. No family is extended after results are seen.

## Step 1 — interfaces (feasibility)

- **FireRedASR2-AED** (`clean_seg_workers/fireredasr2_nbest_worker.py`): the package's beam search already keeps
  per-token probabilities (it returns only their mean as `confidence`) and supports `nbest ≤ beam`. The worker runs a
  verbatim copy of `batch_beam_search` that additionally returns, per n-best hypothesis, per-token log-probs (the smoothed
  distribution the search uses, softmax_smoothing 1.25), the eos log-prob, the cumulative log-prob before the length
  penalty and the final ranking score. Decodes: **b3n3** (beam 3, 3-best: the adopted decode; its top hypothesis is the
  adopted voter text) and **b5n5** (beam 5, 5-best). Same batching as the adopted run (8 crops / 120 s).
- **Qwen3-ASR-1.7B** (`clean_seg_workers/qwen3asr_nbest_worker.py`, transformers backend): `transcribe` is called exactly
  as by the adopted worker; the underlying HF `generate` is wrapped to add outputs. Decodes: **g1** (greedy = adopted,
  `output_logits`, log-probs = log-softmax of raw logits; same batching 16 / 240 s), **b3n3** and **b5n5** (`num_beams` =
  `num_return_sequences` = n, HF default length_penalty 1.0, log-probs from `compute_transition_scores`; batches of
  ≤ 2 crops / 40 s to stay under 8 GB; a first launch with 4 crops / 60 s reached 8.2 GB process memory and was
  stopped after 4 clean recordings, its caches deleted and re-run).
- Caches `results/phase2/r18/asr/<clean|dom80|S>/<raw|tse|sep>/<model>/<rec>.json`. 1-best check: b3n3 top-1 (FireRed)
  and g1 (Qwen3) must equal the adopted caches string for string; mismatches are reported, not repaired.

## Common definitions (step 2)

- **Classes** (as R17): **CD** = clean (C, 584 segments) + dom80 (D, 477) — one shared class config, voters FR, QW
  (missing text = empty, adopted rule), MOSS anchor weight 1.5; **S** (1,238 segments with crops) — voters FR × {raw,
  tse, sep}, QW × {raw, tse, sep} (weight 1 each) and VibeVoice (VV, 1-best only, weight 1, abstains as in R14-A), MOSS
  anchor weight 3. Base = MOSS text of the round-4 anchor; labels / times never change. The class not under test keeps
  the adopted rule (rover3w1.5 on CD; V7-F2-w3 on S). Reproduction check before scoring: the adopted rules rebuilt from
  the R18 caches (FR = b3n3 top-1, QW = g1) must give `moss-r14a__V7-F2-w3` exactly.
- **Voting** = `asr_ens.align` (Levenshtein star alignment to the MOSS base) + weighted plurality per slot / gap, ties →
  MOSS option, k_min = 1, substitutions + insertions + deletions (the adopted `asr_ens.vote`), with fractional weights.
- **Character confidence** c ∈ (0, 1] of a hypothesis character: tokens are mapped to bytes (FireRed: the dictionary piece,
  Qwen3: the byte-level BPE bytes); the log-prob of a character = sum of the log-probs of the tokens whose bytes overlap
  it (a token spanning several characters gives its log-prob to each); characters are then normalised one by one with
  `textnorm.normalize` (dropped characters drop their confidence). If the normalised token-level string differs from the
  normalised final text (e.g. Qwen3's repetition fix), the confidences are carried over by Levenshtein alignment and
  unmatched characters get the hypothesis mean. **Null confidence** c̄ (for a deletion vote at a slot and for the
  "no insertion" vote at a gap) = exp(sum_logp / (n_tokens + 1)), the per-token geometric-mean probability including eos
  (defined for an empty hypothesis too). An inserted string votes with the mean of c^γ over its characters.
- **Hypothesis posterior** within one voter's n-best list: π_j = exp(L_j) / Σ_k exp(L_k), L = cumulative log-prob
  (sum of token log-probs incl. eos; FireRed before its length penalty). Hypotheses are normalised (`textnorm.tokenize`)
  and identical normalised strings are merged (posteriors summed). A crop with no decode (< 0.1 s) = one empty hypothesis
  with π = 1 (as the adopted rule).

## Families (fixed; 5 configs per class)

| family | configs | vote weight of a voter v (base weight w_v = 1) |
|---|---|---|
| **F-CN** confusion network | `CN-n3`, `CN-n5` | each hypothesis j of v's n-best list (FireRed b3n3 / b5n5, Qwen3 b3n3 / b5n5) aligned to MOSS, all its slot / gap votes with weight w_v·π_j |
| **F-CW** confidence-weighted ROVER | `CW-g1`, `CW-g2` | v's adopted 1-best (FireRed b3n3 top-1, Qwen3 g1); a character vote has weight w_v·c^γ, null votes w_v·c̄^γ, γ ∈ {1, 2} |
| **F-CNW** CN × confidence | `CNW-n3` | n = 3 lists, hypothesis j's character votes w_v·π_j·c^γ (γ = 1), null votes w_v·π_j·c̄ |

MOSS keeps its fixed anchor weight (1.5 on CD, 3 on S; its own confidence is uninformative, F10). VibeVoice on S is a
1-best voter of weight 1 in every config (no confidences or n-best exist for it under the 8 GB cap: its decode is a
19.5 GB whole-file run). For S the CN / CW treatment applies to all six FR / QW front-end voters.

## Evaluation

1. **Per class and family**: each config is scored as a full system (other class adopted), in-sample per recording
   (cpCER, S / I / D, chars changed vs the round-4 base and vs the adopted system). **Family LOSO** = per fold the family's
   config with the best training mean (CN: 2 configs, CW: 2, CNW: 1 → its LOSO = in-sample), applied to the held-out
   session. Verdict for each (class, family) under the adoption rule.
2. **Composition** (pre-registered choice): per fold, for each class the best of its 5 R18 configs on the training
   recordings (the other class adopted), composed (CD pick + S pick) and applied to the held-out session → composed LOSO
   (`hyps/moss-r18__compose-loso`); in-sample composition = each class's in-sample best. Verdict under the rule.
3. **Dev / ORACLE** (not used for any decision): precision of the changes vs MOSS with **plain Levenshtein** on the
   own-speaker reference in [start, end] (`pipeline_fusion.oracle_own(·, 0)`; F34): prec = (changed − net) / (2·changed),
   by config × edit type (sub / ins / del) × weighted support of the winning option (bins); changed characters; n-best
   oracle (best hypothesis in the list) and 1-best segment CER per voter; informativeness of the character confidence
   (AUC for "character correct" against the reference alignment) per model and class.
4. Hyps `hyps/moss-r18__<class>-<cfg>`, `hyps/moss-r18__<class>-<family>-loso`, `hyps/moss-r18__compose-{insample,loso}`;
   results `results/phase2/r18/results.md`, `results.csv`; logs `logs/phase2/r18*.log`.
