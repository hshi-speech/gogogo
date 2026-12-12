# R2-F — refinements of the split + centroid re-attribution (fusion, turn pooling, third embedder)

Code: `mtasr/ensemble/reattr2.py` (`embed` = GPU caches, `run` = grid / LOSO / ORACLE / hyps). Anchor: MOSS greedy.
Every config = vestigial split (ERes2NetV2 unless `split[...]`) followed by a refined centroid step on
non-overlapped segments (>= 0.6 s non-overlapped speech). 224 configs; the current best
`split+E-raw-cos-m0.05` is reproduced exactly (`meta.json`: repro_of_current_best_exact = true).
LOSO = parameters shared across D1/R1, each session held out with both devices (`reattr_sens.loso_shared`,
ties -> grid order). Each family is reported alone and "+base" (= family plus the current-best margin grid
m in {0,...,0.10}, so LOSO can fall back to the current pipeline). Rows marked ORACLE use references (headroom
/ diagnostics only).

Current best: **34.71 / 36.57 in-sample, 34.79 / 36.64 LOSO** (D1 / R1).

## Config naming
`split[+splitemb]+<models>-<tf>-<rule>-m<margin>`; models E = ERes2NetV2, C = CAM++, A = ERes2Net-aug zh
(`iic/speech_eres2net_sv_zh-cn_16k-common`, newly downloaded), W = WeSpeaker ResNet34-LM (VoxCeleb, pyannote
checkpoint, local cache), V = ECAPA (VoxCeleb, SpeechBrain, local cache). tf: raw = L2 only; c = subtract the
recording's mean unit embedding; w = c + shrinkage-ZCA whitening (alpha 0.25 fixed a priori). Rules: mean = mean
of per-model cosines to per-model centroids; z = per-model z-scored cosines (stats over the recording's
segment x centroid matrix) averaged, margin in z units; rank = product of per-model centroid ranks, move only
if strictly better than own; agree = every model's argmax is the same other centroid and each beats own by m.
`turn[g<gap>,<mean|reemb>,<all|emb>(,ovr0.15)]`: turns = same-label segments (post-split labels) with gap
< g; mean = non-overlap-length-weighted mean of segment embeddings; reemb = ERes2NetV2 on the turn's
concatenated non-overlapped audio; all = move every segment of the turn, emb = only segments with own
embedding; ovr0.15 = hybrid (a segment whose own preferred label beats the turn's decision by >= 0.15 takes it).
Centroids are always segment-level (LONG_S rule).

## 1. Key table — families vs current best (MEAN cpCER %, D1 / R1)
"beats" = LOSO strictly below 34.79 and 36.64 on both devices.


| family | n | in-sample best (joint mean) | IS D1 | IS R1 | LOSO D1 | LOSO R1 | beats 34.79/36.64 both? | LOSO moves | LOSO ORACLE move acc % |
|---|---|---|---|---|---|---|---|---|---|
| fuse | 42 | split+EC-raw-z-m0 | 33.90 | 36.56 | 34.60 | 36.84 | no | 167 | 82.76 |
| fuse+base | 47 | split+EC-raw-z-m0 | 33.90 | 36.56 | 34.74 | 36.64 | no | 201 | 72.22 |
| tf1 | 10 | split+E-c-cos-m0.025 | 34.69 | 36.67 | 34.99 | 36.83 | no | 264 | 58.89 |
| tf1+base | 15 | split+E-raw-cos-m0 | 34.19 | 36.71 | 34.79 | 36.64 | no | 199 | 71.83 |
| fsplit | 32 | split[EC-raw]+E-raw-cos-m0 | 34.10 | 36.66 | 34.77 | 38.52 | no | 223 | 61.73 |
| fsplit+base | 37 | split[EC-raw]+E-raw-cos-m0 | 34.10 | 36.66 | 34.77 | 38.52 | no | 223 | 61.73 |
| turn | 48 | split+turn[g0.5,reemb,all,ovr0.15]-E-raw-cos-m0 | 34.23 | 36.85 | 34.80 | 36.63 | no | 217 | 68.57 |
| turn+base | 53 | split+E-raw-cos-m0 | 34.19 | 36.71 | 34.79 | 36.64 | no | 199 | 71.83 |
| turn-mean | 24 | split+turn[g0.5,mean,emb,ovr0.15]-E-raw-cos-m0 | 34.43 | 36.69 | 34.78 | 36.63 | yes | 216 | 68.57 |
| turn-reemb | 24 | split+turn[g0.5,reemb,all,ovr0.15]-E-raw-cos-m0 | 34.23 | 36.85 | 34.72 | 36.68 | no | 207 | 68.92 |
| turn-hybrid | 30 | split+turn[g0.5,reemb,all,ovr0.15]-E-raw-cos-m0 | 34.23 | 36.85 | 34.94 | 36.81 | no | 235 | 60.00 |
| turn-fuse | 12 | split+turn[g0.5,mean,all,ovr0.15]-EC-c-mean-m0.05 | 34.67 | 36.75 | 35.23 | 36.90 | no | 268 | 53.33 |
| third | 74 | split+A-raw-cos-m0 | 33.21 | 36.53 | 34.73 | 36.59 | yes | 140 | 87.76 |
| third+base | 79 | split+A-raw-cos-m0 | 33.21 | 36.53 | 34.73 | 36.59 | yes | 140 | 87.76 |
| all | 223 | split+A-raw-cos-m0 | 33.21 | 36.53 | 34.42 | 36.63 | yes | 200 | 70.42 |
| posthoc-fuse-raw | 14 | split+EC-raw-z-m0 | 33.90 | 36.56 | 34.60 | 36.84 | no | 167 | 82.76 |
| posthoc-fuse-raw-mean | 5 | split+EC-raw-mean-m0 | 33.89 | 36.59 | 34.85 | 37.03 | no | 140 | 83.33 |
| posthoc-A-only | 5 | split+A-raw-cos-m0 | 33.21 | 36.53 | 34.73 | 36.59 | yes | 140 | 87.76 |

The pre-declared fusion items (a: centred/whitened mean, b: z / rank, c: agreement) are all in `fuse`.
`posthoc-*` families were defined after seeing the grid and are not eligible as results.

## 2. ORACLE move accuracy (centroid / turn step, moves relative to the post-split labels)
moves_clean = moves on segments with a clean reference label (dominant ref speaker >= 50 %, others <= 20 %);
accuracy = share of those that land on the label whose dominant reference speaker is the segment's speaker.
Only ~35 % of moves have a clean label, so the accuracies are on ~50–100 segments. Compare at matched move counts.


| config | D1_mean | R1_mean | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_R1 | moves | moves_clean | ORACLE_move_acc_% | moves_6-6 | ORACLE_move_acc_6-6_% |
|---|---|---|---|---|---|---|---|---|---|---|
| split+E-raw-cos-m0 | 34.19 | 36.71 | 52.36 | 56.18 | 21.11 | 322 | 103 | 62.14 | 299 | 58.70 |
| split+E-raw-cos-m0.025 | 34.26 | 36.65 | 52.80 | 56.03 | 21.11 | 258 | 88 | 67.05 | 240 | 64.10 |
| split+E-raw-cos-m0.05 | 34.71 | 36.57 | 54.15 | 55.96 | 20.96 | 190 | 70 | 71.43 | 176 | 68.33 |
| split+E-raw-cos-m0.075 | 34.94 | 36.84 | 54.79 | 56.78 | 20.96 | 142 | 56 | 78.57 | 129 | 76.60 |
| split+E-raw-cos-m0.1 | 35.24 | 36.96 | 55.69 | 57.16 | 20.92 | 99 | 37 | 89.19 | 87 | 89.66 |
| split+EC-raw-mean-m0.025 | 34.09 | 36.45 | 52.19 | 55.54 | 21.00 | 255 | 89 | 75.28 | 237 | 73.08 |
| split+EC-raw-mean-m0.05 | 34.45 | 36.39 | 53.28 | 55.41 | 20.96 | 183 | 71 | 76.06 | 168 | 73.33 |
| split+EC-raw-mean-m0.075 | 34.83 | 36.97 | 54.49 | 57.14 | 20.96 | 128 | 51 | 84.31 | 115 | 80.95 |
| split+EC-raw-z-m0.25 | 34.15 | 36.35 | 52.35 | 55.28 | 20.96 | 218 | 82 | 76.83 | 204 | 73.61 |
| split+EC-raw-rank | 34.17 | 36.55 | 52.50 | 55.84 | 21.00 | 268 | 85 | 67.06 | 252 | 62.67 |
| split+EC-raw-agree-m0 | 34.21 | 36.75 | 52.64 | 56.42 | 21.00 | 217 | 70 | 74.29 | 201 | 70.00 |
| split+EC-raw-agree-m0.025 | 34.58 | 36.77 | 53.72 | 56.56 | 20.96 | 155 | 55 | 83.64 | 142 | 80.43 |
| split+EC-c-mean-m0.05 | 34.64 | 36.65 | 52.92 | 55.28 | 21.21 | 296 | 105 | 60.95 | 249 | 66.67 |
| split+EC-c-agree-m0.05 | 34.96 | 36.80 | 54.34 | 56.14 | 20.90 | 190 | 61 | 77.05 | 163 | 78.00 |
| split+EC-w-mean-m0.05 | 35.36 | 37.75 | 54.00 | 57.80 | 21.56 | 239 | 90 | 64.44 | 166 | 73.68 |
| split+E-c-cos-m0.05 | 34.90 | 36.69 | 53.82 | 55.55 | 20.99 | 304 | 101 | 55.45 | 255 | 59.26 |
| split+turn[g0.5,mean,emb]-E-raw-cos-m0.05 | 34.69 | 36.54 | 54.11 | 55.86 | 20.96 | 180 | 63 | 71.43 | 165 | 69.23 |
| split+turn[g0.5,reemb,emb]-E-raw-cos-m0.05 | 34.79 | 36.59 | 54.39 | 56.01 | 20.96 | 173 | 65 | 70.77 | 158 | 68.52 |
| split+turn[g1,mean,emb]-E-raw-cos-m0.05 | 35.13 | 36.61 | 55.14 | 56.08 | 20.96 | 170 | 61 | 68.85 | 156 | 66.00 |
| split+turn[g1,reemb,emb]-E-raw-cos-m0.05 | 35.26 | 36.67 | 55.55 | 56.24 | 20.96 | 159 | 61 | 67.21 | 145 | 64.00 |
| split+turn[g0.5,mean,all,ovr0.15]-E-raw-cos-m0.05 | 34.73 | 36.53 | 54.23 | 55.84 | 20.96 | 210 | 70 | 68.57 | 196 | 65.00 |
| split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05 | 34.95 | 36.65 | 54.88 | 56.18 | 20.96 | 218 | 76 | 63.16 | 204 | 59.09 |
| split+A-raw-cos-m0 | 33.21 | 36.53 | 49.61 | 55.64 | 21.10 | 338 | 106 | 66.98 | 317 | 63.92 |
| split+A-raw-cos-m0.025 | 33.58 | 36.46 | 50.74 | 55.59 | 20.96 | 260 | 87 | 75.86 | 245 | 73.08 |
| split+A-raw-cos-m0.05 | 34.19 | 36.46 | 52.58 | 55.69 | 20.96 | 198 | 70 | 81.43 | 184 | 78.69 |
| split+A-raw-cos-m0.075 | 34.72 | 36.49 | 54.15 | 55.82 | 20.92 | 132 | 48 | 87.50 | 119 | 85.00 |
| split+W-raw-cos-m0.05 | 34.59 | 36.72 | 53.28 | 56.39 | 21.05 | 228 | 77 | 75.32 | 207 | 73.91 |
| split+V-raw-cos-m0.05 | 35.45 | 37.39 | 55.84 | 58.01 | 21.16 | 211 | 71 | 70.42 | 180 | 73.21 |
| split+ECA-c-mean-m0.05 | 34.34 | 36.61 | 52.13 | 55.45 | 20.99 | 287 | 99 | 64.65 | 241 | 70.89 |
| split+ECA-c-agree-m0.025 | 34.74 | 36.67 | 53.86 | 56.08 | 20.92 | 173 | 61 | 78.69 | 150 | 80.00 |
| split+ECAWV-c-mean-m0.05 | 34.36 | 36.67 | 52.00 | 55.54 | 21.15 | 285 | 98 | 63.27 | 231 | 72.97 |

## 3. ORACLE EER of pairwise similarity on clean-labelled segments (non-overlapped embeddings)
Same segment set for every model / fusion (224 / 239 / 202 / 177 / 90 / 78 segments; per-model raw values
equal the ones in `results/phase2/reattribute/results.md`). Turn rows: clean turns over the post-split labels
(different, smaller item sets: n = 214/192/178/127/44/43 for g0.5), not directly comparable with segment rows.


| sim | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | mean |
|---|---|---|---|---|---|---|---|
| segment: eres2netv2_zh raw | 8.27 | 6.88 | 35.43 | 32.25 | 5.58 | 4.28 | 15.45 |
| segment: eres2netv2_zh c | 10.69 | 11.40 | 28.75 | 25.47 | 5.73 | 5.40 | 14.57 |
| segment: eres2netv2_zh w | 43.91 | 44.29 | 43.92 | 41.90 | 43.38 | 44.65 | 43.67 |
| segment: campplus_zh raw | 11.76 | 9.37 | 38.77 | 36.59 | 9.02 | 5.91 | 18.57 |
| segment: campplus_zh c | 11.36 | 12.67 | 31.82 | 30.09 | 6.59 | 7.14 | 16.61 |
| segment: campplus_zh w | 43.59 | 44.47 | 42.56 | 43.56 | 43.81 | 44.44 | 43.74 |
| segment: eres2net_aug_zh raw | 8.12 | 7.57 | 34.18 | 32.55 | 3.58 | 2.04 | 14.67 |
| segment: eres2net_aug_zh c | 10.30 | 11.05 | 25.13 | 25.01 | 4.87 | 5.30 | 13.61 |
| segment: eres2net_aug_zh w | 43.65 | 44.73 | 42.23 | 43.07 | 44.02 | 45.67 | 43.90 |
| segment: wespeaker_resnet34lm raw | 13.78 | 11.47 | 38.76 | 36.11 | 6.23 | 3.06 | 18.23 |
| segment: wespeaker_resnet34lm c | 15.64 | 15.47 | 35.23 | 31.96 | 8.02 | 5.91 | 18.71 |
| segment: wespeaker_resnet34lm w | 44.83 | 44.70 | 45.09 | 43.63 | 44.88 | 45.16 | 44.72 |
| segment: ecapa_voxceleb raw | 12.32 | 13.11 | 37.35 | 36.07 | 5.73 | 3.67 | 18.04 |
| segment: ecapa_voxceleb c | 15.37 | 16.06 | 33.90 | 32.79 | 7.87 | 5.91 | 18.65 |
| segment: ecapa_voxceleb w | 44.51 | 44.52 | 44.69 | 43.99 | 43.16 | 44.55 | 44.24 |
| segment: E+C mean-raw | 8.87 | 6.88 | 35.82 | 33.79 | 7.16 | 4.79 | 16.22 |
| segment: E+C mean-c | 10.09 | 11.00 | 28.27 | 25.58 | 5.87 | 5.50 | 14.39 |
| segment: E+C mean-w | 42.78 | 43.59 | 41.43 | 41.13 | 42.95 | 43.22 | 42.52 |
| segment: E+C z-raw | 8.89 | 6.94 | 35.74 | 33.78 | 7.02 | 4.99 | 16.23 |
| segment: E+C z-c | 10.08 | 11.05 | 28.27 | 25.71 | 5.87 | 5.50 | 14.41 |
| segment: E+A mean-c | 10.14 | 10.78 | 25.95 | 23.99 | 5.15 | 5.40 | 13.57 |
| segment: E+C+A mean-c | 9.77 | 10.61 | 25.99 | 24.27 | 5.30 | 5.20 | 13.52 |
| segment: E+W mean-c | 11.60 | 11.83 | 29.08 | 25.74 | 6.44 | 5.30 | 15.00 |
| segment: E+C+W mean-c | 10.62 | 11.22 | 28.39 | 25.37 | 6.16 | 5.30 | 14.51 |
| segment: E+V mean-c | 11.09 | 11.95 | 28.22 | 26.04 | 6.08 | 5.71 | 14.85 |
| segment: E+C+V mean-c | 10.39 | 11.28 | 27.73 | 25.29 | 6.01 | 5.30 | 14.33 |
| segment: all mean-c | 10.36 | 11.03 | 26.36 | 24.25 | 5.73 | 5.20 | 13.82 |
| turn g0.5: eres2netv2_zh turn mean-pool | 8.32 | 7.36 | 36.36 | 33.16 | 10.91 | 9.84 | 17.66 |
| turn g0.5: eres2netv2_zh turn re-embed | 8.33 | 7.46 | 35.87 | 33.03 | 10.47 | 9.52 | 17.45 |
| turn g1: eres2netv2_zh turn mean-pool | 10.39 | 9.00 | 37.66 | 33.72 | 12.50 | 9.60 | 18.81 |
| turn g1: eres2netv2_zh turn re-embed | 10.48 | 9.46 | 37.51 | 33.01 | 11.46 | 8.80 | 18.45 |

## 4. Findings
1. **Fusion (pre-declared a/b/c) does not survive LOSO.** Raw-space fusion is the only useful form: E+C mean
   or z-average at the same move count raises ORACLE move accuracy by ~5 pp (m0.05: 183 moves 76 % vs 190 moves
   71 %; z-m0.25: 218 moves 77 %) and gives in-sample 34.45 / 36.39 (mean m0.05) or 34.15 / 36.35 (z m0.25),
   but the pre-registered `fuse` family LOSO is 34.60 / **36.84** (R1 worse: held-out 20260909-6 picks
   agree-m0.025, 56.56 on R1). Agreement trades moves for accuracy (83–100 %) and ends up with too few moves.
   Fusion does **not** lower the clean-segment EER: E+C mean-raw 16.2 % vs ERes2NetV2 15.5 % (20260909-6:
   35.8 / 33.8 vs 35.4 / 32.3).
2. **Centring / whitening hurt.** Centring lowers EER on 20260909-6 (ERes2NetV2 35.4 -> 28.8 D1, 32.3 -> 25.5 R1;
   E+C+A centred 26.0 / 24.3) but raises it on the easy sessions and, more importantly, the moves get *less*
   accurate (E-c m0.05: 304 moves, 55 %); every centred config is worse than raw on 20260909-1. Shrinkage-ZCA
   whitening destroys the similarity (EER 42–45 % everywhere, cpCER up to +5 on 20260909-1).
3. **Fused split criterion**: `split[EC-raw]` is identical to the ERes2NetV2 split except 20260909-1_R1
   (32.84 -> 32.70) and 20260909-6_D1 (± 0.3); `split[EC-c]` splits the wrong speaker on 20260909-1_R1
   (32.8 -> 38.1) and LOSO selects it -> R1 38.52. Not useful.
4. **Turn pooling is null.** Pooled turn embeddings do not separate better than segments (turn EER 17.5–18.8 %
   vs 15.5 % segment, on different items), whole-turn moves at equal move counts are not more accurate
   (g0.5 mean emb m0.05: 180 moves 71 % = base), g1.0 is worse than g0.5, and re-embedding the concatenated
   turn audio is no better than the length-weighted mean. The hybrid override changes 1–9 segments. Best LOSO
   turn-mean 34.78 / 36.63 (vs 34.79 / 36.64: −0.01 / −0.01, i.e. the same system).
5. **Third model: ERes2Net-aug (zh, 3D-Speaker) is a slightly better embedder than ERes2NetV2 here**:
   lower clean-segment EER (14.7 vs 15.5 mean; 20260915-6 3.6 / 2.0 vs 5.6 / 4.3; 20260909-6 34.2 / 32.6 vs
   35.4 / 32.3), and at matched move counts its moves are ~8–10 pp more accurate (m0.05: 198 moves 81 % vs
   190 moves 71 %; m0.075: 132 moves 88 % vs 142 moves 79 %). Used *alone* in the centroid step (split still on
   ERes2NetV2): in-sample m0 33.21 / 36.53, m0.025 33.58 / 36.46, m0.05 34.19 / 36.46, all below the current
   best on both devices; the `third` family LOSO is **34.73 / 36.59** (−0.06 / −0.05). The VoxCeleb models
   (W, V) are worse than either zh model alone and add nothing in fusion; E+C+A / all-5 centred fusion inherits
   the centring problem (in-sample 34.3–34.4 / 36.6).
6. The over-split of 20260915-6_R1 is untouched by every refinement (20.90–21.5; only a merge fixes it, R1b-T2).

Post-hoc check (not written as hyps, not in the grid): using ERes2Net-aug for the split as well
(`split[A]+A m0.025`) gives 33.26 / 36.49 in-sample, i.e. the split embedder does not matter.

## 5. Per recording, key systems (cpCER %)
| system | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1 | R1 |
|---|---|---|---|---|---|---|---|---|
| MOSS greedy | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 |
| current best split+E m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 34.71 | 36.57 |
| split+A m0 (third, in-sample best) | 29.69 | 32.84 | 49.61 | 55.64 | 20.34 | 21.10 | 33.21 | 36.53 |
| split+A m0.025 | 29.77 | 32.82 | 50.74 | 55.59 | 20.23 | 20.96 | 33.58 | 36.46 |
| split+EC-raw-z m0.25 | 29.77 | 32.80 | 52.35 | 55.28 | 20.33 | 20.96 | 34.15 | 36.35 |
| split+EC-c-mean m0.05 (pre-declared a) | 30.37 | 33.47 | 52.92 | 55.28 | 20.62 | 21.21 | 34.64 | 36.65 |
| split+turn[g1,mean] m0.05 (pre-declared) | 30.01 | 32.80 | 55.10 | 56.23 | 20.23 | 20.96 | 35.11 | 36.66 |
| LOSO third | 29.69 | 32.84 | 54.15 | 55.82 | 20.34 | 21.10 | 34.73 | 36.59 |
| LOSO fuse | 29.74 | 32.81 | 53.72 | 56.56 | 20.33 | 21.14 | 34.60 | 36.84 |
| LOSO turn | 29.94 | 32.84 | 54.23 | 55.94 | 20.23 | 21.11 | 34.80 | 36.63 |
| LOSO all (223 configs) | 29.69 | 32.84 | 53.22 | 55.96 | 20.34 | 21.10 | 34.42 | 36.63 |
| ORACLE best config per recording | 29.69 | 32.64 | 49.61 | 55.03 | 20.22 | 20.90 | 33.17 | 36.19 |

## 6. Verdict
No refinement gives a gain that is more than noise under LOSO. Strictly by the numbers, the `third` family
(ERes2Net-aug in the centroid step) beats the current best in-sample (33.21 / 36.53 for its in-sample best;
34.19 / 36.46 at the unchanged margin 0.05) **and** under LOSO (34.73 / 36.59 vs 34.79 / 36.64), but the LOSO
margin is 0.06 / 0.05 pp, made of 20260909-1_D1 (−0.20) and 20260909-6_R1 (−0.14), with held-out 20260909-6
selecting m0.075 (the in-sample gain on 20260909-6_D1, 54.15 -> 49.6–50.7, needs m <= 0.025, which the other
two sessions do not select). The supporting evidence is mechanistic rather than cpCER: lower EER and ~8–10 pp
more accurate moves at matched move counts. Recommendation: treat ERes2Net-aug as a drop-in embedder candidate
(swap is free: 2.3 min GPU), not as a new best; fusion, centring/whitening, fused split and turn pooling are closed.
`turn-mean` (34.78 / 36.63) and `all` (34.42 / 36.63) also pass the strict test, but only by 0.01 pp on R1;
`all`'s D1 gain (−0.37) comes from held-out 20260909-6 picking `split[EC-raw]+E m0.05` (6_D1 53.22), a
choice made among 223 configs on two sessions — selection noise, not a refinement.

## 7. Compute
GPU (shared, <= 3 GB per-process cap, 16 GB free at start): ERes2Net-aug 6 recordings 137 s (+ load; one OOM at
the 3 GB cap with batch 32, re-run with batch 8, peak 2.2 GB); WeSpeaker 45 s, ECAPA 70 s, turn re-embedding
(ERes2NetV2, 2,214 turns) 53 s, peaks 0.4 / 0.9 / 2.4 GB. Total ≈ 6 min GPU wall. Download of ERes2Net-aug
(211 MB, ModelScope) ≈ 6 min. CPU: grid + ORACLE + scoring 5 min (first run, ~1,300 CPU-s), 2 min on re-run (cache).

## Files
`grid.csv` (every config, per recording, moves, ORACLE move accuracy), `loso_cv.csv`, `loso_selection.csv`,
`results.csv` (written systems; type system / LOSO / ORACLE), `ORACLE_eer.csv`, `ORACLE_moves_per_recording.csv`,
`meta.json`, `emb/` (third-model segment caches, turn re-embeddings, walltime). Hyps: `hyps/moss-reattr2__*`.

## Adopted configuration (coordinator decision, 2026-12-12)
**`split+A-raw-cos-m0.05`**: vestigial split on ERes2NetV2 (unchanged), then the centroid step on
non-overlapped segments with **ERes2Net-aug** embeddings in place of ERes2NetV2, keeping the previously validated
margin of 0.05 (not re-tuned). In-sample 34.19 / 36.46. LOSO over margins (`third`/`posthoc-A-only`): 34.73 / 36.59.
ORACLE move accuracy 81 % (198 moves), vs 71 % (190 moves) for the previous best. `split+A-raw-cos-m0.025`
(33.58 / 36.46) is also written for reference.

| hyps dir | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1 | R1 |
|---|---|---|---|---|---|---|---|---|
| `hyps/moss-reattr2__split_A-raw-cos-m0.05` | 29.77 | 32.72 | 52.58 | 55.69 | 20.23 | 20.96 | 34.19 | 36.46 |
| `hyps/moss-reattr2__split_A-raw-cos-m0.025` | 29.77 | 32.82 | 50.74 | 55.59 | 20.23 | 20.96 | 33.58 | 36.46 |

These match grid.csv exactly (fast cpCER, full-metric scoring too). The hyps keep MOSS segment identity: same
segments in the same order, with identical start, end and text. Only `speaker` changes, and
`provenance.orig_speaker` holds the MOSS label.

### Reproduce
```
# 1. ERes2NetV2 (+ CAM++) per-segment caches -> results/phase2/reattribute/emb/{eres2netv2_zh,campplus_zh}/<rec>.npz
#    model ids iic/speech_eres2netv2_sv_zh-cn_16k-common, iic/speech_campplus_sv_zh-cn_16k-common (only ERes2NetV2 is used here)
.venv/bin/python -m mtasr.ensemble.reattribute embed
# 2. ERes2Net-aug per-segment caches -> results/phase2/reattr2/emb/eres2net_aug_zh/<rec>.npz
#    (waits for >= 6 GB free GPU, caps itself at 3 GB; ~2.5 min + first-time download of 211 MB)
.venv/bin/python -m mtasr.ensemble.reattr2 embed eres2net_aug_zh noturns
# 3. CPU, seconds: writes hyps/moss-reattr2__split_A-raw-cos-m0.05/ and .../m0.025/, prints per-recording cpCER
.venv/bin/python -m mtasr.ensemble.reattr2 run --only split+A-raw-cos-m0.05,split+A-raw-cos-m0.025
```
Each cache stores the anchor's segment signature and is recomputed if the MOSS hyps change. Both caches use the
"nonovl" variant: the segment's non-overlapped audio, embedded when it is >= 0.6 s.

### Provenance of ERes2Net-aug
- ModelScope id `iic/speech_eres2net_sv_zh-cn_16k-common` (ERes2Net-aug, 192-d, zh-cn "common" model trained on
  about 200k Chinese speakers), revision `master` (snapshot created-at 1720590497, i.e. 2024-07-10).
  ModelScope file revisions: `pretrained_eres2net_aug.ckpt` f8b0323ae939f995005eba39e2b83d6e82672de7,
  `configuration.json` c5be2951632ef06e1a389b0d4fc19b595fc55db3.
- Checkpoint sha256 `ad78a02cab9dc23385c3fe235d1c3a370c0bd89ef192d0250546b370b0b8f227`, 221,210,095 bytes
  (211 MB). configuration.json sha256 `2bf72a14b52750eba9dfe94dac403605cc02938d2d05fe2334cff099d104cd43`.
- Local cache: `~/.cache/modelscope/hub/models/iic/speech_eres2net_sv_zh-cn_16k-common/`.
- Network class `modelscope.models.audio.sv.ERes2Net_aug.ERes2Net_aug` (default arguments, strict state-dict load),
  80-bin Kaldi fbank + CMN. This is the same front-end as our ERes2NetV2 wrapper.
- Licence and eligibility: Apache-2.0, from Alibaba DAMO's **3D-Speaker** project, the same project, licence,
  publisher and distribution channel as ERes2NetV2 (`iic/speech_eres2netv2_sv_zh-cn_16k-common`, Apache-2.0).
  Its eligibility status is therefore the same as that of the embedder already in use. It is a pretrained
  model, used frozen, with no training or adaptation.
