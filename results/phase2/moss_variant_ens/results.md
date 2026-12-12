# MOSS variants as diarization hypotheses: re-attribution, selection, label voting

Variant pool (auto-discovered: `moss__sampleT0.7_s*`, `moss__fe-wpe*`, `moss__fe-lufs*`, `moss__fe-peaknorm*`; greedy = `moss_transcribe_diarize`): greedy = `moss_transcribe_diarize`, gain_m6 = `moss__fe-gain_m6`, gain_p6 = `moss__fe-gain_p6`, lufs20 = `moss__fe-lufs20`, lufs23 = `moss__fe-lufs23`, noise40 = `moss__fe-noise40`, peaknorm = `moss__fe-peaknorm`, wpe10 = `moss__fe-wpe10`, wpe10_blk30 = `moss__fe-wpe10_blk30`, wpe10_blk60 = `moss__fe-wpe10_blk60`, wpe20 = `moss__fe-wpe20`. Front-end views (`moss__fe-*`) are greedy MOSS decodes of near-identity processed audio (test-time augmentation). Their timestamps share the mixture timeline, and ERes2NetV2 embeddings are always taken from the mixture.
Re-attribution = the current-best pipeline (vestigial split 1% chars + centroid margin 0.05 on non-overlapped segments, centroids from >= 1.5 s), applied per variant on that variant's own segments. Reproduction: re-attributed greedy == `moss-reattr__split+centroid-m0.05-nonovlonly` on all 6 recordings: **True**.
Scoring: p2score.score (score_hyps vs hyps/reference). Rates are in %. MEAN = mean over sessions per device (`mean_over` shows `MEAN (2/3)` when a variant lacks recordings). D1 and R1 are processed independently. LOSO = leave-one-session-out, both devices of the held-out session held out together, parameters shared across D1/R1, ties broken by grid order. **ORACLE rows are headroom only. No gain is claimed from them.**
Cost: embedding cache log `embed_walltime.json` (first run: 170.6 s, 0.79 GB; last run: 97.2 s, 0.71 GB peak torch alloc). CPU part: 48 s.

## Pools (size per recording; a variant missing a recording is skipped there)

| pool | members | suffix | hyps written | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 |
|---|---|---|---|---|---|---|---|---|---|
| tta11 | greedy,gain_m6,gain_p6,lufs20,lufs23,noise40,peaknorm,wpe10,wpe10_blk30,wpe10_blk60,wpe20 | -tta11 | True | 11 | 11 | 11 | 11 | 11 | 11 |

Seed pools (p4, seeds<n>) and the TTA pool (tta<n>) are never mixed. Hyps are written for p4 (round-2 names, no suffix), the largest seed pool and the TTA pool. Intermediate seed pools are scored only.

## Conclusion

The hand-written conclusion was written for the pool greedy, s0, s1, s2, lufs23, wpe10. It does not apply to this pool. Read the tables. The TTA-pool trust analysis is in `tta*/results.md`.

## 1. Each variant re-attributed (standalone)

| type | system | D1 | R1 | dD1_vs_best | dR1_vs_best | mean_over |
|---|---|---|---|---|---|---|
| system | raw__current-best | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | raw__greedy | 38.72 | 37.83 | 4.01 | 1.26 | MEAN |
| system | ra__greedy | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | raw__gain_m6 | 36.38 | 36.76 | 1.67 | 0.19 | MEAN |
| system | ra__gain_m6 | 34.83 | 35.08 | 0.12 | -1.49 | MEAN |
| system | raw__gain_p6 | 39.07 | 36.81 | 4.36 | 0.24 | MEAN |
| system | ra__gain_p6 | 35.44 | 33.88 | 0.74 | -2.70 | MEAN |
| system | raw__lufs20 | 38.47 | 37.94 | 3.76 | 1.37 | MEAN |
| system | ra__lufs20 | 35.72 | 34.13 | 1.02 | -2.44 | MEAN |
| system | raw__lufs23 | 38.34 | 35.99 | 3.63 | -0.59 | MEAN |
| system | ra__lufs23 | 35.08 | 34.60 | 0.37 | -1.98 | MEAN |
| system | raw__noise40 | 38.72 | 38.41 | 4.01 | 1.84 | MEAN |
| system | ra__noise40 | 34.90 | 35.52 | 0.19 | -1.05 | MEAN |
| system | raw__peaknorm | 39.02 | 33.68 | 4.32 | -2.89 | MEAN |
| system | ra__peaknorm | 35.24 | 31.90 | 0.53 | -4.67 | MEAN |
| system | raw__wpe10 | 38.52 | 37.64 | 3.82 | 1.07 | MEAN |
| system | ra__wpe10 | 35.09 | 36.31 | 0.39 | -0.27 | MEAN |
| system | raw__wpe10_blk30 | 38.05 | 33.88 | 3.34 | -2.69 | MEAN |
| system | ra__wpe10_blk30 | 34.90 | 32.07 | 0.20 | -4.51 | MEAN |
| system | raw__wpe10_blk60 | 38.16 | 34.28 | 3.45 | -2.30 | MEAN |
| system | ra__wpe10_blk60 | 34.71 | 32.52 | 0.01 | -4.05 | MEAN |
| system | raw__wpe20 | 38.40 | 37.19 | 3.69 | 0.62 | MEAN |
| system | ra__wpe20 | 34.46 | 35.93 | -0.25 | -0.65 | MEAN |

| system | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 |
|---|---|---|---|---|---|---|
| raw__current-best | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 |
| raw__greedy | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 |
| ra__greedy | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 |
| raw__gain_m6 | 31.42 | 32.93 | 56.95 | 56.58 | 20.77 | 20.77 |
| ra__gain_m6 | 29.35 | 33.10 | 54.38 | 51.31 | 20.77 | 20.82 |
| raw__gain_p6 | 32.55 | 32.20 | 63.68 | 62.78 | 20.98 | 15.44 |
| ra__gain_p6 | 30.77 | 32.90 | 54.58 | 53.25 | 20.98 | 15.48 |
| raw__lufs20 | 32.05 | 32.98 | 61.85 | 65.37 | 21.49 | 15.47 |
| ra__lufs20 | 30.05 | 33.02 | 56.20 | 53.92 | 20.92 | 15.45 |
| raw__lufs23 | 32.16 | 32.90 | 62.06 | 59.70 | 20.80 | 15.35 |
| ra__lufs23 | 30.14 | 33.02 | 54.28 | 55.41 | 20.80 | 15.35 |
| raw__noise40 | 31.67 | 32.59 | 64.21 | 61.65 | 20.29 | 21.00 |
| ra__noise40 | 29.77 | 32.76 | 54.64 | 52.66 | 20.29 | 21.14 |
| raw__peaknorm | 31.74 | 32.76 | 64.46 | 53.03 | 20.88 | 15.26 |
| ra__peaknorm | 29.72 | 32.84 | 55.11 | 47.61 | 20.88 | 15.26 |
| raw__wpe10 | 31.55 | 32.57 | 64.06 | 59.49 | 19.96 | 20.87 |
| ra__wpe10 | 29.68 | 32.81 | 55.64 | 55.20 | 19.96 | 20.91 |
| raw__wpe10_blk30 | 30.01 | 32.15 | 64.17 | 54.57 | 19.96 | 14.94 |
| ra__wpe10_blk30 | 29.11 | 32.51 | 55.64 | 48.75 | 19.96 | 14.94 |
| raw__wpe10_blk60 | 30.18 | 32.36 | 64.14 | 55.58 | 20.15 | 14.89 |
| ra__wpe10_blk60 | 29.03 | 32.43 | 54.96 | 50.25 | 20.15 | 14.89 |
| raw__wpe20 | 30.86 | 32.41 | 64.56 | 58.26 | 19.78 | 20.91 |
| ra__wpe20 | 29.24 | 32.59 | 54.35 | 54.28 | 19.78 | 20.91 |

## 2. Selection criteria, pool tta11 (greedy,gain_m6,gain_p6,lufs20,lufs23,noise40,peaknorm,wpe10,wpe10_blk30,wpe10_blk60,wpe20)

| type | system | D1 | R1 | dD1_vs_best | dR1_vs_best | mean_over |
|---|---|---|---|---|---|---|
| system | raw__current-best | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | sel__sil-max-tta11 | 34.87 | 32.75 | 0.16 | -3.82 | MEAN |
| system | sel__intra-inter-max-tta11 | 35.01 | 32.52 | 0.31 | -4.05 | MEAN |
| system | sel__nspk-max-tta11 | 34.78 | 36.57 | 0.08 | 0.00 | MEAN |
| system | sel__nspk-mode-tta11 | 34.71 | 34.74 | 0.00 | -1.83 | MEAN |
| system | sel__mbr-medoid-tta11 | 35.36 | 32.65 | 0.66 | -3.92 | MEAN |
| LOSO | loso__selection-criterion-tta11 | 34.90 | 32.75 | 0.19 | -3.82 | MEAN |
| ORACLE | ORACLE__best-of-pool-tta11 | 34.32 | 31.64 | -0.39 | -4.93 | MEAN |

LOSO over criteria: LOSO:selection-criterion-tta11: 34.90 / 32.75 (20260909-1: sel__sil-max-tta11; 20260909-6: sel__intra-inter-max-tta11; 20260915-6: sel__intra-inter-max-tta11)

Picks: **sil-max**: 20260909-1_D1=gain_m6, 20260909-1_R1=gain_m6, 20260909-6_D1=lufs23, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_p6, 20260915-6_R1=wpe10_blk60; **intra-inter-max**: 20260909-1_D1=wpe10, 20260909-1_R1=wpe10_blk60, 20260909-6_D1=gain_m6, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_p6, 20260915-6_R1=wpe10_blk60; **nspk-max**: 20260909-1_D1=greedy, 20260909-1_R1=greedy, 20260909-6_D1=gain_m6, 20260909-6_R1=greedy, 20260915-6_D1=greedy, 20260915-6_R1=greedy; **nspk-mode**: 20260909-1_D1=greedy, 20260909-1_R1=greedy, 20260909-6_D1=greedy, 20260909-6_R1=greedy, 20260915-6_D1=greedy, 20260915-6_R1=gain_p6; **mbr-medoid**: 20260909-1_D1=wpe10, 20260909-1_R1=greedy, 20260909-6_D1=wpe10, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_m6, 20260915-6_R1=wpe10_blk60

## 2. Selection criteria, pool tta11 (greedy,gain_m6,gain_p6,lufs20,lufs23,noise40,peaknorm,wpe10,wpe10_blk30,wpe10_blk60,wpe20)

| type | system | D1 | R1 | dD1_vs_best | dR1_vs_best | mean_over |
|---|---|---|---|---|---|---|
| system | raw__current-best | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | sel__sil-max-tta11 | 34.87 | 32.75 | 0.16 | -3.82 | MEAN |
| system | sel__intra-inter-max-tta11 | 35.01 | 32.52 | 0.31 | -4.05 | MEAN |
| system | sel__nspk-max-tta11 | 34.78 | 36.57 | 0.08 | 0.00 | MEAN |
| system | sel__nspk-mode-tta11 | 34.71 | 34.74 | 0.00 | -1.83 | MEAN |
| system | sel__mbr-medoid-tta11 | 35.36 | 32.65 | 0.66 | -3.92 | MEAN |
| LOSO | loso__selection-criterion-tta11 | 34.90 | 32.75 | 0.19 | -3.82 | MEAN |
| ORACLE | ORACLE__best-of-pool-tta11 | 34.32 | 31.64 | -0.39 | -4.93 | MEAN |

LOSO over criteria: LOSO:selection-criterion-tta11: 34.90 / 32.75 (20260909-1: sel__sil-max-tta11; 20260909-6: sel__intra-inter-max-tta11; 20260915-6: sel__intra-inter-max-tta11)

Picks: **sil-max**: 20260909-1_D1=gain_m6, 20260909-1_R1=gain_m6, 20260909-6_D1=lufs23, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_p6, 20260915-6_R1=wpe10_blk60; **intra-inter-max**: 20260909-1_D1=wpe10, 20260909-1_R1=wpe10_blk60, 20260909-6_D1=gain_m6, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_p6, 20260915-6_R1=wpe10_blk60; **nspk-max**: 20260909-1_D1=greedy, 20260909-1_R1=greedy, 20260909-6_D1=gain_m6, 20260909-6_R1=greedy, 20260915-6_D1=greedy, 20260915-6_R1=greedy; **nspk-mode**: 20260909-1_D1=greedy, 20260909-1_R1=greedy, 20260909-6_D1=greedy, 20260909-6_R1=greedy, 20260915-6_D1=greedy, 20260915-6_R1=gain_p6; **mbr-medoid**: 20260909-1_D1=wpe10, 20260909-1_R1=greedy, 20260909-6_D1=wpe10, 20260909-6_R1=wpe10_blk60, 20260915-6_D1=gain_m6, 20260915-6_R1=wpe10_blk60

## 3. How trustworthy are the criteria? (per recording, across the re-attributed pool variants)

spearman_x_vs_cpCER < 0 means a higher criterion value goes with a lower cpCER (what a mechanism predicts). Regret = cpCER(pick) - cpCER(ORACLE best of pool), in pp. random_pick_expected_regret = mean over the pool minus the ORACLE. b_rank_of_oracle = rank of the ORACLE variant by criterion (b) (1 = it would be picked). With 4-6 variants per recording a single Spearman value is very noisy. Read the sign pattern and the regret, not one coefficient.

### pool tta11

| pool | recording | pool_size | spearman_b_vs_cpCER | spearman_a_vs_cpCER | oracle_pick | oracle_cpCER | b_pick | b_regret | a_pick | a_regret | greedy_regret | random_pick_expected_regret | b_margin_pick_minus_greedy | b_rank_of_oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tta11 | 20260909-1_D1 | 11 | -0.545 | -0.482 | wpe10_blk60 | 29.027 | wpe10 | 0.651 | gain_m6 | 0.319 | 0.717 | 0.663 | 0.004 | 5 |
| tta11 | 20260909-1_R1 | 11 | -0.319 | -0.068 | wpe10_blk60 | 32.426 | wpe10_blk60 | 0.000 | gain_m6 | 0.677 | 0.372 | 0.372 | 0.024 | 1 |
| tta11 | 20260909-6_D1 | 11 | -0.296 | -0.374 | greedy | 54.147 | gain_m6 | 0.232 | lufs23 | 0.136 | 0.000 | 0.758 | 0.015 | 5 |
| tta11 | 20260909-6_R1 | 11 | -0.218 | -0.618 | peaknorm | 47.610 | wpe10_blk60 | 2.642 | wpe10_blk60 | 2.642 | 8.348 | 4.991 | 0.022 | 10 |
| tta11 | 20260915-6_D1 | 11 | 0.478 | 0.465 | wpe20 | 19.778 | gain_p6 | 1.205 | gain_p6 | 1.205 | 0.455 | 0.651 | 0.002 | 7 |
| tta11 | 20260915-6_R1 | 11 | -0.528 | -0.301 | wpe10_blk60 | 14.894 | wpe10_blk60 | 0.000 | wpe10_blk60 | 0.000 | 6.068 | 2.935 | 0.033 | 1 |

Means over the 6 recordings: spearman_b_vs_cpCER = -0.238, spearman_a_vs_cpCER = -0.230, b_regret = 0.788, a_regret = 0.830, greedy_regret = 2.660, random_pick_expected_regret = 1.728; recordings with spearman_b < 0: 5/6; with spearman_a < 0: 5/6.

### pool tta11

| pool | recording | pool_size | spearman_b_vs_cpCER | spearman_a_vs_cpCER | oracle_pick | oracle_cpCER | b_pick | b_regret | a_pick | a_regret | greedy_regret | random_pick_expected_regret | b_margin_pick_minus_greedy | b_rank_of_oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tta11 | 20260909-1_D1 | 11 | -0.545 | -0.482 | wpe10_blk60 | 29.027 | wpe10 | 0.651 | gain_m6 | 0.319 | 0.717 | 0.663 | 0.004 | 5 |
| tta11 | 20260909-1_R1 | 11 | -0.319 | -0.068 | wpe10_blk60 | 32.426 | wpe10_blk60 | 0.000 | gain_m6 | 0.677 | 0.372 | 0.372 | 0.024 | 1 |
| tta11 | 20260909-6_D1 | 11 | -0.296 | -0.374 | greedy | 54.147 | gain_m6 | 0.232 | lufs23 | 0.136 | 0.000 | 0.758 | 0.015 | 5 |
| tta11 | 20260909-6_R1 | 11 | -0.218 | -0.618 | peaknorm | 47.610 | wpe10_blk60 | 2.642 | wpe10_blk60 | 2.642 | 8.348 | 4.991 | 0.022 | 10 |
| tta11 | 20260915-6_D1 | 11 | 0.478 | 0.465 | wpe20 | 19.778 | gain_p6 | 1.205 | gain_p6 | 1.205 | 0.455 | 0.651 | 0.002 | 7 |
| tta11 | 20260915-6_R1 | 11 | -0.528 | -0.301 | wpe10_blk60 | 14.894 | wpe10_blk60 | 0.000 | wpe10_blk60 | 0.000 | 6.068 | 2.935 | 0.033 | 1 |

Means over the 6 recordings: spearman_b_vs_cpCER = -0.238, spearman_a_vs_cpCER = -0.230, b_regret = 0.788, a_regret = 0.830, greedy_regret = 2.660, random_pick_expected_regret = 1.728; recordings with spearman_b < 0: 5/6; with spearman_a < 0: 5/6.

## 4. Label voting vs pool size (base = greedy)

Current best: 34.71 / 36.57 in-sample, 34.79 / 36.64 LOSO. `n_relabel_step` = relabels made by the vote step (vote-only/pre: vs raw greedy labels; post: vs re-attributed greedy). frac_correct_ORACLE as in reattribute.py (clean-labelled segments only). family_LOSO = LOSO over the 6 (w, text-match) configs of that family in that pool.

| pool | pool_size(min-max) | config | D1 | R1 | 909-6_D1 | 909-6_R1 | n_relabel_step | frac_correct_ORACLE | family_LOSO_D1 | family_LOSO_R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| tta11 | 11-11 | vote-only[w1] | 39.59 | 36.73 | 65.26 | 60.68 | 443.00 | 0.70 | 38.90 | 35.78 |
| tta11 | 11-11 | vote-only[w2-tm] | 38.95 | 37.70 | 64.76 | 60.25 | 134.00 | 0.60 | 38.90 | 35.78 |
| tta11 | 11-11 | vote-pre[w1] | 37.80 | 35.44 | 61.64 | 56.71 | 610.00 | 0.74 | 35.21 | 34.44 |
| tta11 | 11-11 | vote-pre[w2-tm] | 35.18 | 36.43 | 55.39 | 56.26 | 377.00 | 0.64 | 35.21 | 34.44 |
| tta11 | 11-11 | vote-post[w1] | 36.00 | 35.28 | 56.30 | 56.19 | 506.00 | 0.76 | 35.14 | 34.09 |
| tta11 | 11-11 | vote-post[w2-tm] | 35.01 | 36.18 | 54.83 | 55.52 | 169.00 | 0.54 | 35.14 | 34.09 |

### LOSO (all families, all pools)

| loso_family | pool | n_configs | D1_LOSO | R1_LOSO | selected (held-out session: config) |
|---|---|---|---|---|---|
| LOSO:selection-criterion-tta11 | tta11 | 5 | 34.90 | 32.75 | 20260909-1: sel__sil-max-tta11; 20260909-6: sel__intra-inter-max-tta11; 20260915-6: sel__intra-inter-max-tta11 |
| LOSO:voting:vote-only-tta11 | tta11 | 6 | 38.90 | 35.78 | 20260909-1: vote-only[w1-tm]-tta11; 20260909-6: vote-only[w1-tm]-tta11; 20260915-6: vote-only[w1-tm]-tta11 |
| LOSO:voting:vote-post-tta11 | tta11 | 6 | 35.14 | 34.09 | 20260909-1: vote-post[w1-tm]-tta11; 20260909-6: vote-post[w1-tm]-tta11; 20260915-6: vote-post[w1-tm]-tta11 |
| LOSO:voting:vote-pre-tta11 | tta11 | 6 | 35.21 | 34.44 | 20260909-1: vote-pre[w1-tm]-tta11; 20260909-6: vote-pre[w1.5-tm]-tta11; 20260915-6: vote-pre[w1-tm]-tta11 |
| LOSO:all-greedy-base-voting+current-best-tta11 | tta11 | 19 | 35.23 | 34.46 | 20260909-1: vote-post[w1-tm]-tta11; 20260909-6: vote-pre[w1.5-tm]-tta11; 20260915-6: vote-post[w1-tm]-tta11 |
| LOSO:ra-variant |  | 11 | 35.19 | 32.78 | 20260909-1: ra__peaknorm; 20260909-6: ra__wpe10_blk60; 20260915-6: ra__peaknorm |
| LOSO:iters(m0.05) |  | 3 | 34.71 | 36.57 | 20260909-1: iter-centroid[m0.05,it3]; 20260909-6: ra__greedy; 20260915-6: iter-centroid[m0.05,it3] |

## 20260909-6 (the dominant error)

| type | system | device | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk |
|---|---|---|---|---|---|---|---|---|---|
| system | raw__current-best | D1 | 54.15 | 22.48 | 11.83 | 19.83 | 44.36 | 4.00 | 4.00 |
| system | raw__current-best | R1 | 55.96 | 24.73 | 10.36 | 20.86 | 49.19 | 4.00 | 4.00 |
| system | ra__greedy | D1 | 54.15 | 22.48 | 11.83 | 19.83 | 44.36 | 4.00 | 4.00 |
| system | ra__greedy | R1 | 55.96 | 24.73 | 10.36 | 20.86 | 49.19 | 4.00 | 4.00 |
| system | ra__gain_m6 | D1 | 54.38 | 23.41 | 11.38 | 19.58 | 46.67 | 5.00 | 4.00 |
| system | ra__gain_m6 | R1 | 51.31 | 21.24 | 10.43 | 19.64 | 42.97 | 4.00 | 4.00 |
| system | ra__gain_p6 | D1 | 54.58 | 19.99 | 9.72 | 24.87 | 47.03 | 4.00 | 4.00 |
| system | ra__gain_p6 | R1 | 53.25 | 19.19 | 9.61 | 24.45 | 46.20 | 4.00 | 4.00 |
| system | ra__lufs20 | D1 | 56.20 | 20.81 | 10.84 | 24.55 | 47.77 | 4.00 | 4.00 |
| system | ra__lufs20 | R1 | 53.92 | 19.15 | 11.78 | 22.99 | 45.74 | 4.00 | 4.00 |
| system | ra__lufs23 | D1 | 54.28 | 21.37 | 9.94 | 22.97 | 45.78 | 4.00 | 4.00 |
| system | ra__lufs23 | R1 | 55.41 | 29.06 | 7.37 | 18.98 | 49.90 | 4.00 | 4.00 |
| system | ra__noise40 | D1 | 54.64 | 21.60 | 12.13 | 20.90 | 45.11 | 4.00 | 4.00 |
| system | ra__noise40 | R1 | 52.66 | 20.28 | 11.06 | 21.33 | 44.28 | 4.00 | 4.00 |
| system | ra__peaknorm | D1 | 55.11 | 24.30 | 10.77 | 20.05 | 45.21 | 4.00 | 4.00 |
| system | ra__peaknorm | R1 | 47.61 | 19.94 | 8.01 | 19.66 | 42.74 | 4.00 | 4.00 |
| system | ra__wpe10 | D1 | 55.64 | 22.81 | 12.12 | 20.71 | 45.59 | 4.00 | 4.00 |
| system | ra__wpe10 | R1 | 55.20 | 24.28 | 10.40 | 20.51 | 48.32 | 4.00 | 4.00 |
| system | ra__wpe10_blk30 | D1 | 55.64 | 22.87 | 12.17 | 20.60 | 45.20 | 4.00 | 4.00 |
| system | ra__wpe10_blk30 | R1 | 48.75 | 20.73 | 8.38 | 19.65 | 43.54 | 4.00 | 4.00 |
| system | ra__wpe10_blk60 | D1 | 54.96 | 23.75 | 11.29 | 19.92 | 44.96 | 4.00 | 4.00 |
| system | ra__wpe10_blk60 | R1 | 50.25 | 21.29 | 9.00 | 19.96 | 43.87 | 4.00 | 4.00 |
| system | ra__wpe20 | D1 | 54.35 | 23.33 | 11.26 | 19.76 | 45.23 | 4.00 | 4.00 |
| system | ra__wpe20 | R1 | 54.28 | 23.87 | 10.15 | 20.26 | 47.86 | 4.00 | 4.00 |
| system | sel__intra-inter-max-tta11 | D1 | 54.38 | 23.41 | 11.38 | 19.58 | 46.67 | 5.00 | 4.00 |
| system | sel__intra-inter-max-tta11 | R1 | 50.25 | 21.29 | 9.00 | 19.96 | 43.87 | 4.00 | 4.00 |
| system | vote-post[w2-tm]-tta11 | D1 | 54.83 | 23.27 | 11.78 | 19.77 | 45.22 | 4.00 | 4.00 |
| system | vote-post[w2-tm]-tta11 | R1 | 55.52 | 22.63 | 11.19 | 21.69 | 48.12 | 4.00 | 4.00 |
| ORACLE | ORACLE__best-of-pool-tta11 | D1 | 54.15 | 22.48 | 11.83 | 19.83 | 44.36 | 4.00 | 4.00 |
| ORACLE | ORACLE__best-of-pool-tta11 | R1 | 47.61 | 19.94 | 8.01 | 19.66 | 42.74 | 4.00 | 4.00 |

## Iterated centroid

Already evaluated in round 1b (`results/phase2/reattribute_sens/grid.csv`, d:iters), regenerated here: m0.05 it2 = 34.42 / 36.71, it3 = 34.42 / 36.67. LOSO over {1,2,3} passes = 34.71 / 36.57. Round-1b LOSO over iters x margin = 35.29 / 37.08. Null.

## All systems: MEAN cpCER

| type | system | D1 | R1 | dD1_vs_best | dR1_vs_best | mean_over |
|---|---|---|---|---|---|---|
| system | raw__current-best | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | raw__greedy | 38.72 | 37.83 | 4.01 | 1.26 | MEAN |
| system | ra__greedy | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| system | raw__gain_m6 | 36.38 | 36.76 | 1.67 | 0.19 | MEAN |
| system | ra__gain_m6 | 34.83 | 35.08 | 0.12 | -1.49 | MEAN |
| system | raw__gain_p6 | 39.07 | 36.81 | 4.36 | 0.24 | MEAN |
| system | ra__gain_p6 | 35.44 | 33.88 | 0.74 | -2.70 | MEAN |
| system | raw__lufs20 | 38.47 | 37.94 | 3.76 | 1.37 | MEAN |
| system | ra__lufs20 | 35.72 | 34.13 | 1.02 | -2.44 | MEAN |
| system | raw__lufs23 | 38.34 | 35.99 | 3.63 | -0.59 | MEAN |
| system | ra__lufs23 | 35.08 | 34.60 | 0.37 | -1.98 | MEAN |
| system | raw__noise40 | 38.72 | 38.41 | 4.01 | 1.84 | MEAN |
| system | ra__noise40 | 34.90 | 35.52 | 0.19 | -1.05 | MEAN |
| system | raw__peaknorm | 39.02 | 33.68 | 4.32 | -2.89 | MEAN |
| system | ra__peaknorm | 35.24 | 31.90 | 0.53 | -4.67 | MEAN |
| system | raw__wpe10 | 38.52 | 37.64 | 3.82 | 1.07 | MEAN |
| system | ra__wpe10 | 35.09 | 36.31 | 0.39 | -0.27 | MEAN |
| system | raw__wpe10_blk30 | 38.05 | 33.88 | 3.34 | -2.69 | MEAN |
| system | ra__wpe10_blk30 | 34.90 | 32.07 | 0.20 | -4.51 | MEAN |
| system | raw__wpe10_blk60 | 38.16 | 34.28 | 3.45 | -2.30 | MEAN |
| system | ra__wpe10_blk60 | 34.71 | 32.52 | 0.01 | -4.05 | MEAN |
| system | raw__wpe20 | 38.40 | 37.19 | 3.69 | 0.62 | MEAN |
| system | ra__wpe20 | 34.46 | 35.93 | -0.25 | -0.65 | MEAN |
| system | sel__sil-max-tta11 | 34.87 | 32.75 | 0.16 | -3.82 | MEAN |
| system | sel__intra-inter-max-tta11 | 35.01 | 32.52 | 0.31 | -4.05 | MEAN |
| system | sel__nspk-max-tta11 | 34.78 | 36.57 | 0.08 | 0.00 | MEAN |
| system | sel__nspk-mode-tta11 | 34.71 | 34.74 | 0.00 | -1.83 | MEAN |
| system | sel__mbr-medoid-tta11 | 35.36 | 32.65 | 0.66 | -3.92 | MEAN |
| system | vote-only[w1]-tta11 | 39.59 | 36.73 | 4.89 | 0.16 | MEAN |
| system | vote-pre[w1]-tta11 | 37.80 | 35.44 | 3.09 | -1.13 | MEAN |
| system | vote-post[w1]-tta11 | 36.00 | 35.28 | 1.29 | -1.29 | MEAN |
| system | vote-only[w1-tm]-tta11 | 38.90 | 35.78 | 4.19 | -0.80 | MEAN |
| system | vote-pre[w1-tm]-tta11 | 35.27 | 34.14 | 0.56 | -2.43 | MEAN |
| system | vote-post[w1-tm]-tta11 | 35.14 | 34.09 | 0.43 | -2.49 | MEAN |
| system | vote-only[w1.5]-tta11 | 39.44 | 36.53 | 4.73 | -0.04 | MEAN |
| system | vote-pre[w1.5]-tta11 | 35.62 | 35.42 | 0.91 | -1.15 | MEAN |
| system | vote-post[w1.5]-tta11 | 35.67 | 35.11 | 0.96 | -1.46 | MEAN |
| system | vote-only[w1.5-tm]-tta11 | 38.95 | 35.94 | 4.24 | -0.63 | MEAN |
| system | vote-pre[w1.5-tm]-tta11 | 35.19 | 34.37 | 0.48 | -2.20 | MEAN |
| system | vote-post[w1.5-tm]-tta11 | 35.12 | 34.36 | 0.41 | -2.21 | MEAN |
| system | vote-only[w2]-tta11 | 39.31 | 38.33 | 4.60 | 1.76 | MEAN |
| system | vote-pre[w2]-tta11 | 35.48 | 37.09 | 0.77 | 0.52 | MEAN |
| system | vote-post[w2]-tta11 | 35.50 | 36.88 | 0.79 | 0.31 | MEAN |
| system | vote-only[w2-tm]-tta11 | 38.95 | 37.70 | 4.24 | 1.13 | MEAN |
| system | vote-pre[w2-tm]-tta11 | 35.18 | 36.43 | 0.47 | -0.15 | MEAN |
| system | vote-post[w2-tm]-tta11 | 35.01 | 36.18 | 0.30 | -0.40 | MEAN |
| system | iter-centroid[m0.05,it2] | 34.42 | 36.71 | -0.29 | 0.14 | MEAN |
| system | iter-centroid[m0.05,it3] | 34.42 | 36.67 | -0.29 | 0.10 | MEAN |
| LOSO | loso__selection-criterion-tta11 | 34.90 | 32.75 | 0.19 | -3.82 | MEAN |
| LOSO | loso__voting:vote-only-tta11 | 38.90 | 35.78 | 4.19 | -0.80 | MEAN |
| LOSO | loso__voting:vote-post-tta11 | 35.14 | 34.09 | 0.43 | -2.49 | MEAN |
| LOSO | loso__voting:vote-pre-tta11 | 35.21 | 34.44 | 0.50 | -2.13 | MEAN |
| LOSO | loso__all-greedy-base-voting-plus-current-best-tta11 | 35.23 | 34.46 | 0.52 | -2.12 | MEAN |
| LOSO | loso__ra-variant | 35.19 | 32.78 | 0.48 | -3.79 | MEAN |
| LOSO | loso__iters(m0.05) | 34.71 | 36.57 | 0.00 | 0.00 | MEAN |
| ORACLE | ORACLE__best-of-pool-tta11 | 34.32 | 31.64 | -0.39 | -4.93 | MEAN |

Relabel counts and ORACLE accuracy for all voting systems: `relabel_ORACLE.csv`. Criterion values: `selection_criteria.csv`. Criterion diagnostics: `criterion_trust.csv`.

