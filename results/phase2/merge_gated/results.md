# Phase 2 round 1b T2 — separability-conditioned speaker merge

Code: `mtasr/ensemble/reattr_sens.py t2`. Separability = reference-free scores from the cached non-overlapped-only embeddings and the MOSS labels, on non-overlapped segments >= 1 s: (i) cosine silhouette, (ii) mean between-centroid cosine distance / mean segment-to-own-centroid distance, (iii) cosine of the two closest centroids. Merge rule: merge the two closest speakers (LONG_S centroids) iff separability >= s AND their cosine > t; at most one merge, never below 2 speakers, the shorter speaker is absorbed. (iii) is reported but not used as a gate (it conflicts by construction with the cosine > t condition). The s grids were fixed after looking at the reference-free separability values (not at any reference): {'sil': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 'ratio': [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]}; t in [0.5, 0.6, 0.7]. ERes2NetV2 embeddings throughout.

LOSO protocol: parameters shared across D1 and R1 (task rule). For each held-out session the config with the lowest mean cpCER over the 4 training recordings (2 other sessions x 2 devices) is chosen (ties -> first in grid order) and applied to both devices of the held-out session. `LOSO_perdev_*` = the older per-device selection (for comparison with results/phase2/reattribute/loso_cv.csv).

`LOSO_consTB_*` = POST-HOC tie-break variant: among configs tied on the training sessions, prefer the most conservative gate (largest s; no merge = most conservative). It was added after seeing that grid-order tie-breaking selects s=0 (no gate) whenever both training sessions are well separated. It is reported for transparency and is not a pre-registered rule.

## Separability vs ORACLE EER (EER/AUC from results/phase2/reattribute/ORACLE_cosine.csv, nonovl variant)

| recording | embedder | n_seg(>=1s nonovl) | silhouette | between/within ratio | closest-centroid cos (sep set) | closest pair (LONG_S centroids) | ORACLE_EER_% | ORACLE_AUC |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | eres2netv2_zh | 322 | 0.36 | 2.45 | 0.69 | S01-S04 0.672 | 8.27 | 0.97 |
| 20260909-1_D1 | campplus_zh | 322 | 0.34 | 1.94 | 0.78 | S01-S04 0.739 | 11.76 | 0.94 |
| 20260909-1_R1 | eres2netv2_zh | 356 | 0.37 | 2.16 | 0.73 | S03-S04 0.717 | 6.88 | 0.98 |
| 20260909-1_R1 | campplus_zh | 356 | 0.33 | 1.90 | 0.69 | S03-S04 0.657 | 9.37 | 0.96 |
| 20260909-6_D1 | eres2netv2_zh | 352 | 0.09 | 0.55 | 0.84 | S02-S04 0.816 | 35.43 | 0.71 |
| 20260909-6_D1 | campplus_zh | 352 | 0.08 | 0.46 | 0.87 | S02-S04 0.859 | 38.77 | 0.66 |
| 20260909-6_R1 | eres2netv2_zh | 369 | 0.08 | 0.53 | 0.89 | S02-S03 0.858 | 32.25 | 0.74 |
| 20260909-6_R1 | campplus_zh | 369 | 0.06 | 0.46 | 0.90 | S01-S02 0.868 | 36.59 | 0.69 |
| 20260915-6_D1 | eres2netv2_zh | 186 | 0.53 | 3.67 | 0.48 | S01-S02 0.464 | 5.58 | 0.98 |
| 20260915-6_D1 | campplus_zh | 186 | 0.50 | 3.13 | 0.59 | S01-S02 0.580 | 9.02 | 0.95 |
| 20260915-6_R1 | eres2netv2_zh | 163 | 0.55 | 4.28 | 0.81 | S03-S05 0.837 | 4.28 | 0.99 |
| 20260915-6_R1 | campplus_zh | 163 | 0.49 | 3.60 | 0.73 | S03-S05 0.750 | 5.91 | 0.98 |

Spearman correlation with ORACLE EER over the 6 recordings:

| embedder | silhouette | between/within ratio | closest-centroid cos (sep set) |
|---|---|---|---|
| eres2netv2_zh | -0.94 | -0.89 | 0.54 |
| campplus_zh | -0.83 | -0.89 | 0.77 |

## Compact table (in-sample cpCER %)

| family | config | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1_mean | R1_mean |
|---|---|---|---|---|---|---|---|---|---|
| ref | noop(MOSS) | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 |
| ref | split+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 34.71 | 36.57 |
| merge-ungated | merge[t0.5] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| merge-ungated | merge[t0.7] | 31.68 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.25 | 36.89 |
| merge-gated-sil | mergeG[sil>=0.1,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| merge-gated-sil | mergeG[sil>=0.1,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| merge-gated-sil | mergeG[sil>=0.4,t0.5] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |

## Merge decisions (selected configs)

| config | recording | merged | closest | closest_cos | sil | ratio | cpCER |
|---|---|---|---|---|---|---|---|
| merge[t0.5] | 20260909-1_D1 | S04->S01 | S01-S04 | 0.67 | 0.36 | 2.45 | 33.71 |
| merge[t0.5] | 20260909-1_R1 | S04->S03 | S03-S04 | 0.72 | 0.37 | 2.16 | 32.60 |
| merge[t0.5] | 20260909-6_D1 | S02->S04 | S02-S04 | 0.82 | 0.09 | 0.55 | 89.84 |
| merge[t0.5] | 20260909-6_R1 | S03->S02 | S02-S03 | 0.86 | 0.08 | 0.53 | 63.11 |
| merge[t0.5] | 20260915-6_D1 | - | S01-S02 | 0.46 | 0.53 | 3.67 | 20.23 |
| merge[t0.5] | 20260915-6_R1 | S05->S03 | S03-S05 | 0.84 | 0.55 | 4.28 | 14.97 |
| merge[t0.7] | 20260909-1_D1 | - | S01-S04 | 0.67 | 0.36 | 2.45 | 31.68 |
| merge[t0.7] | 20260909-1_R1 | S04->S03 | S03-S04 | 0.72 | 0.37 | 2.16 | 32.60 |
| merge[t0.7] | 20260909-6_D1 | S02->S04 | S02-S04 | 0.82 | 0.09 | 0.55 | 89.84 |
| merge[t0.7] | 20260909-6_R1 | S03->S02 | S02-S03 | 0.86 | 0.08 | 0.53 | 63.11 |
| merge[t0.7] | 20260915-6_D1 | - | S01-S02 | 0.46 | 0.53 | 3.67 | 20.23 |
| merge[t0.7] | 20260915-6_R1 | S05->S03 | S03-S05 | 0.84 | 0.55 | 4.28 | 14.97 |
| mergeG[sil>=0.1,t0.5] | 20260909-1_D1 | S04->S01 | S01-S04 | 0.67 | 0.36 | 2.45 | 33.71 |
| mergeG[sil>=0.1,t0.5] | 20260909-1_R1 | S04->S03 | S03-S04 | 0.72 | 0.37 | 2.16 | 32.60 |
| mergeG[sil>=0.1,t0.5] | 20260909-6_D1 | - | S02-S04 | 0.82 | 0.09 | 0.55 | 64.25 |
| mergeG[sil>=0.1,t0.5] | 20260909-6_R1 | - | S02-S03 | 0.86 | 0.08 | 0.53 | 60.00 |
| mergeG[sil>=0.1,t0.5] | 20260915-6_D1 | - | S01-S02 | 0.46 | 0.53 | 3.67 | 20.23 |
| mergeG[sil>=0.1,t0.5] | 20260915-6_R1 | S05->S03 | S03-S05 | 0.84 | 0.55 | 4.28 | 14.97 |
| mergeG[sil>=0.1,t0.7] | 20260909-1_D1 | - | S01-S04 | 0.67 | 0.36 | 2.45 | 31.68 |
| mergeG[sil>=0.1,t0.7] | 20260909-1_R1 | S04->S03 | S03-S04 | 0.72 | 0.37 | 2.16 | 32.60 |
| mergeG[sil>=0.1,t0.7] | 20260909-6_D1 | - | S02-S04 | 0.82 | 0.09 | 0.55 | 64.25 |
| mergeG[sil>=0.1,t0.7] | 20260909-6_R1 | - | S02-S03 | 0.86 | 0.08 | 0.53 | 60.00 |
| mergeG[sil>=0.1,t0.7] | 20260915-6_D1 | - | S01-S02 | 0.46 | 0.53 | 3.67 | 20.23 |
| mergeG[sil>=0.1,t0.7] | 20260915-6_R1 | S05->S03 | S03-S05 | 0.84 | 0.55 | 4.28 | 14.97 |
| mergeG[sil>=0.4,t0.5] | 20260909-1_D1 | - | S01-S04 | 0.67 | 0.36 | 2.45 | 31.68 |
| mergeG[sil>=0.4,t0.5] | 20260909-1_R1 | - | S03-S04 | 0.72 | 0.37 | 2.16 | 32.57 |
| mergeG[sil>=0.4,t0.5] | 20260909-6_D1 | - | S02-S04 | 0.82 | 0.09 | 0.55 | 64.25 |
| mergeG[sil>=0.4,t0.5] | 20260909-6_R1 | - | S02-S03 | 0.86 | 0.08 | 0.53 | 60.00 |
| mergeG[sil>=0.4,t0.5] | 20260915-6_D1 | - | S01-S02 | 0.46 | 0.53 | 3.67 | 20.23 |
| mergeG[sil>=0.4,t0.5] | 20260915-6_R1 | S05->S03 | S03-S05 | 0.84 | 0.55 | 4.28 | 14.97 |

## LOSO CV

| family | n_configs | LOSO_D1 | LOSO_R1 | LOSO_perdev_D1 | LOSO_perdev_R1 | insample_best | insample_best_D1 | insample_best_R1 | selected(shared) | LOSO_consTB_D1 | LOSO_consTB_R1 | selected(consTB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| merge-gated (sil) + no-op | 19 | 39.40 | 37.84 | 38.72 | 37.84 | mergeG[sil>=0.4,t0.5] | 38.72 | 35.85 | 20260909-1:mergeG[sil>=0.1,t0.5]; 20260909-6:mergeG[sil>=0.4,t0.5]; 20260915-6:noop(MOSS) | 38.72 | 37.83 | 20260909-1:mergeG[sil>=0.5,t0.5]; 20260909-6:mergeG[sil>=0.5,t0.5]; 20260915-6:noop(MOSS) |
| merge-gated (ratio) + no-op | 19 | 39.40 | 37.84 | 38.72 | 37.84 | mergeG[ratio>=2.5,t0.5] | 38.72 | 35.85 | 20260909-1:mergeG[ratio>=1.0,t0.5]; 20260909-6:mergeG[ratio>=2.5,t0.5]; 20260915-6:noop(MOSS) | 38.72 | 37.83 | 20260909-1:mergeG[ratio>=3.0,t0.5]; 20260909-6:mergeG[ratio>=3.0,t0.5]; 20260915-6:noop(MOSS) |
| merge-gated (sil|ratio) + no-op | 37 | 39.40 | 37.84 | 38.72 | 37.84 | mergeG[sil>=0.4,t0.5] | 38.72 | 35.85 | 20260909-1:mergeG[sil>=0.1,t0.5]; 20260909-6:mergeG[sil>=0.4,t0.5]; 20260915-6:noop(MOSS) | 38.72 | 37.83 | 20260909-1:mergeG[ratio>=3.0,t0.5]; 20260909-6:mergeG[ratio>=3.0,t0.5]; 20260915-6:noop(MOSS) |
| hybrid (sil) incl. no-merge | 94 | 38.63 | 35.49 | 38.55 | 35.45 | split+mergeG[sil>=0.1,t0.7]+centroid-m0.025 | 34.26 | 34.54 | 20260909-1:split+mergeG[sil>=0.1,t0.5]+centroid-m0; 20260909-6:split+mergeG[sil>=0.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 34.79 | 34.61 | 20260909-1:split+mergeG[sil>=0.5,t0.5]+centroid-m0; 20260909-6:split+mergeG[sil>=0.3,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[sil>=0.3,t0.7]+centroid-m0 |
| hybrid (ratio) incl. no-merge | 94 | 38.63 | 35.49 | 38.55 | 35.45 | split+mergeG[ratio>=1.0,t0.7]+centroid-m0.025 | 34.26 | 34.54 | 20260909-1:split+mergeG[ratio>=1.0,t0.5]+centroid-m0; 20260909-6:split+mergeG[ratio>=0.5,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[ratio>=1.0,t0.7]+centroid-m0 | 34.79 | 34.61 | 20260909-1:split+mergeG[ratio>=3.0,t0.5]+centroid-m0; 20260909-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0 |
| hybrid (sil|ratio) incl. no-merge | 184 | 38.63 | 35.49 | 38.55 | 35.45 | split+mergeG[sil>=0.1,t0.7]+centroid-m0.025 | 34.26 | 34.54 | 20260909-1:split+mergeG[sil>=0.1,t0.5]+centroid-m0; 20260909-6:split+mergeG[sil>=0.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 34.79 | 34.61 | 20260909-1:split+mergeG[ratio>=3.0,t0.5]+centroid-m0; 20260909-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0 |
| split+centroid only (no merge), m grid | 4 | 35.30 | 37.03 | 34.34 | 37.03 | split+centroid-m0 | 34.19 | 36.71 | 20260909-1:split+centroid-m0; 20260909-6:split+centroid-m0.1; 20260915-6:split+centroid-m0 | 35.30 | 37.03 | 20260909-1:split+centroid-m0; 20260909-6:split+centroid-m0.1; 20260915-6:split+centroid-m0 |
| ALL T2 (+no-op MOSS) | 225 | 38.63 | 35.49 | 36.00 | 35.45 | split+mergeG[sil>=0.1,t0.7]+centroid-m0.025 | 34.26 | 34.54 | 20260909-1:split+mergeG[sil>=0.1,t0.5]+centroid-m0; 20260909-6:split+mergeG[sil>=0.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 34.79 | 34.61 | 20260909-1:split+mergeG[ratio>=3.0,t0.5]+centroid-m0; 20260909-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0.05; 20260915-6:split+mergeG[ratio>=2.0,t0.7]+centroid-m0 |

Reference: MOSS D1 38.72 / R1 37.83; current best in-sample (m=0.05) D1 34.71 / R1 36.57.

## Judgement

* The unsupervised scores track embedding quality closely. Silhouette (ERes2NetV2) is 0.075–0.088 on 20260909-6 and 0.36–0.55 on the other 4 recordings. Its Spearman correlation with ORACLE EER is -0.94 (ERes2NetV2) and -0.83 (CAM++); the between/within ratio gives -0.89 for both embedders. The closest-centroid cosine is a poor indicator (+0.54).
* As a safety gate it works: any s in [0.1, 0.35] (silhouette) or [1.0, 2.0] (ratio) blocks the catastrophic 20260909-6 merges (89.8 / 63.1 ungated).
* The merge itself helps only on 20260915-6_R1 (5→4 speakers, 20.92 → 14.97). It hurts 20260909-1_D1 whenever t <= 0.6 (closest cosine 0.67: 31.68 → 33.71) and is neutral elsewhere. Merge-gated alone has LOSO D1 39.40 / R1 37.84, i.e. no gain over MOSS (38.72 / 37.83).
* Hybrid (split → gated merge → centroid): in-sample best D1 34.26 / R1 34.54. LOSO with grid-order tie-breaking gives D1 38.63 / R1 35.49. With 20260909-6 held out, the training sessions cannot tell s=0 from s>0, s=0 is picked, and the merge collapses 20260909-6 (62.1 / 58.8). With the POST-HOC conservative tie-break, LOSO is D1 34.79 / R1 34.61, i.e. the R1 gain on 20260915-6_R1 survives held-out selection. Even so, both the merge threshold and the separability threshold are effectively identified by one or two recordings. Treat this as a plausible mechanism (gate merges by separability), not an established improvement. The pre-registered (grid-order) LOSO shows no D1 gain.

## Full metrics of written systems (LOSO composites, consTB composites, in-sample bests)

### D1 — full metrics, MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__insample-all | MEAN | 34.26 | 15.47 | 5.94 | 12.85 | 24.46 | 4.00 | 4.33 | 37.84 | 26.90 | -4.46 |
| moss-reattr-mergeg__insample-hybrid-any | MEAN | 34.26 | 15.47 | 5.94 | 12.85 | 24.46 | 4.00 | 4.33 | 37.84 | 26.90 | -4.46 |
| moss-reattr-mergeg__insample-hybrid-ratio | MEAN | 34.26 | 15.47 | 5.94 | 12.85 | 24.46 | 4.00 | 4.33 | 37.84 | 26.90 | -4.46 |
| moss-reattr-mergeg__insample-hybrid-sil | MEAN | 34.26 | 15.47 | 5.94 | 12.85 | 24.46 | 4.00 | 4.33 | 37.84 | 26.90 | -4.46 |
| moss-reattr-mergeg__insample-merge-any | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__insample-merge-ratio | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__insample-merge-sil | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__insample-nomerge | MEAN | 34.19 | 15.51 | 5.89 | 12.80 | 24.56 | 4.00 | 4.33 | 37.84 | 26.90 | -4.53 |
| moss-reattr-mergeg__loso-all | MEAN | 38.63 | 14.25 | 8.74 | 15.64 | 26.27 | 3.33 | 4.33 | 37.84 | 26.90 | -0.09 |
| moss-reattr-mergeg__loso-consTB-all | MEAN | 34.79 | 15.45 | 6.22 | 13.12 | 24.72 | 4.00 | 4.33 | 37.84 | 26.90 | -3.93 |
| moss-reattr-mergeg__loso-consTB-hybrid-any | MEAN | 34.79 | 15.45 | 6.22 | 13.12 | 24.72 | 4.00 | 4.33 | 37.84 | 26.90 | -3.93 |
| moss-reattr-mergeg__loso-consTB-hybrid-ratio | MEAN | 34.79 | 15.45 | 6.22 | 13.12 | 24.72 | 4.00 | 4.33 | 37.84 | 26.90 | -3.93 |
| moss-reattr-mergeg__loso-consTB-hybrid-sil | MEAN | 34.79 | 15.45 | 6.22 | 13.12 | 24.72 | 4.00 | 4.33 | 37.84 | 26.90 | -3.93 |
| moss-reattr-mergeg__loso-consTB-merge-any | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__loso-consTB-merge-ratio | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__loso-consTB-merge-sil | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-mergeg__loso-consTB-nomerge | MEAN | 35.30 | 15.85 | 6.27 | 13.18 | 25.17 | 4.00 | 4.33 | 37.84 | 26.90 | -3.42 |
| moss-reattr-mergeg__loso-hybrid-any | MEAN | 38.63 | 14.25 | 8.74 | 15.64 | 26.27 | 3.33 | 4.33 | 37.84 | 26.90 | -0.09 |
| moss-reattr-mergeg__loso-hybrid-ratio | MEAN | 38.63 | 14.25 | 8.74 | 15.64 | 26.27 | 3.33 | 4.33 | 37.84 | 26.90 | -0.09 |
| moss-reattr-mergeg__loso-hybrid-sil | MEAN | 38.63 | 14.25 | 8.74 | 15.64 | 26.27 | 3.33 | 4.33 | 37.84 | 26.90 | -0.09 |
| moss-reattr-mergeg__loso-merge-any | MEAN | 39.40 | 15.91 | 8.29 | 15.20 | 27.13 | 3.67 | 4.33 | 37.84 | 26.90 | 0.68 |
| moss-reattr-mergeg__loso-merge-ratio | MEAN | 39.40 | 15.91 | 8.29 | 15.20 | 27.13 | 3.67 | 4.33 | 37.84 | 26.90 | 0.68 |
| moss-reattr-mergeg__loso-merge-sil | MEAN | 39.40 | 15.91 | 8.29 | 15.20 | 27.13 | 3.67 | 4.33 | 37.84 | 26.90 | 0.68 |
| moss-reattr-mergeg__loso-nomerge | MEAN | 35.30 | 15.85 | 6.27 | 13.18 | 25.17 | 4.00 | 4.33 | 37.84 | 26.90 | -3.42 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 |

### R1 — full metrics, MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-reattr-mergeg__insample-all | MEAN | 34.54 | 14.89 | 6.36 | 13.29 | 26.78 | 3.67 | 4.33 | 35.66 | 26.43 | -3.29 |
| moss-reattr-mergeg__insample-hybrid-any | MEAN | 34.54 | 14.89 | 6.36 | 13.29 | 26.78 | 3.67 | 4.33 | 35.66 | 26.43 | -3.29 |
| moss-reattr-mergeg__insample-hybrid-ratio | MEAN | 34.54 | 14.89 | 6.36 | 13.29 | 26.78 | 3.67 | 4.33 | 35.66 | 26.43 | -3.29 |
| moss-reattr-mergeg__insample-hybrid-sil | MEAN | 34.54 | 14.89 | 6.36 | 13.29 | 26.78 | 3.67 | 4.33 | 35.66 | 26.43 | -3.29 |
| moss-reattr-mergeg__insample-merge-any | MEAN | 35.85 | 15.61 | 6.65 | 13.58 | 27.66 | 4.00 | 4.33 | 35.66 | 26.43 | -1.98 |
| moss-reattr-mergeg__insample-merge-ratio | MEAN | 35.85 | 15.61 | 6.65 | 13.58 | 27.66 | 4.00 | 4.33 | 35.66 | 26.43 | -1.98 |
| moss-reattr-mergeg__insample-merge-sil | MEAN | 35.85 | 15.61 | 6.65 | 13.58 | 27.66 | 4.00 | 4.33 | 35.66 | 26.43 | -1.98 |
| moss-reattr-mergeg__insample-nomerge | MEAN | 36.71 | 16.02 | 6.88 | 13.81 | 28.55 | 4.33 | 4.33 | 35.66 | 26.43 | -1.12 |
| moss-reattr-mergeg__loso-all | MEAN | 35.49 | 12.88 | 7.84 | 14.76 | 26.29 | 3.33 | 4.33 | 35.66 | 26.43 | -2.35 |
| moss-reattr-mergeg__loso-consTB-all | MEAN | 34.61 | 15.07 | 6.31 | 13.24 | 27.14 | 4.00 | 4.33 | 35.66 | 26.43 | -3.22 |
| moss-reattr-mergeg__loso-consTB-hybrid-any | MEAN | 34.61 | 15.07 | 6.31 | 13.24 | 27.14 | 4.00 | 4.33 | 35.66 | 26.43 | -3.22 |
| moss-reattr-mergeg__loso-consTB-hybrid-ratio | MEAN | 34.61 | 15.07 | 6.31 | 13.24 | 27.14 | 4.00 | 4.33 | 35.66 | 26.43 | -3.22 |
| moss-reattr-mergeg__loso-consTB-hybrid-sil | MEAN | 34.61 | 15.07 | 6.31 | 13.24 | 27.14 | 4.00 | 4.33 | 35.66 | 26.43 | -3.22 |
| moss-reattr-mergeg__loso-consTB-merge-any | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-reattr-mergeg__loso-consTB-merge-ratio | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-reattr-mergeg__loso-consTB-merge-sil | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-reattr-mergeg__loso-consTB-nomerge | MEAN | 37.03 | 15.59 | 7.26 | 14.19 | 28.67 | 4.33 | 4.33 | 35.66 | 26.43 | -0.80 |
| moss-reattr-mergeg__loso-hybrid-any | MEAN | 35.49 | 12.88 | 7.84 | 14.76 | 26.29 | 3.33 | 4.33 | 35.66 | 26.43 | -2.35 |
| moss-reattr-mergeg__loso-hybrid-ratio | MEAN | 35.49 | 12.88 | 7.84 | 14.76 | 26.29 | 3.33 | 4.33 | 35.66 | 26.43 | -2.35 |
| moss-reattr-mergeg__loso-hybrid-sil | MEAN | 35.49 | 12.88 | 7.84 | 14.76 | 26.29 | 3.33 | 4.33 | 35.66 | 26.43 | -2.35 |
| moss-reattr-mergeg__loso-merge-any | MEAN | 37.84 | 16.60 | 7.15 | 14.08 | 28.87 | 4.00 | 4.33 | 35.66 | 26.43 | 0.01 |
| moss-reattr-mergeg__loso-merge-ratio | MEAN | 37.84 | 16.60 | 7.15 | 14.08 | 28.87 | 4.00 | 4.33 | 35.66 | 26.43 | 0.01 |
| moss-reattr-mergeg__loso-merge-sil | MEAN | 37.84 | 16.60 | 7.15 | 14.08 | 28.87 | 4.00 | 4.33 | 35.66 | 26.43 | 0.01 |
| moss-reattr-mergeg__loso-nomerge | MEAN | 37.03 | 15.59 | 7.26 | 14.19 | 28.67 | 4.33 | 4.33 | 35.66 | 26.43 | -0.80 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 36.57 | 16.00 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 | 35.66 | 26.43 | -1.26 |

## Full grid (in-sample)

| family | config | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1_mean | R1_mean |
|---|---|---|---|---|---|---|---|---|---|
| ref | noop(MOSS) | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 |
| ref | split+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 34.71 | 36.57 |
| merge-ungated | merge[t0.5] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| merge-ungated | merge[t0.6] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| merge-ungated | merge[t0.7] | 31.68 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.25 | 36.89 |
| merge-gated-sil | mergeG[sil>=0.0,t0.5] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.5]+centroid-m0 | 33.51 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 38.51 | 35.18 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 38.52 | 35.21 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 38.61 | 35.45 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 38.89 | 35.68 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 39.09 | 35.73 |
| merge-gated-sil | mergeG[sil>=0.0,t0.6] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.6]+centroid-m0 | 33.51 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 38.51 | 35.18 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 38.52 | 35.21 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 38.61 | 35.45 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 38.89 | 35.68 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 39.09 | 35.73 |
| merge-gated-sil | mergeG[sil>=0.0,t0.7] | 31.68 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.25 | 36.89 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.7]+centroid-m0 | 29.89 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 37.30 | 35.18 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 37.26 | 35.21 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 37.35 | 35.45 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 37.65 | 35.68 |
| hybrid-sil | split+mergeG[sil>=0.0,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 37.85 | 35.73 |
| merge-gated-sil | mergeG[sil>=0.1,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.1,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.1,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.1,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.2,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.2,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.2,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.2,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.3,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.3,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.3,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-sil | split+mergeG[sil>=0.3,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-sil | mergeG[sil>=0.4,t0.5] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.5]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-sil | mergeG[sil>=0.4,t0.6] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.6]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.6]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.6]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.6]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.6]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-sil | mergeG[sil>=0.4,t0.7] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.7]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.7]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.7]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.7]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.4,t0.7]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-sil | mergeG[sil>=0.5,t0.5] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.5]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.5]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.5]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.5]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.5]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-sil | mergeG[sil>=0.5,t0.6] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.6]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.6]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.6]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.6]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.6]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-sil | mergeG[sil>=0.5,t0.7] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.7]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.7]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.7]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.7]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-sil | split+mergeG[sil>=0.5,t0.7]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=0.5,t0.5] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.5]+centroid-m0 | 33.51 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 38.51 | 35.18 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 38.52 | 35.21 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 38.61 | 35.45 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 38.89 | 35.68 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 39.09 | 35.73 |
| merge-gated-ratio | mergeG[ratio>=0.5,t0.6] | 33.71 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.93 | 36.89 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.6]+centroid-m0 | 33.51 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 38.51 | 35.18 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 38.52 | 35.21 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 38.61 | 35.45 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 38.89 | 35.68 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 39.09 | 35.73 |
| merge-gated-ratio | mergeG[ratio>=0.5,t0.7] | 31.68 | 32.60 | 89.84 | 63.11 | 20.23 | 14.97 | 47.25 | 36.89 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.7]+centroid-m0 | 29.89 | 32.61 | 61.69 | 57.89 | 20.33 | 15.04 | 37.30 | 35.18 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 61.81 | 58.03 | 20.23 | 14.97 | 37.26 | 35.21 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 62.06 | 58.80 | 20.23 | 14.97 | 37.35 | 35.45 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 62.92 | 59.50 | 20.23 | 14.97 | 37.65 | 35.68 |
| hybrid-ratio | split+mergeG[ratio>=0.5,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 63.52 | 59.64 | 20.23 | 14.97 | 37.85 | 35.73 |
| merge-gated-ratio | mergeG[ratio>=1.0,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=1.0,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=1.0,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.0,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=1.5,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=1.5,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=1.5,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=1.5,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=2.0,t0.5] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.5]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.5]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.5]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.5]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.5]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=2.0,t0.6] | 33.71 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 39.40 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.6]+centroid-m0 | 33.51 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 35.40 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.6]+centroid-m0.025 | 33.53 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 35.52 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.6]+centroid-m0.05 | 33.53 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 35.97 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.6]+centroid-m0.075 | 33.53 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 36.18 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.6]+centroid-m0.1 | 33.53 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 36.48 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=2.0,t0.7] | 31.68 | 32.60 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.86 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0 | 29.89 | 32.61 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0.025 | 29.74 | 32.63 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.54 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0.05 | 29.74 | 32.57 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.50 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0.075 | 29.80 | 32.57 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.77 |
| hybrid-ratio | split+mergeG[ratio>=2.0,t0.7]+centroid-m0.1 | 29.80 | 32.57 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.90 |
| merge-gated-ratio | mergeG[ratio>=2.5,t0.5] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.5]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.5]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.5]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.5]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.5]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=2.5,t0.6] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.6]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.6]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.6]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.6]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.6]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=2.5,t0.7] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.7]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.7]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.7]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.7]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=2.5,t0.7]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=3.0,t0.5] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.5]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.5]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.5]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.5]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.5]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=3.0,t0.6] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.6]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.6]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.6]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.6]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.6]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| merge-gated-ratio | mergeG[ratio>=3.0,t0.7] | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 14.97 | 38.72 | 35.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.7]+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 15.04 | 34.19 | 34.69 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.7]+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 14.97 | 34.26 | 34.61 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.7]+centroid-m0.05 | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 14.97 | 34.71 | 34.57 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.7]+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 14.97 | 34.94 | 34.85 |
| hybrid-ratio | split+mergeG[ratio>=3.0,t0.7]+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 14.97 | 35.24 | 34.97 |
| hybrid-nomerge | split+centroid-m0 | 29.89 | 32.84 | 52.36 | 56.18 | 20.33 | 21.11 | 34.19 | 36.71 |
| hybrid-nomerge | split+centroid-m0.025 | 29.74 | 32.82 | 52.80 | 56.03 | 20.23 | 21.11 | 34.26 | 36.65 |
| hybrid-nomerge | split+centroid-m0.075 | 29.80 | 32.80 | 54.79 | 56.78 | 20.23 | 20.96 | 34.94 | 36.84 |
| hybrid-nomerge | split+centroid-m0.1 | 29.80 | 32.80 | 55.69 | 57.16 | 20.23 | 20.92 | 35.24 | 36.96 |

## LOSO selections

| family | heldout | selected | cpCER_D1 | cpCER_R1 |
|---|---|---|---|---|
| merge-gated (sil) + no-op | 20260909-1 | mergeG[sil>=0.1,t0.5] | 33.71 | 32.60 |
| merge-gated (sil) + no-op | 20260909-6 | mergeG[sil>=0.4,t0.5] | 64.25 | 60.00 |
| merge-gated (sil) + no-op | 20260915-6 | noop(MOSS) | 20.23 | 20.92 |
| merge-gated (ratio) + no-op | 20260909-1 | mergeG[ratio>=1.0,t0.5] | 33.71 | 32.60 |
| merge-gated (ratio) + no-op | 20260909-6 | mergeG[ratio>=2.5,t0.5] | 64.25 | 60.00 |
| merge-gated (ratio) + no-op | 20260915-6 | noop(MOSS) | 20.23 | 20.92 |
| merge-gated (sil|ratio) + no-op | 20260909-1 | mergeG[sil>=0.1,t0.5] | 33.71 | 32.60 |
| merge-gated (sil|ratio) + no-op | 20260909-6 | mergeG[sil>=0.4,t0.5] | 64.25 | 60.00 |
| merge-gated (sil|ratio) + no-op | 20260915-6 | noop(MOSS) | 20.23 | 20.92 |
| hybrid (sil) incl. no-merge | 20260909-1 | split+mergeG[sil>=0.1,t0.5]+centroid-m0 | 33.51 | 32.61 |
| hybrid (sil) incl. no-merge | 20260909-6 | split+mergeG[sil>=0.0,t0.7]+centroid-m0.05 | 62.06 | 58.80 |
| hybrid (sil) incl. no-merge | 20260915-6 | split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 20.33 | 15.04 |
| hybrid (ratio) incl. no-merge | 20260909-1 | split+mergeG[ratio>=1.0,t0.5]+centroid-m0 | 33.51 | 32.61 |
| hybrid (ratio) incl. no-merge | 20260909-6 | split+mergeG[ratio>=0.5,t0.7]+centroid-m0.05 | 62.06 | 58.80 |
| hybrid (ratio) incl. no-merge | 20260915-6 | split+mergeG[ratio>=1.0,t0.7]+centroid-m0 | 20.33 | 15.04 |
| hybrid (sil|ratio) incl. no-merge | 20260909-1 | split+mergeG[sil>=0.1,t0.5]+centroid-m0 | 33.51 | 32.61 |
| hybrid (sil|ratio) incl. no-merge | 20260909-6 | split+mergeG[sil>=0.0,t0.7]+centroid-m0.05 | 62.06 | 58.80 |
| hybrid (sil|ratio) incl. no-merge | 20260915-6 | split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 20.33 | 15.04 |
| split+centroid only (no merge), m grid | 20260909-1 | split+centroid-m0 | 29.89 | 32.84 |
| split+centroid only (no merge), m grid | 20260909-6 | split+centroid-m0.1 | 55.69 | 57.16 |
| split+centroid only (no merge), m grid | 20260915-6 | split+centroid-m0 | 20.33 | 21.11 |
| ALL T2 (+no-op MOSS) | 20260909-1 | split+mergeG[sil>=0.1,t0.5]+centroid-m0 | 33.51 | 32.61 |
| ALL T2 (+no-op MOSS) | 20260909-6 | split+mergeG[sil>=0.0,t0.7]+centroid-m0.05 | 62.06 | 58.80 |
| ALL T2 (+no-op MOSS) | 20260915-6 | split+mergeG[sil>=0.1,t0.7]+centroid-m0 | 20.33 | 15.04 |

