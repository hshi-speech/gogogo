# Phase 2 round 1b T3 — confidence-gated deletion / replacement on MOSS segments

Code: `mtasr/ensemble/confgate.py`. Confidence = `hyps/moss__greedy_conf` segment confidence (exp(mean token log-prob); text identical to MOSS on all recordings: {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}). Cascade texts = hyps/moss-seg__{paraformer,sensevoice,whisper_large_v3} (aligned by index/start/end). Similarity = 1 - normalised char Levenshtein on normalised characters.

* `*-confdel__c{c}-a{a}`: delete a segment if conf < c AND (Whisper text empty OR max similarity of MOSS text to the 3 cascade texts < a).
* `*-confrep__c{c}`: if conf < c and two cascade texts (both non-empty) agree (> 0.8) and both disagree with MOSS (< 0.6), replace the text with the pair's medoid (same rule as moss-seg__agree_replace). `__ungated` = no confidence condition (reference only).
* `moss-reattr-*`: the same rules applied to `moss-reattr__split+centroid-m0.05-nonovlonly` (same segments, relabelled speakers).

LOSO protocol: parameters shared across D1 and R1 (task rule). For each held-out session the config with the lowest mean cpCER over the 4 training recordings (2 other sessions x 2 devices) is chosen (ties -> first in grid order) and applied to both devices of the held-out session. `LOSO_perdev_*` = the older per-device selection (for comparison with results/phase2/reattribute/loso_cv.csv).

## (a) ORACLE calibration (reference-aware)

Per MOSS segment: target = reference chars of the cp-mapped reference speaker inside the segment span (chars spread uniformly over their utterance, as in seg_fusion.oracle_best_of); seg_err = edits / max(len(target), 1). pure_ins(mapped spk) = target empty; pure_ins(any spk) = no reference chars of any speaker in the span. AUC(-conf) = AUC of low confidence for detecting the event (0.5 = chance, < 0.5 = the event has higher confidence). AUC(-max_sim) = the same for low cascade agreement.

| recording | n_seg | mean_conf | rate CER>0.5 | AUC(-conf) CER>0.5 | AUC(-max_sim) CER>0.5 | rate pure_ins(mapped spk) | AUC(-conf) pure_ins(mapped spk) | AUC(-max_sim) pure_ins(mapped spk) | rate pure_ins(any spk) | AUC(-conf) pure_ins(any spk) | AUC(-max_sim) pure_ins(any spk) | spearman(conf,dur) | pearson(conf,dur) | spearman(conf,seg_err) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 3556 | 0.89 | 0.53 | 0.60 | 0.69 | 0.24 | 0.48 | 0.60 | 0.02 | 0.33 | 0.44 | -0.09 | 0.15 | -0.22 |
| 20260909-1_D1 | 476 | 0.90 | 0.32 | 0.59 | 0.71 | 0.08 | 0.28 | 0.61 | 0.01 | 0.15 | 0.12 | -0.18 | 0.04 | -0.29 |
| 20260909-1_R1 | 504 | 0.91 | 0.29 | 0.61 | 0.69 | 0.08 | 0.35 | 0.59 | 0.01 | 0.26 | 0.66 | -0.13 | 0.07 | -0.32 |
| 20260909-6_D1 | 938 | 0.87 | 0.68 | 0.61 | 0.65 | 0.38 | 0.51 | 0.58 | 0.03 | 0.32 | 0.48 | -0.11 | 0.09 | -0.17 |
| 20260909-6_R1 | 927 | 0.89 | 0.66 | 0.57 | 0.68 | 0.35 | 0.49 | 0.62 | 0.02 | 0.39 | 0.43 | -0.15 | 0.09 | -0.13 |
| 20260915-6_D1 | 359 | 0.89 | 0.44 | 0.68 | 0.76 | 0.07 | 0.49 | 0.69 | 0.00 | - | - | -0.08 | 0.23 | -0.40 |
| 20260915-6_R1 | 352 | 0.91 | 0.53 | 0.67 | 0.76 | 0.17 | 0.49 | 0.61 | 0.00 | - | - | -0.02 | 0.30 | -0.37 |

Confidence bins (ORACLE, all recordings):

| conf_bin | n | mean_dur | hyp_chars | edits | target_chars | frac_CERgt05 | frac_pure_ins |
|---|---|---|---|---|---|---|---|
| (0.0, 0.5] | 50 | 0.85 | 101 | 105 | 61 | 0.98 | 0.54 |
| (0.5, 0.6] | 78 | 1.05 | 278 | 253 | 206 | 0.88 | 0.31 |
| (0.6, 0.7] | 178 | 1.24 | 864 | 691 | 550 | 0.82 | 0.31 |
| (0.7, 0.8] | 363 | 1.81 | 2844 | 1897 | 2119 | 0.76 | 0.28 |
| (0.8, 0.9] | 753 | 2.60 | 9179 | 4228 | 7585 | 0.55 | 0.20 |
| (0.9, 0.95] | 664 | 4.08 | 13713 | 3810 | 12423 | 0.36 | 0.16 |
| (0.95, 1.0] | 1470 | 2.62 | 18325 | 4655 | 15951 | 0.47 | 0.26 |

## (b)/(c) Grid (in-sample cpCER %, n = segments deleted / replaced)

| family | config | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1_mean | R1_mean | n_changed_total | n_20260909-1_D1 | n_20260909-1_R1 | n_20260909-6_D1 | n_20260909-6_R1 | n_20260915-6_D1 | n_20260915-6_R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-ref | moss__noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-confdel | moss-confdel__c0.5-a0.2 | 31.70 | 32.57 | 64.06 | 59.88 | 20.24 | 20.89 | 38.67 | 37.78 | 45.00 | 2.00 | 0.00 | 8.00 | 25.00 | 5.00 | 5.00 |
| moss-confdel | moss-confdel__c0.5-a0.3 | 31.70 | 32.57 | 64.06 | 59.88 | 20.24 | 20.89 | 38.67 | 37.78 | 46.00 | 2.00 | 0.00 | 8.00 | 26.00 | 5.00 | 5.00 |
| moss-confdel | moss-confdel__c0.5-a0.4 | 31.70 | 32.57 | 64.03 | 59.88 | 20.24 | 20.89 | 38.66 | 37.78 | 47.00 | 2.00 | 0.00 | 9.00 | 26.00 | 5.00 | 5.00 |
| moss-confdel | moss-confdel__c0.6-a0.2 | 31.63 | 32.53 | 63.72 | 59.95 | 20.34 | 21.00 | 38.56 | 37.83 | 105.00 | 9.00 | 4.00 | 27.00 | 39.00 | 14.00 | 12.00 |
| moss-confdel | moss-confdel__c0.6-a0.3 | 31.63 | 32.53 | 63.68 | 59.92 | 20.34 | 21.00 | 38.55 | 37.82 | 110.00 | 9.00 | 4.00 | 29.00 | 42.00 | 14.00 | 12.00 |
| moss-confdel | moss-confdel__c0.6-a0.4 | 31.63 | 32.53 | 63.64 | 59.85 | 20.34 | 21.00 | 38.54 | 37.80 | 113.00 | 9.00 | 4.00 | 31.00 | 43.00 | 14.00 | 12.00 |
| moss-confdel | moss-confdel__c0.7-a0.2 | 31.78 | 32.59 | 62.25 | 59.61 | 20.90 | 21.21 | 38.31 | 37.80 | 232.00 | 17.00 | 11.00 | 80.00 | 70.00 | 27.00 | 27.00 |
| moss-confdel | moss-confdel__c0.7-a0.3 | 31.78 | 32.61 | 62.35 | 59.65 | 20.95 | 21.22 | 38.36 | 37.83 | 246.00 | 17.00 | 12.00 | 85.00 | 75.00 | 29.00 | 28.00 |
| moss-confdel | moss-confdel__c0.7-a0.4 | 31.56 | 32.57 | 62.32 | 59.51 | 21.01 | 21.22 | 38.30 | 37.77 | 258.00 | 19.00 | 13.00 | 91.00 | 77.00 | 30.00 | 28.00 |
| moss-confrep | moss-confrep__c0.5 | 31.68 | 32.57 | 64.25 | 60.03 | 20.23 | 20.92 | 38.72 | 37.84 | 5.00 | 0.00 | 0.00 | 1.00 | 4.00 | 0.00 | 0.00 |
| moss-confrep | moss-confrep__c0.6 | 31.66 | 32.61 | 64.21 | 60.11 | 20.24 | 20.94 | 38.70 | 37.89 | 19.00 | 2.00 | 1.00 | 3.00 | 10.00 | 1.00 | 2.00 |
| moss-confrep | moss-confrep__c0.7 | 31.66 | 32.63 | 64.32 | 60.14 | 20.25 | 20.95 | 38.74 | 37.91 | 39.00 | 2.00 | 3.00 | 13.00 | 14.00 | 2.00 | 5.00 |
| moss-confrep | moss-confrep__ungated | 32.01 | 33.10 | 65.08 | 61.90 | 20.39 | 21.65 | 39.16 | 38.88 | 298.00 | 21.00 | 25.00 | 85.00 | 94.00 | 21.00 | 52.00 |
| moss-reattr-ref | moss-reattr__noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 34.71 | 36.57 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.5-a0.2 | 29.76 | 32.80 | 54.07 | 55.85 | 20.24 | 20.93 | 34.69 | 36.53 | 45.00 | 2.00 | 0.00 | 8.00 | 25.00 | 5.00 | 5.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.5-a0.3 | 29.76 | 32.80 | 54.07 | 55.84 | 20.24 | 20.93 | 34.69 | 36.52 | 46.00 | 2.00 | 0.00 | 8.00 | 26.00 | 5.00 | 5.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.5-a0.4 | 29.76 | 32.80 | 54.04 | 55.84 | 20.24 | 20.93 | 34.68 | 36.52 | 47.00 | 2.00 | 0.00 | 9.00 | 26.00 | 5.00 | 5.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.6-a0.2 | 29.84 | 32.76 | 53.86 | 55.90 | 20.34 | 21.05 | 34.68 | 36.57 | 105.00 | 9.00 | 4.00 | 27.00 | 39.00 | 14.00 | 12.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.6-a0.3 | 29.84 | 32.76 | 53.82 | 55.89 | 20.34 | 21.05 | 34.66 | 36.56 | 110.00 | 9.00 | 4.00 | 29.00 | 42.00 | 14.00 | 12.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.6-a0.4 | 29.84 | 32.76 | 53.78 | 55.82 | 20.34 | 21.05 | 34.65 | 36.54 | 113.00 | 9.00 | 4.00 | 31.00 | 43.00 | 14.00 | 12.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.7-a0.2 | 29.98 | 32.81 | 53.59 | 55.84 | 20.90 | 21.24 | 34.82 | 36.63 | 232.00 | 17.00 | 11.00 | 80.00 | 70.00 | 27.00 | 27.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.7-a0.3 | 29.98 | 32.84 | 53.71 | 55.86 | 20.95 | 21.22 | 34.88 | 36.64 | 246.00 | 17.00 | 12.00 | 85.00 | 75.00 | 29.00 | 28.00 |
| moss-reattr-confdel | moss-reattr-confdel__c0.7-a0.4 | 30.02 | 32.80 | 53.67 | 55.73 | 21.01 | 21.22 | 34.90 | 36.58 | 258.00 | 19.00 | 13.00 | 91.00 | 77.00 | 30.00 | 28.00 |
| moss-reattr-confrep | moss-reattr-confrep__c0.5 | 29.74 | 32.80 | 54.15 | 55.99 | 20.23 | 20.96 | 34.71 | 36.58 | 5.00 | 0.00 | 0.00 | 1.00 | 4.00 | 0.00 | 0.00 |
| moss-reattr-confrep | moss-reattr-confrep__c0.6 | 29.70 | 32.84 | 54.12 | 56.05 | 20.24 | 20.98 | 34.69 | 36.62 | 19.00 | 2.00 | 1.00 | 3.00 | 10.00 | 1.00 | 2.00 |
| moss-reattr-confrep | moss-reattr-confrep__c0.7 | 29.70 | 32.85 | 54.13 | 56.07 | 20.25 | 20.99 | 34.70 | 36.64 | 39.00 | 2.00 | 3.00 | 13.00 | 14.00 | 2.00 | 5.00 |
| moss-reattr-confrep | moss-reattr-confrep__ungated | 30.06 | 33.33 | 54.94 | 57.73 | 20.39 | 21.69 | 35.13 | 37.58 | 298.00 | 21.00 | 25.00 | 85.00 | 94.00 | 21.00 | 52.00 |

## LOSO CV

| family | n_configs | LOSO_D1 | LOSO_R1 | LOSO_perdev_D1 | LOSO_perdev_R1 | insample_best | insample_best_D1 | insample_best_R1 | selected(shared) |
|---|---|---|---|---|---|---|---|---|---|
| moss-confdel (9) | 9 | 38.95 | 37.89 | 38.95 | 37.89 | moss-confdel__c0.7-a0.4 | 38.30 | 37.77 | 20260909-1:moss-confdel__c0.7-a0.2; 20260909-6:moss-confdel__c0.5-a0.2; 20260915-6:moss-confdel__c0.7-a0.4 |
| moss-confdel (9) + no-op | 10 | 38.95 | 37.89 | 39.01 | 37.89 | moss-confdel__c0.7-a0.4 | 38.30 | 37.77 | 20260909-1:moss-confdel__c0.7-a0.2; 20260909-6:moss-confdel__c0.5-a0.2; 20260915-6:moss-confdel__c0.7-a0.4 |
| moss-confrep (3) | 3 | 38.72 | 37.84 | 38.70 | 37.84 | moss-confrep__c0.5 | 38.72 | 37.84 | 20260909-1:moss-confrep__c0.5; 20260909-6:moss-confrep__c0.5; 20260915-6:moss-confrep__c0.5 |
| moss-confrep (3) + no-op | 4 | 38.72 | 37.83 | 38.70 | 37.83 | moss__noop | 38.72 | 37.83 | 20260909-1:moss__noop; 20260909-6:moss__noop; 20260915-6:moss__noop |
| moss-reattr-confdel (9) | 9 | 34.75 | 36.55 | 34.93 | 36.62 | moss-reattr-confdel__c0.6-a0.4 | 34.65 | 36.54 | 20260909-1:moss-reattr-confdel__c0.6-a0.4; 20260909-6:moss-reattr-confdel__c0.5-a0.2; 20260915-6:moss-reattr-confdel__c0.6-a0.4 |
| moss-reattr-confdel (9) + no-op | 10 | 34.75 | 36.55 | 34.96 | 36.62 | moss-reattr-confdel__c0.6-a0.4 | 34.65 | 36.54 | 20260909-1:moss-reattr-confdel__c0.6-a0.4; 20260909-6:moss-reattr-confdel__c0.5-a0.2; 20260915-6:moss-reattr-confdel__c0.6-a0.4 |
| moss-reattr-confrep (3) | 3 | 34.71 | 36.58 | 34.69 | 36.58 | moss-reattr-confrep__c0.5 | 34.71 | 36.58 | 20260909-1:moss-reattr-confrep__c0.5; 20260909-6:moss-reattr-confrep__c0.5; 20260915-6:moss-reattr-confrep__c0.5 |
| moss-reattr-confrep (3) + no-op | 4 | 34.71 | 36.57 | 34.69 | 36.57 | moss-reattr__noop | 34.71 | 36.57 | 20260909-1:moss-reattr__noop; 20260909-6:moss-reattr__noop; 20260915-6:moss-reattr__noop |

Reference: MOSS D1 38.72 / R1 37.83; current best in-sample D1 34.71 / R1 36.57.

## Judgement

* MOSS segment confidence is only weakly informative. ORACLE AUC for "segment CER > 0.5" is 0.60 overall (0.57–0.68 per recording), lower than the reference-free cascade-agreement signal max_sim (0.69). It does not detect insertions at all: AUC 0.48 for "no reference chars of the mapped speaker" (mostly cross-speaker attribution), and 0.33 for true insertions with no reference speech at all, meaning those segments get *higher* confidence. The top bin (conf > 0.95) has a higher CER>0.5 rate (47%) than the 0.9–0.95 bin (36%). Confidence is almost uncorrelated with duration (Spearman -0.09, Pearson +0.15).
* Deletion: the best in-sample setting (c0.7-a0.4) gains only -0.42 pp D1 / -0.06 pp R1, and it comes from 20260909-6 while 20260915-6 gets worse. LOSO: D1 38.95 / R1 37.89, worse than MOSS. On top of the re-attribution: LOSO 34.75 / 36.55 vs 34.71 / 36.57, i.e. no change.
* Replacement: confidence gating makes agree-replace less harmful (ungated +0.44 D1 / +1.05 R1) but never better than MOSS. LOSO picks the no-op or c0.5, which replaces 5 segments.
* Conclusion: no improvement from confidence-gated deletion or replacement.

## Full metrics of the LOSO composites

### D1 — full metrics, MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-confdel+noop-loso | MEAN | 38.95 | 15.16 | 7.99 | 15.81 | 27.37 | 4.00 | 4.33 | 37.97 | 26.88 | 0.23 |
| moss-confdel-loso | MEAN | 38.95 | 15.16 | 7.99 | 15.81 | 27.37 | 4.00 | 4.33 | 37.97 | 26.88 | 0.23 |
| moss-confrep+noop-loso | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-confrep-loso | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 |
| moss-reattr-confdel+noop-loso | MEAN | 34.75 | 15.11 | 6.17 | 13.47 | 24.93 | 4.00 | 4.33 | 37.81 | 26.88 | -3.98 |
| moss-reattr-confdel-loso | MEAN | 34.75 | 15.11 | 6.17 | 13.47 | 24.93 | 4.00 | 4.33 | 37.81 | 26.88 | -3.98 |
| moss-reattr-confrep+noop-loso | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 |
| moss-reattr-confrep-loso | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 |

### R1 — full metrics, MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-confdel+noop-loso | MEAN | 37.89 | 15.89 | 7.19 | 14.82 | 29.52 | 4.33 | 4.33 | 35.51 | 26.40 | 0.06 |
| moss-confdel-loso | MEAN | 37.89 | 15.89 | 7.19 | 14.82 | 29.52 | 4.33 | 4.33 | 35.51 | 26.40 | 0.06 |
| moss-confrep+noop-loso | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 |
| moss-confrep-loso | MEAN | 37.84 | 16.71 | 7.11 | 14.02 | 28.99 | 4.33 | 4.33 | 35.66 | 26.40 | 0.01 |
| moss-reattr-confdel+noop-loso | MEAN | 36.55 | 15.82 | 6.70 | 14.03 | 28.58 | 4.33 | 4.33 | 35.62 | 26.40 | -1.28 |
| moss-reattr-confdel-loso | MEAN | 36.55 | 15.82 | 6.70 | 14.03 | 28.58 | 4.33 | 4.33 | 35.62 | 26.40 | -1.28 |
| moss-reattr-confrep+noop-loso | MEAN | 36.57 | 16.00 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 | 35.66 | 26.43 | -1.26 |
| moss-reattr-confrep-loso | MEAN | 36.58 | 16.02 | 6.83 | 13.73 | 28.38 | 4.33 | 4.33 | 35.66 | 26.40 | -1.25 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 36.57 | 16.00 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 | 35.66 | 26.43 | -1.26 |

## LOSO selections

| family | heldout | selected | cpCER_D1 | cpCER_R1 |
|---|---|---|---|---|
| moss-confdel (9) | 20260909-1 | moss-confdel__c0.7-a0.2 | 31.78 | 32.59 |
| moss-confdel (9) | 20260909-6 | moss-confdel__c0.5-a0.2 | 64.06 | 59.88 |
| moss-confdel (9) | 20260915-6 | moss-confdel__c0.7-a0.4 | 21.01 | 21.22 |
| moss-confdel (9) + no-op | 20260909-1 | moss-confdel__c0.7-a0.2 | 31.78 | 32.59 |
| moss-confdel (9) + no-op | 20260909-6 | moss-confdel__c0.5-a0.2 | 64.06 | 59.88 |
| moss-confdel (9) + no-op | 20260915-6 | moss-confdel__c0.7-a0.4 | 21.01 | 21.22 |
| moss-confrep (3) | 20260909-1 | moss-confrep__c0.5 | 31.68 | 32.57 |
| moss-confrep (3) | 20260909-6 | moss-confrep__c0.5 | 64.25 | 60.03 |
| moss-confrep (3) | 20260915-6 | moss-confrep__c0.5 | 20.23 | 20.92 |
| moss-confrep (3) + no-op | 20260909-1 | moss__noop | 31.68 | 32.57 |
| moss-confrep (3) + no-op | 20260909-6 | moss__noop | 64.25 | 60.00 |
| moss-confrep (3) + no-op | 20260915-6 | moss__noop | 20.23 | 20.92 |
| moss-reattr-confdel (9) | 20260909-1 | moss-reattr-confdel__c0.6-a0.4 | 29.84 | 32.76 |
| moss-reattr-confdel (9) | 20260909-6 | moss-reattr-confdel__c0.5-a0.2 | 54.07 | 55.85 |
| moss-reattr-confdel (9) | 20260915-6 | moss-reattr-confdel__c0.6-a0.4 | 20.34 | 21.05 |
| moss-reattr-confdel (9) + no-op | 20260909-1 | moss-reattr-confdel__c0.6-a0.4 | 29.84 | 32.76 |
| moss-reattr-confdel (9) + no-op | 20260909-6 | moss-reattr-confdel__c0.5-a0.2 | 54.07 | 55.85 |
| moss-reattr-confdel (9) + no-op | 20260915-6 | moss-reattr-confdel__c0.6-a0.4 | 20.34 | 21.05 |
| moss-reattr-confrep (3) | 20260909-1 | moss-reattr-confrep__c0.5 | 29.74 | 32.80 |
| moss-reattr-confrep (3) | 20260909-6 | moss-reattr-confrep__c0.5 | 54.15 | 55.99 |
| moss-reattr-confrep (3) | 20260915-6 | moss-reattr-confrep__c0.5 | 20.23 | 20.96 |
| moss-reattr-confrep (3) + no-op | 20260909-1 | moss-reattr__noop | 29.74 | 32.80 |
| moss-reattr-confrep (3) + no-op | 20260909-6 | moss-reattr__noop | 54.15 | 55.96 |
| moss-reattr-confrep (3) + no-op | 20260915-6 | moss-reattr__noop | 20.23 | 20.96 |

