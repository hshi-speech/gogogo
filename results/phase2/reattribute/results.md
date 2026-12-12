# Phase 2 B3 — embedding-based speaker re-attribution of MOSS segments

Re-attribution only changes speaker labels of MOSS-Transcribe-Diarize segments (text and times unchanged).

Default embedder ERes2NetV2 (`eres2netv2_zh`), per-segment embedding = non-overlapped part of the segment when >= 0.6 s remains, else the whole segment (>= 0.6 s), else no embedding (label kept). Suffix `-fullemb` = whole-segment embeddings only; `-campp` = CAM++. Centroids from segments whose non-overlapped part >= 1.5 s (fallback: all embedded segments of that speaker). `-nonovlonly` = only segments with >= 0.6 s of non-overlapped speech get an embedding (others are never moved); `split+centroid` = vestigial split, then centroid reassignment. These two families were added after inspecting the first-round results (incl. the ORACLE move analysis), so their LOSO numbers carry a mild design-level selection bias.

Main table lists ALL variants; parameters are honest only through the LOSO table below.

All rates in %. d_cpCER_vs_moss = system cpCER - MOSS cpCER (pp; negative = better). MEAN = unweighted mean over the 3 sessions.

## D1 — MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 | D1 |
| moss-reattr__centroid-m0.05 | MEAN | 37.86 | 14.27 | 8.34 | 15.25 | 26.19 | 4.00 | 4.33 | 37.84 | 26.90 | -0.86 | D1 |
| moss-reattr__centroid-m0.05-campp | MEAN | 37.90 | 14.22 | 8.38 | 15.29 | 26.22 | 4.00 | 4.33 | 37.84 | 26.90 | -0.83 | D1 |
| moss-reattr__centroid-m0.05-campp-fullemb | MEAN | 38.49 | 14.53 | 8.53 | 15.44 | 26.53 | 4.00 | 4.33 | 37.84 | 26.90 | -0.23 | D1 |
| moss-reattr__centroid-m0.05-fullemb | MEAN | 37.83 | 14.14 | 8.39 | 15.30 | 26.18 | 4.00 | 4.33 | 37.84 | 26.90 | -0.90 | D1 |
| moss-reattr__centroid-m0.05-nonovlonly | MEAN | 36.85 | 14.34 | 7.80 | 14.71 | 25.14 | 4.00 | 4.33 | 37.84 | 26.90 | -1.88 | D1 |
| moss-reattr__centroid-m0.10 | MEAN | 37.93 | 14.55 | 8.24 | 15.14 | 26.24 | 4.00 | 4.33 | 37.84 | 26.90 | -0.79 | D1 |
| moss-reattr__centroid-m0.10-campp | MEAN | 38.11 | 14.82 | 8.19 | 15.10 | 26.30 | 4.00 | 4.33 | 37.84 | 26.90 | -0.61 | D1 |
| moss-reattr__centroid-m0.10-campp-fullemb | MEAN | 38.25 | 14.85 | 8.25 | 15.15 | 26.30 | 4.00 | 4.33 | 37.84 | 26.90 | -0.47 | D1 |
| moss-reattr__centroid-m0.10-fullemb | MEAN | 37.90 | 14.59 | 8.20 | 15.11 | 26.37 | 4.00 | 4.33 | 37.84 | 26.90 | -0.83 | D1 |
| moss-reattr__centroid-m0.10-nonovlonly | MEAN | 37.14 | 14.63 | 7.80 | 14.71 | 25.47 | 4.00 | 4.33 | 37.84 | 26.90 | -1.58 | D1 |
| moss-reattr__centroid-m0.15 | MEAN | 38.14 | 14.76 | 8.24 | 15.14 | 26.32 | 4.00 | 4.33 | 37.84 | 26.90 | -0.59 | D1 |
| moss-reattr__centroid-m0.15-campp | MEAN | 38.59 | 15.30 | 8.19 | 15.10 | 26.66 | 4.00 | 4.33 | 37.84 | 26.90 | -0.13 | D1 |
| moss-reattr__centroid-m0.15-campp-fullemb | MEAN | 38.78 | 15.46 | 8.21 | 15.11 | 26.75 | 4.00 | 4.33 | 37.84 | 26.90 | 0.06 | D1 |
| moss-reattr__centroid-m0.15-fullemb | MEAN | 38.25 | 14.98 | 8.18 | 15.08 | 26.51 | 4.00 | 4.33 | 37.84 | 26.90 | -0.48 | D1 |
| moss-reattr__centroid-m0.15-nonovlonly | MEAN | 37.65 | 14.96 | 7.89 | 14.80 | 25.82 | 4.00 | 4.33 | 37.84 | 26.90 | -1.07 | D1 |
| moss-reattr__merge-t0.6 | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.6-campp | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.6-campp-fullemb | MEAN | 65.97 | 9.58 | 24.74 | 31.65 | 37.34 | 2.67 | 4.33 | 37.84 | 26.90 | 27.25 | D1 |
| moss-reattr__merge-t0.6-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7 | MEAN | 63.30 | 9.96 | 23.22 | 30.13 | 35.51 | 3.33 | 4.33 | 37.84 | 26.90 | 24.58 | D1 |
| moss-reattr__merge-t0.7-campp | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7-campp-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__recluster-k | MEAN | 86.05 | 7.95 | 35.60 | 42.51 | 50.57 | 4.33 | 4.33 | 37.84 | 26.90 | 47.33 | D1 |
| moss-reattr__recluster-k-campp | MEAN | 85.98 | 8.06 | 35.51 | 42.42 | 50.44 | 4.33 | 4.33 | 37.84 | 26.90 | 47.26 | D1 |
| moss-reattr__recluster-k-campp-fullemb | MEAN | 86.14 | 8.02 | 35.60 | 42.51 | 50.56 | 4.33 | 4.33 | 37.84 | 26.90 | 47.41 | D1 |
| moss-reattr__recluster-k-fullemb | MEAN | 85.98 | 8.04 | 35.51 | 42.42 | 50.53 | 4.33 | 4.33 | 37.84 | 26.90 | 47.26 | D1 |
| moss-reattr__recluster-thr0.5 | MEAN | 63.94 | 9.14 | 23.95 | 30.85 | 39.67 | 224.67 | 4.33 | 37.84 | 26.90 | 25.22 | D1 |
| moss-reattr__recluster-thr0.5-campp | MEAN | 62.02 | 10.21 | 22.45 | 29.35 | 39.15 | 211.00 | 4.33 | 37.84 | 26.90 | 23.29 | D1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | MEAN | 59.29 | 12.68 | 19.85 | 26.76 | 38.15 | 181.00 | 4.33 | 37.84 | 26.90 | 20.57 | D1 |
| moss-reattr__recluster-thr0.5-fullemb | MEAN | 63.80 | 10.21 | 23.34 | 30.25 | 40.20 | 197.33 | 4.33 | 37.84 | 26.90 | 25.08 | D1 |
| moss-reattr__recluster-thr0.6 | MEAN | 52.83 | 11.26 | 17.33 | 24.24 | 34.12 | 113.33 | 4.33 | 37.84 | 26.90 | 14.11 | D1 |
| moss-reattr__recluster-thr0.6-campp | MEAN | 62.16 | 13.19 | 21.04 | 27.94 | 39.30 | 117.33 | 4.33 | 37.84 | 26.90 | 23.44 | D1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | MEAN | 66.15 | 10.92 | 24.16 | 31.06 | 40.24 | 98.33 | 4.33 | 37.84 | 26.90 | 27.42 | D1 |
| moss-reattr__recluster-thr0.6-fullemb | MEAN | 50.31 | 12.39 | 15.51 | 22.42 | 33.40 | 100.67 | 4.33 | 37.84 | 26.90 | 11.59 | D1 |
| moss-reattr__recluster-thr0.7 | MEAN | 55.65 | 14.05 | 17.35 | 24.25 | 35.38 | 42.33 | 4.33 | 37.84 | 26.90 | 16.93 | D1 |
| moss-reattr__recluster-thr0.7-campp | MEAN | 64.99 | 11.01 | 23.54 | 30.44 | 39.19 | 46.00 | 4.33 | 37.84 | 26.90 | 26.26 | D1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | MEAN | 82.35 | 9.22 | 33.11 | 40.02 | 49.47 | 42.00 | 4.33 | 37.84 | 26.90 | 43.63 | D1 |
| moss-reattr__recluster-thr0.7-fullemb | MEAN | 58.22 | 12.20 | 19.55 | 26.46 | 35.96 | 38.67 | 4.33 | 37.84 | 26.90 | 19.50 | D1 |
| moss-reattr__recluster-thr0.8 | MEAN | 68.91 | 9.46 | 26.27 | 33.18 | 39.69 | 12.67 | 4.33 | 37.84 | 26.90 | 30.19 | D1 |
| moss-reattr__recluster-thr0.8-campp | MEAN | 85.24 | 8.30 | 35.01 | 41.92 | 50.32 | 15.33 | 4.33 | 37.84 | 26.90 | 46.51 | D1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | MEAN | 85.85 | 8.12 | 35.41 | 42.32 | 50.63 | 11.67 | 4.33 | 37.84 | 26.90 | 47.13 | D1 |
| moss-reattr__recluster-thr0.8-fullemb | MEAN | 81.15 | 8.86 | 32.69 | 39.60 | 48.00 | 10.33 | 4.33 | 37.84 | 26.90 | 42.43 | D1 |
| moss-reattr__split | MEAN | 36.51 | 15.94 | 6.83 | 13.74 | 25.99 | 4.00 | 4.33 | 37.84 | 26.90 | -2.21 | D1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 | D1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | MEAN | 35.24 | 15.81 | 6.26 | 13.17 | 25.12 | 4.00 | 4.33 | 37.84 | 26.90 | -3.48 | D1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | MEAN | 35.81 | 15.50 | 6.71 | 13.61 | 25.50 | 4.00 | 4.33 | 37.84 | 26.90 | -2.91 | D1 |
| moss-reattr__split-campp | MEAN | 36.87 | 16.26 | 6.85 | 13.76 | 26.41 | 4.00 | 4.33 | 37.84 | 26.90 | -1.85 | D1 |
| moss-reattr__split-campp-fullemb | MEAN | 36.94 | 16.48 | 6.78 | 13.68 | 26.48 | 4.00 | 4.33 | 37.84 | 26.90 | -1.78 | D1 |
| moss-reattr__split-fullemb | MEAN | 36.68 | 16.15 | 6.81 | 13.72 | 26.13 | 4.00 | 4.33 | 37.84 | 26.90 | -2.04 | D1 |

## R1 — MEAN rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 | R1 |
| moss-reattr__centroid-m0.05 | MEAN | 38.08 | 15.82 | 7.66 | 14.59 | 29.57 | 4.33 | 4.33 | 35.66 | 26.43 | 0.25 | R1 |
| moss-reattr__centroid-m0.05-campp | MEAN | 37.93 | 16.11 | 7.45 | 14.37 | 29.57 | 4.33 | 4.33 | 35.66 | 26.43 | 0.10 | R1 |
| moss-reattr__centroid-m0.05-campp-fullemb | MEAN | 38.62 | 16.18 | 7.76 | 14.69 | 29.90 | 4.33 | 4.33 | 35.66 | 26.43 | 0.79 | R1 |
| moss-reattr__centroid-m0.05-fullemb | MEAN | 38.21 | 15.41 | 7.94 | 14.86 | 29.54 | 4.33 | 4.33 | 35.66 | 26.43 | 0.38 | R1 |
| moss-reattr__centroid-m0.05-nonovlonly | MEAN | 36.49 | 15.93 | 6.82 | 13.74 | 28.19 | 4.33 | 4.33 | 35.66 | 26.43 | -1.34 | R1 |
| moss-reattr__centroid-m0.10 | MEAN | 38.02 | 15.40 | 7.85 | 14.78 | 29.47 | 4.33 | 4.33 | 35.66 | 26.43 | 0.19 | R1 |
| moss-reattr__centroid-m0.10-campp | MEAN | 38.27 | 15.55 | 7.89 | 14.82 | 29.66 | 4.33 | 4.33 | 35.66 | 26.43 | 0.44 | R1 |
| moss-reattr__centroid-m0.10-campp-fullemb | MEAN | 38.75 | 16.03 | 7.90 | 14.83 | 29.79 | 4.33 | 4.33 | 35.66 | 26.43 | 0.92 | R1 |
| moss-reattr__centroid-m0.10-fullemb | MEAN | 38.25 | 15.08 | 8.12 | 15.05 | 29.51 | 4.33 | 4.33 | 35.66 | 26.43 | 0.42 | R1 |
| moss-reattr__centroid-m0.10-nonovlonly | MEAN | 36.87 | 15.46 | 7.24 | 14.17 | 28.37 | 4.33 | 4.33 | 35.66 | 26.43 | -0.96 | R1 |
| moss-reattr__centroid-m0.15 | MEAN | 38.29 | 15.86 | 7.75 | 14.68 | 29.50 | 4.33 | 4.33 | 35.66 | 26.43 | 0.46 | R1 |
| moss-reattr__centroid-m0.15-campp | MEAN | 38.35 | 16.20 | 7.61 | 14.54 | 29.66 | 4.33 | 4.33 | 35.66 | 26.43 | 0.52 | R1 |
| moss-reattr__centroid-m0.15-campp-fullemb | MEAN | 38.51 | 16.14 | 7.72 | 14.65 | 29.68 | 4.33 | 4.33 | 35.66 | 26.43 | 0.68 | R1 |
| moss-reattr__centroid-m0.15-fullemb | MEAN | 38.42 | 15.77 | 7.86 | 14.79 | 29.52 | 4.33 | 4.33 | 35.66 | 26.43 | 0.59 | R1 |
| moss-reattr__centroid-m0.15-nonovlonly | MEAN | 37.49 | 16.28 | 7.14 | 14.07 | 28.65 | 4.33 | 4.33 | 35.66 | 26.43 | -0.34 | R1 |
| moss-reattr__merge-t0.6 | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.6-campp | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.6-campp-fullemb | MEAN | 64.92 | 7.99 | 25.00 | 31.93 | 39.08 | 2.00 | 4.33 | 35.66 | 26.43 | 27.08 | R1 |
| moss-reattr__merge-t0.6-fullemb | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.7 | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.7-campp | MEAN | 60.69 | 8.32 | 22.72 | 29.65 | 37.18 | 3.00 | 4.33 | 35.66 | 26.43 | 22.86 | R1 |
| moss-reattr__merge-t0.7-campp-fullemb | MEAN | 60.69 | 8.32 | 22.72 | 29.65 | 37.18 | 3.00 | 4.33 | 35.66 | 26.43 | 22.86 | R1 |
| moss-reattr__merge-t0.7-fullemb | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__recluster-k | MEAN | 67.01 | 7.53 | 26.27 | 33.20 | 41.12 | 4.33 | 4.33 | 35.66 | 26.43 | 29.18 | R1 |
| moss-reattr__recluster-k-campp | MEAN | 84.25 | 6.57 | 35.37 | 42.30 | 51.82 | 4.33 | 4.33 | 35.66 | 26.43 | 46.41 | R1 |
| moss-reattr__recluster-k-campp-fullemb | MEAN | 84.06 | 6.57 | 35.28 | 42.21 | 51.85 | 4.33 | 4.33 | 35.66 | 26.43 | 46.23 | R1 |
| moss-reattr__recluster-k-fullemb | MEAN | 84.28 | 6.56 | 35.40 | 42.32 | 51.83 | 4.33 | 4.33 | 35.66 | 26.43 | 46.45 | R1 |
| moss-reattr__recluster-thr0.5 | MEAN | 65.64 | 6.64 | 26.04 | 32.97 | 42.78 | 237.00 | 4.33 | 35.66 | 26.43 | 27.81 | R1 |
| moss-reattr__recluster-thr0.5-campp | MEAN | 67.99 | 6.46 | 27.30 | 34.23 | 44.35 | 252.33 | 4.33 | 35.66 | 26.43 | 30.16 | R1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | MEAN | 64.34 | 7.44 | 24.99 | 31.91 | 42.84 | 202.00 | 4.33 | 35.66 | 26.43 | 26.51 | R1 |
| moss-reattr__recluster-thr0.5-fullemb | MEAN | 62.90 | 7.50 | 24.24 | 31.16 | 41.81 | 196.67 | 4.33 | 35.66 | 26.43 | 25.07 | R1 |
| moss-reattr__recluster-thr0.6 | MEAN | 53.43 | 8.75 | 18.87 | 25.80 | 36.89 | 119.33 | 4.33 | 35.66 | 26.43 | 15.60 | R1 |
| moss-reattr__recluster-thr0.6-campp | MEAN | 55.46 | 8.79 | 19.87 | 26.80 | 37.98 | 134.00 | 4.33 | 35.66 | 26.43 | 17.63 | R1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | MEAN | 59.18 | 12.00 | 20.13 | 27.06 | 40.89 | 97.00 | 4.33 | 35.66 | 26.43 | 21.35 | R1 |
| moss-reattr__recluster-thr0.6-fullemb | MEAN | 49.22 | 10.28 | 16.01 | 22.94 | 35.07 | 95.33 | 4.33 | 35.66 | 26.43 | 11.39 | R1 |
| moss-reattr__recluster-thr0.7 | MEAN | 57.94 | 10.03 | 20.49 | 27.42 | 37.94 | 40.67 | 4.33 | 35.66 | 26.43 | 20.11 | R1 |
| moss-reattr__recluster-thr0.7-campp | MEAN | 62.78 | 9.65 | 23.10 | 30.03 | 41.18 | 51.33 | 4.33 | 35.66 | 26.43 | 24.95 | R1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | MEAN | 65.37 | 8.65 | 24.89 | 31.82 | 41.28 | 35.33 | 4.33 | 35.66 | 26.43 | 27.53 | R1 |
| moss-reattr__recluster-thr0.7-fullemb | MEAN | 62.43 | 8.63 | 23.44 | 30.37 | 39.80 | 33.33 | 4.33 | 35.66 | 26.43 | 24.60 | R1 |
| moss-reattr__recluster-thr0.8 | MEAN | 66.85 | 7.63 | 26.14 | 33.07 | 41.13 | 11.00 | 4.33 | 35.66 | 26.43 | 29.02 | R1 |
| moss-reattr__recluster-thr0.8-campp | MEAN | 78.94 | 7.45 | 32.28 | 39.21 | 49.96 | 16.00 | 4.33 | 35.66 | 26.43 | 41.11 | R1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | MEAN | 83.96 | 6.58 | 35.22 | 42.15 | 51.82 | 11.00 | 4.33 | 35.66 | 26.43 | 46.13 | R1 |
| moss-reattr__recluster-thr0.8-fullemb | MEAN | 84.00 | 6.65 | 35.21 | 42.14 | 51.84 | 7.00 | 4.33 | 35.66 | 26.43 | 46.17 | R1 |
| moss-reattr__split | MEAN | 37.95 | 16.76 | 7.13 | 14.06 | 29.23 | 4.33 | 4.33 | 35.66 | 26.43 | 0.12 | R1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 36.57 | 16.00 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 | 35.66 | 26.43 | -1.26 | R1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | MEAN | 36.96 | 15.53 | 7.25 | 14.18 | 28.57 | 4.33 | 4.33 | 35.66 | 26.43 | -0.87 | R1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | MEAN | 37.58 | 16.36 | 7.14 | 14.07 | 28.84 | 4.33 | 4.33 | 35.66 | 26.43 | -0.26 | R1 |
| moss-reattr__split-campp | MEAN | 37.79 | 17.05 | 6.90 | 13.83 | 29.36 | 4.33 | 4.33 | 35.66 | 26.43 | -0.04 | R1 |
| moss-reattr__split-campp-fullemb | MEAN | 37.87 | 17.21 | 6.86 | 13.79 | 29.50 | 4.33 | 4.33 | 35.66 | 26.43 | 0.04 | R1 |
| moss-reattr__split-fullemb | MEAN | 37.84 | 16.61 | 7.15 | 14.08 | 28.90 | 4.33 | 4.33 | 35.66 | 26.43 | 0.01 | R1 |

## D1 — all rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss_transcribe_diarize | 20260909-6 | 64.25 | 22.73 | 16.76 | 24.76 | 49.13 | 4.00 | 4.00 | 49.98 | 33.98 | 0.00 | D1 |
| moss_transcribe_diarize | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss_transcribe_diarize | MEAN | 38.72 | 15.63 | 8.09 | 15.00 | 26.65 | 4.00 | 4.33 | 37.84 | 26.90 | 0.00 | D1 |
| moss-reattr__centroid-m0.05 | 20260909-1 | 30.73 | 15.77 | 5.30 | 9.65 | 12.08 | 4.00 | 4.00 | 38.69 | 29.98 | -0.96 | D1 |
| moss-reattr__centroid-m0.05 | 20260909-6 | 61.00 | 19.45 | 16.78 | 24.77 | 46.50 | 4.00 | 4.00 | 49.98 | 33.98 | -3.25 | D1 |
| moss-reattr__centroid-m0.05 | 20260915-6 | 21.85 | 7.58 | 2.95 | 11.32 | 20.00 | 4.00 | 5.00 | 24.86 | 16.74 | 1.62 | D1 |
| moss-reattr__centroid-m0.05 | MEAN | 37.86 | 14.27 | 8.34 | 15.25 | 26.19 | 4.00 | 4.33 | 37.84 | 26.90 | -0.86 | D1 |
| moss-reattr__centroid-m0.05-campp | 20260909-1 | 30.97 | 15.96 | 5.32 | 9.68 | 12.20 | 4.00 | 4.00 | 38.69 | 29.98 | -0.72 | D1 |
| moss-reattr__centroid-m0.05-campp | 20260909-6 | 60.48 | 19.26 | 16.61 | 24.61 | 46.25 | 4.00 | 4.00 | 49.98 | 33.98 | -3.77 | D1 |
| moss-reattr__centroid-m0.05-campp | 20260915-6 | 22.24 | 7.44 | 3.21 | 11.59 | 20.21 | 4.00 | 5.00 | 24.86 | 16.74 | 2.01 | D1 |
| moss-reattr__centroid-m0.05-campp | MEAN | 37.90 | 14.22 | 8.38 | 15.29 | 26.22 | 4.00 | 4.33 | 37.84 | 26.90 | -0.83 | D1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260909-1 | 31.42 | 16.41 | 5.32 | 9.68 | 12.47 | 4.00 | 4.00 | 38.69 | 29.98 | -0.27 | D1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260909-6 | 61.88 | 19.52 | 17.19 | 25.18 | 46.73 | 4.00 | 4.00 | 49.98 | 33.98 | -2.37 | D1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260915-6 | 22.18 | 7.65 | 3.08 | 11.45 | 20.40 | 4.00 | 5.00 | 24.86 | 16.74 | 1.95 | D1 |
| moss-reattr__centroid-m0.05-campp-fullemb | MEAN | 38.49 | 14.53 | 8.53 | 15.44 | 26.53 | 4.00 | 4.33 | 37.84 | 26.90 | -0.23 | D1 |
| moss-reattr__centroid-m0.05-fullemb | 20260909-1 | 30.85 | 15.58 | 5.46 | 9.81 | 12.39 | 4.00 | 4.00 | 38.69 | 29.98 | -0.84 | D1 |
| moss-reattr__centroid-m0.05-fullemb | 20260909-6 | 60.62 | 19.26 | 16.68 | 24.68 | 46.02 | 4.00 | 4.00 | 49.98 | 33.98 | -3.64 | D1 |
| moss-reattr__centroid-m0.05-fullemb | 20260915-6 | 22.02 | 7.58 | 3.03 | 11.41 | 20.13 | 4.00 | 5.00 | 24.86 | 16.74 | 1.79 | D1 |
| moss-reattr__centroid-m0.05-fullemb | MEAN | 37.83 | 14.14 | 8.39 | 15.30 | 26.18 | 4.00 | 4.33 | 37.84 | 26.90 | -0.90 | D1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260909-1 | 29.74 | 15.77 | 4.81 | 9.16 | 11.17 | 4.00 | 4.00 | 38.69 | 29.98 | -1.94 | D1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260909-6 | 60.56 | 19.34 | 16.61 | 24.61 | 45.80 | 4.00 | 4.00 | 49.98 | 33.98 | -3.69 | D1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__centroid-m0.05-nonovlonly | MEAN | 36.85 | 14.34 | 7.80 | 14.71 | 25.14 | 4.00 | 4.33 | 37.84 | 26.90 | -1.88 | D1 |
| moss-reattr__centroid-m0.10 | 20260909-1 | 30.58 | 15.60 | 5.31 | 9.67 | 12.05 | 4.00 | 4.00 | 38.69 | 29.98 | -1.10 | D1 |
| moss-reattr__centroid-m0.10 | 20260909-6 | 61.77 | 20.41 | 16.68 | 24.68 | 46.92 | 4.00 | 4.00 | 49.98 | 33.98 | -2.48 | D1 |
| moss-reattr__centroid-m0.10 | 20260915-6 | 21.44 | 7.63 | 2.72 | 11.09 | 19.76 | 4.00 | 5.00 | 24.86 | 16.74 | 1.21 | D1 |
| moss-reattr__centroid-m0.10 | MEAN | 37.93 | 14.55 | 8.24 | 15.14 | 26.24 | 4.00 | 4.33 | 37.84 | 26.90 | -0.79 | D1 |
| moss-reattr__centroid-m0.10-campp | 20260909-1 | 30.79 | 16.08 | 5.18 | 9.53 | 12.02 | 4.00 | 4.00 | 38.69 | 29.98 | -0.89 | D1 |
| moss-reattr__centroid-m0.10-campp | 20260909-6 | 62.02 | 20.82 | 16.60 | 24.59 | 47.27 | 4.00 | 4.00 | 49.98 | 33.98 | -2.23 | D1 |
| moss-reattr__centroid-m0.10-campp | 20260915-6 | 21.51 | 7.56 | 2.79 | 11.16 | 19.60 | 4.00 | 5.00 | 24.86 | 16.74 | 1.28 | D1 |
| moss-reattr__centroid-m0.10-campp | MEAN | 38.11 | 14.82 | 8.19 | 15.10 | 26.30 | 4.00 | 4.33 | 37.84 | 26.90 | -0.61 | D1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260909-1 | 30.38 | 15.77 | 5.13 | 9.48 | 11.67 | 4.00 | 4.00 | 38.69 | 29.98 | -1.30 | D1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260909-6 | 62.63 | 21.08 | 16.78 | 24.77 | 47.36 | 4.00 | 4.00 | 49.98 | 33.98 | -1.62 | D1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260915-6 | 21.73 | 7.70 | 2.83 | 11.21 | 19.87 | 4.00 | 5.00 | 24.86 | 16.74 | 1.50 | D1 |
| moss-reattr__centroid-m0.10-campp-fullemb | MEAN | 38.25 | 14.85 | 8.25 | 15.15 | 26.30 | 4.00 | 4.33 | 37.84 | 26.90 | -0.47 | D1 |
| moss-reattr__centroid-m0.10-fullemb | 20260909-1 | 30.65 | 15.64 | 5.32 | 9.68 | 12.31 | 4.00 | 4.00 | 38.69 | 29.98 | -1.04 | D1 |
| moss-reattr__centroid-m0.10-fullemb | 20260909-6 | 61.54 | 20.48 | 16.53 | 24.53 | 47.03 | 4.00 | 4.00 | 49.98 | 33.98 | -2.71 | D1 |
| moss-reattr__centroid-m0.10-fullemb | 20260915-6 | 21.50 | 7.63 | 2.75 | 11.12 | 19.78 | 4.00 | 5.00 | 24.86 | 16.74 | 1.27 | D1 |
| moss-reattr__centroid-m0.10-fullemb | MEAN | 37.90 | 14.59 | 8.20 | 15.11 | 26.37 | 4.00 | 4.33 | 37.84 | 26.90 | -0.83 | D1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260909-1 | 29.80 | 15.83 | 4.81 | 9.16 | 11.24 | 4.00 | 4.00 | 38.69 | 29.98 | -1.89 | D1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260909-6 | 61.39 | 20.17 | 16.61 | 24.61 | 46.73 | 4.00 | 4.00 | 49.98 | 33.98 | -2.86 | D1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__centroid-m0.10-nonovlonly | MEAN | 37.14 | 14.63 | 7.80 | 14.71 | 25.47 | 4.00 | 4.33 | 37.84 | 26.90 | -1.58 | D1 |
| moss-reattr__centroid-m0.15 | 20260909-1 | 30.16 | 15.71 | 5.05 | 9.40 | 11.72 | 4.00 | 4.00 | 38.69 | 29.98 | -1.53 | D1 |
| moss-reattr__centroid-m0.15 | 20260909-6 | 63.04 | 20.92 | 17.06 | 25.06 | 47.74 | 4.00 | 4.00 | 49.98 | 33.98 | -1.21 | D1 |
| moss-reattr__centroid-m0.15 | 20260915-6 | 21.22 | 7.64 | 2.60 | 10.97 | 19.52 | 4.00 | 5.00 | 24.86 | 16.74 | 0.98 | D1 |
| moss-reattr__centroid-m0.15 | MEAN | 38.14 | 14.76 | 8.24 | 15.14 | 26.32 | 4.00 | 4.33 | 37.84 | 26.90 | -0.59 | D1 |
| moss-reattr__centroid-m0.15-campp | 20260909-1 | 30.50 | 16.19 | 4.98 | 9.33 | 11.86 | 4.00 | 4.00 | 38.69 | 29.98 | -1.18 | D1 |
| moss-reattr__centroid-m0.15-campp | 20260909-6 | 64.14 | 22.05 | 17.05 | 25.04 | 48.73 | 4.00 | 4.00 | 49.98 | 33.98 | -0.11 | D1 |
| moss-reattr__centroid-m0.15-campp | 20260915-6 | 21.12 | 7.67 | 2.54 | 10.91 | 19.40 | 4.00 | 5.00 | 24.86 | 16.74 | 0.89 | D1 |
| moss-reattr__centroid-m0.15-campp | MEAN | 38.59 | 15.30 | 8.19 | 15.10 | 26.66 | 4.00 | 4.33 | 37.84 | 26.90 | -0.13 | D1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260909-1 | 30.85 | 16.21 | 5.14 | 9.49 | 11.92 | 4.00 | 4.00 | 38.69 | 29.98 | -0.84 | D1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260909-6 | 64.35 | 22.52 | 16.91 | 24.91 | 48.93 | 4.00 | 4.00 | 49.98 | 33.98 | 0.10 | D1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260915-6 | 21.14 | 7.63 | 2.57 | 10.94 | 19.41 | 4.00 | 5.00 | 24.86 | 16.74 | 0.91 | D1 |
| moss-reattr__centroid-m0.15-campp-fullemb | MEAN | 38.78 | 15.46 | 8.21 | 15.11 | 26.75 | 4.00 | 4.33 | 37.84 | 26.90 | 0.06 | D1 |
| moss-reattr__centroid-m0.15-fullemb | 20260909-1 | 30.42 | 15.73 | 5.17 | 9.52 | 11.93 | 4.00 | 4.00 | 38.69 | 29.98 | -1.26 | D1 |
| moss-reattr__centroid-m0.15-fullemb | 20260909-6 | 63.13 | 21.59 | 16.78 | 24.77 | 48.09 | 4.00 | 4.00 | 49.98 | 33.98 | -1.12 | D1 |
| moss-reattr__centroid-m0.15-fullemb | 20260915-6 | 21.18 | 7.63 | 2.59 | 10.96 | 19.53 | 4.00 | 5.00 | 24.86 | 16.74 | 0.95 | D1 |
| moss-reattr__centroid-m0.15-fullemb | MEAN | 38.25 | 14.98 | 8.18 | 15.08 | 26.51 | 4.00 | 4.33 | 37.84 | 26.90 | -0.48 | D1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260909-1 | 29.82 | 15.83 | 4.82 | 9.18 | 11.24 | 4.00 | 4.00 | 38.69 | 29.98 | -1.86 | D1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260909-6 | 62.90 | 21.14 | 16.89 | 24.88 | 47.78 | 4.00 | 4.00 | 49.98 | 33.98 | -1.35 | D1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__centroid-m0.15-nonovlonly | MEAN | 37.65 | 14.96 | 7.89 | 14.80 | 25.82 | 4.00 | 4.33 | 37.84 | 26.90 | -1.07 | D1 |
| moss-reattr__merge-t0.6 | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.6 | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.6 | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.6 | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.6-campp | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.6-campp | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.6-campp | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.6-campp | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260909-1 | 39.68 | 15.11 | 10.10 | 14.46 | 17.87 | 2.00 | 4.00 | 38.69 | 29.98 | 7.99 | D1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.6-campp-fullemb | MEAN | 65.97 | 9.58 | 24.74 | 31.65 | 37.34 | 2.67 | 4.33 | 37.84 | 26.90 | 27.25 | D1 |
| moss-reattr__merge-t0.6-fullemb | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.6-fullemb | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.6-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.6-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7 | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss-reattr__merge-t0.7 | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.7 | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.7 | MEAN | 63.30 | 9.96 | 23.22 | 30.13 | 35.51 | 3.33 | 4.33 | 37.84 | 26.90 | 24.58 | D1 |
| moss-reattr__merge-t0.7-campp | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.7-campp | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.7-campp | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.7-campp | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.7-campp-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__merge-t0.7-fullemb | 20260909-1 | 33.71 | 17.09 | 6.13 | 10.49 | 13.80 | 3.00 | 4.00 | 38.69 | 29.98 | 2.03 | D1 |
| moss-reattr__merge-t0.7-fullemb | 20260909-6 | 138.00 | 5.72 | 62.14 | 70.13 | 75.72 | 2.00 | 4.00 | 49.98 | 33.98 | 73.74 | D1 |
| moss-reattr__merge-t0.7-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__merge-t0.7-fullemb | MEAN | 63.98 | 10.24 | 23.42 | 30.32 | 35.99 | 3.00 | 4.33 | 37.84 | 26.90 | 25.26 | D1 |
| moss-reattr__recluster-k | 20260909-1 | 75.86 | 12.68 | 29.41 | 33.77 | 43.29 | 4.00 | 4.00 | 38.69 | 29.98 | 44.18 | D1 |
| moss-reattr__recluster-k | 20260909-6 | 134.81 | 6.40 | 60.21 | 68.20 | 74.84 | 5.00 | 4.00 | 49.98 | 33.98 | 70.56 | D1 |
| moss-reattr__recluster-k | 20260915-6 | 47.49 | 4.77 | 17.18 | 25.55 | 33.59 | 4.00 | 5.00 | 24.86 | 16.74 | 27.26 | D1 |
| moss-reattr__recluster-k | MEAN | 86.05 | 7.95 | 35.60 | 42.51 | 50.57 | 4.33 | 4.33 | 37.84 | 26.90 | 47.33 | D1 |
| moss-reattr__recluster-k-campp | 20260909-1 | 75.41 | 12.79 | 29.13 | 33.49 | 43.02 | 4.00 | 4.00 | 38.69 | 29.98 | 43.73 | D1 |
| moss-reattr__recluster-k-campp | 20260909-6 | 135.04 | 6.63 | 60.21 | 68.20 | 74.55 | 5.00 | 4.00 | 49.98 | 33.98 | 70.79 | D1 |
| moss-reattr__recluster-k-campp | 20260915-6 | 47.51 | 4.76 | 17.19 | 25.56 | 33.74 | 4.00 | 5.00 | 24.86 | 16.74 | 27.27 | D1 |
| moss-reattr__recluster-k-campp | MEAN | 85.98 | 8.06 | 35.51 | 42.42 | 50.44 | 4.33 | 4.33 | 37.84 | 26.90 | 47.26 | D1 |
| moss-reattr__recluster-k-campp-fullemb | 20260909-1 | 75.71 | 12.72 | 29.32 | 33.67 | 43.30 | 4.00 | 4.00 | 38.69 | 29.98 | 44.03 | D1 |
| moss-reattr__recluster-k-campp-fullemb | 20260909-6 | 135.14 | 6.59 | 60.28 | 68.27 | 74.73 | 5.00 | 4.00 | 49.98 | 33.98 | 70.88 | D1 |
| moss-reattr__recluster-k-campp-fullemb | 20260915-6 | 47.56 | 4.75 | 17.22 | 25.59 | 33.66 | 4.00 | 5.00 | 24.86 | 16.74 | 27.33 | D1 |
| moss-reattr__recluster-k-campp-fullemb | MEAN | 86.14 | 8.02 | 35.60 | 42.51 | 50.56 | 4.33 | 4.33 | 37.84 | 26.90 | 47.41 | D1 |
| moss-reattr__recluster-k-fullemb | 20260909-1 | 75.86 | 12.71 | 29.40 | 33.75 | 43.30 | 4.00 | 4.00 | 38.69 | 29.98 | 44.18 | D1 |
| moss-reattr__recluster-k-fullemb | 20260909-6 | 134.44 | 6.66 | 59.89 | 67.89 | 74.70 | 5.00 | 4.00 | 49.98 | 33.98 | 70.19 | D1 |
| moss-reattr__recluster-k-fullemb | 20260915-6 | 47.64 | 4.77 | 17.25 | 25.62 | 33.60 | 4.00 | 5.00 | 24.86 | 16.74 | 27.41 | D1 |
| moss-reattr__recluster-k-fullemb | MEAN | 85.98 | 8.04 | 35.51 | 42.42 | 50.53 | 4.33 | 4.33 | 37.84 | 26.90 | 47.26 | D1 |
| moss-reattr__recluster-thr0.5 | 20260909-1 | 46.95 | 13.07 | 14.77 | 19.12 | 21.53 | 119.00 | 4.00 | 38.69 | 29.98 | 15.27 | D1 |
| moss-reattr__recluster-thr0.5 | 20260909-6 | 115.44 | 8.31 | 49.57 | 57.57 | 72.56 | 408.00 | 4.00 | 49.98 | 33.98 | 51.19 | D1 |
| moss-reattr__recluster-thr0.5 | 20260915-6 | 29.43 | 6.05 | 7.51 | 15.88 | 24.92 | 147.00 | 5.00 | 24.86 | 16.74 | 9.20 | D1 |
| moss-reattr__recluster-thr0.5 | MEAN | 63.94 | 9.14 | 23.95 | 30.85 | 39.67 | 224.67 | 4.33 | 37.84 | 26.90 | 25.22 | D1 |
| moss-reattr__recluster-thr0.5-campp | 20260909-1 | 46.58 | 14.45 | 13.89 | 18.24 | 21.82 | 97.00 | 4.00 | 38.69 | 29.98 | 14.90 | D1 |
| moss-reattr__recluster-thr0.5-campp | 20260909-6 | 109.56 | 9.97 | 45.80 | 53.79 | 70.28 | 396.00 | 4.00 | 49.98 | 33.98 | 45.31 | D1 |
| moss-reattr__recluster-thr0.5-campp | 20260915-6 | 29.90 | 6.23 | 7.65 | 16.03 | 25.34 | 140.00 | 5.00 | 24.86 | 16.74 | 9.67 | D1 |
| moss-reattr__recluster-thr0.5-campp | MEAN | 62.02 | 10.21 | 22.45 | 29.35 | 39.15 | 211.00 | 4.33 | 37.84 | 26.90 | 23.29 | D1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260909-1 | 41.83 | 16.17 | 10.65 | 15.00 | 19.56 | 81.00 | 4.00 | 38.69 | 29.98 | 10.14 | D1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260909-6 | 104.98 | 15.50 | 40.75 | 48.74 | 68.86 | 331.00 | 4.00 | 49.98 | 33.98 | 40.73 | D1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260915-6 | 31.07 | 6.37 | 8.16 | 16.53 | 26.02 | 131.00 | 5.00 | 24.86 | 16.74 | 10.84 | D1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | MEAN | 59.29 | 12.68 | 19.85 | 26.76 | 38.15 | 181.00 | 4.33 | 37.84 | 26.90 | 20.57 | D1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260909-1 | 46.51 | 13.42 | 14.37 | 18.72 | 21.33 | 101.00 | 4.00 | 38.69 | 29.98 | 14.83 | D1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260909-6 | 115.81 | 11.13 | 48.35 | 56.34 | 74.32 | 356.00 | 4.00 | 49.98 | 33.98 | 51.56 | D1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260915-6 | 29.07 | 6.07 | 7.32 | 15.69 | 24.94 | 135.00 | 5.00 | 24.86 | 16.74 | 8.84 | D1 |
| moss-reattr__recluster-thr0.5-fullemb | MEAN | 63.80 | 10.21 | 23.34 | 30.25 | 40.20 | 197.33 | 4.33 | 37.84 | 26.90 | 25.08 | D1 |
| moss-reattr__recluster-thr0.6 | 20260909-1 | 36.62 | 14.34 | 8.96 | 13.32 | 15.80 | 51.00 | 4.00 | 38.69 | 29.98 | 4.94 | D1 |
| moss-reattr__recluster-thr0.6 | 20260909-6 | 94.10 | 13.09 | 36.51 | 44.50 | 62.52 | 198.00 | 4.00 | 49.98 | 33.98 | 29.85 | D1 |
| moss-reattr__recluster-thr0.6 | 20260915-6 | 27.77 | 6.35 | 6.52 | 14.89 | 24.04 | 91.00 | 5.00 | 24.86 | 16.74 | 7.54 | D1 |
| moss-reattr__recluster-thr0.6 | MEAN | 52.83 | 11.26 | 17.33 | 24.24 | 34.12 | 113.33 | 4.33 | 37.84 | 26.90 | 14.11 | D1 |
| moss-reattr__recluster-thr0.6-campp | 20260909-1 | 39.03 | 15.76 | 9.45 | 13.81 | 17.66 | 46.00 | 4.00 | 38.69 | 29.98 | 7.34 | D1 |
| moss-reattr__recluster-thr0.6-campp | 20260909-6 | 119.90 | 17.20 | 47.35 | 55.35 | 76.03 | 218.00 | 4.00 | 49.98 | 33.98 | 55.64 | D1 |
| moss-reattr__recluster-thr0.6-campp | 20260915-6 | 27.57 | 6.60 | 6.30 | 14.67 | 24.22 | 88.00 | 5.00 | 24.86 | 16.74 | 7.34 | D1 |
| moss-reattr__recluster-thr0.6-campp | MEAN | 62.16 | 13.19 | 21.04 | 27.94 | 39.30 | 117.33 | 4.33 | 37.84 | 26.90 | 23.44 | D1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260909-1 | 40.86 | 15.26 | 10.62 | 14.98 | 18.82 | 39.00 | 4.00 | 38.69 | 29.98 | 9.18 | D1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260909-6 | 128.86 | 10.83 | 55.02 | 63.01 | 77.18 | 178.00 | 4.00 | 49.98 | 33.98 | 64.61 | D1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260915-6 | 28.72 | 6.69 | 6.83 | 15.20 | 24.71 | 78.00 | 5.00 | 24.86 | 16.74 | 8.49 | D1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | MEAN | 66.15 | 10.92 | 24.16 | 31.06 | 40.24 | 98.33 | 4.33 | 37.84 | 26.90 | 27.42 | D1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260909-1 | 37.02 | 15.40 | 8.63 | 12.99 | 16.48 | 49.00 | 4.00 | 38.69 | 29.98 | 5.34 | D1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260909-6 | 86.59 | 15.08 | 31.76 | 39.75 | 59.73 | 171.00 | 4.00 | 49.98 | 33.98 | 22.33 | D1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260915-6 | 27.34 | 6.68 | 6.14 | 14.51 | 23.99 | 82.00 | 5.00 | 24.86 | 16.74 | 7.10 | D1 |
| moss-reattr__recluster-thr0.6-fullemb | MEAN | 50.31 | 12.39 | 15.51 | 22.42 | 33.40 | 100.67 | 4.33 | 37.84 | 26.90 | 11.59 | D1 |
| moss-reattr__recluster-thr0.7 | 20260909-1 | 36.32 | 16.13 | 7.91 | 12.27 | 16.22 | 21.00 | 4.00 | 38.69 | 29.98 | 4.63 | D1 |
| moss-reattr__recluster-thr0.7 | 20260909-6 | 105.83 | 18.85 | 39.49 | 47.49 | 67.42 | 71.00 | 4.00 | 49.98 | 33.98 | 41.58 | D1 |
| moss-reattr__recluster-thr0.7 | 20260915-6 | 24.80 | 7.17 | 4.63 | 13.00 | 22.49 | 35.00 | 5.00 | 24.86 | 16.74 | 4.57 | D1 |
| moss-reattr__recluster-thr0.7 | MEAN | 55.65 | 14.05 | 17.35 | 24.25 | 35.38 | 42.33 | 4.33 | 37.84 | 26.90 | 16.93 | D1 |
| moss-reattr__recluster-thr0.7-campp | 20260909-1 | 41.04 | 15.23 | 10.73 | 15.08 | 19.20 | 16.00 | 4.00 | 38.69 | 29.98 | 9.36 | D1 |
| moss-reattr__recluster-thr0.7-campp | 20260909-6 | 128.75 | 10.80 | 54.98 | 62.97 | 75.68 | 88.00 | 4.00 | 49.98 | 33.98 | 64.50 | D1 |
| moss-reattr__recluster-thr0.7-campp | 20260915-6 | 25.17 | 6.99 | 4.90 | 13.28 | 22.69 | 34.00 | 5.00 | 24.86 | 16.74 | 4.94 | D1 |
| moss-reattr__recluster-thr0.7-campp | MEAN | 64.99 | 11.01 | 23.54 | 30.44 | 39.19 | 46.00 | 4.33 | 37.84 | 26.90 | 26.26 | D1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260909-1 | 72.89 | 13.98 | 27.27 | 31.63 | 41.79 | 20.00 | 4.00 | 38.69 | 29.98 | 41.20 | D1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260909-6 | 127.84 | 8.58 | 55.63 | 63.63 | 73.05 | 72.00 | 4.00 | 49.98 | 33.98 | 63.58 | D1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260915-6 | 46.32 | 5.10 | 16.43 | 24.80 | 33.55 | 34.00 | 5.00 | 24.86 | 16.74 | 26.09 | D1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | MEAN | 82.35 | 9.22 | 33.11 | 40.02 | 49.47 | 42.00 | 4.33 | 37.84 | 26.90 | 43.63 | D1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260909-1 | 37.41 | 16.43 | 8.31 | 12.67 | 16.93 | 16.00 | 4.00 | 38.69 | 29.98 | 5.72 | D1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260909-6 | 112.45 | 12.99 | 45.73 | 53.72 | 68.39 | 66.00 | 4.00 | 49.98 | 33.98 | 48.20 | D1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260915-6 | 24.80 | 7.19 | 4.62 | 12.99 | 22.56 | 34.00 | 5.00 | 24.86 | 16.74 | 4.57 | D1 |
| moss-reattr__recluster-thr0.7-fullemb | MEAN | 58.22 | 12.20 | 19.55 | 26.46 | 35.96 | 38.67 | 4.33 | 37.84 | 26.90 | 19.50 | D1 |
| moss-reattr__recluster-thr0.8 | 20260909-1 | 40.59 | 15.34 | 10.45 | 14.81 | 18.66 | 6.00 | 4.00 | 38.69 | 29.98 | 8.91 | D1 |
| moss-reattr__recluster-thr0.8 | 20260909-6 | 133.72 | 7.16 | 59.28 | 67.27 | 74.71 | 22.00 | 4.00 | 49.98 | 33.98 | 69.47 | D1 |
| moss-reattr__recluster-thr0.8 | 20260915-6 | 32.42 | 5.87 | 9.09 | 17.46 | 25.68 | 10.00 | 5.00 | 24.86 | 16.74 | 12.19 | D1 |
| moss-reattr__recluster-thr0.8 | MEAN | 68.91 | 9.46 | 26.27 | 33.18 | 39.69 | 12.67 | 4.33 | 37.84 | 26.90 | 30.19 | D1 |
| moss-reattr__recluster-thr0.8-campp | 20260909-1 | 75.22 | 12.81 | 29.03 | 33.38 | 42.94 | 5.00 | 4.00 | 38.69 | 29.98 | 43.54 | D1 |
| moss-reattr__recluster-thr0.8-campp | 20260909-6 | 134.06 | 7.01 | 59.53 | 67.52 | 74.57 | 26.00 | 4.00 | 49.98 | 33.98 | 69.81 | D1 |
| moss-reattr__recluster-thr0.8-campp | 20260915-6 | 46.43 | 5.07 | 16.49 | 24.86 | 33.46 | 15.00 | 5.00 | 24.86 | 16.74 | 26.19 | D1 |
| moss-reattr__recluster-thr0.8-campp | MEAN | 85.24 | 8.30 | 35.01 | 41.92 | 50.32 | 15.33 | 4.33 | 37.84 | 26.90 | 46.51 | D1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260909-1 | 75.71 | 12.72 | 29.32 | 33.67 | 43.30 | 4.00 | 4.00 | 38.69 | 29.98 | 44.03 | D1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260909-6 | 134.70 | 6.75 | 59.98 | 67.97 | 75.08 | 18.00 | 4.00 | 49.98 | 33.98 | 70.45 | D1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260915-6 | 47.14 | 4.87 | 16.95 | 25.32 | 33.50 | 13.00 | 5.00 | 24.86 | 16.74 | 26.90 | D1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | MEAN | 85.85 | 8.12 | 35.41 | 42.32 | 50.63 | 11.67 | 4.33 | 37.84 | 26.90 | 47.13 | D1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260909-1 | 75.83 | 12.73 | 29.37 | 33.73 | 43.30 | 5.00 | 4.00 | 38.69 | 29.98 | 44.15 | D1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260909-6 | 133.96 | 7.35 | 59.31 | 67.30 | 74.51 | 18.00 | 4.00 | 49.98 | 33.98 | 69.71 | D1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260915-6 | 33.66 | 6.49 | 9.40 | 17.77 | 26.19 | 8.00 | 5.00 | 24.86 | 16.74 | 13.42 | D1 |
| moss-reattr__recluster-thr0.8-fullemb | MEAN | 81.15 | 8.86 | 32.69 | 39.60 | 48.00 | 10.33 | 4.33 | 37.84 | 26.90 | 42.43 | D1 |
| moss-reattr__split | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss-reattr__split | 20260909-6 | 57.62 | 23.67 | 12.98 | 20.97 | 47.14 | 4.00 | 4.00 | 49.98 | 33.98 | -6.63 | D1 |
| moss-reattr__split | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split | MEAN | 36.51 | 15.94 | 6.83 | 13.74 | 25.99 | 4.00 | 4.33 | 37.84 | 26.90 | -2.21 | D1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-1 | 29.74 | 15.77 | 4.81 | 9.16 | 11.17 | 4.00 | 4.00 | 38.69 | 29.98 | -1.94 | D1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-6 | 54.15 | 22.48 | 11.83 | 19.83 | 44.36 | 4.00 | 4.00 | 49.98 | 33.98 | -10.10 | D1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.00 | 4.33 | 37.84 | 26.90 | -4.01 | D1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260909-1 | 29.80 | 15.83 | 4.81 | 9.16 | 11.24 | 4.00 | 4.00 | 38.69 | 29.98 | -1.89 | D1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260909-6 | 55.69 | 23.70 | 12.00 | 19.99 | 45.69 | 4.00 | 4.00 | 49.98 | 33.98 | -8.57 | D1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | MEAN | 35.24 | 15.81 | 6.26 | 13.17 | 25.12 | 4.00 | 4.33 | 37.84 | 26.90 | -3.48 | D1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260909-1 | 29.82 | 15.83 | 4.82 | 9.18 | 11.24 | 4.00 | 4.00 | 38.69 | 29.98 | -1.86 | D1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260909-6 | 57.39 | 22.76 | 13.32 | 21.31 | 46.82 | 4.00 | 4.00 | 49.98 | 33.98 | -6.86 | D1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | MEAN | 35.81 | 15.50 | 6.71 | 13.61 | 25.50 | 4.00 | 4.33 | 37.84 | 26.90 | -2.91 | D1 |
| moss-reattr__split-campp | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss-reattr__split-campp | 20260909-6 | 58.70 | 24.61 | 13.05 | 21.04 | 48.41 | 4.00 | 4.00 | 49.98 | 33.98 | -5.56 | D1 |
| moss-reattr__split-campp | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split-campp | MEAN | 36.87 | 16.26 | 6.85 | 13.76 | 26.41 | 4.00 | 4.33 | 37.84 | 26.90 | -1.85 | D1 |
| moss-reattr__split-campp-fullemb | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss-reattr__split-campp-fullemb | 20260909-6 | 58.91 | 25.29 | 12.81 | 20.81 | 48.61 | 4.00 | 4.00 | 49.98 | 33.98 | -5.34 | D1 |
| moss-reattr__split-campp-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split-campp-fullemb | MEAN | 36.94 | 16.48 | 6.78 | 13.68 | 26.48 | 4.00 | 4.33 | 37.84 | 26.90 | -1.78 | D1 |
| moss-reattr__split-fullemb | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.00 | 4.00 | 38.69 | 29.98 | 0.00 | D1 |
| moss-reattr__split-fullemb | 20260909-6 | 58.14 | 24.30 | 12.92 | 20.92 | 47.56 | 4.00 | 4.00 | 49.98 | 33.98 | -6.11 | D1 |
| moss-reattr__split-fullemb | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.00 | 5.00 | 24.86 | 16.74 | 0.00 | D1 |
| moss-reattr__split-fullemb | MEAN | 36.68 | 16.15 | 6.81 | 13.72 | 26.13 | 4.00 | 4.33 | 37.84 | 26.90 | -2.04 | D1 |

## R1 — all rows

| system | session | cpCER | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | DER | n_hyp_spk | n_ref_spk | CER_ovl | CER_nonovl | d_cpCER_vs_moss | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | 20260909-1 | 32.57 | 15.02 | 6.52 | 11.03 | 12.78 | 4.00 | 4.00 | 36.82 | 30.63 | 0.00 | R1 |
| moss_transcribe_diarize | 20260909-6 | 60.00 | 26.71 | 11.40 | 21.90 | 51.52 | 4.00 | 4.00 | 49.72 | 36.45 | 0.00 | R1 |
| moss_transcribe_diarize | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss_transcribe_diarize | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 | 35.66 | 26.43 | 0.00 | R1 |
| moss-reattr__centroid-m0.05 | 20260909-1 | 33.69 | 15.07 | 7.05 | 11.57 | 13.63 | 4.00 | 4.00 | 36.82 | 30.63 | 1.12 | R1 |
| moss-reattr__centroid-m0.05 | 20260909-6 | 58.10 | 25.10 | 11.25 | 21.75 | 50.48 | 4.00 | 4.00 | 49.72 | 36.45 | -1.91 | R1 |
| moss-reattr__centroid-m0.05 | 20260915-6 | 22.45 | 7.29 | 4.69 | 10.47 | 24.61 | 5.00 | 5.00 | 20.44 | 12.22 | 1.53 | R1 |
| moss-reattr__centroid-m0.05 | MEAN | 38.08 | 15.82 | 7.66 | 14.59 | 29.57 | 4.33 | 4.33 | 35.66 | 26.43 | 0.25 | R1 |
| moss-reattr__centroid-m0.05-campp | 20260909-1 | 33.37 | 15.02 | 6.92 | 11.43 | 13.72 | 4.00 | 4.00 | 36.82 | 30.63 | 0.80 | R1 |
| moss-reattr__centroid-m0.05-campp | 20260909-6 | 57.95 | 26.04 | 10.70 | 21.20 | 50.39 | 4.00 | 4.00 | 49.72 | 36.45 | -2.06 | R1 |
| moss-reattr__centroid-m0.05-campp | 20260915-6 | 22.47 | 7.27 | 4.71 | 10.49 | 24.60 | 5.00 | 5.00 | 20.44 | 12.22 | 1.55 | R1 |
| moss-reattr__centroid-m0.05-campp | MEAN | 37.93 | 16.11 | 7.45 | 14.37 | 29.57 | 4.33 | 4.33 | 35.66 | 26.43 | 0.10 | R1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260909-1 | 33.38 | 15.03 | 6.92 | 11.43 | 13.74 | 4.00 | 4.00 | 36.82 | 30.63 | 0.81 | R1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260909-6 | 59.10 | 26.49 | 11.06 | 21.56 | 51.11 | 4.00 | 4.00 | 49.72 | 36.45 | -0.90 | R1 |
| moss-reattr__centroid-m0.05-campp-fullemb | 20260915-6 | 23.38 | 7.02 | 5.30 | 11.07 | 24.86 | 5.00 | 5.00 | 20.44 | 12.22 | 2.46 | R1 |
| moss-reattr__centroid-m0.05-campp-fullemb | MEAN | 38.62 | 16.18 | 7.76 | 14.69 | 29.90 | 4.33 | 4.33 | 35.66 | 26.43 | 0.79 | R1 |
| moss-reattr__centroid-m0.05-fullemb | 20260909-1 | 33.77 | 15.04 | 7.10 | 11.62 | 13.74 | 4.00 | 4.00 | 36.82 | 30.63 | 1.20 | R1 |
| moss-reattr__centroid-m0.05-fullemb | 20260909-6 | 57.91 | 24.06 | 11.67 | 22.17 | 50.12 | 4.00 | 4.00 | 49.72 | 36.45 | -2.10 | R1 |
| moss-reattr__centroid-m0.05-fullemb | 20260915-6 | 22.96 | 7.12 | 5.03 | 10.80 | 24.77 | 5.00 | 5.00 | 20.44 | 12.22 | 2.04 | R1 |
| moss-reattr__centroid-m0.05-fullemb | MEAN | 38.21 | 15.41 | 7.94 | 14.86 | 29.54 | 4.33 | 4.33 | 35.66 | 26.43 | 0.38 | R1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260909-1 | 32.55 | 14.86 | 6.59 | 11.10 | 12.69 | 4.00 | 4.00 | 36.82 | 30.63 | -0.03 | R1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260909-6 | 55.96 | 24.73 | 10.36 | 20.86 | 49.19 | 4.00 | 4.00 | 49.72 | 36.45 | -4.04 | R1 |
| moss-reattr__centroid-m0.05-nonovlonly | 20260915-6 | 20.96 | 8.19 | 3.50 | 9.27 | 22.70 | 5.00 | 5.00 | 20.44 | 12.22 | 0.04 | R1 |
| moss-reattr__centroid-m0.05-nonovlonly | MEAN | 36.49 | 15.93 | 6.82 | 13.74 | 28.19 | 4.33 | 4.33 | 35.66 | 26.43 | -1.34 | R1 |
| moss-reattr__centroid-m0.10 | 20260909-1 | 33.47 | 14.83 | 7.06 | 11.58 | 13.42 | 4.00 | 4.00 | 36.82 | 30.63 | 0.90 | R1 |
| moss-reattr__centroid-m0.10 | 20260909-6 | 58.08 | 24.08 | 11.75 | 22.25 | 50.51 | 4.00 | 4.00 | 49.72 | 36.45 | -1.92 | R1 |
| moss-reattr__centroid-m0.10 | 20260915-6 | 22.51 | 7.28 | 4.73 | 10.50 | 24.48 | 5.00 | 5.00 | 20.44 | 12.22 | 1.59 | R1 |
| moss-reattr__centroid-m0.10 | MEAN | 38.02 | 15.40 | 7.85 | 14.78 | 29.47 | 4.33 | 4.33 | 35.66 | 26.43 | 0.19 | R1 |
| moss-reattr__centroid-m0.10-campp | 20260909-1 | 33.00 | 14.96 | 6.76 | 11.27 | 13.28 | 4.00 | 4.00 | 36.82 | 30.63 | 0.42 | R1 |
| moss-reattr__centroid-m0.10-campp | 20260909-6 | 59.43 | 24.39 | 12.27 | 22.77 | 51.31 | 4.00 | 4.00 | 49.72 | 36.45 | -0.57 | R1 |
| moss-reattr__centroid-m0.10-campp | 20260915-6 | 22.38 | 7.30 | 4.65 | 10.42 | 24.40 | 5.00 | 5.00 | 20.44 | 12.22 | 1.46 | R1 |
| moss-reattr__centroid-m0.10-campp | MEAN | 38.27 | 15.55 | 7.89 | 14.82 | 29.66 | 4.33 | 4.33 | 35.66 | 26.43 | 0.44 | R1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260909-1 | 33.16 | 14.96 | 6.84 | 11.35 | 13.50 | 4.00 | 4.00 | 36.82 | 30.63 | 0.58 | R1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260909-6 | 59.85 | 26.07 | 11.64 | 22.14 | 51.21 | 4.00 | 4.00 | 49.72 | 36.45 | -0.15 | R1 |
| moss-reattr__centroid-m0.10-campp-fullemb | 20260915-6 | 23.25 | 7.05 | 5.21 | 10.98 | 24.67 | 5.00 | 5.00 | 20.44 | 12.22 | 2.33 | R1 |
| moss-reattr__centroid-m0.10-campp-fullemb | MEAN | 38.75 | 16.03 | 7.90 | 14.83 | 29.79 | 4.33 | 4.33 | 35.66 | 26.43 | 0.92 | R1 |
| moss-reattr__centroid-m0.10-fullemb | 20260909-1 | 33.36 | 14.85 | 7.00 | 11.51 | 13.32 | 4.00 | 4.00 | 36.82 | 30.63 | 0.78 | R1 |
| moss-reattr__centroid-m0.10-fullemb | 20260909-6 | 58.38 | 23.29 | 12.30 | 22.80 | 50.55 | 4.00 | 4.00 | 49.72 | 36.45 | -1.62 | R1 |
| moss-reattr__centroid-m0.10-fullemb | 20260915-6 | 23.02 | 7.10 | 5.07 | 10.85 | 24.66 | 5.00 | 5.00 | 20.44 | 12.22 | 2.10 | R1 |
| moss-reattr__centroid-m0.10-fullemb | MEAN | 38.25 | 15.08 | 8.12 | 15.05 | 29.51 | 4.33 | 4.33 | 35.66 | 26.43 | 0.42 | R1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260909-1 | 32.55 | 14.86 | 6.59 | 11.10 | 12.69 | 4.00 | 4.00 | 36.82 | 30.63 | -0.03 | R1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260909-6 | 57.16 | 23.31 | 11.67 | 22.17 | 49.76 | 4.00 | 4.00 | 49.72 | 36.45 | -2.85 | R1 |
| moss-reattr__centroid-m0.10-nonovlonly | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__centroid-m0.10-nonovlonly | MEAN | 36.87 | 15.46 | 7.24 | 14.17 | 28.37 | 4.33 | 4.33 | 35.66 | 26.43 | -0.96 | R1 |
| moss-reattr__centroid-m0.15 | 20260909-1 | 33.20 | 14.87 | 6.90 | 11.42 | 13.19 | 4.00 | 4.00 | 36.82 | 30.63 | 0.62 | R1 |
| moss-reattr__centroid-m0.15 | 20260909-6 | 59.29 | 25.51 | 11.64 | 22.14 | 50.96 | 4.00 | 4.00 | 49.72 | 36.45 | -0.71 | R1 |
| moss-reattr__centroid-m0.15 | 20260915-6 | 22.39 | 7.21 | 4.70 | 10.48 | 24.36 | 5.00 | 5.00 | 20.44 | 12.22 | 1.47 | R1 |
| moss-reattr__centroid-m0.15 | MEAN | 38.29 | 15.86 | 7.75 | 14.68 | 29.50 | 4.33 | 4.33 | 35.66 | 26.43 | 0.46 | R1 |
| moss-reattr__centroid-m0.15-campp | 20260909-1 | 32.93 | 14.82 | 6.80 | 11.31 | 13.12 | 4.00 | 4.00 | 36.82 | 30.63 | 0.36 | R1 |
| moss-reattr__centroid-m0.15-campp | 20260909-6 | 59.92 | 26.49 | 11.47 | 21.97 | 51.68 | 4.00 | 4.00 | 49.72 | 36.45 | -0.08 | R1 |
| moss-reattr__centroid-m0.15-campp | 20260915-6 | 22.19 | 7.30 | 4.56 | 10.33 | 24.17 | 5.00 | 5.00 | 20.44 | 12.22 | 1.27 | R1 |
| moss-reattr__centroid-m0.15-campp | MEAN | 38.35 | 16.20 | 7.61 | 14.54 | 29.66 | 4.33 | 4.33 | 35.66 | 26.43 | 0.52 | R1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260909-1 | 33.12 | 14.95 | 6.83 | 11.34 | 13.35 | 4.00 | 4.00 | 36.82 | 30.63 | 0.54 | R1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260909-6 | 59.89 | 26.27 | 11.56 | 22.06 | 51.42 | 4.00 | 4.00 | 49.72 | 36.45 | -0.11 | R1 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20260915-6 | 22.52 | 7.21 | 4.77 | 10.54 | 24.27 | 5.00 | 5.00 | 20.44 | 12.22 | 1.60 | R1 |
| moss-reattr__centroid-m0.15-campp-fullemb | MEAN | 38.51 | 16.14 | 7.72 | 14.65 | 29.68 | 4.33 | 4.33 | 35.66 | 26.43 | 0.68 | R1 |
| moss-reattr__centroid-m0.15-fullemb | 20260909-1 | 33.04 | 14.90 | 6.81 | 11.33 | 13.13 | 4.00 | 4.00 | 36.82 | 30.63 | 0.46 | R1 |
| moss-reattr__centroid-m0.15-fullemb | 20260909-6 | 59.39 | 25.41 | 11.74 | 22.24 | 50.93 | 4.00 | 4.00 | 49.72 | 36.45 | -0.61 | R1 |
| moss-reattr__centroid-m0.15-fullemb | 20260915-6 | 22.84 | 7.01 | 5.03 | 10.80 | 24.51 | 5.00 | 5.00 | 20.44 | 12.22 | 1.92 | R1 |
| moss-reattr__centroid-m0.15-fullemb | MEAN | 38.42 | 15.77 | 7.86 | 14.79 | 29.52 | 4.33 | 4.33 | 35.66 | 26.43 | 0.59 | R1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260909-1 | 32.55 | 14.86 | 6.59 | 11.10 | 12.69 | 4.00 | 4.00 | 36.82 | 30.63 | -0.03 | R1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260909-6 | 59.01 | 25.79 | 11.36 | 21.86 | 50.59 | 4.00 | 4.00 | 49.72 | 36.45 | -0.99 | R1 |
| moss-reattr__centroid-m0.15-nonovlonly | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__centroid-m0.15-nonovlonly | MEAN | 37.49 | 16.28 | 7.14 | 14.07 | 28.65 | 4.33 | 4.33 | 35.66 | 26.43 | -0.34 | R1 |
| moss-reattr__merge-t0.6 | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.6 | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.6 | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.6 | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.6-campp | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.6-campp | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.6-campp | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.6-campp | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.6-campp-fullemb | 20260915-6 | 27.61 | 4.23 | 8.81 | 14.58 | 24.75 | 2.00 | 5.00 | 20.44 | 12.22 | 6.69 | R1 |
| moss-reattr__merge-t0.6-campp-fullemb | MEAN | 64.92 | 7.99 | 25.00 | 31.93 | 39.08 | 2.00 | 4.33 | 35.66 | 26.43 | 27.08 | R1 |
| moss-reattr__merge-t0.6-fullemb | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.6-fullemb | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.6-fullemb | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.6-fullemb | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.7 | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.7 | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.7 | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.7 | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__merge-t0.7-campp | 20260909-1 | 32.57 | 15.02 | 6.52 | 11.03 | 12.78 | 4.00 | 4.00 | 36.82 | 30.63 | 0.00 | R1 |
| moss-reattr__merge-t0.7-campp | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.7-campp | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.7-campp | MEAN | 60.69 | 8.32 | 22.72 | 29.65 | 37.18 | 3.00 | 4.33 | 35.66 | 26.43 | 22.86 | R1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260909-1 | 32.57 | 15.02 | 6.52 | 11.03 | 12.78 | 4.00 | 4.00 | 36.82 | 30.63 | 0.00 | R1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.7-campp-fullemb | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.7-campp-fullemb | MEAN | 60.69 | 8.32 | 22.72 | 29.65 | 37.18 | 3.00 | 4.33 | 35.66 | 26.43 | 22.86 | R1 |
| moss-reattr__merge-t0.7-fullemb | 20260909-1 | 32.60 | 14.91 | 6.59 | 11.10 | 12.42 | 3.00 | 4.00 | 36.82 | 30.63 | 0.03 | R1 |
| moss-reattr__merge-t0.7-fullemb | 20260909-6 | 134.54 | 4.82 | 59.61 | 70.11 | 80.07 | 1.00 | 4.00 | 49.72 | 36.45 | 74.53 | R1 |
| moss-reattr__merge-t0.7-fullemb | 20260915-6 | 14.97 | 5.12 | 2.04 | 7.81 | 18.68 | 4.00 | 5.00 | 20.44 | 12.22 | -5.95 | R1 |
| moss-reattr__merge-t0.7-fullemb | MEAN | 60.70 | 8.28 | 22.74 | 29.67 | 37.06 | 2.67 | 4.33 | 35.66 | 26.43 | 22.87 | R1 |
| moss-reattr__recluster-k | 20260909-1 | 40.27 | 14.09 | 10.84 | 15.35 | 17.83 | 4.00 | 4.00 | 36.82 | 30.63 | 7.70 | R1 |
| moss-reattr__recluster-k | 20260909-6 | 134.11 | 4.83 | 59.39 | 69.89 | 79.95 | 4.00 | 4.00 | 49.72 | 36.45 | 74.11 | R1 |
| moss-reattr__recluster-k | 20260915-6 | 26.64 | 3.68 | 8.59 | 14.37 | 25.58 | 5.00 | 5.00 | 20.44 | 12.22 | 5.72 | R1 |
| moss-reattr__recluster-k | MEAN | 67.01 | 7.53 | 26.27 | 33.20 | 41.12 | 4.33 | 4.33 | 35.66 | 26.43 | 29.18 | R1 |
| moss-reattr__recluster-k-campp | 20260909-1 | 75.89 | 12.36 | 29.50 | 34.02 | 42.65 | 4.00 | 4.00 | 36.82 | 30.63 | 43.31 | R1 |
| moss-reattr__recluster-k-campp | 20260909-6 | 134.29 | 4.85 | 59.47 | 69.97 | 79.92 | 4.00 | 4.00 | 49.72 | 36.45 | 74.29 | R1 |
| moss-reattr__recluster-k-campp | 20260915-6 | 42.56 | 2.49 | 17.15 | 22.92 | 32.88 | 5.00 | 5.00 | 20.44 | 12.22 | 21.64 | R1 |
| moss-reattr__recluster-k-campp | MEAN | 84.25 | 6.57 | 35.37 | 42.30 | 51.82 | 4.33 | 4.33 | 35.66 | 26.43 | 46.41 | R1 |
| moss-reattr__recluster-k-campp-fullemb | 20260909-1 | 75.94 | 12.36 | 29.53 | 34.05 | 42.72 | 4.00 | 4.00 | 36.82 | 30.63 | 43.37 | R1 |
| moss-reattr__recluster-k-campp-fullemb | 20260909-6 | 133.77 | 4.85 | 59.21 | 69.71 | 80.05 | 4.00 | 4.00 | 49.72 | 36.45 | 73.77 | R1 |
| moss-reattr__recluster-k-campp-fullemb | 20260915-6 | 42.47 | 2.49 | 17.10 | 22.88 | 32.78 | 5.00 | 5.00 | 20.44 | 12.22 | 21.55 | R1 |
| moss-reattr__recluster-k-campp-fullemb | MEAN | 84.06 | 6.57 | 35.28 | 42.21 | 51.85 | 4.33 | 4.33 | 35.66 | 26.43 | 46.23 | R1 |
| moss-reattr__recluster-k-fullemb | 20260909-1 | 76.07 | 12.34 | 29.61 | 34.13 | 42.77 | 4.00 | 4.00 | 36.82 | 30.63 | 43.50 | R1 |
| moss-reattr__recluster-k-fullemb | 20260909-6 | 134.17 | 4.92 | 59.38 | 69.88 | 79.88 | 4.00 | 4.00 | 49.72 | 36.45 | 74.17 | R1 |
| moss-reattr__recluster-k-fullemb | 20260915-6 | 42.59 | 2.42 | 17.20 | 22.97 | 32.84 | 5.00 | 5.00 | 20.44 | 12.22 | 21.67 | R1 |
| moss-reattr__recluster-k-fullemb | MEAN | 84.28 | 6.56 | 35.40 | 42.32 | 51.83 | 4.33 | 4.33 | 35.66 | 26.43 | 46.45 | R1 |
| moss-reattr__recluster-thr0.5 | 20260909-1 | 51.69 | 11.41 | 17.89 | 22.40 | 23.36 | 164.00 | 4.00 | 36.82 | 30.63 | 19.12 | R1 |
| moss-reattr__recluster-thr0.5 | 20260909-6 | 122.43 | 4.64 | 53.64 | 64.14 | 80.68 | 453.00 | 4.00 | 49.72 | 36.45 | 62.43 | R1 |
| moss-reattr__recluster-thr0.5 | 20260915-6 | 22.81 | 3.87 | 6.59 | 12.36 | 24.29 | 94.00 | 5.00 | 20.44 | 12.22 | 1.89 | R1 |
| moss-reattr__recluster-thr0.5 | MEAN | 65.64 | 6.64 | 26.04 | 32.97 | 42.78 | 237.00 | 4.33 | 35.66 | 26.43 | 27.81 | R1 |
| moss-reattr__recluster-thr0.5-campp | 20260909-1 | 55.53 | 10.60 | 20.21 | 24.72 | 25.66 | 168.00 | 4.00 | 36.82 | 30.63 | 22.96 | R1 |
| moss-reattr__recluster-thr0.5-campp | 20260909-6 | 124.31 | 5.05 | 54.38 | 64.88 | 82.30 | 485.00 | 4.00 | 49.72 | 36.45 | 64.31 | R1 |
| moss-reattr__recluster-thr0.5-campp | 20260915-6 | 24.14 | 3.74 | 7.32 | 13.09 | 25.10 | 104.00 | 5.00 | 20.44 | 12.22 | 3.22 | R1 |
| moss-reattr__recluster-thr0.5-campp | MEAN | 67.99 | 6.46 | 27.30 | 34.23 | 44.35 | 252.33 | 4.33 | 35.66 | 26.43 | 30.16 | R1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260909-1 | 50.94 | 11.37 | 17.53 | 22.04 | 23.71 | 133.00 | 4.00 | 36.82 | 30.63 | 18.36 | R1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260909-6 | 117.23 | 7.26 | 49.73 | 60.23 | 79.54 | 370.00 | 4.00 | 49.72 | 36.45 | 57.22 | R1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 20260915-6 | 24.86 | 3.70 | 7.70 | 13.47 | 25.26 | 103.00 | 5.00 | 20.44 | 12.22 | 3.94 | R1 |
| moss-reattr__recluster-thr0.5-campp-fullemb | MEAN | 64.34 | 7.44 | 24.99 | 31.91 | 42.84 | 202.00 | 4.33 | 35.66 | 26.43 | 26.51 | R1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260909-1 | 48.79 | 11.92 | 16.17 | 20.69 | 22.22 | 143.00 | 4.00 | 36.82 | 30.63 | 16.21 | R1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260909-6 | 116.83 | 6.75 | 49.79 | 60.29 | 78.92 | 358.00 | 4.00 | 49.72 | 36.45 | 56.83 | R1 |
| moss-reattr__recluster-thr0.5-fullemb | 20260915-6 | 23.09 | 3.83 | 6.74 | 12.52 | 24.30 | 89.00 | 5.00 | 20.44 | 12.22 | 2.17 | R1 |
| moss-reattr__recluster-thr0.5-fullemb | MEAN | 62.90 | 7.50 | 24.24 | 31.16 | 41.81 | 196.67 | 4.33 | 35.66 | 26.43 | 25.07 | R1 |
| moss-reattr__recluster-thr0.6 | 20260909-1 | 38.81 | 13.19 | 10.56 | 15.07 | 16.54 | 84.00 | 4.00 | 36.82 | 30.63 | 6.24 | R1 |
| moss-reattr__recluster-thr0.6 | 20260909-6 | 99.96 | 9.00 | 40.23 | 50.73 | 70.44 | 219.00 | 4.00 | 49.72 | 36.45 | 39.96 | R1 |
| moss-reattr__recluster-thr0.6 | 20260915-6 | 21.51 | 4.07 | 5.84 | 11.61 | 23.69 | 55.00 | 5.00 | 20.44 | 12.22 | 0.59 | R1 |
| moss-reattr__recluster-thr0.6 | MEAN | 53.43 | 8.75 | 18.87 | 25.80 | 36.89 | 119.33 | 4.33 | 35.66 | 26.43 | 15.60 | R1 |
| moss-reattr__recluster-thr0.6-campp | 20260909-1 | 40.50 | 12.72 | 11.63 | 16.15 | 17.58 | 86.00 | 4.00 | 36.82 | 30.63 | 7.93 | R1 |
| moss-reattr__recluster-thr0.6-campp | 20260909-6 | 103.39 | 9.57 | 41.66 | 52.16 | 72.00 | 251.00 | 4.00 | 49.72 | 36.45 | 43.39 | R1 |
| moss-reattr__recluster-thr0.6-campp | 20260915-6 | 22.49 | 4.08 | 6.32 | 12.09 | 24.37 | 65.00 | 5.00 | 20.44 | 12.22 | 1.58 | R1 |
| moss-reattr__recluster-thr0.6-campp | MEAN | 55.46 | 8.79 | 19.87 | 26.80 | 37.98 | 134.00 | 4.33 | 35.66 | 26.43 | 17.63 | R1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260909-1 | 40.03 | 13.34 | 11.09 | 15.60 | 17.53 | 68.00 | 4.00 | 36.82 | 30.63 | 7.46 | R1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260909-6 | 113.89 | 18.82 | 42.29 | 52.78 | 80.52 | 168.00 | 4.00 | 49.72 | 36.45 | 53.89 | R1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 20260915-6 | 23.62 | 3.83 | 7.01 | 12.78 | 24.62 | 55.00 | 5.00 | 20.44 | 12.22 | 2.70 | R1 |
| moss-reattr__recluster-thr0.6-campp-fullemb | MEAN | 59.18 | 12.00 | 20.13 | 27.06 | 40.89 | 97.00 | 4.33 | 35.66 | 26.43 | 21.35 | R1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260909-1 | 37.26 | 13.60 | 9.57 | 14.09 | 16.01 | 73.00 | 4.00 | 36.82 | 30.63 | 4.69 | R1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260909-6 | 88.37 | 13.32 | 32.28 | 42.78 | 65.41 | 164.00 | 4.00 | 49.72 | 36.45 | 28.37 | R1 |
| moss-reattr__recluster-thr0.6-fullemb | 20260915-6 | 22.03 | 3.91 | 6.17 | 11.95 | 23.79 | 49.00 | 5.00 | 20.44 | 12.22 | 1.11 | R1 |
| moss-reattr__recluster-thr0.6-fullemb | MEAN | 49.22 | 10.28 | 16.01 | 22.94 | 35.07 | 95.33 | 4.33 | 35.66 | 26.43 | 11.39 | R1 |
| moss-reattr__recluster-thr0.7 | 20260909-1 | 37.37 | 14.55 | 9.15 | 13.66 | 16.09 | 33.00 | 4.00 | 36.82 | 30.63 | 4.79 | R1 |
| moss-reattr__recluster-thr0.7 | 20260909-6 | 117.47 | 11.07 | 47.95 | 58.45 | 75.13 | 66.00 | 4.00 | 49.72 | 36.45 | 57.47 | R1 |
| moss-reattr__recluster-thr0.7 | 20260915-6 | 18.97 | 4.47 | 4.37 | 10.14 | 22.59 | 23.00 | 5.00 | 20.44 | 12.22 | -1.95 | R1 |
| moss-reattr__recluster-thr0.7 | MEAN | 57.94 | 10.03 | 20.49 | 27.42 | 37.94 | 40.67 | 4.33 | 35.66 | 26.43 | 20.11 | R1 |
| moss-reattr__recluster-thr0.7-campp | 20260909-1 | 37.15 | 15.70 | 8.47 | 12.99 | 17.05 | 35.00 | 4.00 | 36.82 | 30.63 | 4.58 | R1 |
| moss-reattr__recluster-thr0.7-campp | 20260909-6 | 123.18 | 9.67 | 51.50 | 62.00 | 80.00 | 92.00 | 4.00 | 49.72 | 36.45 | 63.18 | R1 |
| moss-reattr__recluster-thr0.7-campp | 20260915-6 | 28.00 | 3.58 | 9.32 | 15.10 | 26.51 | 27.00 | 5.00 | 20.44 | 12.22 | 7.08 | R1 |
| moss-reattr__recluster-thr0.7-campp | MEAN | 62.78 | 9.65 | 23.10 | 30.03 | 41.18 | 51.33 | 4.33 | 35.66 | 26.43 | 24.95 | R1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260909-1 | 38.28 | 15.36 | 9.20 | 13.72 | 17.09 | 22.00 | 4.00 | 36.82 | 30.63 | 5.71 | R1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260909-6 | 130.06 | 6.36 | 56.60 | 67.10 | 79.95 | 59.00 | 4.00 | 49.72 | 36.45 | 70.05 | R1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 20260915-6 | 27.76 | 4.23 | 8.88 | 14.65 | 26.82 | 25.00 | 5.00 | 20.44 | 12.22 | 6.84 | R1 |
| moss-reattr__recluster-thr0.7-campp-fullemb | MEAN | 65.37 | 8.65 | 24.89 | 31.82 | 41.28 | 35.33 | 4.33 | 35.66 | 26.43 | 27.53 | R1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260909-1 | 36.04 | 14.95 | 8.29 | 12.80 | 15.73 | 25.00 | 4.00 | 36.82 | 30.63 | 3.47 | R1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260909-6 | 131.16 | 6.56 | 57.05 | 67.55 | 80.76 | 55.00 | 4.00 | 49.72 | 36.45 | 71.16 | R1 |
| moss-reattr__recluster-thr0.7-fullemb | 20260915-6 | 20.10 | 4.37 | 4.98 | 10.75 | 22.90 | 20.00 | 5.00 | 20.44 | 12.22 | -0.82 | R1 |
| moss-reattr__recluster-thr0.7-fullemb | MEAN | 62.43 | 8.63 | 23.44 | 30.37 | 39.80 | 33.33 | 4.33 | 35.66 | 26.43 | 24.60 | R1 |
| moss-reattr__recluster-thr0.8 | 20260909-1 | 40.22 | 14.09 | 10.81 | 15.32 | 17.87 | 6.00 | 4.00 | 36.82 | 30.63 | 7.65 | R1 |
| moss-reattr__recluster-thr0.8 | 20260909-6 | 133.22 | 5.24 | 58.74 | 69.24 | 79.56 | 17.00 | 4.00 | 49.72 | 36.45 | 73.21 | R1 |
| moss-reattr__recluster-thr0.8 | 20260915-6 | 27.12 | 3.57 | 8.89 | 14.66 | 25.95 | 10.00 | 5.00 | 20.44 | 12.22 | 6.21 | R1 |
| moss-reattr__recluster-thr0.8 | MEAN | 66.85 | 7.63 | 26.14 | 33.07 | 41.13 | 11.00 | 4.33 | 35.66 | 26.43 | 29.02 | R1 |
| moss-reattr__recluster-thr0.8-campp | 20260909-1 | 75.75 | 12.79 | 29.23 | 33.74 | 42.72 | 11.00 | 4.00 | 36.82 | 30.63 | 43.18 | R1 |
| moss-reattr__recluster-thr0.8-campp | 20260909-6 | 132.51 | 5.27 | 58.37 | 68.87 | 80.50 | 29.00 | 4.00 | 49.72 | 36.45 | 72.50 | R1 |
| moss-reattr__recluster-thr0.8-campp | 20260915-6 | 28.55 | 4.28 | 9.25 | 15.02 | 26.65 | 8.00 | 5.00 | 20.44 | 12.22 | 7.63 | R1 |
| moss-reattr__recluster-thr0.8-campp | MEAN | 78.94 | 7.45 | 32.28 | 39.21 | 49.96 | 16.00 | 4.33 | 35.66 | 26.43 | 41.11 | R1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260909-1 | 75.94 | 12.39 | 29.52 | 34.03 | 42.71 | 7.00 | 4.00 | 36.82 | 30.63 | 43.37 | R1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260909-6 | 133.45 | 4.85 | 59.05 | 69.55 | 79.92 | 16.00 | 4.00 | 49.72 | 36.45 | 73.44 | R1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 20260915-6 | 42.48 | 2.51 | 17.10 | 22.88 | 32.83 | 10.00 | 5.00 | 20.44 | 12.22 | 21.56 | R1 |
| moss-reattr__recluster-thr0.8-campp-fullemb | MEAN | 83.96 | 6.58 | 35.22 | 42.15 | 51.82 | 11.00 | 4.33 | 35.66 | 26.43 | 46.13 | R1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260909-1 | 75.85 | 12.46 | 29.44 | 33.95 | 42.87 | 5.00 | 4.00 | 36.82 | 30.63 | 43.27 | R1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260909-6 | 133.69 | 4.93 | 59.13 | 69.63 | 79.85 | 7.00 | 4.00 | 49.72 | 36.45 | 73.69 | R1 |
| moss-reattr__recluster-thr0.8-fullemb | 20260915-6 | 42.45 | 2.56 | 17.06 | 22.83 | 32.81 | 9.00 | 5.00 | 20.44 | 12.22 | 21.53 | R1 |
| moss-reattr__recluster-thr0.8-fullemb | MEAN | 84.00 | 6.65 | 35.21 | 42.14 | 51.84 | 7.00 | 4.33 | 35.66 | 26.43 | 46.17 | R1 |
| moss-reattr__split | 20260909-1 | 32.93 | 15.38 | 6.52 | 11.03 | 13.51 | 4.00 | 4.00 | 36.82 | 30.63 | 0.36 | R1 |
| moss-reattr__split | 20260909-6 | 60.00 | 26.71 | 11.40 | 21.90 | 51.52 | 4.00 | 4.00 | 49.72 | 36.45 | 0.00 | R1 |
| moss-reattr__split | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split | MEAN | 37.95 | 16.76 | 7.13 | 14.06 | 29.23 | 4.33 | 4.33 | 35.66 | 26.43 | 0.12 | R1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-1 | 32.80 | 15.08 | 6.60 | 11.11 | 13.27 | 4.00 | 4.00 | 36.82 | 30.63 | 0.23 | R1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-6 | 55.96 | 24.73 | 10.36 | 20.86 | 49.19 | 4.00 | 4.00 | 49.72 | 36.45 | -4.04 | R1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260915-6 | 20.96 | 8.19 | 3.50 | 9.27 | 22.70 | 5.00 | 5.00 | 20.44 | 12.22 | 0.04 | R1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 36.57 | 16.00 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 | 35.66 | 26.43 | -1.26 | R1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260909-1 | 32.80 | 15.08 | 6.60 | 11.11 | 13.27 | 4.00 | 4.00 | 36.82 | 30.63 | 0.23 | R1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260909-6 | 57.16 | 23.31 | 11.67 | 22.17 | 49.76 | 4.00 | 4.00 | 49.72 | 36.45 | -2.85 | R1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | MEAN | 36.96 | 15.53 | 7.25 | 14.18 | 28.57 | 4.33 | 4.33 | 35.66 | 26.43 | -0.87 | R1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260909-1 | 32.80 | 15.08 | 6.60 | 11.11 | 13.27 | 4.00 | 4.00 | 36.82 | 30.63 | 0.23 | R1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260909-6 | 59.01 | 25.79 | 11.36 | 21.86 | 50.59 | 4.00 | 4.00 | 49.72 | 36.45 | -0.99 | R1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split+centroid-m0.15-nonovlonly | MEAN | 37.58 | 16.36 | 7.14 | 14.07 | 28.84 | 4.33 | 4.33 | 35.66 | 26.43 | -0.26 | R1 |
| moss-reattr__split-campp | 20260909-1 | 32.44 | 16.27 | 5.83 | 10.34 | 13.91 | 4.00 | 4.00 | 36.82 | 30.63 | -0.13 | R1 |
| moss-reattr__split-campp | 20260909-6 | 60.00 | 26.71 | 11.40 | 21.90 | 51.52 | 4.00 | 4.00 | 49.72 | 36.45 | 0.00 | R1 |
| moss-reattr__split-campp | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split-campp | MEAN | 37.79 | 17.05 | 6.90 | 13.83 | 29.36 | 4.33 | 4.33 | 35.66 | 26.43 | -0.04 | R1 |
| moss-reattr__split-campp-fullemb | 20260909-1 | 32.68 | 16.74 | 5.71 | 10.22 | 14.30 | 4.00 | 4.00 | 36.82 | 30.63 | 0.11 | R1 |
| moss-reattr__split-campp-fullemb | 20260909-6 | 60.00 | 26.71 | 11.40 | 21.90 | 51.52 | 4.00 | 4.00 | 49.72 | 36.45 | 0.00 | R1 |
| moss-reattr__split-campp-fullemb | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split-campp-fullemb | MEAN | 37.87 | 17.21 | 6.86 | 13.79 | 29.50 | 4.33 | 4.33 | 35.66 | 26.43 | 0.04 | R1 |
| moss-reattr__split-fullemb | 20260909-1 | 32.61 | 14.92 | 6.59 | 11.10 | 12.50 | 4.00 | 4.00 | 36.82 | 30.63 | 0.04 | R1 |
| moss-reattr__split-fullemb | 20260909-6 | 60.00 | 26.71 | 11.40 | 21.90 | 51.52 | 4.00 | 4.00 | 49.72 | 36.45 | 0.00 | R1 |
| moss-reattr__split-fullemb | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.00 | 5.00 | 20.44 | 12.22 | 0.00 | R1 |
| moss-reattr__split-fullemb | MEAN | 37.84 | 16.61 | 7.15 | 14.08 | 28.90 | 4.33 | 4.33 | 35.66 | 26.43 | 0.01 | R1 |

## Leave-one-session-out selection (HONEST; chosen on the other 2 sessions, same device)

Per family: choose the family's parameter on 2 sessions; `ANY` chooses among all variants AND the unchanged MOSS output.

| family | device | CV_cpCER | MOSS | selected | delta_vs_MOSS |
|---|---|---|---|---|---|
| centroid | D1 | 38.54 | 38.72 | 20260909-1:centroid-m0.05; 20260909-6:centroid-m0.15; 20260915-6:centroid-m0.05 | -0.18 |
| centroid | R1 | 38.50 | 37.83 | 20260909-1:centroid-m0.05; 20260909-6:centroid-m0.15; 20260915-6:centroid-m0.10 | 0.66 |
| recluster-k | D1 | 86.05 | 38.72 | 20260909-1:recluster-k; 20260909-6:recluster-k; 20260915-6:recluster-k | 47.33 |
| recluster-k | R1 | 67.01 | 37.83 | 20260909-1:recluster-k; 20260909-6:recluster-k; 20260915-6:recluster-k | 29.18 |
| recluster-thr | D1 | 56.74 | 38.72 | 20260909-1:recluster-thr0.6; 20260909-6:recluster-thr0.7; 20260915-6:recluster-thr0.6 | 18.02 |
| recluster-thr | R1 | 59.27 | 37.83 | 20260909-1:recluster-thr0.6; 20260909-6:recluster-thr0.7; 20260915-6:recluster-thr0.6 | 21.43 |
| merge | D1 | 63.98 | 38.72 | 20260909-1:merge-t0.6; 20260909-6:merge-t0.7; 20260915-6:merge-t0.7 | 25.26 |
| merge | R1 | 60.70 | 37.83 | 20260909-1:merge-t0.6; 20260909-6:merge-t0.6; 20260915-6:merge-t0.6 | 22.87 |
| split | D1 | 36.51 | 38.72 | 20260909-1:split; 20260909-6:split; 20260915-6:split | -2.21 |
| split | R1 | 37.95 | 37.83 | 20260909-1:split; 20260909-6:split; 20260915-6:split | 0.12 |
| centroid-fullemb | D1 | 38.67 | 38.72 | 20260909-1:centroid-m0.05-fullemb; 20260909-6:centroid-m0.15-fullemb; 20260915-6:centroid-m0.05-fullemb | -0.06 |
| centroid-fullemb | R1 | 38.71 | 37.83 | 20260909-1:centroid-m0.05-fullemb; 20260909-6:centroid-m0.15-fullemb; 20260915-6:centroid-m0.05-fullemb | 0.87 |
| recluster-k-fullemb | D1 | 85.98 | 38.72 | 20260909-1:recluster-k-fullemb; 20260909-6:recluster-k-fullemb; 20260915-6:recluster-k-fullemb | 47.26 |
| recluster-k-fullemb | R1 | 84.28 | 37.83 | 20260909-1:recluster-k-fullemb; 20260909-6:recluster-k-fullemb; 20260915-6:recluster-k-fullemb | 46.45 |
| recluster-thr-fullemb | D1 | 58.93 | 38.72 | 20260909-1:recluster-thr0.6-fullemb; 20260909-6:recluster-thr0.7-fullemb; 20260915-6:recluster-thr0.6-fullemb | 20.21 |
| recluster-thr-fullemb | R1 | 63.48 | 37.83 | 20260909-1:recluster-thr0.6-fullemb; 20260909-6:recluster-thr0.7-fullemb; 20260915-6:recluster-thr0.6-fullemb | 25.65 |
| merge-fullemb | D1 | 63.98 | 38.72 | 20260909-1:merge-t0.6-fullemb; 20260909-6:merge-t0.6-fullemb; 20260915-6:merge-t0.6-fullemb | 25.26 |
| merge-fullemb | R1 | 60.70 | 37.83 | 20260909-1:merge-t0.6-fullemb; 20260909-6:merge-t0.6-fullemb; 20260915-6:merge-t0.6-fullemb | 22.87 |
| split-fullemb | D1 | 36.68 | 38.72 | 20260909-1:split-fullemb; 20260909-6:split-fullemb; 20260915-6:split-fullemb | -2.04 |
| split-fullemb | R1 | 37.84 | 37.83 | 20260909-1:split-fullemb; 20260909-6:split-fullemb; 20260915-6:split-fullemb | 0.01 |
| centroid-campp | D1 | 39.12 | 38.72 | 20260909-1:centroid-m0.05-campp; 20260909-6:centroid-m0.15-campp; 20260915-6:centroid-m0.05-campp | 0.39 |
| centroid-campp | R1 | 38.59 | 37.83 | 20260909-1:centroid-m0.05-campp; 20260909-6:centroid-m0.15-campp; 20260915-6:centroid-m0.05-campp | 0.76 |
| recluster-k-campp | D1 | 85.98 | 38.72 | 20260909-1:recluster-k-campp; 20260909-6:recluster-k-campp; 20260915-6:recluster-k-campp | 47.26 |
| recluster-k-campp | R1 | 84.25 | 37.83 | 20260909-1:recluster-k-campp; 20260909-6:recluster-k-campp; 20260915-6:recluster-k-campp | 46.41 |
| recluster-thr-campp | D1 | 68.41 | 38.72 | 20260909-1:recluster-thr0.5-campp; 20260909-6:recluster-thr0.7-campp; 20260915-6:recluster-thr0.5-campp | 29.69 |
| recluster-thr-campp | R1 | 55.46 | 37.83 | 20260909-1:recluster-thr0.6-campp; 20260909-6:recluster-thr0.6-campp; 20260915-6:recluster-thr0.6-campp | 17.63 |
| merge-campp | D1 | 63.98 | 38.72 | 20260909-1:merge-t0.6-campp; 20260909-6:merge-t0.6-campp; 20260915-6:merge-t0.6-campp | 25.26 |
| merge-campp | R1 | 60.70 | 37.83 | 20260909-1:merge-t0.6-campp; 20260909-6:merge-t0.7-campp; 20260915-6:merge-t0.7-campp | 22.87 |
| split-campp | D1 | 36.87 | 38.72 | 20260909-1:split-campp; 20260909-6:split-campp; 20260915-6:split-campp | -1.85 |
| split-campp | R1 | 37.79 | 37.83 | 20260909-1:split-campp; 20260909-6:split-campp; 20260915-6:split-campp | -0.04 |
| centroid-campp-fullemb | D1 | 39.17 | 38.72 | 20260909-1:centroid-m0.05-campp-fullemb; 20260909-6:centroid-m0.15-campp-fullemb; 20260915-6:centroid-m0.10-campp-fullemb | 0.44 |
| centroid-campp-fullemb | R1 | 38.80 | 37.83 | 20260909-1:centroid-m0.15-campp-fullemb; 20260909-6:centroid-m0.15-campp-fullemb; 20260915-6:centroid-m0.05-campp-fullemb | 0.97 |
| recluster-k-campp-fullemb | D1 | 86.14 | 38.72 | 20260909-1:recluster-k-campp-fullemb; 20260909-6:recluster-k-campp-fullemb; 20260915-6:recluster-k-campp-fullemb | 47.41 |
| recluster-k-campp-fullemb | R1 | 84.06 | 37.83 | 20260909-1:recluster-k-campp-fullemb; 20260909-6:recluster-k-campp-fullemb; 20260915-6:recluster-k-campp-fullemb | 46.23 |
| recluster-thr-campp-fullemb | D1 | 67.25 | 38.72 | 20260909-1:recluster-thr0.5-campp-fullemb; 20260909-6:recluster-thr0.6-campp-fullemb; 20260915-6:recluster-thr0.5-campp-fullemb | 28.53 |
| recluster-thr-campp-fullemb | R1 | 59.18 | 37.83 | 20260909-1:recluster-thr0.6-campp-fullemb; 20260909-6:recluster-thr0.6-campp-fullemb; 20260915-6:recluster-thr0.6-campp-fullemb | 21.35 |
| merge-campp-fullemb | D1 | 65.97 | 38.72 | 20260909-1:merge-t0.6-campp-fullemb; 20260909-6:merge-t0.7-campp-fullemb; 20260915-6:merge-t0.7-campp-fullemb | 27.25 |
| merge-campp-fullemb | R1 | 60.69 | 37.83 | 20260909-1:merge-t0.7-campp-fullemb; 20260909-6:merge-t0.7-campp-fullemb; 20260915-6:merge-t0.7-campp-fullemb | 22.86 |
| split-campp-fullemb | D1 | 36.94 | 38.72 | 20260909-1:split-campp-fullemb; 20260909-6:split-campp-fullemb; 20260915-6:split-campp-fullemb | -1.78 |
| split-campp-fullemb | R1 | 37.87 | 37.83 | 20260909-1:split-campp-fullemb; 20260909-6:split-campp-fullemb; 20260915-6:split-campp-fullemb | 0.04 |
| centroid-nonovlonly | D1 | 36.85 | 38.72 | 20260909-1:centroid-m0.05-nonovlonly; 20260909-6:centroid-m0.05-nonovlonly; 20260915-6:centroid-m0.05-nonovlonly | -1.88 |
| centroid-nonovlonly | R1 | 36.89 | 37.83 | 20260909-1:centroid-m0.05-nonovlonly; 20260909-6:centroid-m0.10-nonovlonly; 20260915-6:centroid-m0.05-nonovlonly | -0.94 |
| split+centroid-nonovlonly | D1 | 34.71 | 38.72 | 20260909-1:split+centroid-m0.05-nonovlonly; 20260909-6:split+centroid-m0.05-nonovlonly; 20260915-6:split+centroid-m0.05-nonovlonly | -4.01 |
| split+centroid-nonovlonly | R1 | 36.97 | 37.83 | 20260909-1:split+centroid-m0.05-nonovlonly; 20260909-6:split+centroid-m0.10-nonovlonly; 20260915-6:split+centroid-m0.05-nonovlonly | -0.86 |
| ANY (incl. no-op MOSS) | D1 | 36.85 | 38.72 | 20260909-1:split+centroid-m0.05-nonovlonly; 20260909-6:centroid-m0.05-nonovlonly; 20260915-6:split+centroid-m0.05-nonovlonly | -1.88 |
| ANY (incl. no-op MOSS) | R1 | 62.68 | 37.83 | 20260909-1:centroid-m0.05-nonovlonly; 20260909-6:merge-t0.7-campp; 20260915-6:centroid-m0.05-nonovlonly | 24.85 |

## Segments relabelled per recording

| system | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 |
|---|---|---|---|---|---|---|
| moss-reattr__centroid-m0.05 | 45 | 43 | 181 | 277 | 56 | 60 |
| moss-reattr__centroid-m0.05-campp | 46 | 49 | 171 | 274 | 64 | 61 |
| moss-reattr__centroid-m0.05-campp-fullemb | 46 | 46 | 164 | 266 | 64 | 59 |
| moss-reattr__centroid-m0.05-fullemb | 45 | 43 | 180 | 276 | 59 | 62 |
| moss-reattr__centroid-m0.05-nonovlonly | 12 | 1 | 81 | 89 | 0 | 1 |
| moss-reattr__centroid-m0.10 | 39 | 34 | 99 | 154 | 49 | 53 |
| moss-reattr__centroid-m0.10-campp | 37 | 35 | 69 | 133 | 44 | 47 |
| moss-reattr__centroid-m0.10-campp-fullemb | 33 | 35 | 58 | 123 | 49 | 53 |
| moss-reattr__centroid-m0.10-fullemb | 39 | 31 | 97 | 152 | 50 | 57 |
| moss-reattr__centroid-m0.10-nonovlonly | 11 | 1 | 42 | 45 | 0 | 0 |
| moss-reattr__centroid-m0.15 | 30 | 23 | 48 | 61 | 42 | 48 |
| moss-reattr__centroid-m0.15-campp | 27 | 25 | 17 | 41 | 32 | 42 |
| moss-reattr__centroid-m0.15-campp-fullemb | 20 | 25 | 9 | 31 | 31 | 41 |
| moss-reattr__centroid-m0.15-fullemb | 27 | 21 | 42 | 48 | 41 | 49 |
| moss-reattr__centroid-m0.15-nonovlonly | 10 | 1 | 22 | 19 | 0 | 0 |
| moss-reattr__merge-t0.6 | 11 | 4 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.6-campp | 11 | 4 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.6-campp-fullemb | 49 | 4 | 606 | 576 | 0 | 112 |
| moss-reattr__merge-t0.6-fullemb | 11 | 4 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.7 | 0 | 4 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.7-campp | 11 | 0 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.7-campp-fullemb | 11 | 0 | 606 | 576 | 0 | 11 |
| moss-reattr__merge-t0.7-fullemb | 11 | 4 | 606 | 576 | 0 | 11 |
| moss-reattr__recluster-k | 205 | 92 | 524 | 570 | 187 | 122 |
| moss-reattr__recluster-k-campp | 202 | 227 | 520 | 572 | 191 | 143 |
| moss-reattr__recluster-k-campp-fullemb | 205 | 231 | 518 | 577 | 190 | 142 |
| moss-reattr__recluster-k-fullemb | 206 | 232 | 519 | 572 | 190 | 141 |
| moss-reattr__recluster-thr0.5 | 175 | 225 | 666 | 803 | 161 | 122 |
| moss-reattr__recluster-thr0.5-campp | 168 | 238 | 653 | 811 | 161 | 127 |
| moss-reattr__recluster-thr0.5-campp-fullemb | 150 | 222 | 638 | 785 | 166 | 129 |
| moss-reattr__recluster-thr0.5-fullemb | 172 | 211 | 677 | 783 | 159 | 121 |
| moss-reattr__recluster-thr0.6 | 111 | 165 | 564 | 718 | 149 | 114 |
| moss-reattr__recluster-thr0.6-campp | 106 | 175 | 636 | 730 | 147 | 114 |
| moss-reattr__recluster-thr0.6-campp-fullemb | 110 | 172 | 643 | 735 | 151 | 119 |
| moss-reattr__recluster-thr0.6-fullemb | 117 | 157 | 553 | 673 | 143 | 112 |
| moss-reattr__recluster-thr0.7 | 81 | 111 | 529 | 625 | 117 | 96 |
| moss-reattr__recluster-thr0.7-campp | 103 | 129 | 585 | 675 | 124 | 127 |
| moss-reattr__recluster-thr0.7-campp-fullemb | 207 | 111 | 550 | 643 | 189 | 120 |
| moss-reattr__recluster-thr0.7-fullemb | 82 | 95 | 529 | 643 | 117 | 96 |
| moss-reattr__recluster-thr0.8 | 85 | 92 | 534 | 591 | 137 | 123 |
| moss-reattr__recluster-thr0.8-campp | 202 | 238 | 534 | 606 | 184 | 137 |
| moss-reattr__recluster-thr0.8-campp-fullemb | 205 | 233 | 537 | 584 | 190 | 143 |
| moss-reattr__recluster-thr0.8-fullemb | 205 | 233 | 532 | 579 | 143 | 143 |
| moss-reattr__split | 0 | 14 | 156 | 0 | 0 | 0 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 12 | 7 | 148 | 89 | 0 | 1 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 11 | 7 | 119 | 45 | 0 | 0 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 10 | 7 | 97 | 19 | 0 | 0 |
| moss-reattr__split-campp | 0 | 63 | 125 | 0 | 0 | 0 |
| moss-reattr__split-campp-fullemb | 0 | 63 | 151 | 0 | 0 | 0 |
| moss-reattr__split-fullemb | 0 | 6 | 160 | 0 | 0 | 0 |

## Vestigial-speaker split details (ERes2NetV2, nonovl-pref)

```
{
 "20260909-1_D1": {
  "vestigial": [],
  "split": null
 },
 "20260909-1_D1 (nonovlonly emb)": {
  "vestigial": [],
  "split": null
 },
 "20260909-1_R1": {
  "vestigial": [
   "S04"
  ],
  "split": "S03",
  "heterogeneity": {
   "S01": 0.41957199573516846,
   "S02": 0.3156440556049347,
   "S03": 0.44471389055252075
  },
  "moved_s": 22.2
 },
 "20260909-1_R1 (nonovlonly emb)": {
  "vestigial": [
   "S04"
  ],
  "split": "S03",
  "heterogeneity": {
   "S01": 0.3075978457927704,
   "S02": 0.27678996324539185,
   "S03": 0.40427666902542114
  },
  "moved_s": 15.1
 },
 "20260909-6_D1": {
  "vestigial": [
   "S01"
  ],
  "split": "S02",
  "heterogeneity": {
   "S02": 0.5154566764831543,
   "S03": 0.47648531198501587,
   "S04": 0.4449605345726013
  },
  "moved_s": 181.3
 },
 "20260909-6_D1 (nonovlonly emb)": {
  "vestigial": [
   "S01"
  ],
  "split": "S02",
  "heterogeneity": {
   "S02": 0.4821486473083496,
   "S03": 0.42121466994285583,
   "S04": 0.41019582748413086
  },
  "moved_s": 119.4
 },
 "20260909-6_R1": {
  "vestigial": [],
  "split": null
 },
 "20260909-6_R1 (nonovlonly emb)": {
  "vestigial": [],
  "split": null
 },
 "20260915-6_D1": {
  "vestigial": [],
  "split": null
 },
 "20260915-6_D1 (nonovlonly emb)": {
  "vestigial": [],
  "split": null
 },
 "20260915-6_R1": {
  "vestigial": [],
  "split": null
 },
 "20260915-6_R1 (nonovlonly emb)": {
  "vestigial": [],
  "split": null
 }
}
```

## ORACLE analysis (reference-aware; dev only)

### MOSS speaker purity vs reference speakers (time overlap)

| recording | moss_spk | hyp_chars | overlap_s | dominant_ref | purity_% | ref_mix |
|---|---|---|---|---|---|---|
| 20260909-1_D1 | S01 | 1730 | 563.1 | P013 | 72.0 | P013 72%, P011 17%, P012 7%, P010 4% |
| 20260909-1_D1 | S02 | 5009 | 1029.0 | P011 | 83.8 | P011 84%, P013 10%, P010 4% |
| 20260909-1_D1 | S03 | 350 | 88.9 | P010 | 74.5 | P010 75%, P011 17%, P013 7% |
| 20260909-1_D1 | S04 | 114 | 43.9 | P012 | 64.4 | P012 64%, P011 18%, P013 15% |
| 20260909-1_R1 | S01 | 1887 | 635.8 | P013 | 67.7 | P013 68%, P011 17%, P012 11%, P010 4% |
| 20260909-1_R1 | S02 | 4968 | 1044.2 | P011 | 83.5 | P011 84%, P013 10%, P010 4% |
| 20260909-1_R1 | S03 | 306 | 86.4 | P010 | 73.5 | P010 74%, P011 20%, P013 5% |
| 20260909-1_R1 | S04 | 30 | 8.1 | P010 | 74.0 | P010 74%, P012 10%, P013 9%, P011 7% |
| 20260909-6_D1 | S01 | 2 | 0.4 | P016 | 100.0 | P016 100% |
| 20260909-6_D1 | S02 | 1822 | 609.2 | P016 | 38.7 | P016 39%, P015 24%, P018 21%, P017 17% |
| 20260909-6_D1 | S03 | 2539 | 809.7 | P018 | 51.0 | P018 51%, P015 20%, P016 15%, P017 14% |
| 20260909-6_D1 | S04 | 2393 | 738.6 | P017 | 51.0 | P017 51%, P016 18%, P018 16%, P015 15% |
| 20260909-6_R1 | S01 | 2233 | 761.4 | P017 | 52.6 | P017 53%, P016 17%, P018 16%, P015 14% |
| 20260909-6_R1 | S02 | 975 | 411.2 | P016 | 34.9 | P016 35%, P015 27%, P017 20%, P018 18% |
| 20260909-6_R1 | S03 | 854 | 352.9 | P016 | 38.2 | P016 38%, P018 26%, P015 23%, P017 13% |
| 20260909-6_R1 | S04 | 2510 | 957.2 | P018 | 47.5 | P018 47%, P015 22%, P016 16%, P017 15% |
| 20260915-6_D1 | S01 | 629 | 251.6 | P011 | 47.9 | P011 48%, P013 21%, P028 21%, P015 8% |
| 20260915-6_D1 | S02 | 7065 | 1566.9 | P028 | 78.2 | P028 78%, P013 11%, P011 5%, P015 4% |
| 20260915-6_D1 | S03 | 812 | 353.2 | P013 | 57.9 | P013 58%, P028 21%, P011 10%, P015 7%, P016 4% |
| 20260915-6_D1 | S04 | 162 | 83.3 | P015 | 43.8 | P015 44%, P028 21%, P013 20%, P011 8%, P016 7% |
| 20260915-6_R1 | S01 | 659 | 243.0 | P011 | 49.8 | P011 50%, P013 21%, P028 20%, P015 7% |
| 20260915-6_R1 | S02 | 7285 | 1565.0 | P028 | 78.2 | P028 78%, P013 10%, P011 5%, P015 4% |
| 20260915-6_R1 | S03 | 445 | 238.4 | P013 | 50.6 | P013 51%, P028 26%, P011 12%, P015 9% |
| 20260915-6_R1 | S04 | 164 | 82.0 | P015 | 44.2 | P015 44%, P028 22%, P013 20%, P016 8%, P011 6% |
| 20260915-6_R1 | S05 | 361 | 97.5 | P013 | 81.5 | P013 82%, P016 7%, P015 5%, P011 4%, P028 3% |

### Same vs different speaker cosine of MOSS segment embeddings (segments with a clean dominant reference speaker: >= 50 % of the segment, other speakers <= 20 %)

| recording | model | variant | n_segments | same_cos | diff_cos | EER_% | AUC |
|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | eres2netv2_zh | full | 227 | 0.598±0.160 | 0.212±0.111 | 8.857 | 0.965 |
| 20260909-1_D1 | eres2netv2_zh | nonovl | 224 | 0.598±0.159 | 0.202±0.110 | 8.270 | 0.969 |
| 20260909-1_D1 | campplus_zh | full | 227 | 0.621±0.169 | 0.280±0.115 | 12.867 | 0.938 |
| 20260909-1_D1 | campplus_zh | nonovl | 224 | 0.619±0.167 | 0.272±0.112 | 11.760 | 0.944 |
| 20260909-1_R1 | eres2netv2_zh | full | 248 | 0.558±0.147 | 0.192±0.117 | 9.361 | 0.966 |
| 20260909-1_R1 | eres2netv2_zh | nonovl | 239 | 0.570±0.136 | 0.179±0.115 | 6.879 | 0.981 |
| 20260909-1_R1 | campplus_zh | full | 248 | 0.545±0.152 | 0.235±0.111 | 13.148 | 0.938 |
| 20260909-1_R1 | campplus_zh | nonovl | 239 | 0.557±0.139 | 0.224±0.105 | 9.371 | 0.964 |
| 20260909-6_D1 | eres2netv2_zh | full | 237 | 0.354±0.158 | 0.253±0.125 | 36.572 | 0.688 |
| 20260909-6_D1 | eres2netv2_zh | nonovl | 202 | 0.364±0.166 | 0.249±0.123 | 35.426 | 0.706 |
| 20260909-6_D1 | campplus_zh | full | 237 | 0.364±0.167 | 0.278±0.134 | 39.784 | 0.648 |
| 20260909-6_D1 | campplus_zh | nonovl | 202 | 0.370±0.176 | 0.273±0.134 | 38.767 | 0.662 |
| 20260909-6_R1 | eres2netv2_zh | full | 255 | 0.362±0.146 | 0.274±0.117 | 37.700 | 0.676 |
| 20260909-6_R1 | eres2netv2_zh | nonovl | 177 | 0.387±0.151 | 0.261±0.117 | 32.255 | 0.743 |
| 20260909-6_R1 | campplus_zh | full | 255 | 0.344±0.150 | 0.278±0.121 | 41.775 | 0.625 |
| 20260909-6_R1 | campplus_zh | nonovl | 177 | 0.361±0.159 | 0.260±0.120 | 36.586 | 0.688 |
| 20260915-6_D1 | eres2netv2_zh | full | 94 | 0.694±0.190 | 0.193±0.117 | 7.536 | 0.963 |
| 20260915-6_D1 | eres2netv2_zh | nonovl | 90 | 0.727±0.144 | 0.193±0.114 | 5.583 | 0.984 |
| 20260915-6_D1 | campplus_zh | full | 94 | 0.702±0.200 | 0.303±0.135 | 14.121 | 0.923 |
| 20260915-6_D1 | campplus_zh | nonovl | 90 | 0.739±0.159 | 0.310±0.136 | 9.019 | 0.953 |
| 20260915-6_R1 | eres2netv2_zh | full | 78 | 0.782±0.099 | 0.193±0.132 | 1.835 | 0.998 |
| 20260915-6_R1 | eres2netv2_zh | nonovl | 78 | 0.772±0.131 | 0.190±0.130 | 4.281 | 0.989 |
| 20260915-6_R1 | campplus_zh | full | 78 | 0.753±0.114 | 0.242±0.151 | 5.403 | 0.991 |
| 20260915-6_R1 | campplus_zh | nonovl | 78 | 0.746±0.134 | 0.243±0.152 | 5.912 | 0.979 |

### ORACLE move accuracy (default embedder): relabelled segments with a clean reference label; `moved_to_correct` = new MOSS speaker's dominant ref speaker equals the segment's; `moved_away_from_correct` = the original label was already right

| system | n_moved | n_moved_clean_label | moved_to_correct | moved_away_from_correct |
|---|---|---|---|---|
| moss-reattr__centroid-m0.05 | 662 | 128 | 90 | 12 |
| moss-reattr__centroid-m0.05-nonovlonly | 184 | 65 | 47 | 6 |
| moss-reattr__centroid-m0.10 | 428 | 80 | 67 | 2 |
| moss-reattr__centroid-m0.10-nonovlonly | 99 | 41 | 36 | 1 |
| moss-reattr__centroid-m0.15 | 252 | 46 | 44 | 0 |
| moss-reattr__centroid-m0.15-nonovlonly | 52 | 24 | 24 | 0 |
| moss-reattr__merge-t0.6 | 1208 | 358 | 57 | 217 |
| moss-reattr__merge-t0.7 | 1197 | 356 | 57 | 215 |
| moss-reattr__recluster-k | 1700 | 456 | 56 | 316 |
| moss-reattr__recluster-thr0.5 | 2152 | 522 | 26 | 291 |
| moss-reattr__recluster-thr0.6 | 1821 | 413 | 54 | 184 |
| moss-reattr__recluster-thr0.7 | 1559 | 356 | 57 | 186 |
| moss-reattr__recluster-thr0.8 | 1562 | 383 | 54 | 239 |
| moss-reattr__split | 170 | 32 | 5 | 6 |
| moss-reattr__split+centroid-m0.05-nonovlonly | 257 | 89 | 51 | 16 |
| moss-reattr__split+centroid-m0.10-nonovlonly | 182 | 59 | 38 | 8 |
| moss-reattr__split+centroid-m0.15-nonovlonly | 133 | 47 | 28 | 7 |

## Cost

Embedding extraction (GPU): {"eres2netv2_zh/20260909-1_D1": 20.5, "eres2netv2_zh/20260909-1_R1": 19.3, "eres2netv2_zh/20260909-6_D1": 24.3, "eres2netv2_zh/20260909-6_R1": 27.1, "eres2netv2_zh/20260915-6_D1": 14.1, "eres2netv2_zh/20260915-6_R1": 12.8, "eres2netv2_zh/_total_incl_load": 127.3, "campplus_zh/20260909-1_D1": 21.4, "campplus_zh/20260909-1_R1": 24.6, "campplus_zh/20260909-6_D1": 27.9, "campplus_zh/20260909-6_R1": 25.3, "campplus_zh/20260915-6_D1": 15.9, "campplus_zh/20260915-6_R1": 14.9, "campplus_zh/_total_incl_load": 137.0}

Re-attribution methods (CPU, all variants x 6 recordings): 6 s (includes writing hyps).
