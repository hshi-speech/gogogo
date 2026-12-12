## DER (ORACLE/dev)

| system | dev | DER | miss | FA | confusion | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|
| MOSS (anchor) | D1 | 26.65 | 16.65 | 3.27 | 6.74 | 34.45 | 84.31 |
| best (reattr2) | D1 | 24.41 | 16.65 | 3.27 | 4.49 | 34.39 | 84.41 |
| diarizen_v2 | D1 | 29.39 | 13.82 | 4.07 | 11.50 | 42.97 | 84.92 |
| diarizen_v2_nmoss | D1 | 32.45 | 13.82 | 4.07 | 14.56 | 42.99 | 84.83 |
| nemotron3 | D1 | 25.93 | 21.34 | 2.17 | 2.42 | 29.85 | 90.33 |
| nemotron3@t0.4 | D1 | 25.03 | 18.95 | 3.26 | 2.82 | 35.22 | 87.86 |
| nemotron3@t0.3 | D1 | 25.07 | 16.99 | 5.29 | 2.80 | 40.45 | 84.63 |
| nemotron3_stream | D1 | 26.53 | 21.73 | 2.22 | 2.58 | 29.13 | 90.16 |
| MOSS (anchor) | R1 | 28.99 | 14.63 | 4.85 | 9.51 | 39.37 | 79.22 |
| best (reattr2) | R1 | 28.36 | 14.63 | 4.85 | 8.88 | 38.67 | 79.19 |
| diarizen_v2 | R1 | 31.49 | 16.76 | 4.23 | 10.50 | 31.10 | 84.54 |
| diarizen_v2_nmoss | R1 | 35.78 | 16.76 | 4.23 | 14.79 | 31.10 | 84.38 |
| nemotron3 | R1 | 27.48 | 22.96 | 1.88 | 2.64 | 27.04 | 90.53 |
| nemotron3@t0.4 | R1 | 26.45 | 20.16 | 3.04 | 3.25 | 32.90 | 86.37 |
| nemotron3@t0.3 | R1 | 26.56 | 17.51 | 5.47 | 3.58 | 39.24 | 81.78 |
| nemotron3_stream | R1 | 29.85 | 23.57 | 1.88 | 4.40 | 26.07 | 89.79 |

| recording | system | DER | miss | FA | confusion | spk(>=3%)/ref | ovl_recall | ovl_precision |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | MOSS (anchor) | 12.38 | 7.46 | 2.88 | 2.04 | 4 (3) / 4 | 42.69 | 82.81 |
| 20260909-1_D1 | best (reattr2) | 11.17 | 7.46 | 2.88 | 0.83 | 4 (4) / 4 | 42.71 | 82.81 |
| 20260909-1_D1 | diarizen_v2 | 12.85 | 8.00 | 1.08 | 3.77 | 3 (3) / 4 | 37.93 | 90.75 |
| 20260909-1_D1 | diarizen_v2_nmoss | 15.95 | 8.00 | 1.08 | 6.87 | 4 (4) / 4 | 37.96 | 90.51 |
| 20260909-1_D1 | nemotron3 | 12.57 | 11.60 | 0.54 | 0.43 | 4 (4) / 4 | 30.72 | 95.53 |
| 20260909-1_D1 | nemotron3@t0.4 | 11.87 | 10.48 | 0.82 | 0.57 | 4 (4) / 4 | 34.69 | 92.78 |
| 20260909-1_D1 | nemotron3@t0.3 | 11.17 | 9.29 | 1.23 | 0.65 | 4 (4) / 4 | 39.05 | 89.41 |
| 20260909-1_D1 | nemotron3_stream | 12.49 | 11.56 | 0.47 | 0.46 | 4 (4) / 4 | 29.88 | 95.05 |
| 20260909-1_R1 | MOSS (anchor) | 12.78 | 6.69 | 2.47 | 3.62 | 4 (3) / 4 | 44.34 | 77.39 |
| 20260909-1_R1 | best (reattr2) | 13.18 | 6.69 | 2.47 | 4.01 | 4 (3) / 4 | 44.25 | 77.40 |
| 20260909-1_R1 | diarizen_v2 | 17.20 | 10.33 | 3.05 | 3.82 | 3 (3) / 4 | 27.44 | 85.82 |
| 20260909-1_R1 | diarizen_v2_nmoss | 17.81 | 10.33 | 3.05 | 4.43 | 4 (3) / 4 | 27.43 | 85.67 |
| 20260909-1_R1 | nemotron3 | 12.36 | 11.09 | 0.52 | 0.75 | 4 (4) / 4 | 31.04 | 95.15 |
| 20260909-1_R1 | nemotron3@t0.4 | 11.59 | 9.83 | 1.01 | 0.75 | 4 (4) / 4 | 35.44 | 88.00 |
| 20260909-1_R1 | nemotron3@t0.3 | 11.14 | 8.70 | 1.61 | 0.83 | 4 (4) / 4 | 39.67 | 83.68 |
| 20260909-1_R1 | nemotron3_stream | 12.53 | 10.98 | 0.58 | 0.97 | 4 (4) / 4 | 30.01 | 94.51 |
| 20260909-6_D1 | MOSS (anchor) | 49.13 | 24.77 | 6.68 | 17.68 | 4 (3) / 4 | 32.18 | 74.36 |
| 20260909-6_D1 | best (reattr2) | 43.60 | 24.77 | 6.68 | 12.16 | 4 (4) / 4 | 31.98 | 74.65 |
| 20260909-6_D1 | diarizen_v2 | 56.31 | 17.91 | 10.62 | 27.78 | 3 (3) / 4 | 54.12 | 70.63 |
| 20260909-6_D1 | diarizen_v2_nmoss | 63.35 | 17.91 | 10.62 | 34.81 | 4 (4) / 4 | 54.16 | 70.62 |
| 20260909-6_D1 | nemotron3 | 40.97 | 28.72 | 5.66 | 6.58 | 4 (4) / 4 | 34.47 | 80.55 |
| 20260909-6_D1 | nemotron3@t0.4 | 40.01 | 23.94 | 8.54 | 7.53 | 4 (4) / 4 | 43.03 | 76.39 |
| 20260909-6_D1 | nemotron3@t0.3 | 41.71 | 20.43 | 13.99 | 7.30 | 4 (4) / 4 | 51.22 | 71.33 |
| 20260909-6_D1 | nemotron3_stream | 42.59 | 29.69 | 5.91 | 6.99 | 4 (4) / 4 | 33.32 | 80.11 |
| 20260909-6_R1 | MOSS (anchor) | 51.52 | 19.09 | 11.84 | 20.59 | 4 (4) / 4 | 47.70 | 64.96 |
| 20260909-6_R1 | best (reattr2) | 49.20 | 19.09 | 11.84 | 18.27 | 4 (4) / 4 | 45.68 | 64.86 |
| 20260909-6_R1 | diarizen_v2 | 54.81 | 18.52 | 9.54 | 26.75 | 3 (3) / 4 | 53.05 | 72.50 |
| 20260909-6_R1 | diarizen_v2_nmoss | 61.26 | 18.52 | 9.55 | 33.19 | 4 (4) / 4 | 53.03 | 72.44 |
| 20260909-6_R1 | nemotron3 | 44.24 | 32.73 | 4.84 | 6.68 | 4 (4) / 4 | 29.57 | 81.80 |
| 20260909-6_R1 | nemotron3@t0.4 | 42.85 | 26.85 | 7.69 | 8.31 | 4 (4) / 4 | 39.03 | 76.67 |
| 20260909-6_R1 | nemotron3@t0.3 | 44.61 | 21.38 | 14.21 | 9.03 | 4 (4) / 4 | 50.28 | 67.87 |
| 20260909-6_R1 | nemotron3_stream | 50.46 | 34.15 | 4.74 | 11.57 | 4 (4) / 4 | 28.68 | 80.97 |
| 20260915-6_D1 | MOSS (anchor) | 18.44 | 17.72 | 0.24 | 0.49 | 4 (3) / 5 | 28.47 | 95.76 |
| 20260915-6_D1 | best (reattr2) | 18.44 | 17.72 | 0.24 | 0.49 | 4 (3) / 5 | 28.47 | 95.76 |
| 20260915-6_D1 | diarizen_v2 | 19.01 | 15.54 | 0.50 | 2.96 | 6 (3) / 5 | 36.85 | 93.37 |
| 20260915-6_D1 | diarizen_v2_nmoss | 18.04 | 15.54 | 0.50 | 2.00 | 4 (4) / 5 | 36.85 | 93.36 |
| 20260915-6_D1 | nemotron3 | 24.26 | 23.70 | 0.30 | 0.26 | 4 (4) / 5 | 24.37 | 94.91 |
| 20260915-6_D1 | nemotron3@t0.4 | 23.20 | 22.43 | 0.40 | 0.36 | 4 (4) / 5 | 27.93 | 94.40 |
| 20260915-6_D1 | nemotron3@t0.3 | 22.34 | 21.24 | 0.65 | 0.45 | 4 (4) / 5 | 31.08 | 93.17 |
| 20260915-6_D1 | nemotron3_stream | 24.52 | 23.95 | 0.27 | 0.30 | 4 (4) / 5 | 24.19 | 95.32 |
| 20260915-6_R1 | MOSS (anchor) | 22.67 | 18.12 | 0.23 | 4.33 | 5 (4) / 5 | 26.08 | 95.31 |
| 20260915-6_R1 | best (reattr2) | 22.70 | 18.12 | 0.23 | 4.35 | 5 (4) / 5 | 26.08 | 95.31 |
| 20260915-6_R1 | diarizen_v2 | 22.46 | 21.43 | 0.10 | 0.94 | 4 (3) / 5 | 12.81 | 95.30 |
| 20260915-6_R1 | diarizen_v2_nmoss | 28.28 | 21.43 | 0.10 | 6.75 | 5 (5) / 5 | 12.83 | 95.04 |
| 20260915-6_R1 | nemotron3 | 25.83 | 25.06 | 0.29 | 0.48 | 4 (4) / 5 | 20.51 | 94.65 |
| 20260915-6_R1 | nemotron3@t0.4 | 24.92 | 23.81 | 0.42 | 0.68 | 4 (4) / 5 | 24.24 | 94.46 |
| 20260915-6_R1 | nemotron3@t0.3 | 23.92 | 22.45 | 0.60 | 0.87 | 4 (4) / 5 | 27.77 | 93.79 |
| 20260915-6_R1 | nemotron3_stream | 26.57 | 25.59 | 0.32 | 0.66 | 4 (4) / 5 | 19.52 | 93.91 |

## LOSO per run (shared params, held-out session = both devices)

| run | anchor | family | n_configs | IS_D1 | IS_R1 | LOSO_D1 | LOSO_R1 | LOSO_moves | LOSO_ORACLE_move_acc_% | selected |
|---|---|---|---|---|---|---|---|---|---|---|
| diarizen-both | moss | M1 | 32 | 43.63 | 38.80 | 44.93 | 40.74 | - | - | S1:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone; S6:diarizen_v2|M1-nonovl-s0.5-d0.3-newnone; S15:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone |
| diarizen-both | moss | M2 | 16 | 37.00 | 36.87 | 36.92 | 37.33 | - | - | S1:diarizen_v2_nmoss|M2-dom-all-m0.05; S6:diarizen_v2|M2-dom-all-m0.1; S15:diarizen_v2_nmoss|M2-dom-all-m0.05 |
| diarizen-both | moss | M3 | 8 | 36.11 | 36.39 | 36.43 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both | moss | ALL | 56 | 36.11 | 36.39 | 36.43 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both | moss | ALL+noop | 57 | 36.11 | 36.39 | 36.43 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both | best | M1 | 32 | 43.09 | 38.50 | 44.74 | 40.62 | - | - | S1:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone; S6:diarizen_v2|M1-nonovl-s0.5-d0.3-newnone; S15:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone |
| diarizen-both | best | M2 | 16 | 33.28 | 37.19 | 34.16 | 37.15 | - | - | S1:diarizen_v2|M2-dom-all-m0.05; S6:diarizen_v2|M2-dom-ovl-m0.1; S15:diarizen_v2|M2-dom-all-m0.05 |
| diarizen-both | best | M3 | 8 | 33.44 | 36.21 | 34.19 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2_nmoss|M3-diar+c0.05 |
| diarizen-both | best | ALL | 56 | 33.44 | 36.21 | 34.19 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2_nmoss|M3-diar+c0.05 |
| diarizen-both | best | ALL+noop | 57 | 33.44 | 36.21 | 34.19 | 36.39 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2_nmoss|M3-diar+c0.05 |
| diarizen-both__moss__beam2 | beam2 | M1 | 32 | 43.56 | 39.50 | 44.48 | 40.89 | - | - | S1:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone; S6:diarizen_v2|M1-nonovl-s0.5-d0.3-newnone; S15:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone |
| diarizen-both__moss__beam2 | beam2 | M2 | 16 | 36.38 | 36.55 | 36.76 | 36.95 | - | - | S1:diarizen_v2|M2-single-all-m0.05; S6:diarizen_v2|M2-dom-all-m0.1; S15:diarizen_v2|M2-single-all-m0.05 |
| diarizen-both__moss__beam2 | beam2 | M3 | 8 | 35.72 | 35.79 | 35.91 | 35.79 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both__moss__beam2 | beam2 | ALL | 56 | 35.72 | 35.79 | 35.91 | 35.79 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both__moss__beam2 | beam2 | ALL+noop | 57 | 35.72 | 35.79 | 35.91 | 35.79 | - | - | S1:diarizen_v2_nmoss|M3-emb+c0.05; S6:diarizen_v2_nmoss|M3-diar+c0.05; S15:diarizen_v2_nmoss|M3-emb+c0.05 |
| diarizen-both__moss__beam2 | best2 | M1 | 32 | 43.17 | 39.32 | 43.17 | 39.32 | - | - | S1:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone; S6:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone; S15:diarizen_v2|M1-nonovl-s0.8-d0.3-newnone |
| diarizen-both__moss__beam2 | best2 | M2 | 16 | 33.48 | 36.38 | 34.02 | 36.54 | - | - | S1:diarizen_v2|M2-dom-all-m0.05; S6:diarizen_v2|M2-dom-ovl-m0.1; S15:diarizen_v2|M2-dom-all-m0.05 |
| diarizen-both__moss__beam2 | best2 | M3 | 8 | 33.72 | 35.66 | 34.09 | 35.79 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2_nmoss|M3-diar+c0.05 |
| diarizen-both__moss__beam2 | best2 | ALL | 56 | 33.72 | 35.66 | 34.16 | 36.26 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2|M2-dom-all-m0.05 |
| diarizen-both__moss__beam2 | best2 | ALL+noop | 57 | 33.72 | 35.66 | 34.16 | 36.26 | - | - | S1:diarizen_v2_nmoss|M3-diar+c0.05; S6:diarizen_v2_nmoss|M3-diar; S15:diarizen_v2|M2-dom-all-m0.05 |
| diarizen_v2 | moss | M1 | 16 | 43.63 | 38.80 | 44.93 | 40.74 | 438.00 | 19.75 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2 | moss | M2 | 8 | 36.87 | 37.07 | 36.92 | 37.35 | 257.00 | 79.69 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.1; S15:M2-dom-all-m0.05 |
| diarizen_v2 | moss | M3 | 4 | 38.79 | 37.08 | 38.79 | 37.08 | 495.00 | 63.55 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| diarizen_v2 | moss | ALL | 28 | 36.87 | 37.07 | 43.71 | 42.38 | 522.00 | 24.84 | S1:M2-dom-all-m0.05; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M2-dom-all-m0.05 |
| diarizen_v2 | moss | ALL+noop | 29 | 36.87 | 37.07 | 43.71 | 42.38 | 522.00 | 24.84 | S1:M2-dom-all-m0.05; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M2-dom-all-m0.05 |
| diarizen_v2 | best | M1 | 16 | 43.09 | 38.50 | 44.74 | 40.62 | 473.00 | 13.14 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2 | best | M2 | 8 | 33.28 | 37.19 | 34.16 | 37.15 | 166.00 | 82.61 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-dom-all-m0.05 |
| diarizen_v2 | best | M3 | 4 | 39.00 | 37.15 | 39.00 | 37.15 | 457.00 | 42.59 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| diarizen_v2 | best | ALL | 28 | 33.28 | 37.19 | 43.61 | 42.34 | 542.00 | 14.55 | S1:M2-dom-all-m0.05; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M2-dom-all-m0.05 |
| diarizen_v2 | best | ALL+noop | 29 | 33.28 | 37.19 | 34.25 | 37.10 | 112.00 | 100.00 | S1:M2-dom-all-m0.05; S6:noop; S15:M2-dom-all-m0.05 |
| diarizen_v2__moss__beam2 | beam2 | M1 | 16 | 43.56 | 39.50 | 44.48 | 40.89 | 498.00 | 21.20 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2__moss__beam2 | beam2 | M2 | 8 | 36.38 | 36.55 | 36.76 | 36.95 | 249.00 | 83.33 | S1:M2-single-all-m0.05; S6:M2-dom-all-m0.1; S15:M2-single-all-m0.05 |
| diarizen_v2__moss__beam2 | beam2 | M3 | 4 | 38.37 | 36.26 | 38.37 | 36.26 | 513.00 | 67.86 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| diarizen_v2__moss__beam2 | beam2 | ALL | 28 | 36.38 | 36.55 | 43.32 | 42.51 | 591.00 | 26.46 | S1:M2-single-all-m0.05; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M2-single-all-m0.05 |
| diarizen_v2__moss__beam2 | beam2 | ALL+noop | 29 | 36.38 | 36.55 | 43.32 | 42.51 | 591.00 | 26.46 | S1:M2-single-all-m0.05; S6:M1-nonovl-s0.5-d0.3-newnone; S15:M2-single-all-m0.05 |
| diarizen_v2__moss__beam2 | best2 | M1 | 16 | 43.17 | 39.32 | 43.17 | 39.32 | 472.00 | 18.34 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2__moss__beam2 | best2 | M2 | 8 | 33.48 | 36.38 | 34.02 | 36.54 | 152.00 | 86.36 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-dom-all-m0.05 |
| diarizen_v2__moss__beam2 | best2 | M3 | 4 | 42.63 | 36.06 | 42.63 | 36.06 | 507.00 | 34.40 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| diarizen_v2__moss__beam2 | best2 | ALL | 28 | 33.48 | 36.38 | 42.04 | 41.03 | 540.00 | 21.25 | S1:M2-dom-all-m0.05; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M2-dom-all-m0.05 |
| diarizen_v2__moss__beam2 | best2 | ALL+noop | 29 | 33.48 | 36.38 | 34.15 | 36.49 | 112.00 | 100.00 | S1:M2-dom-all-m0.05; S6:noop; S15:M2-dom-all-m0.05 |
| diarizen_v2_nmoss | moss | M1 | 16 | 47.99 | 44.46 | 48.08 | 44.46 | 489.00 | 26.47 | S1:M1-nonovl-s0.8-d0.3-new30s; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-new30s |
| diarizen_v2_nmoss | moss | M2 | 8 | 37.00 | 36.87 | 37.04 | 37.41 | 249.00 | 83.87 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.1; S15:M2-dom-all-m0.05 |
| diarizen_v2_nmoss | moss | M3 | 4 | 36.11 | 36.39 | 36.43 | 36.39 | 243.00 | 82.93 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss | moss | ALL | 28 | 36.11 | 36.39 | 36.43 | 36.39 | 243.00 | 82.93 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss | moss | ALL+noop | 29 | 36.11 | 36.39 | 36.43 | 36.39 | 243.00 | 82.93 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss | best | M1 | 16 | 47.40 | 44.09 | 47.40 | 44.09 | 507.00 | 20.93 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2_nmoss | best | M2 | 8 | 33.47 | 37.14 | 34.18 | 37.17 | 170.00 | 84.00 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-dom-all-m0.05 |
| diarizen_v2_nmoss | best | M3 | 4 | 33.44 | 36.21 | 34.19 | 36.39 | 7.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M3-diar+c0.05 |
| diarizen_v2_nmoss | best | ALL | 28 | 33.44 | 36.21 | 34.19 | 36.39 | 7.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M3-diar+c0.05 |
| diarizen_v2_nmoss | best | ALL+noop | 29 | 33.44 | 36.21 | 34.19 | 36.39 | 7.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M3-diar+c0.05 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | M1 | 16 | 47.77 | 44.68 | 47.86 | 44.68 | 545.00 | 27.00 | S1:M1-nonovl-s0.8-d0.3-new30s; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-new30s |
| diarizen_v2_nmoss__moss__beam2 | beam2 | M2 | 8 | 36.38 | 36.55 | 36.79 | 37.03 | 249.00 | 86.21 | S1:M2-single-all-m0.05; S6:M2-dom-all-m0.1; S15:M2-single-all-m0.05 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | M3 | 4 | 35.72 | 35.79 | 35.91 | 35.79 | 279.00 | 75.27 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ALL | 28 | 35.72 | 35.79 | 35.91 | 35.79 | 279.00 | 75.27 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ALL+noop | 29 | 35.72 | 35.79 | 35.91 | 35.79 | 279.00 | 75.27 | S1:M3-emb+c0.05; S6:M3-diar+c0.05; S15:M3-emb+c0.05 |
| diarizen_v2_nmoss__moss__beam2 | best2 | M1 | 16 | 47.62 | 44.55 | 47.62 | 44.55 | 534.00 | 31.75 | S1:M1-nonovl-s0.8-d0.3-newnone; S6:M1-nonovl-s0.8-d0.3-newnone; S15:M1-nonovl-s0.8-d0.3-newnone |
| diarizen_v2_nmoss__moss__beam2 | best2 | M2 | 8 | 33.39 | 36.53 | 34.03 | 36.50 | 161.00 | 86.96 | S1:M2-single-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-single-all-m0.05 |
| diarizen_v2_nmoss__moss__beam2 | best2 | M3 | 4 | 33.72 | 35.66 | 34.09 | 35.79 | 6.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M3-diar+c0.05 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ALL | 28 | 33.72 | 35.66 | 34.16 | 36.26 | 86.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M2-single-all-m0.05 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ALL+noop | 29 | 33.72 | 35.66 | 34.16 | 36.26 | 86.00 | 100.00 | S1:M3-diar+c0.05; S6:M3-diar; S15:M2-single-all-m0.05 |
| nemotron3 | moss | M1 | 16 | 34.01 | 31.69 | 34.01 | 31.69 | 327.00 | 82.14 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3 | moss | M2 | 8 | 36.71 | 36.94 | 36.71 | 36.94 | 306.00 | 74.73 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3 | moss | M3 | 4 | 32.81 | 32.95 | 32.81 | 32.95 | 349.00 | 81.51 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3 | moss | ALL | 28 | 34.01 | 31.69 | 33.01 | 33.17 | 340.00 | 80.00 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M3-diar+c0.05; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3 | moss | ALL+noop | 29 | 34.01 | 31.69 | 33.01 | 33.17 | 340.00 | 80.00 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M3-diar+c0.05; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3 | best | M1 | 16 | 33.64 | 31.37 | 33.44 | 32.95 | 294.00 | 67.90 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.3-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3 | best | M2 | 8 | 33.24 | 36.92 | 34.24 | 36.75 | 169.00 | 74.29 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3 | best | M3 | 4 | 33.44 | 32.77 | 33.44 | 32.77 | 73.00 | 88.57 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3 | best | ALL | 28 | 33.64 | 31.37 | 33.60 | 34.41 | 126.00 | 80.65 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3 | best | ALL+noop | 29 | 33.64 | 31.37 | 33.60 | 34.41 | 126.00 | 80.65 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | moss | M1 | 48 | 33.46 | 32.06 | 33.99 | 31.82 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3@t0.4|M1-nonovl-s0.5-d0.1-new30s; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | moss | M2 | 24 | 36.59 | 36.84 | 36.91 | 36.80 | - | - | S1:nemotron3@t0.3|M2-single-all-m0.05; S6:nemotron3@t0.3|M2-single-all-m0.1; S15:nemotron3@t0.3|M2-single-all-m0.05 |
| nemotron3-thr | moss | M3 | 12 | 32.58 | 32.95 | 32.81 | 32.95 | - | - | S1:nemotron3@t0.4|M3-diar+c0.05; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.4|M3-diar+c0.05 |
| nemotron3-thr | moss | ALL | 84 | 33.46 | 32.06 | 33.00 | 33.36 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | moss | ALL+noop | 85 | 33.46 | 32.06 | 33.00 | 33.36 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | best | M1 | 48 | 32.83 | 31.99 | 33.67 | 32.88 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3@t0.4|M1-nonovl-s0.5-d0.1-new30s; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | best | M2 | 24 | 33.33 | 36.73 | 34.19 | 36.60 | - | - | S1:nemotron3@t0.3|M2-dom-all-m0.05; S6:nemotron3@t0.3|M2-dom-ovl-m0.05; S15:nemotron3@t0.3|M2-dom-all-m0.05 |
| nemotron3-thr | best | M3 | 12 | 33.44 | 32.77 | 33.44 | 32.77 | - | - | S1:nemotron3|M3-diar+c0.05; S6:nemotron3|M3-diar+c0.05; S15:nemotron3|M3-diar+c0.05 |
| nemotron3-thr | best | ALL | 84 | 32.83 | 31.99 | 33.51 | 34.36 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr | best | ALL+noop | 85 | 32.83 | 31.99 | 33.51 | 34.36 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr__moss__beam2 | beam2 | M1 | 48 | 32.96 | 31.79 | 33.59 | 31.87 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3@t0.3|M1-nonovl-s0.5-d0.1-new30s; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr__moss__beam2 | beam2 | M2 | 24 | 36.28 | 36.42 | 36.70 | 36.75 | - | - | S1:nemotron3|M2-dom-all-m0.05; S6:nemotron3@t0.3|M2-single-all-m0.1; S15:nemotron3|M2-dom-all-m0.05 |
| nemotron3-thr__moss__beam2 | beam2 | M3 | 12 | 32.13 | 32.37 | 32.44 | 32.37 | - | - | S1:nemotron3@t0.4|M3-diar+c0.05; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.4|M3-diar+c0.05 |
| nemotron3-thr__moss__beam2 | beam2 | ALL | 84 | 32.13 | 32.37 | 32.56 | 32.61 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.4|M3-diar+c0.05 |
| nemotron3-thr__moss__beam2 | beam2 | ALL+noop | 85 | 32.13 | 32.37 | 32.56 | 32.61 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.4|M3-diar+c0.05 |
| nemotron3-thr__moss__beam2 | best2 | M1 | 48 | 32.57 | 31.46 | 32.80 | 32.83 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3@t0.3|M1-nonovl-s0.5-d0.1-new30s; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr__moss__beam2 | best2 | M2 | 24 | 33.29 | 35.94 | 33.31 | 36.14 | - | - | S1:nemotron3@t0.4|M2-dom-all-m0.05; S6:nemotron3@t0.3|M2-dom-all-m0.05; S15:nemotron3@t0.4|M2-dom-all-m0.05 |
| nemotron3-thr__moss__beam2 | best2 | M3 | 12 | 33.72 | 32.20 | 33.72 | 32.20 | - | - | S1:nemotron3|M3-diar+c0.05; S6:nemotron3|M3-diar+c0.05; S15:nemotron3|M3-diar+c0.05 |
| nemotron3-thr__moss__beam2 | best2 | ALL | 84 | 32.57 | 31.46 | 33.78 | 33.78 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3-thr__moss__beam2 | best2 | ALL+noop | 85 | 32.57 | 31.46 | 33.78 | 33.78 | - | - | S1:nemotron3@t0.3|M1-all-s0.5-d0.3-newnone; S6:nemotron3|M3-diar+c0.05; S15:nemotron3@t0.3|M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | moss | M1 | 16 | 33.46 | 32.06 | 33.90 | 31.99 | 439.00 | 81.25 | S1:M1-all-s0.5-d0.3-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | moss | M2 | 8 | 36.59 | 36.84 | 36.91 | 36.80 | 196.00 | 83.05 | S1:M2-single-all-m0.05; S6:M2-single-all-m0.1; S15:M2-single-all-m0.05 |
| nemotron3@t0.3 | moss | M3 | 4 | 32.60 | 32.99 | 32.60 | 32.99 | 384.00 | 80.65 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3 | moss | ALL | 28 | 33.46 | 32.06 | 32.79 | 33.36 | 453.00 | 81.25 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | moss | ALL+noop | 29 | 33.46 | 32.06 | 32.79 | 33.36 | 453.00 | 81.25 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | best | M1 | 16 | 32.83 | 31.99 | 33.31 | 33.18 | 338.00 | 68.18 | S1:M1-all-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | best | M2 | 8 | 33.33 | 36.73 | 34.19 | 36.60 | 98.00 | 58.33 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.3 | best | M3 | 4 | 33.44 | 32.81 | 33.44 | 32.81 | 75.00 | 86.11 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3 | best | ALL | 28 | 32.83 | 31.99 | 33.51 | 34.36 | 133.00 | 82.35 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3 | best | ALL+noop | 29 | 32.83 | 31.99 | 33.51 | 34.36 | 133.00 | 82.35 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3__moss__beam2 | beam2 | M1 | 16 | 32.96 | 31.79 | 33.59 | 31.87 | 504.00 | 80.50 | S1:M1-all-s0.5-d0.3-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3__moss__beam2 | beam2 | M2 | 8 | 36.30 | 36.55 | 36.73 | 36.65 | 150.00 | 80.00 | S1:M2-dom-all-m0.05; S6:M2-single-all-m0.1; S15:M2-dom-all-m0.05 |
| nemotron3@t0.3__moss__beam2 | beam2 | M3 | 4 | 32.20 | 32.37 | 32.20 | 32.37 | 412.00 | 77.61 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3__moss__beam2 | beam2 | ALL | 28 | 32.20 | 32.37 | 32.33 | 32.61 | 426.00 | 78.20 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3__moss__beam2 | beam2 | ALL+noop | 29 | 32.20 | 32.37 | 32.33 | 32.61 | 426.00 | 78.20 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3__moss__beam2 | best2 | M1 | 16 | 32.57 | 31.46 | 32.80 | 32.83 | 417.00 | 68.60 | S1:M1-all-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3__moss__beam2 | best2 | M2 | 8 | 33.29 | 36.05 | 33.29 | 36.05 | 140.00 | 60.47 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.3__moss__beam2 | best2 | M3 | 4 | 33.72 | 32.25 | 33.72 | 32.25 | 70.00 | 90.91 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.3__moss__beam2 | best2 | ALL | 28 | 32.57 | 31.46 | 33.78 | 33.78 | 131.00 | 87.88 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.3__moss__beam2 | best2 | ALL+noop | 29 | 32.57 | 31.46 | 33.78 | 33.78 | 131.00 | 87.88 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | moss | M1 | 16 | 33.95 | 31.67 | 34.00 | 31.83 | 425.00 | 80.95 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | moss | M2 | 8 | 36.62 | 37.04 | 36.62 | 37.04 | 286.00 | 71.59 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.4 | moss | M3 | 4 | 32.58 | 32.95 | 32.58 | 32.95 | 361.00 | 82.50 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4 | moss | ALL | 28 | 32.58 | 32.95 | 32.78 | 33.37 | 416.00 | 81.82 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | moss | ALL+noop | 29 | 32.58 | 32.95 | 32.78 | 33.37 | 416.00 | 81.82 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | best | M1 | 16 | 33.21 | 31.90 | 33.73 | 32.91 | 330.00 | 69.77 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | best | M2 | 8 | 33.36 | 36.86 | 34.24 | 36.80 | 132.00 | 65.62 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.4 | best | M3 | 4 | 33.44 | 32.77 | 33.44 | 32.77 | 73.00 | 88.57 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4 | best | ALL | 28 | 33.21 | 31.90 | 33.57 | 34.39 | 118.00 | 80.65 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4 | best | ALL+noop | 29 | 33.21 | 31.90 | 33.57 | 34.39 | 118.00 | 80.65 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4__moss__beam2 | beam2 | M1 | 16 | 33.09 | 31.97 | 33.74 | 31.82 | 509.00 | 81.82 | S1:M1-all-s0.5-d0.3-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4__moss__beam2 | beam2 | M2 | 8 | 36.37 | 36.49 | 36.37 | 36.49 | 258.00 | 69.62 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.4__moss__beam2 | beam2 | M3 | 4 | 32.13 | 32.37 | 32.13 | 32.37 | 393.00 | 79.23 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4__moss__beam2 | beam2 | ALL | 28 | 32.13 | 32.37 | 32.13 | 32.37 | 393.00 | 79.23 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4__moss__beam2 | beam2 | ALL+noop | 29 | 32.13 | 32.37 | 32.13 | 32.37 | 393.00 | 79.23 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4__moss__beam2 | best2 | M1 | 16 | 32.75 | 31.72 | 33.29 | 32.84 | 427.00 | 69.83 | S1:M1-all-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4__moss__beam2 | best2 | M2 | 8 | 33.29 | 35.94 | 33.94 | 35.99 | 103.00 | 67.86 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3@t0.4__moss__beam2 | best2 | M3 | 4 | 33.72 | 32.25 | 33.72 | 32.25 | 69.00 | 93.75 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3@t0.4__moss__beam2 | best2 | ALL | 28 | 32.75 | 31.72 | 33.80 | 33.88 | 143.00 | 85.29 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3@t0.4__moss__beam2 | best2 | ALL+noop | 29 | 32.75 | 31.72 | 33.80 | 33.88 | 143.00 | 85.29 | S1:M1-all-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3__moss__beam2 | beam2 | M1 | 16 | 33.16 | 32.02 | 33.71 | 31.84 | 482.00 | 83.22 | S1:M1-all-s0.5-d0.3-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-all-s0.5-d0.3-new30s |
| nemotron3__moss__beam2 | beam2 | M2 | 8 | 36.28 | 36.42 | 36.28 | 36.42 | 295.00 | 67.42 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3__moss__beam2 | beam2 | M3 | 4 | 32.44 | 32.33 | 32.44 | 32.33 | 375.00 | 78.29 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3__moss__beam2 | beam2 | ALL | 28 | 32.44 | 32.33 | 32.52 | 32.75 | 395.00 | 77.69 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3__moss__beam2 | beam2 | ALL+noop | 29 | 32.44 | 32.33 | 32.52 | 32.75 | 395.00 | 77.69 | S1:M1-all-s0.5-d0.3-new30s; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3__moss__beam2 | best2 | M1 | 16 | 33.16 | 31.08 | 33.09 | 32.27 | 301.00 | 68.32 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3__moss__beam2 | best2 | M2 | 8 | 33.29 | 36.02 | 33.98 | 36.01 | 134.00 | 70.37 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3__moss__beam2 | best2 | M3 | 4 | 33.72 | 32.20 | 33.72 | 32.20 | 68.00 | 93.75 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3__moss__beam2 | best2 | ALL | 28 | 33.16 | 31.08 | 33.80 | 33.68 | 49.00 | 84.00 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3__moss__beam2 | best2 | ALL+noop | 29 | 33.16 | 31.08 | 33.80 | 33.68 | 49.00 | 84.00 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3_stream | moss | M1 | 16 | 34.37 | 33.00 | 34.37 | 33.27 | 297.00 | 78.10 | S1:M1-nonovl-s0.5-d0.3-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3_stream | moss | M2 | 8 | 37.04 | 36.82 | 37.04 | 36.87 | 222.00 | 84.62 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.1; S15:M2-dom-all-m0.05 |
| nemotron3_stream | moss | M3 | 4 | 32.71 | 32.99 | 32.71 | 32.99 | 357.00 | 80.99 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream | moss | ALL | 28 | 32.71 | 32.99 | 32.71 | 32.99 | 357.00 | 80.99 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream | moss | ALL+noop | 29 | 32.71 | 32.99 | 32.71 | 32.99 | 357.00 | 80.99 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream | best | M1 | 16 | 33.49 | 33.11 | 33.69 | 34.18 | 208.00 | 64.10 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3_stream | best | M2 | 8 | 33.46 | 36.82 | 34.18 | 36.80 | 134.00 | 78.57 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-dom-all-m0.05 |
| nemotron3_stream | best | M3 | 4 | 33.44 | 32.81 | 33.44 | 32.81 | 73.00 | 88.57 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream | best | ALL | 28 | 33.44 | 32.81 | 33.44 | 34.30 | 54.00 | 76.92 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream | best | ALL+noop | 29 | 33.44 | 32.81 | 33.44 | 34.30 | 54.00 | 76.92 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | beam2 | M1 | 16 | 33.82 | 33.01 | 33.82 | 33.01 | 354.00 | 72.09 | S1:M1-nonovl-s0.5-d0.1-new30s; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3_stream__moss__beam2 | beam2 | M2 | 8 | 36.70 | 36.32 | 36.70 | 36.32 | 305.00 | 67.39 | S1:M2-dom-all-m0.05; S6:M2-dom-all-m0.05; S15:M2-dom-all-m0.05 |
| nemotron3_stream__moss__beam2 | beam2 | M3 | 4 | 32.13 | 32.36 | 32.13 | 32.36 | 381.00 | 78.36 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | beam2 | ALL | 28 | 32.13 | 32.36 | 32.13 | 32.36 | 381.00 | 78.36 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | beam2 | ALL+noop | 29 | 32.13 | 32.36 | 32.13 | 32.36 | 381.00 | 78.36 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | best2 | M1 | 16 | 33.47 | 32.74 | 33.40 | 33.94 | 269.00 | 56.32 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M1-nonovl-s0.5-d0.1-new30s; S15:M1-nonovl-s0.5-d0.1-new30s |
| nemotron3_stream__moss__beam2 | best2 | M2 | 8 | 33.47 | 36.06 | 34.13 | 36.01 | 99.00 | 76.19 | S1:M2-dom-all-m0.05; S6:M2-dom-ovl-m0.1; S15:M2-dom-all-m0.05 |
| nemotron3_stream__moss__beam2 | best2 | M3 | 4 | 33.72 | 32.24 | 33.72 | 32.24 | 67.00 | 93.75 | S1:M3-diar+c0.05; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | best2 | ALL | 28 | 33.72 | 32.24 | 33.72 | 33.74 | 51.00 | 84.00 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |
| nemotron3_stream__moss__beam2 | best2 | ALL+noop | 29 | 33.72 | 32.24 | 33.72 | 33.74 | 51.00 | 84.00 | S1:M1-nonovl-s0.5-d0.3-newnone; S6:M3-diar+c0.05; S15:M3-diar+c0.05 |

## ORACLE rows per run (in-sample cpCER %)

| run | anchor | config | D1_mean | R1_mean |
|---|---|---|---|---|
| diarizen_v2 | moss | noop | 38.72 | 37.83 |
| diarizen_v2 | moss | ORACLE-map | 49.01 | 44.99 |
| diarizen_v2 | moss | ORACLE-map-nonovl | 45.59 | 40.46 |
| diarizen_v2 | moss | ORACLE-select | 38.49 | 37.51 |
| diarizen_v2 | best | noop | 34.19 | 36.46 |
| diarizen_v2 | best | ORACLE-map | 49.02 | 44.94 |
| diarizen_v2 | best | ORACLE-map-nonovl | 45.62 | 40.44 |
| diarizen_v2 | best | ORACLE-select | 34.11 | 36.42 |
| diarizen_v2 | moss | ORACLE best-of-grid/rec | 36.71 | 35.09 |
| diarizen_v2 | best | ORACLE best-of-grid/rec | 33.23 | 35.05 |
| diarizen_v2__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| diarizen_v2__moss__beam2 | beam2 | ORACLE-map | 48.89 | 44.98 |
| diarizen_v2__moss__beam2 | beam2 | ORACLE-map-nonovl | 45.40 | 41.10 |
| diarizen_v2__moss__beam2 | beam2 | ORACLE-select | 38.24 | 37.12 |
| diarizen_v2__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| diarizen_v2__moss__beam2 | best2 | ORACLE-map | 48.89 | 44.99 |
| diarizen_v2__moss__beam2 | best2 | ORACLE-map-nonovl | 45.18 | 41.12 |
| diarizen_v2__moss__beam2 | best2 | ORACLE-select | 33.95 | 35.75 |
| diarizen_v2__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 36.23 | 34.57 |
| diarizen_v2__moss__beam2 | best2 | ORACLE best-of-grid/rec | 33.28 | 34.32 |
| diarizen_v2_nmoss | moss | noop | 38.72 | 37.83 |
| diarizen_v2_nmoss | moss | ORACLE-map | 52.45 | 49.03 |
| diarizen_v2_nmoss | moss | ORACLE-map-nonovl | 49.99 | 45.00 |
| diarizen_v2_nmoss | moss | ORACLE-select | 38.24 | 37.36 |
| diarizen_v2_nmoss | best | noop | 34.19 | 36.46 |
| diarizen_v2_nmoss | best | ORACLE-map | 52.45 | 48.96 |
| diarizen_v2_nmoss | best | ORACLE-map-nonovl | 49.98 | 44.96 |
| diarizen_v2_nmoss | best | ORACLE-select | 34.22 | 36.44 |
| diarizen_v2_nmoss | moss | ORACLE best-of-grid/rec | 36.10 | 36.22 |
| diarizen_v2_nmoss | best | ORACLE best-of-grid/rec | 33.24 | 36.21 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ORACLE-map | 52.69 | 49.23 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ORACLE-map-nonovl | 50.02 | 45.92 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ORACLE-select | 37.99 | 36.70 |
| diarizen_v2_nmoss__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ORACLE-map | 52.63 | 49.22 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ORACLE-map-nonovl | 50.00 | 45.92 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ORACLE-select | 33.90 | 35.75 |
| diarizen_v2_nmoss__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 35.72 | 35.79 |
| diarizen_v2_nmoss__moss__beam2 | best2 | ORACLE best-of-grid/rec | 33.28 | 35.66 |
| nemotron3 | moss | noop | 38.72 | 37.83 |
| nemotron3 | moss | ORACLE-map | 34.53 | 32.97 |
| nemotron3 | moss | ORACLE-map-nonovl | 34.07 | 31.72 |
| nemotron3 | moss | ORACLE-select | 37.95 | 37.07 |
| nemotron3 | best | noop | 34.19 | 36.46 |
| nemotron3 | best | ORACLE-map | 34.27 | 32.64 |
| nemotron3 | best | ORACLE-map-nonovl | 33.71 | 31.42 |
| nemotron3 | best | ORACLE-select | 33.59 | 36.15 |
| nemotron3 | moss | ORACLE best-of-grid/rec | 32.76 | 31.46 |
| nemotron3 | best | ORACLE best-of-grid/rec | 32.98 | 31.14 |
| nemotron3@t0.3 | moss | noop | 38.72 | 37.83 |
| nemotron3@t0.3 | moss | ORACLE-map | 34.51 | 33.18 |
| nemotron3@t0.3 | moss | ORACLE-map-nonovl | 33.98 | 31.84 |
| nemotron3@t0.3 | moss | ORACLE-select | 37.97 | 37.07 |
| nemotron3@t0.3 | best | noop | 34.19 | 36.46 |
| nemotron3@t0.3 | best | ORACLE-map | 34.55 | 33.12 |
| nemotron3@t0.3 | best | ORACLE-map-nonovl | 34.00 | 31.80 |
| nemotron3@t0.3 | best | ORACLE-select | 33.59 | 36.13 |
| nemotron3@t0.3 | moss | ORACLE best-of-grid/rec | 32.55 | 31.62 |
| nemotron3@t0.3 | best | ORACLE best-of-grid/rec | 32.72 | 31.63 |
| nemotron3@t0.3__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| nemotron3@t0.3__moss__beam2 | beam2 | ORACLE-map | 34.08 | 32.94 |
| nemotron3@t0.3__moss__beam2 | beam2 | ORACLE-map-nonovl | 33.62 | 31.71 |
| nemotron3@t0.3__moss__beam2 | beam2 | ORACLE-select | 37.62 | 36.35 |
| nemotron3@t0.3__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| nemotron3@t0.3__moss__beam2 | best2 | ORACLE-map | 34.09 | 32.89 |
| nemotron3@t0.3__moss__beam2 | best2 | ORACLE-map-nonovl | 33.44 | 31.74 |
| nemotron3@t0.3__moss__beam2 | best2 | ORACLE-select | 33.13 | 35.50 |
| nemotron3@t0.3__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 32.20 | 31.45 |
| nemotron3@t0.3__moss__beam2 | best2 | ORACLE best-of-grid/rec | 32.47 | 31.11 |
| nemotron3@t0.4 | moss | noop | 38.72 | 37.83 |
| nemotron3@t0.4 | moss | ORACLE-map | 34.43 | 32.92 |
| nemotron3@t0.4 | moss | ORACLE-map-nonovl | 34.01 | 31.69 |
| nemotron3@t0.4 | moss | ORACLE-select | 37.95 | 37.08 |
| nemotron3@t0.4 | best | noop | 34.19 | 36.46 |
| nemotron3@t0.4 | best | ORACLE-map | 34.48 | 32.75 |
| nemotron3@t0.4 | best | ORACLE-map-nonovl | 34.02 | 31.58 |
| nemotron3@t0.4 | best | ORACLE-select | 33.55 | 36.14 |
| nemotron3@t0.4 | moss | ORACLE best-of-grid/rec | 32.51 | 31.41 |
| nemotron3@t0.4 | best | ORACLE best-of-grid/rec | 32.92 | 31.29 |
| nemotron3@t0.4__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| nemotron3@t0.4__moss__beam2 | beam2 | ORACLE-map | 34.03 | 32.68 |
| nemotron3@t0.4__moss__beam2 | beam2 | ORACLE-map-nonovl | 33.72 | 31.63 |
| nemotron3@t0.4__moss__beam2 | beam2 | ORACLE-select | 37.61 | 36.45 |
| nemotron3@t0.4__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| nemotron3@t0.4__moss__beam2 | best2 | ORACLE-map | 34.12 | 32.57 |
| nemotron3@t0.4__moss__beam2 | best2 | ORACLE-map-nonovl | 33.54 | 31.56 |
| nemotron3@t0.4__moss__beam2 | best2 | ORACLE-select | 33.13 | 35.48 |
| nemotron3@t0.4__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 32.09 | 31.31 |
| nemotron3@t0.4__moss__beam2 | best2 | ORACLE best-of-grid/rec | 32.63 | 31.21 |
| nemotron3__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| nemotron3__moss__beam2 | beam2 | ORACLE-map | 34.07 | 32.67 |
| nemotron3__moss__beam2 | beam2 | ORACLE-map-nonovl | 33.63 | 31.59 |
| nemotron3__moss__beam2 | beam2 | ORACLE-select | 37.62 | 36.56 |
| nemotron3__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| nemotron3__moss__beam2 | best2 | ORACLE-map | 33.93 | 32.22 |
| nemotron3__moss__beam2 | best2 | ORACLE-map-nonovl | 33.19 | 31.17 |
| nemotron3__moss__beam2 | best2 | ORACLE-select | 33.18 | 35.52 |
| nemotron3__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 32.42 | 31.23 |
| nemotron3__moss__beam2 | best2 | ORACLE best-of-grid/rec | 32.78 | 30.80 |
| nemotron3_stream | moss | noop | 38.72 | 37.83 |
| nemotron3_stream | moss | ORACLE-map | 34.86 | 34.87 |
| nemotron3_stream | moss | ORACLE-map-nonovl | 34.28 | 32.97 |
| nemotron3_stream | moss | ORACLE-select | 38.08 | 37.25 |
| nemotron3_stream | best | noop | 34.19 | 36.46 |
| nemotron3_stream | best | ORACLE-map | 34.54 | 34.39 |
| nemotron3_stream | best | ORACLE-map-nonovl | 33.75 | 32.55 |
| nemotron3_stream | best | ORACLE-select | 33.66 | 36.41 |
| nemotron3_stream | moss | ORACLE best-of-grid/rec | 32.66 | 32.78 |
| nemotron3_stream | best | ORACLE best-of-grid/rec | 32.96 | 32.63 |
| nemotron3_stream__moss__beam2 | beam2 | noop | 38.44 | 37.56 |
| nemotron3_stream__moss__beam2 | beam2 | ORACLE-map | 34.45 | 34.47 |
| nemotron3_stream__moss__beam2 | beam2 | ORACLE-map-nonovl | 33.95 | 32.93 |
| nemotron3_stream__moss__beam2 | beam2 | ORACLE-select | 37.74 | 36.67 |
| nemotron3_stream__moss__beam2 | best2 | noop | 34.09 | 35.84 |
| nemotron3_stream__moss__beam2 | best2 | ORACLE-map | 34.17 | 34.26 |
| nemotron3_stream__moss__beam2 | best2 | ORACLE-map-nonovl | 33.54 | 32.70 |
| nemotron3_stream__moss__beam2 | best2 | ORACLE-select | 33.47 | 35.73 |
| nemotron3_stream__moss__beam2 | beam2 | ORACLE best-of-grid/rec | 32.13 | 32.36 |
| nemotron3_stream__moss__beam2 | best2 | ORACLE best-of-grid/rec | 32.97 | 32.24 |

## Per-recording, key configs

| run | anchor | config | 20260909-1_D1 | 20260909-6_D1 | 20260915-6_D1 | 20260909-1_R1 | 20260909-6_R1 | 20260915-6_R1 | D1_mean | R1_mean | moves | moves_anchor_nonovl | moves_anchor_ovl | ORACLE_move_acc_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nemotron3__moss__beam2 | beam2 | noop | 31.30 | 64.12 | 19.92 | 32.64 | 59.09 | 20.95 | 38.44 | 37.56 | - | - | - | - |
| nemotron3__moss__beam2 | beam2 | M1-nonovl-s0.5-d0.1-new30s | 29.80 | 51.27 | 19.96 | 29.00 | 50.54 | 15.02 | 33.68 | 31.52 | 379.00 | 379.00 | 0.00 | 82.22 |
| nemotron3__moss__beam2 | beam2 | M1-all-s0.5-d0.3-new30s | 29.64 | 49.61 | 20.22 | 29.50 | 51.08 | 15.47 | 33.16 | 32.02 | 774.00 | 360.00 | 414.00 | 78.05 |
| nemotron3__moss__beam2 | beam2 | M2-dom-ovl-m0.1 | 31.16 | 63.92 | 20.15 | 32.89 | 59.13 | 21.03 | 38.41 | 37.68 | 60.00 | 0.00 | 60.00 | 92.31 |
| nemotron3__moss__beam2 | beam2 | M2-dom-all-m0.05 | 29.35 | 59.34 | 20.15 | 32.86 | 55.30 | 21.08 | 36.28 | 36.42 | 295.00 | 179.00 | 116.00 | 67.42 |
| nemotron3__moss__beam2 | beam2 | M3-diar | 31.30 | 53.30 | 19.92 | 29.03 | 59.09 | 14.92 | 34.84 | 34.34 | 164.00 | 103.00 | 61.00 | 81.82 |
| nemotron3__moss__beam2 | beam2 | M3-diar+c0.05 | 29.40 | 48.00 | 19.92 | 28.24 | 53.82 | 14.92 | 32.44 | 32.33 | 375.00 | 314.00 | 61.00 | 78.29 |
| nemotron3__moss__beam2 | best2 | noop | 29.40 | 52.95 | 19.92 | 32.76 | 53.82 | 20.95 | 34.09 | 35.84 | - | - | - | - |
| nemotron3__moss__beam2 | best2 | M1-nonovl-s0.5-d0.1-new30s | 29.78 | 49.75 | 19.96 | 29.00 | 49.23 | 15.02 | 33.16 | 31.08 | 317.00 | 317.00 | 0.00 | 70.00 |
| nemotron3__moss__beam2 | best2 | M1-all-s0.5-d0.3-new30s | 29.41 | 49.16 | 20.22 | 29.50 | 49.86 | 15.47 | 32.93 | 31.61 | 738.00 | 295.00 | 443.00 | 70.97 |
| nemotron3__moss__beam2 | best2 | M2-dom-ovl-m0.1 | 29.27 | 52.73 | 20.15 | 33.02 | 53.86 | 21.03 | 34.05 | 35.97 | 70.00 | 0.00 | 70.00 | 81.25 |
| nemotron3__moss__beam2 | best2 | M2-dom-all-m0.05 | 29.31 | 50.43 | 20.15 | 33.06 | 53.92 | 21.08 | 33.29 | 36.02 | 185.00 | 56.00 | 129.00 | 65.31 |
| nemotron3__moss__beam2 | best2 | M3-diar | 29.40 | 52.95 | 19.92 | 28.81 | 53.82 | 14.92 | 34.09 | 32.52 | 34.00 | 28.00 | 6.00 | 100.00 |
| nemotron3__moss__beam2 | best2 | M3-diar+c0.05 | 29.40 | 51.86 | 19.92 | 28.24 | 53.45 | 14.92 | 33.72 | 32.20 | 68.00 | 62.00 | 6.00 | 93.75 |
| nemotron3 | moss | noop | 31.68 | 64.25 | 20.23 | 32.57 | 60.00 | 20.92 | 38.72 | 37.83 | - | - | - | - |
| nemotron3 | moss | M1-nonovl-s0.5-d0.1-new30s | 30.18 | 51.41 | 20.44 | 28.76 | 51.23 | 15.07 | 34.01 | 31.69 | 327.00 | 327.00 | 0.00 | 82.14 |
| nemotron3 | moss | M2-dom-ovl-m0.1 | 31.54 | 64.33 | 20.33 | 32.80 | 60.45 | 21.03 | 38.73 | 38.09 | 96.00 | 0.00 | 96.00 | 81.48 |
| nemotron3 | moss | M3-diar+c0.05 | 29.77 | 48.41 | 20.23 | 28.19 | 55.69 | 14.97 | 32.81 | 32.95 | 349.00 | 285.00 | 64.00 | 81.51 |
| nemotron3 | best | noop | 29.77 | 52.58 | 20.23 | 32.72 | 55.69 | 20.96 | 34.19 | 36.46 | - | - | - | - |
| nemotron3 | best | M1-nonovl-s0.5-d0.1-new30s | 30.18 | 50.29 | 20.44 | 28.76 | 50.27 | 15.07 | 33.64 | 31.37 | 254.00 | 254.00 | 0.00 | 68.24 |
| nemotron3 | best | M2-dom-ovl-m0.1 | 29.62 | 52.42 | 20.33 | 32.96 | 56.09 | 21.07 | 34.12 | 36.71 | 110.00 | 0.00 | 110.00 | 82.14 |
| nemotron3 | best | M3-diar+c0.05 | 29.77 | 50.32 | 20.23 | 28.19 | 55.14 | 14.97 | 33.44 | 32.77 | 73.00 | 66.00 | 7.00 | 88.57 |
| diarizen_v2 | moss | M1-nonovl-s0.5-d0.1-new30s | 33.73 | 81.52 | 20.31 | 33.04 | 72.82 | 16.95 | 45.18 | 40.93 | 483.00 | 483.00 | 0.00 | 18.34 |
| diarizen_v2 | moss | M2-dom-ovl-m0.1 | 31.71 | 64.13 | 20.31 | 33.00 | 60.14 | 21.98 | 38.71 | 38.37 | 139.00 | 0.00 | 139.00 | 78.95 |
| diarizen_v2 | moss | M2-dom-all-m0.05 | 29.85 | 60.42 | 20.35 | 32.98 | 55.79 | 22.43 | 36.87 | 37.07 | 364.00 | 180.00 | 184.00 | 66.32 |
| diarizen_v2 | moss | M3-diar+c0.05 | 33.53 | 60.13 | 22.71 | 32.52 | 61.50 | 17.21 | 38.79 | 37.08 | 495.00 | 268.00 | 227.00 | 63.55 |
| diarizen_v2 | best | M1-nonovl-s0.5-d0.1-new30s | 33.73 | 81.19 | 20.31 | 33.09 | 72.71 | 16.90 | 45.08 | 40.90 | 520.00 | 520.00 | 0.00 | 13.09 |
| diarizen_v2 | best | M2-dom-ovl-m0.1 | 29.80 | 52.34 | 20.31 | 33.13 | 55.82 | 22.02 | 34.15 | 36.99 | 151.00 | 0.00 | 151.00 | 81.82 |
| diarizen_v2 | best | M2-dom-all-m0.05 | 29.81 | 49.68 | 20.35 | 33.22 | 55.96 | 22.40 | 33.28 | 37.19 | 264.00 | 65.00 | 199.00 | 68.63 |
| diarizen_v2 | best | M3-diar+c0.05 | 33.53 | 60.78 | 22.71 | 32.52 | 61.72 | 17.21 | 39.00 | 37.15 | 457.00 | 232.00 | 225.00 | 42.59 |

