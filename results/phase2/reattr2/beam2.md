# Task 1 (ledger R3-B follow-up): adopted re-attribution on the beam-search anchor `moss__beam2`

Anchor `moss__beam2` = MOSS-Transcribe-Diarize with `--num-beams 2` (hyps `hyps/moss__beam2`). Pipeline = the adopted `split_A-raw-cos-m0.05` (vestigial split on ERes2NetV2, centroid step m0.05 on ERes2Net-aug, non-overlapped segments), run through `reattr2`'s own grid/pipeline/LOSO code. Its anchor is hard-coded, so the wrapper `mtasr/ensemble/reattr2_anchor.py` re-points it to `moss__beam2` and the per-anchor embedding cache `results/phase2/reattr2/emb_anchor/moss__beam2/`. **Wrapper check on the greedy anchor**: all 25 LOSO families (figures and selected configs) and the adopted config (34.19 / 36.46) are reproduced exactly (`results/phase2/reattr2/anchor_greedy_repro/`).
New embeddings (GPU, cap 2.5 GB, peak reserved 2.49 GB; the MOSS batch and other jobs were left untouched): ERes2NetV2, ERes2Net-aug, CAM++, WeSpeaker, ECAPA and turn re-embeddings of the beam2 segments. The turn re-embeddings needed batch 4 instead of 32 to fit under the cap, which only affects the `turn*` families. Logs: `logs/phase2/reattr2_beam2_embed.log`, `logs/phase2/reattr2_beam2_run.log`.
LOSO = leave one session out (both devices of the held-out session), one parameter set shared by D1 and R1, chosen on the other two sessions by mean D1+R1 cpCER. Choosing beam2 as the anchor is one a-priori choice (R3-B), not a selection, but it is compared on the same six recordings.

## cpCER per recording (%), D1 / R1 macro means

| system | 20260909-1_D1 | 20260909-6_D1 | 20260915-6_D1 | 20260909-1_R1 | 20260909-6_R1 | 20260915-6_R1 | MEAN D1 | DER D1 | MEAN R1 | DER R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| MOSS greedy (standalone) | 31.68 | 64.25 | 20.23 | 32.57 | 60.00 | 20.92 | 38.72 | 26.65 | 37.83 | 28.99 |
| MOSS beam2 (standalone) | 31.30 | 64.12 | 19.92 | 32.64 | 59.09 | 20.95 | 38.44 | 26.26 | 37.56 | 29.22 |
| greedy + adopted pipeline (current best), in-sample | 29.77 | 52.58 | 20.23 | 32.72 | 55.69 | 20.96 | 34.19 | 24.41 | 36.46 | 28.36 |
| **beam2 + adopted pipeline, in-sample** | 29.40 | 52.95 | 19.92 | 32.76 | 53.82 | 20.95 | 34.09 | 24.34 | 35.84 | 28.08 |
| greedy + reattr2 grid, LOSO `third` (current best LOSO) | 29.69 | 54.15 | 20.34 | 32.84 | 55.82 | 21.10 | 34.73 | 24.84 | 36.59 | 28.53 |
| **beam2 + reattr2 grid, LOSO `third`** | 30.20 | 52.95 | 20.44 | 33.38 | 53.82 | 21.08 | 34.53 | 24.70 | 36.09 | 28.60 |
| beam2, LOSO `third+base` | 30.20 | 55.15 | 20.44 | 33.38 | 54.16 | 21.08 | 35.26 | 25.16 | 36.21 | 28.54 |
| beam2, LOSO `all` (whole grid) | 30.20 | 53.98 | 20.44 | 33.38 | 54.54 | 21.08 | 34.87 | 25.05 | 36.33 | 28.66 |
| greedy, LOSO `posthoc-A-only` (post hoc family) | 29.69 | 54.15 | 20.34 | 32.84 | 55.82 | 21.10 | 34.73 | 24.84 | 36.59 | 28.53 |
| beam2, LOSO `posthoc-A-only` (post hoc family) | 29.35 | 52.95 | 19.92 | 32.90 | 53.82 | 21.10 | 34.07 | 24.35 | 35.94 | 28.17 |

Hyps dirs: `moss_transcribe_diarize`, `moss__beam2`, `moss-reattr2__split_A-raw-cos-m0.05`, `moss-reattr2-beam2__split_A-raw-cos-m0.05`, `moss-reattr2__loso-third`, `moss-reattr2-beam2__loso-third`, `moss-reattr2-beam2__loso-third+base`, `moss-reattr2-beam2__loso-all`, `moss-reattr2__loso-posthoc-A-only`, `moss-reattr2-beam2__loso-posthoc-A-only`

## LOSO per reattr2 family: greedy anchor vs beam2 anchor

| family | n_configs | LOSO_D1_greedy | LOSO_R1_greedy | LOSO_D1_beam2 | LOSO_R1_beam2 | selected | dD1 | dR1 |
|---|---|---|---|---|---|---|---|---|
| fuse | 42 | 34.60 | 36.84 | 34.80 | 36.41 | 20260909-1:split+EC-c-z-m0.25; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-c-mean-m0.025 | 0.20 | -0.42 |
| fuse+base | 47 | 34.74 | 36.64 | 34.80 | 36.41 | 20260909-1:split+EC-c-z-m0.25; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-c-mean-m0.025 | 0.06 | -0.22 |
| tf1 | 10 | 34.99 | 36.83 | 35.00 | 36.06 | 20260909-1:split+E-c-cos-m0.05; 20260909-6:split+E-c-cos-m0.1; 20260915-6:split+E-c-cos-m0.075 | 0.02 | -0.77 |
| tf1+base | 15 | 34.79 | 36.64 | 35.08 | 36.25 | 20260909-1:split+E-c-cos-m0.05; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+E-raw-cos-m0 | 0.30 | -0.38 |
| fsplit | 32 | 34.77 | 38.52 | 36.77 | 36.86 | 20260909-1:split[EC-c]+EC-c-mean-m0.1; 20260909-6:split[EC-raw]+E-raw-cos-m0.05; 20260915-6:split[EC-c]+EC-c-mean-m0.075 | 2.00 | -1.66 |
| fsplit+base | 37 | 34.77 | 38.52 | 35.00 | 36.91 | 20260909-1:split[EC-c]+EC-c-mean-m0.1; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+E-raw-cos-m0 | 0.23 | -1.61 |
| turn | 48 | 34.80 | 36.63 | 34.93 | 36.15 | 20260909-1:split+turn[g0.5,reemb,emb]-E-raw-cos-m0; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g0.5,reemb,emb]-E-raw-cos-m0 | 0.13 | -0.48 |
| turn+base | 53 | 34.79 | 36.64 | 34.93 | 36.15 | 20260909-1:split+turn[g0.5,reemb,emb]-E-raw-cos-m0; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g0.5,reemb,emb]-E-raw-cos-m0 | 0.14 | -0.49 |
| turn-mean | 24 | 34.78 | 36.63 | 34.95 | 36.14 | 20260909-1:split+turn[g0.5,mean,emb]-E-raw-cos-m0; 20260909-6:split+turn[g0.5,mean,all]-E-raw-cos-m0.05; 20260915-6:split+turn[g0.5,mean,emb]-E-raw-cos-m0 | 0.17 | -0.49 |
| turn-mean+base | 29 | 34.79 | 36.64 | 34.86 | 36.06 | 20260909-1:split+E-raw-cos-m0; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+E-raw-cos-m0 | 0.07 | -0.57 |
| turn-reemb | 24 | 34.72 | 36.68 | 34.93 | 36.15 | 20260909-1:split+turn[g0.5,reemb,emb]-E-raw-cos-m0; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g0.5,reemb,emb]-E-raw-cos-m0 | 0.20 | -0.53 |
| turn-reemb+base | 29 | 34.79 | 36.64 | 34.93 | 36.15 | 20260909-1:split+turn[g0.5,reemb,emb]-E-raw-cos-m0; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g0.5,reemb,emb]-E-raw-cos-m0 | 0.14 | -0.49 |
| turn-hybrid | 30 | 34.94 | 36.81 | 35.18 | 36.17 | 20260909-1:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1 | 0.24 | -0.64 |
| turn-hybrid+base | 35 | 34.79 | 36.64 | 35.18 | 36.17 | 20260909-1:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1; 20260909-6:split+turn[g1,reemb,all,ovr0.15]-E-raw-cos-m0.05; 20260915-6:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1 | 0.40 | -0.47 |
| turn-fuse | 12 | 35.23 | 36.90 | 34.51 | 36.07 | 20260909-1:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1; 20260909-6:split+turn[g0.5,mean,all]-EC-c-mean-m0.1; 20260915-6:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1 | -0.72 | -0.83 |
| turn-fuse+base | 17 | 34.79 | 36.64 | 35.12 | 36.08 | 20260909-1:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+turn[g1,mean,all,ovr0.15]-EC-c-mean-m0.1 | 0.33 | -0.55 |
| third | 74 | 34.73 | 36.59 | 34.53 | 36.09 | 20260909-1:split+ECAWV-c-mean-m0; 20260909-6:split+A-raw-cos-m0.05; 20260915-6:split+ECAWV-c-mean-m0 | -0.20 | -0.49 |
| third+base | 79 | 34.73 | 36.59 | 35.26 | 36.21 | 20260909-1:split+ECAWV-c-mean-m0; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+ECAWV-c-mean-m0 | 0.54 | -0.38 |
| all | 223 | 34.42 | 36.63 | 34.87 | 36.33 | 20260909-1:split+ECAWV-c-mean-m0; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+ECAWV-c-mean-m0 | 0.46 | -0.30 |
| posthoc-fuse-raw | 14 | 34.60 | 36.84 | 34.43 | 36.20 | 20260909-1:split+EC-raw-z-m0; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-raw-z-m0 | -0.17 | -0.63 |
| posthoc-fuse-raw+base | 19 | 34.74 | 36.64 | 34.43 | 36.20 | 20260909-1:split+EC-raw-z-m0; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-raw-z-m0 | -0.31 | -0.43 |
| posthoc-fuse-raw-mean | 5 | 34.85 | 37.03 | 34.43 | 36.20 | 20260909-1:split+EC-raw-mean-m0; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-raw-mean-m0 | -0.43 | -0.83 |
| posthoc-fuse-raw-mean+base | 10 | 34.74 | 36.64 | 34.43 | 36.20 | 20260909-1:split+EC-raw-mean-m0; 20260909-6:split+EC-raw-mean-m0.05; 20260915-6:split+EC-raw-mean-m0 | -0.31 | -0.43 |
| posthoc-A-only | 5 | 34.73 | 36.59 | 34.07 | 35.94 | 20260909-1:split+A-raw-cos-m0; 20260909-6:split+A-raw-cos-m0.05; 20260915-6:split+A-raw-cos-m0 | -0.66 | -0.65 |
| posthoc-A-only+base | 10 | 34.73 | 36.59 | 34.81 | 36.05 | 20260909-1:split+A-raw-cos-m0; 20260909-6:split+E-raw-cos-m0.05; 20260915-6:split+A-raw-cos-m0 | 0.08 | -0.53 |

Grid-wide: the beam2 anchor beats the greedy anchor on 135/224 configs on D1 and 224/224 on R1 (in-sample device means).

