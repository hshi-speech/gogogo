# Scores (results/phase2/best_system_check_r7)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | moss-asrens2__ovldom__B-dom80 | 28.88 | 15.83 | 4.25 | 8.80 | 29.36 | 10.56 | 4 | 4 |
| 20260909-1_R1 | moss-asrens2__ovldom__B-dom80 | 27.90 | 14.78 | 4.12 | 9.00 | 29.08 | 10.32 | 4 | 4 |
| 20260909-6_D1 | moss-asrens2__ovldom__B-dom80 | 47.51 | 20.37 | 9.41 | 17.73 | 47.64 | 40.80 | 4 | 4 |
| 20260909-6_R1 | moss-asrens2__ovldom__B-dom80 | 53.06 | 27.51 | 7.80 | 17.74 | 45.91 | 47.88 | 4 | 4 |
| 20260915-6_D1 | moss-asrens2__ovldom__B-dom80 | 19.05 | 7.17 | 1.59 | 10.30 | 22.24 | 18.32 | 4 | 5 |
| 20260915-6_R1 | moss-asrens2__ovldom__B-dom80 | 15.01 | 4.96 | 1.66 | 8.39 | 18.42 | 18.66 | 4 | 5 |
| **MEAN D1** (3 rec.) | | 31.81 | 14.46 | 5.08 | 12.28 | 33.08 | 23.23 | | |
| **MEAN R1** (3 rec.) | | 31.99 | 15.75 | 4.53 | 11.71 | 31.14 | 25.62 | | |
| **MEAN ALL** (6 rec.) | | 31.90 | 15.10 | 4.80 | 12.00 | 32.11 | 24.42 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
