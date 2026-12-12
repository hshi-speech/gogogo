# Scores (results/phase2/best_system_check_r14)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | moss-r14a__V7-F2-w3 | 28.31 | 15.47 | 3.70 | 9.14 | 28.93 | 10.56 | 4 | 4 |
| 20260909-1_R1 | moss-r14a__V7-F2-w3 | 27.23 | 14.42 | 3.60 | 9.22 | 28.44 | 10.32 | 4 | 4 |
| 20260909-6_D1 | moss-r14a__V7-F2-w3 | 46.78 | 19.61 | 8.78 | 18.38 | 46.77 | 40.80 | 4 | 4 |
| 20260909-6_R1 | moss-r14a__V7-F2-w3 | 52.29 | 27.32 | 7.24 | 17.73 | 45.36 | 47.88 | 4 | 4 |
| 20260915-6_D1 | moss-r14a__V7-F2-w3 | 18.71 | 6.66 | 1.50 | 10.55 | 21.90 | 18.32 | 4 | 5 |
| 20260915-6_R1 | moss-r14a__V7-F2-w3 | 14.95 | 4.84 | 1.48 | 8.63 | 18.36 | 18.66 | 4 | 5 |
| **MEAN D1** (3 rec.) | | 31.27 | 13.91 | 4.66 | 12.69 | 32.53 | 23.23 | | |
| **MEAN R1** (3 rec.) | | 31.49 | 15.53 | 4.11 | 11.86 | 30.72 | 25.62 | | |
| **MEAN ALL** (6 rec.) | | 31.38 | 14.72 | 4.39 | 12.27 | 31.63 | 24.42 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
