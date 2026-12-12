# Scores (results/phase2/best_system_check_v6)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | moss-fefuse__v6-F2-w3 | 28.34 | 15.59 | 3.69 | 9.06 | 28.89 | 10.56 | 4 | 4 |
| 20260909-1_R1 | moss-fefuse__v6-F2-w3 | 27.55 | 14.71 | 3.60 | 9.24 | 28.75 | 10.32 | 4 | 4 |
| 20260909-6_D1 | moss-fefuse__v6-F2-w3 | 46.79 | 19.60 | 8.87 | 18.33 | 46.77 | 40.80 | 4 | 4 |
| 20260909-6_R1 | moss-fefuse__v6-F2-w3 | 52.32 | 27.47 | 7.23 | 17.62 | 45.39 | 47.88 | 4 | 4 |
| 20260915-6_D1 | moss-fefuse__v6-F2-w3 | 18.76 | 6.69 | 1.53 | 10.54 | 21.95 | 18.32 | 4 | 5 |
| 20260915-6_R1 | moss-fefuse__v6-F2-w3 | 14.99 | 4.89 | 1.51 | 8.58 | 18.39 | 18.66 | 4 | 5 |
| **MEAN D1** (3 rec.) | | 31.30 | 13.96 | 4.70 | 12.64 | 32.53 | 23.23 | | |
| **MEAN R1** (3 rec.) | | 31.62 | 15.69 | 4.11 | 11.82 | 30.84 | 25.62 | | |
| **MEAN ALL** (6 rec.) | | 31.46 | 14.83 | 4.41 | 12.23 | 31.69 | 24.42 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
