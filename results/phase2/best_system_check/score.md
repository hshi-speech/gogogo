# Scores (results/phase2/best_system_check)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | moss-r18__compose-insample | 28.48 | 15.32 | 3.90 | 9.26 | 29.08 | 10.56 | 4 | 4 |
| 20260909-1_R1 | moss-r18__compose-insample | 27.15 | 14.15 | 3.66 | 9.33 | 28.32 | 10.32 | 4 | 4 |
| 20260909-6_D1 | moss-r18__compose-insample | 46.48 | 19.39 | 8.67 | 18.41 | 46.53 | 40.80 | 4 | 4 |
| 20260909-6_R1 | moss-r18__compose-insample | 52.24 | 27.10 | 7.08 | 18.06 | 45.28 | 47.88 | 4 | 4 |
| 20260915-6_D1 | moss-r18__compose-insample | 18.57 | 6.67 | 1.54 | 10.36 | 21.80 | 18.32 | 4 | 5 |
| 20260915-6_R1 | moss-r18__compose-insample | 14.83 | 4.73 | 1.58 | 8.53 | 18.26 | 18.66 | 4 | 5 |
| **MEAN D1** (3 rec.) | | 31.18 | 13.80 | 4.71 | 12.68 | 32.47 | 23.23 | | |
| **MEAN R1** (3 rec.) | | 31.41 | 15.33 | 4.11 | 11.97 | 30.62 | 25.62 | | |
| **MEAN ALL** (6 rec.) | | 31.29 | 14.56 | 4.41 | 12.32 | 31.55 | 24.42 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
