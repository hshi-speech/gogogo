# Scores (results/phase2/best_system_check_r4)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 29.40 | 15.73 | 5.05 | 8.62 | 29.93 | 10.56 | 4 | 4 |
| 20260909-1_R1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 28.24 | 14.79 | 4.67 | 8.78 | 29.40 | 10.32 | 4 | 4 |
| 20260909-6_D1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 48.00 | 20.65 | 9.71 | 17.65 | 48.14 | 40.80 | 4 | 4 |
| 20260909-6_R1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 53.82 | 28.23 | 7.95 | 17.64 | 46.89 | 47.88 | 4 | 4 |
| 20260915-6_D1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 19.92 | 8.03 | 1.95 | 9.94 | 23.07 | 18.32 | 4 | 5 |
| 20260915-6_R1 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 | 14.92 | 5.18 | 2.09 | 7.64 | 18.31 | 18.66 | 4 | 5 |
| **MEAN D1** (3 rec.) | | 32.44 | 14.80 | 5.57 | 12.07 | 33.71 | 23.23 | | |
| **MEAN R1** (3 rec.) | | 32.33 | 16.07 | 4.91 | 11.35 | 31.53 | 25.62 | | |
| **MEAN ALL** (6 rec.) | | 32.38 | 15.44 | 5.24 | 11.71 | 32.62 | 24.42 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
