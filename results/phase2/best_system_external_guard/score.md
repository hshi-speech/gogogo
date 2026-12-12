# Scores (results/phase2/best_system_external_guard)

reference dir: `data/external/prepared/ref`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| A4-L-R004S01C01 | moss-r14a__V7-F2-w3 | 17.65 | 7.88 | 5.19 | 4.58 | 15.98 | 4.56 | 6 | 7 |
| A4-L-R004S02C01 | moss-r14a__V7-F2-w3 | 18.15 | 4.82 | 9.93 | 3.40 | 16.02 | 6.67 | 6 | 7 |
| A4-L-R004S06C01 | moss-r14a__V7-F2-w3 | 7.19 | 3.16 | 2.53 | 1.49 | 7.37 | 2.60 | 7 | 7 |
| ALI-R8008-M8017 | moss-r14a__V7-F2-w3 | 5.83 | 2.06 | 0.26 | 3.51 | 6.68 | 3.19 | 3 | 3 |
| ALI-R8009-M8024 | moss-r14a__V7-F2-w3 | 3.73 | 2.19 | 0.58 | 0.96 | 4.79 | 1.97 | 2 | 2 |
| ALI-R8009-M8027 | moss-r14a__V7-F2-w3 | 4.14 | 2.06 | 0.61 | 1.47 | 5.23 | 1.70 | 2 | 2 |
| **MEAN -** (6 rec.) | | 9.45 | 3.69 | 3.18 | 2.57 | 9.34 | 3.45 | | |
| **MEAN ALL** (6 rec.) | | 9.45 | 3.69 | 3.18 | 2.57 | 9.34 | 3.45 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 6 recordings).
