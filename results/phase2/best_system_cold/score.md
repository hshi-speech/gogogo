# Scores (results/phase2/best_system_cold)

reference dir: `hyps/reference`; scorer: mtasr.ensemble.score.score_hyps (cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.

| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-6_R1 | moss-r18__compose-insample | 52.24 | 27.10 | 7.08 | 18.06 | 45.28 | 47.88 | 4 | 4 |
| **MEAN R1** (1 rec.) | | 52.24 | 27.10 | 7.08 | 18.06 | 45.28 | 47.88 | | |
| **MEAN ALL** (1 rec.) | | 52.24 | 27.10 | 7.08 | 18.06 | 45.28 | 47.88 | | |

MEAN = unweighted mean over recordings (per device: the project's per-track metric).
TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from the jsonl cpCER by at most 0.00e+00 (over 1 recordings).
