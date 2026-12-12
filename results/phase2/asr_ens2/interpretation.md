## Summary and verdicts (pre-registered rule: family LOSO ≤ 32.22 / 32.22 on both tracks, no recording worse than the adopted best by > 0.3 pp)

| experiment | LOSO D1 / R1 | worst recording vs adopted | verdict |
|---|---|---|---|
| R7-A F1 rover3 {MOSS 1.5, FR or QW, Step-Audio-2} (2 configs) | 32.36 / 32.27 | 20260909-1_D1 +0.73 | NOT ADOPTED |
| R7-A F2 k-of-n against MOSS over {FR, QW, SA (, SV)} (4) | 32.39 / 32.30 | 20260909-1_D1 +0.69 | NOT ADOPTED |
| R7-A F3 CER-rank weights (4; per-fold ranks) | 32.28 / 32.19 | 20260909-1_D1 +0.31 | NOT ADOPTED (D1 over by 0.06, worst +0.31) |
| **R7-B** adopted rule also on overlapped segments with a ≥ 80 % single dominant Nemotron speaker ({dom80, dom90}) | **31.81 / 31.99** | 20260915-6_R1 −0.02 (every recording better or equal) | **ADOPT** → `hyps/moss-asrens2__ovldom__B-dom80` (LOSO picks dom80 in all 3 folds, so LOSO = in-sample) |

New best: `moss-asrens2__ovldom__B-dom80`: D1 **31.81** (28.88 / 47.51 / 19.05), R1 **31.99** (27.90 / 53.06 / 15.01);
speaker-agnostic CER 33.08 / 31.14 (adopted 33.46 / 31.32); CER_ovl 36.91 / 35.10 (adopted 37.31 / 35.33);
labels, times and DER unchanged. Re-scored with `scripts/score_systems.py` (`scored/`): identical.

## Interpretation

**Models.** Only one of the three candidate voters could run within the brief's limits. FireRedASR2-LLM has 18.9 GB of
weights, above the 10 GB cap. Kimi-Audio-7B-Instruct needs 19.5 GB for its bf16 LLM alone, above the 20 GB GPU cap. Step-Audio-2-mini
(Apache-2.0) ran on all 584 clean segments: 7.1 min of decoding, RTF 0.15, peak 16.9 GB. It is a **much weaker voter on
this data**: pooled clean-segment CER 45.9 vs MOSS 25.5, FR 28.5, QW 29.9, SenseVoice 35.2. Two reasons. (i) 5 greedy
repetition loops; one 2 s segment emits 「研究」 128 times. These alone add about 11 pp pooled. Excluding them by a reference-free
length flag (SA chars > 2 × MOSS chars + 10; `sa_loops.json`) gives 34.8, level with SenseVoice. (ii) It switches into a dialect mode (`<四川>` on 49 of 112 segments of
20260909-1_R1) and paraphrases game jargon (B小 → 必修二, 拱门 → 过门). This is the same domain failure F20 described,
but stronger. It is close to MOSS only on 20260915-6_R1 (17.8 vs 16.9). The decoding was the official example's (greedy,
fresh GenerationConfig) and was fixed before scoring. No repetition penalty was added afterwards.

**R7-A: adding a weak voter dilutes the agreement signal.** Replacing either partner in the adopted pair with SA
(F1) gives changes with ORACLE accuracy 0.50–0.51, against 0.56 for FR+QW. This is a coin flip and loses 0.5–0.7 pp on
20260909-1, where MOSS leads most. F2 with SA as a third voter: `2of3` changes more characters (879) at lower accuracy
(0.53). `3of3` and `3of4` (unanimity among the other voters) are more precise (0.58–0.59, net −58 / −98 window errors).
Because they demand more agreement, they fire less, and in-sample they tie the adopted config: 32.24 / 32.19 vs 32.19 / 32.13.
F3: the CER ranks were identical in every fold (MOSS > FR > QW > SV > SA), so the weights did not depend on the fold.
`V5-lin` reproduces the adopted cpCER in-sample (32.22 / 32.12). Its LOSO composite loses 20260909-1_D1 by 0.31 pp,
because the fold that holds out 20260909-1 selects `V5-lin` and `V5-lin` changes 290 characters there at accuracy 0.48.
None of the 10 R7-A configs beats the adopted one on both tracks in-sample. The R7 hypothesis ("more voters raise the
precision and count of correct agreements") holds only for unanimity rules, and only on precision. Their count of
correct changes drops, so the net effect is flat. A useful extra voter must be roughly as accurate as FR/QW and
independent of them. Step-Audio-2-mini is neither on this data.

**R7-B: the clean-segment rule transfers to Nemotron-dominated overlapped segments.** About 80 % of the remaining
error is in overlapped segments. 477 of the 1725 overlapped anchor segments ≥ 1 s have a single active Nemotron
speaker on ≥ 80 % of their frames (only 115 at ≥ 90 %). On 447 of the 477 (94 %) the dominant Nemotron speaker is the
segment's own Hungarian-mapped speaker; all 30 mismatches are on 20260909-6. On these segments the FR+QW agreement
rule changes 710 more characters than the adopted system (on the added segments only), with ORACLE accuracy 0.52–0.65 per recording
(306 / 194 segments improved / worsened over the whole system vs 155 / 112 for the adopted one). The gain is −0.38 / −0.14 pp
in-sample, LOSO identical. It is spread over all six recordings: 20260915-6_D1 −0.63, 20260909-6_R1 −0.35, 20260909-6_D1 −0.25,
20260909-1_D1 −0.24, 20260909-1_R1 −0.04, 20260915-6_R1 −0.02. The ≥ 90 % control is smaller (32.18 / 32.08) because it
covers only a quarter of the segments. It is not more accurate: 0.47–0.79 on 13–33 segments per recording. The 0.8
threshold was fixed before scoring, and dom80 wins every fold. A MOSS "overlapped" segment is often overlapped only at
its edges. When Nemotron sees one speaker for ≥ 80 % of it, the crop is effectively clean speech with a short tail
from another speaker. The edge words of that tail are what the 0.2 s pad and the overlap mark were guarding against, and
the agreement rule rarely acts on them. This is the first text-level gain on overlapped segments (F23 had closed only
label-level operations).

**Caveats.** Three sessions only. Gain −0.38 / −0.14, and the R1 part is small (two of three R1 recordings within
−0.04). The adopted rule is unchanged, only its segment set grows, but the dominance threshold is one more choice
(two-config family). FireRedASR2-AED and Qwen3-ASR are the same external models as in R6-B: open Apache-2.0 weights,
benchmark eligibility unverified. If they are not eligible, the fallback is still the round-4 system (32.44 / 32.33).
