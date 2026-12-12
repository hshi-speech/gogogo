## Summary and verdicts (pre-registered rule: family LOSO ≤ 31.81 / 31.99 on both tracks, no recording worse than the adopted best by > 0.3 pp)

| experiment | in-sample D1 / R1 | family LOSO D1 / R1 | worst recording vs adopted (LOSO) | verdict |
|---|---|---|---|---|
| R8-A F1 rover3w1.5 {FireRed-LLM, Qwen3} | 31.88 / 32.07 | 31.88 / 32.07 | 20260909-1_D1 +0.37 | NOT ADOPTED |
| R8-A F2 2-of-3 / 3-of-3 {FireRed-AED, FireRed-LLM, Qwen3} against MOSS | 2of3 31.84 / 32.07; **3of3 31.75 / 31.97** | 31.98 / 32.19 (the fold holding out 20260909-1 picks 2of3) | 20260909-1_D1 +0.68 | NOT ADOPTED |
| R8-A F3 rover3w1.5 {FireRed-LLM, FireRed-AED} | 31.93 / 32.13 | 31.93 / 32.13 | 20260909-1_D1 +0.76 | NOT ADOPTED |
| R8-B B1a Nemotron-3 on wpe10 | 31.65 / 32.03 | 31.81 / 32.00 (folds: swap, raw, swap) | +0.02 | NOT ADOPTED (R1 over by 0.01) |
| R8-B B1b Nemotron-3 on peaknorm | 31.84 / 32.78 | = adopted (raw every fold) | — | NO CHANGE (swap never chosen) |
| R8-B B2 ERes2Net-aug centroid embeddings from wpe10 | 31.75 / 32.06 | = adopted (raw every fold) | — | NO CHANGE |
| R8-B B3a FireRed-AED + Qwen3 crops from wpe10 | 31.87 / 32.09 | = adopted (raw every fold) | — | NO CHANGE |
| R8-B B3b FireRed-AED + Qwen3 crops from peaknorm | 31.81 / 31.95 | 31.88 / 32.01 (folds: swap, raw, raw) | 20260909-1_D1 +0.19 | NOT ADOPTED |

**The adopted best `moss-asrens2__ovldom__B-dom80` (31.81 / 31.99) stays.** Nothing in R8 passes the rule. Official
re-scoring with `scripts/score_systems.py` (`scored/`) gives the same numbers.

## Interpretation

**FireRedASR2-LLM installs and runs, but on this data it is not a stronger voter.** The already-installed `fireredasr2s`
package supports the LLM variant, so nothing new was installed. Weights are 18.9 GB, the download took 42 s, and
install plus smoke test took about 10 min. Decoding was the model default (beam 3, repetition penalty 3.0) in bf16, peak
17.3 GB. The 1,061 crops took 11.3 min of decoding (14.3 min with model loads). No segment hit the length guard, no
segment tripped the reference-free loop flag, and no output was empty. On the adopted segment set (dev) the speaker-agnostic CER is:

| set (pooled over 6 recordings) | MOSS | FireRed-AED | Qwen3 | FireRed-LLM |
|---|---|---|---|---|
| clean (584 seg) | 25.53 | 28.46 | 29.86 | 28.71 |
| ovl80 (477 seg) | 30.81 | 32.60 | 33.50 | 32.59 |
| both | 28.25 | 30.59 | 31.73 | 30.71 |
| both, 20260909-1 / 20260909-6 / 20260915-6 | 26.38 / 46.02 / 21.94 | 33.84 / 45.80 / 22.13 | 34.97 / 46.86 / 23.32 | 34.01 / 45.48 / 22.41 |

FireRed-LLM is level with FireRed-AED (+0.1 pooled), better than Qwen3, and still behind MOSS by 2.5 pp. As in R6-B it
is best relative to MOSS on 20260909-6 (45.5 vs 46.0). The public-benchmark edge of the LLM over the AED (2.89 vs 3.05
Mandarin) does not carry over to this far-field gaming chat. Its errors are also strongly correlated with the AED's.
Both share the same Conformer encoder family and training data, so the {FL, FR} pair (F3) agrees against MOSS
too often: 2,202 changed characters at ORACLE accuracy 0.54. Swapping FL in for FR next to Qwen3 (F1) gives accuracy
0.57, which matches the adopted pair, but the changes land differently. F1 loses 0.37 pp on 20260909-1_D1, where MOSS
leads most, and gains on 20260909-6_D1. Net it is +0.07 / +0.08.

The one config that beats the adopted best in-sample on both tracks is **unanimity 3-of-3 (F2-3of3: 31.75 / 31.97)**.
Its changes are the most precise of any R6–R8 rule: 1,094 characters at accuracy 0.62 versus 0.58 for the adopted
rule. Five of six recordings improve; 20260909-6_R1 is +0.09. This is the R7-A pattern again: more agreement means
fewer but more precise changes. Here the third voter is good enough that the precision gain slightly outweighs the
lost recall, which Step-Audio-2 was not. But the F2 family is {2of3, 3of3}. The fold that holds out 20260909-1 selects
2of3 on the other two sessions, and 2of3 costs +0.68 on 20260909-1_D1. So the family LOSO is 31.98 / 32.19 and fails.
The gain of 3-of-3 alone is −0.06 / −0.02 in-sample, which is within noise. It is not adopted, and the pre-registered
family is not narrowed after seeing results.

**R8-B: front-ends on the auxiliary components do not help.** This matches F14 for MOSS.
- *B1 Nemotron on wpe10.* Mean DER on the view is 27.28 vs 26.70 raw (dev), with 4 speakers on every recording. M3 then
  makes a different split on 20260909-6_D1 (47.51 → 47.01, −0.50). The ovl80 set also shifts slightly: 30 new segments,
  mostly on 20260909-6_R1, and 20260909-6_R1 gets +0.09. In-sample this is 31.65 / 32.03 and wins D1 only. The LOSO
  composite takes the swap for the two folds where it ties and raw for 20260909-6, so the result is 31.81 / 32.00. It
  fails R1 by 0.01. This is the same single-decision lottery on 20260909-6_D1 seen throughout (R3-F, F21).
- *B1 Nemotron on peaknorm.* Mean DER is lower (26.14), but on 20260915-6_R1 one of the 4 Nemotron channels falls under
  the 3 % speech share. M3 then merges a real speaker (3 hyp speakers vs 5 reference), and that recording goes 15.01 → 17.43.
  Raw is chosen in every fold. Nemotron is not gain-invariant, and peak normalisation changes its speaker count.
- *B2 centroid embeddings from wpe10 crops.* Only 12 segments change label (20260909-6 only): −0.19 on D1, +0.20 on R1.
  Raw is chosen in every fold. WPE leaves the audio almost unchanged (corr ≥ 0.998, F14), so the embeddings barely move.
- *B3 voter crops.* With wpe10, FireRed-AED and Qwen3 get very slightly worse on the set (clean 28.54 / 29.71 vs
  28.46 / 29.86). The ROVER makes changes at accuracy 0.42 vs the adopted best: +0.06 / +0.10, and raw is chosen in every fold.
  With peaknorm, Qwen3 improves slightly and FireRed-AED gets worse on 20260909-1 (clean 32.3 vs 30.9). In-sample this is
  31.81 / 31.95, a tie and −0.04. The fold that holds out 20260909-1 picks peaknorm, which costs +0.19 there, so LOSO is
  31.88 / 32.01 and fails.

**Bottom line for the user's question.** Front-ends on the auxiliary models give only ±0.1–0.5 pp per-recording
swings, none of which survive LOSO. The largest effect is a harmful one: peak normalisation changes Nemotron's speaker
count on one recording. The adopted pipeline's "no front-end anywhere" stays.

**Caveats.** Three sessions only. Each R8-B swap is its own 2-config family, so five comparisons were made, and the B1a
near-pass (R1 +0.01) should be read in that light. FireRed-LLM was decoded once with its documented default and bf16
weights; fp32 does not fit the cap. Apache-2.0 weights; benchmark eligibility is unverified, as for FireRed-AED / Qwen3.
