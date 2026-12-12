## Verdict
**Cross-front-end fusion works on S, and it passes the pre-registered adoption rule in both voter runs.**
No family was extended after the results were seen. All numbers below were re-scored with `scripts/score_systems.py`
(`scored/`), and DER and speaker labels are unchanged.

| run | family LOSO (hyps) | D1 | R1 | worst recording vs anchor | rule |
|---|---|---|---|---|---|
| v6 (raw/tse/sep) | F2 weighted ROVER (`moss-fefuse__v6-loso-F2`; folds pick w2 / w3 / w3) | **31.43** (−0.38) | **31.74** (−0.25) | +0.01 (20260909-1_R1) | pass |
| v6 | F1 cross-front-end agreement (`v6-loso-F1`; t2 in every fold) | 31.44 | 31.76 | +0.04 (20260915-6_R1) | pass |
| v8 (+ NOTSOFAR CSS) | F2 (`moss-fefuse__v8-loso-F2`; w3 in every fold, so LOSO = in-sample `v8-F2-w3`) | **31.28** (−0.53) | **31.73** (−0.26) | +0.26 (20260915-6_R1) | pass |
| v8 | F1 (`v8-loso-F1`; t3 in every fold) | 31.43 | 31.75 | +0.06 (20260915-6_R1) | pass |
| v8 | F3 front-end ROVER → rover3w1.5 (`v8-loso-F3`) | 31.56 | 31.87 | +0.16 (20260915-6_R1) | pass |

Anchor: `moss-asrens2__ovldom__B-dom80`, 31.81 / 31.99. Under the pre-registered tie-break (lowest (D1 + R1)/2 LOSO
among families that pass), the best is **v8 F2 = F2-w3 with 8 voters: 31.28 / 31.73**. The pre-registration did not
say how to choose *between* the v6 and v8 runs. The CSS-free alternative, **v6 F2 (31.43 / 31.74)**, has a much smaller
worst case (+0.01 vs +0.26). Every v8 config makes 20260915-6_R1 worse (+0.06 to +0.36); v6 F2-w3 and F1-t3 do not.
In v6, F2 sits 0.01 / 0.02 pp below F1, so the tie-break between them is effectively a tie.

## Reading
1. **Front-end agreement makes the votes more precise.** Precision rises with the number of voters behind the top
   non-MOSS option, without a break. In v6 it is 0.19 at k = 1, 0.42 at k = 3, 0.52 at k = 4, 0.60 at k = 5 and 0.65 at
   6/6 (≥ 4: 0.57). In v8 it is 0.16 at k = 1, 0.46 at k = 4, 0.60 at k = 6, 0.68 at k = 7 and 0.65 at 8/8.
   For comparison, the R10-A single-version FR + QW agreement scored 0.48–0.51. The per-ASR grid gives the same
   answer: when all three FR front-ends and all three QW front-ends agree, precision is 0.654 (v6). When one ASR is
   unanimous and the other is absent, it is only 0.37–0.42. So it is agreement across front-ends *and* across ASRs
   that is informative. Repeated decodes of the same ASR are much weaker on their own.
2. **Precision depends on the edit type.** Agreed deletions of MOSS characters are precise at every support level
   (0.52–0.76). These are mostly characters of the other speaker that MOSS leaked into the segment. Substitutions pass
   0.55 only from about 5 voters up. Agreed insertions stay imprecise (0.07–0.43) until unanimity, because they are
   mostly the other speaker's words. F2 succeeds because the MOSS weight (w = 3, against 6 or 8 voters) gates all three
   types together. F1-t3 (unanimity) is the most precise (0.65 / 0.64), but it changes only 437 / 723 characters.
3. **Where the gain lands.** It is concentrated on 20260909-6, the hardest session: −0.5 to −1.0 pp per device for
   every config. 20260909-1 gains −0.2 to −0.6. 20260915-6, where MOSS is already best (15 %), is flat to slightly
   worse, especially once CSS is added. The gain is 0.3–0.5 pp of the 6.3 pp ORACLE ceiling on S.
4. **CSS as an extra front-end.** It adds a little on D1 (F2: 31.43 → 31.28). On R1 it adds nothing (31.74 → 31.73)
   and it costs 20260915-6_R1. All 8 voters were present on every extracted S segment, so the pre-registered
   css-abstain rule never fired. The `.done` marker was already present (13:27:58) when the v6 run finished, so no
   polling was needed.
5. **Direct replacement (the user's question) is clearly negative.** Replacing MOSS's S text by the medoid-backbone
   plurality ROVER of all voters (D-all) gives **+1.16 / +1.41 pp** (v6: 32.97 / 33.39) and +1.20 / +1.36 pp (v8: 33.01 /
   33.35). It is worse on every recording, by up to +2.3 pp on 20260909-1. Replacing by a single ASR's front-end
   consensus is worse still: +2.4 to +3.0 pp on the mean (D-FRc 34.17 / 35.01, D-QWc 34.37 / 34.81 in v6). The
   consensus text's own precision against MOSS is only 0.45–0.47. MOSS has to stay the anchor with a strong vote.
   The fusion helps only as a high-agreement correction layer on top of it.

Caveats: three sessions; gains of 0.25–0.5 pp; LOSO selections are stable for v8 (one config per family in every
fold) and nearly stable for v6 F2 (w2 in one fold). ASR models are FireRedASR2-AED and Qwen3-ASR (Apache-2.0,
eligibility as in R6-B). No training, no GPU, CPU runtime ≈ 1 min per run.
