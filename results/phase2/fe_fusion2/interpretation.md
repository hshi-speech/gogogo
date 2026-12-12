## Verdict

**NOT ADOPTED. No family passes the rule.** The adopted best stays `moss-r14a__V7-F2-w3` (31.27 / 31.49; LOSO 31.29 / 31.54).
Seven of the 8 configs pass the precision gate; `V7A-F1-n2` fails it (0.50).
- **F2-V7A** (V7 + FireRed-LLM × 3 + MOSS-crops × 2, every fold picks w4): LOSO **31.22 / 31.55**. D1 improves by 0.07,
  but R1 misses its target by 0.01. Worst recording +0.23 (20260909-1_R1).
- **F2-V7L** (V7 + FireRed-LLM × 3): LOSO **31.22 / 31.56**. R1 misses by 0.02. Worst recording +0.25 (20260909-1_R1).
- **F2-V7M** (V7 + MOSS-crops × 2): LOSO 31.36 / 31.63. Worst recording +0.33, which also breaks the per-recording clause.
- **F1-V7A-n3**: LOSO 31.38 / 31.69. Worse on 5 of 6 recordings.

All LOSO numbers are within ±0.07 of the adopted best on each track. Every family loses on 20260909-1_R1 (+0.23…+0.33),
the recording where VibeVoice's gain was concentrated in R14-A. The D1 gains (−0.07) are of the same order as the fold
noise. In-sample, no config beats V7-F2-w3 on both tracks (best D1 `V7L-F2-w4` 31.18 / R1 31.56; best R1 `V7L-F2-w3`
31.50 = +0.01).

## Reading

1. **MOSS re-decoding the TSE / sep crops is a very poor voter.** Its segment CER on S is **84.3 (tse) / 89.4 (sep)**
   against MOSS-anchor 45.9, FireRed / Qwen3 57.5–60.5 and FireRed-LLM 58.7–61.5. On the VV-covered subset it is
   60.8 / 64.7 vs MOSS 33.8. The causes:
   - **It is a diarizing model, and the text of every speaker it hears is concatenated, as pre-registered.** The
     residual other-speaker speech in the crops comes out as text, so its output is 2–4 characters per segment longer
     than the anchor's.
   - **On 20260909-6 it hallucinates.** CER is 124–160 % there.
   - **On 20260915-6_D1 sep it loops.** 14 length-cap hits over the sep runs; 35 vs 22 characters per segment.

   Its errors are fairly independent (mean J_same 0.16–0.17 with the other groups, vs 0.20–0.28 among FR / QW / FL). But
   it proposes so many wrong insertions that an option backed by MO alone is right 5 % of the time (5,389 chars). V7M is
   the only family that also breaks the per-recording clause. MOSS on the clean crops does **not** behave like an
   independent copy of MOSS: the crop changes what MOSS hears, and it transcribes the leakage.
2. **FireRed-LLM is a decent voter but correlated with FireRed-AED** (F30 confirmed on S). Its CER on S is 58.7–61.5,
   level with the AED (58.6–60.5). Its J_same with FR on the same front-end is 0.36, vs 0.25–0.27 with Qwen3 and 0.10
   with VV; the mean is 0.28 FL–FR vs 0.23 FL–QW.
3. **Precision-by-support.** When either new group agrees, the V7 top option is more precise at every V7 support level k7:
   - **FL agreeing:** k7 = 3: 0.33 → 0.46; 4: 0.41 → 0.53; 5: 0.56 → 0.60; 6: 0.58 → 0.65; 7: 0.39 → 0.79.
   - **MO agreeing:** gains only at k7 ≤ 4 (2: 0.28 → 0.41; 4: 0.45 → 0.57). At k7 ≥ 5 it is not higher
     (6: 0.69 → 0.62; 7: 0.80 → 0.74).

   These gains are smaller than VibeVoice's in R14-A (+0.12…+0.17 at equal k6). Two reasons:
   - The new voters are correlated with voters already in the pool.
   - Most high-support edits are already backed by FL anyway: at k7 ≥ 4 the "without FL" cells are small (9–223 chars).

   In plain vote counts, the extra 3–5 voters dilute the support scale. At V7A, k = 6 of 12 is 0.45 and k = 8 is 0.56,
   while V7 alone gives 0.65 at k = 6 of 7. Weighted ROVER therefore makes 1.2–1.6× more edits than V7-F2-w3 (1,492–2,123
   vs 1,334 chars) at lower precision (0.58–0.63 vs 0.62). Only w4 recovers V7's precision, and then it edits about as
   much as V7 does.
4. **Group diversity is the useful signal, as before.** At V7A, the precision of the top option by number of distinct
   groups is 1 → 0.11, 2 → 0.30, 3 → 0.44, 4 → 0.54, 5 → 0.69 (248 chars). By pattern: FL+FR+QW 0.46, +MO 0.53,
   +VV 0.70, all five 0.69. The 5-group cell is too small to move cpCER. F1-n3 (≥ 3 of 5 groups, with ≥ 2 versions inside
   each multi-version group) reaches 0.59 but its deletions are less precise (0.68 vs 0.74). It loses on 5 of 6 recordings.
5. **Bottom line.** Adding more correlated or noisy voters to the V7 fusion does not help on this data. The R14-A lesson
   holds: what pays is *independence and quality together*. FireRed-LLM is good but not independent; MOSS-on-crops is
   independent but poor. R13-A is closed. If voters are revisited, the only candidate pattern is a voter whose J_same with
   the pool is ≤ 0.12 (like VV). The FL and MO caches stay available.

Caveats: three sessions; the differences are 0.01–0.07 pp at LOSO level, below the fold noise. The amendment (V7 base,
VV as a fifth F1 group) was written before any number. FireRed-LLM's raw-crop and MOSS-crop runs were completed in this
resume with the pre-registered settings (GPU ≈ 53 min process time over both sessions; resume ≈ 15 min wall).
