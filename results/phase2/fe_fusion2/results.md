# R13-A (resumed on the V7 base) — more independent voters for the fusion on S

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


## Verdict (adoption rule: family LOSO ≤ 31.29 / 31.54 and no recording > +0.3 pp vs `moss-r14a__V7-F2-w3`)

| family | configs picked | LOSO D1 | LOSO R1 | worst recording | rule |
|---|---|---|---|---|---|
| F2-V7M | V7M-F2-w3, V7M-F2-w4 | 31.36 | 31.63 | +0.33 | **FAIL** |
| F2-V7A | V7A-F2-w4 | 31.22 | 31.55 | +0.23 | **FAIL** |
| F2-V7L | V7L-F2-w3, V7L-F2-w4 | 31.22 | 31.56 | +0.25 | **FAIL** |
| F1-V7A | V7A-F1-n3 | 31.38 | 31.69 | +0.24 | **FAIL** |

LOSO over all gated configs (reported only, not a candidate): D1 31.22 / R1 31.56.

Reproduction check: `V7-F2-w3` recomputed by this code differs from `moss-r14a__V7-F2-w3` on 0 segments.

## System scores (cpCER %, Δ vs adopted best `moss-r14a__V7-F2-w3` per recording)

Gated configs: ['V7L-F2-w3', 'V7L-F2-w4', 'V7M-F2-w3', 'V7M-F2-w4', 'V7A-F2-w3', 'V7A-F2-w4', 'V7A-F1-n3']. in-sample rows choose nothing; LOSO rows choose the config per held-out session on the other two sessions (both devices, mean cpCER), shared across devices. D1 / R1 = macro over the 3 sessions per device, never combined. S/I/D = cpCER sub / ins / del rates. chars = characters changed vs the MOSS base text over the 6 recordings (all of S, incl. the adopted V7 edits).

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 | chars sub/ins vs MOSS base | picks (0909-1 / 0909-6 / 0915-6) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-r14a__V7-F2-w3 | adopted | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 | 814/97 | - |
| V7L-F2-w3 | in-sample | 31.24 | 31.50 | 28.30 (-0.01) | 27.30 (+0.07) | 46.74 (-0.04) | 52.19 (-0.11) | 18.69 (-0.02) | 15.01 (+0.06) | 0.07 | 14.12/4.43/12.69 | 15.53/4.02/11.94 | 1286/167 | - |
| V7L-F2-w4 | in-sample | 31.18 | 31.56 | 28.24 (-0.07) | 27.49 (+0.25) | 46.66 (-0.12) | 52.21 (-0.08) | 18.64 (-0.07) | 14.98 (+0.03) | 0.25 | 13.96/4.58/12.64 | 15.68/4.07/11.81 | 937/113 | - |
| V7M-F2-w3 | in-sample | 31.35 | 31.61 | 28.32 (+0.01) | 27.57 (+0.33) | 46.94 (+0.16) | 52.34 (+0.04) | 18.78 (+0.07) | 14.92 (-0.03) | 0.33 | 13.93/4.66/12.76 | 15.65/4.08/11.88 | 942/107 | - |
| V7M-F2-w4 | in-sample | 31.40 | 31.57 | 28.47 (+0.16) | 27.38 (+0.15) | 46.93 (+0.15) | 52.34 (+0.04) | 18.82 (+0.11) | 14.99 (+0.04) | 0.16 | 14.04/4.75/12.61 | 15.53/4.17/11.87 | 591/52 | - |
| V7A-F2-w3 | in-sample | 31.31 | 31.56 | 28.39 (+0.08) | 27.41 (+0.17) | 46.85 (+0.07) | 52.25 (-0.04) | 18.69 (-0.02) | 15.03 (+0.08) | 0.17 | 14.13/4.41/12.76 | 15.71/3.96/11.90 | 1351/164 | - |
| V7A-F2-w4 | in-sample | 31.22 | 31.55 | 28.27 (-0.04) | 27.46 (+0.23) | 46.71 (-0.07) | 52.23 (-0.07) | 18.67 (-0.04) | 14.97 (+0.02) | 0.23 | 13.97/4.55/12.69 | 15.70/4.04/11.80 | 1022/112 | - |
| V7A-F1-n3 | in-sample | 31.38 | 31.69 | 28.55 (+0.24) | 27.47 (+0.24) | 46.67 (-0.11) | 52.53 (+0.23) | 18.93 (+0.22) | 15.07 (+0.13) | 0.24 | 14.17/4.63/12.59 | 15.75/4.09/11.86 | 721/128 | - |
| loso-F2-V7L | LOSO-F2-V7L | 31.22 | 31.56 | 28.24 (-0.07) | 27.49 (+0.25) | 46.74 (-0.04) | 52.19 (-0.11) | 18.69 (-0.02) | 15.01 (+0.06) | 0.25 | 14.14/4.45/12.63 | 15.58/4.09/11.89 | 1134/156 | V7L-F2-w4 / V7L-F2-w3 / V7L-F2-w3 |
| loso-F2-V7M | LOSO-F2-V7M | 31.36 | 31.63 | 28.32 (+0.01) | 27.57 (+0.33) | 46.94 (+0.16) | 52.34 (+0.04) | 18.82 (+0.11) | 14.99 (+0.04) | 0.33 | 13.99/4.65/12.72 | 15.66/4.08/11.88 | 893/97 | V7M-F2-w3 / V7M-F2-w3 / V7M-F2-w4 |
| loso-F2-V7A | LOSO-F2-V7A | 31.22 | 31.55 | 28.27 (-0.04) | 27.46 (+0.23) | 46.71 (-0.07) | 52.23 (-0.07) | 18.67 (-0.04) | 14.97 (+0.02) | 0.23 | 13.97/4.55/12.69 | 15.70/4.04/11.80 | 1022/112 | V7A-F2-w4 / V7A-F2-w4 / V7A-F2-w4 |
| loso-F1-V7A | LOSO-F1-V7A | 31.38 | 31.69 | 28.55 (+0.24) | 27.47 (+0.24) | 46.67 (-0.11) | 52.53 (+0.23) | 18.93 (+0.22) | 15.07 (+0.13) | 0.24 | 14.17/4.63/12.59 | 15.75/4.09/11.86 | 721/128 | V7A-F1-n3 / V7A-F1-n3 / V7A-F1-n3 |
| loso-ALL | LOSO-ALL | 31.22 | 31.56 | 28.24 (-0.07) | 27.49 (+0.25) | 46.74 (-0.04) | 52.19 (-0.11) | 18.69 (-0.02) | 15.01 (+0.06) | 0.25 | 14.14/4.45/12.63 | 15.58/4.09/11.89 | 1134/156 | V7L-F2-w4 / V7L-F2-w3 / V7L-F2-w3 |

## Per-config ORACLE precision (accuracy of the changes) and gate (pooled ≥ 0.55)

prec = (changed − net) / (2·changed) vs the own-speaker reference in [start−1, end+1]; changed = Levenshtein chars vs the MOSS base text on S; net < 0 = fewer errors. ORACLE/dev only.

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | all D1 | all R1 | pooled | changed | net | sub prec | del prec | ins prec | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V7L-F2-w3 | 0.58 | 0.58 | 0.59 | 0.55 | 0.64 | 0.53 | 0.60 | 0.56 | 0.58 | 2043 | -327 | 0.62 | 0.77 | 0.28 | PASS |
| V7L-F2-w4 | 0.61 | 0.59 | 0.62 | 0.59 | 0.68 | 0.54 | 0.63 | 0.58 | 0.61 | 1492 | -317 | 0.65 | 0.77 | 0.37 | PASS |
| V7M-F2-w3 | 0.60 | 0.59 | 0.61 | 0.58 | 0.64 | 0.55 | 0.61 | 0.58 | 0.60 | 1510 | -289 | 0.66 | 0.74 | 0.38 | PASS |
| V7M-F2-w4 | 0.61 | 0.64 | 0.64 | 0.64 | 0.65 | 0.52 | 0.63 | 0.62 | 0.63 | 969 | -248 | 0.68 | 0.73 | 0.57 | PASS |
| V7A-F2-w3 | 0.57 | 0.58 | 0.60 | 0.55 | 0.65 | 0.52 | 0.60 | 0.56 | 0.58 | 2123 | -328 | 0.60 | 0.76 | 0.31 | PASS |
| V7A-F2-w4 | 0.59 | 0.59 | 0.62 | 0.57 | 0.67 | 0.53 | 0.62 | 0.58 | 0.60 | 1599 | -316 | 0.64 | 0.77 | 0.35 | PASS |
| V7A-F1-n2 | 0.49 | 0.48 | 0.57 | 0.46 | 0.53 | 0.50 | 0.53 | 0.48 | 0.50 | 3274 | -18 | 0.51 | 0.67 | 0.24 | fail |
| V7A-F1-n3 | 0.58 | 0.59 | 0.64 | 0.58 | 0.59 | 0.47 | 0.61 | 0.57 | 0.59 | 1300 | -226 | 0.62 | 0.68 | 0.42 | PASS |
| V7-F2-w3 | 0.61 | 0.63 | 0.63 | 0.59 | 0.68 | 0.55 | 0.63 | 0.60 | 0.62 | 1334 | -316 | 0.68 | 0.74 | 0.40 | adopted (check) |

## Per-voter segment CER on S (ORACLE/dev)

Σ Levenshtein(text, own-speaker reference in [start, end]) / Σ |ref| over the 1,238 extracted S segments (R10-A definition; VV abstentions count as empty text except in the last column, which is the VV-covered subset). MOSS = anchor text. %.

| voter | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | all D1 | all R1 | pooled | pooled VV-covered |
|---|---|---|---|---|---|---|---|---|---|---|
| MOSS | 31.52 | 29.91 | 66.24 | 90.81 | 32.04 | 29.01 | 42.92 | 48.89 | 45.93 | 33.78 |
| FR_raw | 47.05 | 46.29 | 72.30 | 111.03 | 40.53 | 39.40 | 53.33 | 64.96 | 59.21 | 43.29 |
| FR_tse | 46.58 | 45.95 | 74.51 | 109.05 | 37.62 | 39.12 | 53.02 | 64.11 | 58.63 | 43.59 |
| FR_sep | 46.27 | 41.63 | 85.30 | 116.07 | 43.14 | 33.08 | 58.01 | 62.93 | 60.50 | 44.97 |
| QW_raw | 45.04 | 43.75 | 74.05 | 111.91 | 40.63 | 36.65 | 53.15 | 63.44 | 58.36 | 42.47 |
| QW_tse | 45.19 | 43.32 | 74.28 | 112.14 | 39.05 | 31.36 | 52.83 | 61.99 | 57.46 | 42.54 |
| QW_sep | 46.89 | 40.78 | 81.58 | 112.74 | 39.41 | 32.85 | 55.95 | 61.46 | 58.74 | 43.82 |
| VV_raw | 63.07 | 59.66 | 92.70 | 91.60 | 61.26 | 52.15 | 72.14 | 67.83 | 69.96 | 63.15 |
| FL_raw | 46.66 | 46.05 | 77.17 | 116.71 | 38.38 | 34.87 | 54.14 | 65.50 | 59.88 | 42.54 |
| FL_tse | 46.50 | 43.62 | 76.80 | 114.96 | 38.23 | 33.14 | 53.91 | 63.46 | 58.74 | 42.28 |
| FL_sep | 46.50 | 41.09 | 91.27 | 119.58 | 38.33 | 35.04 | 58.63 | 64.30 | 61.50 | 44.34 |
| MO_tse | 63.50 | 61.34 | 124.48 | 160.20 | 54.45 | 43.25 | 80.62 | 87.93 | 84.32 | 60.82 |
| MO_sep | 64.19 | 54.12 | 137.21 | 142.52 | 104.04 | 44.23 | 99.43 | 79.49 | 89.35 | 64.73 |

### Pairwise error overlap J_same: same wrong output at the same reference place (primary)

All of S; pairs involving VV on the VV-covered segments only.

|  | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV_raw | FL_raw | FL_tse | FL_sep | MO_tse | MO_sep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSS |  | 0.22 | 0.22 | 0.18 | 0.22 | 0.22 | 0.17 | 0.12 | 0.21 | 0.21 | 0.17 | 0.19 | 0.15 |
| FR_raw | 0.22 |  | 0.54 | 0.23 | 0.27 | 0.25 | 0.18 | 0.10 | 0.36 | 0.32 | 0.20 | 0.17 | 0.14 |
| FR_tse | 0.22 | 0.54 |  | 0.23 | 0.25 | 0.27 | 0.18 | 0.10 | 0.31 | 0.36 | 0.20 | 0.18 | 0.15 |
| FR_sep | 0.18 | 0.23 | 0.23 |  | 0.19 | 0.19 | 0.28 | 0.09 | 0.20 | 0.20 | 0.36 | 0.14 | 0.21 |
| QW_raw | 0.22 | 0.27 | 0.25 | 0.19 |  | 0.51 | 0.23 | 0.10 | 0.26 | 0.25 | 0.19 | 0.19 | 0.15 |
| QW_tse | 0.22 | 0.25 | 0.27 | 0.19 | 0.51 |  | 0.23 | 0.10 | 0.25 | 0.27 | 0.19 | 0.20 | 0.15 |
| QW_sep | 0.17 | 0.18 | 0.18 | 0.28 | 0.23 | 0.23 |  | 0.09 | 0.18 | 0.18 | 0.27 | 0.15 | 0.21 |
| VV_raw | 0.12 | 0.10 | 0.10 | 0.09 | 0.10 | 0.10 | 0.09 |  | 0.10 | 0.10 | 0.09 | 0.08 | 0.08 |
| FL_raw | 0.21 | 0.36 | 0.31 | 0.20 | 0.26 | 0.25 | 0.18 | 0.10 |  | 0.53 | 0.21 | 0.17 | 0.14 |
| FL_tse | 0.21 | 0.32 | 0.36 | 0.20 | 0.25 | 0.27 | 0.18 | 0.10 | 0.53 |  | 0.22 | 0.18 | 0.14 |
| FL_sep | 0.17 | 0.20 | 0.20 | 0.36 | 0.19 | 0.19 | 0.27 | 0.09 | 0.21 | 0.22 |  | 0.14 | 0.21 |
| MO_tse | 0.19 | 0.17 | 0.18 | 0.14 | 0.19 | 0.20 | 0.15 | 0.08 | 0.17 | 0.18 | 0.14 |  | 0.16 |
| MO_sep | 0.15 | 0.14 | 0.15 | 0.21 | 0.15 | 0.15 | 0.21 | 0.08 | 0.14 | 0.14 | 0.21 | 0.16 |  |

### Pairwise error overlap J_pos: wrong at the same reference position / gap, any output (secondary)

All of S; pairs involving VV on the VV-covered segments only.

|  | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV_raw | FL_raw | FL_tse | FL_sep | MO_tse | MO_sep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSS |  | 0.47 | 0.46 | 0.44 | 0.49 | 0.49 | 0.44 | 0.35 | 0.47 | 0.47 | 0.45 | 0.48 | 0.44 |
| FR_raw | 0.47 |  | 0.79 | 0.55 | 0.58 | 0.57 | 0.52 | 0.36 | 0.67 | 0.65 | 0.53 | 0.52 | 0.49 |
| FR_tse | 0.46 | 0.79 |  | 0.55 | 0.56 | 0.59 | 0.52 | 0.36 | 0.63 | 0.68 | 0.53 | 0.54 | 0.49 |
| FR_sep | 0.44 | 0.55 | 0.55 |  | 0.53 | 0.53 | 0.67 | 0.36 | 0.53 | 0.53 | 0.74 | 0.50 | 0.62 |
| QW_raw | 0.49 | 0.58 | 0.56 | 0.53 |  | 0.79 | 0.59 | 0.38 | 0.59 | 0.58 | 0.53 | 0.55 | 0.52 |
| QW_tse | 0.49 | 0.57 | 0.59 | 0.53 | 0.79 |  | 0.60 | 0.37 | 0.57 | 0.61 | 0.54 | 0.58 | 0.52 |
| QW_sep | 0.44 | 0.52 | 0.52 | 0.67 | 0.59 | 0.60 |  | 0.37 | 0.52 | 0.52 | 0.67 | 0.52 | 0.63 |
| VV_raw | 0.35 | 0.36 | 0.36 | 0.36 | 0.38 | 0.37 | 0.37 |  | 0.37 | 0.37 | 0.37 | 0.38 | 0.38 |
| FL_raw | 0.47 | 0.67 | 0.63 | 0.53 | 0.59 | 0.57 | 0.52 | 0.37 |  | 0.79 | 0.56 | 0.53 | 0.50 |
| FL_tse | 0.47 | 0.65 | 0.68 | 0.53 | 0.58 | 0.61 | 0.52 | 0.37 | 0.79 |  | 0.56 | 0.56 | 0.50 |
| FL_sep | 0.45 | 0.53 | 0.53 | 0.74 | 0.53 | 0.54 | 0.67 | 0.37 | 0.56 | 0.56 |  | 0.52 | 0.63 |
| MO_tse | 0.48 | 0.52 | 0.54 | 0.50 | 0.55 | 0.58 | 0.52 | 0.38 | 0.53 | 0.56 | 0.52 |  | 0.57 |
| MO_sep | 0.44 | 0.49 | 0.49 | 0.62 | 0.52 | 0.52 | 0.63 | 0.38 | 0.50 | 0.50 | 0.63 | 0.57 |  |

Mean J_same within / between groups (diagonal = between front-end versions of the same ASR):

| group | MOSS | FR | QW | VV | FL | MO |
|---|---|---|---|---|---|---|
| MOSS | - | 0.20 | 0.21 | 0.12 | 0.20 | 0.17 |
| FR | 0.20 | 0.33 | 0.23 | 0.10 | 0.28 | 0.17 |
| QW | 0.21 | 0.23 | 0.32 | 0.09 | 0.23 | 0.17 |
| VV | 0.12 | 0.10 | 0.09 | - | 0.10 | 0.08 |
| FL | 0.20 | 0.28 | 0.23 | 0.10 | 0.32 | 0.16 |
| MO | 0.17 | 0.17 | 0.17 | 0.08 | 0.16 | 0.16 |

Mean J_pos within / between groups (diagonal = between front-end versions of the same ASR):

| group | MOSS | FR | QW | VV | FL | MO |
|---|---|---|---|---|---|---|
| MOSS | - | 0.46 | 0.47 | 0.35 | 0.46 | 0.46 |
| FR | 0.46 | 0.63 | 0.56 | 0.36 | 0.61 | 0.53 |
| QW | 0.47 | 0.56 | 0.66 | 0.38 | 0.57 | 0.56 |
| VV | 0.35 | 0.36 | 0.38 | - | 0.37 | 0.38 |
| FL | 0.46 | 0.61 | 0.57 | 0.37 | 0.64 | 0.54 |
| MO | 0.46 | 0.53 | 0.56 | 0.38 | 0.54 | 0.57 |

## Precision by voter support (ORACLE/dev)

Support k = number of voters giving the top non-MOSS option at a MOSS slot / gap (VV abstaining = not supporting); applying exactly those edits; R12-A definition. Per-recording columns are precision.

### V7 (adopted) = V7 (7 voters: FR_raw, FR_tse, FR_sep, QW_raw, QW_tse, QW_sep, VV_raw)

| support | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | sub prec (chars) | del prec (chars) | ins prec (chars) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.14 | 0.13 | 0.21 | 0.21 | 0.23 | 0.29 | 0.19 | 6847 | 4188 | 0.142 (2314) | 0.485 (1844) | 0.063 (3046) |
| >= 1 | 0.26 | 0.25 | 0.34 | 0.31 | 0.31 | 0.38 | 0.30 | 13138 | 5261 | - | - | - |
| == 2 | 0.28 | 0.27 | 0.35 | 0.32 | 0.28 | 0.41 | 0.31 | 3651 | 1362 | 0.294 (1812) | 0.596 (881) | 0.111 (1051) |
| >= 2 | 0.38 | 0.38 | 0.46 | 0.40 | 0.41 | 0.46 | 0.41 | 7077 | 1264 | - | - | - |
| == 3 | 0.35 | 0.35 | 0.51 | 0.45 | 0.37 | 0.42 | 0.41 | 1523 | 282 | 0.357 (891) | 0.645 (418) | 0.168 (217) |
| >= 3 | 0.46 | 0.47 | 0.57 | 0.50 | 0.50 | 0.51 | 0.50 | 3515 | -13 | - | - | - |
| == 4 | 0.48 | 0.50 | 0.55 | 0.45 | 0.56 | 0.52 | 0.50 | 990 | -4 | 0.481 (572) | 0.682 (278) | 0.218 (140) |
| >= 4 | 0.56 | 0.56 | 0.61 | 0.54 | 0.60 | 0.53 | 0.57 | 1995 | -274 | - | - | - |
| == 5 | 0.59 | 0.62 | 0.61 | 0.56 | 0.59 | 0.58 | 0.59 | 488 | -92 | 0.545 (276) | 0.738 (172) | 0.287 (40) |
| >= 5 | 0.64 | 0.62 | 0.67 | 0.63 | 0.64 | 0.55 | 0.63 | 1005 | -264 | - | - | - |
| == 6 | 0.69 | 0.58 | 0.69 | 0.69 | 0.66 | 0.46 | 0.65 | 408 | -118 | 0.635 (223) | 0.715 (149) | 0.403 (36) |
| >= 6 | 0.69 | 0.62 | 0.72 | 0.71 | 0.67 | 0.48 | 0.66 | 517 | -169 | - | - | - |
| == 7 | 0.68 | 0.73 | 1.00 | 0.94 | 0.71 | 0.60 | 0.75 | 109 | -55 | 0.704 (49) | 0.791 (55) | 0.8 (5) |
| >= 7 | 0.68 | 0.73 | 1.00 | 0.94 | 0.71 | 0.60 | 0.75 | 109 | -55 | - | - | - |

### V7+LLM = V7L (10 voters: FR_raw, FR_tse, FR_sep, QW_raw, QW_tse, QW_sep, VV_raw, FL_raw, FL_tse, FL_sep)

| support | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | sub prec (chars) | del prec (chars) | ins prec (chars) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.12 | 0.12 | 0.18 | 0.18 | 0.21 | 0.28 | 0.17 | 6267 | 4124 | 0.126 (1930) | 0.45 (1582) | 0.06 (3041) |
| >= 1 | 0.24 | 0.24 | 0.32 | 0.29 | 0.29 | 0.37 | 0.28 | 13746 | 5953 | - | - | - |
| == 2 | 0.19 | 0.20 | 0.24 | 0.26 | 0.17 | 0.36 | 0.23 | 3113 | 1668 | 0.239 (1380) | 0.516 (638) | 0.082 (1179) |
| >= 2 | 0.34 | 0.35 | 0.41 | 0.37 | 0.36 | 0.43 | 0.37 | 8357 | 2106 | - | - | - |
| == 3 | 0.29 | 0.32 | 0.43 | 0.41 | 0.32 | 0.34 | 0.36 | 1900 | 527 | 0.303 (1001) | 0.576 (568) | 0.165 (339) |
| >= 3 | 0.42 | 0.42 | 0.51 | 0.45 | 0.47 | 0.47 | 0.45 | 5478 | 512 | - | - | - |
| == 4 | 0.41 | 0.33 | 0.43 | 0.32 | 0.41 | 0.42 | 0.38 | 1286 | 321 | 0.371 (723) | 0.581 (297) | 0.15 (267) |
| >= 4 | 0.49 | 0.47 | 0.55 | 0.46 | 0.53 | 0.51 | 0.50 | 3624 | 20 | - | - | - |
| == 5 | 0.47 | 0.44 | 0.56 | 0.53 | 0.47 | 0.61 | 0.50 | 723 | -1 | 0.447 (435) | 0.739 (209) | 0.165 (79) |
| >= 5 | 0.53 | 0.54 | 0.61 | 0.55 | 0.60 | 0.54 | 0.56 | 2341 | -283 | - | - | - |
| == 6 | 0.43 | 0.53 | 0.58 | 0.47 | 0.62 | 0.51 | 0.52 | 649 | -26 | 0.485 (374) | 0.714 (185) | 0.261 (90) |
| >= 6 | 0.57 | 0.59 | 0.62 | 0.56 | 0.64 | 0.53 | 0.59 | 1618 | -277 | - | - | - |
| == 7 | 0.58 | 0.62 | 0.61 | 0.53 | 0.67 | 0.46 | 0.58 | 376 | -64 | 0.534 (206) | 0.724 (134) | 0.306 (36) |
| >= 7 | 0.66 | 0.63 | 0.65 | 0.60 | 0.65 | 0.45 | 0.62 | 969 | -238 | - | - | - |
| == 8 | 0.63 | 0.69 | 0.53 | 0.59 | 0.59 | 0.46 | 0.60 | 235 | -48 | 0.564 (132) | 0.756 (80) | 0.283 (23) |
| >= 8 | 0.68 | 0.64 | 0.68 | 0.64 | 0.64 | 0.45 | 0.65 | 593 | -172 | - | - | - |
| == 9 | 0.72 | 0.53 | 0.72 | 0.66 | 0.64 | 0.40 | 0.64 | 275 | -77 | 0.636 (162) | 0.722 (88) | 0.36 (25) |
| >= 9 | 0.72 | 0.62 | 0.77 | 0.68 | 0.66 | 0.46 | 0.68 | 358 | -125 | - | - | - |
| == 10 | 0.73 | 0.80 | 1.00 | 0.93 | 0.70 | 0.75 | 0.80 | 83 | -50 | 0.779 (34) | 0.8 (45) | 1.0 (4) |
| >= 10 | 0.73 | 0.80 | 1.00 | 0.93 | 0.70 | 0.75 | 0.80 | 83 | -50 | - | - | - |

### V7+MOSSc = V7M (9 voters: FR_raw, FR_tse, FR_sep, QW_raw, QW_tse, QW_sep, VV_raw, MO_tse, MO_sep)

| support | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | sub prec (chars) | del prec (chars) | ins prec (chars) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.09 | 0.10 | 0.10 | 0.13 | 0.09 | 0.21 | 0.11 | 10802 | 8407 | 0.133 (2379) | 0.473 (1753) | 0.031 (7254) |
| >= 1 | 0.20 | 0.21 | 0.22 | 0.24 | 0.16 | 0.31 | 0.22 | 17272 | 9792 | - | - | - |
| == 2 | 0.25 | 0.22 | 0.32 | 0.29 | 0.20 | 0.38 | 0.28 | 3484 | 1565 | 0.269 (1718) | 0.548 (767) | 0.099 (1084) |
| >= 2 | 0.35 | 0.36 | 0.45 | 0.40 | 0.37 | 0.45 | 0.39 | 7811 | 1655 | - | - | - |
| == 3 | 0.31 | 0.35 | 0.45 | 0.43 | 0.35 | 0.38 | 0.39 | 1831 | 412 | 0.323 (994) | 0.623 (558) | 0.164 (293) |
| >= 3 | 0.42 | 0.45 | 0.55 | 0.48 | 0.47 | 0.49 | 0.48 | 4476 | 203 | - | - | - |
| == 4 | 0.38 | 0.43 | 0.52 | 0.42 | 0.44 | 0.45 | 0.44 | 1113 | 141 | 0.412 (660) | 0.639 (291) | 0.173 (162) |
| >= 4 | 0.51 | 0.52 | 0.60 | 0.51 | 0.54 | 0.51 | 0.53 | 2659 | -176 | - | - | - |
| == 5 | 0.57 | 0.52 | 0.61 | 0.52 | 0.57 | 0.55 | 0.56 | 646 | -74 | 0.501 (370) | 0.723 (206) | 0.336 (70) |
| >= 5 | 0.61 | 0.58 | 0.64 | 0.58 | 0.59 | 0.55 | 0.60 | 1547 | -304 | - | - | - |
| == 6 | 0.65 | 0.63 | 0.67 | 0.56 | 0.59 | 0.57 | 0.61 | 418 | -96 | 0.597 (226) | 0.718 (156) | 0.264 (36) |
| >= 6 | 0.64 | 0.62 | 0.67 | 0.62 | 0.61 | 0.53 | 0.63 | 901 | -227 | - | - | - |
| == 7 | 0.63 | 0.64 | 0.64 | 0.64 | 0.63 | 0.44 | 0.62 | 268 | -67 | 0.585 (142) | 0.738 (103) | 0.348 (23) |
| >= 7 | 0.64 | 0.61 | 0.67 | 0.69 | 0.62 | 0.47 | 0.63 | 483 | -126 | - | - | - |
| == 8 | 0.64 | 0.54 | 0.74 | 0.77 | 0.56 | 0.50 | 0.62 | 168 | -42 | 0.583 (103) | 0.685 (54) | 0.727 (11) |
| >= 8 | 0.64 | 0.59 | 0.77 | 0.78 | 0.60 | 0.50 | 0.64 | 215 | -61 | - | - | - |
| == 9 | 0.67 | 0.69 | 1.00 | 0.88 | 0.75 | 0.60 | 0.72 | 47 | -21 | 0.682 (22) | 0.792 (24) | 0.0 (1) |
| >= 9 | 0.67 | 0.69 | 1.00 | 0.88 | 0.75 | 0.60 | 0.72 | 47 | -21 | - | - | - |

### V7+all = V7A (12 voters: FR_raw, FR_tse, FR_sep, QW_raw, QW_tse, QW_sep, VV_raw, FL_raw, FL_tse, FL_sep, MO_tse, MO_sep)

| support | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | sub prec (chars) | del prec (chars) | ins prec (chars) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.08 | 0.09 | 0.09 | 0.12 | 0.08 | 0.19 | 0.10 | 9973 | 7962 | 0.121 (2054) | 0.447 (1496) | 0.031 (6872) |
| >= 1 | 0.20 | 0.21 | 0.22 | 0.24 | 0.16 | 0.30 | 0.21 | 17477 | 10020 | - | - | - |
| == 2 | 0.19 | 0.17 | 0.24 | 0.25 | 0.16 | 0.34 | 0.22 | 3095 | 1735 | 0.215 (1338) | 0.505 (666) | 0.076 (1177) |
| >= 2 | 0.33 | 0.33 | 0.41 | 0.37 | 0.35 | 0.42 | 0.37 | 8878 | 2363 | - | - | - |
| == 3 | 0.25 | 0.30 | 0.39 | 0.38 | 0.26 | 0.33 | 0.33 | 1880 | 650 | 0.298 (984) | 0.541 (488) | 0.149 (422) |
| >= 3 | 0.40 | 0.41 | 0.50 | 0.44 | 0.44 | 0.45 | 0.44 | 6058 | 750 | - | - | - |
| == 4 | 0.36 | 0.32 | 0.41 | 0.32 | 0.39 | 0.39 | 0.36 | 1423 | 407 | 0.321 (760) | 0.589 (394) | 0.134 (284) |
| >= 4 | 0.46 | 0.46 | 0.54 | 0.46 | 0.52 | 0.49 | 0.48 | 4239 | 138 | - | - | - |
| == 5 | 0.43 | 0.44 | 0.55 | 0.51 | 0.51 | 0.59 | 0.50 | 804 | 7 | 0.465 (453) | 0.685 (248) | 0.184 (103) |
| >= 5 | 0.51 | 0.51 | 0.60 | 0.53 | 0.57 | 0.53 | 0.54 | 2823 | -230 | - | - | - |
| == 6 | 0.42 | 0.39 | 0.53 | 0.43 | 0.47 | 0.42 | 0.45 | 694 | 71 | 0.4 (432) | 0.681 (174) | 0.21 (88) |
| >= 6 | 0.54 | 0.54 | 0.61 | 0.53 | 0.58 | 0.51 | 0.56 | 2021 | -225 | - | - | - |
| == 7 | 0.55 | 0.55 | 0.67 | 0.51 | 0.61 | 0.57 | 0.57 | 455 | -68 | 0.551 (257) | 0.713 (141) | 0.325 (57) |
| >= 7 | 0.61 | 0.61 | 0.66 | 0.58 | 0.62 | 0.53 | 0.61 | 1327 | -289 | - | - | - |
| == 8 | 0.54 | 0.68 | 0.57 | 0.49 | 0.62 | 0.43 | 0.56 | 304 | -38 | 0.497 (165) | 0.739 (109) | 0.267 (30) |
| >= 8 | 0.63 | 0.64 | 0.65 | 0.62 | 0.63 | 0.45 | 0.62 | 872 | -213 | - | - | - |
| == 9 | 0.73 | 0.66 | 0.68 | 0.71 | 0.64 | 0.44 | 0.68 | 218 | -79 | 0.646 (123) | 0.799 (77) | 0.389 (18) |
| >= 9 | 0.68 | 0.63 | 0.69 | 0.69 | 0.64 | 0.46 | 0.66 | 568 | -176 | - | - | - |
| == 10 | 0.58 | 0.64 | 0.64 | 0.60 | 0.71 | 0.56 | 0.63 | 179 | -45 | 0.589 (107) | 0.75 (60) | 0.292 (12) |
| >= 10 | 0.65 | 0.60 | 0.70 | 0.67 | 0.64 | 0.48 | 0.64 | 350 | -96 | - | - | - |
| == 11 | 0.70 | 0.52 | 0.80 | 0.76 | 0.53 | 0.47 | 0.63 | 133 | -34 | 0.61 (77) | 0.656 (45) | 0.636 (11) |
| >= 11 | 0.71 | 0.58 | 0.83 | 0.78 | 0.57 | 0.45 | 0.65 | 171 | -52 | - | - | - |
| == 12 | 0.75 | 0.73 | 1.00 | 0.88 | 0.75 | 0.50 | 0.76 | 38 | -20 | 0.688 (16) | 0.818 (22) |  |
| >= 12 | 0.75 | 0.73 | 1.00 | 0.88 | 0.75 | 0.50 | 0.76 | 38 | -20 | - | - | - |

### Top option at V7+all by k7 (support among the 7 V7 voters) × whether FireRed-LLM (any of its 3 versions) also gives it (pooled)

| k7 | without FL: prec (chars, net) | with FL: prec (chars, net) |
|---|---|---|
| 0 | 0.047 (5389, 4881) | 0.166 (1529, 1022) |
| 1 | 0.199 (4721, 2838) | 0.268 (1319, 611) |
| 2 | 0.26 (1620, 779) | 0.376 (1626, 403) |
| 3 | 0.327 (593, 205) | 0.459 (824, 67) |
| 4 | 0.406 (223, 42) | 0.532 (720, -46) |
| 5 | 0.556 (81, -9) | 0.6 (406, -81) |
| 6 | 0.578 (32, -5) | 0.651 (375, -113) |
| 7 | 0.389 (9, 2) | 0.785 (100, -57) |

### Top option at V7+all by k7 (support among the 7 V7 voters) × whether MOSS-crops (either version) also gives it (pooled)

| k7 | without MO: prec (chars, net) | with MO: prec (chars, net) |
|---|---|---|
| 0 | 0.143 (1290, 922) | 0.057 (5625, 4989) |
| 1 | 0.204 (5213, 3090) | 0.265 (780, 366) |
| 2 | 0.284 (2351, 1015) | 0.408 (881, 162) |
| 3 | 0.385 (862, 199) | 0.432 (555, 76) |
| 4 | 0.449 (527, 54) | 0.57 (416, -58) |
| 5 | 0.598 (210, -41) | 0.587 (277, -48) |
| 6 | 0.693 (114, -44) | 0.621 (293, -71) |
| 7 | 0.8 (25, -15) | 0.738 (84, -40) |

### Top option at V7+all by k7 (support among the 7 V7 voters) × whether either new group also gives it (pooled)

| k7 | without new: prec (chars, net) | with new: prec (chars, net) |
|---|---|---|
| 0 |  | 0.071 (6862, 5888) |
| 1 | 0.189 (4258, 2647) | 0.267 (1801, 839) |
| 2 | 0.233 (1291, 690) | 0.374 (1946, 492) |
| 3 | 0.306 (421, 163) | 0.443 (994, 113) |
| 4 | 0.347 (134, 41) | 0.528 (809, -46) |
| 5 | 0.591 (44, -8) | 0.593 (443, -82) |
| 6 | 0.529 (17, -1) | 0.649 (390, -116) |
| 7 | 0.625 (4, -1) | 0.757 (105, -54) |

### V7+all by number of distinct groups (FR, QW, VV, FL, MO) supporting the top option

| groups behind top option | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net |
|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.09 | 0.10 | 0.10 | 0.13 | 0.09 | 0.22 | 0.11 | 11631 | 9006 |
| == 2 | 0.28 | 0.25 | 0.36 | 0.31 | 0.25 | 0.33 | 0.30 | 3503 | 1406 |
| == 3 | 0.39 | 0.42 | 0.51 | 0.45 | 0.42 | 0.41 | 0.44 | 2217 | 268 |
| == 4 | 0.53 | 0.51 | 0.57 | 0.55 | 0.58 | 0.48 | 0.54 | 1440 | -122 |
| == 5 | 0.75 | 0.77 | 0.72 | 0.68 | 0.61 | 0.56 | 0.69 | 248 | -93 |
| >= 1 | 0.20 | 0.21 | 0.22 | 0.24 | 0.16 | 0.30 | 0.21 | 17477 | 10020 |
| >= 2 | 0.37 | 0.37 | 0.47 | 0.41 | 0.40 | 0.42 | 0.41 | 7232 | 1304 |
| >= 3 | 0.46 | 0.48 | 0.54 | 0.51 | 0.51 | 0.46 | 0.50 | 3889 | 14 |
| >= 4 | 0.57 | 0.56 | 0.58 | 0.57 | 0.59 | 0.51 | 0.57 | 1688 | -222 |
| >= 5 | 0.75 | 0.77 | 0.72 | 0.68 | 0.61 | 0.56 | 0.69 | 248 | -93 |

Top option by the exact set of supporting groups (V7+all, pooled):

| groups | pooled_prec | changed | net |
|---|---|---|---|
| FL | 0.14 | 1290 | 922 |
| FR | 0.19 | 1365 | 837 |
| MO | 0.05 | 5389 | 4881 |
| QW | 0.18 | 1475 | 946 |
| VV | 0.21 | 2710 | 1562 |
| FL+FR | 0.27 | 1402 | 633 |
| FL+MO | 0.28 | 243 | 108 |
| FL+QW | 0.34 | 359 | 111 |
| FL+VV | 0.43 | 115 | 17 |
| FR+MO | 0.32 | 233 | 85 |
| FR+QW | 0.37 | 472 | 123 |
| FR+VV | 0.29 | 86 | 36 |
| MO+QW | 0.25 | 489 | 242 |
| MO+VV | 0.29 | 62 | 26 |
| QW+VV | 0.32 | 101 | 37 |
| FL+FR+MO | 0.34 | 383 | 121 |
| FL+FR+QW | 0.46 | 1087 | 95 |
| FL+FR+VV | 0.55 | 112 | -11 |
| FL+MO+QW | 0.39 | 230 | 50 |
| FL+MO+VV | 0.32 | 11 | 4 |
| FL+QW+VV | 0.57 | 37 | -5 |
| FR+MO+QW | 0.46 | 264 | 19 |
| FR+MO+VV | 0.47 | 16 | 1 |
| FR+QW+VV | 0.55 | 46 | -5 |
| MO+QW+VV | 0.51 | 41 | -1 |
| FL+FR+MO+QW | 0.53 | 1193 | -68 |
| FL+FR+MO+VV | 0.52 | 48 | -2 |
| FL+FR+QW+VV | 0.70 | 130 | -53 |
| FL+MO+QW+VV | 0.63 | 34 | -9 |
| FR+MO+QW+VV | 0.46 | 35 | 3 |
| FL+FR+MO+QW+VV | 0.69 | 248 | -93 |

## GPU

From `gpu_runs.jsonl` (all R13-A decodes, first session and resume). peak_GB_reported is the worker's own torch counter (it under-reports for MOSS; the brief estimates ≈ 12 GB, not measured here).

| model | version | run | processes | crops | audio_min | decode_min | process_min | peak_GB_reported | length_cap_hits |
|---|---|---|---|---|---|---|---|---|---|
| FireRedASR2-LLM | raw | full | 6 | 1238 | 70.80 | 8.00 | 9.40 | 17.28 | 0 |
| FireRedASR2-LLM | raw | smoke | 1 | 4 | 0.30 | 0.00 | 0.20 | 17.17 | 0 |
| FireRedASR2-LLM | sep | full | 6 | 1238 | 70.80 | 7.50 | 8.90 | 17.28 | 0 |
| FireRedASR2-LLM | tse | full | 6 | 1238 | 70.80 | 7.10 | 8.40 | 17.28 | 0 |
| MOSS-Transcribe-Diarize | sep | full | 6 | 1238 | 70.80 | 11.30 | 11.80 | 1.91 | 14 |
| MOSS-Transcribe-Diarize | tse | full | 6 | 1238 | 70.80 | 13.70 | 14.10 | 1.91 | 2 |
| MOSS-Transcribe-Diarize | tse | smoke | 1 | 4 | 0.30 | 0.00 | 0.50 | 1.87 | 0 |

## Pre-registration (verbatim, incl. the amendment)


> **AMENDMENT (2026-12-12 ≈ 15:30 JST, on resuming; written before any fusion / dev number of this experiment was computed
> and before the remaining caches existed).** Since the pre-registration the adopted best changed to R14-A
> `hyps/moss-r14a__V7-F2-w3` (V6 + VibeVoice-ASR v2 as 7th voter, weight 1, MOSS w3; D1 31.27 / R1 31.49 in-sample,
> family LOSO 31.29 / 31.54; per recording D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95). Consequently:
> - **Base:** V7 (= V6 + `VV_raw`, VibeVoice abstaining exactly as in `r14.vv_info`) replaces V6. Voter sets:
>   **V7** (reproduction check only: `V7-F2-w3` must reproduce `moss-r14a__V7-F2-w3`), **V7L** = V7+LLM = V7 + FL × {raw,
>   tse, sep}, **V7M** = V7+MOSSc = V7 + MO × {tse, sep}, **V7A** = V7+all = V7 + FL × 3 + MO × 2 (replacing V9 / V8m / V11).
>   Voter order: V6, VV, then FL, MO.
> - **Configs** (8, renamed one-to-one): `V7L-F2-w{3,4}`, `V7M-F2-w{3,4}`, `V7A-F2-w{3,4}`, `V7A-F1-n{2,3}`. F1 at V7A:
>   groups FR / QW / FL as pre-registered (≥ 2 of 3 versions), MO 2 of 2, plus **VV as a fifth group that supports iff
>   it gives the option** (it has a single version); n ≥ 2 / ≥ 3 of these 5 groups.
> - **Families** F2-V7L, F2-V7M, F2-V7A, F1-V7A (tie order F2-V7M, F2-V7A, F2-V7L, F1-V7A, as pre-registered); gate
>   unchanged (pooled precision ≥ 0.55).
> - **Adoption rule:** family LOSO ≤ **31.29 (D1) and ≤ 31.54 (R1)** and no recording worse than
>   `moss-r14a__V7-F2-w3` by > 0.3 pp.
> - **Descriptive additions:** VV added to the per-voter CER and Jaccard tables (pairs with VV on its covered segments
>   only, VV abstention = empty text in the all-S CER); precision-by-support for V7 / V7L / V7M / V7A, and at V7A the
>   precision of the top option by k7 (support among the 7 V7 voters) with vs without FL (resp. MO) agreeing, as R14-A
>   did for VV.
> - **GPU:** the remaining caches (MOSS tse × 2, sep × 3; FireRed-LLM raw × 2, tse × 3, sep × 3 recordings — fewer were
>   complete than the resume brief assumed) are decoded with the pre-registered settings, one recording per process.
> Everything else below is unchanged.

Written 2026-12-12 13:40 JST, before any new ASR output (FireRedASR2-LLM or MOSS on crops) existed and before any number
of this experiment was computed. Known beforehand: all R10-A / R12-A numbers (v6 / v8 precision tables, scores).

**Anchor / adopted best** = `hyps/moss-fefuse__v6-F2-w3` (D1 31.30 / R1 31.62 in-sample; family LOSO 31.43 / 31.74;
per recording D1 28.34 / 46.79 / 18.76, R1 27.55 / 52.32 / 14.99). All configs below *replace* the v6-F2-w3 text on S
(they are computed from the same MOSS base text of `moss-asrens2__ovldom__B-dom80` on S, with V6 ⊂ every voter set);
every segment outside S stays as in the adopted best. D1 and R1 independent tracks, never combined; parameters shared
across tracks; LOSO = hold out one session (both devices), choose on the other 4 recordings by mean cpCER
(`clean_seg_asr.loso_shared`, ties → config order as listed). cpCER only via `p2score` / `scripts/score_systems.py`.
References only in ORACLE/dev rows. Code `mtasr/ensemble/fe_fusion2.py` (reuses `fe_fusion` / `ovl_retx` / `asr_ens`
unchanged). No training.

## Segment set
S = R10-A set (1,248 segments), restricted to the 1,238 extracted segments (as in R12-A; the 10 segments of
20260915-6_D1 without enrolment keep the anchor text).

## New voters (GPU, decoded once, no tuning)
- **FL × {raw, tse, sep}**: FireRedASR2-LLM (`clean_seg_workers/fireredasr2llm_worker.py`, documented default:
  beam 3, repetition penalty 3.0, bf16, batch 1) on the same crop items as R10-A (`ovl_retx.asr_items`: raw =
  anchor segment ± 0.3 s from the 16 kHz recording; tse / sep = `results/phase2/ovl_retx/audio/{tse,sep}/<rec>/<i>.wav`).
  Cache `results/phase2/ovl_retx/asr/<version>/fireredasr2llm/<rec>.json`.
- **MO × {tse, sep}**: MOSS-Transcribe-Diarize re-decoding the TSE and sep crops (`mtasr/e2e/moss_crops.py`: same model,
  revision and official default prompt as `moss_transcribe.py`, official `generate_transcription`, greedy, bf16). The
  output's timestamps and speaker tags are stripped and **all** speakers' text is concatenated in output order to plain
  text (the crop is supposed to hold one speaker; no speaker selection). Cache `.../asr/<version>/moss/<rec>.json`.
  MOSS on the raw crop is not a voter (it is close to a re-decode of the same audio, F13 / F25).

## Voter sets
- **V6** = FR × {raw, tse, sep} + QW × {raw, tse, sep} (adopted; re-run as a reproduction check only, w3 must reproduce
  `moss-fefuse__v6-F2-w3`).
- **V9** = V6 + FL × {raw, tse, sep}.
- **V8m** = V6 + MO × {tse, sep}.
- **V11** = V6 + FL × 3 + MO × 2.
Voters are star-aligned to the MOSS base characters (`asr_ens.align`), as in R12-A.

## Descriptive (dev, ORACLE target; reported for every voter, regardless of any gate)
1. **Per-voter segment CER on S** = Σ Levenshtein(voter text, own-speaker reference in [start, end]) / Σ |ref|
   (`ovl_retx.oracle_targets(key, 0.0)`, R10-A definition), pooled and per recording; MOSS anchor text included.
2. **Pairwise error overlap.** Each text (MOSS + 11 voters) is aligned to the reference target per segment
   (Levenshtein editops). Error set of a text = {(seg, ref position, hyp char or "" for deletion)} ∪
   {(seg, gap position, inserted char)}. Primary: **J_same** = Jaccard of the error sets (both make the *same* wrong
   output at the same place — the errors that reinforce each other in a vote). Secondary: **J_pos** = Jaccard of the
   erroneous reference positions / gaps regardless of the hyp char. Pairwise matrix over the 12 texts.
3. **Precision-by-support table per voter set** (V6, V9, V8m, V11): top non-MOSS option per slot / gap and its support
   k (number of voters), precision (changed − net) / (2·changed) of applying exactly the k-support edits, == k and ≥ k,
   per recording and pooled, split by edit type (R12-A definition). Additionally, for V11, the same table by the number
   of distinct **ASR groups** (FR, QW, FL, MO; a group supports if ≥ 1 of its voters gives the option) behind the top
   option, and the precision of the top option by group pattern (which groups support).

## Configs (fixed; 8 in total)
- **F2 weighted char-ROVER** `asr_ens.vote(MOSS, voters weight 1, w_anchor = w, k_min = 1, sub_only = False)`, w ∈ {3, 4}:
  `V9-F2-w3`, `V9-F2-w4`, `V8m-F2-w3`, `V8m-F2-w4`, `V11-F2-w3`, `V11-F2-w4` (6 configs).
- **F1 cross-front-end + cross-ASR agreement at V11**: an ASR group *supports* a non-MOSS option (substitution, deletion
  or inserted string) at a slot / gap iff ≥ 2 of its crop versions give exactly that option (FR, QW, FL: ≥ 2 of 3; MO:
  2 of 2). The option is applied iff ≥ n groups support it; if several options qualify, the one with most supporting
  voters (ties → lexicographic). `V11-F1-n2` (≥ 2 of the 4 groups), `V11-F1-n3` (≥ 3 of the 4 groups) (2 configs).

**Gate**: system scoring and LOSO only for configs with pooled per-config precision (dev) ≥ 0.55.
**Families** (LOSO over each family's gated configs): F2-V9 {w3, w4}, F2-V8m {w3, w4}, F2-V11 {w3, w4}, F1-V11 {n2, n3}.
Also an all-gated-configs LOSO (reported, not an adoption candidate). Hyps `hyps/moss-fefuse2__<cfg>` and
`hyps/moss-fefuse2__loso-<family>`.

## Adoption rule
A family's LOSO composite replaces the adopted best only if family-LOSO ≤ 31.43 (D1) **and** ≤ 31.74 (R1) and no
recording is worse than the adopted best `moss-fefuse__v6-F2-w3` by > 0.3 pp. If several families qualify, the lowest
mean (D1 + R1) / 2 LOSO; ties → order F2-V8m, F2-V11, F2-V9, F1-V11 (fewest new GPU passes first). No family extension,
no new config, no change of the voter text post-processing after seeing results.

## Reported per gated config
In-sample and LOSO cpCER per recording and per track, Δ vs adopted best per recording, S / I / D rates, changed
characters (sub / ins vs anchor), ORACLE precision; GPU minutes per new voter group.


