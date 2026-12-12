# R12-A — cross-front-end fusion on the overlapped segment set S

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


## Run v6 — voters: FR_raw, FR_tse, FR_sep, QW_raw, QW_tse, QW_sep

### Feasibility (ORACLE/dev): precision of the top non-MOSS option by voter support k

Support k = number of the 6 voters giving the top non-MOSS option at a MOSS slot / gap. `prec` = (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]; `net` < 0 = fewer errors. Per-recording columns are precision.

| support | 0909-1_D1 prec | 0909-1_R1 prec | 0909-6_D1 prec | 0909-6_R1 prec | 0915-6_D1 prec | 0915-6_R1 prec | pooled prec | pooled changed | pooled net |
|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.15 | 0.14 | 0.22 | 0.21 | 0.18 | 0.25 | 0.19 | 4176 | 2604 |
| >= 1 | 0.28 | 0.28 | 0.37 | 0.32 | 0.30 | 0.39 | 0.32 | 10574 | 3844 |
| == 2 | 0.28 | 0.27 | 0.34 | 0.32 | 0.28 | 0.44 | 0.31 | 3698 | 1378 |
| >= 2 | 0.37 | 0.38 | 0.46 | 0.40 | 0.40 | 0.47 | 0.41 | 6912 | 1276 |
| == 3 | 0.36 | 0.36 | 0.52 | 0.46 | 0.39 | 0.48 | 0.42 | 1423 | 216 |
| >= 3 | 0.46 | 0.47 | 0.58 | 0.51 | 0.51 | 0.51 | 0.51 | 3277 | -44 |
| == 4 | 0.49 | 0.51 | 0.55 | 0.46 | 0.60 | 0.52 | 0.52 | 996 | -29 |
| >= 4 | 0.56 | 0.55 | 0.61 | 0.54 | 0.62 | 0.53 | 0.57 | 1855 | -247 |
| == 5 | 0.62 | 0.65 | 0.63 | 0.54 | 0.54 | 0.48 | 0.60 | 422 | -81 |
| >= 5 | 0.63 | 0.61 | 0.67 | 0.62 | 0.63 | 0.50 | 0.62 | 859 | -213 |
| == 6 | 0.65 | 0.58 | 0.72 | 0.71 | 0.67 | 0.53 | 0.65 | 437 | -135 |
| >= 6 | 0.65 | 0.58 | 0.72 | 0.71 | 0.67 | 0.53 | 0.65 | 437 | -135 |

Pooled, split by edit type:

| support | sub prec | sub changed | del prec | del changed | ins prec | ins changed |
|---|---|---|---|---|---|---|
| == 1 | 0.18 | 1680 | 0.52 | 815 | 0.07 | 1894 |
| == 2 | 0.30 | 1880 | 0.60 | 856 | 0.11 | 1053 |
| == 3 | 0.38 | 862 | 0.70 | 351 | 0.17 | 213 |
| == 4 | 0.49 | 593 | 0.72 | 267 | 0.21 | 136 |
| == 5 | 0.54 | 232 | 0.76 | 148 | 0.31 | 42 |
| == 6 | 0.64 | 246 | 0.74 | 154 | 0.43 | 37 |

Per-ASR support grid of the top option (pooled precision, changed chars in brackets):

| k_FR \ k_QW | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 |  | 0.202 (2126) | 0.269 (1216) | 0.370 (358) |
| 1 | 0.185 (2179) | 0.399 (1078) | 0.454 (358) | 0.520 (223) |
| 2 | 0.299 (1489) | 0.470 (333) | 0.493 (508) | 0.642 (226) |
| 3 | 0.418 (377) | 0.553 (265) | 0.541 (196) | 0.654 (437) |

### Per-config precision (ORACLE/dev) and gate (pooled ≥ 0.55)

Type columns: precision of the config's substitutions / deletions / insertions alone (only where the segment also has another type, else they equal the total).

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | all D1 | all R1 | pooled | pooled changed | pooled net | sub prec | del prec | ins prec | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-t2 | 0.57 | 0.56 | 0.61 | 0.56 | 0.61 | 0.49 | 0.60 | 0.55 | 0.57 | 1367 | -204 | 0.60 | 0.73 | 0.34 | PASS |
| F1-t3 | 0.65 | 0.58 | 0.72 | 0.71 | 0.67 | 0.53 | 0.68 | 0.63 | 0.65 | 437 | -135 | 0.75 | 0.72 | 0.55 | PASS |
| F2-w2 | 0.53 | 0.53 | 0.61 | 0.57 | 0.62 | 0.55 | 0.58 | 0.55 | 0.57 | 2090 | -276 | 0.56 | 0.74 | 0.32 | PASS |
| F2-w3 | 0.59 | 0.58 | 0.62 | 0.59 | 0.65 | 0.52 | 0.62 | 0.57 | 0.60 | 1394 | -269 | 0.64 | 0.73 | 0.40 | PASS |
| F3 | 0.52 | 0.55 | 0.58 | 0.54 | 0.55 | 0.50 | 0.56 | 0.54 | 0.55 | 1602 | -148 | 0.56 | 0.73 | 0.25 | fail |
| D-all | 0.42 | 0.43 | 0.49 | 0.42 | 0.45 | 0.50 | 0.46 | 0.43 | 0.45 | 5263 | 583 | 0.44 | 0.71 | 0.16 | n/a (direct) |
| D-FRc | 0.37 | 0.36 | 0.46 | 0.37 | 0.40 | 0.47 | 0.41 | 0.38 | 0.40 | 6078 | 1271 | 0.40 | 0.70 | 0.13 | n/a (direct) |
| D-QWc | 0.37 | 0.36 | 0.43 | 0.37 | 0.37 | 0.44 | 0.40 | 0.38 | 0.39 | 5820 | 1330 | 0.39 | 0.68 | 0.12 | n/a (direct) |

### System scores (cpCER %, Δ vs anchor per recording)

Anchor: D1 31.81 / R1 31.99. Gated configs: ['F1-t2', 'F1-t3', 'F2-w2', 'F2-w3'].

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | chars sub/ins | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v6-F1-t2 | in-sample | 31.44 | 31.76 | 28.54 (-0.35) | 27.70 (-0.20) | 46.86 (-0.65) | 52.54 (-0.52) | 18.93 (-0.12) | 15.05 (+0.04) | 0.04 | 792/162 | - |
| v6-F1-t3 | in-sample | 31.52 | 31.76 | 28.59 (-0.29) | 27.75 (-0.15) | 47.05 (-0.46) | 52.55 (-0.50) | 18.91 (-0.14) | 14.99 (-0.02) | -0.02 | 246/37 | - |
| v6-F2-w2 | in-sample | 31.38 | 31.66 | 28.73 (-0.15) | 27.91 (+0.01) | 46.66 (-0.86) | 52.14 (-0.91) | 18.74 (-0.31) | 14.93 (-0.08) | 0.01 | 1347/170 | - |
| v6-F2-w3 | in-sample | 31.30 | 31.62 | 28.34 (-0.54) | 27.55 (-0.35) | 46.79 (-0.72) | 52.32 (-0.74) | 18.76 (-0.29) | 14.99 (-0.02) | -0.02 | 851/124 | - |
| v6-loso-F1 | LOSO-F1 | 31.44 | 31.76 | 28.54 (-0.35) | 27.70 (-0.20) | 46.86 (-0.65) | 52.54 (-0.52) | 18.93 (-0.12) | 15.05 (+0.04) | 0.04 | 792/162 | 20260909-1:F1-t2 20260909-6:F1-t2 20260915-6:F1-t2 |
| v6-loso-F2 | LOSO-F2 | 31.43 | 31.74 | 28.73 (-0.15) | 27.91 (+0.01) | 46.79 (-0.72) | 52.32 (-0.74) | 18.76 (-0.29) | 14.99 (-0.02) | 0.01 | 1095/131 | 20260909-1:F2-w2 20260909-6:F2-w3 20260915-6:F2-w3 |
| v6-loso-ALL | LOSO-ALL | 31.43 | 31.74 | 28.73 (-0.15) | 27.91 (+0.01) | 46.79 (-0.72) | 52.32 (-0.74) | 18.76 (-0.29) | 14.99 (-0.02) | 0.01 | 1095/131 | 20260909-1:F2-w2 20260909-6:F2-w3 20260915-6:F2-w3 |

- LOSO F1: **D1 31.44 / R1 31.76**, worst recording +0.04 → **ADOPT-eligible** (selections {'20260909-1': 'F1-t2', '20260909-6': 'F1-t2', '20260915-6': 'F1-t2'})
- LOSO F2: **D1 31.43 / R1 31.74**, worst recording +0.01 → **ADOPT-eligible** (selections {'20260909-1': 'F2-w2', '20260909-6': 'F2-w3', '20260915-6': 'F2-w3'})
- LOSO ALL: **D1 31.43 / R1 31.74**, worst recording +0.01 → **ADOPT-eligible** (selections {'20260909-1': 'F2-w2', '20260909-6': 'F2-w3', '20260915-6': 'F2-w3'})

Direct replacement of MOSS's S text by the cross-front-end consensus (no MOSS vote; in-sample, no parameter selected, never an adoption candidate):

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | chars sub/ins |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v6-D-all | direct | 32.97 | 33.39 | 31.20 (+2.32) | 30.06 (+2.16) | 48.09 (+0.57) | 54.58 (+1.53) | 19.63 (+0.58) | 15.54 (+0.53) | 2.32 | 3200/974 |
| v6-D-FRc | direct | 34.17 | 35.01 | 33.44 (+4.55) | 32.48 (+4.58) | 48.92 (+1.40) | 55.93 (+2.87) | 20.17 (+1.12) | 16.63 (+1.62) | 4.58 | 3511/1391 |
| v6-D-QWc | direct | 34.37 | 34.81 | 32.78 (+3.90) | 31.96 (+4.06) | 49.76 (+2.25) | 56.42 (+3.36) | 20.56 (+1.51) | 16.04 (+1.03) | 4.06 | 3576/1217 |

## Run v8 — voters: FR_raw, FR_tse, FR_sep, FR_css, QW_raw, QW_tse, QW_sep, QW_css

### Feasibility (ORACLE/dev): precision of the top non-MOSS option by voter support k

Support k = number of the 8 voters giving the top non-MOSS option at a MOSS slot / gap. `prec` = (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]; `net` < 0 = fewer errors. Per-recording columns are precision.

| support | 0909-1_D1 prec | 0909-1_R1 prec | 0909-6_D1 prec | 0909-6_R1 prec | 0915-6_D1 prec | 0915-6_R1 prec | pooled prec | pooled changed | pooled net |
|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.12 | 0.11 | 0.19 | 0.20 | 0.15 | 0.15 | 0.16 | 5016 | 3429 |
| >= 1 | 0.26 | 0.26 | 0.37 | 0.34 | 0.32 | 0.38 | 0.32 | 12491 | 4536 |
| == 2 | 0.26 | 0.27 | 0.36 | 0.35 | 0.33 | 0.36 | 0.33 | 4060 | 1419 |
| >= 2 | 0.37 | 0.38 | 0.47 | 0.44 | 0.42 | 0.45 | 0.42 | 8380 | 1310 |
| == 3 | 0.34 | 0.38 | 0.46 | 0.44 | 0.39 | 0.50 | 0.41 | 1696 | 300 |
| >= 3 | 0.44 | 0.46 | 0.56 | 0.51 | 0.48 | 0.51 | 0.49 | 4531 | 55 |
| == 4 | 0.40 | 0.40 | 0.52 | 0.48 | 0.49 | 0.45 | 0.46 | 1299 | 114 |
| >= 4 | 0.50 | 0.50 | 0.60 | 0.54 | 0.53 | 0.52 | 0.54 | 2853 | -208 |
| == 5 | 0.51 | 0.48 | 0.58 | 0.52 | 0.47 | 0.62 | 0.53 | 607 | -35 |
| >= 5 | 0.59 | 0.58 | 0.65 | 0.58 | 0.56 | 0.55 | 0.60 | 1554 | -297 |
| == 6 | 0.58 | 0.66 | 0.60 | 0.56 | 0.66 | 0.56 | 0.60 | 468 | -96 |
| >= 6 | 0.64 | 0.64 | 0.69 | 0.64 | 0.62 | 0.53 | 0.64 | 947 | -263 |
| == 7 | 0.75 | 0.64 | 0.78 | 0.66 | 0.61 | 0.50 | 0.68 | 254 | -93 |
| >= 7 | 0.69 | 0.62 | 0.79 | 0.70 | 0.59 | 0.44 | 0.67 | 479 | -161 |
| == 8 | 0.60 | 0.61 | 0.81 | 0.75 | 0.56 | 0.40 | 0.65 | 225 | -69 |
| >= 8 | 0.60 | 0.61 | 0.81 | 0.75 | 0.56 | 0.40 | 0.65 | 225 | -69 |

Pooled, split by edit type:

| support | sub prec | sub changed | del prec | del changed | ins prec | ins changed |
|---|---|---|---|---|---|---|
| == 1 | 0.14 | 1980 | 0.42 | 1008 | 0.06 | 2262 |
| == 2 | 0.27 | 1591 | 0.54 | 1584 | 0.10 | 1033 |
| == 3 | 0.36 | 878 | 0.63 | 548 | 0.14 | 278 |
| == 4 | 0.39 | 699 | 0.65 | 447 | 0.18 | 156 |
| == 5 | 0.46 | 355 | 0.71 | 192 | 0.31 | 60 |
| == 6 | 0.57 | 227 | 0.72 | 190 | 0.32 | 51 |
| == 7 | 0.62 | 119 | 0.76 | 127 | 0.31 | 8 |
| == 8 | 0.59 | 110 | 0.73 | 106 | 0.72 | 9 |

Per-ASR support grid of the top option (pooled precision, changed chars in brackets):

| k_FR \ k_QW | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 |  | 0.166 (2648) | 0.235 (1031) | 0.324 (316) | 0.299 (107) |
| 1 | 0.152 (2510) | 0.406 (2003) | 0.449 (506) | 0.480 (247) | 0.511 (88) |
| 2 | 0.275 (1149) | 0.446 (508) | 0.491 (489) | 0.555 (211) | 0.616 (112) |
| 3 | 0.388 (371) | 0.466 (338) | 0.502 (229) | 0.578 (244) | 0.693 (127) |
| 4 | 0.390 (118) | 0.576 (79) | 0.638 (112) | 0.673 (127) | 0.653 (225) |

### Per-config precision (ORACLE/dev) and gate (pooled ≥ 0.55)

Type columns: precision of the config's substitutions / deletions / insertions alone (only where the segment also has another type, else they equal the total).

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | all D1 | all R1 | pooled | pooled changed | pooled net | sub prec | del prec | ins prec | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-t2 | 0.55 | 0.55 | 0.63 | 0.57 | 0.57 | 0.50 | 0.60 | 0.55 | 0.57 | 1876 | -282 | 0.57 | 0.73 | 0.28 | PASS |
| F1-t3 | 0.64 | 0.60 | 0.71 | 0.67 | 0.60 | 0.49 | 0.66 | 0.61 | 0.64 | 723 | -199 | 0.69 | 0.68 | 0.56 | PASS |
| F2-w2 | 0.53 | 0.53 | 0.62 | 0.59 | 0.60 | 0.57 | 0.58 | 0.56 | 0.57 | 2522 | -369 | 0.54 | 0.75 | 0.30 | PASS |
| F2-w3 | 0.59 | 0.56 | 0.64 | 0.60 | 0.63 | 0.55 | 0.62 | 0.58 | 0.60 | 1784 | -353 | 0.58 | 0.75 | 0.34 | PASS |
| F3 | 0.54 | 0.54 | 0.60 | 0.54 | 0.55 | 0.51 | 0.57 | 0.54 | 0.55 | 1642 | -176 | 0.56 | 0.73 | 0.25 | PASS |
| D-all | 0.44 | 0.45 | 0.53 | 0.45 | 0.48 | 0.51 | 0.48 | 0.46 | 0.47 | 5159 | 297 | 0.43 | 0.71 | 0.17 | n/a (direct) |
| D-FRc | 0.38 | 0.37 | 0.47 | 0.38 | 0.41 | 0.48 | 0.42 | 0.39 | 0.40 | 5978 | 1156 | 0.40 | 0.69 | 0.14 | n/a (direct) |
| D-QWc | 0.38 | 0.37 | 0.45 | 0.38 | 0.38 | 0.45 | 0.41 | 0.39 | 0.40 | 5742 | 1186 | 0.39 | 0.69 | 0.12 | n/a (direct) |

### System scores (cpCER %, Δ vs anchor per recording)

Anchor: D1 31.81 / R1 31.99. Gated configs: ['F1-t2', 'F1-t3', 'F2-w2', 'F2-w3', 'F3'].

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | chars sub/ins | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v8-F1-t2 | in-sample | 31.45 | 31.92 | 28.62 (-0.27) | 27.79 (-0.11) | 46.63 (-0.89) | 52.61 (-0.45) | 19.09 (+0.04) | 15.37 (+0.36) | 0.36 | 951/193 | - |
| v8-F1-t3 | in-sample | 31.43 | 31.75 | 28.40 (-0.48) | 27.62 (-0.28) | 46.87 (-0.64) | 52.55 (-0.50) | 19.01 (-0.04) | 15.07 (+0.06) | 0.06 | 368/47 | - |
| v8-F2-w2 | in-sample | 31.53 | 31.83 | 28.93 (+0.05) | 28.12 (+0.23) | 46.64 (-0.87) | 52.06 (-0.99) | 19.02 (-0.03) | 15.32 (+0.31) | 0.31 | 1491/151 | - |
| v8-F2-w3 | in-sample | 31.28 | 31.73 | 28.31 (-0.57) | 27.70 (-0.20) | 46.64 (-0.87) | 52.23 (-0.83) | 18.88 (-0.17) | 15.27 (+0.26) | 0.26 | 1032/104 | - |
| v8-F3 | in-sample | 31.56 | 31.87 | 28.76 (-0.12) | 27.88 (-0.01) | 46.85 (-0.67) | 52.57 (-0.49) | 19.07 (+0.02) | 15.17 (+0.16) | 0.16 | 913/203 | - |
| v8-loso-F1 | LOSO-F1 | 31.43 | 31.75 | 28.40 (-0.48) | 27.62 (-0.28) | 46.87 (-0.64) | 52.55 (-0.50) | 19.01 (-0.04) | 15.07 (+0.06) | 0.06 | 368/47 | 20260909-1:F1-t3 20260909-6:F1-t3 20260915-6:F1-t3 |
| v8-loso-F2 | LOSO-F2 | 31.28 | 31.73 | 28.31 (-0.57) | 27.70 (-0.20) | 46.64 (-0.87) | 52.23 (-0.83) | 18.88 (-0.17) | 15.27 (+0.26) | 0.26 | 1032/104 | 20260909-1:F2-w3 20260909-6:F2-w3 20260915-6:F2-w3 |
| v8-loso-F3 | LOSO-F3 | 31.56 | 31.87 | 28.76 (-0.12) | 27.88 (-0.01) | 46.85 (-0.67) | 52.57 (-0.49) | 19.07 (+0.02) | 15.17 (+0.16) | 0.16 | 913/203 | 20260909-1:F3 20260909-6:F3 20260915-6:F3 |
| v8-loso-ALL | LOSO-ALL | 31.35 | 31.84 | 28.31 (-0.57) | 27.70 (-0.20) | 46.87 (-0.64) | 52.55 (-0.50) | 18.88 (-0.17) | 15.27 (+0.26) | 0.26 | 731/66 | 20260909-1:F2-w3 20260909-6:F1-t3 20260915-6:F2-w3 |

- LOSO F1: **D1 31.43 / R1 31.75**, worst recording +0.06 → **ADOPT-eligible** (selections {'20260909-1': 'F1-t3', '20260909-6': 'F1-t3', '20260915-6': 'F1-t3'})
- LOSO F2: **D1 31.28 / R1 31.73**, worst recording +0.26 → **ADOPT-eligible** (selections {'20260909-1': 'F2-w3', '20260909-6': 'F2-w3', '20260915-6': 'F2-w3'})
- LOSO F3: **D1 31.56 / R1 31.87**, worst recording +0.16 → **ADOPT-eligible** (selections {'20260909-1': 'F3', '20260909-6': 'F3', '20260915-6': 'F3'})
- LOSO ALL: **D1 31.35 / R1 31.84**, worst recording +0.26 → **ADOPT-eligible** (selections {'20260909-1': 'F2-w3', '20260909-6': 'F1-t3', '20260915-6': 'F2-w3'})

Direct replacement of MOSS's S text by the cross-front-end consensus (no MOSS vote; in-sample, no parameter selected, never an adoption candidate):

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | chars sub/ins |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v8-D-all | direct | 33.01 | 33.35 | 31.14 (+2.26) | 30.01 (+2.11) | 47.94 (+0.42) | 54.26 (+1.20) | 19.97 (+0.92) | 15.79 (+0.78) | 2.26 | 3030/750 |
| v8-D-FRc | direct | 34.09 | 34.81 | 33.21 (+4.33) | 32.36 (+4.46) | 48.86 (+1.35) | 55.94 (+2.89) | 20.20 (+1.15) | 16.13 (+1.12) | 4.46 | 3455/1315 |
| v8-D-QWc | direct | 34.25 | 34.85 | 32.74 (+3.86) | 32.00 (+4.10) | 49.45 (+1.93) | 56.37 (+3.31) | 20.57 (+1.52) | 16.17 (+1.16) | 4.10 | 3518/1098 |

## Pre-registration (verbatim, written before any number)


Written 2026-12-12 13:30 JST before any number of this experiment was computed (the R10-A per-version single-pair
numbers in `results/phase2/ovl_retx/results.md` were already known; no multi-front-end statistic had been computed).

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording D1 28.88 /
47.51 / 19.05, R1 27.90 / 53.06 / 15.01). D1 and R1 independent tracks, parameters shared, LOSO = hold out one session
(both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared`, ties → config order).
cpCER only via `p2score` / `scripts/score_systems.py`. References only in ORACLE/dev rows. Code: `mtasr/ensemble/fe_fusion.py`
(reuses `ovl_retx` sets / caches / targets / `with_texts`, `asr_ens.align` / `vote`). No training, no GPU.

## Segment set and voters
S = R10-A set (1,248 anchor-overlapped segments ≥ 1 s not in dom80; `ovl_retx.s_set`), restricted to the 1,238 extracted
segments (10 segments of 20260915-6_D1 without enrolment keep the anchor). All other segments = anchor.
- **6-voter run (v6)**: FR × {raw, tse, sep}, QW × {raw, tse, sep} from `results/phase2/ovl_retx/asr/<version>/<model>/<rec>.json`.
- **8-voter run (v8)**, only if `results/phase2/css_sc/asr/.done` appears within 90 min of the v6 run (poll 120 s): + FR × css,
  QW × css from `results/phase2/css_sc/asr/css/<model>/<rec>.json`. On segments where R11-B fell back to raw (no css
  item in the cache) the css voters **abstain** (they are not duplicated from raw).
Every voter is Levenshtein star-aligned to the MOSS characters (`asr_ens.align`): per MOSS slot a fill (char or "" =
deletion), per gap an inserted string.

## Feasibility (dev, ORACLE target) — written for every config regardless of the gate
Target = own-speaker reference chars in [start − 1, end + 1] (`ovl_retx.oracle_targets(key, 1.0)`). For a set of edits
applied to the MOSS text of a segment: changed = Levenshtein(MOSS, new), net = semiglobal(new) − semiglobal(MOSS);
**precision = Σ(changed − net) / (2 Σ changed)** (R10-A / R6-B formula), pooled over segments.
- **Support table**: at each slot / gap, the top non-MOSS option (most voters; ties → lexicographically first) and its
  support k = number of voters giving it. Precision and changed characters of applying exactly the support-k edits, for
  k = 1…n_voters and cumulatively ≥ k; per recording and pooled; also split by edit type (sub / del / ins).
- **Per-ASR support grid** (k_FR, k_QW) for the top option, pooled precision per cell (k_FR, k_QW ≥ 1).
- **Per-config precision** (the config's full edit set, i.e. new text vs MOSS), per recording and pooled, changed chars.

## Families (fixed; 5 configs per voter run)
1. **F1-t2 / F1-t3** cross-front-end agreement, same ASR: a non-MOSS option (substitution, deletion, or inserted string)
   at a slot / gap is applied iff ≥ t of FR's front-end outputs AND ≥ t of QW's front-end outputs give exactly that
   option (t = 2 or 3; v6: of 3 each, i.e. ≥ 4 / ≥ 6 voters; v8: of 4 each, abstaining css voters count as not supporting).
2. **F2-w2 / F2-w3** weighted char-ROVER over all voters: `asr_ens.vote(MOSS, voters (weight 1 each), w_anchor = w,
   k_min = 1, sub_only = False)` (weighted plurality per slot and gap including voters that agree with MOSS, ties → MOSS;
   substitution plus insertion / deletion as in the adopted rule).
3. **F3** front-end ROVER then ASR agreement: per ASR, `vote(raw text, [tse, sep (, css)] weight 1, w_anchor = 1, k_min = 1,
   sub_only = False)` (uniform plurality over that ASR's front-end outputs, raw is backbone / tie-breaker; if raw is empty
   the first non-empty of tse, sep, css is backbone) → one FR text and one QW text; then the adopted rover3w1.5 rule
   `vote(MOSS, [FRc, QWc], 1.5, 1, False)`.

**Gate**: system-level scoring and LOSO only for configs whose pooled per-config precision ≥ 0.55. Per family, LOSO over
that family's gated configs (`loso_shared`); also an all-gated-configs LOSO (reported). Hyps `hyps/moss-fefuse__<run>-<cfg>`
and `hyps/moss-fefuse__<run>-loso-<family>`.

## Direct replacement (user question; in-sample only, scored regardless of precision, never an adoption candidate)
MOSS text on S replaced by a cross-front-end consensus without a MOSS vote:
- **D-all** (primary): uniform plurality ROVER over all voters, backbone = the voter text with the smallest summed
  Levenshtein distance to the other voters (medoid; ties → order FR raw, tse, sep, (css), QW raw, tse, sep, (css)),
  `vote(backbone, others weight 1, w_anchor = 1, k_min = 1, sub_only = False)`.
- D-FRc, D-QWc (descriptive): the F3 per-ASR front-end consensus text alone.
Segments where every voter is empty: D-all gives "" (that is what replacement means).

## Adoption rule
A family's LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is worse
than the anchor by > 0.3 pp; if several families qualify, the lowest mean (D1 + R1)/2 LOSO. No family extension after
seeing results. v6 and v8 reported separately.


