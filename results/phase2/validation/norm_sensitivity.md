# Normaliser sensitivity of cpCER (V-4)

Pre-registration: `results/phase2/validation/norm_PREREG.md`. Code: `mtasr/ensemble/norm_sensitivity.py`. Per-recording rows: `norm_sensitivity.csv` (+ `norm_sensitivity_counts.csv`). Log: `logs/phase2/norm_sensitivity.log`. Dev-only (3 sessions × D1/R1); the same transform is applied to reference and hypothesis, then meeteval cpWER on characters.

Gate: N0 reproduces `mtasr.evaluate.compute_cpcer` on all 54 (system, recording) pairs (max |diff| 0.0e+00); N1 ≡ N0 (max |diff| 0.0e+00) because the project normaliser already keeps only letters/numbers.

Variants: **N0** project default; **N1** N0 + strip punct/space (≡ N0); **N2** N1 − non-initial 儿; **N3** N1 − 哈/呵/嘿; **N4** N1 − standalone 嗯/啊/哦/呃/额; **N5** N2+N3+N4; **N6** N1 + isolated Arabic digit → 汉字; **N7** NFKC off (strict).

## Summary

**(a) Band.** Adopted `moss-r18__compose-insample` macro cpCER under N0–N7: D1 29.15–31.18 (band 2.03 pp, lowest under N5); R1 29.41–31.41 (band 2.00 pp, lowest under N5). Per recording the band is 1.22–2.68 pp. Every lenient variant lowers cpCER, so the project default N0 is the *upper* end of the band: if the official normaliser is more lenient, the official number is expected to be up to ~2 pp lower, not higher. Single conventions on the adopted system (mean Δ over 6 recordings): erhua N2 -1.06, laughter N3 -0.52, fillers N4 -0.38, digits N6 -0.01, NFKC off N7 +0.00 pp. N7 changes no score at all (max |Δ| 0.0e+00 pp over all systems × recordings): no reference or hypothesis text in the pool contains a character NFKC would alter after tag stripping + lowercasing; N1 ≡ N0 by construction.

**(b) Ranking and step signs.** Kendall tau vs N0: D1 min 1.00, R1 min 0.89. The adopted system is rank 1 under every variant on both tracks, and the order of the 7 MOSS-based systems never changes. Only flips: R1 N2: MOSS greedy/MOSS-free cascade, MOSS beam-2/MOSS-free cascade; R1 N5: MOSS greedy/MOSS-free cascade, MOSS beam-2/MOSS-free cascade (on R1 the MOSS-free cascade is 0.2–0.5 pp better than MOSS greedy/beam-2 under N0; erhua-agnostic scoring removes MOSS's ~170 written 儿 per 20260909-1 recording that the reference lacks, so MOSS greedy/beam-2 overtake the cascade. This affects only the baselines, not the adopted chain). Every adoption step keeps a negative macro Δ under every variant (10/10 step×device cells). Smallest margins: D1 R12→R14 N0 -0.031, range over variants 0.030 (weakest N4 -0.022); D1 R14→R18 N0 -0.088, range over variants 0.046 (weakest N4 -0.077); R1 R12→R14 N0 -0.129, range over variants 0.012 (weakest N6 -0.129); R1 R14→R18 N0 -0.083, range over variants 0.056 (weakest N5 -0.028). MOSS→R18 stays between D1 -7.19 and -7.73 pp, R1 -6.16 and -6.53 pp. Per recording, signs are less stable: R4→R7 20260909-1_D1 (N0 -0.518, range -0.539…+0.124, 1 variants flip); R4→R7 20260909-1_R1 (N0 -0.345, range -0.351…+0.110, 2 variants flip); R4→R7 20260915-6_R1 (N0 +0.095, range -0.547…+0.095, 3 variants flip); R7→R12 20260909-1_R1 (N0 -0.345, range -0.378…+0.124, 2 variants flip); R14→R18 20260909-1_D1 (N0 +0.173, range -0.014…+0.189, 2 variants flip); R14→R18 20260915-6_R1 (N0 -0.116, range -0.116…+0.055, 2 variants flip). The R12→R14 and R14→R18 steps (≤ 0.13 pp) are of the order of the normaliser-induced change of the step itself (≤ 0.06 pp), so they are sign-robust but their size is not established to better than ~±0.05 pp.

**(c) Most sensitive convention.** Erhua (儿) is the largest single-convention effect on every recording for both MOSS and the adopted system (table below). Its direction is session-specific: the 20260909-1 reference contains **no** non-initial 儿 while MOSS writes ~170 (adopted ~130), whereas 20260915-6's reference writes 208 (MOSS ~190, adopted 128–157). Laughter is second on 20260909-1 (reference has 114 哈/呵/嘿, systems ~0; ≈ −0.9 pp for the adopted system); fillers are third (≈ −0.3 to −0.5 pp). Digits (≤ 0.03 pp) and full/half-width (0) do not matter on this data.

**(d) What to ask the organisers for (in priority order).** (1) The exact text normaliser used by the official cpCER scorer (code or a written spec, version-pinned), and whether reference and hypothesis go through the same function. (2) Erhua policy: is 儿 after a character kept, stripped, or normalised; and whether the reference convention is uniform across sessions (on dev it is not: 20260909-1 has none, 20260915-6 has many). (3) Laughter / non-speech tokens (哈哈, 呵呵, 嘿嘿): are they scored, removed from the reference, or replaced by tags. (4) The list of fillers / interjections removed (嗯 啊 哦 呃 额 嘿 …) and whether removal is token-level or character-level. (5) Number handling (Arabic vs Chinese numerals, ITN). (6) Punctuation / full-width handling — not material here but should be confirmed. Until then, report N0 numbers with a ≈ 2 pp downward uncertainty band (N5) and treat adoption steps < 0.1 pp as ties.

## Macro cpCER (%) — D1

| system | label | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | band (max−min) |
|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MOSS greedy | 38.72 | 38.72 | 37.35 | 38.36 | 38.25 | 36.48 | 38.71 | 38.72 | 2.24 |
| moss__beam2 | MOSS beam-2 | 38.44 | 38.44 | 37.11 | 38.06 | 37.97 | 36.17 | 38.43 | 38.44 | 2.27 |
| moss-diarg__nemotron3__beam2__M3-diar+c0.05 | R4 | 32.44 | 32.44 | 31.14 | 31.91 | 31.99 | 30.07 | 32.43 | 32.44 | 2.37 |
| moss-asrens2__ovldom__B-dom80 | R7 | 31.81 | 31.81 | 30.69 | 31.29 | 31.36 | 29.62 | 31.81 | 31.81 | 2.20 |
| moss-fefuse__v6-F2-w3 | R12 | 31.30 | 31.30 | 30.34 | 30.75 | 30.88 | 29.32 | 31.29 | 31.30 | 1.98 |
| moss-r14a__V7-F2-w3 | R14 | 31.27 | 31.27 | 30.29 | 30.72 | 30.86 | 29.27 | 31.26 | 31.27 | 2.00 |
| moss-r18__compose-insample | R18 (adopted) | 31.18 | 31.18 | 30.17 | 30.63 | 30.78 | 29.15 | 31.17 | 31.18 | 2.03 |
| nemo-cascade__fireredasr2 | MOSS-free cascade | 39.27 | 39.27 | 38.66 | 38.80 | 38.90 | 37.79 | 39.26 | 39.27 | 1.49 |
| doverlap-S1-exclusive__sensevoice__none | Phase-1 cascade | 57.88 | 57.88 | 57.41 | 57.84 | 57.50 | 57.00 | 57.61 | 57.88 | 0.88 |

## Macro cpCER (%) — R1

| system | label | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | band (max−min) |
|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MOSS greedy | 37.83 | 37.83 | 36.45 | 37.45 | 37.54 | 35.72 | 37.82 | 37.83 | 2.11 |
| moss__beam2 | MOSS beam-2 | 37.56 | 37.56 | 36.14 | 37.18 | 37.31 | 35.47 | 37.55 | 37.56 | 2.09 |
| moss-diarg__nemotron3__beam2__M3-diar+c0.05 | R4 | 32.33 | 32.33 | 30.96 | 31.86 | 31.97 | 30.07 | 32.32 | 32.33 | 2.26 |
| moss-asrens2__ovldom__B-dom80 | R7 | 31.99 | 31.99 | 30.67 | 31.51 | 31.58 | 29.72 | 31.98 | 31.99 | 2.27 |
| moss-fefuse__v6-F2-w3 | R12 | 31.62 | 31.62 | 30.51 | 31.13 | 31.24 | 29.57 | 31.61 | 31.62 | 2.05 |
| moss-r14a__V7-F2-w3 | R14 | 31.49 | 31.49 | 30.37 | 31.00 | 31.10 | 29.44 | 31.48 | 31.49 | 2.06 |
| moss-r18__compose-insample | R18 (adopted) | 31.41 | 31.41 | 30.29 | 30.92 | 31.05 | 29.41 | 31.40 | 31.41 | 2.00 |
| nemo-cascade__fireredasr2 | MOSS-free cascade | 37.35 | 37.35 | 36.62 | 36.83 | 36.98 | 35.74 | 37.34 | 37.35 | 1.61 |
| doverlap-S1-exclusive__sensevoice__none | Phase-1 cascade | 54.74 | 54.74 | 54.22 | 54.69 | 54.37 | 53.78 | 54.53 | 54.74 | 0.96 |

## (a) Uncertainty band of the adopted system

| device | N0 | min | argmin | max | argmax | band_all | band_N0_N6 | N7_minus_N0 |
|---|---|---|---|---|---|---|---|---|
| D1 | 31.18 | 29.15 | N5 | 31.18 | N0 | 2.03 | 2.03 | 0.00 |
| 20260909-1_D1 | 28.48 | 25.80 | N5 | 28.48 | N0 | 2.68 | 2.68 | 0.00 |
| 20260909-6_D1 | 46.48 | 44.29 | N5 | 46.48 | N0 | 2.19 | 2.19 | 0.00 |
| 20260915-6_D1 | 18.57 | 17.35 | N5 | 18.57 | N0 | 1.22 | 1.22 | 0.00 |
| R1 | 31.41 | 29.41 | N5 | 31.41 | N0 | 2.00 | 2.00 | 0.00 |
| 20260909-1_R1 | 27.15 | 24.49 | N5 | 27.15 | N0 | 2.67 | 2.67 | 0.00 |
| 20260909-6_R1 | 52.24 | 50.45 | N5 | 52.24 | N0 | 1.79 | 1.79 | 0.00 |
| 20260915-6_R1 | 14.83 | 13.29 | N5 | 14.83 | N0 | 1.54 | 1.54 | 0.00 |

## (b) Ranking preservation and adoption-step signs

Kendall tau-b of each variant's ranking of the 9 systems (macro cpCER) vs N0's ranking; `top1` = best system under the variant; `pairs flipped` = system pairs whose order differs from N0.

| device | variant | kendall_tau | top1 | pairs_flipped |
|---|---|---|---|---|
| D1 | N0 | 1.00 | R18 (adopted) | none |
| D1 | N1 | 1.00 | R18 (adopted) | none |
| D1 | N2 | 1.00 | R18 (adopted) | none |
| D1 | N3 | 1.00 | R18 (adopted) | none |
| D1 | N4 | 1.00 | R18 (adopted) | none |
| D1 | N5 | 1.00 | R18 (adopted) | none |
| D1 | N6 | 1.00 | R18 (adopted) | none |
| D1 | N7 | 1.00 | R18 (adopted) | none |
| R1 | N0 | 1.00 | R18 (adopted) | none |
| R1 | N1 | 1.00 | R18 (adopted) | none |
| R1 | N2 | 0.89 | R18 (adopted) | MOSS greedy/MOSS-free cascade, MOSS beam-2/MOSS-free cascade |
| R1 | N3 | 1.00 | R18 (adopted) | none |
| R1 | N4 | 1.00 | R18 (adopted) | none |
| R1 | N5 | 0.89 | R18 (adopted) | MOSS greedy/MOSS-free cascade, MOSS beam-2/MOSS-free cascade |
| R1 | N6 | 1.00 | R18 (adopted) | none |
| R1 | N7 | 1.00 | R18 (adopted) | none |

Per-step Δ macro cpCER (pp; negative = the later system is better) under each variant:

| device | step | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | all<0 | range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | R4→R7 | -0.62 | -0.62 | -0.44 | -0.63 | -0.63 | -0.45 | -0.62 | -0.62 | True | 0.19 |
| D1 | R7→R12 | -0.52 | -0.52 | -0.35 | -0.54 | -0.48 | -0.30 | -0.52 | -0.52 | True | 0.24 |
| D1 | R12→R14 | -0.03 | -0.03 | -0.05 | -0.03 | -0.02 | -0.05 | -0.03 | -0.03 | True | 0.03 |
| D1 | R14→R18 | -0.09 | -0.09 | -0.12 | -0.09 | -0.08 | -0.12 | -0.09 | -0.09 | True | 0.05 |
| D1 | MOSS→R18 | -7.54 | -7.54 | -7.19 | -7.73 | -7.47 | -7.33 | -7.54 | -7.54 | True | 0.54 |
| R1 | R4→R7 | -0.34 | -0.34 | -0.29 | -0.35 | -0.39 | -0.35 | -0.34 | -0.34 | True | 0.10 |
| R1 | R7→R12 | -0.37 | -0.37 | -0.16 | -0.38 | -0.34 | -0.15 | -0.37 | -0.37 | True | 0.23 |
| R1 | R12→R14 | -0.13 | -0.13 | -0.14 | -0.13 | -0.13 | -0.14 | -0.13 | -0.13 | True | 0.01 |
| R1 | R14→R18 | -0.08 | -0.08 | -0.08 | -0.08 | -0.05 | -0.03 | -0.08 | -0.08 | True | 0.06 |
| R1 | MOSS→R18 | -6.42 | -6.42 | -6.16 | -6.53 | -6.49 | -6.31 | -6.42 | -6.42 | True | 0.37 |

Per-recording step Δ (pp): value under N0, min/max over N0–N7, number of variants whose sign differs from N0's:

| step | recording | N0 | min | max | sign_flips_vs_N0 |
|---|---|---|---|---|---|
| R4→R7 | 20260909-1_D1 | -0.52 | -0.54 | 0.12 | 1 |
| R4→R7 | 20260909-1_R1 | -0.35 | -0.35 | 0.11 | 2 |
| R4→R7 | 20260909-6_D1 | -0.49 | -0.54 | -0.23 | 0 |
| R4→R7 | 20260909-6_R1 | -0.76 | -0.83 | -0.52 | 0 |
| R4→R7 | 20260915-6_D1 | -0.87 | -1.22 | -0.87 | 0 |
| R4→R7 | 20260915-6_R1 | 0.10 | -0.55 | 0.10 | 3 |
| R7→R12 | 20260909-1_D1 | -0.54 | -0.58 | -0.04 | 0 |
| R7→R12 | 20260909-1_R1 | -0.35 | -0.38 | 0.12 | 2 |
| R7→R12 | 20260909-6_D1 | -0.72 | -0.76 | -0.41 | 0 |
| R7→R12 | 20260909-6_R1 | -0.74 | -0.74 | -0.35 | 0 |
| R7→R12 | 20260915-6_D1 | -0.29 | -0.46 | -0.29 | 0 |
| R7→R12 | 20260915-6_R1 | -0.02 | -0.21 | -0.02 | 0 |
| R12→R14 | 20260909-1_D1 | -0.03 | -0.14 | -0.01 | 0 |
| R12→R14 | 20260909-1_R1 | -0.32 | -0.33 | -0.31 | 0 |
| R12→R14 | 20260909-6_D1 | -0.01 | -0.01 | 0.00 | 0 |
| R12→R14 | 20260909-6_R1 | -0.03 | -0.08 | -0.03 | 0 |
| R12→R14 | 20260915-6_D1 | -0.05 | -0.05 | -0.01 | 0 |
| R12→R14 | 20260915-6_R1 | -0.04 | -0.04 | 0.00 | 0 |
| R14→R18 | 20260909-1_D1 | 0.17 | -0.01 | 0.19 | 2 |
| R14→R18 | 20260909-1_R1 | -0.08 | -0.19 | -0.03 | 0 |
| R14→R18 | 20260909-6_D1 | -0.30 | -0.31 | -0.30 | 0 |
| R14→R18 | 20260909-6_R1 | -0.05 | -0.06 | 0.00 | 0 |
| R14→R18 | 20260915-6_D1 | -0.14 | -0.14 | -0.03 | 0 |
| R14→R18 | 20260915-6_R1 | -0.12 | -0.12 | 0.05 | 2 |
| MOSS→R18 | 20260909-1_D1 | -3.20 | -3.37 | -2.55 | 0 |
| MOSS→R18 | 20260909-1_R1 | -5.42 | -5.49 | -4.60 | 0 |
| MOSS→R18 | 20260909-6_D1 | -17.77 | -18.16 | -17.03 | 0 |
| MOSS→R18 | 20260909-6_R1 | -7.76 | -7.90 | -7.23 | 0 |
| MOSS→R18 | 20260915-6_D1 | -1.66 | -2.04 | -1.66 | 0 |
| MOSS→R18 | 20260915-6_R1 | -6.09 | -7.10 | -6.09 | 0 |

## (c) Which convention matters, per recording

Δ cpCER (pp) vs N0 for the single-convention variants; counts are characters in the reference vs the hypothesis (儿 = non-initial 儿; laugh = 哈/呵/嘿; filler = characters in standalone filler tokens).

| system | recording | N0 | ΔN2 | ΔN3 | ΔN4 | ΔN5 | ΔN6 | ΔN7 | erhua_ref_hyp | laugh_ref_hyp | filler_ref_hyp | largest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSS greedy | 20260909-1_D1 | 31.68 | -1.95 | -0.78 | -0.51 | -3.33 | -0.03 | 0.00 | 0/168 | 114/0 | 131/112 | erhua |
| MOSS greedy | 20260909-1_R1 | 32.57 | -2.08 | -0.82 | -0.50 | -3.49 | -0.03 | 0.00 | 0/178 | 114/1 | 131/109 | erhua |
| MOSS greedy | 20260909-6_D1 | 64.25 | -1.81 | -0.16 | -0.56 | -2.55 | 0.00 | 0.00 | 34/172 | 117/0 | 80/148 | erhua |
| MOSS greedy | 20260909-6_R1 | 60.00 | -1.40 | -0.29 | -0.45 | -2.33 | 0.00 | 0.00 | 34/169 | 117/0 | 80/128 | erhua |
| MOSS greedy | 20260915-6_D1 | 20.23 | -0.34 | -0.14 | -0.34 | -0.85 | 0.00 | 0.00 | 208/190 | 17/0 | 100/108 | erhua |
| MOSS greedy | 20260915-6_R1 | 20.92 | -0.64 | -0.04 | 0.10 | -0.53 | 0.00 | 0.00 | 208/191 | 17/0 | 100/112 | erhua |
| R18 (adopted) | 20260909-1_D1 | 28.48 | -1.37 | -0.95 | -0.29 | -2.68 | -0.03 | 0.00 | 0/130 | 114/0 | 131/63 | erhua |
| R18 (adopted) | 20260909-1_R1 | 27.15 | -1.41 | -0.89 | -0.29 | -2.67 | -0.03 | 0.00 | 0/125 | 114/1 | 131/69 | erhua |
| R18 (adopted) | 20260909-6_D1 | 46.48 | -1.07 | -0.55 | -0.45 | -2.19 | 0.00 | 0.00 | 34/132 | 117/0 | 80/120 | erhua |
| R18 (adopted) | 20260909-6_R1 | 52.24 | -1.00 | -0.43 | -0.35 | -1.79 | 0.00 | 0.00 | 34/118 | 117/0 | 80/119 | erhua |
| R18 (adopted) | 20260915-6_D1 | 18.57 | -0.60 | -0.15 | -0.45 | -1.22 | 0.00 | 0.00 | 208/157 | 17/0 | 100/86 | erhua |
| R18 (adopted) | 20260915-6_R1 | 14.83 | -0.94 | -0.15 | -0.43 | -1.54 | 0.00 | 0.00 | 208/128 | 17/0 | 100/86 | erhua |

Mean Δ vs N0 over the 6 recordings (pp), per system:

| system | label | N2 | N3 | N4 | N6 | N7 |
|---|---|---|---|---|---|---|
| moss_transcribe_diarize | MOSS greedy | -1.37 | -0.37 | -0.38 | -0.01 | 0.00 |
| moss__beam2 | MOSS beam-2 | -1.37 | -0.38 | -0.36 | -0.01 | 0.00 |
| moss-diarg__nemotron3__beam2__M3-diar+c0.05 | R4 | -1.33 | -0.50 | -0.40 | -0.01 | 0.00 |
| moss-asrens2__ovldom__B-dom80 | R7 | -1.22 | -0.50 | -0.43 | -0.01 | 0.00 |
| moss-fefuse__v6-F2-w3 | R12 | -1.03 | -0.52 | -0.40 | -0.01 | 0.00 |
| moss-r14a__V7-F2-w3 | R14 | -1.05 | -0.52 | -0.40 | -0.01 | 0.00 |
| moss-r18__compose-insample | R18 (adopted) | -1.06 | -0.52 | -0.38 | -0.01 | 0.00 |
| nemo-cascade__fireredasr2 | MOSS-free cascade | -0.67 | -0.49 | -0.37 | -0.01 | 0.00 |
| doverlap-S1-exclusive__sensevoice__none | Phase-1 cascade | -0.49 | -0.04 | -0.37 | -0.24 | 0.00 |

