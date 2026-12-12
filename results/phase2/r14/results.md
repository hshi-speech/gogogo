# R14 — VibeVoice as a 7th fusion voter (A) and a joint embedding-AND-Nemotron attribution rule (B)

## Verdict

| part | family | LOSO D1 | LOSO R1 | target | worst recording | rule |
|---|---|---|---|---|---|---|
| R14-A | F2 over V7 / V7b, MOSS w ∈ {3, 4} (4 configs, all gated; folds pick V7-w3 / V7-w3 / V7b-w3) — `hyps/moss-r14a__loso-F2` | **31.29** (−0.14) | **31.54** (−0.20) | ≤ 31.43 / 31.74 | +0.12 (20260915-6_R1, fold picks V7b-w3) | **PASS** |
| R14-B | joint embedding AND Nemotron rule (8 configs) — `hyps/moss-r14b__loso-J` (stage 3) | 32.85 (+0.41) | 32.79 (+0.46) | ≤ 32.44 / 32.33 | +0.91 / +0.76 (20260909-6) | **FAIL** — no config passes the stage-3 gate, so no full-pipeline run |

**R14-A passes the pre-registered adoption rule.** Best in-sample config `moss-r14a__V7-F2-w3` (VibeVoice weight 1, MOSS w3)
is 31.27 / 31.49 (vs 31.30 / 31.62) and is no worse than the adopted best on any recording (worst −0.01); the LOSO composite
is 31.29 / 31.54. The gain is small and concentrated: −0.32 on 20260909-1_R1, ≤ 0.05 elsewhere (in-sample, V7-w3); LOSO −0.14 /
−0.20. Labels, times and DER are unchanged (text-only step on S). All numbers re-scored with `scripts/score_systems.py`
(`scored/a`, `scored/b`).

## Reading

1. **VibeVoice is the weakest text source but the most independent one.** On the segments where it votes, its segment CER
   vs the own-speaker reference is 63.1 % (MOSS 33.8, FireRed 43–45, Qwen3 42–44 on the same 707 segments; on all of S with
   abstentions as empty text 70.0 vs MOSS 45.9, FR 58.6–60.5, QW 57.5–58.7). But its errors barely coincide with anyone
   else's: J_same with the six voters is 0.09–0.10 and with MOSS 0.12. Among the old voters it is 0.18–0.27 across ASRs
   and 0.48–0.51 between one ASR's raw and TSE versions. J_pos tells the same story (0.35–0.38 vs 0.42–0.78).
2. **Its agreement is informative.** At every level of support among the six old voters, the top option is more precise
   when VibeVoice gives it too: k6 = 3: 0.41 → 0.58; k6 = 4: 0.49 → 0.66; k6 = 5: 0.57 → 0.73; 6/6: 0.63 → 0.75. On its
   own (k6 = 0) it is 0.22 (3,402 chars), so the voting weight has to stay small. Every config's pooled precision went up
   over V6-F2-w3 (0.60): V7-w3 0.62, V7b-w3 0.62, V7-w4 0.66, V7b-w4 0.68. w4 makes fewer, more precise edits and scores
   worse at system level than w3 (fewer edits net). The independence argument for weight 2 (V7b) gives no clear benefit:
   31.32 / 31.50 vs V7's 31.27 / 31.49 at w3.
3. **Coverage limits the gain.** VibeVoice abstains on 43 % of S (16–27 % on 20260909-1 / 20260915-6, 60–66 % on
   20260909-6). It finds only 2–3 speakers there (R1-D2), so most anchor segments have no same-speaker VibeVoice
   segment. Every abstention is of that kind; the anchor's own speakers always map onto Nemotron. That is why the hardest
   session gains almost nothing (−0.01 / −0.03).
4. **Caveats.** Three sessions. The LOSO gain is 0.14 / 0.20 pp, of the same order as the fold-to-fold noise seen in
   R12-A. In-sample, 0.32 of the R1 gain comes from 20260909-1_R1 alone. The family is 4 configs plus the adopted w2/w3
   history, so selection bias is small but not zero. VibeVoice is 8B (R1-D2: 22 min GPU, peak 19.5 GB for 6 recordings)
   and the step adds a whole-file decode of a second E2E model to the pipeline. VibeVoice was "closed" as an
   INSERT/REASSIGN partner (R2-B / F19). This experiment does not contradict that: here it acts only as a low-weight
   independent voter, and the precision gain comes from independence, not quality, which is the F30 / R12-A lesson.

5. **R14-B: requiring Nemotron's agreement makes moves more accurate but removes useful ones.** The joint rule's moves
   are more often right (ORACLE clean-label accuracy 0.85–0.92 vs 0.74 for the adopted step; dominant-ref accuracy
   0.66–0.78 vs 0.60). But in scope (i) it vetoes 133–149 of the adopted step's 235 moves, 106 / 111 → 41–62 of them on
   20260909-6. Those vetoed moves were net-positive: for `J-nonovl-m0.05-s0.5`, whose moves are a strict subset of the
   baseline's, the vetoed moves are right 0.61 (clean) / 0.46 (dominant) of the time vs 0.20 / 0.18 for the label they
   replace. Removing them costs +0.41 to +1.36 pp per recording. Nemotron's activity on 20260909-6 (the session with by far the highest diarization error)
   is the wrong veto there: the step's value lies in moves that embeddings get right and Nemotron does not. m0 adds back
   32 moves and is the least bad (LOSO 32.85 / 32.79, every fold picks `J-nonovl-m0-s0.5`); it is still worse than the
   baseline on 4 of 6 recordings and equal on the other 2.
6. **Making overlapped segments movable hurts, even with accurate moves.** Scope (ii) adds 181–256 moves of overlapped
   segments. Their dominant-ref accuracy is high (e.g. 34 / 39 on 20260915-6_D1), but every recording gets worse:
   +0.43…+0.89 on 20260915-6, which the baseline leaves untouched, and +1.9…+2.4 on 20260909-6. This is F15 / F23 again:
   a mixed MOSS segment carries the other speaker's words, so moving the whole segment trades one speaker's errors for
   the other's. Adding the Nemotron condition does not change that mechanism.
7. **Full pipeline.** No R14-B config passed the stage-3 gate, so stages 4–5 were not re-run. The pre-registered CPU-exact
   shortcut (labels-only change when no S label and no TSE enrolment changes) was never needed, and no GPU question
   arose. The 9-config family including the baseline picks the baseline in every fold (32.44 / 32.33 = unchanged).


## R14-A — VibeVoice-ASR v2 as a 7th voter on S

Reproduction check: `V6-F2-w3` recomputed here differs from `moss-fefuse__v6-F2-w3` on 0 segments.

### Mapping and abstention (reference-free)

| recording | n_S | VV_speakers | VV_chars_on_mapped_spk | anchor_unmapped | no_same_spk_VV_segment | abstain_rate |
|---|---|---|---|---|---|---|
| 20260909-1_D1 | 162 | 5 | 0.993 | 0 | 26 | 0.160 |
| 20260909-1_R1 | 217 | 3 | 1.000 | 0 | 36 | 0.166 |
| 20260909-6_D1 | 290 | 2 | 1.000 | 0 | 192 | 0.662 |
| 20260909-6_R1 | 399 | 3 | 1.000 | 0 | 239 | 0.599 |
| 20260915-6_D1 | 93 | 5 | 0.995 | 0 | 17 | 0.183 |
| 20260915-6_R1 | 77 | 4 | 1.000 | 0 | 21 | 0.273 |
| pooled | 1238 | - | - | - | - | 0.429 |

### Dev (ORACLE target): segment CER on S vs own-speaker reference in [start, end] (%)

(a) VV-covered subset (all texts on the same segments):

| group | n_seg | ref_chars | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 136 | 2432 | 29.50 | 42.60 | 42.00 | 42.70 | 41.20 | 41.60 | 43.20 | 60.70 |
| 20260909-1_R1 | 181 | 2730 | 28.20 | 40.80 | 41.60 | 38.00 | 40.30 | 40.30 | 37.50 | 56.20 |
| 20260909-6_D1 | 98 | 1074 | 46.60 | 50.10 | 51.90 | 63.70 | 49.80 | 52.10 | 61.40 | 85.20 |
| 20260909-6_R1 | 160 | 1362 | 56.50 | 64.80 | 65.10 | 72.40 | 66.20 | 67.90 | 71.50 | 86.60 |
| 20260915-6_D1 | 76 | 1849 | 30.60 | 37.20 | 35.50 | 41.20 | 37.20 | 36.10 | 37.30 | 59.10 |
| 20260915-6_R1 | 56 | 1629 | 25.70 | 32.80 | 35.00 | 29.00 | 29.30 | 27.40 | 28.10 | 48.90 |
| all D1 | 310 | 5355 | 33.30 | 42.20 | 41.80 | 46.40 | 41.50 | 41.80 | 44.80 | 65.00 |
| all R1 | 397 | 5721 | 34.20 | 44.30 | 45.30 | 43.60 | 43.30 | 43.20 | 42.90 | 61.40 |
| pooled | 707 | 11076 | 33.80 | 43.30 | 43.60 | 45.00 | 42.50 | 42.50 | 43.80 | 63.10 |

(b) all of S, VV abstentions counted as empty text (so VV ≈ 100 % deletions there):

| group | n_seg | ref_chars | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 162 | 2589 | 31.50 | 47.00 | 46.60 | 46.30 | 45.00 | 45.20 | 46.90 | 63.10 |
| 20260909-1_R1 | 217 | 2962 | 29.90 | 46.30 | 45.90 | 41.60 | 43.80 | 43.30 | 40.80 | 59.70 |
| 20260909-6_D1 | 290 | 2177 | 66.20 | 72.30 | 74.50 | 85.30 | 74.00 | 74.30 | 81.60 | 92.70 |
| 20260909-6_R1 | 399 | 2166 | 90.80 | 111.00 | 109.00 | 116.10 | 111.90 | 112.10 | 112.70 | 91.60 |
| 20260915-6_D1 | 93 | 1954 | 32.00 | 40.50 | 37.60 | 43.10 | 40.60 | 39.00 | 39.40 | 61.30 |
| 20260915-6_R1 | 77 | 1741 | 29.00 | 39.40 | 39.10 | 33.10 | 36.60 | 31.40 | 32.90 | 52.20 |
| all D1 | 545 | 6720 | 42.90 | 53.30 | 53.00 | 58.00 | 53.20 | 52.80 | 56.00 | 72.10 |
| all R1 | 693 | 6869 | 48.90 | 65.00 | 64.10 | 62.90 | 63.40 | 62.00 | 61.50 | 67.80 |
| pooled | 1238 | 13589 | 45.90 | 59.20 | 58.60 | 60.50 | 58.40 | 57.50 | 58.70 | 70.00 |

Error overlap on the VV-covered subset, **J_same** (Jaccard of error sets, R13-A definition):

| a | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV |
|---|---|---|---|---|---|---|---|---|
| MOSS | 1.00 | 0.20 | 0.19 | 0.19 | 0.21 | 0.21 | 0.18 | 0.12 |
| FR_raw | 0.20 | 1.00 | 0.51 | 0.23 | 0.23 | 0.23 | 0.18 | 0.10 |
| FR_tse | 0.19 | 0.51 | 1.00 | 0.23 | 0.22 | 0.24 | 0.18 | 0.10 |
| FR_sep | 0.19 | 0.23 | 0.23 | 1.00 | 0.19 | 0.19 | 0.27 | 0.09 |
| QW_raw | 0.21 | 0.23 | 0.22 | 0.19 | 1.00 | 0.48 | 0.24 | 0.10 |
| QW_tse | 0.21 | 0.23 | 0.24 | 0.19 | 0.48 | 1.00 | 0.24 | 0.10 |
| QW_sep | 0.18 | 0.18 | 0.18 | 0.27 | 0.24 | 0.24 | 1.00 | 0.09 |
| VV | 0.12 | 0.10 | 0.10 | 0.09 | 0.10 | 0.10 | 0.09 | 1.00 |

Error overlap on the VV-covered subset, **J_pos** (Jaccard of error sets, R13-A definition):

| a | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV |
|---|---|---|---|---|---|---|---|---|
| MOSS | 1.00 | 0.44 | 0.43 | 0.42 | 0.47 | 0.47 | 0.42 | 0.35 |
| FR_raw | 0.44 | 1.00 | 0.77 | 0.53 | 0.54 | 0.53 | 0.48 | 0.36 |
| FR_tse | 0.43 | 0.77 | 1.00 | 0.53 | 0.52 | 0.56 | 0.49 | 0.36 |
| FR_sep | 0.42 | 0.53 | 0.53 | 1.00 | 0.51 | 0.51 | 0.64 | 0.36 |
| QW_raw | 0.47 | 0.54 | 0.52 | 0.51 | 1.00 | 0.78 | 0.58 | 0.38 |
| QW_tse | 0.47 | 0.53 | 0.56 | 0.51 | 0.78 | 1.00 | 0.59 | 0.37 |
| QW_sep | 0.42 | 0.48 | 0.49 | 0.64 | 0.58 | 0.59 | 1.00 | 0.38 |
| VV | 0.35 | 0.36 | 0.36 | 0.36 | 0.38 | 0.37 | 0.38 | 1.00 |

### Precision-by-support (ORACLE/dev; 7 voters, VV abstaining = not supporting)

precision = (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]; net < 0 = fewer errors.

| support | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | pooled changed | pooled net |
|---|---|---|---|---|---|---|---|---|---|
| == 1 | 0.14 | 0.13 | 0.21 | 0.21 | 0.23 | 0.29 | 0.19 | 6847 | 4188 |
| >= 1 | 0.26 | 0.25 | 0.34 | 0.31 | 0.31 | 0.38 | 0.30 | 13138 | 5261 |
| == 2 | 0.28 | 0.27 | 0.35 | 0.32 | 0.28 | 0.41 | 0.31 | 3651 | 1362 |
| >= 2 | 0.38 | 0.38 | 0.46 | 0.40 | 0.41 | 0.46 | 0.41 | 7077 | 1264 |
| == 3 | 0.35 | 0.35 | 0.51 | 0.45 | 0.37 | 0.42 | 0.41 | 1523 | 282 |
| >= 3 | 0.46 | 0.47 | 0.57 | 0.50 | 0.50 | 0.51 | 0.50 | 3515 | -13 |
| == 4 | 0.48 | 0.50 | 0.55 | 0.45 | 0.56 | 0.52 | 0.50 | 990 | -4 |
| >= 4 | 0.56 | 0.56 | 0.61 | 0.54 | 0.60 | 0.53 | 0.57 | 1995 | -274 |
| == 5 | 0.59 | 0.62 | 0.61 | 0.56 | 0.59 | 0.58 | 0.59 | 488 | -92 |
| >= 5 | 0.64 | 0.62 | 0.67 | 0.63 | 0.64 | 0.55 | 0.63 | 1005 | -264 |
| == 6 | 0.69 | 0.58 | 0.69 | 0.69 | 0.66 | 0.46 | 0.65 | 408 | -118 |
| >= 6 | 0.69 | 0.62 | 0.72 | 0.71 | 0.67 | 0.48 | 0.66 | 517 | -169 |
| == 7 | 0.68 | 0.73 | 1.00 | 0.94 | 0.71 | 0.60 | 0.75 | 109 | -55 |
| >= 7 | 0.68 | 0.73 | 1.00 | 0.94 | 0.71 | 0.60 | 0.75 | 109 | -55 |

Pooled, by edit type:

| support | sub prec | sub changed | del prec | del changed | ins prec | ins changed |
|---|---|---|---|---|---|---|
| == 1 | 0.14 | 2314 | 0.48 | 1844 | 0.06 | 3046 |
| == 2 | 0.29 | 1812 | 0.60 | 881 | 0.11 | 1051 |
| == 3 | 0.36 | 891 | 0.65 | 418 | 0.17 | 217 |
| == 4 | 0.48 | 572 | 0.68 | 278 | 0.22 | 140 |
| == 5 | 0.55 | 276 | 0.74 | 172 | 0.29 | 40 |
| == 6 | 0.64 | 223 | 0.71 | 149 | 0.40 | 36 |
| == 7 | 0.70 | 49 | 0.79 | 55 | 0.80 | 5 |

Top option split by support among the 6 old voters and whether VV gives it (pooled precision, changed chars):

| k6 (old voters) | VV does not support | VV supports |
|---|---|---|
| 0 |  | 0.222 (3402) |
| 1 | 0.177 (3635) | 0.485 (265) |
| 2 | 0.301 (3398) | 0.419 (252) |
| 3 | 0.406 (1272) | 0.579 (140) |
| 4 | 0.489 (850) | 0.664 (146) |
| 5 | 0.566 (342) | 0.725 (80) |
| 6 | 0.625 (328) | 0.752 (109) |

### Per-config precision (ORACLE/dev) and gate (pooled ≥ 0.55)

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | pooled changed | pooled net | sub prec | del prec | ins prec | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V6-F2-w3 | 0.59 | 0.58 | 0.62 | 0.59 | 0.65 | 0.52 | 0.60 | 1394 | -269 | 0.64 | 0.73 | 0.40 | check (adopted) |
| V7-F2-w3 | 0.61 | 0.63 | 0.63 | 0.59 | 0.68 | 0.55 | 0.62 | 1334 | -316 | 0.68 | 0.74 | 0.40 | PASS |
| V7-F2-w4 | 0.67 | 0.66 | 0.68 | 0.68 | 0.65 | 0.51 | 0.66 | 764 | -240 | 0.71 | 0.72 | 0.47 | PASS |
| V7b-F2-w3 | 0.62 | 0.64 | 0.63 | 0.60 | 0.66 | 0.58 | 0.62 | 1441 | -353 | 0.66 | 0.73 | 0.42 | PASS |
| V7b-F2-w4 | 0.69 | 0.71 | 0.67 | 0.69 | 0.67 | 0.61 | 0.68 | 745 | -269 | 0.70 | 0.77 | 0.52 | PASS |

### System scores (cpCER %, Δ vs adopted best per recording)

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ vs adopted | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-r14a__V7-F2-w3 | in-sample | 31.27 | 31.49 | 28.31 (-0.03) | 27.23 (-0.32) | 46.78 (-0.01) | 52.29 (-0.03) | 18.71 (-0.05) | 14.95 (-0.04) | -0.01 | - |
| moss-r14a__V7-F2-w4 | in-sample | 31.38 | 31.53 | 28.32 (-0.01) | 27.34 (-0.21) | 46.92 (+0.12) | 52.27 (-0.05) | 18.89 (+0.13) | 14.99 (+0.00) | 0.13 | - |
| moss-r14a__V7b-F2-w3 | in-sample | 31.32 | 31.50 | 28.36 (+0.03) | 27.15 (-0.40) | 46.81 (+0.01) | 52.25 (-0.07) | 18.79 (+0.03) | 15.11 (+0.12) | 0.12 | - |
| moss-r14a__V7b-F2-w4 | in-sample | 31.38 | 31.47 | 28.31 (-0.03) | 27.23 (-0.32) | 46.93 (+0.14) | 52.27 (-0.05) | 18.91 (+0.15) | 14.90 (-0.08) | 0.15 | - |
| moss-r14a__loso-F2 | LOSO-F2 | 31.29 | 31.54 | 28.31 (-0.03) | 27.23 (-0.32) | 46.78 (-0.01) | 52.29 (-0.03) | 18.79 (+0.03) | 15.11 (+0.12) | 0.12 | 20260909-1:V7-F2-w3 20260909-6:V7-F2-w3 20260915-6:V7b-F2-w3 |
| moss-fefuse__v6-F2-w3 | adopted | 31.30 | 31.62 | 28.34 (+0.00) | 27.55 (+0.00) | 46.79 (+0.00) | 52.32 (+0.00) | 18.76 (+0.00) | 14.99 (+0.00) | 0.00 | - |

**Rule**: family LOSO D1 31.29 / R1 31.54 vs 31.43 / 31.74, worst recording +0.12 pp → **PASS**.

## R14-B — joint attribution rule (embedding AND Nemotron)

Reproduction check passed: `diar_guided.centroid_step(L3, 0.05)` and this module's rule without (b) both equal the labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05` on all 6 recordings.

### Moves vs L3 (after M3, before the centroid step) and ORACLE move accuracy (dev)

acc_clean = moved segments with a clean reference label whose new label's dominant ref speaker equals it (old = same for the pre-move label); acc_dom = all moved segments, new label's dominant ref speaker == the segment's time-dominant ref speaker. vs base: moves added / removed relative to the adopted centroid step.

| config | moves | moves_nonovl | moves_ovl | vs_base_added | vs_base_removed | moves_clean | acc_clean | acc_clean_old | moves_dom | acc_dom | acc_dom_old |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 235 | 235 | 0 | 0 | 0 | 81 | 0.74 | 0.14 | 226 | 0.60 | 0.13 |
| J-nonovl-m0.05-s0.5 | 102 | 102 | 0 | 0 | 133 | 40 | 0.88 | 0.07 | 99 | 0.78 | 0.06 |
| J-nonovl-m0.05-s0.7 | 86 | 86 | 0 | 0 | 149 | 33 | 0.91 | 0.09 | 86 | 0.78 | 0.07 |
| J-nonovl-m0-s0.5 | 134 | 134 | 0 | 32 | 133 | 47 | 0.85 | 0.13 | 130 | 0.66 | 0.11 |
| J-nonovl-m0-s0.7 | 106 | 106 | 0 | 20 | 149 | 38 | 0.87 | 0.13 | 105 | 0.69 | 0.10 |
| J-all-m0.05-s0.5 | 325 | 105 | 220 | 223 | 133 | 78 | 0.90 | 0.09 | 321 | 0.70 | 0.15 |
| J-all-m0.05-s0.7 | 270 | 89 | 181 | 184 | 149 | 66 | 0.92 | 0.11 | 270 | 0.74 | 0.13 |
| J-all-m0-s0.5 | 393 | 137 | 256 | 291 | 133 | 91 | 0.89 | 0.12 | 388 | 0.67 | 0.16 |
| J-all-m0-s0.7 | 322 | 109 | 213 | 236 | 149 | 76 | 0.91 | 0.12 | 321 | 0.71 | 0.15 |

Moves per recording:

| config | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 |
|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 12 | 6 | 106 | 111 | 0 | 0 |
| J-nonovl-m0.05-s0.5 | 9 | 1 | 51 | 41 | 0 | 0 |
| J-nonovl-m0.05-s0.7 | 6 | 1 | 45 | 34 | 0 | 0 |
| J-nonovl-m0-s0.5 | 10 | 1 | 61 | 62 | 0 | 0 |
| J-nonovl-m0-s0.7 | 6 | 1 | 54 | 45 | 0 | 0 |
| J-all-m0.05-s0.5 | 26 | 23 | 107 | 112 | 39 | 18 |
| J-all-m0.05-s0.7 | 18 | 17 | 95 | 92 | 34 | 14 |
| J-all-m0-s0.5 | 28 | 23 | 125 | 156 | 42 | 19 |
| J-all-m0-s0.7 | 19 | 17 | 111 | 123 | 37 | 15 |

### Stage-3 cpCER (in-sample, %, Δ vs the adopted centroid step per recording)

| config | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | stage-3 gate |
|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 32.44 | 32.33 | 29.40 (+0.00) | 28.24 (+0.00) | 48.00 (+0.00) | 53.82 (+0.00) | 19.92 (+0.00) | 14.92 (+0.00) | baseline |
| J-nonovl-m0.05-s0.5 | 32.99 | 32.99 | 29.81 (+0.41) | 28.87 (+0.62) | 49.26 (+1.25) | 55.18 (+1.36) | 19.92 (+0.00) | 14.92 (+0.00) | fail |
| J-nonovl-m0.05-s0.7 | 33.16 | 33.15 | 30.08 (+0.68) | 28.87 (+0.62) | 49.50 (+1.50) | 55.66 (+1.84) | 19.92 (+0.00) | 14.92 (+0.00) | fail |
| J-nonovl-m0-s0.5 | 32.85 | 32.79 | 29.73 (+0.33) | 28.87 (+0.62) | 48.92 (+0.91) | 54.58 (+0.76) | 19.92 (+0.00) | 14.92 (+0.00) | fail |
| J-nonovl-m0-s0.7 | 33.10 | 32.95 | 30.08 (+0.68) | 28.87 (+0.62) | 49.31 (+1.31) | 55.06 (+1.24) | 19.92 (+0.00) | 14.92 (+0.00) | fail |
| J-all-m0.05-s0.5 | 33.63 | 33.51 | 30.02 (+0.62) | 29.25 (+1.01) | 50.16 (+2.15) | 55.79 (+1.97) | 20.72 (+0.80) | 15.48 (+0.56) | fail |
| J-all-m0.05-s0.7 | 33.76 | 33.58 | 30.25 (+0.85) | 29.20 (+0.96) | 50.40 (+2.40) | 56.19 (+2.37) | 20.63 (+0.72) | 15.35 (+0.43) | fail |
| J-all-m0-s0.5 | 33.55 | 33.41 | 29.97 (+0.57) | 29.25 (+1.01) | 49.88 (+1.88) | 55.47 (+1.65) | 20.80 (+0.89) | 15.52 (+0.60) | fail |
| J-all-m0-s0.7 | 33.75 | 33.45 | 30.27 (+0.88) | 29.20 (+0.96) | 50.25 (+2.25) | 55.75 (+1.93) | 20.72 (+0.80) | 15.39 (+0.48) | fail |

### Stage-3 LOSO (vs 32.44 / 32.33)

| family | n_configs | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | picks |
|---|---|---|---|---|---|---|---|---|---|---|
| J | 8 | 32.85 | 32.79 | 29.73 | 28.87 | 48.92 | 54.58 | 19.92 | 14.92 | 20260909-1:J-nonovl-m0-s0.5 20260909-6:J-nonovl-m0-s0.5 20260915-6:J-nonovl-m0-s0.5 |
| J+C | 9 | 32.44 | 32.33 | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 | 20260909-1:C-nonovl-m0.05 20260909-6:C-nonovl-m0.05 20260915-6:C-nonovl-m0.05 |

Stage-3 gate passed by: none → no full-pipeline run (pre-registered; no GPU question arises).

## Pre-registration (verbatim, written before any number)


Written 2026-12-12 14:55 JST, before any R14 number was computed (no VibeVoice-on-S statistic, no joint-rule move or
score existed). Known beforehand: all ledger numbers up to R13-A (R1-D2 VibeVoice whole-file 63.14 / 51.13; R2-B
VibeVoice closed as INSERT/REASSIGN partner; R12-A v6/v8 tables; R4-B/R6-A centroid and M1/M2 results).

**Adopted best** = `hyps/moss-fefuse__v6-F2-w3`: D1 31.30 / R1 31.62 in-sample, family LOSO 31.43 / 31.74; per recording
D1 28.34 / 46.79 / 18.76, R1 27.55 / 52.32 / 14.99. **Adoption rule (both parts)**: a family's LOSO composite ≤ 31.43 (D1)
and ≤ 31.74 (R1), and no recording worse than the adopted best (in-sample per recording) by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined; one parameter set shared by both devices; LOSO = hold out one
session (both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared` /
`reattr_sens.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (the library behind
`scripts/score_systems.py`); every final system is re-scored with `scripts/score_systems.py` into `scored/`.
References only in dev / ORACLE rows. No training. CPU only. Code `mtasr/ensemble/r14.py` (library reuse, nothing
modified: fe_fusion, fe_fusion2.err_sets, ovl_retx, asr_ens, diar_guided, reattr2, reattr_sens, ovl_tse, p2score).
No family is extended after results are seen.

## R14-A — VibeVoice-ASR v2 (`hyps/vibevoice_asr-v2`) as an independent 7th voter on S

Segment set S and MOSS base text exactly as R12-A: the 1,238 extracted segments of `ovl_retx.s_set` (base text =
`moss-asrens2__ovldom__B-dom80`; all segments outside S keep the adopted text, which equals B-dom80 there).
Voters V6 = FR × {raw, tse, sep} + QW × {raw, tse, sep} (R12-A caches, `fe_fusion.seg_voters("v6", …)`).

**VibeVoice voter (VV)**, per recording, reference-free, R6-C rule (`asr_ens.nemo_of` + `asr_ens.candidates`, unchanged):
- the anchor (B-dom80) speakers and the VibeVoice speakers are each Hungarian-mapped onto the Nemotron-3 speakers
  (`diar_guided` `Diar.seg_matrix` → `cooc` → `hungarian`, threshold 0.5); anchor segment i gets Nemotron speaker n_i
  (None if its label has no partner);
- candidate text for S segment i = VibeVoice segments mapped to n_i that overlap [start_i, end_i] by ≥ 50 % of their
  own duration (full text) or by ≥ 50 % of the anchor segment's duration (text clipped to the span by uniform char
  spreading), concatenated in time order;
- VV **abstains** if n_i is None or no VibeVoice segment qualifies. Abstention rate reported per recording with the
  reason (anchor unmapped / no qualifying same-speaker VibeVoice segment), plus the share of VibeVoice characters on a
  mapped speaker.
VV is Levenshtein star-aligned to the MOSS characters (`asr_ens.align`) like every other voter.

**Dev (ORACLE target; reported regardless of any gate)**
1. Segment CER on S = Σ Levenshtein(text, own-speaker reference in [start, end]) / Σ |ref| (`ovl_retx.oracle_targets(key,
   0.0)`, R10-A definition), for MOSS and the 6 voters and VV: (a) on the VV-covered subset (all texts on the same
   segments), (b) on all of S with VV's abstentions counted as empty text. Per recording, per device, pooled.
2. Error overlap on the VV-covered subset: `fe_fusion2.err_sets` (R13-A definition): J_same (Jaccard of identical wrong
   outputs at the same reference position) primary, J_pos secondary; pairwise matrix over MOSS + 6 voters + VV.
3. Precision-by-support (R12-A definition, (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]):
   top non-MOSS option per slot / gap and its unweighted support k among the 7 voters (VV abstaining = not supporting),
   == k and ≥ k, per recording and pooled, by edit type; plus the split by (support among the 6 old voters k6, VV
   supports yes / no).

**Configs (fixed, 4)**: F2 weighted char-ROVER `asr_ens.vote(MOSS, voters, w_anchor = w, k_min = 1, sub_only = False)`:
`V7-F2-w3`, `V7-F2-w4` (6 voters weight 1 + VV weight 1), `V7b-F2-w3`, `V7b-F2-w4` (VV weight 2). When VV abstains a
segment is voted by V6 alone with the same w. Reproduction check (not a config): `V6-F2-w3` must reproduce
`moss-fefuse__v6-F2-w3` exactly.
**Gate**: system scoring + LOSO only for configs whose pooled per-config precision (dev) ≥ 0.55. Family = the gated
configs among the 4 (order as listed); LOSO composite `hyps/moss-r14a__loso-F2`; in-sample hyps `hyps/moss-r14a__<cfg>`.
Adoption rule as above.

## R14-B — joint attribution rule (ERes2Net-aug centroid AND Nemotron dominant speaker)

Stage: reproduce round 4 `moss-diarg__nemotron3__beam2__M3-diar+c0.05` with `diar_guided` on the beam2 segments
(`set_segments("moss__beam2", {"beam2": "moss__beam2", …})`): L3 = `m3(key, "nemotron3", labels(moss__beam2), "diar",
post=None)` (after M3, before the centroid step); baseline = `centroid_step(key, L3, 0.05)` — must reproduce the
round-4 hyps' labels exactly (check reported).

**Joint rule** (one simultaneous pass from L3, replacing the centroid step): segment i moves from its label l to
speaker k ≠ l only if BOTH
- (a) embedding: centroids = the adopted ones (`reattr2.per_model_scores` on L3: ERes2Net-aug non-overlapped
  embeddings, raw L2, `reattribute.centroids` LONG_S rule); k = argmax cosine of i's embedding to the centroids and
  cos_k − cos_l > m (the adopted step's strict inequality), m ∈ {0, 0.05};
- (b) Nemotron: d = the Nemotron speaker with the most active time in i (`Diar.seg_matrix`, threshold 0.5), share =
  active time of d / segment duration ≥ s, s ∈ {0.5, 0.7}, and the M1 Hungarian map (Nemotron speakers ↔ L3 labels by
  co-occurrence time, `diar_guided.cooc` / `hungarian`) maps d to k.
Scope (i) **nonovl**: only segments with ≥ 0.6 s anchor-non-overlapped speech, embedding = the non-overlapped one (as the
adopted step). Scope (ii) **all**: every segment; embedding = the non-overlapped one where it exists (≥ 0.6 s), else
the whole-segment ERes2Net-aug embedding (`full` in the same reattr2 cache file; NaN → not movable).
Configs (8, order): `J-nonovl-m0.05-s0.5`, `J-nonovl-m0.05-s0.7`, `J-nonovl-m0-s0.5`, `J-nonovl-m0-s0.7`,
`J-all-m0.05-s0.5`, `J-all-m0.05-s0.7`, `J-all-m0-s0.5`, `J-all-m0-s0.7`. Baseline (adopted centroid-only step) =
`C-nonovl-m0.05`.

**Reported**: moves per recording vs L3 (split anchor-non-overlapped / overlapped) and vs the baseline (added / removed);
**ORACLE move accuracy (dev)**: (1) primary `reattr_sens.oracle_move_correct` on moved segments that have a clean
reference label (dominant ref speaker ≥ 50 % of the segment, others ≤ 20 %): correct if the new label's dominant ref
speaker equals it; also the same for the moved segment's old label (was it right before?); (2) secondary, all moved
segments: correct if the new label's dominant ref speaker equals the segment's time-dominant ref speaker.
Stage-3 cpCER (`p2score`, in-sample per recording and means) for the 8 configs and the baseline; **LOSO primary = the
8-config family** (`hyps/moss-r14b__loso-J`), compared to 32.44 / 32.33; secondary = 9 configs (baseline + 8).

**Stage-3 gate** (for the full pipeline): in-sample stage-3 mean ≤ 32.44 (D1) and ≤ 32.33 (R1) with at least one track
strictly lower (by ≥ 0.005), and no recording worse than the baseline by > 0.3 pp.
**Full pipeline for gated configs**: stages 4–5 (asr_ens r6b, asr_ens2 r7b, ovl_retx sets/caches, fe_fusion v6 F2-w3)
change text only, and their segment sets (clean flags, Nemotron dominance ≥ 0.8, S) and the FR/QW raw-crop texts depend
on segment times only, which the joint rule does not change. The label-dependent inputs are the WeSep/MossFormer2
crops of S (target speaker = own label, enrolment = `ovl_tse.enrol_segments` on the labels). Hence for a gated config:
if (1) no S segment changes its label and (2) `enrol_segments` with the new labels equals the adopted one on every
recording, the full pipeline output is exactly the adopted texts with the new labels (CPU, written as
`hyps/moss-r14b__full-<cfg>`); otherwise re-extraction (GPU) would be needed → stop, report stage-3 only for that config
(no approximation is scored as a full-pipeline result). Full-pipeline family = the gated configs that are
computable; LOSO composite `hyps/moss-r14b__full-loso`; adoption rule as above (vs 31.43 / 31.74 and per recording vs
the adopted best).


