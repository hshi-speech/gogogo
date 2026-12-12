# Pipeline-stage factorial on cached inputs (decode × count × centroid × relabel × hygiene)

Code: `mtasr/ensemble/pipeline_factorial.py` (`cells greedy|beam2`, `analyze`, `tables`); it imports and composes the library
stage functions without modifying them: `reattr2.split_labels` / `step_centroid_fused` / `seg_E`, `reattr3.centroid_step`
(all-segment control) / `centroid_step_noselfovl` / `self_overlap_s`, `diar_guided.set_segments` / `m3` / `m1`,
`reattr2_anchor.configure` (via `set_segments`), LOSO `reattr_sens.loso_shared`, scoring `p2score.score` (the module behind
`scripts/score_systems.py`; content-hash cached). Pre-registration (design, families, adoption rule, gate) written before any
cell was scored: `PREREGISTRATION.md` (one erratum, before the run: a mis-cited reference value for a consistency check).
Logs: `logs/phase2/pipeline_factorial.log` (+ per-decode `pipeline_factorial_{greedy,beam2}.log`). CPU only, ≈ 1 min per decode
(no GPU, no new embeddings — every cell's embeddings were cached). Files: `cells.csv` (all 280 cells, per recording, speaker
counts, self-overlap s, moves, M3 actions, dedupe columns), `main_effects.csv`, `paired_effects.csv`, `interactions.csv`,
`margin_optimum.csv`, `loso.csv`, `loso_fold_top5.csv`, `adoption.json`, `robust/` (full metrics via `scripts/score_systems.py`),
`tables.md` (= the tables below).

Rules: no training; D1 and R1 processed independently, one parameter set shared by both tracks; no references in decision
code (only in scoring); every number is **in-sample** unless marked **LOSO** (held-out session = both devices, chosen on the
other two sessions by mean D1+R1 cpCER of 4 recordings, ties → grid order). No option was added after results.

## Design
| stage | options |
|---|---|
| decode | `greedy` = `moss_transcribe_diarize`, `beam2` = `moss__beam2` |
| count | `none`; `vsplit` = reattr2 vestigial split (ERes2NetV2); `M3` = diar_guided M3 split/merge (mode diar, Nemotron-3 offline thr 0.5, no post step); `M3t0.4` = thr 0.4; `M3stream` = Nemotron-3 streaming |
| centroid | `none`; `A-m{0,0.025,0.05,0.075,0.1}` = ERes2Net-aug raw cosine on non-overlapped segments; `V2-m0.05` = ERes2NetV2; control `A-m0.05-all` = ERes2Net-aug m0.05 on all segments (reattr3 allseg, overlapped margin 0.05) |
| relabel (after centroid) | `none`; `M1` = M1-nonovl-s0.5-d0.1-new30s, Nemotron-3 offline thr 0.5 for every cell |
| hygiene | `none`; `nso0.2` = reattr3 no-self-overlap constraint on the centroid moves, tol 0.2 s |

280 cells = 2 × 5 × (2 + 6·2·2 + 2). **Skipped as meaningless (40 combinations):** hygiene with centroid `none` (no centroid
moves to constrain; 20) and hygiene on the all-segment control (the reattr3 constraint is defined for the non-overlapped move
set; the control is one cell per context; 20). The relabel source is fixed (offline Nemotron) even when the count step uses
thr 0.4 / streaming. Dedupe: 19 cells have labels identical to an existing hyps system on all 6 recordings (listed in T7 and
`cells.csv:existing_exact`; their scores are the cached ones, no new dir written); 261 cells are new →
`hyps/moss-pf__<decode>__<count>__<centroid>__<relabel>__<hygiene>/`. 59 cells were fully score-cache hits (identical labels to
something scored before, e.g. reattr2 grid configs never written as hyps).

## Reproduction gate — PASSED
greedy+vsplit+A-m0.05 = **34.19 / 36.46**, beam2 same = **34.09 / 35.84**, beam2+M3+A-m0.05 = **32.44 / 32.33** (exact). All 7
consistency checks reproduce exactly too (R4-F M3>M1 32.90 / 30.95, R3-C 34.31 / 36.44, R3-A all-segment ovl-m0.05 34.99 / 37.83,
R4-B greedy M3 32.81 / 32.95, streaming M3 32.13 / 32.36, both raw decodes). Tables T1.

## 1. Main effects (in-sample; T2 means over the balanced cores, T3 matched pairs)
| stage | effect (D1 / R1, pp, mean of matched pairs) | consistency |
|---|---|---|
| decode greedy → beam2 | **−0.32 / −0.36** | better in 129/140 (D1), 140/140 (R1) pairs; R1 gain is mostly 20260909-6_R1 (−1.15) |
| count none → vsplit | −1.38 / +0.04 | all D1 gain is 20260909-6_D1 (−4.1); R1 untouched/slightly worse |
| count none → M3 (offline) | **−2.31 / −1.74** | 56/56 pairs better on both tracks; = three decisions: 20260909-6_D1 split (−6.9), 20260909-1_R1 split (−2.2), 20260915-6_R1 merge (−3.0) |
| count vsplit → M3 | −0.93 / −1.78 | 54/56 (D1), 56/56 (R1) |
| count M3 → M3t0.4 / M3stream | −0.08 / +0.02 ; −0.03 / +0.01 | ties: same count decisions, only which segments form the new speaker differ |
| centroid none → A-m0.05 (hyg none) | **−1.33 / −1.06** | 20/20 pairs both tracks; gain on 20260909-1_D1 and 20260909-6 only |
| centroid margin m0 … m0.1 (vs none) | −1.40 / −1.37 / −1.33 / −1.27 / −1.09 (D1); −1.01 / −0.99 / −1.06 / −0.91 / −0.68 (R1) | flat for m ≤ 0.075, m0.1 clearly worse |
| centroid A-m0.05 → V2-m0.05 | +0.20 / +0.04 | ERes2Net-aug ≥ ERes2NetV2 in 38/40 pairs on D1 |
| centroid A-m0.05 → A-m0.05-all (control) | **+1.06 / +1.55** | worse in 20/20 pairs on both tracks (confirms R3-A) |
| relabel none → M1 | −0.72 / **−3.12** | R1: 140/140 better; D1: 65 better / 75 worse — strongly context-dependent (below) |
| hygiene none → nso0.2 | +0.14 / +0.04 | worse more often than better (66 vs 30 on D1); all of it 20260909-6 |

**Interactions (T4).** The one that matters is **count × relabel** (RMS 0.62 / 0.81 pp, an order of magnitude above every
interaction except centroid × relabel 0.38 / 0.22): M1 is a large gain without a Nemotron count step (D1 −2.9 / R1 −5.0 with
count none; −0.9 / −5.1 with vsplit) because M1's new-speaker rule and Hungarian relabel do part of M3's job, but after M3
it **hurts D1 (+0.28 to +0.35)** and helps R1 by −1.7, all from one recording (20260909-6_R1 53.82 → ≈ 49.2). M1 also makes the
centroid step nearly redundant (centroid none → A-m0.05: −2.52 / −1.74 without M1, only −0.15 / −0.39 when M1 follows; core2 means). **Does the margin optimum
move once M3 replaces vsplit? Yes, but the curve is flat:** with vsplit the best margin is m0 (beam2: m0 34.69 vs m0.05 34.97
mean, monotone in m — the R2-F/beam2.md finding), with M3 the best is m0.05 but m0–m0.075 lie within 0.08 pp (beam2+M3: 32.43 /
32.42 / 32.38 / 32.46, m0.1 32.77). count × centroid RMS is only 0.12 / 0.03 pp. decode interacts with nothing (≤ 0.07 pp): beam2
is an additive −0.3 pp. Hygiene interacts with nothing either (≤ 0.08).

## 2. Honest estimate (LOSO) and selection bias (T6)
| family (pre-specified) | n | in-sample best | IS D1 / R1 | **LOSO D1 / R1** | per-fold choice (S1 / S6 / S15 held out) |
|---|---|---|---|---|---|
| **FACTORIAL (all 280)** | 280 | `beam2__M3stream__A-m0__M1__none` | 32.83 / 30.96 | **32.58 / 32.53** | `beam2__M3t0.4__A-m0.05__M1__nso0.2` / `beam2__M3__A-m0.05__none__none` (= adopted) / `beam2__M3stream__A-m0__M1__none` |
| F-beam2-all | 140 | same | 32.83 / 30.96 | 32.58 / 32.53 | same as factorial |
| F-greedy-all | 140 | `greedy__M3stream__A-m0__M1__nso0.2` | 33.15 / 31.16 | 32.99 / 33.11 | … / `greedy__M3__A-m0.05__none__none` / … |
| F-margin (beam2+M3+A-m*) | 5 | adopted (m0.05) | 32.44 / 32.33 | **32.44 / 32.33** | m0.05 in all folds |
| F-count (beam2+*+A-m0.05) | 5 | M3stream | 32.13 / 32.36 | 32.44 / 32.37 | M3t0.4 / M3 / M3stream |
| F-decode×count (+A-m0.05) | 10 | beam2+M3stream | 32.13 / 32.36 | 32.44 / 32.37 | same as F-count |
| F-embedder (beam2+M3, none/A/V2/A-all) | 4 | adopted | 32.44 / 32.33 | **32.44 / 32.33** | A-m0.05 in all folds |
| F-relabel (beam2+M3+A-m0.05 ± M1) | 2 | +M1 | 32.90 / 30.95 | 32.58 / 32.48 | M1 / none / M1 (= R4-F) |
| F-hygiene (± nso0.2) | 2 | adopted | 32.44 / 32.33 | **32.44 / 32.33** | none in all folds |

* **Factorial-LOSO estimate: 32.58 / 32.53** (joint 32.56) vs the adopted best's 32.44 / 32.33 (joint 32.38): **+0.14 / +0.20 worse.**
  Out-of-fold per recording: 29.78 / 48.00 / 19.96 (D1), 28.85 / 53.82 / 14.92 (R1) vs adopted 29.40 / 48.00 / 19.92, 28.24 / 53.82 / 14.92.
* **Selection bias of the factorial:** the in-sample best cell has joint mean 31.89; its LOSO is 32.56 → **optimism 0.66 pp**
  (D1 −0.25, R1 +1.57). The whole R1 "gain" of the top cells (≈ −1.4 vs adopted) is 20260909-6_R1 (53.82 → 49.2 via M1), and
  the fold that holds out session 20260909-6 picks the adopted cell (its training sessions prefer no M1 because, after M3, M1 costs
  20260909-1 on both tracks: 29.40 → 29.78 D1, 28.24 → 28.71 R1), so the gain is never realised out of fold — exactly the R4-F pattern, now confirmed over 280 cells.
* The top of the in-sample ranking is a plateau: the best 12 cells span 31.89–31.94 joint mean, all `beam2 + M3* + A-m≤0.05 + M1`;
  hygiene and margin choices inside it are noise (≤ 0.05 pp).
* Small families whose members are all ≤ 0.1 pp apart on the training sessions (margin, embedder, hygiene) pick the adopted
  cell in every fold (LOSO = 32.44 / 32.33). The count family's in-sample winner (M3stream 32.13 / 32.36, R4-F) does not
  survive LOSO (32.44 / 32.37).

## 3. Pre-registered adoption rule and verdict
Rule (written before running): C* = in-sample best cell replaces the adopted best only if the whole-factorial LOSO estimate is
≤ 32.44 (D1) and ≤ 32.33 (R1), and no recording is worse than the adopted best by > 0.3 pp (LOSO composite and C* in-sample).

C* = `beam2__M3stream__A-m0__M1__none` (`hyps/moss-pf__beam2__M3stream__A-m0__M1__none`), 32.83 / 30.96 in-sample.
(a) LOSO 32.58 / 32.53 > 32.44 / 32.33 → **fails on both tracks**. (b) worst recording vs adopted: LOSO composite +0.61
(20260909-1_R1), C* in-sample +0.82 (20260909-6_D1) → **fails**. **Verdict: NOT ADOPTED; the adopted best
`moss-diarg__nemotron3__beam2__M3-diar+c0.05` (32.44 / 32.33) stays.**

## 4. Robustness: adopted best vs the top-3 cells (full metrics, `scripts/score_systems.py --out results/phase2/pipeline_factorial/robust`)
| track | session | system | cpCER | sub | ins | del | DER | #spk hyp / ref |
|---|---|---|---|---|---|---|---|---|
| D1 | 20260909-1 | **adopted** `M3-diar+c0.05` | 29.40 | 15.73 | 5.05 | 8.62 | 10.56 | 4 / 4 |
| D1 | 20260909-1 | `beam2__M3stream__A-m0__M1__none` | 29.70 | 15.77 | 5.18 | 8.75 | 10.76 | 4 / 4 |
| D1 | 20260909-1 | `beam2__M3t0.4__A-m0.05__M1__none` | 29.78 | 15.80 | 5.21 | 8.78 | 10.76 | 4 / 4 |
| D1 | 20260909-1 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 29.78 | 15.80 | 5.21 | 8.78 | 10.76 | 4 / 4 |
| D1 | 20260909-6 | **adopted** `M3-diar+c0.05` | 48.00 | 20.65 | 9.71 | 17.65 | 40.80 | 4 / 4 |
| D1 | 20260909-6 | `beam2__M3stream__A-m0__M1__none` | 48.82 | 19.37 | 10.76 | 18.70 | 40.70 | 4 / 4 |
| D1 | 20260909-6 | `beam2__M3t0.4__A-m0.05__M1__none` | 48.69 | 20.32 | 10.21 | 18.15 | 40.80 | 4 / 4 |
| D1 | 20260909-6 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 48.69 | 20.32 | 10.21 | 18.15 | 40.80 | 4 / 4 |
| D1 | 20260915-6 | **adopted** `M3-diar+c0.05` | 19.92 | 8.03 | 1.95 | 9.94 | 18.32 | 4 / 5 |
| D1 | 20260915-6 | `beam2__M3stream__A-m0__M1__none` | 19.96 | 7.97 | 2.00 | 9.99 | 18.41 | 4 / 5 |
| D1 | 20260915-6 | `beam2__M3t0.4__A-m0.05__M1__none` | 19.96 | 7.97 | 2.00 | 9.99 | 18.41 | 4 / 5 |
| D1 | 20260915-6 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 19.96 | 7.97 | 2.00 | 9.99 | 18.41 | 4 / 5 |
| D1 | MEAN | **adopted** `M3-diar+c0.05` | 32.44 | 14.80 | 5.57 | 12.07 | 23.23 | 4 / 4.33333 |
| D1 | MEAN | `beam2__M3stream__A-m0__M1__none` | 32.83 | 14.37 | 5.98 | 12.48 | 23.29 | 4 / 4.33333 |
| D1 | MEAN | `beam2__M3t0.4__A-m0.05__M1__none` | 32.81 | 14.70 | 5.81 | 12.31 | 23.32 | 4 / 4.33333 |
| D1 | MEAN | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 32.81 | 14.70 | 5.81 | 12.31 | 23.32 | 4 / 4.33333 |
| R1 | 20260909-1 | **adopted** `M3-diar+c0.05` | 28.24 | 14.79 | 4.67 | 8.78 | 10.32 | 4 / 4 |
| R1 | 20260909-1 | `beam2__M3stream__A-m0__M1__none` | 28.69 | 15.00 | 4.79 | 8.90 | 10.50 | 4 / 4 |
| R1 | 20260909-1 | `beam2__M3t0.4__A-m0.05__M1__none` | 28.85 | 14.92 | 4.91 | 9.02 | 10.63 | 4 / 4 |
| R1 | 20260909-1 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 28.85 | 14.92 | 4.91 | 9.02 | 10.63 | 4 / 4 |
| R1 | 20260909-6 | **adopted** `M3-diar+c0.05` | 53.82 | 28.23 | 7.95 | 17.64 | 47.88 | 4 / 4 |
| R1 | 20260909-6 | `beam2__M3stream__A-m0__M1__none` | 49.26 | 18.36 | 10.61 | 20.29 | 42.14 | 4 / 4 |
| R1 | 20260909-6 | `beam2__M3t0.4__A-m0.05__M1__none` | 49.23 | 18.41 | 10.57 | 20.25 | 42.38 | 4 / 4 |
| R1 | 20260909-6 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 49.20 | 18.52 | 10.50 | 20.18 | 42.44 | 4 / 4 |
| R1 | 20260915-6 | **adopted** `M3-diar+c0.05` | 14.92 | 5.18 | 2.09 | 7.64 | 18.66 | 4 / 5 |
| R1 | 20260915-6 | `beam2__M3stream__A-m0__M1__none` | 14.92 | 5.18 | 2.09 | 7.64 | 18.66 | 4 / 5 |
| R1 | 20260915-6 | `beam2__M3t0.4__A-m0.05__M1__none` | 14.92 | 5.18 | 2.09 | 7.64 | 18.66 | 4 / 5 |
| R1 | 20260915-6 | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 14.92 | 5.18 | 2.09 | 7.64 | 18.66 | 4 / 5 |
| R1 | MEAN | **adopted** `M3-diar+c0.05` | 32.33 | 16.07 | 4.91 | 11.35 | 25.62 | 4 / 4.33333 |
| R1 | MEAN | `beam2__M3stream__A-m0__M1__none` | 30.96 | 12.85 | 5.83 | 12.28 | 23.76 | 4 / 4.33333 |
| R1 | MEAN | `beam2__M3t0.4__A-m0.05__M1__none` | 31.00 | 12.84 | 5.86 | 12.30 | 23.89 | 4 / 4.33333 |
| R1 | MEAN | `beam2__M3t0.4__A-m0.05__M1__nso0.2` | 30.99 | 12.88 | 5.84 | 12.28 | 23.91 | 4 / 4.33333 |

(sub / ins / del in % of reference characters; in-sample.) The top-3 cells differ from the adopted best almost only on
20260909-6_R1 (−4.6 pp: substitutions 28.2 → 18.4 %, DER 47.9 → 42.1, i.e. M1 puts text under the right speaker there; deletions and
insertions each rise by ≈ 2.6 pp) and are worse on every other recording by 0.0–0.8 pp (20260909-6_D1 +0.7–0.8,
20260909-1 +0.3–0.6 on both tracks). Speaker counts are identical to the adopted best on all 6 recordings (4 everywhere; the
< 1 % 5th speaker of 20260915-6 is missed by all four). Cells 2 and 3 differ only by the hygiene constraint (one recording,
0.03 pp).

## 5. Caveats
1. Three sessions. Every count-step gain is one decision per recording, and the M1 gain is one recording; LOSO with 3 folds is
   itself noisy (each fold's choice is decided by 4 recordings). The factorial-LOSO figure is the honest number for "pick the best
   of these 280 on our data"; the adopted best's own 32.44 / 32.33 is LOSO only within its 4-config R4-B family and was itself
   reached through earlier rounds of selection on the same sessions, so it is not a clean out-of-sample number
   either. The verdict does not depend on this: C* also fails part (b) in-sample.
2. Nemotron counts 4 speakers on every recording here; M3's gain coincides with a "4 speakers" prior (diar_guided caveat 1).
3. The all-segment control uses overlapped margin 0.05 (as specified); R3-A's best all-segment variant used 0.2 (34.54 / 36.95),
   also worse than non-overlapped only.
4. Hygiene matters only if the official scorer penalises same-speaker self-overlap; cpCER does not (R3-C).

# Tables

## T1. Reproduction gate

| cell | ledger D1 | ledger R1 | factorial D1 | factorial R1 | ok |
|---|---|---|---|---|---|
| greedy__vsplit__A-m0.05__none__none | 34.19 | 36.46 | 34.19 | 36.46 | True |
| beam2__vsplit__A-m0.05__none__none | 34.09 | 35.84 | 34.09 | 35.84 | True |
| beam2__M3__A-m0.05__none__none | 32.44 | 32.33 | 32.44 | 32.33 | True |

Consistency checks (not gating):

| cell | ref | ledger D1 | ledger R1 | factorial D1 | factorial R1 |
|---|---|---|---|---|---|
| beam2__M3__A-m0.05__M1__none | R4-F M3>M1 | 32.90 | 30.95 | 32.90 | 30.95 |
| greedy__vsplit__A-m0.05__none__nso0.2 | R3-C noselfovl0.2 | 34.31 | 36.44 | 34.31 | 36.44 |
| greedy__vsplit__A-m0.05-all__none__none | R3-A retest_grid split+A-m0.05-allseg(ovl m0.05) | 34.99 | 37.83 | 34.99 | 37.83 |
| greedy__M3__A-m0.05__none__none | R4-B greedy M3+c0.05 | 32.81 | 32.95 | 32.81 | 32.95 |
| beam2__M3stream__A-m0.05__none__none | R4-F streaming M3 | 32.13 | 32.36 | 32.13 | 32.36 |
| beam2__none__none__none__none | moss__beam2 | 38.44 | 37.56 | 38.44 | 37.56 |
| greedy__none__none__none__none | MOSS greedy | 38.72 | 37.83 | 38.72 | 37.83 |

## T2. Main effects (mean over the other stages)

core1 = 240 fully crossed cells (centroid in {A-m0..0.1, V2-m0.05}, both hygiene levels) for decode / count / relabel / hygiene; core2 = 160 fully crossed cells (hygiene none, all 8 centroid levels) for centroid.

| stage | option | n_cells | mean D1 | mean R1 | Δ D1 vs first | Δ R1 vs first |
|---|---|---|---|---|---|---|
| decode | greedy | 120 | 33.74 | 32.92 | 0.00 | 0.00 |
| decode | beam2 | 120 | 33.42 | 32.57 | -0.32 | -0.34 |
| count | none | 48 | 35.28 | 33.79 | 0.00 | 0.00 |
| count | vsplit | 48 | 33.91 | 33.83 | -1.37 | 0.04 |
| count | M3 | 48 | 32.94 | 32.03 | -2.34 | -1.76 |
| count | M3t0.4 | 48 | 32.87 | 32.05 | -2.41 | -1.73 |
| count | M3stream | 48 | 32.92 | 32.04 | -2.35 | -1.75 |
| relabel | none | 120 | 33.87 | 34.27 | 0.00 | 0.00 |
| relabel | M1 | 120 | 33.29 | 31.22 | -0.58 | -3.05 |
| hygiene | none | 120 | 33.51 | 32.73 | 0.00 | 0.00 |
| hygiene | nso0.2 | 120 | 33.65 | 32.77 | 0.14 | 0.04 |
| centroid | none | 20 | 34.77 | 33.67 | 0.00 | 0.00 |
| centroid | A-m0 | 20 | 33.37 | 32.65 | -1.40 | -1.01 |
| centroid | A-m0.025 | 20 | 33.40 | 32.67 | -1.37 | -0.99 |
| centroid | A-m0.05 | 20 | 33.43 | 32.60 | -1.33 | -1.06 |
| centroid | A-m0.075 | 20 | 33.50 | 32.76 | -1.27 | -0.91 |
| centroid | A-m0.1 | 20 | 33.68 | 32.99 | -1.09 | -0.68 |
| centroid | V2-m0.05 | 20 | 33.68 | 32.67 | -1.08 | -1.00 |
| centroid | A-m0.05-all | 20 | 34.50 | 34.15 | -0.27 | 0.49 |

## T3. Paired effects (matched cells differing only in one stage; Δ = b − a, pp; per-recording mean Δ)

| stage | a→b | n_pairs | mean ΔD1 | #better D1 | #worse D1 | mean ΔR1 | #better R1 | #worse R1 | Δ20260909-1_D1 | Δ20260909-1_R1 | Δ20260909-6_D1 | Δ20260909-6_R1 | Δ20260915-6_D1 | Δ20260915-6_R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode | greedy→beam2 | 140 | -0.32 | 129 | 11 | -0.36 | 140 | 0 | -0.39 | 0.13 | -0.15 | -1.15 | -0.41 | -0.05 |
| relabel | none→M1 | 140 | -0.72 | 65 | 75 | -3.12 | 140 | 0 | 0.25 | -1.33 | -2.53 | -5.68 | 0.11 | -2.35 |
| hygiene | none→nso0.2 | 120 | 0.14 | 30 | 66 | 0.04 | 50 | 70 | 0.00 | -0.02 | 0.43 | 0.14 | 0.00 | 0.00 |
| count | none→vsplit | 56 | -1.38 | 56 | 0 | 0.04 | 0 | 32 | 0.00 | 0.12 | -4.13 | 0.00 | 0.00 | 0.00 |
| count | none→M3 | 56 | -2.31 | 56 | 0 | -1.74 | 56 | 0 | 0.00 | -2.19 | -6.93 | 0.00 | 0.00 | -3.03 |
| count | none→M3t0.4 | 56 | -2.39 | 56 | 0 | -1.72 | 56 | 0 | 0.00 | -2.12 | -7.16 | 0.00 | 0.00 | -3.03 |
| count | none→M3stream | 56 | -2.34 | 56 | 0 | -1.73 | 56 | 0 | 0.00 | -2.17 | -7.01 | 0.00 | 0.00 | -3.03 |
| count | vsplit→M3 | 56 | -0.93 | 54 | 2 | -1.78 | 56 | 0 | 0.00 | -2.31 | -2.80 | 0.00 | 0.00 | -3.03 |
| count | M3→M3t0.4 | 56 | -0.08 | 49 | 6 | 0.02 | 0 | 28 | 0.00 | 0.07 | -0.23 | 0.00 | 0.00 | 0.00 |
| count | M3→M3stream | 56 | -0.03 | 38 | 16 | 0.01 | 8 | 30 | 0.00 | 0.02 | -0.08 | 0.00 | 0.00 | 0.00 |
| centroid | none→A-m0 | 20 | -1.40 | 20 | 0 | -1.01 | 20 | 0 | -1.03 | -0.13 | -3.19 | -2.94 | 0.03 | 0.03 |
| centroid | none→A-m0.025 | 20 | -1.37 | 19 | 1 | -0.99 | 20 | 0 | -0.96 | -0.15 | -3.16 | -2.83 | 0.00 | 0.00 |
| centroid | none→A-m0.05 | 20 | -1.33 | 20 | 0 | -1.06 | 20 | 0 | -0.96 | -0.22 | -3.04 | -2.97 | 0.00 | 0.00 |
| centroid | none→A-m0.075 | 20 | -1.27 | 20 | 0 | -0.91 | 20 | 0 | -0.96 | -0.22 | -2.84 | -2.50 | 0.00 | 0.00 |
| centroid | none→A-m0.1 | 20 | -1.09 | 20 | 0 | -0.68 | 20 | 0 | -0.96 | -0.19 | -2.31 | -1.84 | 0.00 | 0.00 |
| centroid | none→V2-m0.05 | 20 | -1.08 | 17 | 3 | -1.00 | 20 | 0 | -0.96 | -0.18 | -2.29 | -2.82 | 0.00 | 0.00 |
| centroid | none→A-m0.05-all | 20 | -0.27 | 10 | 10 | 0.49 | 7 | 13 | -0.06 | 0.81 | -2.54 | -1.62 | 1.78 | 2.27 |
| centroid | A-m0.05→V2-m0.05 | 40 | 0.20 | 1 | 38 | 0.04 | 15 | 25 | -0.01 | 0.04 | 0.61 | 0.09 | 0.00 | 0.00 |
| centroid | A-m0.05→A-m0.05-all | 20 | 1.06 | 0 | 20 | 1.55 | 0 | 20 | 0.90 | 1.03 | 0.50 | 1.34 | 1.78 | 2.27 |

## T4. Two-way interaction strength (RMS of the two-way cell means after removing both main effects, pp)

| interaction | design | RMS D1 | RMS R1 | RMS mean |
|---|---|---|---|---|
| count × relabel | core2 | 0.62 | 0.81 | 0.72 |
| centroid × relabel | core2 | 0.38 | 0.22 | 0.30 |
| count × centroid | core2 | 0.12 | 0.03 | 0.07 |
| relabel × hygiene | core1 | 0.08 | 0.04 | 0.06 |
| decode × centroid | core2 | 0.03 | 0.07 | 0.05 |
| decode × relabel | core2 | 0.02 | 0.05 | 0.04 |
| decode × count | core2 | 0.04 | 0.01 | 0.02 |
| centroid × hygiene | core1 | 0.02 | 0.02 | 0.02 |
| decode × hygiene | core1 | 0.01 | 0.03 | 0.02 |
| count × hygiene | core1 | 0.01 | 0.00 | 0.01 |

### count × relabel, D1 (mean cpCER)

| count | M1 | none |
|---|---|---|
| M3 | 33.28 | 33.11 |
| M3stream | 33.22 | 33.07 |
| M3t0.4 | 33.20 | 32.97 |
| none | 33.96 | 36.95 |
| vsplit | 33.51 | 34.64 |

### count × relabel, R1 (mean cpCER)

| count | M1 | none |
|---|---|---|
| M3 | 31.42 | 33.22 |
| M3stream | 31.42 | 33.22 |
| M3t0.4 | 31.44 | 33.24 |
| none | 31.52 | 36.57 |
| vsplit | 31.52 | 36.64 |

### centroid × relabel, D1 (mean cpCER)

| centroid | M1 | none |
|---|---|---|
| A-m0 | 33.28 | 33.47 |
| A-m0.025 | 33.30 | 33.49 |
| A-m0.05 | 33.27 | 33.59 |
| A-m0.05-all | 34.23 | 34.76 |
| A-m0.075 | 33.27 | 33.73 |
| A-m0.1 | 33.31 | 34.05 |
| V2-m0.05 | 33.38 | 33.99 |
| none | 33.42 | 36.11 |

### centroid × relabel, R1 (mean cpCER)

| centroid | M1 | none |
|---|---|---|
| A-m0 | 31.19 | 34.11 |
| A-m0.025 | 31.24 | 34.11 |
| A-m0.05 | 31.17 | 34.04 |
| A-m0.05-all | 32.72 | 35.58 |
| A-m0.075 | 31.30 | 34.21 |
| A-m0.1 | 31.36 | 34.62 |
| V2-m0.05 | 31.17 | 34.17 |
| none | 31.56 | 35.78 |

### count × centroid, D1 (mean cpCER)

| count | A-m0 | A-m0.025 | A-m0.05 | A-m0.05-all | A-m0.075 | A-m0.1 | V2-m0.05 | none |
|---|---|---|---|---|---|---|---|---|
| M3 | 32.84 | 32.83 | 32.86 | 34.06 | 32.82 | 32.96 | 33.00 | 34.16 |
| M3stream | 32.72 | 32.77 | 32.73 | 33.84 | 32.81 | 33.06 | 33.08 | 34.17 |
| M3t0.4 | 32.73 | 32.72 | 32.68 | 33.89 | 32.71 | 32.92 | 32.94 | 34.07 |
| none | 35.19 | 35.13 | 35.12 | 36.26 | 35.15 | 35.31 | 35.28 | 36.21 |
| vsplit | 33.38 | 33.54 | 33.77 | 34.43 | 34.02 | 34.14 | 34.13 | 35.23 |

### count × centroid, R1 (mean cpCER)

| count | A-m0 | A-m0.025 | A-m0.05 | A-m0.05-all | A-m0.075 | A-m0.1 | V2-m0.05 | none |
|---|---|---|---|---|---|---|---|---|
| M3 | 31.94 | 31.96 | 31.88 | 33.50 | 32.04 | 32.28 | 31.95 | 33.00 |
| M3stream | 31.94 | 31.96 | 31.90 | 33.52 | 32.06 | 32.27 | 31.96 | 32.98 |
| M3t0.4 | 31.96 | 31.99 | 31.90 | 33.50 | 32.06 | 32.31 | 31.98 | 33.02 |
| none | 33.69 | 33.71 | 33.65 | 35.11 | 33.80 | 34.02 | 33.71 | 34.65 |
| vsplit | 33.74 | 33.75 | 33.69 | 35.14 | 33.84 | 34.06 | 33.74 | 34.68 |

## T5. ERes2Net-aug margin optimum per (decode, count, relabel, hygiene) — mean D1+R1 per margin

| decode | count | relabel | hygiene | best m (D1) | best m (R1) | best m (mean) | m0 mean | m0.025 mean | m0.05 mean | m0.075 mean | m0.1 mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | none | none | none | 0.025 | 0.025 | 0.025 | 36.57 | 36.52 | 36.54 | 36.54 | 36.95 |
| greedy | none | none | nso0.2 | 0.025 | 0.025 | 0.025 | 36.81 | 36.63 | 36.73 | 36.79 | 37.14 |
| greedy | none | M1 | none | 0.05 | 0.05 | 0.05 | 32.70 | 32.71 | 32.67 | 32.68 | 32.76 |
| greedy | none | M1 | nso0.2 | 0 | 0 | 0 | 32.58 | 32.62 | 32.62 | 32.71 | 32.79 |
| greedy | vsplit | none | none | 0 | 0.05 | 0 | 34.87 | 35.02 | 35.32 | 35.60 | 35.90 |
| greedy | vsplit | none | nso0.2 | 0 | 0.025 | 0.025 | 35.13 | 35.10 | 35.37 | 35.68 | 35.95 |
| greedy | vsplit | M1 | none | 0.1 | 0.05 | 0.05 | 32.54 | 32.56 | 32.50 | 32.50 | 32.56 |
| greedy | vsplit | M1 | nso0.2 | 0.075 | 0 | 0.05 | 32.44 | 32.49 | 32.44 | 32.51 | 32.59 |
| greedy | M3 | none | none | 0.025 | 0.05 | 0.025 | 32.88 | 32.85 | 32.88 | 32.91 | 33.28 |
| greedy | M3 | none | nso0.2 | 0 | 0.05 | 0.025 | 33.04 | 32.91 | 32.99 | 33.12 | 33.43 |
| greedy | M3 | M1 | none | 0.075 | 0.05 | 0.075 | 32.31 | 32.32 | 32.30 | 32.30 | 32.38 |
| greedy | M3 | M1 | nso0.2 | 0 | 0 | 0 | 32.21 | 32.25 | 32.25 | 32.32 | 32.42 |
| greedy | M3t0.4 | none | none | 0.025 | 0.05 | 0.05 | 32.80 | 32.78 | 32.76 | 32.83 | 33.26 |
| greedy | M3t0.4 | none | nso0.2 | 0 | 0.05 | 0.025 | 33.06 | 32.94 | 32.97 | 33.11 | 33.46 |
| greedy | M3t0.4 | M1 | none | 0.05 | 0.05 | 0.05 | 32.30 | 32.30 | 32.26 | 32.28 | 32.35 |
| greedy | M3t0.4 | M1 | nso0.2 | 0.05 | 0 | 0 | 32.19 | 32.23 | 32.20 | 32.31 | 32.39 |
| greedy | M3stream | none | none | 0 | 0.05 | 0.025 | 32.82 | 32.80 | 32.85 | 32.94 | 33.40 |
| greedy | M3stream | none | nso0.2 | 0 | 0.025 | 0.025 | 33.00 | 32.88 | 33.00 | 33.17 | 33.59 |
| greedy | M3stream | M1 | none | 0 | 0.05 | 0.05 | 32.26 | 32.29 | 32.26 | 32.28 | 32.38 |
| greedy | M3stream | M1 | nso0.2 | 0 | 0 | 0 | 32.16 | 32.22 | 32.21 | 32.30 | 32.41 |
| beam2 | none | none | none | 0.025 | 0.05 | 0.05 | 36.11 | 36.02 | 35.98 | 36.21 | 36.48 |
| beam2 | none | none | nso0.2 | 0.05 | 0 | 0.05 | 36.36 | 36.32 | 36.31 | 36.58 | 36.77 |
| beam2 | none | M1 | none | 0.075 | 0.05 | 0.05 | 32.37 | 32.42 | 32.36 | 32.47 | 32.48 |
| beam2 | none | M1 | nso0.2 | 0.05 | 0.05 | 0.05 | 32.38 | 32.38 | 32.34 | 32.47 | 32.47 |
| beam2 | vsplit | none | none | 0 | 0.05 | 0 | 34.69 | 34.81 | 34.97 | 35.35 | 35.68 |
| beam2 | vsplit | none | nso0.2 | 0 | 0 | 0 | 35.00 | 35.19 | 35.37 | 35.72 | 35.94 |
| beam2 | vsplit | M1 | none | 0.05 | 0.05 | 0.05 | 32.14 | 32.18 | 32.12 | 32.26 | 32.28 |
| beam2 | vsplit | M1 | nso0.2 | 0.075 | 0.05 | 0.05 | 32.20 | 32.20 | 32.15 | 32.26 | 32.28 |
| beam2 | M3 | none | none | 0.075 | 0.05 | 0.05 | 32.43 | 32.42 | 32.38 | 32.46 | 32.77 |
| beam2 | M3 | none | nso0.2 | 0.075 | 0 | 0.025 | 32.63 | 32.63 | 32.63 | 32.77 | 33.00 |
| beam2 | M3 | M1 | none | 0.075 | 0.05 | 0.05 | 31.93 | 31.98 | 31.92 | 32.04 | 32.05 |
| beam2 | M3 | M1 | nso0.2 | 0.075 | 0.05 | 0.05 | 31.96 | 31.96 | 31.92 | 32.03 | 32.04 |
| beam2 | M3t0.4 | none | none | 0.075 | 0.05 | 0.05 | 32.37 | 32.37 | 32.25 | 32.40 | 32.80 |
| beam2 | M3t0.4 | none | nso0.2 | 0.025 | 0 | 0.05 | 32.63 | 32.61 | 32.59 | 32.76 | 33.08 |
| beam2 | M3t0.4 | M1 | none | 0.075 | 0.05 | 0.05 | 31.91 | 31.96 | 31.90 | 32.02 | 32.05 |
| beam2 | M3t0.4 | M1 | nso0.2 | 0.075 | 0.05 | 0.05 | 31.93 | 31.94 | 31.90 | 32.01 | 32.03 |
| beam2 | M3stream | none | none | 0.05 | 0.05 | 0.05 | 32.34 | 32.41 | 32.25 | 32.49 | 32.82 |
| beam2 | M3stream | none | nso0.2 | 0.05 | 0 | 0 | 32.52 | 32.63 | 32.55 | 32.82 | 33.09 |
| beam2 | M3stream | M1 | none | 0 | 0.05 | 0 | 31.89 | 31.96 | 31.91 | 32.03 | 32.05 |
| beam2 | M3stream | M1 | nso0.2 | 0 | 0.05 | 0.05 | 31.91 | 31.94 | 31.91 | 32.02 | 32.04 |

## T6. LOSO (params shared across D1/R1, held-out session = both devices, ties -> grid order)

| family | n | IS best | IS D1 | IS R1 | LOSO D1 | LOSO R1 | sel 20260909-1 | sel 20260909-6 | sel 20260915-6 | optimism D1 (LOSO-IS) | optimism R1 (LOSO-IS) | optimism joint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F-margin (beam2+M3+A-m*) | 5 | beam2__M3__A-m0.05__none__none | 32.44 | 32.33 | 32.44 | 32.33 | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | 0.00 | 0.00 | 0.00 |
| F-count (beam2+*+A-m0.05) | 5 | beam2__M3stream__A-m0.05__none__none | 32.13 | 32.36 | 32.44 | 32.37 | beam2__M3t0.4__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | beam2__M3stream__A-m0.05__none__none | 0.31 | 0.01 | 0.16 |
| F-decode×count (+A-m0.05) | 10 | beam2__M3stream__A-m0.05__none__none | 32.13 | 32.36 | 32.44 | 32.37 | beam2__M3t0.4__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | beam2__M3stream__A-m0.05__none__none | 0.31 | 0.01 | 0.16 |
| F-embedder (beam2+M3+{none,A,V2,A-all} m0.05) | 4 | beam2__M3__A-m0.05__none__none | 32.44 | 32.33 | 32.44 | 32.33 | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | 0.00 | 0.00 | 0.00 |
| F-relabel (beam2+M3+A-m0.05+{none,M1}) | 2 | beam2__M3__A-m0.05__M1__none | 32.90 | 30.95 | 32.58 | 32.48 | beam2__M3__A-m0.05__M1__none | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__M1__none | -0.31 | 1.53 | 0.61 |
| F-hygiene (beam2+M3+A-m0.05+{none,nso0.2}) | 2 | beam2__M3__A-m0.05__none__none | 32.44 | 32.33 | 32.44 | 32.33 | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | beam2__M3__A-m0.05__none__none | 0.00 | 0.00 | 0.00 |
| F-beam2-all (140) | 140 | beam2__M3stream__A-m0__M1__none | 32.83 | 30.96 | 32.58 | 32.53 | beam2__M3t0.4__A-m0.05__M1__nso0.2 | beam2__M3__A-m0.05__none__none | beam2__M3stream__A-m0__M1__none | -0.25 | 1.57 | 0.66 |
| F-greedy-all (140) | 140 | greedy__M3stream__A-m0__M1__nso0.2 | 33.15 | 31.16 | 32.99 | 33.11 | greedy__M3stream__A-m0__M1__nso0.2 | greedy__M3__A-m0.05__none__none | greedy__M3stream__A-m0__M1__nso0.2 | -0.16 | 1.94 | 0.89 |
| FACTORIAL (all 280) | 280 | beam2__M3stream__A-m0__M1__none | 32.83 | 30.96 | 32.58 | 32.53 | beam2__M3t0.4__A-m0.05__M1__nso0.2 | beam2__M3__A-m0.05__none__none | beam2__M3stream__A-m0__M1__none | -0.25 | 1.57 | 0.66 |

### LOSO composites per recording (out-of-fold cpCER)

| family | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 |
|---|---|---|---|---|---|---|
| F-margin (beam2+M3+A-m*) | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 |
| F-count (beam2+*+A-m0.05) | 29.40 | 28.39 | 48.00 | 53.82 | 19.92 | 14.92 |
| F-decode×count (+A-m0.05) | 29.40 | 28.39 | 48.00 | 53.82 | 19.92 | 14.92 |
| F-embedder (beam2+M3+{none,A,V2,A-all} m0.05) | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 |
| F-relabel (beam2+M3+A-m0.05+{none,M1}) | 29.78 | 28.71 | 48.00 | 53.82 | 19.96 | 14.92 |
| F-hygiene (beam2+M3+A-m0.05+{none,nso0.2}) | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 |
| F-beam2-all (140) | 29.78 | 28.85 | 48.00 | 53.82 | 19.96 | 14.92 |
| F-greedy-all (140) | 30.10 | 28.67 | 48.41 | 55.69 | 20.44 | 14.97 |
| FACTORIAL (all 280) | 29.78 | 28.85 | 48.00 | 53.82 | 19.96 | 14.92 |
| ADOPTED (fixed) | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 |

### Whole-factorial LOSO: top-5 cells per fold on the training sessions

| held-out | rank | cell | train mean | held-out D1 | held-out R1 |
|---|---|---|---|---|---|
| 20260909-1 | 1 | beam2__M3t0.4__A-m0.05__M1__nso0.2 | 33.19 | 29.78 | 28.85 |
| 20260909-1 | 2 | beam2__M3t0.4__A-m0.05__M1__none | 33.20 | 29.78 | 28.85 |
| 20260909-1 | 3 | beam2__M3t0.4__A-m0__M1__none | 33.22 | 29.70 | 28.84 |
| 20260909-1 | 4 | beam2__M3stream__A-m0__M1__none | 33.24 | 29.70 | 28.69 |
| 20260909-1 | 5 | beam2__M3stream__A-m0.05__M1__nso0.2 | 33.24 | 29.78 | 28.71 |
| 20260909-6 | 1 | beam2__M3__A-m0.05__none__none | 23.12 | 48.00 | 53.82 |
| 20260909-6 | 2 | beam2__M3__A-m0.05__none__nso0.2 | 23.12 | 48.74 | 54.60 |
| 20260909-6 | 3 | beam2__M3__A-m0.075__none__none | 23.12 | 47.56 | 54.75 |
| 20260909-6 | 4 | beam2__M3__A-m0.075__none__nso0.2 | 23.12 | 48.48 | 55.64 |
| 20260909-6 | 5 | beam2__M3__A-m0.025__none__nso0.2 | 23.14 | 48.51 | 54.69 |
| 20260915-6 | 1 | beam2__M3stream__A-m0__M1__none | 39.12 | 19.96 | 14.92 |
| 20260915-6 | 2 | beam2__M3t0.4__A-m0.05__M1__nso0.2 | 39.13 | 19.96 | 14.92 |
| 20260915-6 | 3 | beam2__M3t0.4__A-m0.05__M1__none | 39.14 | 19.96 | 14.92 |
| 20260915-6 | 4 | beam2__M3t0.4__A-m0__M1__none | 39.14 | 19.96 | 14.92 |
| 20260915-6 | 5 | beam2__M3stream__A-m0.05__M1__nso0.2 | 39.14 | 19.96 | 14.92 |

## T7. All 280 cells, in-sample (grid order; `hyps` = existing system with identical labels, (new) = written to hyps/moss-pf__<cell>)

| cell | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1 | R1 | mean | centroid_moves | blocked | relabel_moves | hyps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy__none__none__none__none | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 | 38.28 | 0 | 0 | 0 | moss_transcribe_diarize |
| greedy__none__none__M1__none | 30.18 | 28.76 | 51.41 | 51.23 | 20.44 | 15.07 | 34.01 | 31.69 | 32.85 | 0 | 0 | 327 | moss-diarg__nemotron3__moss__M1-nonovl-s0.5-d0.1-new30s |
| greedy__none__A-m0__none__none | 29.69 | 32.53 | 60.11 | 55.64 | 20.34 | 21.10 | 36.71 | 36.43 | 36.57 | 319 | 0 | 0 | (new) |
| greedy__none__A-m0__none__nso0.2 | 29.69 | 32.43 | 60.96 | 56.33 | 20.34 | 21.10 | 36.99 | 36.62 | 36.81 | 271 | 69 | 0 | (new) |
| greedy__none__A-m0__M1__none | 30.10 | 28.75 | 51.44 | 50.40 | 20.44 | 15.07 | 33.99 | 31.41 | 32.70 | 319 | 0 | 277 | (new) |
| greedy__none__A-m0__M1__nso0.2 | 30.10 | 28.75 | 51.26 | 49.86 | 20.44 | 15.07 | 33.94 | 31.23 | 32.58 | 271 | 69 | 294 | (new) |
| greedy__none__A-m0.025__none__none | 29.77 | 32.57 | 59.99 | 55.59 | 20.23 | 20.96 | 36.66 | 36.37 | 36.52 | 244 | 0 | 0 | (new) |
| greedy__none__A-m0.025__none__nso0.2 | 29.77 | 32.47 | 60.78 | 55.56 | 20.23 | 20.96 | 36.93 | 36.33 | 36.63 | 204 | 54 | 0 | (new) |
| greedy__none__A-m0.025__M1__none | 30.18 | 28.76 | 51.38 | 50.44 | 20.44 | 15.07 | 34.00 | 31.43 | 32.71 | 244 | 0 | 263 | (new) |
| greedy__none__A-m0.025__M1__nso0.2 | 30.18 | 28.76 | 51.21 | 50.07 | 20.44 | 15.07 | 33.94 | 31.30 | 32.62 | 204 | 54 | 279 | (new) |
| greedy__none__A-m0.05__none__none | 29.77 | 32.49 | 60.07 | 55.69 | 20.23 | 20.96 | 36.69 | 36.38 | 36.54 | 186 | 0 | 0 | (new) |
| greedy__none__A-m0.05__none__nso0.2 | 29.77 | 32.49 | 61.27 | 55.63 | 20.23 | 20.96 | 37.09 | 36.36 | 36.73 | 158 | 35 | 0 | (new) |
| greedy__none__A-m0.05__M1__none | 30.18 | 28.76 | 51.31 | 50.27 | 20.44 | 15.07 | 33.98 | 31.37 | 32.67 | 186 | 0 | 260 | (new) |
| greedy__none__A-m0.05__M1__nso0.2 | 30.18 | 28.76 | 51.31 | 49.95 | 20.44 | 15.07 | 33.98 | 31.26 | 32.62 | 158 | 35 | 277 | (new) |
| greedy__none__A-m0.075__none__none | 29.77 | 32.49 | 60.03 | 55.82 | 20.23 | 20.92 | 36.68 | 36.41 | 36.54 | 142 | 0 | 0 | (new) |
| greedy__none__A-m0.075__none__nso0.2 | 29.77 | 32.49 | 61.23 | 56.08 | 20.23 | 20.92 | 37.08 | 36.50 | 36.79 | 121 | 24 | 0 | (new) |
| greedy__none__A-m0.075__M1__none | 30.18 | 28.76 | 51.31 | 50.33 | 20.44 | 15.07 | 33.98 | 31.39 | 32.68 | 142 | 0 | 264 | (new) |
| greedy__none__A-m0.075__M1__nso0.2 | 30.18 | 28.76 | 51.31 | 50.50 | 20.44 | 15.07 | 33.98 | 31.44 | 32.71 | 121 | 24 | 278 | (new) |
| greedy__none__A-m0.1__none__none | 29.77 | 32.49 | 60.89 | 57.37 | 20.23 | 20.92 | 36.96 | 36.93 | 36.95 | 105 | 0 | 0 | (new) |
| greedy__none__A-m0.1__none__nso0.2 | 29.77 | 32.49 | 61.95 | 57.46 | 20.23 | 20.92 | 37.32 | 36.96 | 37.14 | 88 | 18 | 0 | (new) |
| greedy__none__A-m0.1__M1__none | 30.18 | 28.76 | 51.38 | 50.70 | 20.44 | 15.07 | 34.00 | 31.51 | 32.76 | 105 | 0 | 276 | (new) |
| greedy__none__A-m0.1__M1__nso0.2 | 30.18 | 28.76 | 51.38 | 50.89 | 20.44 | 15.07 | 34.00 | 31.58 | 32.79 | 88 | 18 | 287 | (new) |
| greedy__none__V2-m0.05__none__none | 29.74 | 32.55 | 60.56 | 55.96 | 20.23 | 20.96 | 36.85 | 36.49 | 36.67 | 184 | 0 | 0 | moss-reattr__centroid-m0.05-nonovlonly |
| greedy__none__V2-m0.05__none__nso0.2 | 29.74 | 32.55 | 61.34 | 55.97 | 20.23 | 20.96 | 37.10 | 36.49 | 36.80 | 157 | 38 | 0 | (new) |
| greedy__none__V2-m0.05__M1__none | 30.18 | 28.76 | 51.48 | 50.20 | 20.44 | 15.07 | 34.03 | 31.34 | 32.69 | 184 | 0 | 268 | (new) |
| greedy__none__V2-m0.05__M1__nso0.2 | 30.18 | 28.76 | 51.31 | 49.91 | 20.44 | 15.07 | 33.98 | 31.25 | 32.61 | 157 | 38 | 280 | (new) |
| greedy__none__A-m0.05-all__none__none | 30.93 | 33.62 | 60.78 | 57.18 | 22.07 | 22.57 | 37.93 | 37.79 | 37.86 | 680 | 0 | 0 | (new) |
| greedy__none__A-m0.05-all__M1__none | 30.97 | 29.82 | 51.98 | 52.09 | 22.10 | 17.41 | 35.02 | 33.11 | 34.06 | 680 | 0 | 266 | (new) |
| greedy__vsplit__none__none__none | 31.68 | 32.82 | 58.49 | 60.00 | 20.23 | 20.92 | 36.80 | 37.92 | 37.36 | 0 | 0 | 0 | (new) |
| greedy__vsplit__none__M1__none | 30.18 | 28.76 | 50.65 | 51.23 | 20.44 | 15.07 | 33.76 | 31.69 | 32.72 | 0 | 0 | 322 | (new) |
| greedy__vsplit__A-m0__none__none | 29.69 | 32.84 | 49.61 | 55.64 | 20.34 | 21.10 | 33.21 | 36.53 | 34.87 | 338 | 0 | 0 | moss-reattr2__split_A-raw-cos-m0 |
| greedy__vsplit__A-m0__none__nso0.2 | 29.69 | 32.73 | 50.61 | 56.33 | 20.34 | 21.10 | 33.54 | 36.72 | 35.13 | 296 | 64 | 0 | (new) |
| greedy__vsplit__A-m0__M1__none | 30.10 | 28.75 | 50.50 | 50.40 | 20.44 | 15.07 | 33.68 | 31.41 | 32.54 | 338 | 0 | 262 | (new) |
| greedy__vsplit__A-m0__M1__nso0.2 | 30.10 | 28.75 | 50.44 | 49.86 | 20.44 | 15.07 | 33.66 | 31.23 | 32.44 | 296 | 64 | 278 | (new) |
| greedy__vsplit__A-m0.025__none__none | 29.77 | 32.82 | 50.74 | 55.59 | 20.23 | 20.96 | 33.58 | 36.46 | 35.02 | 260 | 0 | 0 | moss-reattr2__split_A-raw-cos-m0.025 |
| greedy__vsplit__A-m0.025__none__nso0.2 | 29.77 | 32.72 | 51.34 | 55.56 | 20.23 | 20.96 | 33.78 | 36.41 | 35.10 | 227 | 48 | 0 | (new) |
| greedy__vsplit__A-m0.025__M1__none | 30.18 | 28.76 | 50.44 | 50.44 | 20.44 | 15.07 | 33.69 | 31.43 | 32.56 | 260 | 0 | 243 | (new) |
| greedy__vsplit__A-m0.025__M1__nso0.2 | 30.18 | 28.76 | 50.39 | 50.07 | 20.44 | 15.07 | 33.67 | 31.30 | 32.49 | 227 | 48 | 261 | (new) |
| greedy__vsplit__A-m0.05__none__none | 29.77 | 32.72 | 52.58 | 55.69 | 20.23 | 20.96 | 34.19 | 36.46 | 35.32 | 198 | 0 | 0 | moss-reattr2__split_A-raw-cos-m0.05 |
| greedy__vsplit__A-m0.05__none__nso0.2 | 29.77 | 32.72 | 52.92 | 55.63 | 20.23 | 20.96 | 34.31 | 36.44 | 35.37 | 172 | 34 | 0 | moss-reattr3__split_A-m0.05-noselfovl |
| greedy__vsplit__A-m0.05__M1__none | 30.18 | 28.76 | 50.29 | 50.27 | 20.44 | 15.07 | 33.64 | 31.37 | 32.50 | 198 | 0 | 254 | moss-diarg__nemotron3__best__M1-nonovl-s0.5-d0.1-new30s |
| greedy__vsplit__A-m0.05__M1__nso0.2 | 30.18 | 28.76 | 50.24 | 49.95 | 20.44 | 15.07 | 33.62 | 31.26 | 32.44 | 172 | 34 | 269 | (new) |
| greedy__vsplit__A-m0.075__none__none | 29.77 | 32.72 | 54.15 | 55.82 | 20.23 | 20.92 | 34.72 | 36.49 | 35.60 | 132 | 0 | 0 | (new) |
| greedy__vsplit__A-m0.075__none__nso0.2 | 29.77 | 32.72 | 54.35 | 56.08 | 20.23 | 20.92 | 34.78 | 36.57 | 35.68 | 113 | 22 | 0 | (new) |
| greedy__vsplit__A-m0.075__M1__none | 30.18 | 28.76 | 50.22 | 50.33 | 20.44 | 15.07 | 33.62 | 31.39 | 32.50 | 132 | 0 | 266 | (new) |
| greedy__vsplit__A-m0.075__M1__nso0.2 | 30.18 | 28.76 | 50.10 | 50.50 | 20.44 | 15.07 | 33.58 | 31.44 | 32.51 | 113 | 22 | 277 | (new) |
| greedy__vsplit__A-m0.1__none__none | 29.77 | 32.80 | 54.28 | 57.37 | 20.23 | 20.92 | 34.76 | 37.03 | 35.90 | 100 | 0 | 0 | (new) |
| greedy__vsplit__A-m0.1__none__nso0.2 | 29.77 | 32.80 | 54.51 | 57.46 | 20.23 | 20.92 | 34.84 | 37.06 | 35.95 | 88 | 13 | 0 | (new) |
| greedy__vsplit__A-m0.1__M1__none | 30.18 | 28.76 | 50.17 | 50.70 | 20.44 | 15.07 | 33.60 | 31.51 | 32.56 | 100 | 0 | 274 | (new) |
| greedy__vsplit__A-m0.1__M1__nso0.2 | 30.18 | 28.76 | 50.17 | 50.89 | 20.44 | 15.07 | 33.60 | 31.58 | 32.59 | 88 | 13 | 282 | (new) |
| greedy__vsplit__V2-m0.05__none__none | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 34.71 | 36.57 | 35.64 | 190 | 0 | 0 | moss-reattr__split+centroid-m0.05-nonovlonly |
| greedy__vsplit__V2-m0.05__none__nso0.2 | 29.74 | 32.80 | 54.43 | 55.97 | 20.23 | 20.96 | 34.80 | 36.58 | 35.69 | 170 | 30 | 0 | (new) |
| greedy__vsplit__V2-m0.05__M1__none | 30.18 | 28.76 | 50.42 | 50.20 | 20.44 | 15.07 | 33.68 | 31.34 | 32.51 | 190 | 0 | 270 | (new) |
| greedy__vsplit__V2-m0.05__M1__nso0.2 | 30.18 | 28.76 | 50.33 | 49.91 | 20.44 | 15.07 | 33.65 | 31.25 | 32.45 | 170 | 30 | 280 | (new) |
| greedy__vsplit__A-m0.05-all__none__none | 30.93 | 33.74 | 51.98 | 57.18 | 22.07 | 22.57 | 34.99 | 37.83 | 36.41 | 735 | 0 | 0 | (new) |
| greedy__vsplit__A-m0.05-all__M1__none | 30.97 | 29.84 | 49.26 | 52.09 | 22.10 | 17.41 | 34.11 | 33.11 | 33.61 | 735 | 0 | 256 | (new) |
| greedy__M3__none__none__none | 31.68 | 28.87 | 53.57 | 60.00 | 20.23 | 14.97 | 35.16 | 34.61 | 34.89 | 0 | 0 | 0 | (new) |
| greedy__M3__none__M1__none | 30.18 | 28.65 | 49.95 | 51.23 | 20.44 | 14.97 | 33.53 | 31.62 | 32.57 | 0 | 0 | 226 | (new) |
| greedy__M3__A-m0__none__none | 29.69 | 28.48 | 48.18 | 55.64 | 20.34 | 14.97 | 32.74 | 33.03 | 32.88 | 316 | 0 | 0 | (new) |
| greedy__M3__A-m0__none__nso0.2 | 29.69 | 28.38 | 48.56 | 56.33 | 20.34 | 14.97 | 32.86 | 33.22 | 33.04 | 274 | 63 | 0 | (new) |
| greedy__M3__A-m0__M1__none | 30.10 | 28.65 | 49.30 | 50.40 | 20.44 | 14.97 | 33.28 | 31.34 | 32.31 | 316 | 0 | 206 | (new) |
| greedy__M3__A-m0__M1__nso0.2 | 30.10 | 28.65 | 49.22 | 49.86 | 20.44 | 14.97 | 33.25 | 31.16 | 32.21 | 274 | 63 | 219 | (new) |
| greedy__M3__A-m0.025__none__none | 29.77 | 28.40 | 48.13 | 55.59 | 20.23 | 14.97 | 32.71 | 32.99 | 32.85 | 252 | 0 | 0 | (new) |
| greedy__M3__A-m0.025__none__nso0.2 | 29.77 | 28.30 | 48.60 | 55.56 | 20.23 | 14.97 | 32.87 | 32.94 | 32.91 | 218 | 48 | 0 | (new) |
| greedy__M3__A-m0.025__M1__none | 30.18 | 28.65 | 49.23 | 50.44 | 20.44 | 14.97 | 33.29 | 31.36 | 32.32 | 252 | 0 | 190 | (new) |
| greedy__M3__A-m0.025__M1__nso0.2 | 30.18 | 28.65 | 49.15 | 50.07 | 20.44 | 14.97 | 33.26 | 31.23 | 32.25 | 218 | 48 | 205 | (new) |
| greedy__M3__A-m0.05__none__none | 29.77 | 28.19 | 48.41 | 55.69 | 20.23 | 14.97 | 32.81 | 32.95 | 32.88 | 205 | 0 | 0 | moss-diarg__nemotron3__moss__M3-diar_c0.05 |
| greedy__M3__A-m0.05__none__nso0.2 | 29.77 | 28.19 | 49.16 | 55.63 | 20.23 | 14.97 | 33.06 | 32.93 | 32.99 | 176 | 36 | 0 | (new) |
| greedy__M3__A-m0.05__M1__none | 30.18 | 28.65 | 49.30 | 50.27 | 20.44 | 14.97 | 33.31 | 31.30 | 32.30 | 205 | 0 | 186 | (new) |
| greedy__M3__A-m0.05__M1__nso0.2 | 30.18 | 28.65 | 49.30 | 49.95 | 20.44 | 14.97 | 33.31 | 31.19 | 32.25 | 176 | 36 | 199 | (new) |
| greedy__M3__A-m0.075__none__none | 29.77 | 28.19 | 48.45 | 55.82 | 20.23 | 14.97 | 32.82 | 32.99 | 32.91 | 149 | 0 | 0 | (new) |
| greedy__M3__A-m0.075__none__nso0.2 | 29.77 | 28.19 | 49.48 | 56.08 | 20.23 | 14.97 | 33.16 | 33.08 | 33.12 | 131 | 22 | 0 | (new) |
| greedy__M3__A-m0.075__M1__none | 30.18 | 28.65 | 49.19 | 50.33 | 20.44 | 14.97 | 33.27 | 31.32 | 32.30 | 149 | 0 | 179 | (new) |
| greedy__M3__A-m0.075__M1__nso0.2 | 30.18 | 28.65 | 49.19 | 50.50 | 20.44 | 14.97 | 33.27 | 31.37 | 32.32 | 131 | 22 | 194 | (new) |
| greedy__M3__A-m0.1__none__none | 29.77 | 28.35 | 48.96 | 57.37 | 20.23 | 14.97 | 32.99 | 33.56 | 33.28 | 118 | 0 | 0 | (new) |
| greedy__M3__A-m0.1__none__nso0.2 | 29.77 | 28.35 | 49.83 | 57.46 | 20.23 | 14.97 | 33.28 | 33.59 | 33.43 | 103 | 16 | 0 | (new) |
| greedy__M3__A-m0.1__M1__none | 30.18 | 28.65 | 49.35 | 50.70 | 20.44 | 14.97 | 33.33 | 31.44 | 32.38 | 118 | 0 | 188 | (new) |
| greedy__M3__A-m0.1__M1__nso0.2 | 30.18 | 28.65 | 49.35 | 50.89 | 20.44 | 14.97 | 33.33 | 31.51 | 32.42 | 103 | 16 | 199 | (new) |
| greedy__M3__V2-m0.05__none__none | 29.74 | 28.24 | 48.74 | 55.96 | 20.23 | 14.97 | 32.91 | 33.06 | 32.98 | 204 | 0 | 0 | (new) |
| greedy__M3__V2-m0.05__none__nso0.2 | 29.74 | 28.24 | 49.30 | 55.97 | 20.23 | 14.97 | 33.09 | 33.06 | 33.08 | 180 | 35 | 0 | (new) |
| greedy__M3__V2-m0.05__M1__none | 30.18 | 28.65 | 49.37 | 50.20 | 20.44 | 14.97 | 33.33 | 31.27 | 32.30 | 204 | 0 | 196 | (new) |
| greedy__M3__V2-m0.05__M1__nso0.2 | 30.18 | 28.65 | 49.20 | 49.91 | 20.44 | 14.97 | 33.28 | 31.18 | 32.23 | 180 | 35 | 206 | (new) |
| greedy__M3__A-m0.05-all__none__none | 30.93 | 29.21 | 49.16 | 57.18 | 22.07 | 17.48 | 34.05 | 34.63 | 34.34 | 719 | 0 | 0 | (new) |
| greedy__M3__A-m0.05-all__M1__none | 30.97 | 29.61 | 49.98 | 52.09 | 22.10 | 17.48 | 34.35 | 33.06 | 33.71 | 719 | 0 | 196 | (new) |
| greedy__M3t0.4__none__none__none | 31.68 | 28.88 | 53.34 | 60.00 | 20.23 | 14.97 | 35.09 | 34.62 | 34.85 | 0 | 0 | 0 | (new) |
| greedy__M3t0.4__none__M1__none | 30.18 | 28.67 | 49.54 | 51.23 | 20.44 | 14.97 | 33.39 | 31.62 | 32.51 | 0 | 0 | 227 | (new) |
| greedy__M3t0.4__A-m0__none__none | 29.69 | 28.48 | 47.69 | 55.64 | 20.34 | 14.97 | 32.57 | 33.03 | 32.80 | 313 | 0 | 0 | (new) |
| greedy__M3t0.4__A-m0__none__nso0.2 | 29.69 | 28.38 | 48.64 | 56.33 | 20.34 | 14.97 | 32.89 | 33.22 | 33.06 | 272 | 64 | 0 | (new) |
| greedy__M3t0.4__A-m0__M1__none | 30.10 | 28.65 | 49.22 | 50.40 | 20.44 | 14.97 | 33.25 | 31.34 | 32.30 | 313 | 0 | 204 | (new) |
| greedy__M3t0.4__A-m0__M1__nso0.2 | 30.10 | 28.65 | 49.14 | 49.86 | 20.44 | 14.97 | 33.23 | 31.16 | 32.19 | 272 | 64 | 218 | (new) |
| greedy__M3t0.4__A-m0.025__none__none | 29.77 | 28.40 | 47.69 | 55.59 | 20.23 | 14.97 | 32.56 | 32.99 | 32.78 | 249 | 0 | 0 | (new) |
| greedy__M3t0.4__A-m0.025__none__nso0.2 | 29.77 | 28.30 | 48.81 | 55.56 | 20.23 | 14.97 | 32.94 | 32.94 | 32.94 | 215 | 49 | 0 | (new) |
| greedy__M3t0.4__A-m0.025__M1__none | 30.18 | 28.65 | 49.14 | 50.44 | 20.44 | 14.97 | 33.25 | 31.36 | 32.30 | 249 | 0 | 188 | (new) |
| greedy__M3t0.4__A-m0.025__M1__nso0.2 | 30.18 | 28.65 | 49.05 | 50.07 | 20.44 | 14.97 | 33.23 | 31.23 | 32.23 | 215 | 49 | 203 | (new) |
| greedy__M3t0.4__A-m0.05__none__none | 29.77 | 28.19 | 47.73 | 55.69 | 20.23 | 14.97 | 32.58 | 32.95 | 32.76 | 200 | 0 | 0 | moss-diarg__nemotron3-t0.4__moss__M3-diar_c0.05 |
| greedy__M3t0.4__A-m0.05__none__nso0.2 | 29.77 | 28.19 | 49.04 | 55.63 | 20.23 | 14.97 | 33.01 | 32.93 | 32.97 | 173 | 35 | 0 | (new) |
| greedy__M3t0.4__A-m0.05__M1__none | 30.18 | 28.65 | 49.03 | 50.27 | 20.44 | 14.97 | 33.22 | 31.30 | 32.26 | 200 | 0 | 183 | (new) |
| greedy__M3t0.4__A-m0.05__M1__nso0.2 | 30.18 | 28.65 | 49.03 | 49.95 | 20.44 | 14.97 | 33.22 | 31.19 | 32.20 | 173 | 35 | 197 | (new) |
| greedy__M3t0.4__A-m0.075__none__none | 29.77 | 28.19 | 48.00 | 55.82 | 20.23 | 14.97 | 32.67 | 32.99 | 32.83 | 152 | 0 | 0 | (new) |
| greedy__M3t0.4__A-m0.075__none__nso0.2 | 29.77 | 28.19 | 49.41 | 56.08 | 20.23 | 14.97 | 33.14 | 33.08 | 33.11 | 133 | 23 | 0 | (new) |
| greedy__M3t0.4__A-m0.075__M1__none | 30.18 | 28.65 | 49.12 | 50.33 | 20.44 | 14.97 | 33.25 | 31.32 | 32.28 | 152 | 0 | 181 | (new) |
| greedy__M3t0.4__A-m0.075__M1__nso0.2 | 30.18 | 28.65 | 49.12 | 50.50 | 20.44 | 14.97 | 33.25 | 31.37 | 32.31 | 133 | 23 | 195 | (new) |
| greedy__M3t0.4__A-m0.1__none__none | 29.77 | 28.35 | 48.86 | 57.37 | 20.23 | 14.97 | 32.96 | 33.56 | 33.26 | 118 | 0 | 0 | (new) |
| greedy__M3t0.4__A-m0.1__none__nso0.2 | 29.77 | 28.35 | 50.01 | 57.46 | 20.23 | 14.97 | 33.34 | 33.59 | 33.46 | 102 | 17 | 0 | (new) |
| greedy__M3t0.4__A-m0.1__M1__none | 30.18 | 28.65 | 49.18 | 50.70 | 20.44 | 14.97 | 33.27 | 31.44 | 32.35 | 118 | 0 | 189 | (new) |
| greedy__M3t0.4__A-m0.1__M1__nso0.2 | 30.18 | 28.65 | 49.18 | 50.89 | 20.44 | 14.97 | 33.27 | 31.51 | 32.39 | 102 | 17 | 199 | (new) |
| greedy__M3t0.4__V2-m0.05__none__none | 29.74 | 28.24 | 48.74 | 55.96 | 20.23 | 14.97 | 32.91 | 33.06 | 32.98 | 199 | 0 | 0 | (new) |
| greedy__M3t0.4__V2-m0.05__none__nso0.2 | 29.74 | 28.24 | 49.75 | 55.97 | 20.23 | 14.97 | 33.24 | 33.06 | 33.15 | 175 | 36 | 0 | (new) |
| greedy__M3t0.4__V2-m0.05__M1__none | 30.18 | 28.65 | 49.30 | 50.20 | 20.44 | 14.97 | 33.31 | 31.27 | 32.29 | 199 | 0 | 194 | (new) |
| greedy__M3t0.4__V2-m0.05__M1__nso0.2 | 30.18 | 28.65 | 49.14 | 49.91 | 20.44 | 14.97 | 33.25 | 31.18 | 32.22 | 175 | 36 | 204 | (new) |
| greedy__M3t0.4__A-m0.05-all__none__none | 30.93 | 29.21 | 48.54 | 57.18 | 22.07 | 17.48 | 33.84 | 34.63 | 34.24 | 715 | 0 | 0 | (new) |
| greedy__M3t0.4__A-m0.05-all__M1__none | 30.97 | 29.61 | 49.64 | 52.09 | 22.10 | 17.48 | 34.24 | 33.06 | 33.65 | 715 | 0 | 192 | (new) |
| greedy__M3stream__none__none__none | 31.68 | 28.68 | 53.66 | 60.00 | 20.23 | 14.97 | 35.19 | 34.55 | 34.87 | 0 | 0 | 0 | (new) |
| greedy__M3stream__none__M1__none | 30.18 | 28.67 | 49.57 | 51.23 | 20.44 | 14.97 | 33.40 | 31.62 | 32.51 | 0 | 0 | 259 | (new) |
| greedy__M3stream__A-m0__none__none | 29.69 | 28.50 | 47.80 | 55.64 | 20.34 | 14.97 | 32.61 | 33.04 | 32.82 | 314 | 0 | 0 | (new) |
| greedy__M3stream__A-m0__none__nso0.2 | 29.69 | 28.39 | 48.26 | 56.33 | 20.34 | 14.97 | 32.76 | 33.23 | 33.00 | 274 | 63 | 0 | (new) |
| greedy__M3stream__A-m0__M1__none | 30.10 | 28.67 | 48.99 | 50.40 | 20.44 | 14.97 | 33.18 | 31.35 | 32.26 | 314 | 0 | 211 | (new) |
| greedy__M3stream__A-m0__M1__nso0.2 | 30.10 | 28.67 | 48.90 | 49.86 | 20.44 | 14.97 | 33.15 | 31.16 | 32.16 | 274 | 63 | 225 | (new) |
| greedy__M3stream__A-m0.025__none__none | 29.77 | 28.42 | 47.83 | 55.59 | 20.23 | 14.97 | 32.61 | 32.99 | 32.80 | 250 | 0 | 0 | (new) |
| greedy__M3stream__A-m0.025__none__nso0.2 | 29.77 | 28.31 | 48.44 | 55.56 | 20.23 | 14.97 | 32.81 | 32.95 | 32.88 | 217 | 48 | 0 | (new) |
| greedy__M3stream__A-m0.025__M1__none | 30.18 | 28.67 | 49.04 | 50.44 | 20.44 | 14.97 | 33.22 | 31.36 | 32.29 | 250 | 0 | 196 | (new) |
| greedy__M3stream__A-m0.025__M1__nso0.2 | 30.18 | 28.67 | 48.96 | 50.07 | 20.44 | 14.97 | 33.19 | 31.24 | 32.22 | 217 | 48 | 212 | (new) |
| greedy__M3stream__A-m0.05__none__none | 29.77 | 28.31 | 48.13 | 55.69 | 20.23 | 14.97 | 32.71 | 32.99 | 32.85 | 200 | 0 | 0 | moss-diarg__nemotron3_stream__moss__M3-diar_c0.05 |
| greedy__M3stream__A-m0.05__none__nso0.2 | 29.77 | 28.31 | 49.08 | 55.63 | 20.23 | 14.97 | 33.03 | 32.97 | 33.00 | 173 | 35 | 0 | (new) |
| greedy__M3stream__A-m0.05__M1__none | 30.18 | 28.67 | 49.03 | 50.27 | 20.44 | 14.97 | 33.22 | 31.30 | 32.26 | 200 | 0 | 197 | (new) |
| greedy__M3stream__A-m0.05__M1__nso0.2 | 30.18 | 28.67 | 49.03 | 49.95 | 20.44 | 14.97 | 33.22 | 31.20 | 32.21 | 173 | 35 | 211 | (new) |
| greedy__M3stream__A-m0.075__none__none | 29.77 | 28.31 | 48.55 | 55.82 | 20.23 | 14.97 | 32.85 | 33.03 | 32.94 | 145 | 0 | 0 | (new) |
| greedy__M3stream__A-m0.075__none__nso0.2 | 29.77 | 28.31 | 49.65 | 56.08 | 20.23 | 14.97 | 33.22 | 33.12 | 33.17 | 127 | 22 | 0 | (new) |
| greedy__M3stream__A-m0.075__M1__none | 30.18 | 28.67 | 49.07 | 50.33 | 20.44 | 14.97 | 33.23 | 31.32 | 32.28 | 145 | 0 | 195 | (new) |
| greedy__M3stream__A-m0.075__M1__nso0.2 | 30.18 | 28.67 | 49.07 | 50.50 | 20.44 | 14.97 | 33.23 | 31.38 | 32.30 | 127 | 22 | 210 | (new) |
| greedy__M3stream__A-m0.1__none__none | 29.77 | 28.31 | 49.76 | 57.37 | 20.23 | 14.97 | 33.25 | 33.55 | 33.40 | 110 | 0 | 0 | (new) |
| greedy__M3stream__A-m0.1__none__nso0.2 | 29.77 | 28.31 | 50.81 | 57.46 | 20.23 | 14.97 | 33.60 | 33.58 | 33.59 | 95 | 16 | 0 | (new) |
| greedy__M3stream__A-m0.1__M1__none | 30.18 | 28.67 | 49.31 | 50.70 | 20.44 | 14.97 | 33.31 | 31.45 | 32.38 | 110 | 0 | 209 | (new) |
| greedy__M3stream__A-m0.1__M1__nso0.2 | 30.18 | 28.67 | 49.31 | 50.89 | 20.44 | 14.97 | 33.31 | 31.51 | 32.41 | 95 | 16 | 220 | (new) |
| greedy__M3stream__V2-m0.05__none__none | 29.74 | 28.36 | 49.16 | 55.96 | 20.23 | 14.97 | 33.05 | 33.10 | 33.07 | 198 | 0 | 0 | (new) |
| greedy__M3stream__V2-m0.05__none__nso0.2 | 29.74 | 28.36 | 49.82 | 55.97 | 20.23 | 14.97 | 33.26 | 33.10 | 33.18 | 175 | 34 | 0 | (new) |
| greedy__M3stream__V2-m0.05__M1__none | 30.18 | 28.67 | 49.26 | 50.20 | 20.44 | 14.97 | 33.29 | 31.28 | 32.29 | 198 | 0 | 205 | (new) |
| greedy__M3stream__V2-m0.05__M1__nso0.2 | 30.18 | 28.67 | 49.09 | 49.91 | 20.44 | 14.97 | 33.24 | 31.18 | 32.21 | 175 | 34 | 216 | (new) |
| greedy__M3stream__A-m0.05-all__none__none | 30.93 | 29.33 | 48.81 | 57.18 | 22.07 | 17.48 | 33.94 | 34.67 | 34.30 | 712 | 0 | 0 | (new) |
| greedy__M3stream__A-m0.05-all__M1__none | 30.97 | 29.62 | 49.63 | 52.09 | 22.10 | 17.48 | 34.23 | 33.07 | 33.65 | 712 | 0 | 205 | (new) |
| beam2__none__none__none__none | 31.30 | 32.64 | 64.12 | 59.09 | 19.92 | 20.95 | 38.44 | 37.56 | 38.00 | 0 | 0 | 0 | moss__beam2 |
| beam2__none__none__M1__none | 29.80 | 29.00 | 51.27 | 50.54 | 19.96 | 15.02 | 33.68 | 31.52 | 32.60 | 0 | 0 | 379 | (new) |
| beam2__none__A-m0__none__none | 29.35 | 32.63 | 59.89 | 53.81 | 19.92 | 21.10 | 36.38 | 35.84 | 36.11 | 362 | 0 | 0 | (new) |
| beam2__none__A-m0__none__nso0.2 | 29.35 | 32.52 | 60.98 | 54.31 | 19.92 | 21.10 | 36.75 | 35.98 | 36.36 | 327 | 62 | 0 | (new) |
| beam2__none__A-m0__M1__none | 29.70 | 28.99 | 51.31 | 49.26 | 19.96 | 15.02 | 33.66 | 31.09 | 32.37 | 362 | 0 | 326 | (new) |
| beam2__none__A-m0__M1__nso0.2 | 29.70 | 28.99 | 51.15 | 49.46 | 19.96 | 15.02 | 33.60 | 31.16 | 32.38 | 327 | 62 | 331 | (new) |
| beam2__none__A-m0.025__none__none | 29.40 | 32.64 | 59.16 | 54.07 | 19.92 | 20.95 | 36.16 | 35.88 | 36.02 | 288 | 0 | 0 | (new) |
| beam2__none__A-m0.025__none__nso0.2 | 29.40 | 32.53 | 60.44 | 54.69 | 19.92 | 20.95 | 36.58 | 36.06 | 36.32 | 259 | 50 | 0 | (new) |
| beam2__none__A-m0.025__M1__none | 29.78 | 29.00 | 51.31 | 49.45 | 19.96 | 15.02 | 33.69 | 31.16 | 32.42 | 288 | 0 | 318 | (new) |
| beam2__none__A-m0.025__M1__nso0.2 | 29.78 | 29.00 | 51.16 | 49.38 | 19.96 | 15.02 | 33.64 | 31.13 | 32.38 | 259 | 50 | 327 | (new) |
| beam2__none__A-m0.05__none__none | 29.40 | 32.56 | 59.21 | 53.82 | 19.92 | 20.95 | 36.18 | 35.78 | 35.98 | 218 | 0 | 0 | (new) |
| beam2__none__A-m0.05__none__nso0.2 | 29.40 | 32.56 | 60.42 | 54.60 | 19.92 | 20.95 | 36.58 | 36.04 | 36.31 | 191 | 38 | 0 | (new) |
| beam2__none__A-m0.05__M1__none | 29.78 | 29.00 | 51.16 | 49.23 | 19.96 | 15.02 | 33.64 | 31.08 | 32.36 | 218 | 0 | 309 | (new) |
| beam2__none__A-m0.05__M1__nso0.2 | 29.78 | 29.00 | 51.07 | 49.20 | 19.96 | 15.02 | 33.60 | 31.07 | 32.34 | 191 | 38 | 321 | (new) |
| beam2__none__A-m0.075__none__none | 29.40 | 32.56 | 59.72 | 54.75 | 19.92 | 20.95 | 36.34 | 36.09 | 36.21 | 164 | 0 | 0 | (new) |
| beam2__none__A-m0.075__none__nso0.2 | 29.40 | 32.56 | 60.98 | 55.64 | 19.92 | 20.95 | 36.77 | 36.38 | 36.58 | 142 | 27 | 0 | (new) |
| beam2__none__A-m0.075__M1__none | 29.78 | 29.00 | 51.11 | 49.97 | 19.96 | 15.02 | 33.62 | 31.33 | 32.47 | 164 | 0 | 315 | (new) |
| beam2__none__A-m0.075__M1__nso0.2 | 29.78 | 29.00 | 51.11 | 49.93 | 19.96 | 15.02 | 33.62 | 31.32 | 32.47 | 142 | 27 | 330 | (new) |
| beam2__none__A-m0.1__none__none | 29.40 | 32.56 | 60.57 | 55.48 | 19.92 | 20.95 | 36.63 | 36.33 | 36.48 | 116 | 0 | 0 | (new) |
| beam2__none__A-m0.1__none__nso0.2 | 29.40 | 32.56 | 61.66 | 56.15 | 19.92 | 20.95 | 36.99 | 36.55 | 36.77 | 100 | 20 | 0 | (new) |
| beam2__none__A-m0.1__M1__none | 29.78 | 29.00 | 51.19 | 49.94 | 19.96 | 15.02 | 33.64 | 31.32 | 32.48 | 116 | 0 | 320 | (new) |
| beam2__none__A-m0.1__M1__nso0.2 | 29.78 | 29.00 | 51.19 | 49.86 | 19.96 | 15.02 | 33.64 | 31.29 | 32.47 | 100 | 20 | 332 | (new) |
| beam2__none__V2-m0.05__none__none | 29.40 | 32.59 | 60.04 | 54.16 | 19.92 | 20.95 | 36.45 | 35.90 | 36.18 | 215 | 0 | 0 | (new) |
| beam2__none__V2-m0.05__none__nso0.2 | 29.40 | 32.59 | 61.02 | 54.34 | 19.92 | 20.95 | 36.78 | 35.96 | 36.37 | 185 | 42 | 0 | (new) |
| beam2__none__V2-m0.05__M1__none | 29.78 | 29.00 | 51.59 | 49.29 | 19.96 | 15.02 | 33.78 | 31.10 | 32.44 | 215 | 0 | 306 | (new) |
| beam2__none__V2-m0.05__M1__nso0.2 | 29.78 | 29.00 | 51.30 | 49.31 | 19.96 | 15.02 | 33.68 | 31.11 | 32.40 | 185 | 42 | 321 | (new) |
| beam2__none__A-m0.05-all__none__none | 30.29 | 33.69 | 60.32 | 55.25 | 21.73 | 22.43 | 37.45 | 37.12 | 37.28 | 664 | 0 | 0 | (new) |
| beam2__none__A-m0.05-all__M1__none | 30.55 | 30.10 | 51.67 | 49.86 | 21.75 | 17.32 | 34.66 | 32.42 | 33.54 | 664 | 0 | 309 | (new) |
| beam2__vsplit__none__none__none | 31.30 | 32.78 | 59.93 | 59.09 | 19.92 | 20.95 | 37.05 | 37.61 | 37.33 | 0 | 0 | 0 | (new) |
| beam2__vsplit__none__M1__none | 29.80 | 29.00 | 50.17 | 50.54 | 19.96 | 15.02 | 33.31 | 31.52 | 32.41 | 0 | 0 | 381 | (new) |
| beam2__vsplit__A-m0__none__none | 29.35 | 32.90 | 51.06 | 53.81 | 19.92 | 21.10 | 33.44 | 35.94 | 34.69 | 376 | 0 | 0 | (new) |
| beam2__vsplit__A-m0__none__nso0.2 | 29.35 | 32.80 | 52.55 | 54.31 | 19.92 | 21.10 | 33.94 | 36.07 | 35.00 | 336 | 63 | 0 | (new) |
| beam2__vsplit__A-m0__M1__none | 29.70 | 29.00 | 49.88 | 49.26 | 19.96 | 15.02 | 33.18 | 31.09 | 32.14 | 376 | 0 | 319 | (new) |
| beam2__vsplit__A-m0__M1__nso0.2 | 29.70 | 29.00 | 50.06 | 49.46 | 19.96 | 15.02 | 33.24 | 31.16 | 32.20 | 336 | 63 | 316 | (new) |
| beam2__vsplit__A-m0.025__none__none | 29.40 | 32.90 | 51.65 | 54.07 | 19.92 | 20.95 | 33.66 | 35.97 | 34.81 | 299 | 0 | 0 | (new) |
| beam2__vsplit__A-m0.025__none__nso0.2 | 29.40 | 32.80 | 53.37 | 54.69 | 19.92 | 20.95 | 34.23 | 36.15 | 35.19 | 268 | 50 | 0 | (new) |
| beam2__vsplit__A-m0.025__M1__none | 29.78 | 29.00 | 49.90 | 49.45 | 19.96 | 15.02 | 33.21 | 31.16 | 32.18 | 299 | 0 | 311 | (new) |
| beam2__vsplit__A-m0.025__M1__nso0.2 | 29.78 | 29.00 | 50.03 | 49.38 | 19.96 | 15.02 | 33.26 | 31.13 | 32.20 | 268 | 50 | 315 | (new) |
| beam2__vsplit__A-m0.05__none__none | 29.40 | 32.76 | 52.95 | 53.82 | 19.92 | 20.95 | 34.09 | 35.84 | 34.97 | 222 | 0 | 0 | moss-reattr2-beam2__split_A-raw-cos-m0.05 |
| beam2__vsplit__A-m0.05__none__nso0.2 | 29.40 | 32.76 | 54.62 | 54.60 | 19.92 | 20.95 | 34.65 | 36.10 | 35.37 | 193 | 40 | 0 | (new) |
| beam2__vsplit__A-m0.05__M1__none | 29.78 | 29.00 | 49.75 | 49.23 | 19.96 | 15.02 | 33.16 | 31.08 | 32.12 | 222 | 0 | 317 | moss-diarg__nemotron3__best2__M1-nonovl-s0.5-d0.1-new30s |
| beam2__vsplit__A-m0.05__M1__nso0.2 | 29.78 | 29.00 | 49.94 | 49.20 | 19.96 | 15.02 | 33.23 | 31.07 | 32.15 | 193 | 40 | 322 | (new) |
| beam2__vsplit__A-m0.075__none__none | 29.40 | 32.76 | 54.31 | 54.75 | 19.92 | 20.95 | 34.54 | 36.15 | 35.35 | 160 | 0 | 0 | (new) |
| beam2__vsplit__A-m0.075__none__nso0.2 | 29.40 | 32.76 | 55.67 | 55.64 | 19.92 | 20.95 | 35.00 | 36.45 | 35.72 | 138 | 27 | 0 | (new) |
| beam2__vsplit__A-m0.075__M1__none | 29.78 | 29.00 | 49.86 | 49.97 | 19.96 | 15.02 | 33.20 | 31.33 | 32.26 | 160 | 0 | 321 | (new) |
| beam2__vsplit__A-m0.075__M1__nso0.2 | 29.78 | 29.00 | 49.90 | 49.93 | 19.96 | 15.02 | 33.21 | 31.32 | 32.26 | 138 | 27 | 330 | (new) |
| beam2__vsplit__A-m0.1__none__none | 29.40 | 32.76 | 55.60 | 55.48 | 19.92 | 20.95 | 34.97 | 36.40 | 35.68 | 113 | 0 | 0 | (new) |
| beam2__vsplit__A-m0.1__none__nso0.2 | 29.40 | 32.76 | 56.49 | 56.15 | 19.92 | 20.95 | 35.27 | 36.62 | 35.94 | 98 | 19 | 0 | (new) |
| beam2__vsplit__A-m0.1__M1__none | 29.78 | 29.00 | 49.95 | 49.94 | 19.96 | 15.02 | 33.23 | 31.32 | 32.28 | 113 | 0 | 329 | (new) |
| beam2__vsplit__A-m0.1__M1__nso0.2 | 29.78 | 29.00 | 50.06 | 49.86 | 19.96 | 15.02 | 33.27 | 31.29 | 32.28 | 98 | 19 | 334 | (new) |
| beam2__vsplit__V2-m0.05__none__none | 29.40 | 32.76 | 55.15 | 54.16 | 19.92 | 20.95 | 34.82 | 35.96 | 35.39 | 217 | 0 | 0 | (new) |
| beam2__vsplit__V2-m0.05__none__nso0.2 | 29.40 | 32.76 | 56.08 | 54.34 | 19.92 | 20.95 | 35.13 | 36.02 | 35.57 | 191 | 36 | 0 | (new) |
| beam2__vsplit__V2-m0.05__M1__none | 29.78 | 29.00 | 50.16 | 49.29 | 19.96 | 15.02 | 33.30 | 31.10 | 32.20 | 217 | 0 | 321 | (new) |
| beam2__vsplit__V2-m0.05__M1__nso0.2 | 29.78 | 29.00 | 50.28 | 49.31 | 19.96 | 15.02 | 33.34 | 31.11 | 32.23 | 191 | 36 | 325 | (new) |
| beam2__vsplit__A-m0.05-all__none__none | 30.29 | 33.83 | 52.31 | 55.25 | 21.73 | 22.43 | 34.78 | 37.17 | 35.97 | 689 | 0 | 0 | (new) |
| beam2__vsplit__A-m0.05-all__M1__none | 30.55 | 30.16 | 49.16 | 49.86 | 21.75 | 17.32 | 33.82 | 32.44 | 33.13 | 689 | 0 | 313 | (new) |
| beam2__M3__none__none__none | 31.30 | 29.03 | 53.30 | 59.09 | 19.92 | 14.92 | 34.84 | 34.34 | 34.59 | 0 | 0 | 0 | (new) |
| beam2__M3__none__M1__none | 29.80 | 28.81 | 49.58 | 50.54 | 19.96 | 14.92 | 33.11 | 31.42 | 32.27 | 0 | 0 | 278 | (new) |
| beam2__M3__A-m0__none__none | 29.35 | 28.52 | 48.09 | 53.81 | 19.92 | 14.92 | 32.45 | 32.41 | 32.43 | 361 | 0 | 0 | (new) |
| beam2__M3__A-m0__none__nso0.2 | 29.35 | 28.42 | 48.90 | 54.31 | 19.92 | 14.92 | 32.72 | 32.55 | 32.63 | 336 | 53 | 0 | (new) |
| beam2__M3__A-m0__M1__none | 29.70 | 28.69 | 49.07 | 49.26 | 19.96 | 14.92 | 32.91 | 30.96 | 31.93 | 361 | 0 | 253 | (new) |
| beam2__M3__A-m0__M1__nso0.2 | 29.70 | 28.69 | 49.00 | 49.46 | 19.96 | 14.92 | 32.89 | 31.02 | 31.96 | 336 | 53 | 257 | (new) |
| beam2__M3__A-m0.025__none__none | 29.40 | 28.46 | 47.79 | 54.07 | 19.92 | 14.92 | 32.37 | 32.48 | 32.42 | 297 | 0 | 0 | (new) |
| beam2__M3__A-m0.025__none__nso0.2 | 29.40 | 28.35 | 48.51 | 54.69 | 19.92 | 14.92 | 32.61 | 32.65 | 32.63 | 277 | 43 | 0 | (new) |
| beam2__M3__A-m0.025__M1__none | 29.78 | 28.71 | 49.08 | 49.45 | 19.96 | 14.92 | 32.94 | 31.02 | 31.98 | 297 | 0 | 242 | (new) |
| beam2__M3__A-m0.025__M1__nso0.2 | 29.78 | 28.71 | 49.01 | 49.38 | 19.96 | 14.92 | 32.92 | 31.00 | 31.96 | 277 | 43 | 250 | (new) |
| beam2__M3__A-m0.05__none__none | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 | 32.44 | 32.33 | 32.38 | 235 | 0 | 0 | moss-diarg__nemotron3__beam2__M3-diar+c0.05 |
| beam2__M3__A-m0.05__none__nso0.2 | 29.40 | 28.24 | 48.74 | 54.60 | 19.92 | 14.92 | 32.68 | 32.58 | 32.63 | 212 | 36 | 0 | (new) |
| beam2__M3__A-m0.05__M1__none | 29.78 | 28.71 | 48.94 | 49.23 | 19.96 | 14.92 | 32.90 | 30.95 | 31.92 | 235 | 0 | 238 | moss-diarg__nemotron3__beam2__M3-then-M1 |
| beam2__M3__A-m0.05__M1__nso0.2 | 29.78 | 28.71 | 48.94 | 49.20 | 19.96 | 14.92 | 32.90 | 30.94 | 31.92 | 212 | 36 | 247 | (new) |
| beam2__M3__A-m0.075__none__none | 29.40 | 28.24 | 47.56 | 54.75 | 19.92 | 14.92 | 32.29 | 32.63 | 32.46 | 180 | 0 | 0 | (new) |
| beam2__M3__A-m0.075__none__nso0.2 | 29.40 | 28.24 | 48.48 | 55.64 | 19.92 | 14.92 | 32.60 | 32.93 | 32.77 | 163 | 24 | 0 | (new) |
| beam2__M3__A-m0.075__M1__none | 29.78 | 28.71 | 48.92 | 49.97 | 19.96 | 14.92 | 32.89 | 31.20 | 32.04 | 180 | 0 | 229 | (new) |
| beam2__M3__A-m0.075__M1__nso0.2 | 29.78 | 28.71 | 48.92 | 49.93 | 19.96 | 14.92 | 32.89 | 31.18 | 32.03 | 163 | 24 | 243 | (new) |
| beam2__M3__A-m0.1__none__none | 29.40 | 28.40 | 48.48 | 55.48 | 19.92 | 14.92 | 32.60 | 32.93 | 32.77 | 136 | 0 | 0 | (new) |
| beam2__M3__A-m0.1__none__nso0.2 | 29.40 | 28.40 | 49.23 | 56.15 | 19.92 | 14.92 | 32.85 | 33.16 | 33.00 | 122 | 19 | 0 | (new) |
| beam2__M3__A-m0.1__M1__none | 29.78 | 28.71 | 49.03 | 49.94 | 19.96 | 14.92 | 32.92 | 31.19 | 32.05 | 136 | 0 | 229 | (new) |
| beam2__M3__A-m0.1__M1__nso0.2 | 29.78 | 28.71 | 49.03 | 49.86 | 19.96 | 14.92 | 32.92 | 31.16 | 32.04 | 122 | 19 | 241 | (new) |
| beam2__M3__V2-m0.05__none__none | 29.40 | 28.46 | 48.86 | 54.16 | 19.92 | 14.92 | 32.73 | 32.51 | 32.62 | 234 | 0 | 0 | (new) |
| beam2__M3__V2-m0.05__none__nso0.2 | 29.40 | 28.46 | 49.07 | 54.34 | 19.92 | 14.92 | 32.79 | 32.57 | 32.68 | 213 | 37 | 0 | (new) |
| beam2__M3__V2-m0.05__M1__none | 29.78 | 28.71 | 49.39 | 49.29 | 19.96 | 14.92 | 33.05 | 30.97 | 32.01 | 234 | 0 | 227 | (new) |
| beam2__M3__V2-m0.05__M1__nso0.2 | 29.78 | 28.71 | 49.12 | 49.31 | 19.96 | 14.92 | 32.95 | 30.98 | 31.97 | 213 | 37 | 238 | (new) |
| beam2__M3__A-m0.05-all__none__none | 30.29 | 29.32 | 49.35 | 55.25 | 21.73 | 17.38 | 33.79 | 33.98 | 33.89 | 708 | 0 | 0 | (new) |
| beam2__M3__A-m0.05-all__M1__none | 30.55 | 29.73 | 49.78 | 49.86 | 21.75 | 17.38 | 34.03 | 32.32 | 33.17 | 708 | 0 | 238 | (new) |
| beam2__M3t0.4__none__none__none | 31.30 | 29.13 | 53.29 | 59.09 | 19.92 | 14.92 | 34.83 | 34.38 | 34.61 | 0 | 0 | 0 | (new) |
| beam2__M3t0.4__none__M1__none | 29.80 | 28.92 | 49.14 | 50.54 | 19.96 | 14.92 | 32.96 | 31.46 | 32.21 | 0 | 0 | 281 | (new) |
| beam2__M3t0.4__A-m0__none__none | 29.35 | 28.67 | 47.54 | 53.81 | 19.92 | 14.92 | 32.27 | 32.46 | 32.37 | 362 | 0 | 0 | (new) |
| beam2__M3t0.4__A-m0__none__nso0.2 | 29.35 | 28.56 | 48.73 | 54.31 | 19.92 | 14.92 | 32.66 | 32.60 | 32.63 | 336 | 54 | 0 | (new) |
| beam2__M3t0.4__A-m0__M1__none | 29.70 | 28.84 | 48.77 | 49.26 | 19.96 | 14.92 | 32.81 | 31.00 | 31.91 | 362 | 0 | 256 | (new) |
| beam2__M3t0.4__A-m0__M1__nso0.2 | 29.70 | 28.84 | 48.70 | 49.46 | 19.96 | 14.92 | 32.79 | 31.07 | 31.93 | 336 | 54 | 259 | (new) |
| beam2__M3t0.4__A-m0.025__none__none | 29.40 | 28.60 | 47.32 | 54.07 | 19.92 | 14.92 | 32.21 | 32.53 | 32.37 | 298 | 0 | 0 | (new) |
| beam2__M3t0.4__A-m0.025__none__nso0.2 | 29.40 | 28.50 | 48.25 | 54.69 | 19.92 | 14.92 | 32.52 | 32.70 | 32.61 | 275 | 45 | 0 | (new) |
| beam2__M3t0.4__A-m0.025__M1__none | 29.78 | 28.85 | 48.82 | 49.45 | 19.96 | 14.92 | 32.85 | 31.07 | 31.96 | 298 | 0 | 244 | (new) |
| beam2__M3t0.4__A-m0.025__M1__nso0.2 | 29.78 | 28.85 | 48.75 | 49.38 | 19.96 | 14.92 | 32.83 | 31.05 | 31.94 | 275 | 45 | 249 | (new) |
| beam2__M3t0.4__A-m0.05__none__none | 29.40 | 28.39 | 47.08 | 53.82 | 19.92 | 14.92 | 32.13 | 32.37 | 32.25 | 234 | 0 | 0 | moss-diarg__nemotron3-t0.4__beam2__M3-diar_c0.05 |
| beam2__M3t0.4__A-m0.05__none__nso0.2 | 29.40 | 28.39 | 48.30 | 54.60 | 19.92 | 14.92 | 32.54 | 32.63 | 32.59 | 211 | 35 | 0 | (new) |
| beam2__M3t0.4__A-m0.05__M1__none | 29.78 | 28.85 | 48.69 | 49.23 | 19.96 | 14.92 | 32.81 | 31.00 | 31.90 | 234 | 0 | 235 | (new) |
| beam2__M3t0.4__A-m0.05__M1__nso0.2 | 29.78 | 28.85 | 48.69 | 49.20 | 19.96 | 14.92 | 32.81 | 30.99 | 31.90 | 211 | 35 | 244 | (new) |
| beam2__M3t0.4__A-m0.075__none__none | 29.40 | 28.39 | 47.07 | 54.75 | 19.92 | 14.92 | 32.13 | 32.68 | 32.40 | 184 | 0 | 0 | (new) |
| beam2__M3t0.4__A-m0.075__none__nso0.2 | 29.40 | 28.39 | 48.30 | 55.64 | 19.92 | 14.92 | 32.54 | 32.98 | 32.76 | 166 | 25 | 0 | (new) |
| beam2__M3t0.4__A-m0.075__M1__none | 29.78 | 28.85 | 48.62 | 49.97 | 19.96 | 14.92 | 32.79 | 31.25 | 32.02 | 184 | 0 | 231 | (new) |
| beam2__M3t0.4__A-m0.075__M1__nso0.2 | 29.78 | 28.85 | 48.62 | 49.93 | 19.96 | 14.92 | 32.79 | 31.23 | 32.01 | 166 | 25 | 244 | (new) |
| beam2__M3t0.4__A-m0.1__none__none | 29.40 | 28.55 | 48.52 | 55.48 | 19.92 | 14.92 | 32.61 | 32.98 | 32.80 | 138 | 0 | 0 | (new) |
| beam2__M3t0.4__A-m0.1__none__nso0.2 | 29.40 | 28.55 | 49.57 | 56.15 | 19.92 | 14.92 | 32.96 | 33.20 | 33.08 | 123 | 20 | 0 | (new) |
| beam2__M3t0.4__A-m0.1__M1__none | 29.78 | 28.85 | 48.82 | 49.94 | 19.96 | 14.92 | 32.85 | 31.24 | 32.05 | 138 | 0 | 233 | (new) |
| beam2__M3t0.4__A-m0.1__M1__nso0.2 | 29.78 | 28.85 | 48.82 | 49.86 | 19.96 | 14.92 | 32.85 | 31.21 | 32.03 | 123 | 20 | 244 | (new) |
| beam2__M3t0.4__V2-m0.05__none__none | 29.40 | 28.60 | 48.40 | 54.16 | 19.92 | 14.92 | 32.57 | 32.56 | 32.57 | 240 | 0 | 0 | (new) |
| beam2__M3t0.4__V2-m0.05__none__nso0.2 | 29.40 | 28.60 | 48.97 | 54.34 | 19.92 | 14.92 | 32.76 | 32.62 | 32.69 | 217 | 37 | 0 | (new) |
| beam2__M3t0.4__V2-m0.05__M1__none | 29.78 | 28.85 | 49.16 | 49.29 | 19.96 | 14.92 | 32.97 | 31.02 | 31.99 | 240 | 0 | 234 | (new) |
| beam2__M3t0.4__V2-m0.05__M1__nso0.2 | 29.78 | 28.85 | 48.88 | 49.31 | 19.96 | 14.92 | 32.87 | 31.03 | 31.95 | 217 | 37 | 243 | (new) |
| beam2__M3t0.4__A-m0.05-all__none__none | 30.29 | 29.32 | 48.51 | 55.25 | 21.73 | 17.38 | 33.51 | 33.98 | 33.75 | 704 | 0 | 0 | (new) |
| beam2__M3t0.4__A-m0.05-all__M1__none | 30.55 | 29.73 | 49.64 | 49.86 | 21.75 | 17.38 | 33.98 | 32.32 | 33.15 | 704 | 0 | 236 | (new) |
| beam2__M3stream__none__none__none | 31.30 | 28.99 | 53.75 | 59.09 | 19.92 | 14.92 | 34.99 | 34.33 | 34.66 | 0 | 0 | 0 | (new) |
| beam2__M3stream__none__M1__none | 29.80 | 28.81 | 49.50 | 50.54 | 19.96 | 14.92 | 33.09 | 31.42 | 32.25 | 0 | 0 | 308 | (new) |
| beam2__M3stream__A-m0__none__none | 29.35 | 28.52 | 47.53 | 53.81 | 19.92 | 14.92 | 32.26 | 32.41 | 32.34 | 370 | 0 | 0 | (new) |
| beam2__M3stream__A-m0__none__nso0.2 | 29.35 | 28.42 | 48.21 | 54.31 | 19.92 | 14.92 | 32.49 | 32.55 | 32.52 | 344 | 51 | 0 | (new) |
| beam2__M3stream__A-m0__M1__none | 29.70 | 28.69 | 48.82 | 49.26 | 19.96 | 14.92 | 32.83 | 30.96 | 31.89 | 370 | 0 | 259 | (new) |
| beam2__M3stream__A-m0__M1__nso0.2 | 29.70 | 28.69 | 48.75 | 49.46 | 19.96 | 14.92 | 32.81 | 31.02 | 31.91 | 344 | 51 | 264 | (new) |
| beam2__M3stream__A-m0.025__none__none | 29.40 | 28.46 | 47.72 | 54.07 | 19.92 | 14.92 | 32.34 | 32.48 | 32.41 | 302 | 0 | 0 | (new) |
| beam2__M3stream__A-m0.025__none__nso0.2 | 29.40 | 28.35 | 48.50 | 54.69 | 19.92 | 14.92 | 32.60 | 32.65 | 32.63 | 280 | 42 | 0 | (new) |
| beam2__M3stream__A-m0.025__M1__none | 29.78 | 28.71 | 48.96 | 49.45 | 19.96 | 14.92 | 32.90 | 31.02 | 31.96 | 302 | 0 | 249 | (new) |
| beam2__M3stream__A-m0.025__M1__nso0.2 | 29.78 | 28.71 | 48.89 | 49.38 | 19.96 | 14.92 | 32.88 | 31.00 | 31.94 | 280 | 42 | 257 | (new) |
| beam2__M3stream__A-m0.05__none__none | 29.40 | 28.35 | 47.08 | 53.82 | 19.92 | 14.92 | 32.13 | 32.36 | 32.25 | 233 | 0 | 0 | moss-diarg__nemotron3_stream__beam2__M3-diar_c0.05 |
| beam2__M3stream__A-m0.05__none__nso0.2 | 29.40 | 28.35 | 48.10 | 54.60 | 19.92 | 14.92 | 32.47 | 32.62 | 32.55 | 211 | 34 | 0 | (new) |
| beam2__M3stream__A-m0.05__M1__none | 29.78 | 28.71 | 48.88 | 49.23 | 19.96 | 14.92 | 32.87 | 30.95 | 31.91 | 233 | 0 | 241 | (new) |
| beam2__M3stream__A-m0.05__M1__nso0.2 | 29.78 | 28.71 | 48.88 | 49.20 | 19.96 | 14.92 | 32.87 | 30.94 | 31.91 | 211 | 34 | 252 | (new) |
| beam2__M3stream__A-m0.075__none__none | 29.40 | 28.35 | 47.61 | 54.75 | 19.92 | 14.92 | 32.31 | 32.67 | 32.49 | 175 | 0 | 0 | (new) |
| beam2__M3stream__A-m0.075__none__nso0.2 | 29.40 | 28.35 | 48.71 | 55.64 | 19.92 | 14.92 | 32.68 | 32.97 | 32.82 | 158 | 23 | 0 | (new) |
| beam2__M3stream__A-m0.075__M1__none | 29.78 | 28.71 | 48.84 | 49.97 | 19.96 | 14.92 | 32.86 | 31.20 | 32.03 | 175 | 0 | 245 | (new) |
| beam2__M3stream__A-m0.075__M1__nso0.2 | 29.78 | 28.71 | 48.84 | 49.93 | 19.96 | 14.92 | 32.86 | 31.18 | 32.02 | 158 | 23 | 258 | (new) |
| beam2__M3stream__A-m0.1__none__none | 29.40 | 28.35 | 48.88 | 55.48 | 19.92 | 14.92 | 32.73 | 32.92 | 32.82 | 132 | 0 | 0 | (new) |
| beam2__M3stream__A-m0.1__none__nso0.2 | 29.40 | 28.35 | 49.83 | 56.15 | 19.92 | 14.92 | 33.05 | 33.14 | 33.09 | 118 | 18 | 0 | (new) |
| beam2__M3stream__A-m0.1__M1__none | 29.78 | 28.71 | 49.03 | 49.94 | 19.96 | 14.92 | 32.92 | 31.19 | 32.05 | 132 | 0 | 248 | (new) |
| beam2__M3stream__A-m0.1__M1__nso0.2 | 29.78 | 28.71 | 49.03 | 49.86 | 19.96 | 14.92 | 32.92 | 31.16 | 32.04 | 118 | 18 | 259 | (new) |
| beam2__M3stream__V2-m0.05__none__none | 29.40 | 28.40 | 49.38 | 54.16 | 19.92 | 14.92 | 32.90 | 32.49 | 32.70 | 235 | 0 | 0 | (new) |
| beam2__M3stream__V2-m0.05__none__nso0.2 | 29.40 | 28.40 | 49.82 | 54.34 | 19.92 | 14.92 | 33.04 | 32.55 | 32.80 | 212 | 35 | 0 | (new) |
| beam2__M3stream__V2-m0.05__M1__none | 29.78 | 28.71 | 49.49 | 49.29 | 19.96 | 14.92 | 33.08 | 30.97 | 32.02 | 235 | 0 | 243 | (new) |
| beam2__M3stream__V2-m0.05__M1__nso0.2 | 29.78 | 28.71 | 49.24 | 49.31 | 19.96 | 14.92 | 33.00 | 30.98 | 31.99 | 212 | 35 | 254 | (new) |
| beam2__M3stream__A-m0.05-all__none__none | 30.29 | 29.43 | 47.96 | 55.25 | 21.73 | 17.38 | 33.33 | 34.02 | 33.67 | 699 | 0 | 0 | (new) |
| beam2__M3stream__A-m0.05-all__M1__none | 30.55 | 29.73 | 49.27 | 49.86 | 21.75 | 17.38 | 33.86 | 32.32 | 33.09 | 699 | 0 | 241 | (new) |

Skipped combinations (40):

- hygiene on the all-segment control (constraint defined for non-overlapped moves; control is one cell): 20 cells
- hygiene without a centroid step (no moves to constrain): 20 cells
