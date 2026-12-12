# Pipeline-stage factorial — pre-registration (written 2026-12-12 before any factorial cell was scored)

Adopted best: `moss-diarg__nemotron3__beam2__M3-diar+c0.05` = 32.44 / 32.33 (D1 / R1; LOSO identical).

## Design (fixed; no option added after results)
Stages, applied in this order on cached inputs (no training, CPU only, D1/R1 processed independently, one
parameter set shared by both tracks):
1. decode: `greedy` = `moss_transcribe_diarize`, `beam2` = `moss__beam2` (segments + text + raw labels).
2. count: `none`; `vsplit` = reattr2 vestigial split (ERes2NetV2, < 1 % chars); `M3` = diar_guided M3 split/merge,
   mode diar, Nemotron-3 offline thr 0.5, no post step; `M3t0.4` = same with thr 0.4; `M3stream` = Nemotron-3 streaming thr 0.5.
3. centroid (non-overlapped segments, >= 0.6 s): `none`; `A-m{0,0.025,0.05,0.075,0.1}` = ERes2Net-aug raw cosine;
   `V2-m0.05` = ERes2NetV2 raw cosine; control `A-m0.05-all` = ERes2Net-aug m0.05 on all segments (reattr3 allseg).
4. relabel: `none`; `M1` = diar_guided M1-nonovl-s0.5-d0.1-new30s with Nemotron-3 offline thr 0.5 (fixed source for every cell).
5. hygiene: `none`; `nso0.2` = reattr3 no-self-overlap constraint on the centroid moves, tol 0.2 s.
Skipped as meaningless: hygiene with centroid `none` (no centroid moves to constrain) and hygiene with the
all-segment control (the reattr3 constraint is defined for the non-overlapped move set only; the control is one cell).
Cells: 2 decodes x 5 counts x (2 [centroid none x relabel] + 6 x 2 x 2 + 2 [control x relabel]) = 280.

## Selection / estimation
- criterion: mean cpCER over the 4 (LOSO) or 6 (in-sample) recordings, D1 and R1 pooled, ties -> grid order
  (decode, count, centroid, relabel, hygiene in the order above). `reattr_sens.loso_shared`.
- LOSO over the whole factorial (280 cells) = the honest estimate; per-fold choice reported.
- Pre-specified small LOSO families:
  F-margin: beam2 + M3 + A-m{0,...,0.1} + relabel none + hygiene none (5 cells)
  F-count: beam2 + {5 count options} + A-m0.05 + none + none (5)
  F-decode×count: {greedy, beam2} x {5 counts} + A-m0.05 + none + none (10)
  F-embedder: beam2 + M3 + {none, A-m0.05, V2-m0.05, A-m0.05-all} + none + none (4)
  F-relabel: beam2 + M3 + A-m0.05 + {none, M1} + none (2)
  F-hygiene: beam2 + M3 + A-m0.05 + none + {none, nso0.2} (2)
  F-beam2-all: all 140 beam2 cells; F-greedy-all: all 140 greedy cells
- selection bias = (in-sample best cell, mean of D1/R1) minus (factorial LOSO composite).

## Adoption rule
Let C* be the in-sample best cell of the factorial (criterion above, all 6 recordings). C* replaces the adopted
best only if (a) the whole-factorial LOSO estimate is <= 32.44 on D1 AND <= 32.33 on R1, and (b) no recording is
worse than the adopted best by > 0.3 pp, checked both on the LOSO composite (out-of-fold per-recording cpCER) and
on C* in-sample. If C* is the adopted best (same labels), the verdict is "no change". Otherwise: not adopted.

## Reproduction gate (stop if failed, tolerance 0.005 pp on the device means)
greedy+vsplit+A-m0.05+none+none = 34.19 / 36.46; beam2 same = 34.09 / 35.84; beam2+M3+A-m0.05+none+none = 32.44 / 32.33.
Extra consistency checks (reported, not gating): beam2+M3+A-m0.05+M1+none = R4-F M3>M1 32.90 / 30.95;
greedy+vsplit+A-m0.05+none+nso0.2 = R3-C 34.31 / 36.44; greedy+vsplit+A-m0.05-all = R3-A 34.54 / 36.50.

Erratum (before the factorial run, after the 6-cell smoke test): the consistency reference for the all-segment
control was mis-cited as 34.54 / 36.50; the R3-A row with ovl margin 0.05 (= the pre-registered control) is
`retest_grid.csv` `split+A-m0.05-allseg(ovl m0.05)` = 34.99 / 37.83 (34.54 is ovl m0.2). The control cell itself is unchanged.
Smoke test: the three gate cells and R4-F M3>M1 / R3-C reproduce exactly.
