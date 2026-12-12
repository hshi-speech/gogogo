# R3-A — embedder bake-off and re-tests with ERes2Net-aug

Code: `mtasr/ensemble/reattr3.py` (`embed [models]` = GPU caches in `emb/`, `run` = everything else).
Baseline (adopted R2-F): `moss-reattr2__split_A-raw-cos-m0.05` = **34.19 / 36.46 in-sample, LOSO over margins
34.73 / 36.59** (D1 / R1). It is reproduced exactly by `split+A-m0.05` here. All ORACLE quantities (EER, move
accuracy, separability flags) use references and are diagnostics only. LOSO = parameters shared across D1/R1,
each session held out with both devices, ties -> grid order (pre-registered; `reattr_sens.loso_shared`).

## 1. Bake-off (split on ERes2NetV2 unchanged; centroid step with each embedder)
EER = ORACLE pairwise EER on clean-labelled non-overlapped MOSS segments (same segment set for all models,
as in R2-F). Move accuracy = ORACLE share of clean-labelled centroid moves that land on the correct speaker
(R2-F definition). IS = in-sample cpCER with m fixed at 0.05. LOSO = over the margin grid {0, .025, .05, .075, .10}.

| model (ModelScope / HF id) | params | ckpt | dim | EER mean | EER 09-6 D1 / R1 | moves / acc m0.025 | m0.05 | m0.075 | IS m0.05 D1 / R1 | LOSO D1 / R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| **ERes2Net-aug** `iic/speech_eres2net_sv_zh-cn_16k-common` (current) | 55.2 M | 221 MB | 192 | **14.67** | 34.18 / 32.55 | 260 / 75.9 % | 198 / **81.4 %** | 132 / 87.5 % | **34.19 / 36.46** | 34.73 / 36.59 |
| CAM++ zh-en advanced `iic/speech_campplus_sv_zh_en_16k-common_advanced` | 6.8 M | 28 MB | 192 | 15.19 | 34.50 / 32.32 | 269 / 69.2 % | 213 / 74.7 % | 169 / 79.0 % | 34.40 / 36.50 | 34.87 / 36.86 |
| ERes2Net-large 3D-Speaker `iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k` | 29.0 M | 116 MB | 512 | 15.23 | 34.78 / 33.84 | 285 / 61.9 % | 235 / 65.6 % | 181 / 76.5 % | 34.22 / 36.62 | 34.70 / 36.62 |
| ERes2Net-base 200k `iic/speech_eres2net_base_200k_sv_zh-cn_16k-common` | 9.9 M | 40 MB | 512 | 15.27 | 35.46 / 33.29 | 276 / 64.6 % | 209 / 68.0 % | 153 / 78.7 % | 34.28 / **36.42** | 34.82 / **36.51** |
| ERes2NetV2 w24s4ep4 `iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common` | 53.5 M | 215 MB | 192 | 15.29 | 35.41 / 33.48 | 251 / 75.0 % | 199 / 78.8 % | 151 / 79.3 % | 34.28 / 36.49 | 35.40 / 36.89 |
| ERes2Net-base 3D-Speaker `iic/speech_eres2net_base_sv_zh-cn_3dspeaker_16k` | 9.9 M | 40 MB | 512 | 15.41 | 34.06 / 33.99 | 291 / 62.9 % | 223 / 68.8 % | 164 / 78.1 % | 34.44 / 36.67 | 34.81 / 36.86 |
| ERes2NetV2 `iic/speech_eres2netv2_sv_zh-cn_16k-common` (previous) | 17.9 M | 72 MB | 192 | 15.45 | 35.43 / 32.25 | 258 / 67.0 % | 190 / 71.4 % | 142 / 78.6 % | 34.71 / 36.57 | 34.79 / 36.64 |
| CAM++ 3D-Speaker `iic/speech_campplus_sv_zh-cn_3dspeaker_16k` | 7.2 M | 29 MB | 512 | 15.75 | 36.68 / 34.39 | 267 / 58.0 % | 203 / 63.8 % | 152 / 70.7 % | 35.30 / 36.95 | 35.66 / 37.24 |
| ECAPA VoxCeleb (HF) | — | — | 192 | 18.04 | 37.35 / 36.07 | 279 / 64.0 % | 211 / 70.4 % | 164 / 72.4 % | 35.45 / 37.39 | 35.59 / 37.47 |
| WeSpeaker ResNet34-LM VoxCeleb (HF) | — | — | 256 | 18.23 | 38.76 / 36.11 | 299 / 64.4 % | 228 / 75.3 % | 163 / 77.2 % | 34.59 / 36.72 | 35.49 / 37.03 |
| CAM++ zh common `iic/speech_campplus_sv_zh-cn_16k-common` | 6.8 M | 28 MB | 192 | 18.57 | 38.77 / 36.59 | 272 / 67.0 % | 206 / 70.0 % | 140 / 75.4 % | 34.68 / 36.71 | 34.87 / 37.08 |

Per-recording cpCER at m0.05 for every model: `results.csv` (rows "system(bake-off, not written)").
The two best by EER (ERes2Net-aug, CAM++ zh-en advanced) are in the table. The second one goes through the re-tests below.

**Pre-stated rule** (replace only if lower mean EER AND higher move accuracy at m0.05 AND fixed-m0.05 cpCER
<= current on both devices): **no model qualifies**. ERes2Net-aug has the lowest mean EER and the highest move
accuracy at every margin. The only candidate with lower in-sample R1 (ERes2Net-base 200k, 36.42) fails EER,
accuracy and D1. Five of the six new checkpoints beat ERes2NetV2 on D1 at m0.05 (34.22–34.44 vs 34.71); CAM++ 3D-Speaker is
the exception. On R1 they are mixed (36.42–36.67 vs 36.57). None beats ERes2Net-aug on more than one criterion.
**ERes2Net-aug stays.**

## 2. Re-tests (ERes2Net-aug = A; CAM++ zh-en adv = Czhen as the best new model by EER)
MEAN cpCER %, D1 / R1. Baseline 34.19 / 36.46, LOSO 34.73 / 36.59.

| family | in-sample best (joint mean) | IS D1 / R1 | LOSO D1 / R1 |
|---|---|---|---|
| A: margins only (reference) | split+A-m0 | 33.21 / 36.53 | 34.73 / 36.59 |
| A (a) all segments, alone | split+A-m0.05-allseg(ovl m0.2) | 34.54 / 36.95 | 34.54 / 36.95 |
| A (a) all segments + margin-only configs | split+A-m0 | 33.21 / 36.53 | 34.73 / 36.59 |
| A (b) vestigial 0.5/1/2 % × split emb E/A × m | split[A,v0.5%]+A-m0.025 | 33.26 / 36.49 | 34.72 / 36.56 |
| A (c) gated merge only (no split) | nosplit+merge[A,sil>=0.4,t0.5] | 38.72 / 35.85 | 39.40 / 37.84 |
| A (c) hybrid split → gated merge → centroid | split+merge[A,sil>=0.2,t0.7]+A-m0 | 33.21 / **34.40** | **38.55** / 35.19 |
| Czhen: margins only | split+Czhen-m0 | 33.97 / 36.51 | 34.87 / 36.86 |
| Czhen (a) all segments | split+Czhen-m0.05-allseg(ovl m0.2) | 35.10 / 37.29 | 35.10 / 37.29 |
| Czhen (b) vestigial | split[E,v0.5%]+Czhen-m0.025 | 34.13 / 36.48 | 34.66 / 36.64 |
| Czhen (c) hybrid | split+merge[Czhen,sil>=0.1,t0.7]+Czhen-m0 | 33.97 / 34.34 | 38.34 / 37.82 |
| POST HOC, not eligible: A (c) hybrid with conservative tie-break (largest gate s first, as R1b-T2 consTB) | — | — | 34.20 / 34.50 |

**(a) Moves on all segments are still negative.** Overlapped segments use their full-segment embedding when they have
< 0.6 s of non-overlapped speech; centroids stay non-overlapped. With uniform m0.05 there are 735 moves, 514 of
them overlapped. That gives 34.99 / 37.83 and hurts 20260915-6 by +1.8 / +1.6. The stricter overlapped margins
help monotonically (ovl m0.10 → 34.63 / 37.44; ovl m0.20 with clean m0.05 → 34.54 / 36.95), but every all-segment
config is worse than the clean-only baseline on 20260909-1 and 20260915-6. The ORACLE accuracy of the overlapped
moves looks high (73 % at m0.05, 93–100 % at m ≥ 0.15). But it is measured only on the few overlapped segments
with a clean reference label (e.g. 68 of 514). Moving a mixed segment drags the other speaker's words with it,
so cpCER rises even when the label is "right".

**(b) Vestigial threshold:** 0.5 % and 1 % are identical. 2 % drops real speakers on 20260909-1_D1 (+3.7) and
20260915-6_D1 (+2.3). Splitting on ERes2Net-aug instead of ERes2NetV2 changes only two recordings: 20260909-6_D1
(52.58 → 52.04) and 20260909-1_R1 (32.72 → 32.98). LOSO 34.72 / 36.56 is the baseline within 0.03.

**(c) Gated merge on ERes2Net-aug embeddings.** Separability of the post-split labels, from `separability.csv`
(sil = cosine silhouette; ORACLE = whether the closest pair is the same reference speaker):

| recording | sil E / A | closest pair | centroid cos E / A | 2nd-closest cos E / A | ORACLE closest same ref? |
|---|---|---|---|---|---|
| 20260909-1_D1 | 0.359 / 0.373 | S01-S04 | 0.672 / 0.645 | 0.509 / 0.522 | no (P013 / P012) |
| 20260909-1_R1 | 0.360 / 0.360 | S03-S04 | 0.790 / 0.791 | 0.610 / 0.610 | **yes** (P010 / P010: the vestigial split cut P010 in two, F9) |
| 20260909-6_D1 | 0.091 / 0.101 | S01-S04 | 0.860 / 0.864 | 0.817 / 0.802 | no |
| 20260909-6_R1 | 0.075 / 0.077 | S02-S03 | 0.858 / 0.856 | 0.841 / 0.836 | yes, but both impure (P016 35 % / 38 %) |
| 20260915-6_D1 | 0.528 / 0.544 | S01-S02 | 0.464 / 0.463 | 0.442 / 0.413 | no |
| 20260915-6_R1 | 0.547 / 0.564 | S03-S05 | 0.837 / 0.824 | 0.499 / 0.482 | **yes** (P013 / P013, the over-split) |

Per-pair cosines with ORACLE dominant speakers for every pair: `separability_pairs_ORACLE.csv`.
ERes2Net-aug does **not** separate the over-split more clearly than ERes2NetV2.
- On the separable recordings, the same-speaker closest pairs sit at 0.79–0.82 and the different-speaker ones at
  ≤ 0.65. That leaves a band of 0.146 with A and 0.118 with E (t = 0.7 works for both).
- Silhouette still splits the hard session (0.08–0.10) from the rest (≥ 0.36) by the same margin.
- In-sample the hybrid with sil ≥ 0.2–0.3, t 0.7 merges exactly the two same-speaker pairs (20260909-1_R1 S04→S03,
  20260915-6_R1 S05→S03). That gives 34.19 / 34.39 at m0.05 (R1 −2.07: 20260915-6_R1 20.96 → 14.97, 20260909-1_R1
  32.72 → 32.52).
- **LOSO with the pre-registered grid order fails exactly as F11.** With 20260909-6 held out, the two training
  sessions are both separable, so every gate s ∈ [0, 0.3] ties, and grid order picks s = 0. The held-out session
  then gets merged: 20260909-6_D1 61.77, LOSO 38.55 / 35.19.
- The conservative tie-break (post hoc, chosen in R1b-T2) would give 34.20 / 34.50. That repeats the R1b-T2
  finding: plausible mechanism, threshold identified by 1–2 recordings, not adoptable under the pre-registered
  protocol.

## 3. Per recording (cpCER %)
| system | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_R1 | D1 | R1 |
|---|---|---|---|---|---|
| baseline split+A-m0.05 | 52.58 | 55.69 | 20.96 | 34.19 | 36.46 |
| split+Czhen-m0.05 | 53.14 | 55.66 | 21.00 | 34.40 | 36.50 |
| split+B200k-m0.05 | 52.76 | 55.58 | 20.96 | 34.28 | 36.42 |
| split+L3D-m0.05 | 52.61 | 56.04 | 21.09 | 34.22 | 36.62 |
| A allseg (ovl m0.2) | 52.58 | 55.62 | 22.11 | 34.54 | 36.95 |
| A split[A,v0.5%] m0.05 | 52.04 | 55.69 | 20.96 | 34.01 | 36.54 |
| A hybrid sil>=0.2 t0.7 m0.05 (in-sample) | 52.58 | 55.69 | **14.97** | 34.19 | 34.39 |
| LOSO A hybrid (pre-registered) | 61.77 | 58.00 | 14.97 | 38.55 | 35.19 |
| LOSO A vest | 54.15 | 55.82 | 20.96 | 34.72 | 36.56 |
| ORACLE best re-test config per recording | 49.61 | 55.47 | 14.97 | 33.18 | 34.31 |

## 4. Verdict
- **Bake-off:** under the pre-stated rule no checkpoint replaces ERes2Net-aug. It is best on mean EER and on
  move accuracy at every margin, and no other model has fixed-m0.05 cpCER ≤ it on both devices.
- **Re-tests:** none beats the baseline under LOSO by more than noise. (a) is negative; (b) is null (LOSO 34.72 / 36.56).
  (c) is the only large in-sample effect (R1 −2.07 from 20260915-6_R1), but it still fails the pre-registered
  LOSO (38.55 / 35.19) because 3 sessions cannot identify the gate threshold. ERes2Net-aug does not make the gate
  more decisive.
- **Recommendation:** keep `moss-reattr2__split_A-raw-cos-m0.05`. The merge question needs either a gate fixed
  a priori (e.g. from the embedder's published verification threshold) or more sessions, not more tuning on these three.

## 5. Compute
GPU (shared; 26.3 GB in use by other jobs at start, ≥ 6 GB free, per-process cap 3 GB): 6 checkpoints × 6
recordings, 87–111 s each incl. load, peaks 0.2–1.6 GB, ≈ 10 min total. Downloads (ModelScope, faster than
expected): 39 + 26 + 10 + 15 + 332 + 267 s ≈ 11.5 min (≈ 480 MB). CPU: run 3.4 min (bake-off 11 models × 5
margins + 279 re-test configs, scoring, ORACLE).

## Files
`bakeoff.csv`, `ORACLE_eer.csv`, `retest_grid.csv` (every re-test config: per recording, moves, overlapped moves,
ORACLE accuracy, merges performed), `loso_cv.csv`, `loso_selection.csv`, `separability.csv`,
`separability_pairs_ORACLE.csv`, `results.csv` (type system / LOSO / ORACLE / bake-off), `meta.json`,
`emb/<model>/{<rec>.npz, model_info.json}`, `emb/walltime.json`. Hyps: `hyps/moss-reattr3__*` (22 dirs: LOSO composites
`loso-<emb>-<family>` + in-sample bests).

## R3-C — no-self-overlap constraint on the adopted pipeline (parameter-free; CPU 12 s)
Code: `reattr3.r3c()` (`.venv/bin/python -m mtasr.ensemble.reattr3 r3c`). Tables are in `noselfovl_grid.csv`,
`noselfovl_loso.csv`, `noselfovl_diag_ORACLE.csv` and `noselfovl_split.csv`.
- **Self-overlap** = the sum, over pairs of segments with the same label, of their time overlap. MOSS has 43.2 s
  of it (20260909-6_R1 alone has 25.8 s); the adopted system has 59.9 s.
- **(a) Centroid step:** a segment may not move to speaker y if y already has a segment overlapping it by more
  than tol (0.2 s or 0 s). The check uses the labels as updated so far, in segment order. If the best centroid is
  blocked, the next-best is tried, but only if it also beats the own centroid by the margin; otherwise the segment
  keeps its label.
- **(b) Split:** sub-speaker segments that overlap a parent-speaker segment by more than tol are resolved pair by
  pair. The segment with the weaker sub-centroid margin joins its partner's half and is then left there (frozen).

| config | 09-1_D1 | 09-1_R1 | 09-6_D1 | 09-6_R1 | 15-6_D1 | 15-6_R1 | D1 | R1 | moves | ORACLE acc | blocked | self-ovl s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split+A m0.025 | 29.77 | 32.82 | 50.74 | 55.59 | 20.23 | 20.96 | 33.58 | 36.46 | 260 | 75.9 % | 0 | 62.5 |
| + noselfovl 0.2 | 29.77 | 32.72 | 51.34 | 55.56 | 20.23 | 20.96 | 33.78 | 36.41 | 227 | 75.9 % | 48 | 38.6 |
| + noselfovl 0 | 29.77 | 32.68 | 51.87 | 55.69 | 20.23 | 20.96 | 33.96 | 36.44 | 210 | 71.3 % | 74 | 35.6 |
| **split+A m0.05 (adopted)** | 29.77 | 32.72 | 52.58 | 55.69 | 20.23 | 20.96 | **34.19** | **36.46** | 198 | 81.4 % | 0 | 59.9 |
| **+ noselfovl 0.2** (`hyps/moss-reattr3__split_A-m0.05-noselfovl`) | 29.77 | 32.72 | 52.92 | 55.63 | 20.23 | 20.96 | 34.31 | 36.44 | 172 | 80.6 % | 34 | 40.2 |
| + noselfovl 0 | 29.77 | 32.68 | 53.36 | 55.90 | 20.23 | 20.96 | 34.45 | 36.51 | 152 | 77.4 % | 57 | 37.4 |
| + constraint in split too (0.2) | 29.77 | 32.72 | 53.11 | 55.63 | 20.23 | 20.96 | 34.37 | 36.44 | 175 | 78.8 % | 35 | 40.8 |
| split+A m0.075 | 29.77 | 32.72 | 54.15 | 55.82 | 20.23 | 20.92 | 34.72 | 36.49 | 132 | 87.5 % | 0 | 54.6 |
| + noselfovl 0.2 | 29.77 | 32.72 | 54.35 | 56.08 | 20.23 | 20.92 | 34.78 | 36.57 | 113 | 86.7 % | 22 | 41.1 |
| + noselfovl 0 | 29.77 | 32.68 | 54.90 | 56.46 | 20.23 | 20.92 | 34.97 | 36.69 | 100 | 82.5 % | 38 | 39.2 |

LOSO over margins {0, .025, .05, .075, .10}, shared D1/R1:

| family | LOSO D1 | LOSO R1 | self-ovl s |
|---|---|---|---|
| no constraint (reference) | 34.73 | 36.59 | 55.0 |
| noselfovl 0.2 (`hyps/moss-reattr3__loso-A-noselfovl`) | 34.82 | 36.63 | 41.1 |
| noselfovl 0 | 34.97 | 36.75 | 39.2 |
| constraint in split + centroid, 0.2 | 34.73 | 36.59 | 40.8 |
| constraint in split + centroid, 0 | 34.92 | 36.75 | 39.1 |

**(b) Split.** The split fires on two recordings. On 20260909-1_R1 (S03 → S04) the halves never overlap, so
nothing changes. On 20260909-6_D1 (S02) there are 5 cross-overlapping pairs at tol 0.2 (7 at tol 0): 6 (8)
segments are reassigned, with no cross-overlap left. After the centroid step that gives 53.11 vs 52.92 with the
centroid constraint alone.

**(c) Diagnostic (ORACLE) on the adopted system's moves.**
- **m0.05:** 34 of 198 moves create self-overlap > 0.2 s (55 create any self-overlap). On clean-labelled
  segments their ORACLE accuracy is 83 % (5 of 6) and 92 % (11 of 12), against 81 % and 79 % for the other moves.
- **m0.025 / m0.075:** 67 % vs 77 % and 80 % vs 88 % at tol 0.2.
- **Reading:** the moves that create self-overlap are not clearly less accurate, but the clean-label subsets are
  tiny (5–17 segments). These moves happen mostly on 20260909-6_R1, where self-overlap goes 25.8 s → 40.5 s.

**Verdict (pre-stated rule: adopt only if cpCER is ≤ current on both devices, in-sample AND LOSO): not adopted.**
At m0.05 with tol 0.2: in-sample 34.31 / 36.44 (D1 +0.12, R1 −0.02); LOSO 34.82 / 36.63 (+0.09 / +0.04). The
constraint is a pure hygiene option: it removes 20 s of same-speaker self-overlap (59.9 → 40.2 s, below MOSS's
43.2 s) for about +0.1 pp D1. Use it only if a time-constrained scorer is used.
