# R16 — deletion-focused rule on S (A) and a soft attribution posterior (B)

## Verdict

| part | family | LOSO D1 | LOSO R1 | target | worst recording | rule |
|---|---|---|---|---|---|---|
| R16-A | 6 deletion configs (all pass the 0.55 dev gate; every fold picks `N-k4`) — `hyps/moss-r16a__loso` | **31.13** (−0.16) | **31.56** (+0.02) | ≤ 31.29 / 31.54 | **+0.76** (20260909-1_R1) | **FAIL** (R1 by 0.02; per-recording guard by 0.46) |
| R16-B | soft posterior, 8 configs (stage 3) — `hyps/moss-r16b__loso-P` | 32.80 (+0.36) | **31.40** (−0.93) | ≤ 32.44 / 32.33 | +0.90 (20260909-6_D1) | **FAIL** at stage 3 → no full-pipeline run |

Nothing is adopted. The adopted best stays `hyps/moss-r14a__V7-F2-w3` (31.27 / 31.49; LOSO 31.29 / 31.54). All system
numbers are in-sample unless marked LOSO, and were re-scored with `scripts/score_systems.py` (`scored/a`, `scored/b`;
identical to the module's `p2score` numbers). Logs: `logs/phase2/r16a.log`, `r16a_diag.log`, `r16b.log`, `r16*_scored.log`.

## Reading

1. **The dev gate for deletions is biased, and that is the main finding of R16-A.** All six configs pass the
   pre-registered precision gate (0.66–0.78 pooled). Yet the four run-based configs lose 1.3–2.8 pp per track (up to
   +5.7 on 20260909-1_R1), and the implied system-level precision of the same deletions is only 0.35–0.51. The
   R12-A precision metric is a semiglobal edit distance against the own-speaker reference in [start−1, end+1]. That
   target lets the reference start and end anywhere, so deleting a *correct* character at either end of a segment
   costs nothing. 43–62 % of the extra deletions fall within two characters of a segment edge. Against a full
   Levenshtein target in [start, end], the precision drops to 0.43–0.64 (post-hoc diagnostic, no selection). The same
   metric produced R12-A's claim that "agreed deletions are precise at every support level (0.52–0.76)", so that claim
   is inflated for deletions. Substitutions are not affected this way. Future gates for deletion or trimming operations should use the
   full-Levenshtein target or a system-level Δ. In R12-A / R14-A, deletions passed only inside a ROVER with MOSS at weight
   3, which kept them few. The adopted system's net gain is measured by cpCER and stands.
2. **"Unsupported by the voters" does not locate MOSS's leaked characters.** On S the voters have high deletion rates
   themselves (FireRed / Qwen3 segment CER 57–61 % on all of S, VibeVoice absent on 43 %; R14-A), so ≥ 3–4 of 6–7 voters missing a
   character is common for real speech. Every D config cuts insertions by only 1.1–2.1 pp per track and raises
   deletions by 4.7–7.9 pp (e.g. D-k3-r1 R1: I 4.1 → 2.4, D 11.9 → 19.8). Adding a run-length condition raises dev precision a
   little but stays strongly negative at system level.
3. **The Nemotron-inactive condition is what makes deletions useful, and only on the hard session.** N-k3 / N-k4 delete
   980–1,270 characters, mostly on 20260909-6 (583–747). There they help both devices: −0.83 D1 and −0.60 / −0.63 R1,
   with insertions 8.8 → 7.4–7.8 (D1) and 7.2 → 5.2–5.5 (R1). System-level precision on 20260909-6 is 0.55–0.65. On 20260909-1
   they hurt (+0.28…+1.23; system-level precision 0.32–0.42), and on 20260915-6 they are roughly neutral (+0.03…+0.19).
   N-k4 is chosen in every fold. Its LOSO is 31.13 / 31.56: the D1 gain is real (−0.16), but R1 misses by 0.02 and the
   per-recording guard fails by a wide margin (20260909-1_R1 +0.76). Time-proportional character placement is crude.
   On 20260909-1, which has short turns and backchannels, Nemotron's own-speaker inactivity often marks real speech
   that MOSS placed slightly off in time.
4. **R16-B: the soft posterior does what it was meant to on its target, and costs the same amount on its twin.** On
   20260909-6_R1 it adds 125–149 moves to the adopted step's 111 (Nemotron share supports moves the centroid margin alone
   rejects; ORACLE clean-label accuracy 0.78–0.83 vs 0.66; the labels they replace are right 0.36–0.38). Stage-3 cpCER
   there falls from 53.82 to **49.86–50.70** (−3.1…−4.0), which is better than the adopted full system's 52.29 on that
   recording. So the 20260909-6_R1 substitutions are partly reachable. But the same rule on 20260909-6_D1 removes 42–48
   of the adopted step's moves and adds 33–43 less accurate ones (clean 0.72–0.73 vs 0.77) → +0.90…+1.24. It also costs
   +0.18…+0.60 on 20260909-1. Every config is worse than the baseline on D1 in-sample (32.80–32.99 vs 32.44). LOSO P =
   32.80 / 31.40 (folds: b0.5-c0-t0.1 / b0.5-c0-t0.05 / b0.5-c0-t0.1) and fails the D1 bound and the per-recording guard.
   The 9-config family including the baseline (32.50 / 32.48) fails on both tracks, because the 20260909-6 fold picks the
   baseline. This is F31 / F33 again: on 20260909-6 Nemotron is right on R1 and wrong on D1, and no reference-free signal
   used here separates the two devices. Under the protocol, a per-device choice would be cross-device tuning.
5. **c is a hysteresis, as pre-stated.** With "own label" = the label entering the step, c only shifts the threshold:
   `P-b*-c0-t0.1` and `P-b*-c0.05-t0.05` give identical labels and scores, so there are 6 distinct rules. Larger effective
   thresholds trade a few moves for accuracy (0.77 → 0.81 clean) without changing the D1 / R1 split.
6. **Full pipeline.** No R16-B family passed stage 3, so stages 4–5 were not propagated and no GPU question arises. Since
   R16-B moves only non-overlapped segments, S labels are unchanged by construction. A stage-4/5 run of the best R1
   config would still need the TSE-enrolment check of the PREREG; it was not run because the gate failed.


## R16-A — deletion-focused rule on S after the adopted fusion

Reproduction check: the slot-level re-implementation of V7-F2-w3 differs from `moss-r14a__V7-F2-w3` on 0 segments.

### Dev (ORACLE): extra deletions per recording and their precision (pre-registered definition)

precision = (changed − net) / (2·changed), net = Δ semiglobal edit distance vs the own-speaker reference in [start−1, end+1] (R12-A definition); gate pooled ≥ 0.55.

| cfg | del 0909-1_D1 | del 0909-1_R1 | del 0909-6_D1 | del 0909-6_R1 | del 0915-6_D1 | del 0915-6_R1 | prec 0909-1_D1 | prec 0909-1_R1 | prec 0909-6_D1 | prec 0909-6_R1 | prec 0915-6_D1 | prec 0915-6_R1 | prec pooled | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D-k3-r1 | 916 | 945 | 863 | 965 | 446 | 320 | 0.59 | 0.58 | 0.76 | 0.78 | 0.56 | 0.61 | 0.66 | PASS |
| D-k3-r2 | 780 | 775 | 761 | 846 | 355 | 255 | 0.60 | 0.60 | 0.76 | 0.79 | 0.62 | 0.68 | 0.68 | PASS |
| D-k4-r1 | 733 | 729 | 649 | 740 | 327 | 229 | 0.61 | 0.59 | 0.78 | 0.80 | 0.61 | 0.68 | 0.69 | PASS |
| D-k4-r2 | 592 | 575 | 553 | 620 | 253 | 172 | 0.64 | 0.61 | 0.80 | 0.81 | 0.67 | 0.77 | 0.71 | PASS |
| N-k3 | 176 | 253 | 252 | 495 | 46 | 48 | 0.60 | 0.63 | 0.84 | 0.85 | 0.54 | 0.57 | 0.75 | PASS |
| N-k4 | 138 | 190 | 201 | 382 | 35 | 34 | 0.66 | 0.67 | 0.86 | 0.87 | 0.56 | 0.68 | 0.78 | PASS |

Split of the `D-k3-r1` deletions by number of unsupporting voters u and by number of present voters (pooled, same definition):

| subset | changed | net | prec |
|---|---|---|---|
| D-k3-r1 deletions with u = 3 | 1048 | 44 | 0.48 |
| D-k3-r1 deletions with u = 4 | 989 | -158 | 0.58 |
| D-k3-r1 deletions with u = 5 | 825 | -159 | 0.60 |
| D-k3-r1 deletions with u = 6 | 1017 | -425 | 0.71 |
| D-k3-r1 deletions with u = 7 | 576 | -227 | 0.70 |
| D-k3-r1 deletions with npres = 6 | 1409 | -833 | 0.80 |
| D-k3-r1 deletions with npres = 7 | 3046 | -601 | 0.60 |

### Post-hoc diagnostic (ORACLE; not a config, no selection): why the gate let everything through

Same deletions, precision under other targets: semiglobal vs [start, end]; full Levenshtein vs the own-speaker reference in [start, end] (no free prefix / suffix); and the system-level precision implied by the cpCER change, (deleted − Δerrors) / (2·deleted) with Δerrors = ΔcpCER · |ref|. edge_share = share of deletions within the first / last 2 characters of a segment.

| cfg | deleted | edge_share | prec_semiglobal_ctx1 | prec_semiglobal_ctx0 | prec_levenshtein_ctx0 | prec_system_level | sys 0909-1_D1 | sys 0909-1_R1 | sys 0909-6_D1 | sys 0909-6_R1 | sys 0915-6_D1 | sys 0915-6_R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D-k3-r1 | 4455 | 0.43 | 0.66 | 0.69 | 0.43 | 0.35 | 0.29 | 0.27 | 0.47 | 0.48 | 0.22 | 0.26 |
| D-k3-r2 | 3772 | 0.44 | 0.68 | 0.71 | 0.43 | 0.35 | 0.28 | 0.27 | 0.47 | 0.48 | 0.23 | 0.27 |
| D-k4-r1 | 3407 | 0.44 | 0.69 | 0.71 | 0.47 | 0.39 | 0.32 | 0.30 | 0.52 | 0.50 | 0.27 | 0.33 |
| D-k4-r2 | 2765 | 0.45 | 0.71 | 0.74 | 0.47 | 0.39 | 0.31 | 0.29 | 0.52 | 0.50 | 0.28 | 0.34 |
| N-k3 | 1270 | 0.60 | 0.75 | 0.78 | 0.60 | 0.48 | 0.38 | 0.32 | 0.62 | 0.55 | 0.30 | 0.34 |
| N-k4 | 980 | 0.62 | 0.78 | 0.81 | 0.64 | 0.51 | 0.42 | 0.35 | 0.65 | 0.56 | 0.30 | 0.46 |

### System scores (cpCER %, Δ vs adopted best per recording)

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-r16a__D-k3-r1 | in-sample | 34.09 | 34.11 | 33.51 (+5.21) | 32.93 (+5.70) | 47.43 (+0.65) | 52.83 (+0.53) | 21.33 (+2.62) | 16.58 (+1.63) | 5.70 | - |
| moss-r16a__D-k3-r2 | in-sample | 33.67 | 33.65 | 32.89 (+4.58) | 32.07 (+4.83) | 47.38 (+0.60) | 52.70 (+0.41) | 20.74 (+2.03) | 16.18 (+1.24) | 4.83 | - |
| moss-r16a__D-k4-r1 | in-sample | 32.85 | 33.03 | 31.84 (+3.53) | 31.08 (+3.85) | 46.43 (-0.35) | 52.21 (-0.08) | 20.30 (+1.59) | 15.78 (+0.84) | 3.85 | - |
| moss-r16a__D-k4-r2 | in-sample | 32.53 | 32.75 | 31.23 (+2.92) | 30.39 (+3.16) | 46.47 (-0.31) | 52.32 (+0.03) | 19.89 (+1.18) | 15.54 (+0.59) | 3.16 | - |
| moss-r16a__N-k3 | in-sample | 31.23 | 31.75 | 28.85 (+0.54) | 28.47 (+1.23) | 45.95 (-0.83) | 51.67 (-0.63) | 18.90 (+0.19) | 15.11 (+0.16) | 1.23 | - |
| moss-r16a__N-k4 | in-sample | 31.13 | 31.56 | 28.59 (+0.28) | 27.99 (+0.76) | 45.95 (-0.83) | 51.70 (-0.60) | 18.86 (+0.15) | 14.98 (+0.03) | 0.76 | - |
| moss-r16a__loso | LOSO-primary | 31.13 | 31.56 | 28.59 (+0.28) | 27.99 (+0.76) | 45.95 (-0.83) | 51.70 (-0.60) | 18.86 (+0.15) | 14.98 (+0.03) | 0.76 | 20260909-1:N-k4 20260909-6:N-k4 20260915-6:N-k4 |
| moss-r16a__loso-with-adopted | LOSO-with-adopted | 31.41 | 31.75 | 28.59 (+0.28) | 27.99 (+0.76) | 46.78 (+0.00) | 52.29 (+0.00) | 18.86 (+0.15) | 14.98 (+0.03) | 0.76 | 20260909-1:N-k4 20260909-6:adopted 20260915-6:N-k4 |
| moss-r14a__V7-F2-w3 | adopted | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | - |

S / I / D rates per recording (% of reference characters):

| system | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 |
|---|---|---|---|---|---|---|
| moss-r16a__D-k3-r1 | 11.6 / 2.2 / 19.8 | 10.6 / 2.1 / 20.3 | 17.3 / 4.4 / 25.7 | 21.6 / 3.8 / 27.4 | 5.3 / 1.1 / 14.9 | 3.7 / 1.2 / 11.7 |
| moss-r16a__D-k3-r2 | 12.1 / 2.5 / 18.3 | 11.2 / 2.5 / 18.4 | 17.1 / 5.2 / 25.1 | 22.5 / 4.1 / 26.1 | 5.4 / 1.2 / 14.0 | 3.8 / 1.3 / 11.1 |
| moss-r16a__D-k4-r1 | 12.0 / 2.3 / 17.5 | 11.1 / 2.3 / 17.6 | 16.9 / 5.5 / 24.0 | 23.0 / 4.3 / 24.9 | 5.4 / 1.2 / 13.7 | 3.8 / 1.2 / 10.8 |
| moss-r16a__D-k4-r2 | 12.4 / 2.8 / 16.1 | 11.8 / 2.7 / 15.9 | 17.2 / 6.1 / 23.2 | 23.3 / 5.0 / 24.0 | 5.6 / 1.3 / 13.0 | 3.9 / 1.3 / 10.3 |
| moss-r16a__N-k3 | 14.9 / 3.1 / 10.9 | 13.3 / 3.1 / 12.1 | 18.0 / 7.4 / 20.5 | 24.1 / 5.2 / 22.4 | 6.5 / 1.4 / 11.0 | 4.7 / 1.4 / 9.0 |
| moss-r16a__N-k4 | 15.0 / 3.2 / 10.5 | 13.5 / 3.2 / 11.3 | 17.9 / 7.8 / 20.2 | 25.0 / 5.5 / 21.2 | 6.5 / 1.4 / 10.9 | 4.7 / 1.4 / 8.9 |
| moss-r16a__loso | 15.0 / 3.2 / 10.5 | 13.5 / 3.2 / 11.3 | 17.9 / 7.8 / 20.2 | 25.0 / 5.5 / 21.2 | 6.5 / 1.4 / 10.9 | 4.7 / 1.4 / 8.9 |
| moss-r16a__loso-with-adopted | 15.0 / 3.2 / 10.5 | 13.5 / 3.2 / 11.3 | 19.6 / 8.8 / 18.4 | 27.3 / 7.2 / 17.7 | 6.5 / 1.4 / 10.9 | 4.7 / 1.4 / 8.9 |
| moss-r14a__V7-F2-w3 | 15.5 / 3.7 / 9.1 | 14.4 / 3.6 / 9.2 | 19.6 / 8.8 / 18.4 | 27.3 / 7.2 / 17.7 | 6.7 / 1.5 / 10.5 | 4.8 / 1.5 / 8.6 |

- **Rule (primary family)**: LOSO D1 31.13 / R1 31.56 vs 31.29 / 31.54, worst recording +0.76 pp → **FAIL**
- **Rule (with-adopted family)**: LOSO D1 31.41 / R1 31.75 vs 31.29 / 31.54, worst recording +0.76 pp → **FAIL** (secondary, information only)

## R16-B — soft attribution posterior (stage 3)

Reproduction check passed: this module's score with a = 1, b = 0, c = 0 and strict margin 0.05 equals the labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05` on all 6 recordings.

### Moves vs L3 and ORACLE move accuracy (dev)

acc_clean = moved segments with a clean reference label whose new label's dominant ref speaker equals it (old = same for the pre-move label); acc_dom = all moved segments, new label's dominant ref speaker == the segment's time-dominant ref speaker. vs base: moves added / removed relative to the adopted centroid step.

All 6 recordings:

| config | moves | vs_base_added | vs_base_removed | moves_clean | acc_clean | acc_clean_old | moves_dom | acc_dom | acc_dom_old |
|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 235 | 0 | 0 | 81 | 0.74 | 0.14 | 226 | 0.60 | 0.13 |
| P-b0.5-c0-t0.05 | 320 | 182 | 97 | 106 | 0.77 | 0.27 | 313 | 0.59 | 0.23 |
| P-b0.5-c0-t0.1 | 300 | 175 | 110 | 101 | 0.79 | 0.27 | 293 | 0.61 | 0.23 |
| P-b0.5-c0.05-t0.05 | 300 | 175 | 110 | 101 | 0.79 | 0.27 | 293 | 0.61 | 0.23 |
| P-b0.5-c0.05-t0.1 | 280 | 158 | 113 | 94 | 0.81 | 0.27 | 273 | 0.63 | 0.22 |
| P-b1-c0-t0.05 | 329 | 196 | 102 | 106 | 0.77 | 0.27 | 322 | 0.57 | 0.24 |
| P-b1-c0-t0.1 | 311 | 189 | 113 | 101 | 0.78 | 0.28 | 304 | 0.58 | 0.24 |
| P-b1-c0.05-t0.05 | 311 | 189 | 113 | 101 | 0.78 | 0.28 | 304 | 0.58 | 0.24 |
| P-b1-c0.05-t0.1 | 301 | 182 | 116 | 100 | 0.78 | 0.28 | 294 | 0.60 | 0.24 |

20260909-6_R1 only:

| config | moves | vs_base_added | vs_base_removed | moves_clean | acc_clean | acc_clean_old | moves_dom | acc_dom | acc_dom_old |
|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 111 | 0 | 0 | 41 | 0.66 | 0.15 | 107 | 0.58 | 0.14 |
| P-b0.5-c0-t0.05 | 203 | 143 | 51 | 68 | 0.78 | 0.37 | 199 | 0.60 | 0.29 |
| P-b0.5-c0-t0.1 | 191 | 138 | 58 | 64 | 0.81 | 0.36 | 187 | 0.63 | 0.28 |
| P-b0.5-c0.05-t0.05 | 191 | 138 | 58 | 64 | 0.81 | 0.36 | 187 | 0.63 | 0.28 |
| P-b0.5-c0.05-t0.1 | 176 | 125 | 60 | 58 | 0.83 | 0.36 | 172 | 0.64 | 0.29 |
| P-b1-c0-t0.05 | 208 | 149 | 52 | 68 | 0.78 | 0.37 | 204 | 0.58 | 0.29 |
| P-b1-c0-t0.1 | 197 | 145 | 59 | 65 | 0.80 | 0.37 | 193 | 0.60 | 0.29 |
| P-b1-c0.05-t0.05 | 197 | 145 | 59 | 65 | 0.80 | 0.37 | 193 | 0.60 | 0.29 |
| P-b1-c0.05-t0.1 | 193 | 143 | 61 | 64 | 0.80 | 0.38 | 189 | 0.60 | 0.30 |

20260909-6_D1 only:

| config | moves | vs_base_added | vs_base_removed | moves_clean | acc_clean | acc_clean_old | moves_dom | acc_dom | acc_dom_old |
|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 106 | 0 | 0 | 30 | 0.77 | 0.17 | 102 | 0.56 | 0.13 |
| P-b0.5-c0-t0.05 | 101 | 37 | 42 | 30 | 0.73 | 0.13 | 99 | 0.54 | 0.14 |
| P-b0.5-c0-t0.1 | 94 | 35 | 47 | 29 | 0.72 | 0.14 | 92 | 0.55 | 0.13 |
| P-b0.5-c0.05-t0.05 | 94 | 35 | 47 | 29 | 0.72 | 0.14 | 92 | 0.55 | 0.13 |
| P-b0.5-c0.05-t0.1 | 91 | 33 | 48 | 29 | 0.72 | 0.14 | 89 | 0.57 | 0.11 |
| P-b1-c0-t0.05 | 104 | 43 | 45 | 30 | 0.73 | 0.13 | 102 | 0.52 | 0.15 |
| P-b1-c0-t0.1 | 98 | 40 | 48 | 29 | 0.72 | 0.14 | 96 | 0.53 | 0.16 |
| P-b1-c0.05-t0.05 | 98 | 40 | 48 | 29 | 0.72 | 0.14 | 96 | 0.53 | 0.16 |
| P-b1-c0.05-t0.1 | 94 | 37 | 49 | 29 | 0.72 | 0.14 | 92 | 0.55 | 0.15 |

Moves per recording:

| config | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 |
|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 12 | 6 | 106 | 111 | 0 | 0 |
| P-b0.5-c0-t0.05 | 11 | 5 | 101 | 203 | 0 | 0 |
| P-b0.5-c0-t0.1 | 11 | 4 | 94 | 191 | 0 | 0 |
| P-b0.5-c0.05-t0.05 | 11 | 4 | 94 | 191 | 0 | 0 |
| P-b0.5-c0.05-t0.1 | 11 | 2 | 91 | 176 | 0 | 0 |
| P-b1-c0-t0.05 | 11 | 5 | 104 | 208 | 1 | 0 |
| P-b1-c0-t0.1 | 10 | 5 | 98 | 197 | 1 | 0 |
| P-b1-c0.05-t0.05 | 10 | 5 | 98 | 197 | 1 | 0 |
| P-b1-c0.05-t0.1 | 10 | 4 | 94 | 193 | 0 | 0 |

### Stage-3 cpCER (in-sample, %, Δ vs the adopted centroid step per recording)

| config | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ |
|---|---|---|---|---|---|---|---|---|---|
| C-nonovl-m0.05 | 32.44 | 32.33 | 29.40 (+0.00) | 28.24 (+0.00) | 48.00 (+0.00) | 53.82 (+0.00) | 19.92 (+0.00) | 14.92 (+0.00) | 0.00 |
| P-b0.5-c0-t0.05 | 32.80 | 31.38 | 29.58 (+0.19) | 28.64 (+0.40) | 48.90 (+0.90) | 50.58 (-3.24) | 19.92 (+0.00) | 14.92 (+0.00) | 0.90 |
| P-b0.5-c0-t0.1 | 32.85 | 31.16 | 29.58 (+0.19) | 28.69 (+0.45) | 49.04 (+1.03) | 49.86 (-3.96) | 19.92 (+0.00) | 14.92 (+0.00) | 1.03 |
| P-b0.5-c0.05-t0.05 | 32.85 | 31.16 | 29.58 (+0.19) | 28.69 (+0.45) | 49.04 (+1.03) | 49.86 (-3.96) | 19.92 (+0.00) | 14.92 (+0.00) | 1.03 |
| P-b0.5-c0.05-t0.1 | 32.82 | 31.33 | 29.58 (+0.19) | 28.76 (+0.52) | 48.97 (+0.97) | 50.31 (-3.51) | 19.92 (+0.00) | 14.92 (+0.00) | 0.97 |
| P-b1-c0-t0.05 | 32.83 | 31.40 | 29.58 (+0.19) | 28.84 (+0.60) | 48.96 (+0.95) | 50.44 (-3.38) | 19.96 (+0.04) | 14.92 (+0.00) | 0.95 |
| P-b1-c0-t0.1 | 32.99 | 31.38 | 29.80 (+0.40) | 28.84 (+0.60) | 49.20 (+1.20) | 50.37 (-3.45) | 19.96 (+0.04) | 14.92 (+0.00) | 1.20 |
| P-b1-c0.05-t0.05 | 32.99 | 31.38 | 29.80 (+0.40) | 28.84 (+0.60) | 49.20 (+1.20) | 50.37 (-3.45) | 19.96 (+0.04) | 14.92 (+0.00) | 1.20 |
| P-b1-c0.05-t0.1 | 32.99 | 31.44 | 29.80 (+0.40) | 28.69 (+0.45) | 49.24 (+1.24) | 50.70 (-3.12) | 19.92 (+0.00) | 14.92 (+0.00) | 1.24 |

### Stage-3 LOSO (vs 32.44 / 32.33; rule also: no recording worse than the baseline by > 0.3 pp)

| family | n_configs | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst | picks | rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P | 8 | 32.80 | 31.40 | 29.58 (+0.19) | 28.69 (+0.45) | 48.90 (+0.90) | 50.58 (-3.24) | 19.92 (+0.00) | 14.92 (+0.00) | 0.90 | 20260909-1:P-b0.5-c0-t0.1 20260909-6:P-b0.5-c0-t0.05 20260915-6:P-b0.5-c0-t0.1 | FAIL |
| P+C | 9 | 32.50 | 32.48 | 29.58 (+0.19) | 28.69 (+0.45) | 48.00 (+0.00) | 53.82 (+0.00) | 19.92 (+0.00) | 14.92 (+0.00) | 0.45 | 20260909-1:P-b0.5-c0-t0.1 20260909-6:C-nonovl-m0.05 20260915-6:P-b0.5-c0-t0.1 | FAIL |

The primary family fails at stage 3 → no full-pipeline propagation (pre-registered); no GPU question arises.

## Pre-registration (verbatim, written before any number)


Written 2026-12-12, before any R16 number was computed (no R16 deletion count, precision, move or score existed).
Known beforehand: all ledger numbers up to R15 / AUD-B, in particular R12-A precision-by-support (agreed deletions
0.52–0.76 at every support level), R14-A V7 tables, R14-B (hard AND rule fails: Nemotron vetoes net-positive moves;
overlapped moves hurt), the error budget (insertions ≈ 4–5 pp of cpCER).

**Adopted best** = `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, family LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: a family's LOSO composite ≤ 31.29 (D1) and ≤ 31.54
(R1), and no recording worse than the adopted best (in-sample per recording) by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined; one parameter set shared by both devices; LOSO = hold out one
session (both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared` /
`reattr_sens.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (the library behind
`scripts/score_systems.py`); final systems re-scored with `scripts/score_systems.py` into `results/phase2/r16/scored/`.
References only in dev / ORACLE rows. No training. CPU only. Code `mtasr/ensemble/r16.py` (library reuse, nothing
modified: r14, fe_fusion, asr_ens, ovl_retx, diar_guided, reattr_sens, clean_seg_asr, p2score). No family is extended
after results are seen.

## R16-A — deletion-focused rule on S after the adopted fusion

Segment set S, MOSS base text and voters exactly as R14-A (`r14.a_seg`): 1,238 S segments, base = MOSS characters of
`moss-asrens2__ovldom__B-dom80`, voters = the 6 old voters (FR / QW × raw / tse / sep) + VibeVoice (VV) where it does not
abstain; each voter star-aligned to the MOSS characters (`asr_ens.align`). The adopted fusion is `asr_ens.vote(MOSS,
voters, w_anchor = 3, k_min = 1)` with all voter weights 1 (V7-F2-w3). R16 re-implements the vote slot-by-slot (same
`_pick`), and the joined output must reproduce `hyps/moss-r14a__V7-F2-w3` exactly on every segment (check reported).

Definitions (per S segment, per MOSS character position g):
- **present voters** = the voters that do not abstain on the segment (6 old voters always; + VV when covered); a voter
  whose text is empty is present. Rule applies only if ≥ 4 voters are present.
- character g is **unsupported by voter v** if v's aligned fill at g is not the MOSS character (deleted or a different
  character). u(g) = number of present voters for which g is unsupported.
- g is a **candidate** if u(g) ≥ k. A **run** is a maximal stretch of consecutive MOSS positions that are all candidates
  (voter insertions between positions do not break it); g is in a run of length ≥ r.
- **extra deletion**: g is deleted when it is a candidate in a run of length ≥ r and the adopted fusion still outputs
  the MOSS character at g (positions the fusion already substituted or deleted are left as fused; gap insertions of
  the fusion are kept).
- **Nemotron-inactive variant (N)**: own Nemotron speaker n_i of the segment = `asr_ens.nemo_of(B-dom80, key)[i]` (the
  R14-A VV mapping; None → no N deletion in that segment). Character g of the segment's n MOSS characters is assigned
  the time span [start + g·d/n, start + (g+1)·d/n] (d = duration, time-proportional). g is **Nemotron-inactive** if
  the mean of n_i's binary activity (`diar_guided.Diar`, threshold 0.5, 10 ms frames) over that span is < 0.5. N deletes
  candidates (u(g) ≥ k, no run condition, i.e. r = 1) that are Nemotron-inactive and still fused as the MOSS character.

**Configs (fixed, 6, order)**: `D-k3-r1`, `D-k3-r2`, `D-k4-r1`, `D-k4-r2`, `N-k3`, `N-k4`.

**Dev (ORACLE; reported regardless of gate)**: per config, extra characters deleted per recording; precision of the
extra deletions = (changed − net) / (2·changed) with base = adopted fused segment text, new = with the extra deletions,
net = Δ semiglobal edit distance vs the own-speaker reference in [start−1, end+1] (`ovl_retx.oracle_targets(key, 1.0)`,
R12-A definition), per recording and pooled; diagnostic: precision of the extra deletions split by u(g) = 3 … 7 and by
present-voter count. **Gate**: pooled precision ≥ 0.55 → system scoring. Family = gated configs (order above); LOSO
composite `hyps/moss-r16a__loso`; in-sample hyps `hyps/moss-r16a__<cfg>`. Reported: in-sample + LOSO cpCER per
recording, S / I / D rates per recording, Δ vs adopted. Secondary (information only, not the adoption family): gated
configs + the adopted system as a no-op member.

## R16-B — soft attribution posterior replacing the centroid step (stage 3)

Stage 3 as R14-B: L3 = `diar_guided.m3(key, "nemotron3", labels(moss__beam2), "diar")` (after M3, before the centroid
step); baseline = adopted centroid step `centroid_step(L3, 0.05)` = labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05`
(reproduction check: the baseline computed by this module's scorer with a = 1, b = 0, c = 0, strict margin 0.05 must
equal those labels on all 6 recordings).

**Score** for segment i with current label l = its L3 label, for every speaker k with an ERes2Net-aug centroid
(adopted centroids: `reattr2.per_model_scores` on L3, raw, as R14-B `b_emb`):
s(k) = a·cos(e_i, C_k) + b·share_i(k) + c·1[k = own_i], z(k) = s(k) − s(l),
where e_i = the segment's anchor-non-overlapped ERes2Net-aug embedding, share_i(k) = seconds the Nemotron speaker that
the M1 Hungarian map (Nemotron columns ↔ L3 labels by co-occurrence time, `diar_guided.cooc` / `hungarian`, as R14-B
`b_nemo`) pairs with k is active inside the segment / segment duration (0 if k has no Nemotron partner), and
own_i = **MOSS's own label = the L3 label** (the label MOSS's output carries into the step). Move to k* = argmax_{k≠l} z(k)
when z(k*) ≥ τ. One simultaneous pass. Scope: non-overlapped segments only (≥ 0.6 s anchor-non-overlapped speech and a
non-NaN embedding, exactly the adopted step's eligibility). a = 1, b ∈ {0.5, 1}, c ∈ {0, 0.05}, τ ∈ {0.05, 0.1}.
Note stated before any run: since l = own_i, the c term is a constant stay-bonus, z(k) = Δcos + b·Δshare − c, so c and τ
enter only as τ + c (c = 0.05, τ = 0.05 ≡ c = 0, τ = 0.1); the 8 configs give 6 distinct rules. The grid is kept as given.
**Configs (8, order)**: `P-b0.5-c0-t0.05`, `P-b0.5-c0-t0.1`, `P-b0.5-c0.05-t0.05`, `P-b0.5-c0.05-t0.1`, `P-b1-c0-t0.05`,
`P-b1-c0-t0.1`, `P-b1-c0.05-t0.05`, `P-b1-c0.05-t0.1`. Baseline `C-nonovl-m0.05`.

**Reported**: moves per recording vs L3 and vs the baseline (added / removed); ORACLE move accuracy (`r14.oracle_moves`:
clean-label accuracy new / old, dominant-ref accuracy new / old); stage-3 cpCER in-sample per recording (`p2score`
fast) and **LOSO primary = 8-config family** (`hyps/moss-r16b__loso-P`) vs 32.44 / 32.33; secondary 9 configs incl.
baseline. **Stage-3 pass**: LOSO ≤ 32.44 / 32.33 and no recording worse than the baseline by > 0.3 pp (in-sample per
recording of the LOSO composite). **Full pipeline** only for a passing family, by the R14-B CPU-exact criterion: stages
4–5 depend on labels only through the S labels and the TSE enrolments (`ovl_tse.enrol_segments`) and the anchor →
Nemotron map used for VV; if for a config no S label changes, the enrolments are identical and the VV mapping
(`asr_ens.nemo_of`) on S is unchanged on every recording, the full output = adopted texts with the new labels
(`hyps/moss-r16b__full-<cfg>`), scored vs 31.29 / 31.54 with the adoption rule; otherwise the config needs GPU re-
extraction → stage-3 result only, with the list of affected segments.


