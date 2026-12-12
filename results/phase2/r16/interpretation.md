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
