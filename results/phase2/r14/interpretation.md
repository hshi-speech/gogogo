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
