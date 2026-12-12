## Verdict

| part | family / system | LOSO D1 | LOSO R1 | target | worst recording | rule |
|---|---|---|---|---|---|---|
| A (i) C+D | 5 gated configs (`CD-P1-w1.5` failed the gate at 0.52) — `hyps/moss-pf2__loso-CD` | 31.64 | 31.64 | ≤ 31.29 / 31.54 | +1.02 (20260909-1_D1) | **FAIL** |
| A (ii) S | `S-V7+P1-w3`, `S-V7+P2-w3` — `hyps/moss-pf2__loso-S` | 31.37 | 31.51 | ≤ 31.29 / 31.54 | +0.18 | **FAIL** (D1) |
| A (i)×(ii) | per-fold composition — `hyps/moss-pf2__loso-CDxS` | 31.74 | 31.65 | ≤ 31.29 / 31.54 | +1.06 | **FAIL** |
| B | equal-weight ROVER of {P0, P1-FR, P2, P3} on the Nemotron frame (in-sample) | 39.24 | 37.68 | (P0 31.27 / 31.49) | +10.2 | fails, as P1-11 did |
| B | MBR whole-pipeline pick (reference-free, = LOSO) | 31.27 | 31.49 | | 0 | picks P0 on 6/6 → identical to the adopted system |
| C | union of P1 segments where the anchor's speaker is absent, t ∈ {0.3, 0.5} — `hyps/moss-pf2__loso-U` | 31.86 | 31.88 | ≤ 31.29 / 31.54 | +1.72 (20260909-6_D1) | **FAIL** |

**Nothing is adopted.** The adopted system stays `moss-r14a__V7-F2-w3` (31.27 / 31.49; LOSO 31.29 / 31.54).

## Reading

1. **P1 is a real second pipeline, not a weak cascade.** Cutting Nemotron's RTTM into ≥ 0.6 s segments and running a
   single ASR gives 39.27 / 37.35 (FireRed) and 40.80 / 38.08 (Qwen3): the level of MOSS alone (38.72 / 37.83) and
   18–20 pp better than the Phase-1 best cascade (P4, 57.9 / 54.7). It is the best system in the project on
   20260909-6_R1 (49.94 vs the adopted 52.29), the recording where MOSS's labels are worst. Its weakness is text
   (S 19–21 % vs MOSS-family 14–16 %), not attribution.
2. **Independence vs quality per pipeline (dev, J_same with MOSS; covered-subset segment CER vs MOSS):**
   P1-FR / P1-QW 0.17–0.31; CER +7–8 pp on C, +4–6 on D, +11 on S (on S as good as the six existing voters, which are
   the same two ASRs on other crops; P1-FR vs the old FR voter J_same 0.39 / 0.54 / 0.30 on C / D / S, so it is the same
   model on a different crop, only partly independent). P2 (chunk600 MOSS) 0.57–0.60: same family, near-copy of the anchor
   (F25), though on S it is the most accurate non-MOSS voter (44.8 vs 48–52). P3 (VibeVoice) 0.09–0.16: the most
   independent, and +30 pp worse. P4 0.10–0.17 and +27–32 pp worse; it is never within 10 pp of MOSS, so by the
   pre-registered rule it is in no scored config.
3. **Agreement from an independent pipeline raises precision at every support level, as R14-A found.** C+D, both old
   ASRs agree (k_old = 2): 0.49 → 0.62 (P1-FR), 0.55 → 0.67 (P3), 0.58 → 0.64 (P2), 0.56 → 0.60 (P4). S at k_old = 6:
   0.52 → 0.70 (P1-FR), 0.47 → 0.69 (P1). But each new pipeline also brings a large mass of low-support options
   (precision 0.21–0.27 when it alone proposes a change), and on C+D the old rule has only two voters. So in a plurality
   vote the new voters mostly **add edits at k = 2 of 4–5 voters** (CD-P1-w1.5 changes 2,722 characters at precision
   0.52 and fails the gate) or, at MOSS weight 2, act mainly as a **veto** (CD-P3-w2: 421 characters changed vs 1,546 for
   the adopted rule, precision 0.67 but fewer net corrections, +0.5 on two recordings).
4. **Why the A families fail despite gated precision.** In-sample, three configs tie or barely beat the adopted system:
   `S-V7+P1-w3` 31.25 / 31.41 (−0.02 / −0.08, gain all on 20260909-6: −0.26 / −0.41), `CD-P1P3-w2` 31.26 / 31.47,
   `S-V7+P2-w3` 31.27 / 31.47. The per-recording effects have mixed signs (±0.1–0.4) and different configs win on
   different sessions, so fold selection is unstable: holding out 20260909-1, the other folds pick `CD-P1P3-w1.5`, which is
   +1.02 on 20260909-1_D1. The ORACLE change accuracy of the LOSO composites is a coin flip (CD 145 better / 153 worse
   segments; S 107 / 99). For the S family, D1 fails by 0.08 and R1 passes by 0.03. The differences are of the size of
   fold-to-fold noise, so this is a null result, not a near miss.
5. **B (the literal "fuse the pipelines") fails like P1-11, for two reasons.** (a) Equal weights: with one MOSS-derived
   anchor against three other pipelines, the medoid plus plurality lets the weaker texts out-vote the best one. Substitutions
   do fall (13.8 / 12.2 vs 13.9 / 15.5), so the voting itself is not the main loss. (b) The common frame loses speech.
   Every pipeline's text is cut to Nemotron segments ≥ 0.6 s by the 50 % rule, and deletions jump from 12.7 / 11.9 to
   20.5 / 20.6. B-rover is better than P0 only on 20260909-6_R1 (50.13 vs 52.29). That is the recording where P1 alone is
   also better, i.e. where Nemotron's frame beats MOSS's labels. The MBR pick is P0 on every recording. P0 and P2 tie on
   centrality, because P2 is a MOSS copy, and the tie goes to P0. So MBR reproduces the adopted system.
6. **C fails because Nemotron's "speaker active, anchor silent" regions are mostly attribution disagreements, not
   missing speech.** 175 of the 188 t0.3 insertions are on 20260909-6. They cut deletions (D1 12.7 → 12.0, R1 11.9 → 9.7)
   but add more insertions (4.7 → 5.9, 4.1 → 7.0). The inserted text is usually already present under another anchor
   label, so cpCER charges it twice: +1.72 / +1.06 on 20260909-6, and t0.5 is worse. The R9-A ceiling (−0.6 pp with
   Nemotron regions) is not reachable with a reference-free trigger.
7. **Where pipeline fusion could still help (lead, not tested here, not a family extension).** The only place where a
   different pipeline beats the anchor is 20260909-6_R1: P1 49.94 and B-rover 50.13 vs 52.29. There the cost is speaker
   attribution, not text. A reference-free *per-recording* choice between the anchor's labels and Nemotron's
   segmentation (e.g. gated by the anchor-to-Nemotron mapping disagreement, which is high exactly there: P1 abstains on 12–43 % of
   anchor segments on 20260909-6 vs ≤ 4 % on the other two sessions) would be a new pre-registered experiment.
   Text-level fusion of pipelines is saturated. P2 is not independent of the anchor. P3 and P4 are independent but too
   weak. P1 is independent enough to raise precision, but it is the same two ASRs already voting. With three sessions,
   the extra voters move the system by less than the LOSO noise.
