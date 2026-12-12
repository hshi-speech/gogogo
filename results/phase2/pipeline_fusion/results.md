# Round 15 — fusion of complete pipelines (P0 adopted, P1 Nemotron-segmented cascade, P2 chunk600, P3 VibeVoice, P4 Phase-1 cascade)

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


Adopted best `moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO 31.29 / 31.54.

## P1 standalone (Nemotron RTTM segments ≥ 0.6 s → single ASR; complete systems, no parameters)

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | CER D1/R1 | DER D1/R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nemo-cascade__fireredasr2 | 39.27 | 37.35 | 42.11 | 42.94 | 50.95 | 49.94 | 24.77 | 19.15 | 40.80/38.30 | 28.86/29.87 |
| nemo-cascade__qwen3asr | 40.80 | 38.08 | 44.42 | 42.48 | 51.86 | 51.60 | 26.13 | 20.15 | 42.21/39.11 | 28.71/29.78 |

Scored also with `scripts/score_systems.py` → `scored/p1/`.

## A. Cross-pipeline text fusion

### Mapping (reference-free)

| pipeline | recording | n_segs | n_speakers | chars_on_mapped |
|---|---|---|---|---|
| P1-FR | 20260909-1_D1 | 690 | 4 | 1.00 |
| P1-FR | 20260909-1_R1 | 684 | 4 | 1.00 |
| P1-FR | 20260909-6_D1 | 761 | 4 | 1.00 |
| P1-FR | 20260909-6_R1 | 692 | 4 | 1.00 |
| P1-FR | 20260915-6_D1 | 606 | 4 | 1.00 |
| P1-FR | 20260915-6_R1 | 595 | 4 | 1.00 |
| P1-QW | 20260909-1_D1 | 690 | 4 | 1.00 |
| P1-QW | 20260909-1_R1 | 684 | 4 | 1.00 |
| P1-QW | 20260909-6_D1 | 761 | 4 | 1.00 |
| P1-QW | 20260909-6_R1 | 692 | 4 | 1.00 |
| P1-QW | 20260915-6_D1 | 606 | 4 | 1.00 |
| P1-QW | 20260915-6_R1 | 595 | 4 | 1.00 |
| P2 | 20260909-1_D1 | 490 | 4 | 1.00 |
| P2 | 20260909-1_R1 | 511 | 4 | 1.00 |
| P2 | 20260909-6_D1 | 931 | 4 | 1.00 |
| P2 | 20260909-6_R1 | 888 | 4 | 1.00 |
| P2 | 20260915-6_D1 | 352 | 4 | 1.00 |
| P2 | 20260915-6_R1 | 332 | 4 | 1.00 |
| P3 | 20260909-1_D1 | 343 | 5 | 0.99 |
| P3 | 20260909-1_R1 | 363 | 3 | 1.00 |
| P3 | 20260909-6_D1 | 192 | 2 | 1.00 |
| P3 | 20260909-6_R1 | 412 | 3 | 1.00 |
| P3 | 20260915-6_D1 | 213 | 5 | 0.99 |
| P3 | 20260915-6_R1 | 190 | 4 | 1.00 |
| P4 | 20260909-1_D1 | 241 | 2 | 1.00 |
| P4 | 20260909-1_R1 | 246 | 2 | 1.00 |
| P4 | 20260909-6_D1 | 362 | 2 | 1.00 |
| P4 | 20260909-6_R1 | 347 | 2 | 1.00 |
| P4 | 20260915-6_D1 | 108 | 4 | 1.00 |
| P4 | 20260915-6_R1 | 150 | 4 | 1.00 |

### Abstention rate per pipeline × class (reference-free; reason: anchor unmapped / no same-speaker segment ≥ 50 % overlap)

| pipeline | cls | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | anchor_unmapped | no_segment | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1-FR | C | 0.02 | 0.04 | 0.15 | 0.37 | 0.00 | 0.00 | 0.11 | 0.00 | 66.00 | 584.00 |
| P1-FR | D | 0.00 | 0.00 | 0.12 | 0.19 | 0.00 | 0.00 | 0.06 | 0.00 | 30.00 | 477.00 |
| P1-FR | S | 0.03 | 0.02 | 0.23 | 0.43 | 0.00 | 0.04 | 0.20 | 0.00 | 248.00 | 1238.00 |
| P1-QW | C | 0.02 | 0.04 | 0.15 | 0.37 | 0.00 | 0.00 | 0.11 | 0.00 | 66.00 | 584.00 |
| P1-QW | D | 0.00 | 0.00 | 0.12 | 0.19 | 0.00 | 0.00 | 0.06 | 0.00 | 30.00 | 477.00 |
| P1-QW | S | 0.03 | 0.02 | 0.23 | 0.43 | 0.00 | 0.04 | 0.20 | 0.00 | 248.00 | 1238.00 |
| P2 | C | 0.00 | 0.03 | 0.11 | 0.31 | 0.00 | 0.00 | 0.09 | 0.00 | 50.00 | 584.00 |
| P2 | D | 0.00 | 0.05 | 0.17 | 0.23 | 0.00 | 0.00 | 0.09 | 0.00 | 43.00 | 477.00 |
| P2 | S | 0.01 | 0.07 | 0.18 | 0.34 | 0.01 | 0.03 | 0.17 | 0.00 | 209.00 | 1238.00 |
| P3 | C | 0.07 | 0.06 | 0.68 | 0.54 | 0.00 | 0.00 | 0.28 | 0.00 | 161.00 | 584.00 |
| P3 | D | 0.06 | 0.05 | 0.64 | 0.46 | 0.00 | 0.00 | 0.23 | 0.00 | 111.00 | 477.00 |
| P3 | S | 0.16 | 0.17 | 0.66 | 0.60 | 0.18 | 0.27 | 0.43 | 0.00 | 531.00 | 1238.00 |
| P4 | C | 0.18 | 0.11 | 0.58 | 0.53 | 0.02 | 0.00 | 0.29 | 0.00 | 168.00 | 584.00 |
| P4 | D | 0.27 | 0.18 | 0.48 | 0.41 | 0.05 | 0.00 | 0.25 | 0.00 | 120.00 | 477.00 |
| P4 | S | 0.35 | 0.32 | 0.56 | 0.64 | 0.43 | 0.31 | 0.49 | 0.00 | 609.00 | 1238.00 |

### Dev (ORACLE): segment CER vs own-speaker reference in [start, end] (%)

Per class and new pipeline, on the segments the pipeline covers (all texts on the same segments); `p (all)` = the pipeline's CER on the whole class with abstentions as empty text.

**Class C**

| pipeline | group | n_cov | n_all | MOSS | FR | QW | new | new (all) |
|---|---|---|---|---|---|---|---|---|
| P1-FR | pooled | 518 | 584 | 22.40 | 25.30 | 26.80 | 30.30 | 31.40 |
| P1-FR | D1 | 296 | 318 | 24.60 | 27.80 | 29.40 | 33.50 | 34.20 |
| P1-FR | R1 | 222 | 266 | 20.00 | 22.50 | 23.90 | 26.80 | 28.20 |
| P1-FR | 0909-1_D1 | 136 | 139 | 24.40 | 32.00 | 33.40 | 38.80 | 39.00 |
| P1-FR | 0909-1_R1 | 107 | 112 | 20.70 | 27.30 | 29.40 | 35.20 | 35.80 |
| P1-FR | 0909-6_D1 | 109 | 128 | 38.70 | 37.30 | 41.40 | 39.40 | 42.20 |
| P1-FR | 0909-6_R1 | 66 | 105 | 32.30 | 27.70 | 30.70 | 30.90 | 37.70 |
| P1-FR | 0915-6_D1 | 51 | 51 | 17.40 | 17.70 | 18.30 | 23.80 | 23.80 |
| P1-FR | 0915-6_R1 | 49 | 49 | 15.20 | 16.00 | 16.10 | 17.20 | 17.20 |
| P1-QW | pooled | 518 | 584 | 22.40 | 25.30 | 26.80 | 31.60 | 32.60 |
| P1-QW | D1 | 296 | 318 | 24.60 | 27.80 | 29.40 | 34.80 | 35.50 |
| P1-QW | R1 | 222 | 266 | 20.00 | 22.50 | 23.90 | 28.00 | 29.40 |
| P1-QW | 0909-1_D1 | 136 | 139 | 24.40 | 32.00 | 33.40 | 40.50 | 40.70 |
| P1-QW | 0909-1_R1 | 107 | 112 | 20.70 | 27.30 | 29.40 | 35.70 | 36.30 |
| P1-QW | 0909-6_D1 | 109 | 128 | 38.70 | 37.30 | 41.40 | 42.60 | 45.20 |
| P1-QW | 0909-6_R1 | 66 | 105 | 32.30 | 27.70 | 30.70 | 35.60 | 41.90 |
| P1-QW | 0915-6_D1 | 51 | 51 | 17.40 | 17.70 | 18.30 | 23.80 | 23.80 |
| P1-QW | 0915-6_R1 | 49 | 49 | 15.20 | 16.00 | 16.10 | 17.80 | 17.80 |
| P2 | pooled | 534 | 584 | 22.90 | 25.90 | 27.30 | 29.60 | 30.60 |
| P2 | D1 | 304 | 318 | 24.30 | 27.90 | 29.30 | 30.40 | 30.90 |
| P2 | R1 | 230 | 266 | 21.30 | 23.70 | 25.00 | 28.60 | 30.30 |
| P2 | 0909-1_D1 | 139 | 139 | 24.50 | 32.10 | 33.50 | 27.50 | 27.50 |
| P2 | 0909-1_R1 | 109 | 112 | 21.20 | 27.70 | 29.80 | 24.10 | 24.90 |
| P2 | 0909-6_D1 | 114 | 128 | 37.10 | 37.30 | 40.60 | 38.00 | 40.10 |
| P2 | 0909-6_R1 | 72 | 105 | 39.80 | 35.20 | 37.60 | 44.90 | 51.20 |
| P2 | 0915-6_D1 | 51 | 51 | 17.40 | 17.70 | 18.30 | 30.00 | 30.00 |
| P2 | 0915-6_R1 | 49 | 49 | 15.20 | 16.00 | 16.10 | 27.70 | 27.70 |
| P3 | pooled | 423 | 584 | 21.10 | 24.40 | 25.50 | 55.40 | 59.40 |
| P3 | D1 | 221 | 318 | 22.20 | 25.90 | 27.10 | 57.90 | 63.20 |
| P3 | R1 | 202 | 266 | 20.10 | 22.80 | 23.90 | 52.80 | 55.30 |
| P3 | 0909-1_D1 | 129 | 139 | 23.10 | 30.70 | 32.20 | 61.70 | 62.80 |
| P3 | 0909-1_R1 | 105 | 112 | 20.80 | 27.30 | 29.50 | 54.70 | 55.70 |
| P3 | 0909-6_D1 | 41 | 128 | 37.20 | 36.70 | 38.10 | 65.10 | 85.00 |
| P3 | 0909-6_R1 | 48 | 105 | 35.50 | 31.50 | 32.70 | 58.80 | 70.30 |
| P3 | 0915-6_D1 | 51 | 51 | 17.40 | 17.70 | 18.30 | 51.70 | 51.70 |
| P3 | 0915-6_R1 | 49 | 49 | 15.20 | 16.00 | 16.10 | 49.30 | 49.30 |
| P4 | pooled | 416 | 584 | 21.10 | 24.00 | 25.20 | 49.80 | 54.40 |
| P4 | D1 | 218 | 318 | 21.70 | 24.70 | 26.10 | 49.30 | 54.70 |
| P4 | R1 | 198 | 266 | 20.40 | 23.30 | 24.20 | 50.40 | 54.10 |
| P4 | 0909-1_D1 | 114 | 139 | 22.50 | 29.70 | 31.30 | 49.60 | 53.60 |
| P4 | 0909-1_R1 | 100 | 112 | 20.70 | 27.20 | 29.40 | 54.40 | 56.30 |
| P4 | 0909-6_D1 | 54 | 128 | 30.90 | 28.50 | 31.60 | 55.00 | 71.40 |
| P4 | 0909-6_R1 | 49 | 105 | 41.10 | 38.10 | 37.60 | 57.10 | 72.70 |
| P4 | 0915-6_D1 | 50 | 51 | 17.50 | 17.60 | 18.30 | 47.00 | 47.00 |
| P4 | 0915-6_R1 | 49 | 49 | 15.20 | 16.00 | 16.10 | 44.90 | 44.90 |

**Class D**

| pipeline | group | n_cov | n_all | MOSS | FR | QW | new | new (all) |
|---|---|---|---|---|---|---|---|---|
| P1-FR | pooled | 447 | 477 | 23.90 | 26.20 | 27.20 | 28.20 | 28.60 |
| P1-FR | D1 | 219 | 229 | 26.70 | 28.00 | 29.80 | 30.50 | 30.60 |
| P1-FR | R1 | 228 | 248 | 21.30 | 24.50 | 25.00 | 26.20 | 26.80 |
| P1-FR | 0909-1_D1 | 66 | 66 | 26.10 | 34.20 | 35.90 | 34.80 | 34.80 |
| P1-FR | 0909-1_R1 | 77 | 77 | 25.30 | 36.90 | 34.60 | 35.80 | 35.80 |
| P1-FR | 0909-6_D1 | 77 | 87 | 45.50 | 46.40 | 45.90 | 50.40 | 51.10 |
| P1-FR | 0909-6_R1 | 83 | 103 | 38.20 | 39.60 | 40.60 | 43.50 | 46.00 |
| P1-FR | 0915-6_D1 | 76 | 76 | 21.70 | 20.90 | 23.40 | 23.60 | 23.60 |
| P1-FR | 0915-6_R1 | 68 | 68 | 14.60 | 15.20 | 16.50 | 17.30 | 17.30 |
| P1-QW | pooled | 447 | 477 | 23.90 | 26.20 | 27.20 | 30.00 | 30.30 |
| P1-QW | D1 | 219 | 229 | 26.70 | 28.00 | 29.80 | 32.70 | 32.90 |
| P1-QW | R1 | 228 | 248 | 21.30 | 24.50 | 25.00 | 27.50 | 28.10 |
| P1-QW | 0909-1_D1 | 66 | 66 | 26.10 | 34.20 | 35.90 | 39.40 | 39.40 |
| P1-QW | 0909-1_R1 | 77 | 77 | 25.30 | 36.90 | 34.60 | 36.90 | 36.90 |
| P1-QW | 0909-6_D1 | 77 | 87 | 45.50 | 46.40 | 45.90 | 50.70 | 51.40 |
| P1-QW | 0909-6_R1 | 83 | 103 | 38.20 | 39.60 | 40.60 | 45.60 | 48.00 |
| P1-QW | 0915-6_D1 | 76 | 76 | 21.70 | 20.90 | 23.40 | 25.60 | 25.60 |
| P1-QW | 0915-6_R1 | 68 | 68 | 14.60 | 15.20 | 16.50 | 18.30 | 18.30 |
| P2 | pooled | 434 | 477 | 23.80 | 26.00 | 27.10 | 32.60 | 33.70 |
| P2 | D1 | 214 | 229 | 26.60 | 27.90 | 29.80 | 35.10 | 35.90 |
| P2 | R1 | 220 | 248 | 21.20 | 24.20 | 24.70 | 30.30 | 31.70 |
| P2 | 0909-1_D1 | 66 | 66 | 26.10 | 34.20 | 35.90 | 29.10 | 29.10 |
| P2 | 0909-1_R1 | 73 | 77 | 25.20 | 37.20 | 35.00 | 25.70 | 28.80 |
| P2 | 0909-6_D1 | 72 | 87 | 46.00 | 47.50 | 47.30 | 46.80 | 50.50 |
| P2 | 0909-6_R1 | 79 | 103 | 38.10 | 38.20 | 39.40 | 44.80 | 48.10 |
| P2 | 0915-6_D1 | 76 | 76 | 21.70 | 20.90 | 23.40 | 33.90 | 33.90 |
| P2 | 0915-6_R1 | 68 | 68 | 14.60 | 15.20 | 16.50 | 27.50 | 27.50 |
| P3 | pooled | 366 | 477 | 22.30 | 24.40 | 25.80 | 52.20 | 55.40 |
| P3 | D1 | 169 | 229 | 24.50 | 25.60 | 28.00 | 54.90 | 58.80 |
| P3 | R1 | 197 | 248 | 20.30 | 23.40 | 23.90 | 49.80 | 52.30 |
| P3 | 0909-1_D1 | 62 | 66 | 25.00 | 33.20 | 36.10 | 53.70 | 55.40 |
| P3 | 0909-1_R1 | 73 | 77 | 25.20 | 37.20 | 35.00 | 53.50 | 55.50 |
| P3 | 0909-6_D1 | 31 | 87 | 41.80 | 41.30 | 42.30 | 67.10 | 81.80 |
| P3 | 0909-6_R1 | 56 | 103 | 35.50 | 35.70 | 36.90 | 64.00 | 71.50 |
| P3 | 0915-6_D1 | 76 | 76 | 21.70 | 20.90 | 23.40 | 53.40 | 53.40 |
| P3 | 0915-6_R1 | 68 | 68 | 14.60 | 15.20 | 16.50 | 44.90 | 44.90 |
| P4 | pooled | 357 | 477 | 22.20 | 24.20 | 25.30 | 50.60 | 54.30 |
| P4 | D1 | 165 | 229 | 24.70 | 25.60 | 27.70 | 51.70 | 55.90 |
| P4 | R1 | 192 | 248 | 20.00 | 23.00 | 23.20 | 49.60 | 52.90 |
| P4 | 0909-1_D1 | 48 | 66 | 24.30 | 31.80 | 34.70 | 53.20 | 59.20 |
| P4 | 0909-1_R1 | 63 | 77 | 22.60 | 34.80 | 32.50 | 49.90 | 56.30 |
| P4 | 0909-6_D1 | 45 | 87 | 43.20 | 43.10 | 41.70 | 57.60 | 71.30 |
| P4 | 0909-6_R1 | 61 | 103 | 37.50 | 37.90 | 37.50 | 55.10 | 63.90 |
| P4 | 0915-6_D1 | 72 | 76 | 21.30 | 20.60 | 23.10 | 50.10 | 50.60 |
| P4 | 0915-6_R1 | 68 | 68 | 14.60 | 15.20 | 16.50 | 48.10 | 48.10 |

**Class S**

| pipeline | group | n_cov | n_all | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV | new | new (all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1-FR | pooled | 990 | 1238 | 38.20 | 49.90 | 49.40 | 51.50 | 49.10 | 48.20 | 50.30 | 67.50 | 49.70 | 51.90 |
| P1-FR | D1 | 475 | 545 | 39.50 | 48.80 | 48.10 | 53.80 | 49.10 | 48.70 | 52.30 | 70.70 | 49.50 | 51.00 |
| P1-FR | R1 | 515 | 693 | 37.00 | 51.00 | 50.60 | 49.10 | 49.00 | 47.70 | 48.40 | 64.20 | 49.90 | 52.70 |
| P1-FR | 0909-1_D1 | 158 | 162 | 31.10 | 45.70 | 45.30 | 45.90 | 44.20 | 44.40 | 46.30 | 63.00 | 45.90 | 46.10 |
| P1-FR | 0909-1_R1 | 213 | 217 | 29.70 | 46.20 | 45.80 | 41.30 | 43.80 | 43.20 | 40.50 | 59.40 | 49.30 | 49.60 |
| P1-FR | 0909-6_D1 | 224 | 290 | 57.60 | 61.00 | 62.20 | 74.50 | 63.80 | 63.80 | 72.60 | 89.90 | 63.90 | 67.00 |
| P1-FR | 0909-6_R1 | 228 | 399 | 57.00 | 70.20 | 69.80 | 77.80 | 70.10 | 71.20 | 76.70 | 84.10 | 65.60 | 71.30 |
| P1-FR | 0915-6_D1 | 93 | 93 | 32.00 | 40.50 | 37.60 | 43.10 | 40.60 | 39.00 | 39.40 | 61.30 | 39.70 | 39.70 |
| P1-FR | 0915-6_R1 | 74 | 77 | 28.50 | 38.90 | 38.80 | 32.50 | 36.00 | 30.90 | 32.10 | 51.80 | 34.30 | 34.90 |
| P1-QW | pooled | 990 | 1238 | 38.20 | 49.90 | 49.40 | 51.50 | 49.10 | 48.20 | 50.30 | 67.50 | 49.50 | 51.70 |
| P1-QW | D1 | 475 | 545 | 39.50 | 48.80 | 48.10 | 53.80 | 49.10 | 48.70 | 52.30 | 70.70 | 50.60 | 52.10 |
| P1-QW | R1 | 515 | 693 | 37.00 | 51.00 | 50.60 | 49.10 | 49.00 | 47.70 | 48.40 | 64.20 | 48.40 | 51.40 |
| P1-QW | 0909-1_D1 | 158 | 162 | 31.10 | 45.70 | 45.30 | 45.90 | 44.20 | 44.40 | 46.30 | 63.00 | 47.30 | 47.40 |
| P1-QW | 0909-1_R1 | 213 | 217 | 29.70 | 46.20 | 45.80 | 41.30 | 43.80 | 43.20 | 40.50 | 59.40 | 46.10 | 46.40 |
| P1-QW | 0909-6_D1 | 224 | 290 | 57.60 | 61.00 | 62.20 | 74.50 | 63.80 | 63.80 | 72.60 | 89.90 | 64.20 | 67.20 |
| P1-QW | 0909-6_R1 | 228 | 399 | 57.00 | 70.20 | 69.80 | 77.80 | 70.10 | 71.20 | 76.70 | 84.10 | 65.60 | 71.30 |
| P1-QW | 0915-6_D1 | 93 | 93 | 32.00 | 40.50 | 37.60 | 43.10 | 40.60 | 39.00 | 39.40 | 61.30 | 41.30 | 41.30 |
| P1-QW | 0915-6_R1 | 74 | 77 | 28.50 | 38.90 | 38.80 | 32.50 | 36.00 | 30.90 | 32.10 | 51.80 | 34.50 | 35.00 |
| P2 | pooled | 1029 | 1238 | 39.70 | 51.40 | 51.00 | 52.80 | 51.00 | 50.20 | 51.80 | 67.50 | 44.80 | 47.40 |
| P2 | D1 | 490 | 545 | 40.70 | 50.40 | 49.90 | 54.40 | 50.50 | 50.20 | 53.00 | 71.00 | 44.70 | 46.40 |
| P2 | R1 | 539 | 693 | 38.70 | 52.40 | 52.10 | 51.30 | 51.40 | 50.20 | 50.70 | 64.10 | 45.00 | 48.30 |
| P2 | 0909-1_D1 | 160 | 162 | 31.30 | 46.70 | 46.30 | 45.80 | 44.70 | 44.80 | 46.50 | 62.90 | 33.00 | 33.30 |
| P2 | 0909-1_R1 | 202 | 217 | 29.10 | 44.90 | 44.20 | 40.10 | 43.10 | 42.60 | 39.60 | 57.70 | 31.20 | 34.10 |
| P2 | 0909-6_D1 | 238 | 290 | 61.40 | 64.80 | 66.90 | 76.80 | 67.90 | 68.30 | 74.90 | 91.00 | 64.40 | 67.40 |
| P2 | 0909-6_R1 | 262 | 399 | 62.50 | 76.50 | 76.10 | 85.30 | 78.50 | 79.20 | 84.20 | 84.80 | 67.60 | 72.00 |
| P2 | 0915-6_D1 | 92 | 93 | 31.90 | 40.40 | 37.50 | 42.90 | 40.40 | 38.90 | 39.20 | 61.20 | 40.20 | 40.30 |
| P2 | 0915-6_R1 | 75 | 77 | 28.80 | 38.60 | 39.00 | 32.90 | 35.90 | 31.30 | 32.60 | 52.00 | 43.10 | 43.20 |
| P4 | pooled | 629 | 1238 | 34.00 | 42.50 | 42.30 | 43.00 | 41.90 | 41.60 | 42.20 | 63.10 | 65.80 | 73.80 |
| P4 | D1 | 286 | 545 | 33.50 | 40.00 | 39.80 | 44.20 | 40.10 | 39.90 | 42.80 | 66.80 | 63.70 | 71.80 |
| P4 | R1 | 343 | 693 | 34.50 | 45.00 | 44.80 | 41.80 | 43.70 | 43.30 | 41.50 | 59.40 | 67.90 | 75.60 |
| P4 | 0909-1_D1 | 105 | 162 | 27.30 | 39.00 | 38.90 | 38.50 | 38.40 | 39.10 | 40.20 | 61.10 | 61.50 | 68.30 |
| P4 | 0909-1_R1 | 147 | 217 | 26.00 | 38.60 | 38.00 | 34.60 | 38.20 | 37.90 | 34.80 | 56.50 | 63.80 | 69.80 |
| P4 | 0909-6_D1 | 128 | 290 | 51.60 | 53.00 | 55.10 | 65.00 | 55.60 | 54.70 | 62.50 | 85.40 | 77.90 | 86.40 |
| P4 | 0909-6_R1 | 143 | 399 | 66.00 | 77.10 | 74.30 | 76.90 | 77.00 | 77.90 | 75.30 | 79.60 | 90.40 | 95.10 |
| P4 | 0915-6_D1 | 53 | 93 | 27.10 | 31.20 | 29.30 | 35.10 | 30.40 | 29.50 | 30.90 | 59.50 | 55.60 | 60.30 |
| P4 | 0915-6_R1 | 53 | 77 | 25.80 | 32.70 | 35.00 | 28.70 | 29.20 | 27.80 | 28.50 | 49.70 | 58.60 | 61.30 |

### Error overlap J_same (Jaccard of identical errors vs own-speaker reference) on each new pipeline's covered subset

**Class C**

| pipeline | MOSS | FR | QW | P1-FR | P1-QW | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|---|
| P1-FR | 0.22 | 0.39 | 0.24 | - | 0.29 | 0.19 | 0.09 | 0.11 |
| P1-QW | 0.20 | 0.24 | 0.35 | 0.29 | - | 0.18 | 0.08 | 0.11 |
| P2 | 0.58 | 0.23 | 0.21 | 0.19 | 0.18 | - | 0.13 | 0.13 |
| P3 | 0.10 | 0.09 | 0.09 | 0.09 | 0.09 | 0.14 | - | 0.11 |
| P4 | 0.10 | 0.12 | 0.13 | 0.12 | 0.12 | 0.14 | 0.11 | - |

**Class D**

| pipeline | MOSS | FR | QW | P1-FR | P1-QW | P2 | P3 | P4 |
|---|---|---|---|---|---|---|---|---|
| P1-FR | 0.31 | 0.54 | 0.33 | - | 0.37 | 0.24 | 0.13 | 0.15 |
| P1-QW | 0.30 | 0.33 | 0.45 | 0.37 | - | 0.24 | 0.13 | 0.15 |
| P2 | 0.57 | 0.28 | 0.27 | 0.24 | 0.24 | - | 0.19 | 0.17 |
| P3 | 0.16 | 0.14 | 0.14 | 0.14 | 0.14 | 0.20 | - | 0.14 |
| P4 | 0.15 | 0.16 | 0.17 | 0.16 | 0.16 | 0.17 | 0.14 | - |

**Class S**

| pipeline | MOSS | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV | P1-FR | P1-QW | P2 | P4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1-FR | 0.17 | 0.30 | 0.26 | 0.18 | 0.19 | 0.18 | 0.15 | 0.08 | - | 0.27 | 0.15 | 0.09 |
| P1-QW | 0.18 | 0.20 | 0.19 | 0.15 | 0.28 | 0.25 | 0.18 | 0.08 | 0.27 | - | 0.16 | 0.10 |
| P2 | 0.60 | 0.18 | 0.18 | 0.16 | 0.19 | 0.19 | 0.16 | 0.10 | 0.15 | 0.16 | - | 0.10 |
| P4 | 0.11 | 0.12 | 0.12 | 0.11 | 0.12 | 0.12 | 0.11 | 0.11 | 0.11 | 0.12 | 0.12 | - |

### Precision-by-support (ORACLE/dev), pooled per class

Top non-MOSS option per slot / gap among old voters + the new group; split by its support among the old voters (k_old; C/D: FR, QW; S: 6 front-end voters + VV) and whether the new group supports it. Cell = precision (changed chars); precision = (changed − net)/(2·changed) vs own-speaker reference in [start−1, end+1].

**C + D**

| new_group | k_old | new does not support | new supports |
|---|---|---|---|
| P1-FR | 0 |  | 0.233 (1805) |
| P1-FR | 1 | 0.255 (2475) | 0.400 (1863) |
| P1-FR | 2 | 0.492 (365) | 0.616 (1107) |
| P1-QW | 0 |  | 0.223 (2044) |
| P1-QW | 1 | 0.278 (2510) | 0.372 (1700) |
| P1-QW | 2 | 0.524 (412) | 0.609 (1060) |
| P1 | 0 |  | 0.212 (2715) |
| P1 | 1 | 0.229 (1387) | 0.366 (2748) |
| P1 | 2 | 0.478 (161) | 0.601 (1289) |
| P2 | 0 |  | 0.263 (2375) |
| P2 | 1 | 0.298 (4349) | 0.529 (206) |
| P2 | 2 | 0.581 (1349) | 0.643 (129) |
| P3 | 0 |  | 0.233 (8836) |
| P3 | 1 | 0.274 (2750) | 0.425 (644) |
| P3 | 2 | 0.545 (859) | 0.667 (421) |
| P4 | 0 |  | 0.263 (8002) |
| P4 | 1 | 0.261 (2107) | 0.419 (980) |
| P4 | 2 | 0.564 (613) | 0.602 (680) |

**S**

| new_group | k_old | new does not support | new supports |
|---|---|---|---|
| P1-FR | 0 |  | 0.234 (815) |
| P1-FR | 1 | 0.183 (5613) | 0.358 (474) |
| P1-FR | 2 | 0.276 (2210) | 0.425 (731) |
| P1-FR | 3 | 0.339 (831) | 0.477 (464) |
| P1-FR | 4 | 0.447 (387) | 0.567 (413) |
| P1-FR | 5 | 0.561 (172) | 0.635 (259) |
| P1-FR | 6 | 0.521 (94) | 0.701 (259) |
| P1-FR | 7 | 0.750 (16) | 0.747 (91) |
| P1-QW | 0 |  | 0.245 (799) |
| P1-QW | 1 | 0.182 (5644) | 0.368 (433) |
| P1-QW | 2 | 0.272 (2309) | 0.443 (657) |
| P1-QW | 3 | 0.350 (890) | 0.477 (405) |
| P1-QW | 4 | 0.472 (423) | 0.554 (380) |
| P1-QW | 5 | 0.555 (199) | 0.651 (232) |
| P1-QW | 6 | 0.533 (90) | 0.696 (263) |
| P1-QW | 7 | 0.714 (14) | 0.753 (93) |
| P1 | 0 |  | 0.234 (1298) |
| P1 | 1 | 0.181 (5278) | 0.338 (712) |
| P1 | 2 | 0.250 (1788) | 0.413 (1076) |
| P1 | 3 | 0.302 (600) | 0.466 (675) |
| P1 | 4 | 0.424 (263) | 0.551 (533) |
| P1 | 5 | 0.537 (122) | 0.633 (309) |
| P1 | 6 | 0.466 (58) | 0.692 (295) |
| P1 | 7 | 0.625 (4) | 0.752 (103) |
| P2 | 0 |  | 0.266 (616) |
| P2 | 1 | 0.184 (6049) | 0.422 (160) |
| P2 | 2 | 0.300 (2961) | 0.615 (100) |
| P2 | 3 | 0.391 (1271) | 0.664 (67) |
| P2 | 4 | 0.485 (787) | 0.714 (63) |
| P2 | 5 | 0.581 (387) | 0.727 (44) |
| P2 | 6 | 0.657 (313) | 0.617 (47) |
| P2 | 7 | 0.744 (90) | 0.789 (19) |
| P4 | 0 |  | 0.206 (2655) |
| P4 | 1 | 0.170 (3800) | 0.394 (623) |
| P4 | 2 | 0.288 (1513) | 0.496 (356) |
| P4 | 3 | 0.328 (695) | 0.530 (251) |
| P4 | 4 | 0.492 (398) | 0.579 (170) |
| P4 | 5 | 0.548 (186) | 0.640 (132) |
| P4 | 6 | 0.647 (133) | 0.673 (136) |
| P4 | 7 | 0.718 (39) | 0.766 (62) |

### Per-config precision vs MOSS base on its class (ORACLE/dev) and gate (pooled ≥ 0.55)

| cfg | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| CHK-CD-w1.5 | 0.58 | 0.56 | 0.58 | 0.63 | 0.64 | 0.49 | 0.58 | 1546 | -251 | check (adopted) |
| CHK-S-V7-w3 | 0.61 | 0.63 | 0.63 | 0.59 | 0.68 | 0.55 | 0.62 | 1334 | -316 | check (adopted) |
| CD-P3-w1.5 | 0.56 | 0.59 | 0.61 | 0.66 | 0.64 | 0.56 | 0.60 | 1299 | -267 | PASS |
| CD-P3-w2 | 0.70 | 0.71 | 0.80 | 0.85 | 0.63 | 0.50 | 0.67 | 421 | -141 | PASS |
| CD-P1-w1.5 | 0.46 | 0.46 | 0.60 | 0.60 | 0.58 | 0.49 | 0.52 | 2722 | -89 | fail |
| CD-P1-w2 | 0.58 | 0.55 | 0.65 | 0.68 | 0.65 | 0.52 | 0.60 | 1300 | -261 | PASS |
| CD-P1P3-w1.5 | 0.50 | 0.51 | 0.61 | 0.61 | 0.61 | 0.52 | 0.55 | 2379 | -245 | PASS |
| CD-P1P3-w2 | 0.59 | 0.58 | 0.67 | 0.71 | 0.61 | 0.53 | 0.61 | 1432 | -304 | PASS |
| S-V7+P1-w3 | 0.60 | 0.59 | 0.64 | 0.61 | 0.61 | 0.57 | 0.61 | 1752 | -378 | PASS |
| S-V7+P2-w3 | 0.69 | 0.66 | 0.64 | 0.64 | 0.67 | 0.55 | 0.65 | 1006 | -297 | PASS |

Reproduction checks (segments differing from the adopted text): {'CHK-CD-w1.5': 0, 'CHK-S-V7-w3': 0}; P3-on-S vs the R14 VV voter: 0 mismatching segments.

P4 rule (covered-subset CER within 10 pp of MOSS?): C: P4 49.8 vs MOSS 21.1 → not within; D: P4 50.6 vs MOSS 22.2 → not within; S: P4 65.8 vs MOSS 34.0 → not within

### System scores (cpCER %, Δ vs adopted per recording; in-sample configs and LOSO composites)

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D (D1 mean) | S/I/D (R1 mean) | chars changed | picks | ORACLE better/worse segs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-pf2__CD-P3-w1.5 | in-sample | 31.37 | 31.42 | 28.51 (+0.20) | 27.13 (-0.11) | 46.71 (-0.07) | 52.38 (+0.08) | 18.90 (+0.19) | 14.76 (-0.19) | 0.20 | 13.82/4.75/12.81 | 15.42/4.17/11.83 | 680 | - | - |
| moss-pf2__CD-P3-w2 | in-sample | 31.61 | 31.62 | 28.43 (+0.12) | 27.15 (-0.08) | 47.13 (+0.35) | 52.81 (+0.52) | 19.26 (+0.55) | 14.89 (-0.05) | 0.55 | 14.07/4.91/12.63 | 15.76/4.21/11.65 | 1125 | - | - |
| moss-pf2__CD-P1-w2 | in-sample | 31.27 | 31.55 | 28.39 (+0.08) | 27.37 (+0.13) | 46.60 (-0.18) | 52.42 (+0.12) | 18.82 (+0.11) | 14.85 (-0.10) | 0.13 | 13.83/4.69/12.75 | 15.46/4.19/11.90 | 654 | - | - |
| moss-pf2__CD-P1P3-w1.5 | in-sample | 31.42 | 31.61 | 29.33 (+1.02) | 27.73 (+0.49) | 46.19 (-0.59) | 52.28 (-0.01) | 18.72 (+0.01) | 14.81 (-0.14) | 1.02 | 13.91/4.42/13.09 | 15.49/4.04/12.07 | 1222 | - | - |
| moss-pf2__CD-P1P3-w2 | in-sample | 31.26 | 31.47 | 28.39 (+0.08) | 27.25 (+0.01) | 46.51 (-0.27) | 52.35 (+0.05) | 18.87 (+0.16) | 14.81 (-0.14) | 0.16 | 13.76/4.62/12.87 | 15.35/4.14/11.98 | 755 | - | - |
| moss-pf2__loso-CD | LOSO | 31.64 | 31.64 | 29.33 (+1.02) | 27.73 (+0.49) | 46.71 (-0.07) | 52.38 (+0.08) | 18.87 (+0.16) | 14.81 (-0.14) | 1.02 | 14.05/4.58/13.01 | 15.56/4.04/12.04 | 960 | 20260909-1:CD-P1P3-w1.5 20260909-6:CD-P3-w1.5 20260915-6:CD-P1P3-w2 | 145/153 |
| moss-pf2__S-V7+P1-w3 | in-sample | 31.25 | 31.41 | 28.35 (+0.04) | 27.38 (+0.15) | 46.52 (-0.26) | 51.89 (-0.41) | 18.89 (+0.18) | 14.97 (+0.02) | 0.18 | 13.89/4.51/12.85 | 15.42/3.98/12.01 | 526 | - | - |
| moss-pf2__S-V7+P2-w3 | in-sample | 31.27 | 31.47 | 28.12 (-0.19) | 27.25 (+0.01) | 46.87 (+0.10) | 52.17 (-0.12) | 18.82 (+0.11) | 14.99 (+0.04) | 0.11 | 13.92/4.75/12.60 | 15.51/4.12/11.84 | 413 | - | - |
| moss-pf2__loso-S | LOSO | 31.37 | 31.51 | 28.35 (+0.04) | 27.38 (+0.15) | 46.87 (+0.10) | 52.17 (-0.12) | 18.89 (+0.18) | 14.97 (+0.02) | 0.18 | 13.91/4.68/12.79 | 15.51/4.05/11.95 | 518 | 20260909-1:S-V7+P1-w3 20260909-6:S-V7+P2-w3 20260915-6:S-V7+P1-w3 | 107/99 |
| moss-pf2__loso-CDxS | LOSO | 31.74 | 31.65 | 29.37 (+1.06) | 27.87 (+0.64) | 46.79 (+0.01) | 52.25 (-0.04) | 19.05 (+0.34) | 14.83 (-0.12) | 1.06 | 14.05/4.59/13.10 | 15.56/3.97/12.12 | 1478 | 20260909-1:CD-P1P3-w1.5+S-V7+P1-w3 20260909-6:CD-P3-w1.5+S-V7+P2-w3 20260915-6:CD-P1P3-w2+S-V7+P1-w3 | 252/252 |

- family CD: LOSO D1 31.64 / R1 31.64 vs 31.29 / 31.54, worst recording +1.02 → **FAIL**
- family S: LOSO D1 31.37 / R1 31.51 vs 31.29 / 31.54, worst recording +0.18 → **FAIL**
- family CDxS: LOSO D1 31.74 / R1 31.65 vs 31.29 / 31.54, worst recording +1.06 → **FAIL**

## B. Plain pipeline-level fusion of {P0, P1-FR, P2, P3} (no anchor privilege; in-sample)

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | S/I/D D1 | S/I/D R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| pipe-P0 | 31.27 | 31.49 | 28.31 | 27.23 | 46.78 | 52.29 | 18.71 | 14.95 | 13.9/4.7/12.7 | 15.5/4.1/11.9 |
| pipe-P1-FR | 39.27 | 37.35 | 42.11 | 42.94 | 50.95 | 49.94 | 24.77 | 19.15 | 21.4/4.2/13.7 | 19.5/4.1/13.8 |
| pipe-P2 | 34.50 | 32.96 | 30.02 | 32.60 | 53.15 | 50.58 | 20.33 | 15.70 | 15.8/6.1/12.6 | 13.9/6.6/12.5 |
| pipe-P3 | 63.14 | 51.13 | 52.53 | 46.82 | 103.94 | 85.74 | 32.96 | 20.84 | 22.3/11.9/28.9 | 16.5/9.2/25.4 |
| moss-pf2__B-rover | 39.24 | 37.68 | 38.48 | 36.85 | 49.48 | 50.13 | 29.76 | 26.07 | 13.8/5.0/20.5 | 12.2/4.9/20.6 |
| moss-pf2__B-mbr | 31.27 | 31.49 | 28.31 | 27.23 | 46.78 | 52.29 | 18.71 | 14.95 | 13.9/4.7/12.7 | 15.5/4.1/11.9 |

B-mbr picks (reference-free, per recording): 20260909-1_D1: P0, 20260909-1_R1: P0, 20260909-6_D1: P0, 20260909-6_R1: P0, 20260915-6_D1: P0, 20260915-6_R1: P0

B-rover voters per Nemotron segment (count of non-abstaining pipelines): 0909-1_D1: 1→9, 2→4, 3→80, 4→597; 0909-1_R1: 1→11, 2→32, 3→65, 4→576; 0909-6_D1: 1→71, 2→107, 3→339, 4→244; 0909-6_R1: 1→75, 2→170, 3→173, 4→274; 0915-6_D1: 1→21, 2→9, 3→62, 4→514; 0915-6_R1: 1→14, 2→12, 3→72, 4→497

Summed symmetric cp distance (cpCER as a fraction, one pipeline as pseudo-reference, averaged both directions) to the other three pipelines; lower = more central:

| recording | P0 | P1-FR | P2 | P3 |
|---|---|---|---|---|
| 20260909-1_D1 | 1.00 | 1.40 | 1.00 | 1.60 |
| 20260909-1_R1 | 1.00 | 1.40 | 1.00 | 1.40 |
| 20260909-6_D1 | 2.00 | 2.20 | 2.00 | 3.40 |
| 20260909-6_R1 | 1.90 | 2.00 | 1.90 | 2.70 |
| 20260915-6_D1 | 0.50 | 0.70 | 0.60 | 0.90 |
| 20260915-6_R1 | 0.30 | 0.50 | 0.40 | 0.50 |

## C. Segment-level union (P1-FR segments ≥ 1 s where the anchor's same speaker is absent)

| cfg | recording | inserted | inserted_chars |
|---|---|---|---|
| U-t0.3 | 20260909-1_D1 | 2 | 15 |
| U-t0.3 | 20260909-1_R1 | 7 | 48 |
| U-t0.3 | 20260909-6_D1 | 52 | 414 |
| U-t0.3 | 20260909-6_R1 | 123 | 1046 |
| U-t0.3 | 20260915-6_D1 | 1 | 6 |
| U-t0.3 | 20260915-6_R1 | 3 | 15 |
| U-t0.5 | 20260909-1_D1 | 3 | 27 |
| U-t0.5 | 20260909-1_R1 | 8 | 56 |
| U-t0.5 | 20260909-6_D1 | 69 | 574 |
| U-t0.5 | 20260909-6_R1 | 138 | 1179 |
| U-t0.5 | 20260915-6_D1 | 4 | 20 |
| U-t0.5 | 20260915-6_R1 | 7 | 35 |

| system | kind | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D (D1 mean) | S/I/D (R1 mean) | chars changed | picks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-pf2__U-t0.3 | in-sample | 31.86 | 31.88 | 28.35 (+0.04) | 27.38 (+0.15) | 48.50 (+1.72) | 53.36 (+1.06) | 18.74 (+0.03) | 14.90 (-0.04) | 1.72 | 13.99/5.91/11.97 | 15.25/6.95/9.68 | 1544 | - |
| moss-pf2__U-t0.5 | in-sample | 32.05 | 32.13 | 28.36 (+0.05) | 27.43 (+0.20) | 49.03 (+2.25) | 54.05 (+1.76) | 18.77 (+0.06) | 14.92 (-0.03) | 2.25 | 14.18/6.32/11.55 | 15.27/7.42/9.45 | 1891 | - |
| moss-pf2__loso-U | LOSO | 31.86 | 31.88 | 28.35 (+0.04) | 27.38 (+0.15) | 48.50 (+1.72) | 53.36 (+1.06) | 18.74 (+0.03) | 14.90 (-0.04) | 1.72 | 13.99/5.91/11.97 | 15.25/6.95/9.68 | 1544 | 20260909-1:U-t0.3 20260909-6:U-t0.3 20260915-6:U-t0.3 |

Family U: LOSO D1 31.86 / R1 31.88 vs 31.29 / 31.54, worst +1.72 → **FAIL**

## GPU

P1 ASR: 12 worker runs, 8.3 GPU-process minutes (wall incl. model load; decode 7.0 min), peak 5.2 GB. Everything else CPU.

## Pre-registration (verbatim, written before any number)


Written 2026-12-12 15:10 JST, before any number of this experiment was computed (no P1 transcript, no candidate
mapping, no dev statistic, no score). Known beforehand: all ledger numbers up to R14 (adopted `moss-r14a__V7-F2-w3`
D1 31.27 / R1 31.49, family LOSO 31.29 / 31.54; per recording D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95;
P2 `moss-chunk600-nemolink__hung+c0.05` 34.50 / 32.96; P3 `vibevoice_asr-v2` 63.14 / 51.13; P4
`doverlap-S1-exclusive__sensevoice__none` 57.88 / 54.74; P1-11 fusion failure; R14-A precision-by-support).

**Adoption rule**: a family's LOSO composite ≤ 31.29 (D1) and ≤ 31.54 (R1), and no recording of the LOSO composite worse
than the adopted best (in-sample per recording) by > 0.3 pp. Protocol: D1 and R1 independent tracks, never combined;
one parameter set shared by both devices; LOSO = hold out one session (both devices), pick on the other 4 recordings by
mean cpCER (`clean_seg_asr.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (library behind
`scripts/score_systems.py`); every final hyps set is re-scored with `scripts/score_systems.py` into `scored/`.
References only in dev / ORACLE rows. No training. No family is extended after results are seen.
Code: `mtasr/ensemble/pipeline_fusion.py` (library reuse, nothing modified: asr_ens, asr_ens2, ovl_retx, fe_fusion,
fe_fusion2, r14, diar_guided, clean_seg_asr, ovl_tse, p2score).

## Pipelines
- **P0** anchor = adopted `moss-r14a__V7-F2-w3` (segments, labels and times identical to the round-4 system
  `moss-diarg__nemotron3__beam2__M3-diar+c0.05`; base text for voting = round-4 text, as in R6-B/R7-B/R12-A/R14-A).
- **P1** Nemotron-segmented cascade (new): every segment of `results/phase2/diar_guided/rttm/nemotron3/<rec>.rttm` with
  duration ≥ 0.6 s (max RTTM segment is 8.5 s, so no splitting), crop padded 0.2 s, transcribed by FireRedASR2-AED
  (`P1-FR`) and Qwen3-ASR-1.7B (`P1-QW`) with the existing workers (`clean_seg_workers`, own venvs, batch settings of
  `asr_ens.WORKER_BATCH`); cache `results/phase2/pipeline_fusion/asr/nemo_seg/<model>/<rec>.json`. Speaker = the RTTM
  label (= Nemotron column, native, no mapping). Standalone systems `hyps/nemo-cascade__fireredasr2` and
  `hyps/nemo-cascade__qwen3asr` (all ≥ 0.6 s segments, text as decoded; empty texts dropped) scored for the record.
- **P2** `moss-chunk600-nemolink__hung+c0.05`; **P3** `vibevoice_asr-v2`; **P4** `doverlap-S1-exclusive__sensevoice__none`.
  P2–P4 speakers Hungarian-mapped onto Nemotron with `asr_ens.nemo_of` (R6-C/R14-A rule, threshold 0.5).

## Segment classes (on the anchor; all reference-free, existing definitions)
C = clean ≥ 1 s (`asr_ens.b_targets`), D = dom80 (`asr_ens2.ovl_targets(k, 0.8)`), S = the 1,238 extracted overlapped
segments (`ovl_retx.extract_info`). Segments < 1 s are never changed.

## A. Cross-pipeline text fusion, per class, anchor-privileged
**Candidate text** of pipeline p for anchor segment i (Nemotron speaker n_i = `asr_ens.nemo_of(anchor)`): the R6-C /
R14-A rule `asr_ens.candidates` (p's segments on n_i overlapping [start_i, end_i] by ≥ 50 % of their own duration — full
text — or by ≥ 50 % of the anchor segment's duration — text clipped by uniform char spreading), concatenated in time
order. p **abstains** if n_i is None or nothing qualifies (rates reported per pipeline × class × recording, with reason).
Abstaining voters do not vote (they are NOT counted as empty text).

**Dev (ORACLE target, reported regardless of any gate)**, per class (C, D, S), per pipeline (P1-FR, P1-QW, P2, P3, P4)
and the existing voters (C/D: MOSS, FR, QW of the clean/ovl80 caches; S: MOSS, 6 front-end voters, VV = P3):
1. segment CER vs the own-speaker reference in [start, end] (speaker = cpCER assignment of the adopted system,
   `ovl_tse.ref_text_in`), (a) on the subset covered by the pipeline (all texts on the same segments), (b) pipeline CER
   with abstentions as empty text;
2. error overlap J_same / J_pos (`fe_fusion2.err_sets`) between each new pipeline and the existing voters on its covered
   subset;
3. precision-by-support (R12-A/R14-A definition: (changed − net)/(2·changed) vs own-speaker reference in
   [start−1, end+1]) of the top non-MOSS option per slot/gap, split by support among the existing voters (C/D: k2 of
   FR, QW; S: k7 of the 6 voters + VV) × whether the new pipeline supports it (yes / no), per new pipeline (P1-FR,
   P1-QW, P1 = either P1 voter, P2, P4; P3 on C/D).

**Configs (fixed, 8)** — weighted char-ROVER `asr_ens.vote(base, voters, w_anchor=w, k_min=1, sub_only=False)`, every
voter weight 1:
- family (i) **C+D** (S keeps the adopted text): voters FR + QW + extra set X, MOSS weight w:
  `CD-P3-w1.5`, `CD-P3-w2`, `CD-P1-w1.5`, `CD-P1-w2`, `CD-P1P3-w1.5`, `CD-P1P3-w2`
  (X = {P3}; {P1-FR, P1-QW}; {P1-FR, P1-QW, P3}). FR/QW texts as in R7-B (`asr_ens2.cand`, missing = empty, exactly
  the adopted rule); reproduction check: X = ∅, w = 1.5 must give the adopted text on every C/D segment.
- family (ii) **S** (C/D keep the adopted text): V7 (6 voters + VV, R14-A `r14.a_seg` inputs) + X, MOSS w3:
  `S-V7+P1-w3` (X = {P1-FR, P1-QW}), `S-V7+P2-w3` (X = {P2}). Reproduction check: X = ∅ must give the adopted text.
**Gate**: pooled per-config precision (dev; config text vs MOSS base, on its class) ≥ 0.55. Scoring + LOSO only for
gated configs. Family LOSO composite = gated configs of that family (order as listed): `hyps/moss-pf2__loso-CD`,
`hyps/moss-pf2__loso-S`; in-sample hyps `hyps/moss-pf2__<cfg>`. If both families have a gated config, the composition
`hyps/moss-pf2__loso-CDxS` (per fold: the (i) pick's C/D texts + the (ii) pick's S texts; no new selection) is also
scored and tested with the same rule. Reported per family: in-sample + LOSO per recording, S/I/D, chars changed vs the
adopted system, ORACLE improved / worse segments of the change vs the adopted system (`asr_ens.oracle_changes`).
**P4** enters no scored config unless its pooled covered-subset segment CER on a class is within 10 pp of MOSS's on the
same segments; if that happens on a class, it is reported but NOT added (the family is fixed above; noted as a lead).

## B. Plain pipeline-level fusion (no anchor privilege), in-sample only
Pipelines {P0, P1-FR, P2, P3}. Common frame: the Nemotron RTTM segments ≥ 0.6 s (P1's segmentation; speaker N<k>).
For each such segment, each pipeline's candidate text by the same `candidates` rule (P1-FR: its own text; P0/P2/P3 via
their Nemotron mapping; abstention = no vote). **B-rover**: equal-weight char-ROVER — backbone = the medoid candidate
(min summed Levenshtein to the others; ties → order P0, P1-FR, P2, P3), all other non-abstaining candidates weight 1,
backbone weight 1 (`fe_fusion.medoid_rover`). **B-mbr**: per recording, choose the whole pipeline (its own complete
output, own segmentation) with the minimum summed reference-free cp distance to the other three (meeteval cpWER on
normalised characters with one system as pseudo-reference, symmetrised by averaging both directions). In-sample cpCER
per recording for both, compared with P0; no adoption claim (no parameters, but not LOSO-eligible as a tuned family —
reported as in-sample; selection by B-mbr is reference-free so its score is also its LOSO score).

## C. Segment-level union where the anchor has nothing
On top of the adopted system: each P1 segment ≥ 1 s with a non-empty P1-FR text whose Nemotron speaker n has an anchor
partner label (inverse of the anchor's Nemotron Hungarian map) is inserted (speaker = that label, times = the RTTM
segment, text = P1-FR) if the summed time overlap of anchor segments with that same label is < t × its duration.
Configs `U-t0.3`, `U-t0.5` (family of 2, LOSO `hyps/moss-pf2__loso-U`). Reported: inserted segments / chars per
recording, skipped for unmapped speaker, in-sample + LOSO per recording, S/I/D. Adoption rule as above.

## Bookkeeping
GPU minutes from worker logs (`gpu_runs.jsonl`); log `logs/phase2/pipeline_fusion*.log`; results `results.md`,
`results.csv`. In-sample vs LOSO stated on every number.


