## Summary and interpretation

Code `mtasr/ensemble/r21.py`; logs `logs/phase2/r21_{gpu,standalone,a,b,c,score,report}.log`; GPU 56 process-minutes. TSE took 12 min, embeddings 2.5, Qwen3 12.7 and FireRed 28.8; every process stayed ≤ 6.4 GB. All numbers are dev; in-sample vs LOSO is stated on each one.

**Standalone pipelines (no parameters, so in-sample = LOSO).**
- **P-TSE with VAD segmentation fails as a system:** 181 / 185 (FireRed), 193 / 195 (Qwen3).
  - Insertions are 147–167 %.
  - WeSep BSRNN is close to an identity on this audio (F28). Each speaker's stream carries everyone's speech: Silero hears 55–85 min across the K streams of a ~20-min recording. "Stream = speaker" therefore copies the whole conversation onto every label.
- **P-TSE with nemoseg segmentation (own Nemotron activity ± 0.3 s)** is a real system.
  - FireRed 41.45 / 38.67 (DER 22 / 23); Qwen3 41.86 / 38.97.
  - This is about P1 + 2 pp (P1 Nemotron-RTTM FireRed cascade: 39.27 / 37.35). The TSE stream adds nothing over the mixture; the dilated segments add some cross-talk.
- **P-CSS:** 53.6 / 48.1. **P-MF2:** 50.7 / 48.1.
  - Both are deletion-dominated (D 19–29 %).
  - Embedding attribution abstains on 6–14 % of segments, but 35–42 % on the hard session 20260909-6 (median margin 0.06–0.08 there vs 0.22–0.31 elsewhere).
  - CSS stream 1 is empty in 5 / 6 recordings.
- All pipelines produce the right speaker count (4 / 4 / 4 / 4 / 3 / 4).
- Ranking: nemoseg TSE ≈ P1 < MF2 ≈ CSS ≪ VAD-TSE. The adopted system (31.18 / 31.41) is 7–22 pp better than any of them.

**Independence (ORACLE/dev).**
- Identical-error Jaccard of the new pipelines vs MOSS is 0.15–0.18 on CD and 0.12–0.14 on S. Vs the existing voters it is 0.12–0.27, and vs VibeVoice 0.07–0.08.
- TSE-fr vs TSE-qw is 0.27–0.40, as expected for the same stream and segmentation.
- The voters are independent but weak. On their covered S segments:
  - TSE: 71–73 vs MOSS 46.
  - CSS / MF2: 56–57 vs MOSS 33. They cover only the easier 54–57 % of S.
- Precision-by-support (plain Levenshtein, F34): a new pipeline agreeing raises the precision of the top non-MOSS option at every support level.
  - S, k_old = 4: 0.43 → 0.59 (TSE-fr).
  - S, k_old = 6: 0.51 → 0.70.
  - CD, k_old = 2: 0.53 → 0.62.
  - Alone they are poor: k_old = 0 gives 0.13–0.18.

**A (anchor-privileged, 1-best voters added to the adopted CN-n5 fusion).**
- The reproduction check is exact: 0 differing segments.
- 8 of 10 configs pass the 0.55 gate; CD-TSEfrqw (0.54) and CD-ALL (0.49) fail.
- **CD family fails:** LOSO 31.44 / 31.58, worst +0.74 on 20260909-1_D1. On clean / dom80 the adopted CN rule is already at 0.61 precision, and one more 1-best vote tips weak 2-vote edits through.
- **S family passes the pre-registered rule:** LOSO **31.12 / 31.35** vs 31.21 / 31.44, worst recording +0.09 (20260909-1_R1).
  - Every fold picks `S-TSEfrqw`.
  - It changes 536 characters vs the adopted system; ORACLE 175 better / 64 worse segments.
  - In-sample S configs are 31.11–31.17 / 31.35–31.40. Every one of them is ≤ the adopted 31.18 / 31.41 and the worst recording is ≤ +0.15, so the result does not hinge on one config.
- **CDxS composition fails:** 31.38 / 31.52, because of CD.
- Caveat: the gain is −0.06 / −0.06 in-sample and −0.09 / −0.09 vs the adopted LOSO. That is the same order as the fold noise seen in R13-A / R17-B / R18.
- Mechanism: the VAD-TSE transcript, mapped onto the anchor's segment by speaker label and time, is a re-decode of the overlapped speech with different boundaries and longer context than the anchor-cropped voters. It acts as one more independent "yes" vote on S edits that already have 4–6 supporters, which is the R12-A effect in a different form.
- Cost: about 41 GPU-min of TSE + VAD-stream ASR per 6 recordings for this voter (two ASRs on K × the speech).

**B (SS+ASR pipelines fused without MOSS).**
- Equal-weight ROVER of {TSE-fr, TSE-qw, CSS, MF2} on the Nemotron frame: **47.57 / 45.20**.
  - That is better than every input except nemoseg (not an input), but 16 / 14 pp behind the adopted system.
  - Deletions are 24–25 %. On 20260909-6, only 2–3 voters remain on most segments.
- The reference-free MBR picks the adopted system on 6 / 6 recordings, so `moss-r21__B-mbr` equals the adopted system. It formally meets the rule, but only as a tie; it is not an improvement.

**C (union where the anchor has no same-speaker segment).**
- VAD variant: +100 to +180 pp (it inserts the whole conversation under every label).
- Nemoseg variant: +4.8 to +8.8 pp on 20260909-6 (both devices) and +0.1 to +0.6 elsewhere.
- Family LOSO 32.90 / 33.42, worst +5.82 → **FAIL**. As in R15-C, the anchor's "missing" speaker time is mostly Nemotron false alarm or the other speaker's speech.

**Verdicts.**
- A-S (`moss-r21__loso-S`, S-TSEfrqw): **PASS** (31.12 / 31.35 LOSO, worst +0.09). It is a candidate for adoption; the gain is small and costs about 41 GPU-min. The ledger owner decides.
- A-CD: FAIL. A-CDxS: FAIL. C: FAIL.
- B-rover: no adoption claim (47.6 / 45.2). B-mbr: equals the adopted system (no change).
- As standalone systems, complete SS + single-speaker-ASR pipelines confirm F1 / F14 / F28 / F29. None of the available front-ends separates this audio. Their value is only as weak, independent votes.

`EXPERIMENT_LEDGER.md`, `FAILURE_ANALYSIS.md` and `BEST_SYSTEM_*.md` were not edited.
