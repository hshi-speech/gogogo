## Verdict
**STOPPED at gate 2.** The ceiling is large: replacing the 1,248 S segments with perfect own-speaker text would give
**−6.35 pp on D1 and −6.29 pp on R1** (31.81 → 25.47, 31.99 → 25.70), so gate 1 passed. But FireRed and Qwen3 do not
become reliable on these segments after extraction. When both agree on a character that differs from MOSS, they are
right as often as wrong. Pooled agreement precision for agreed substitutions, scored against the own-speaker
reference, is **0.498 on tse and 0.480 on sep**, against 0.505 on the raw crop. The pre-registered threshold was 0.55.
So step 6 (the 8-config family and LOSO) was not run. No `hyps/moss-ovlretx__*` were written, and the adopted best stays
`moss-asrens2__ovldom__B-dom80` (31.81 / 31.99). In-sample = LOSO for the ceiling, which has no parameter.

## Reading
1. **S is large.** It holds 1,248 segments and 58.8 min of audio (602 / 703 / 644 / 777 / 429 / 375 s per recording).
   This is the real home of the overlapped error, unlike R9-A's 3.7 min. 10 segments of 20260915-6_D1 (speaker S04,
   no qualifying enrolment segment) were not extracted.
2. **WeSep TSE does almost nothing to these crops.** The ASR texts on the TSE output are identical to those on the raw
   crop for 47 % of the (segment, model) pairs. The speaker-margin gain is small: cos_own − cos_other goes from
   0.13 (raw) to 0.18 (tse). On 20260909-6, the hardest session, it moves 0.10 → 0.10 (D1) and 0.05 → 0.06 (R1). The
   only local checkpoint was trained on English VoxCeleb1 mixtures of two speakers, and on this data it behaves close
   to an identity (F1/F14 again). MossFormer2 changes the signal more: the stream's cosine drops overall (0.44 own),
   and the margin is larger on 20260909-1 / 20260915-6. But that makes the ASRs **worse**: pooled FR CER is 60.5 on
   sep vs 59.2 on raw, and 20260909-6 sep is 100.6 vs 91.6.
3. **On S both external ASRs are far behind MOSS.** Pooled segment CER against the own-speaker reference is
   MOSS 45.9 vs FR 58.6 / QW 57.5 on tse, 59.2 / 58.4 on raw and 60.5 / 58.7 on sep. That is a 12–15 pp gap, against
   a 3–4 pp gap on clean segments (R6-B). MOSS leads in every session and on every version. The closest case is
   20260915-6_R1 QW-tse at 31.4 vs 29.0.
4. **Agreement is a coin flip.** Agreed substitutions cover about 6–7 % of MOSS characters on every version. Their
   precision is 0.41–0.64 per recording and 0.48–0.50 pooled. Agreed insertions, which would be the "completion"
   lever, are worse: 0.19–0.25 pooled precision on own-speaker text. When both ASRs agree on extra characters, those
   characters are mostly the other speaker's words or hallucinations. Even the cosine-gated subset is below
   threshold: on segments with tse margin ≥ 0.1 (63 %), precision is 0.52 (sub) and 0.35 (ins). With the R6-B/R7-B
   all-speaker target, precision is 0.50–0.53, also below 0.55.
5. **Implication.** The 6.3 pp ceiling exists, but no local candidate source can reach it. On these mixtures, neither
   enrolment-conditioned extraction (WeSep, out of domain) nor blind 2-speaker separation (MossFormer2) produces audio
   on which off-the-shelf ASRs beat or usefully complement MOSS. Re-transcription of overlapped segments would need an
   in-domain Chinese TSE model (for example trained on AISHELL/AliMeeting-style mixtures, which is out of scope since
   there is no training here) or an ASR that is itself overlap-aware. This extends F20 / F27: on mixtures the
   agreement signal that worked on clean and dom80 segments is gone.

Rules respected: D1 and R1 were never combined, references were used only in ORACLE/dev rows, the family was not
extended or run after gate 2 failed, and no training was done. GPU use was ≈ 18 min of process time with peak
≤ 5.9 GB, one recording per process. The ≈ 9 min of extraction includes ERes2Net, WeSep and MossFormer2 loads
(tse 2.0 min, sep 4.8 min of compute). ASR took 9.3 min: FireRed 6.1, Qwen3 3.2.
