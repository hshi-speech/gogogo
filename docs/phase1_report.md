# EAR-1 Multi-path Speaker-aware ASR Ensemble — Phase 1 Report

Date: 2026-12-12. Dev data: EAR-1 ESR-ON, 3 sessions (20260909-1, 20260909-6, 20260915-6) × 2 devices (D1, R1), 16 kHz, ~26 min each, 4–5 speakers. D1 and R1 are scored as independent single-channel tracks and were never combined during inference or fusion.

All numbers below are from `results/phase1/` (re-generated 2026-12-12 over 43 result dirs) and `results/summary.md`. Every number that uses reference information at inference time is marked **ORACLE**. Nothing in this report is derived from synthetic tests.

---

## 1. Status of the four recognition paths

| Path | Systems | Status |
|---|---|---|
| **A** Diarization-first | CAM++ (ModelScope), pyannote 3.1, pyannote community-1 (overlap-aware / exclusive), ERes2NetV2 embedding-cluster, **DOVER-Lap** fusion of RTTMs (4 system sets, overlap-aware and exclusive), × Paraformer-large / SenseVoice-Small / Whisper large-v3 | **Completed** (all 6 recordings) |
| **B** End-to-end multi-talker | **MOSS-Transcribe-Diarize** (0.9B, whole 26-min file in one pass) | **Completed**. Other E2E candidates surveyed, not run (eligibility unconfirmed) |
| **C** Separation-first | MossFormer2, SepFormer 2/3-mix, Conv-TasNet (overlap_ss strategy); **PixIT** | SS backends completed. **PixIT unavailable**: depends on gated repo `pyannote/separation-ami-1.0`, not yet authorised (HTTP 403) |
| **D** Target-speaker | WeSep BSRNN (VoxCeleb1 ckpt) and SS+select surrogate, with CAM++ enrollments (round 1) and ERes2NetV2 enrollments on community-1 exclusive diarization restricted to overlap regions (round 2) | **Completed**; no variant improved overlap CER |

Diagnostics also completed: oracle-segmentation ASR ceiling (ORACLE), speaker-embedding bake-off on clean reference segments (ERes2NetV2 wins: 4.4 % EER vs 6.8 % CAM++; session 20260909-6 is 20–26 % EER for every model).

## 2. Unified hypotheses and scoring

- Every system is exported to `hyps/<system>/<session>_<device>.jsonl` with keys `session, device, speaker, start, end, text, confidence, system` + `provenance`. Overlapping segments and backchannels are preserved; text is raw model output. **No system emits a confidence**; the field is null everywhere.
- Scorer: meeteval cpWER on normalised characters (= cpCER), DER via pyannote.metrics (collar 0.25, overlap scored), CER_ovl / CER_nonovl by reference-region. **Equivalence check** against the pipeline's `metrics.json`: cpCER, CER, tcpCER, CER_ovl, CER_nonovl match exactly on all 240 (run, recording) pairs; DER matches within 0.01 pp on 196/240, the rest (enhancement runs) differ ≤ 0.2 pp because the pipeline merges <0.5 s same-speaker gaps in the RTTM but not in `segments.json` (applying the merge reproduces the numbers). The Path D `tse_overlap` runs additionally have RTTM speech absent from `segments.json` (≤ 0.76 pp DER); this is a pipeline inconsistency to fix.
- **The official scoring implementation was not provided**; equivalence to it is unverified.

## 3. Independent system results (mean over the 3 sessions, %)

Key systems only; full tables in `results/phase1/systems_{D1,R1}.md`. spk err = hypothesised − reference speaker count.

### D1

| System | cpCER | spk err | DER | miss | FA | CER | CER_ovl | CER_nonovl |
|---|---|---|---|---|---|---|---|---|
| **MOSS-Transcribe-Diarize (E2E)** | **38.72** | −0.33 | 26.65 | 16.65 | 3.27 | 34.03 | 37.84 | 26.90 |
| ORACLE segmentation + SenseVoice | 46.06 | 0 | 0.44 | 0 | 0.44 | 48.91 | 54.94 | 35.20 |
| ORACLE segmentation + Paraformer | 48.10 | 0 | 0.44 | 0 | 0.44 | 51.30 | 58.26 | 33.26 |
| DOVER-Lap S1 exclusive + SenseVoice | 57.88 | −1.67 | 37.55 | 21.86 | 3.09 | 44.01 | 49.79 | 38.38 |
| DOVER-Lap S2 exclusive + Paraformer | 58.03 | −1.67 | 37.08 | 21.79 | 3.14 | 41.94 | 47.06 | 35.99 |
| DOVER-Lap S1 exclusive + Paraformer | 58.29 | −1.67 | 37.55 | 21.86 | 3.09 | 41.88 | 47.11 | 36.48 |
| community-1 exclusive + SenseVoice | 58.35 | −1.67 | 37.49 | 21.10 | 3.79 | 44.26 | 49.99 | 38.36 |
| community-1 exclusive + Paraformer | 59.49 | −1.67 | 37.49 | 21.10 | 3.79 | 42.73 | 47.77 | 36.85 |
| CAM++ + Paraformer (baseline) | 59.86 | −1.67 | 41.21 | 30.7 | 1.6 | 46.22 | 50.74 | 40.91 |
| CAM++ + Whisper large-v3 | 68.87 | −1.67 | 41.21 | 30.7 | 1.6 | 64.58 | – | – |

### R1

| System | cpCER | spk err | DER | miss | FA | CER | CER_ovl | CER_nonovl |
|---|---|---|---|---|---|---|---|---|
| **MOSS-Transcribe-Diarize (E2E)** | **37.83** | 0.00 | 28.99 | 14.63 | 4.85 | 31.67 | 35.66 | 26.43 |
| ORACLE segmentation + SenseVoice | 43.38 | 0 | 0.44 | 0 | 0.44 | 46.43 | 52.48 | 33.24 |
| ORACLE segmentation + Paraformer | 44.87 | 0 | 0.44 | 0 | 0.44 | 48.44 | 55.43 | 30.72 |
| pyannote 3.1 + Paraformer, ORACLE speaker count | 52.16 | 0 | 33.59 | 15.22 | 5.95 | 42.51 | 47.32 | 36.33 |
| DOVER-Lap S1 exclusive + SenseVoice | 54.74 | −1.67 | 37.16 | 21.82 | 3.39 | 40.83 | 46.27 | 36.79 |
| community-1 exclusive + SenseVoice | 54.90 | −1.67 | 36.99 | 20.98 | 4.07 | 41.26 | 46.70 | 36.06 |
| DOVER-Lap S1 exclusive + Paraformer | 55.24 | −1.67 | 37.16 | 21.82 | 3.39 | 38.48 | 43.95 | 34.39 |
| community-1 exclusive + Paraformer | 55.82 | −1.67 | 36.99 | 20.98 | 4.07 | 39.47 | 44.81 | 34.48 |
| community-1 excl. + Paraformer + tse_overlap WeSep (-disc) | 56.53 | −1.67 | 35.97 | 19.15 | 4.66 | 40.26 | 45.51 | 34.91 |
| CAM++ + Paraformer (baseline) | 67.97 | −2.33 | 41.05 | – | – | 39.53 | 44.84 | 35.03 |

Per-recording MOSS cpCER: 31.7 / 32.6 (20260909-1 D1/R1), 64.3 / 60.0 (20260909-6), 20.2 / 20.9 (20260915-6). MOSS hypothesises the correct speaker count on 5/6 recordings (4 on 20260915-6_D1 vs 5). Every cascade hypothesises 2 speakers on both 4-speaker sessions.

Observations:
1. The E2E model is **≈ 19 pp (D1) / 17 pp (R1) better than the best cascade** and beats even ORACLE-segmentation cascades by 7–9 pp.
2. Overlap-aware cascade diarization halves miss (27 → 15 %) but worsens the transcript, because both overlapped speakers' segments are transcribed from the mixture and duplicate text. The exclusive (one-speaker-per-frame) variant is the best cascade configuration.
3. DOVER-Lap over the three pyannote variants (S1) gains ≈ 1 pp cpCER over the best single cascade; adding CAM++ or the embedding-cluster system (S2–S4) hurts.
4. No separation or TSE variant improved CER_ovl (best cascade 46.29 → 47.1–49.2 after TSE). Misses/deletions fall, substitutions/insertions rise more; losses concentrate in 20260909-6 (2 hypothesised speakers for 4).
5. Even with ORACLE segmentation, CER on non-overlapped speech is 30–35 % and on overlapped speech 52–58 %: ASR on this far-field conversational data is itself a major error source.

## 4. Complementarity analysis (all ORACLE, reference-aware)

Window = one reference utterance; hypothesis characters are assigned to windows by time; "correct" = window CER ≤ 0.2. Window-based sums over-count global cpCER errors by ×1.08–1.22 (boundary effects), so the oracles below are slightly pessimistic.

| Quantity | D1 | R1 |
|---|---|---|
| Best-system-per-session ORACLE (mean cpCER) | 38.72 (MOSS wins all 3) | 37.83 (MOSS wins all 3) |
| MOSS alone | 38.73 | 37.83 |
| Pairwise ORACLE: MOSS + best partner | 36.03 (+ CAM++/Whisper) | 33.95 (+ DOVER-Lap S3 excl.) |
| Pairwise ORACLE: MOSS + baseline cascade | 36.12 | 34.79 |
| Pairwise ORACLE: MOSS + community-1 excl. | 36.82 | 34.88 |
| Pairwise ORACLE: best cascade-only pair | 48.55 | 46.81 |
| All-system ORACLE (34 non-oracle systems) | 33.48 (29.93 / 50.48 / 20.03 per session) | 31.81 (29.45 / 50.61 / 15.37) |
| Windows won by MOSS (strictly) | 70.8 % (37.3 %) | 71.4 % (36.0 %) |
| Utterances correct by **no** system | 1465 / 1961 = 74.7 % (55.6 % of chars); 1152 overlapped | 1398 / 1961 = 71.3 % (47.0 % of chars); 1120 overlapped |
| Uniquely correct: MOSS only | 235 utt / 3769 chars | 238 utt / 3342 chars |
| Uniquely correct: all cascades together | 26 utt | 21 utt |
| Reference speakers missed per recording | MOSS: 1 speaker in 6 recordings (P016, 20260915-6_D1, 0.75 % of chars); cascades: 1.44 / recording, 12.4 % of chars | MOSS: 0; cascades: 1.56 / recording, 17.9 % of chars |
| Reference chars uncovered by any hyp segment | MOSS 4.0 %; all systems 1.0 % | MOSS 2.5 %; all systems 0.6 % |

Error-set overlap (Jaccard of wrong-utterance sets, lower = more complementary):

| Pair | all | overlapped | non-overlapped |
|---|---|---|---|
| MOSS vs community-1 excl. (D1 / R1) | 0.82 / 0.80 | 0.82 / 0.82 | 0.80 / 0.72 |
| MOSS vs baseline cascade (D1 / R1) | 0.82 / 0.79 | 0.82 / 0.82 | 0.80 / 0.72 |
| community-1 excl. vs DOVER-Lap S1 excl. + SV | 0.96 / 0.96 | 0.97 / 0.97 | 0.94 / 0.93 |
| community-1 excl. vs baseline cascade | 0.94 / 0.95 | 0.95 / 0.96 | 0.90 / 0.91 |

**Answer to the Phase 1 question.** Modular and end-to-end systems do make different errors (Jaccard ≈ 0.80 vs ≈ 0.95 among cascades, most different on non-overlapped speech), and the E2E system is better on both speaker attribution and recognition. But the complementary information is small: a cascade adds at most 2.7 pp (D1) / 3.9 pp (R1) under a pairwise oracle, and all 34 systems together add 5.2 / 6.0 pp. Cascades are near-redundant with each other (most are variants of the same CAM++/pyannote + Paraformer family). Roughly 72 % of reference utterances, three quarters of them overlapped, are wrong in **every** system; that mass is not recoverable by selection or voting over the current pool.

## 5. Speaker-aware fusion: oracle vs actual

Fusers implemented behind a plugin interface (`mtasr/ensemble/fusion.py`; `docs/phase1_fusion.md`) with fixed default parameters shared across D1 and R1. **No parameter was tuned, so no cross-validated numbers exist.** The anchor chosen in-sample (MOSS) is also the leave-one-session-out choice for every held-out session. Unmatched speakers/segments are written to `results/phase1/fusion/<fuser>/.../unmatched.jsonl`, not merged or discarded.

All-system mode, mean cpCER (%):

| Fuser | D1, anchor MOSS | R1, anchor MOSS | D1, anchor baseline | R1, anchor baseline |
|---|---|---|---|---|
| anchor only | 38.72 | 37.83 | 59.86 | 67.97 |
| global speaker alignment (no text change) | 38.72 | 37.83 | 59.86 | 67.97 |
| character ROVER | 46.58 | 45.59 | 58.79 | 66.03 |
| medoid | 49.04 | 47.92 | 59.43 | 66.89 |
| conservative (m=2) | 88.81 | 71.28 | 104.34 | 70.93 |
| conservative (m=1) | 183.36 | 131.50 | 220.78 | 90.21 |
| union (insertion bound) | 577.93 | 513.44 | 575.10 | 642.30 |
| **All-system ORACLE** | **33.48** | **31.81** | 33.48 | 31.81 |

Pairwise mode: ROVER, medoid and conservative(m=2) reproduce the anchor exactly by construction (two uniform voters always tie; ties go to the anchor). conservative(m=1) and union never improve on MOSS; with the baseline anchor, conservative(m=1) improves on 3 partners (D1) / 6 (R1), best 57.95 for baseline + MOSS against a pair ORACLE of 36.12.

**Reading.** With uniform votes and no confidences, every fuser degrades the MOSS anchor, and ROVER gains only 1–2 pp on the weak baseline anchor. The oracle margin (5–6 pp) exists but is not reachable by reference-free voting over this pool: the cascades out-vote the single correct E2E system because they are many and redundant. **The EAR-1 Fusion v1 prototype was not provided and is therefore not integrated or compared.**

## 6. Speaker alignment and missing-speech analysis

Full tables: `results/phase1/speaker_alignment_{D1,R1}.csv`, `missing_speakers_{D1,R1}.csv`, `coverage_{D1,R1}.csv`, `docs/phase1_error_analysis.md`.

- **Speaker count** is the cascades' dominant failure: every pyannote/CAM++/DOVER-Lap variant outputs 2 speakers on the two 4-speaker sessions. Forcing the ORACLE count helps CAM++ and pyannote 3.1 (R1: 54.3, 52.2) but makes community-1 collapse on 20260915-6 (cpCER 84–114). MOSS gets the count right on 5/6 recordings without any hint.
- **Missed speakers** in cascades carry 12–18 % of reference characters (e.g. P010 and P012 in 20260909-1_D1, 9.5 % of chars, missed by all DOVER-Lap variants). MOSS misses one speaker (0.75 % of chars) in one recording.
- **Missing speech** (reference time not covered by any hypothesis segment) is not the main problem: MOSS leaves 2.5–4.0 % of reference characters uncovered. The error mass is confusion and recognition inside covered regions, concentrated in overlap.
- **Hard session.** 20260909-6 (35.6 % overlapped speech, 101 s of ≥3 simultaneous speakers) is the worst for every system: MOSS DER ≈ 50, cpCER 60–64; cascades cpCER 90–125. Speaker embeddings are intrinsically confusable there (EER 20–26 % on clean reference segments for all four embedding models).

## 7. Unavailable results and implementation limitations

Unavailable:
- **PixIT** (Path C joint separation): blocked on gated repo `pyannote/separation-ami-1.0`; code implemented and unit-tested offline, two runs ready.
- **EAR-1 Fusion v1 prototype**: not provided; not checked or integrated.
- **Official scoring implementation**: not provided; project scorer verified self-consistent only.
- **Eligible registered resources list**: not provided; all systems here are assumed eligible for dev analysis. Second E2E candidates (microsoft/VibeVoice-ASR 8.7B; Soul-AILab/SoulX-Transcriber 35B MoE; AudenAI/TagSpeech-Alimeeting) surveyed in `docs/pathB_moss.md`, not run.

Limitations:
- No system provides confidences → all votes uniform; pairwise voting fusers are degenerate.
- No fusion parameter tuning → default-parameter numbers only; session-disjoint CV harness exists but was not exercised.
- Window-level oracles over-count errors by ×1.08–1.22; the oracle headroom is a lower bound of what per-utterance selection could reach, not an upper bound on all fusion.
- Path D runs: RTTM/segments inconsistency (≤ 0.76 pp DER).
- SpeechBrain SepFormer checkpoints are 8 kHz; Conv-TasNet sample rate inferred from the model name; WeSep checkpoint is VoxCeleb1 English. Separation SI-SDR checks on synthetic mixtures were run for sanity only and are **not** used for any claim.
- Provenance `revision` fields come from local hub caches at export time, not necessarily the revision used at run time.
- 3 sessions only; D1/R1 pairs are correlated. Any Phase 2 tuning must hold out both devices of a session together.

## 8. Recommendations for Phase 2 (from measured results only)

1. **Anchor on the E2E system.** MOSS-Transcribe-Diarize is 17–19 pp better than any cascade and wins every recording. Cascades should be candidate providers, not anchors.
2. **Create real diversity at the E2E level** before investing in fusion: (a) MOSS decoding variants (beam, sampling temperature, prompt/hotword variants) as self-ensemble members; (b) a second strong E2E model (VibeVoice-ASR is the leading eligible candidate) so that voting has an independent opinion. Current cascade members are redundant (Jaccard ≥ 0.94) and out-vote the correct system.
3. **Obtain confidences.** The HF `generate` path for MOSS can return token log-probabilities; export them as `confidence` and re-run confidence-weighted ROVER/medoid. Alternatively derive pseudo-confidence from cross-system agreement. Confidence is the missing ingredient that made every fuser degrade the anchor.
4. **Use the E2E speaker count to constrain cascades.** Cascades given the ORACLE count gain 5–14 pp cpCER; MOSS's count is right on 5/6 recordings and is reference-free. Feeding MOSS's count (not the reference) into pyannote 3.1 / CAM++ is a cheap cross-path ensemble to test.
5. **Overlap is the residual.** ~72 % of utterances are wrong in every system, three quarters overlapped; MOSS DER ≈ 50 on the 36 %-overlap session. Separation/TSE as tried (English-trained, applied around cascades) did not help; the untested options are PixIT (awaiting authorisation) and overlap-aware constraints fed to the E2E decoder. Do not spend further effort on Libri2Mix-trained separators.
6. **Audit the non-overlap floor.** CER_nonovl is 27–35 % even for MOSS and oracle-segmented cascades. Before Phase 2 modelling, analyse the top substitution pairs on clean regions for normalisation artefacts (digits vs Chinese numerals, Latin letters, fillers) and confirm with the official scorer.
7. **Housekeeping.** Fix the Path D RTTM/segments inconsistency; drop 8 kHz SepFormer and the redundant CAM++ enhancement variants from the fusion pool; accept `pyannote/separation-ami-1.0` to unblock PixIT; integrate Fusion v1 when provided.

## 9. Reproduction

```
# environment: .venv (torch 2.9.1+cu128, funasr 1.3.1, pyannote.audio 4.2.0, meeteval, dover-lap) ; envs/moss/venv (transformers 5.x) for MOSS
bash scripts/run_baseline.sh                                   # CAM++ + Paraformer baseline
.venv/bin/python -m mtasr.cli run --all --config configs/baseline.yaml --diarizer <name> --asr <name> [--enhance ...]
scripts/run_moss.sh                                            # Path B
bash scripts/run_enhance.sh 1 2 3 4                            # Path C/D round 1
.venv/bin/python -m mtasr.cli eval --all                       # results/summary.{md,csv}
bash scripts/phase1_run_all.sh --jobs 16                       # export -> score -> complementarity -> fusion -> error analysis
```

Artifacts: `hyps/` (unified JSONL, incl. `hyps/reference/`), `results/phase1/` (systems, equivalence, pairwise_oracle, complementarity, fusion, speaker_alignment, coverage), `results/summary.md` (pipeline-level table), `docs/phase1_README.md` (schema and how to add a system), `docs/phase1_fusion.md`, `docs/phase1_complementarity.md`, `docs/phase1_error_analysis.md`, `docs/pathB_moss.md`, `results/embedding_bakeoff.md`, `README.md` (pipeline usage, Chinese).
