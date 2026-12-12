# NEXT_EXPERIMENTS — prioritised queue (updated 2026-12-12 06:40, round 2 closing)

Priority = expected gain × probability / cost. Cheap cached-output experiments first. Each item names the hypothesis and the kill criterion.

## Error budget (R2-C, 2026-12-12) — what is left to win
Best anchor D1 34.71 = overlap 28.4 + non-overlap 6.3 (R1 36.57 = 30.0 + 6.6). Inside the overlap part: ~11 pp unpaired deletions (speech MOSS never emits), ~10 pp substitutions (another speaker's words aligned against the reference), ~3.6 pp insertions. Paired cross-speaker attribution is only 1.5 pp after re-attribution; homophones 1.25 pp. **Only overlapped-speech recovery can move the number by more than ~1 pp.** Everything that tried to add overlapped speech from *other* systems failed (F1, F14, F15); the remaining levers are MOSS itself (forced-speaker decoding, R2-D) and an E2E model trained on overlapped Chinese meetings (TagSpeech-AliMeeting, R2-E).

## In flight (round 2)
- ~~**R2-D MOSS forced-speaker decoding**~~ KILLED (F18): 93 % of forced continuations are the original text under a new label; recall of missing overlapped chars 0.8 %, precision 2 %. Confirmation run on 20260909-6_D1 finishing.
- ~~**R2-F re-attribution refinements**~~ DONE: fusion / centring / whitening / turn pooling closed; **ERes2Net-aug replaces ERes2NetV2 as the embedder** (EER 14.7 vs 15.5 %, move accuracy 81 vs 71 %) → new provisional best 34.19 / 36.46 (LOSO 34.73 / 36.59).
- **R2-E TagSpeech-AliMeeting** (AudenAI, ~7B Qwen2.5 backbone, Apache-2.0, trained on overlapped Chinese meetings): install, excerpt test, full run, score; then fusion/INSERT onto the anchor if it recovers overlapped speech MOSS misses. Eligibility unverified (as for VibeVoice).
- ~~**R2-A MOSS-variant speaker-label ensemble**~~ DONE, null (F16): voting degrades with pool size; the intra−inter cosine selector is a seed preference, not a mechanism. s3–s5 (GPU queue) only re-test this.
- ~~**R2-C homophone-constrained correction**~~ DONE, null (F17); its error budget is above.
- **R2-B VibeVoice v2** (R1-D2 → standalone + pairwise fusion/INSERT onto the best anchor; the local-ops module polls for `hyps/vibevoice_asr-v2`). Kill criterion for fusion: pairwise ORACLE headroom < 1 pp.

## Done in round 1
1. ~~**MOSS decoding diversity + confidence** (A1–A5)~~ DONE: MBR / ROVER / confidence gating within the MOSS family are null (±0.1); chunk600 catastrophic (speaker linking). Useful by-product: sampling variance is almost purely in speaker labels (→ R2-A).
2. ~~MOSS-segment cascade ASR + per-segment ROVER (B1–B2)~~ DONE: killed (CV +0.26/+0.27). Cascade texts stay available as *agreement signals* for gating.
3. **Embedding re-attribution of MOSS segments** (B3) DONE: split + non-overlap centroid moves give −4.0 (D1) / −1.3 (R1) → provisional best. Round 1b: sensitivity (T1), separability-gated merge (T2), confidence-gated deletion (T3) running.
4. ~~**Front-ends × frozen MOSS** (C1–C3)~~ PARTIAL (34/66 jobs) and negative: FRCRN collapses MOSS (86 cpCER), MossFormer2-SE48k +1.6/+2.1, WPE ≈ identity, separated streams +10 to +50; ORACLE per-recording view selection would give only −0.2 / −1.0. Remaining views (peaknorm, frcrn_mix50, mossformergan, wpe20, wpe10_blk30) run only when the GPU is idle; C3 cascades not run.
5. ~~**Speaker-aware local operations** (R1c-L1)~~ DONE, null: INSERT from cascades / VibeVoice v1 / separated streams ≤ 0.1 pp even with a perfect (ORACLE) gate; REASSIGN by candidate agreement negative; echo-DEDUPE ±0.1.

## Round 4 status (2026-12-12) — overlap-aware speaker models (user request)

- **ADOPTED**: `moss-diarg__nemotron3__beam2__M3-diar_c0.05` — MOSS beam2 + Nemotron-3-Diarization count-guided split/merge + ERes2Net-aug centroids: **32.44 / 32.33, LOSO identical** (previous 34.09 / 35.84, LOSO 34.53 / 36.09). Gain = 3 speaker-count decisions (one per session). See BEST_SYSTEM_*.md.
- DONE: pre-registered 2-config test M3 → M1 failed its rule (LOSO 32.58 / 32.48, 20260909-6_D1 +0.94) → M3 alone stays adopted (R4-F). Nemotron streaming M3 32.13 / 32.36 = tie, offline kept. DER / S-I-D of the adopted config in BEST_SYSTEM_*.md.
- Closed this round: DiariZen as label source (F22); overlapped-segment moves with overlap-aware embeddings (F23); reference-free decode selection (F21); Kalda embeddings unavailable; Sortformer v2.1 skipped (NeMo-only, 4-spk cap).
- DONE R3-F: 11-view TTA pool confirms the lottery (silhouette regret 0.55 / 1.11 pp vs ORACLE); closed.

## Round 6 status (2026-12-12)
- **ADOPTED R6-B**: clean-segment char-ROVER (FireRedASR2-AED + Qwen3-ASR agree against MOSS, segments ≥ 1 s, non-overlapped) on the round-4 system → `moss-asrens__cleanrover__rover3w1.5-L1` **32.19 / 32.13, LOSO 32.22 / 32.22** (was 32.44 / 32.33). Text only; small; slightly worse on 20260915-6_R1 (+0.11).
- Null: R6-A factorial (no cell beats the adopted pipeline under factorial-LOSO; selection bias 0.66 pp); R6-C cross-decode voting with the Nemotron speaker frame (F25: no text diversity); R6-D chunk600 re-linking (37.4 / 34.9 raw — F12 was a linking failure — but behind the pipeline).

## Round 7 status (2026-12-12)
- **ADOPTED R7-B**: ROVER rule extended to overlapped segments where one Nemotron speaker is alone ≥ 80 % of the time → `moss-asrens2__ovldom__B-dom80` **31.81 / 31.99** (LOSO identical; every recording better or equal). First text-level gain on overlapped speech.
- Null R7-A: Step-Audio-2-mini is far weaker (CER 45.9 vs MOSS 25.5) and dilutes the agreement signal (F26); FireRedASR2-LLM and Kimi-Audio were skipped under a 10 GB size cap.

## Rounds 9–12 status (2026-12-12)
- R9-A masked-speaker insertion in Nemotron overlap regions: ceiling −0.6 pp → closed (F27; lost words are inside MOSS's own correctly-labelled segments).
- R10-A single front-end (WeSep TSE / MossFormer2) + external ASR on the 1,248 overlapped segments: ceiling −6.3 pp but agreement precision 0.50 → gate failed (F28).
- R11 NOTSOFAR single-channel CSS: runs cheaply, keeps clean speech, does not separate these overlaps; ASRs worse on its streams; direct "front-end + single-speaker ASR" replacement +1 to +7 pp (F29).
- **ADOPTED R12-A**: multi-front-end fusion (MOSS w3 vs FireRed/Qwen3 × raw/TSE/sep) on the overlapped segments → `moss-fefuse__v6-F2-w3` **31.30 / 31.62, LOSO 31.43 / 31.74** (every recording better); with CSS as 7th/8th voter 31.28 / 31.73 (= LOSO) but 20260915-6_R1 +0.26 → documented alternative.

## Round 16 status (2026-12-12)
- Null R16-A (extra deletions on S): fails LOSO by 0.02 on R1 and the per-recording guard; exposes a metric bias in the deletion-precision gate (F34: use plain Levenshtein or cpCER change for deletion rules).
- Null R16-B (soft attribution score): 20260909-6_R1 → 49.9 but its D1 twin +0.9–1.2; third time the device-split pattern blocks a Nemotron-evidence rule (F31/F33/F34).
- Null R13-A (resumed): MOSS on TSE/sep crops is the weakest voter (CER 84–89, transcribes leakage, hallucinates), FireRed-LLM correlated with the AED; no family passes (F35). Queued: audio-LLM speaker-conditioned transcription; LLM tie-breaker; confidence-weighted ROVER. Null R17-A (nested-greedy fusion search: honest 31.55 / 31.77, selection bias > gain; adopted config is a strict local optimum, F36); R17-B dom80 fusion = exact tie (31.26 / 31.50), not adopted (null effect, +11 GPU-min). **ADOPTED R18**: 5-best confusion-network voting for FireRed / Qwen3 in both text steps → `moss-r18__compose-insample` **31.18 / 31.41, LOSO 31.21 / 31.44** (confidence weighting fails without re-tuning the anchor weight). Pipeline update as `--nbest-cn` in progress; R14 system stays the verified default until the dev reproduction passes.

## Audit checks (2026-12-12)
- AUD-A: M3 min speaker share 1–3 % identical on dev, 5 % merges real 3.3–4 % speakers → pipeline default set to 1.5 % (test-set safety). AUD-B/C: Qwen3 context biasing and MOSS hotword prompts from first-pass term lists do not help (F32). MOSS beam-2 peak memory is 12.4 GB on the shortest recording (pipeline docs updated).

## Round 14 status (2026-12-12)
- **ADOPTED R14-A**: VibeVoice-ASR v2 as 7th fusion voter on S → `moss-r14a__V7-F2-w3` **31.27 / 31.49, LOSO 31.29 / 31.54**; independent voters raise precision at every support level. Cost: VibeVoice whole-file decode (22 min, 19.5 GB per 6 recordings). Fallback: round-12 system.
- Null R14-B: joint evidence rule for label moves (F31).
- DONE R15 cross-pipeline fusion: null (F33); by-product: Nemotron-segmented FireRed cascade 39.3 / 37.4 standalone (MOSS-free fallback), best system on 20260909-6_R1 (49.9) but no reference-free switch separates it from its D1 twin. Original plan: cross-pipeline fusion (user request) — VibeVoice on all segment classes, Nemotron-segmented FireRed/Qwen3 cascade as extra views, chunk600-nemolink text; and the plain pipeline-level ROVER without anchor privilege as the user's question in plain form.

## Round 21 (2026-12-12)
- SS+ASR complete pipelines: standalone 41–195 cpCER (F40); only the S-voter family passes the rule, by 0.06 (fold noise) at +41 GPU-min → recorded as optional, not deployed. Adoption policy tightened: gain ≥ 0.1 pp on both tracks or a transferable mechanism.

## External validation (V-6, 2026-12-12) — action items
- DONE (PKG-2): F39 merge guard (cos ≥ 0.70 or < 1.5 % chars) → AISHELL S06C01 34.4 → 7.2, external mean 14.10 → 9.45, dev byte-identical; embed OOM fixed (batch halving); health flags reworked; pipeline default is now the round-18 system; hardening (fault injection 8/8, cache invalidation, stereo refusal, stage-major, TextGrid, setup manifest, quick test) complete.
- Residual: a real speaker holding 1.0–1.5 % of the characters can still be merged (S01C01); lowering the stray limit to 1.0 % would keep it — not changed (prescribed value kept).
- Text steps (rounds 6–12) transfer to new corpora; VibeVoice voter is null there (`--no-vibevoice` costs nothing).

## Packaging (2026-12-12 ≈ 14:35, user request)
- DONE: `scripts/run_best_system.sh` reproduces `moss-r14a__V7-F2-w3` exactly on dev (3,515 segments), fallbacks identical, cold run deterministic, ≈ 22.5 min per recording. Ready for the test set.
- R13-A (more fusion voters) interrupted; resumable.

## Remaining ideas on the overlap ceiling (≈ 6 pp on S, 0.3–0.5 recovered)
- More *diverse* front-end views as voters (each is weak, but independence is what the fusion exploits): WPE-dereverberated crop, peaknorm crop, CSS stream (already tested: small), WeSep with a different enrolment length; also MOSS itself re-decoding the TSE/sep crops as voters (MOSS text on extracted audio was never tried; it is the strongest mixture ASR). Pre-register as one family.
- In-domain TSE (Chinese, far-field) would raise voter precision directly; none is openly available (survey 2026-12-12).

## Round 8 status (2026-12-12)
- Null R8-A: FireRedASR2-LLM is level with the AED (CER 28.7 vs 28.5) and not independent of it; all families fail (F30). Null R8-B: front-ends on the auxiliary components only — nothing survives LOSO, peaknorm even flips Nemotron's speaker count on 20260915-6_R1 (F14 extended). Pipeline stays front-end-free except as fusion voters.

## In flight (round 8, 2026-12-12 13:10) — original plan (superseded)
- R8-A FireRedASR2-LLM (18.9 GB, Apache-2.0) as a stronger voter: replace FireRed-AED, or 2-of-3 with both FireReds + Qwen3, on the adopted segment set (clean + dom80); rule: LOSO ≤ 31.81 / 31.99 both tracks, no recording worse by > 0.3.
- R8-B front-ends for the auxiliary components only (MOSS keeps raw audio): WPE10 / peaknorm audio for Nemotron (count + activity), for the ERes2Net-aug crops, and for the FireRed / Qwen3 voter crops; one pre-registered swap per component.

## In flight (round 6, 2026-12-12 11:50) — superseded by the status above
- DONE R6-A factorial (280 cells): factorial-LOSO 32.58 / 32.53 — worse than the adopted best; selection bias 0.66 pp; no cell adopted. Main effects: beam2 and M3 additive; margin flat; M1 after M3 is a one-recording gain (R4-F confirmed). Remaining in flight: R6-B clean-segment ROVER (FireRed + Qwen3 + MOSS w2) on the adopted best; R6-C Nemotron-anchored per-speaker char-ROVER across 12–13 MOSS decodes; R6-D chunk600 re-linked through Nemotron. Rule: LOSO ≤ 32.44 / 32.33 both tracks, no recording worse by > 0.3 pp.

## Round 5 (2026-12-12)
- DONE R5-A segment re-segmentation at Nemotron speaker changes: ORACLE ceiling −0.17 / −0.13 pp → gate failed, not pursued (F24). Segment-internal text operations have no headroom.

## Queued (remaining candidates, low expected value)
- Beam size 3–4 for MOSS: a-priori text lever like beam2, but every new decode re-rolls the speaker-label lottery (±2 pp on R1 from labels alone, F21), so a cpCER comparison cannot be interpreted; only speaker-agnostic CER could judge it, and beam2 already gave −0.3 pp. Not queued (≈ 2 GPU-h for ≤ 0.2 pp, unmeasurable at the cpCER level).
- Output hygiene on the adopted best (cpCER-neutral): drop the 3 empty-text segments; optional no-self-overlap constraint (R3-C style; 134 same-speaker overlapping segments, 41 s) if the official scorer is time-constrained.
- **Nemotron offline × streaming agreement as move confidence**: apply M1 relabels only where both Nemotron modes agree on the speaker (reduces M1's 18–30 % wrong moves). Pre-register: single extra config in the M1 family.
- Nemotron speaker count as an external check of the 4-vs-5-speaker question on new sessions (dev analysis only; no change to the pipeline).

## In flight (round 4, 2026-12-12 ≈ 09:15) — original plan (superseded by the status above)

- R4-A/B DiariZen (WavLM-Large overlap-aware EEND + clustering) on the 6 recordings, then diarizer-guided re-attribution of MOSS segments (`mtasr/ensemble/diar_guided.py`: relabel by diarizer activity, centroid moves on single-speaker frames only, diarizer-driven split/merge; LOSO shared params; ORACLE mapping) → `results/phase2/diar_guided/results.md`.
- R4-C NVIDIA Nemotron-3-Diarization (+ Sortformer v2.1 if NeMo installs) → same layout, `results/phase2/diar_guided/nvidia_results.md`; R4-B methods re-run on these outputs.
- R4-D Kalda 2025 multi-speaker embeddings: checkpoint availability; if released, embedding-quality dev analysis vs ERes2Net-aug.
- DONE 2026-12-12: R3-B beam2 (+ pipeline 34.09 / 35.84, LOSO 34.53 / 36.09 → **adopted as anchor**, see BEST_SYSTEM_*.md caveat); R4-C Nemotron-3 dev DER 25.93 / 27.48 (MOSS 26.65 / 28.99; confusion 2.4 / 2.6 vs 6.7 / 9.5); R4-D Kalda unavailable (no checkpoint); R4-E pool-size regret → every selector is a lottery (F21), R3-E closed.
- Still on the GPU: 5 new TTA views (R3-F) → variant_ens tta11 (now confirmatory only).

## Round 3 status
- ~~R3-A embedder bake-off~~ DONE: ERes2Net-aug stays (best EER and move accuracy of 8 checkpoints); all-segment moves, vestigial threshold and the gated merge re-tests null / not LOSO-selectable.
- ~~R3-C no-self-overlap constraint~~ DONE: +0.1 pp D1, hygiene option only.
- R3-B beam2: queued on the GPU.
- ~~R3-D stronger single-speaker ASR on clean segments~~ KILLED (F20): FireRedASR2-AED and Qwen3-ASR-1.7B are 7–8 pp worse than MOSS on MOSS's own clean segments; ASR-level ensembling is closed.
- R3-E/F TTA pool + silhouette selection: candidate under scrutiny; pre-registered extension with 5 new views queued (`scripts/run_gpu_round4.sh`). s3–s5 seed re-test and the two remaining front-end views: queued; `scripts/run_post_queue_cpu.sh` re-runs the variant ensemble and the final report automatically when they land.

## Queued (round 3) — ordered by expected gain × probability / cost
1. ~~**Embedder bake-off on dev-analysis criteria**~~ DONE (R3-A); original text kept for the record: **Embedder bake-off on dev-analysis criteria** (ORACLE EER on clean MOSS segments + move accuracy, not cpCER): remaining Chinese 3D-Speaker checkpoints (ERes2Net-large, CAM++ 3dspeaker, ERes2NetV2 variants, Res2Net) — the only lever that has moved the number twice. ~10 min GPU each + slow ModelScope download. Also re-test with the better embedder: moves on *all* segments (not only non-overlapped; was negative with ERes2NetV2), vestigial threshold, and the gated merge's silhouette gate (better embeddings may make the 20260915-6_R1 over-split separable from real speakers).
2. **TagSpeech-AliMeeting** (R2-E, running): the only remaining overlap-recovery candidate; if it emits both overlapping speakers' words, test pairwise ORACLE and INSERT with an overlap-aware (not same-span) rule.
3. **s3–s5 re-test of the seed-preference reading** (GPU queue, running) — confirmation only.
4. **Consolidation**: restrict `scripts/phase1_run_all.sh`-style re-scoring to a curated pool (best, MOSS, LOSO composites); write the round-2 report.

## Candidates with in-sample evidence only (need more data or a principled prior)
- R1 label draw (R4-E): 9 of 12 alternative MOSS decodes beat the greedy R1 anchor after re-attribution (20260909-6_R1 by 2.9 pp mean, 20260915-6_R1 by 5.6–6.0 pp for the three 4-speaker TTA decodes); no reference-free selector survives pool growth (F21). Only a mechanism can harvest it: external low-confusion diarizer as label source (R4-B, running), or a 4-vs-5-speaker decision from a diarizer's speaker count.
- Separability-gated merge with conservative tie-break (R1b-T2): would add −2.0 pp on R1 (one recording, 20260915-6_R1 over-split 20.96 → 14.97). Untouched by every R2-F refinement; VibeVoice v2 finds 4 speakers there (reference 5 incl. a 71-char speaker), MOSS 5. Still one recording.
- ERes2Net-aug with margin 0 (R2-F): 33.21 / 36.53 in-sample, but the extra gain is 20260909-6_D1 alone and LOSO picks m0.075 when that session is held out.
- "gain" split criterion (R1b-T1): 20260909-1_R1 32.8 → 28.6; untestable by LOSO.
- ~~Cross-speaker echo removal (D2-08)~~ tested as DEDUPE in R1c-L1: ±0.1, null.
- `moss__fe-ss2-linked` on 20260915-6_R1: 18.53 vs 20.92 (MOSS) — the only front-end cell that helps, one recording, +17/+10 elsewhere.
- `moss__sampleT0.7_s0` finds the 5th speaker of 20260909-6_D1 (58.41 vs 64.25) but is the worst variant on R1 (43.26); only usable through a reference-free selector or label voting (R2-A).

## Queued (round 2, depends on round-1 results)
5. ~~Second E2E system: VibeVoice-ASR~~ → in flight as R1-D2 / R2-B (v1 truncated by repetition loops; v2 adds loop recovery). Eligibility unverified (open MIT weights; list never provided).
6. **Second-pass hotword decoding**: extract frequent domain terms from the first MOSS pass (no references) → hotword hint in the prompt → re-decode. Targets D2-06 homophones. Check hotword leakage risk: hotwords must come only from the same device's first pass.
7. ~~Homophone-constrained text correction~~ DONE, null (F17). An LLM homophone rescorer is capped at ≤ 1.3 pp by the ORACLE ceiling → dropped.
8. ~~Second-pass hotword decoding~~ demoted: text errors are ~6 pp of cpCER and mostly function words (了/的/啊/呀), not vocabulary.
9. ~~More MOSS samples~~ s3–s5 already queued; no further seeds (F16).
10. **Re-attribution applied to VibeVoice v2** (same split+centroid pipeline) if v2 is competitive standalone.
11. **Deferred decoding variants**: `beam2`, `chunk300` with external-embedding speaker linking (chunk600 failed only on linking), `sampleT1.0`. Low priority.
12. ~~MOSS-guided cascades~~ demoted: R1c-L1 showed the cascades hold no recoverable speech the anchor lacks, so a better-clustered cascade would at most help speaker labels, which R2-A tests more directly.
13. ~~Confidence-weighted cross-family fusion~~ dropped (F10: MOSS confidence uninformative).
14. ~~Overlap recovery from separated streams~~ dropped (C2 negative; ORACLE INSERT from streams ≤ 0.34 pp).

## Blocked
- PixIT (pyannote/speech-separation-ami-1.0) — gated repo `pyannote/separation-ami-1.0` not accepted.
- Official scorer / eligible-resources list / "Fusion v1 prototype" — never provided; equivalence and eligibility remain unverified.

## Dropped (with reason)
- Libri2Mix-trained separators (SepFormer, ConvTasNet) as front-ends: negative SI-SDR on this data in Phase 1, cpCER 62–95.
- Text post-rules for 儿 / laughter / fillers: conventions differ between sessions (D2-06); would be dev-set fitting without the official normaliser.
- Cross-device (D1+R1) fusion: forbidden by protocol.
- Chunked MOSS inference without external speaker linking (R1-A4): 55–69 cpCER.
- Aggressive speech enhancement (FRCRN, MossFormerGAN) in front of MOSS: destroys MOSS's speaker attribution (R1-C1).
- INSERT / REASSIGN from cascade systems or separated streams onto the MOSS-based anchor (R1c-L1): null even with an ORACLE gate.
