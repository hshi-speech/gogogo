# External validation of the packaged pipeline on new far-field Chinese meetings (AISHELL-4, AliMeeting)

Date 2026-12-12. Pre-registration: `PREREG.md` (selection rule, cut rule, conversion, questions; written before any
run). Per-recording numbers: `results.csv`; speaker mapping details: `speaker_detail.json`; selection:
`selection.json`; conversion: `conversion.json`. Scripts: `prepare_external.py` (selection, channel 0, cut, reference
conversion) and `analyze_external.py` (scoring, tables). Logs: `logs/phase2/external_*.log`. Run dirs:
* `run_full`: round 14, the packaged default at start.
* `run_v6` (`--no-vibevoice`, round 12), `run_r7` (`--no-fusion`, round 7) and `run_r4` (`--no-text-steps`, round 4):
  copies of the `run_full` work dir, so no stage was recomputed.

The references were used only for selection (speaker count, as prescribed) and scoring. There was no tuning, no
training, and no change to pipeline or research code.

## TL;DR

* **AliMeeting (2, 2, 3 speakers):** everything works as designed.
  * Nemotron, MOSS and the final count are exact on all 3 sessions, and M3 does nothing.
  * The text steps help on every session: round 4 5.15 → round 7 4.60 → round 12 4.56 → round 14 4.57 cpCER.
  * The ordering is preserved except round 12 → 14, which is flat (± 0.03).
* **AISHELL-4 (7 speakers, first 30 min):** the speaker-count step is harmful.
  * Nemotron counts 6 on two of the three 7-speaker sessions.
  * M3 follows it and merges a correct MOSS speaker each time:
    * A4-L-R004S06C01: two large male speakers (003-M, 14 % of the characters, into 007-M), cpCER **8.69 → 35.65**.
    * A4-L-R004S01C01: the 1.3 % speaker 007-M, 16.95 → 18.72.
  * On these sessions **MOSS beam 2 alone (mean 12.82) is far better than the full system (26.05)**.
* **Robustness bug:** on A4-L-R004S02C01 the `embed` stage fails deterministically.
  * Cause: CUDA OOM under the research module's fixed **2.5 GB cap** (`reattr2_anchor.GPU_CAP_GB`), with batches of 4
    long MOSS segments (up to 20 s; mean 5.9 s vs 1.6–4.6 s on dev).
  * The pipeline then outputs plain MOSS beam 2 (correct fallback behaviour).
  * The new OOM-retry logic misreads this as "GPU shared with other jobs" and retries four times, 2 min apart.
* **Health flags:** the |Nemotron − MOSS| ≥ 2 flag fired only on S06C01, the one catastrophic recording, so it is
  informative. The range flags fire on every recording, because the dev baseline has only 4-speaker sessions and these
  corpora need fewer text edits; they are uninformative.
* **Absolute numbers are not comparable with dev.**
  * Mean cpCER is 14.10 (as-is, 6 recordings) vs 31.38 on dev; MOSS alone is 9.98 vs 38.28.
  * MOSS reports training on AISHELL-4 train, and Nemotron's card lists AISHELL-4 train and AliMeeting train.
  * MOSS reproduces the corpora's transcription conventions exactly (numerals as characters, 幺).
  * MOSS DER is 1.7–6.7 % (dev 26.7 / 29.0).
  * These are in-domain or near-in-domain numbers and do not predict new-domain performance.

## 1. Data, licences, selection

| corpus | source | licence | used |
|---|---|---|---|
| AISHELL-4 test | OpenSLR 111, `test.tar.gz` (5.24 GB; mirror openslr.elda.org) | CC BY-SA 4.0 | 3 sessions, channel 0 of the 8-ch array, first ≈ 30 min |
| AliMeeting Test far | OpenSLR 119, `Test_Ali.tar.gz` (9.56 GB, Alibaba OSS link on the OpenSLR page); only `Test_Ali/Test_Ali_far` extracted | CC BY-SA 4.0 | 3 sessions, channel 0, whole session |

Both datasets are used for development evaluation only. They are stored under `data/external/{aishell4,alimeeting}/`:
`download/` holds the archives and `extracted/` the data, both treated as untrusted data (nothing from them was
executed). The prepared inputs are in `data/external/prepared/{wav,ref}`. Downloads ran at about 250 MB/s.

Selection (rule fixed in PREREG):
* **AISHELL-4:** all 20 test sessions have 5–7 speakers (none has 8) and are 36.6–39.9 min long.
  * The 7-speaker sessions are L_R004S01C01, S02C01, S03C01 and S06C01.
  * The tie-breaks (speakers ≥ 1 % of characters in the cut, then the smallest share) give **L_R004S06C01, S01C01,
    S02C01**. S03C01 has only 6 speakers above 1 % in the first 30 min.
  * All three are **cut to the first 1797.1 / 1799.7 / 1794.7 s**: the latest reference-silence point in
    [1740, 1800] s. Utterances ending after the cut are dropped (54 / 87 / 115).
* **AliMeeting:** sessions ≤ 1920 s (to avoid the pipeline's chunked long-recording fallback), fewest speakers first.
  * Only **R8009_M8024** (2 speakers, 30.9 min) and **R8009_M8027** (2 speakers, 31.4 min) are 2-speaker sessions
    ≤ 32 min.
  * The third is the shortest 3-speaker session, **R8008_M8017** (30.3 min).
  * The other six 2-speaker sessions are 32.05–34.4 min and would have triggered the long fallback.
  * Note: all 2-speaker test sessions are from the same room, R8009.

Recording ids: `A4-L-R004S06C01`, `A4-L-R004S01C01`, `A4-L-R004S02C01`, `ALI-R8009-M8024`, `ALI-R8009-M8027`,
`ALI-R8008-M8017`.

## 2. Reference conversion and convention differences

* TextGrid tiers become speakers, written as `<rec>.jsonl` in the project schema (`session` = rec id, `device` = "").
  The raw text is kept in `provenance.raw_text`. Scoring uses the project normaliser, `mtasr.textnorm.normalize`.
* **AISHELL-4 markup removed:** `<sil>` (1,828 occurrences in the test set), `<$>` (216), `<#>` (127), `<->` (120),
  `<%>` (79) and `<_>` (1), plus the `&` delimiters around `<%>`.
  * Without this, the normaliser keeps the letters inside the tags (`<sil>` → "sil"), which would add false reference
    characters.
  * Characters removed in the selected cuts: 48 / 243 / 54. No utterance became empty.
  * AliMeeting far TextGrids contain no markup.
* **Numerals:** both corpora write numbers in Chinese characters, including 幺 for "1" in AISHELL-4 room and phone
  numbers; there is 1 Arabic digit in total. MOSS writes them the same way (0 Arabic digits; 幺 count identical to the
  reference on all 3 AISHELL sessions), so no conversion was needed and no mismatch arises.
* **Latin letters:** "office", "PPT" and similar are lowercased by the normaliser. Hyp and ref counts agree: 591 vs 589
  on M8024.
* **Fillers (嗯, 呃, …):** transcribed in both corpora and kept, as in the dev references. The hyps contain slightly
  fewer: on M8017, 63 vs 164 in the reference.
* **Punctuation:** dropped by the normaliser (same as dev).

## 3. Runs, configuration, budget

* **Config.** Run with `configs/best_system.yaml` as found at start (`best_system.yaml.at_start`, md5 in
  `code_md5_at_start.txt`): round 14, `text_fusion: onebest`, `diar_min_share` 0.015.
* **Config change mid-run.** During the run another agent changed the default to `nbest_cn` (round 18), added OOM
  retries and an input channel check, and modified `best_system.py` (`best_system.yaml.at_retry`,
  `code_md5_at_retry.txt`).
  * The retry pass and the fallback runs therefore used `--onebest`. That switch selects exactly the round-14 system
    I started with: all stage parameters are equal and the cached stages were reused.
  * Each `run_*/config_used.json` records its argv. `run_full/config_used.json` is from the last (`--onebest`) pass;
    the first pass's config is the `at_start` snapshot, and it is also logged in `logs/phase2/external_full.log`.
* **Failures in pass 1:**
  * MOSS on M8024 hit CUDA OOM: another agent's jobs held about 23.6 GB.
  * asr_seg on S06C01 also hit OOM from contention.
  * embed on S02C01 failed on the 2.5 GB cap. This one is deterministic, see §6.
  * The re-run retried the failed stages. M8024 and S06C01 then completed.
* **Operator-level workaround:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (no code change) did not avoid the
  S02C01 OOM (`run_s02fix_full`, `logs/phase2/external_s02fix.log`).
* **Driver-script mistake:** a zsh word-splitting slip in my own driver loop launched two full runs into wrongly named
  dirs. I stopped them after about 3 min of MOSS, deleted their outputs and did not use them
  (`logs/phase2/external_misfire_*.log`).
* **GPU budget:** about 2.0 GPU-hours of GPU-stage wall time. That is MOSS 3,753 s + 250 s for the misfire, VibeVoice
  1,432 s, and FireRed / Qwen3 / TSE / separation about 1,550 s. On top of that, about 0.7 h of embed OOM-retry loops
  for S02C01 (≤ 2.6 GB, mostly sleeping between attempts). The GPU was shared with another agent's stress tests
  throughout, which inflates the stage times.

## 4. Per-recording results

### 4.1 Speaker counts, DER, wall time

True count is the number of reference speakers. Every reference speaker has > 1 % of the characters; the smallest are
1.1 % (S02C01, 003-M) and 1.3 % (S01C01, 007-M). The MOSS count is MOSS beam 2 including vestigial speakers. "Final" is the round-4/7/12/14 output (the
text steps do not change labels).

| recording | true spk (shares %) | MOSS | Nemotron (shares %) | M3 action | final | DER MOSS | DER Nemotron | DER final | wall s (MOSS / VV / total) | RTF |
|---|---|---|---|---|---|---|---|---|---|---|
| A4-L-R004S06C01 | 7 (19.2 16.6 15.9 15.0 13.9 13.1 6.3) | 8 (7 + vestigial 0.7 s) | **6** (34.1 15.9 15.8 15.6 9.6 8.9) | merge S03 (= 003-M), vestigial S06 | **6** | 2.64 | 18.80 | 15.83 | 503 / 226 / 1,235 | 0.69 |
| A4-L-R004S01C01 | 7 (44.7 29.3 12.0 6.3 3.3 3.1 1.3) | 7 | **6** (46.6 25.0 13.3 6.6 5.1 3.4) | merge S07 (= 007-M, 1.3 %) | **6** | 3.07 | 4.33 | 4.56 | 521 / 263 / 1,035 | 0.58 |
| A4-L-R004S02C01 | 7 (32.5 24.8 23.4 13.1 3.1 2.1 1.1) | 6 (misses 003-M, 1.1 %) | 7 (28.1 28.1 22.6 13.4 3.6 3.2 **1.1**) | not run (embed OOM) | 6 (= MOSS) | 6.71 | 5.69 | 6.71 | 693 / 324 / 1,600 (incl. 578 s of OOM retries) | 0.89 |
| ALI-R8009-M8024 | 2 (57.6 42.4) | 2 | 2 (54.9 45.1) | none | 2 | 1.97 | 4.19 | 1.97 | 711 / 189 / 1,174 | 0.63 |
| ALI-R8009-M8027 | 2 (56.3 43.7) | 2 | 2 (55.4 44.6) | none | 2 | 1.70 | 7.17 | 1.70 | 680 / 179 / 1,149 | 0.61 |
| ALI-R8008-M8017 | 3 (45.8 33.2 21.0) | 3 | 3 (44.9 35.5 19.5) | none | 3 | 3.19 | 12.81 | 3.19 | 645 / 251 / 1,271 | 0.70 |

Notes on the table:
* DER uses collar 0.25 and is computed from the JSONL segments; the Nemotron DER is from its rttm.
* Dev reference points: MOSS DER 26.7 / 29.0 and Nemotron 25.9 / 27.5 (D1 / R1); dev RTF 0.55–0.9.
* MOSS generated 7.7 k–12.8 k tokens; neither the token limit nor the long fallback was triggered.
* Peak GPU memory was 19.8–19.9 GB (VibeVoice).
* During the MOSS stage, other agents' jobs shared the GPU.

### 4.2 cpCER per variant (%)

| recording | MOSS beam 2 | round 4 (`--no-text-steps`) | round 7 (`--no-fusion`) | round 12 (`--no-vibevoice`) | round 14 (full) | CER MOSS → full |
|---|---|---|---|---|---|---|
| A4-L-R004S06C01 | **8.69** | 35.65 | 34.43 | 34.43 | 34.44 | 8.73 → 7.37 |
| A4-L-R004S01C01 | **16.95** | 18.72 | 17.77 | 17.66 | 17.65 | 17.01 → 15.98 |
| A4-L-R004S02C01 (fallback = MOSS in every variant) | 18.79 | 18.79 | 18.79 | 18.79 | 18.79 | 16.67 → 16.67 |
| ALI-R8009-M8024 | 4.23 | 4.23 | 3.75 | **3.70** | 3.73 | 5.29 → 4.79 |
| ALI-R8009-M8027 | 4.67 | 4.67 | 4.19 | 4.15 | **4.14** | 5.76 → 5.23 |
| ALI-R8008-M8017 | 6.56 | 6.56 | 5.86 | **5.83** | **5.83** | 7.49 → 6.68 |
| **mean AISHELL-4 (3, as-is)** | **14.81** | 24.39 | 23.66 | 23.63 | 23.63 | |
| **mean AISHELL-4 (2 with the full chain)** | **12.82** | 27.19 | 26.10 | 26.05 | 26.05 | |
| **mean AliMeeting (3)** | 5.15 | 5.15 | 4.60 | **4.56** | 4.57 | |
| **mean all 6 (as-is)** | **9.98** | 14.77 | 14.13 | 14.09 | 14.10 | |
| dev mean (D1 + R1, 6 rec.) | 38.28 | 32.38 | 31.90 | 31.46 | 31.38 | |

Final-system error split, sub / ins / del (%):
* S06C01: 2.8 / 16.4 / 15.3, mostly deletions and insertions from the merged speaker (cpCER counts 003-M's text as
  deleted and inserts it under 007-M).
* S01C01: 7.9 / 5.2 / 4.6.
* AliMeeting: 2.1–2.2 sub, 0.3–0.6 ins, 1.0–3.5 del.

## 5. Answers to the four questions

### (1) Does Nemotron count 2–3 and 5–8 speakers correctly? Does M3 (min_share 0.015) merge or split wrongly?

* **2–3 speakers: yes.** Nemotron gives 2, 2 and 3, exactly right, with sensible shares. MOSS is also exact, M3 takes
  no action, and the count is correct on all 3 AliMeeting sessions. However, Nemotron's DER (4.2–12.8) is worse than
  MOSS's (1.7–3.2) on these sessions: its activity is coarser, but its count is right.
* **7 speakers: no on 2 of 3.** Nemotron gives 6 on S06C01 and S01C01, and 7 on S02C01. The two failure modes differ:
  * **S06C01 (catastrophic).** Nemotron fuses two large male speakers, 003-M (839 characters, 13.9 %) and 007-M
    (19.2 %), into one channel (spk1: 34 % of its speech, 60 % of it 007-M).
    * MOSS had separated all 7 speakers almost perfectly: each MOSS speaker ≥ 94 % pure, plus one vestigial 0.7 s
      speaker.
    * M3 trusted the count of 6 and merged MOSS's S03 (= 003-M) into S08 (= 007-M), so 003-M became a missed
      speaker.
    * cpCER went from 8.69 to 35.65 (**+27 pp**) and DER from 2.6 to 15.8. This is a **wrong merge of a large real
      speaker**, a failure mode never seen on dev (dev merges only removed an over-split 5th label).
  * **S01C01.** Nemotron has no channel for 007-M (1.3 % of the characters, 97 characters, 28.6 s). This is the same
    pattern as dev speaker P016 (0.8 %), who also never got a Nemotron channel.
    * MOSS had this speaker as a 99.9 %-pure separate label.
    * M3 merged it away (S07). Cost: +1.77 pp (16.95 → 18.72). Another wrong merge.
  * **S02C01.** Nemotron finds all 7 speakers, but the smallest channel (003-M) has 1.1 % of its speech, below
    min_share 0.015. M3 would therefore have counted 6 = MOSS's 6 and done nothing; it was in fact not run because
    embed failed.
    * The 0.015 vs 0.01 choice (AUD-A) matters here. At 0.01 M3 would have attempted a split for a real 1.1 % speaker,
      who has only 90 reference characters.
* **No wrong splits occurred.** The opposite risk named in AUD-A (a spurious 1.5–3.3 % Nemotron channel) did not
  appear; every Nemotron channel maps to a real speaker (dominant-speaker purity 60–99.6 %).
* **Net effect of M3 here:** on the two AISHELL sessions where it acted it cost +28.7 pp in total. Overall it was
  harmful on 2 of 2 sessions where it acted, versus helpful on 3 of 3 on dev.
  * Its dev gains came from cases where MOSS mis-counted (an over-split 5th label, a smeared speaker).
  * On these corpora MOSS counts at least as well as Nemotron. Counting non-vestigial speakers, MOSS is exact on 5 of 6
    (S06C01: 7 plus one 0.7 s vestigial label); its only miss is a 1.1 % speaker (S02C01). Nemotron is exact on 4 of
    6, and one of its misses is a merge of two large speakers.
  * When the two disagree, M3 always sides with Nemotron. That rule was learned on 3 dev sessions where Nemotron was
    always right.

### (2) Is the ablation ordering preserved (round 4 ≥ 7 ≥ 12 ≥ 14)?

Five recordings have the full chain (S02C01 is MOSS-only in every variant). Each step:
* **Round 4 → 7 (clean + dom80 text ROVER): holds.** All 5 improve: −0.48, −0.48, −0.70, −0.95, −1.22 pp. Mean
  −0.77 pp, against −0.48 on dev.
* **Round 7 → 12 (multi-front-end fusion): holds weakly.** 4 of 5 improve: −0.05, −0.04, −0.03, −0.11. S06C01 is
  unchanged at 0.00, where only 0.016 % of characters changed. Mean −0.05 pp, against −0.44 on dev.
* **Round 12 → 14 (VibeVoice as 7th voter): does not hold, about null.**
  * Changes: +0.01 (S06C01), −0.01 (S01C01), **+0.03** (M8024), −0.01 (M8027), 0.00 (M8017). Mean +0.002 pp, 2 of 5
    improve. On dev it was −0.08.
  * VibeVoice covered 25–89 % of the fused segments, but the fusion step itself changes only 0.02–0.56 % of characters
    here.
* Overall **round 4 ≥ round 7 ≥ round 12 ≈ round 14** (AliMeeting mean 5.15 ≥ 4.60 ≥ 4.56 ≈ 4.57). The text steps
  still help on new sessions. Their relative gain is larger than on dev: −11.3 % of cpCER on AliMeeting and −3.4 to
  −5.7 % on AISHELL, against −3.1 % on dev.
* Speaker-agnostic CER falls on every full-chain recording (−0.5 to −1.4 pp), including S06C01. The text steps are
  robust; the speaker step is not.
* Against MOSS beam 2 alone, **round 4 is worse on AISHELL-4** (the M3 merges) and equal on AliMeeting (no M3 action,
  centroid moves 0). So on these corpora the whole adopted gain comes from the text steps.

### (3) Do the health diagnostics flag anything, and are the flags informative?

Flags per recording (from `run_full/health.md`):

| recording | flags | measured problem? |
|---|---|---|
| A4-L-R004S06C01 | **\|Nemotron − MOSS\| = 2 (≥ 2)**; count ranges (Nemotron 6, MOSS 8, final 6 outside [4, 4] / [4, 5]); dom80 change 0.16 % and fusion change 0.016 % **below** the dev range | **yes: wrong merge, +27 pp** |
| A4-L-R004S01C01 | count ranges (6 / 7 / 6); dom80 0.87 % and fusion 0.24 % below the dev range | yes: wrong merge of a 1.3 % speaker, +1.8 pp. Not caught by the \|Δ\| ≥ 2 flag (Δ = 1) |
| A4-L-R004S02C01 | count ranges (7 / 6 / 6); **FALLBACK/DEGRADATION: embed OOM → output = MOSS** (plus 4 "OOM on the shared GPU → retried") | yes: degraded output (correctly reported; cause mislabelled) |
| ALI-R8009-M8024 | count ranges (2 / 2 / 2); step-4 clean 0.72 %, dom80 0.18 %, fusion 0.16 % below the dev range | no |
| ALI-R8009-M8027 | count ranges (2 / 2 / 2); clean 0.82 %, dom80 0.08 %, fusion 0.23 % below the dev range | no |
| ALI-R8008-M8017 | count ranges (3 / 3 / 3); dom80 0.15 %, fusion 0.56 % below the dev range | no |

* **Informative:**
  * The |Nemotron − MOSS| ≥ 2 flag fired exactly once, on the catastrophic recording (1 hit, 0 false alarms, 1 miss:
    S01C01 with Δ = 1).
  * The fallback/degradation flag is informative too.
* **Uninformative:**
  * The **speaker-count range flags fire on all 6 recordings**, because the dev baseline has 4 speakers everywhere.
    They cannot distinguish a correct 2 from a wrong 6.
  * The **text-change-fraction flags fire for being *below* the dev range on all 6.** This reflects that MOSS is
    already far more accurate here (CER 5–17 %), so the voters rarely out-vote it. That is a domain signal (or a sign
    of training-data overlap), not a fault.
* A flag that would have helped: **M3 merges a MOSS speaker who is "pure" and well separated by embeddings.**
  * S06C01 S03: 219 s, 99.8 % one reference speaker. S01C01 S07: 28.6 s, 99.9 %.
  * These are not vestigial labels. The health report does print `m3_action` (`merge ['S03']`) and
    `m3_segments_moved` (24), but neither is range-checked.

### (4) Absolute numbers vs dev, and training-data exposure

* **Absolute level.** Full system 14.10 mean over 6 (AISHELL-4 23.63, AliMeeting 4.57) vs dev 31.38. MOSS alone 9.98
  (AISHELL 14.81, AliMeeting 5.15) vs dev 38.28.
  * On AliMeeting the relative gain over MOSS is −11.3 %, within the dev per-session range (−7 % to −28 %).
  * On AISHELL-4 the system is **+103 % worse than MOSS** (2 full-chain sessions; +59 % over all 3 as-is).
* **MOSS-Transcribe-Diarize.** Its tech report (arXiv 2601.01554, §3.1) says: "the AISHELL-4 dataset … We use the
  averaged channel of the far-field signals for **both training and evaluation**". The AISHELL-4 Test set is its
  benchmark, so the train split is in training and the test split is presumably held out. AliMeeting appears only as
  an evaluation column; its use in training is not stated.
* **Nemotron-3-Diarization.** Its HF card lists in its training data "AISHELL-4 | Mandarin | Train" and "AliMeeting
  Mandarin Corpus | Mandarin | Train; force-aligned", plus AliMeeting headset audio for simulated mixtures. AliMeeting
  Test Near/Far are its evaluation sets.
* **FireRedASR2-AED.** About 200 k h of supervised data, no corpora named; AISHELL-4 / AliMeeting not stated.
* **Qwen3-ASR-1.7B.** About 40 M h of pseudo-labelled data, none named; not stated.
* **VibeVoice-ASR.** Supervised fine-tuning uses MLC-SLM and Fisher train splits plus synthetic data. AISHELL-4 and
  AliMeeting are used only as evaluation sets; the pretraining corpus is unnamed, so their training use is not stated.
* **ERes2Net-aug (3D-Speaker).** "Large Chinese speaker dataset, ~200 k speakers"; not stated.
* **Evidence of familiarity on these exact recordings' domains:**
  * MOSS DER is 1.7–6.7 % vs 27–29 % on dev.
  * MOSS reproduces the corpora's transcription conventions character for character: 幺 counts identical, no Arabic
    digits.
  * MOSS CER on AliMeeting far channel 0 is 5–7.5 %, very low for 8-mic far-field meeting speech.
* So these sessions are **in-domain for MOSS and Nemotron** (same rooms, recording set-up and annotation conventions as
  their training splits, though different sessions). The absolute levels say nothing about a genuinely new domain, and
  the dev set (gaming chat, other devices) remains the only out-of-domain evidence.
* What does transfer as a mechanism check:
  * the text steps' consistent gain;
  * the count step's dependence on Nemotron being right;
  * the embedding stage's memory sensitivity to long segments.

## 6. Robustness finding: embed-stage OOM on long segments (A4-L-R004S02C01)

* **Where:** `reattr2_anchor.embed_aug` calls `_cap_gpu()` → `torch.cuda.set_per_process_memory_fraction(2.5 GB)`, and
  `ERes2NetAugEmbedder(max_batch=4)` pads each batch of 4 segments to the longest.
* **Why here:** S02C01's MOSS segments are long (p99 19.3 s, max 20.2 s; dev p99 9.4–16.5 s), so one batch needs
  1.59 GB + 0.54 GB plus 0.40 GB of fragmentation, which exceeds 2.5 GB.
* **Deterministic:** identical numbers on all 7 attempts, with 18.5 GB free at the first one, and
  `expandable_segments` does not help.
* **Not purely about length:** M8017 has a 24 s segment and passed, so the trigger is a batch of 4 long segments.
* **Consequence:** the chain stops after Nemotron and the output is MOSS beam 2.
  * Here that was the *better* outcome, given what M3 did elsewhere.
  * But it silently removes the text steps.
  * The health report flags the degradation, but `run_stage` labels it "CUDA OOM on the shared GPU → retried" and
    spends 4 × 2 min retrying.
* No code was changed (rule). Recommended fixes are in §7.

## 7. Recommendations

1. **Do not let M3 merge a MOSS speaker on Nemotron's word alone.** Two wrong merges in 2 of 3 seven-speaker sessions,
   one costing 27 pp, outweigh the dev gains on a single held-out domain. Possible gates, to be checked against the dev
   reproduction and pre-registered before use:
   * require the merged MOSS speaker to be vestigial / small (for example < 3 % of characters), or
   * require it to be embedding-close to the target (ERes2Net-aug cosine above a margin), or
   * block a merge when the MOSS speaker is ≥ 90 % covered by Nemotron speech that Nemotron attributes to an
     already-matched speaker.

   Simplest safe default: *merge only vestigial-sized speakers; always allow splits.* That rule keeps the merge of the
   over-split 5th label on dev 20260915-6_R1 only if it meets the size cap (check), and it keeps both dev splits.
2. **Make the speaker-count health flag informative.**
   * Range-check counts only for disagreement, not absolute value (dev range [4, 4] is meaningless for other meeting
     sizes).
   * Add a flag "M3 merged a non-vestigial, embedding-pure MOSS speaker" (`m3_action` = merge with the merged label
     > 3 % of characters).
   * Only flag text-change fractions *above* the dev range: low change is benign.
3. **Fix the embed OOM.**
   * Sort segments by length and/or cap the crop length (for example 15 s, as the centroid step needs no more), or
     lower `max_batch` adaptively on OOM.
   * Do not classify an OOM as "shared GPU" when the process hit its own `set_per_process_memory_fraction` cap. The
     message contains "GiB allowed", and retrying is pointless.
   * Any change must re-run the dev byte-identity check (the embeddings feed the centroid step).
4. **Keep the text steps:** they transfer (5 of 5 for round 4 → 7, 4 of 5 for round 7 → 12, and CER improves
   everywhere). The VibeVoice 7th voter is null here (round 12 ≈ 14), so `--no-vibevoice` costs nothing on these
   corpora and saves about 4 min and 20 GB of GPU memory per recording.
5. **For a genuinely out-of-domain check,** use data that MOSS and Nemotron have not trained on. AISHELL-4 and
   AliMeeting are in their training domains, and both cards say so. Candidates: other Mandarin meeting or
   conversational sets not named in the cards, or new in-house recordings with 2–3 and 6+ speakers. The
   AISHELL-4 / AliMeeting result should be read as *a mechanism test of the count step and the text steps*, not as a
   performance estimate.
6. Six AliMeeting 2-speaker sessions are 32.05–34.4 min and would exercise the chunked long fallback. That path
   remains untested on real data; one of them would be a cheap test (about 15 GPU-min).

## 8. Caveats

* 6 recordings, 2 corpora, channel 0 only.
* AISHELL-4 is cut to 30 min.
* S02C01 has no full-chain result.
* All AliMeeting 2-speaker sessions come from one room (R8009).
* The GPU was shared, so stage times (MOSS 503–711 s per 30 min) include contention and are not clean runtime
  numbers.
* The packaged default changed to round 18 (`nbest_cn`) during this validation. Round 18 was **not** run here; the
  results are for round 14 (`--onebest`) and its fallbacks.
* Reference-quality differences: AISHELL-4 markup removed as described; fillers kept.
