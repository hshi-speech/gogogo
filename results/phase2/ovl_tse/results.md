# R8 — overlap-region TSE for the masked speaker: STOPPED at the pre-registered ceiling gate

**Verdict: the ORACLE ceiling is 0.57 pp (D1) / 0.58 pp (R1), below the pre-registered 1.0 pp gate on both
tracks → steps 2–6 (enrolment, WeSep / MossFormer2 extraction, FireRed / Qwen3 ASR, insert family, LOSO) were not
run.** The adopted best stays `moss-asrens2__ovldom__B-dom80` (31.81 / 31.99, LOSO identical). No `hyps/moss-ovltse__*`
written. GPU minutes: 0 (everything is CPU on cached outputs: Nemotron frames, anchor hyps, references).

Code: `mtasr/ensemble/ovl_tse.py` (`regions` = pre-registered step 1 + gate; `diag` = post-hoc ORACLE diagnostics;
`report` → `results.csv`). The extraction / ASR / family code paths (`extract`, `asr`, `family`) are written but were
**never executed** (gate failed), so they are untested. Logs: `logs/phase2/ovl_tse_regions.log`, `logs/phase2/ovl_tse_diag.log`.
Files: `regions.json` (all regions, items, mapping), `regions_stats.json`, `diag_ceilings.json`, `diag_deletions.json`, `results.csv`.

## Pre-registration (verbatim copy of PREREG.md, written before any number)
Written 2026-12-12 before any region, ceiling, extraction or ASR number was computed.

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording
D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01). D1 and R1 are independent tracks; parameters shared;
LOSO = hold out one session (both devices), choose the config with the lowest mean cpCER over the other 4 recordings
(ties → family order below). Scoring only via `p2score` / `scripts/score_systems.py`. References are read only by
the scorer, ORACLE rows and dev statistics (labelled).

### 1. Regions (reference-free, per recording)
- Nemotron-3 offline frames (`results/phase2/diar_guided/frames/nemotron3/<rec>.npz`), active = posterior ≥ 0.5
  (`diar_guided.Diar`, same as every previous round).
- For every speaker pair (k1, k2): frames where exactly these two are active; runs merged across gaps ≤ 0.2 s;
  runs ≥ 0.6 s kept; then padded by 0.3 s on both sides (clipped to the file) → region [a, b].
- Anchor speaker ↔ Nemotron speaker mapping: Hungarian on time co-occurrence (`asr_ens.nemo_of` mechanics,
  `diar_guided.cooc/hungarian`) of the anchor's segments.
- For each region and each of its two Nemotron speakers k: if k is mapped to anchor speaker s and the union of
  s's anchor segments covers ≥ 30 % of [a, b] → **covered**, else **masked** (unmapped k → masked, but no insert
  is possible; counted).
- Reported per recording: #regions, #masked (region, speaker) items, masked time; dev (reference): share of
  reference overlapped speech time (≥ 2 reference speakers) inside masked regions; share of reference deleted
  characters (cpCER-assignment char alignment of `error_budget.align`, char time spread uniformly) inside masked
  regions, total and restricted to deletions of the reference speaker assigned to the masked anchor speaker.

### 2. ORACLE ceiling (dev, reference-aware) and GATE
For each masked item (region [a, b], anchor speaker s = map(k)): reference speaker r = cpCER assignment of s on
the anchor; insert one segment (speaker s, time [a, b]) whose text = the characters of r's reference utterances
falling in [a, b] (proportional character cut, `local_ops.cut_text`). Score per recording.
**Gate: steps 2–6 run only if the ceiling improves the anchor by ≥ 1.0 pp (mean over 3 sessions) on at least one
track.** Otherwise only the region table and ceiling are written and the experiment stops.

### 3. Enrolment
Per anchor speaker s mapped to Nemotron k: anchor segments of s with duration ≥ 1 s on which exactly one
Nemotron speaker, namely k, is active on ≥ 90 % of the frames; sorted by duration (longest first), concatenated
(16 kHz) up to 40 s. ERes2Net-aug (`iic/speech_eres2net_sv_zh-cn_16k-common`) embedding of the enrolment.

### 4. Extraction (per masked item; crop = [a − 0.5, b + 0.5] at 16 kHz)
- `tse`: WeSep BSRNN + ECAPA (the only WeSep checkpoint present locally: `envs/wesep_model`, VoxCeleb1 online
  mixtures), enrolment waveform of s (max 40 s).
- `sep`: MossFormer2_SS_16K 2-speaker separation of the crop; the stream with the higher ERes2Net-aug cosine to s's
  enrolment is kept.
- `raw`: the unprocessed crop (control only).
- Diagnostic (no clean reference exists → no SI-SDR): ERes2Net-aug cosine of each output to the masked speaker's
  enrolment vs the covered speaker's enrolment (leakage).

### 5. ASR + insert family
FireRedASR2-AED and Qwen3-ASR-1.7B (existing workers, own venvs, no padding beyond the crop) on each output of
`tse`, `sep`, `raw`. Agreement = Levenshtein(FR, QW) / mean(|FR|, |QW|) on normalised chars (`textnorm.tokenize`);
agreed if ≤ τ and both non-empty. Inserted text = LCS of the two outputs (`lcs`) or the FireRed text (`fr`).
Drop if ≥ 60 % of the inserted characters (multiset) occur in the anchor text of the *other* speakers over the
crop window (`local_ops.dup_frac`, window = [a − 0.5, b + 0.5]) (leakage); drop if < 2 characters.
Inserted segment: speaker s, time [a, b].

**Family (8 configs, fixed order)**: source ∈ {tse, sep} × τ ∈ {0.2, 0.4} × text ∈ {lcs, fr}, order
tse-t0.2-lcs, tse-t0.2-fr, tse-t0.4-lcs, tse-t0.4-fr, sep-t0.2-lcs, sep-t0.2-fr, sep-t0.4-lcs, sep-t0.4-fr.
Controls outside the family (never selectable): the same 4 rules on `raw`; ORACLE-gated version of each source
(an agreed, non-leaking candidate is inserted only if, evaluated alone on the anchor, it lowers the recording's
cpCER error count) = precision ceiling of the candidate source; ORACLE accuracy of inserts = share of inserted
items that lower the error count when evaluated alone.

### 6. Adoption rule
A config (the family-LOSO composite) replaces the adopted best only if family-LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1)
and no recording is worse than the anchor by > 0.3 pp. The family is not extended after seeing results.

## Step 1 — regions (reference-free) and dev localisation

Nemotron-3, posterior ≥ 0.5, exactly two active ≥ 0.6 s (merge ≤ 0.2 s, pad 0.3 s). "masked" = mapped anchor speaker
covers < 30 % of the region. dev columns use the reference: `ref ovl` = reference time with ≥ 2 reference speakers;
deletions = D ops of the cpCER-assignment character alignment (`error_budget.align`), char time spread uniformly.

| recording | regions | region time s | masked items (both-masked regions) | masked time s | ref ovl s | ref ovl in regions | ref ovl in masked | deletions (chars) | del in masked | del of the masked speaker in masked, pp of ref chars | anchor cpCER | ORACLE ceiling | ceiling chars inserted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 31 | 45.8 | 3 (0) | 3.7 | 200.9 | 19.5 % | 1.5 % | 650 | 1.1 % | 0.08 | 28.88 | 28.72 | 13 |
| 20260909-1_R1 | 38 | 56.3 | 7 (0) | 9.2 | 200.9 | 24.1 % | 3.9 % | 661 | 4.1 % | 0.25 | 27.90 | 27.55 | 28 |
| 20260909-6_D1 | 102 | 148.2 | 56 (1) | 81.7 | 461.6 | 24.8 % | 13.8 % | 1302 | 16.1 % | 1.29 | 47.51 | 46.41 | 172 |
| 20260909-6_R1 | 83 | 123.4 | 64 (4) | 92.7 | 461.6 | 20.8 % | 14.2 % | 1294 | 11.4 % | 1.01 | 53.06 | 51.97 | 222 |
| 20260915-6_D1 | 44 | 61.2 | 14 (1) | 19.6 | 392.2 | 13.9 % | 3.9 % | 966 | 5.1 % | 0.37 | 19.05 | 18.60 | 47 |
| 20260915-6_R1 | 33 | 46.5 | 10 (1) | 13.3 | 392.2 | 11.0 % | 2.4 % | 791 | 4.8 % | 0.32 | 15.01 | 14.69 | 32 |
| **mean D1** | | | 73 items | 105 s | | | | | | | **31.81** | **31.25 (−0.57)** | |
| **mean R1** | | | 81 items | 115 s | | | | | | | **31.99** | **31.40 (−0.58)** | |

No Nemotron speaker was unmapped (every masked item has an anchor speaker). Total masked audio over all 6
recordings is **3.7 min** (the plan assumed 30–50 min). ORACLE ceiling = insert the reference's own words of the
reference speaker assigned (cpCER) to the masked anchor speaker, cut proportionally to each masked region; a
per-speaker-union (dedup) version gives the same 0.57 / 0.58.

**Gate: ≥ 1.0 pp on at least one track → FAILED (0.57 / 0.58).** In-sample = LOSO for this row (no parameter).

## Why the ceiling is so low (post-hoc ORACLE diagnostics, dev only, not used for any decision)

1. **Nemotron finds only 20–34 % of the reference overlap time.** Its overlap precision is high (0.81–0.96, ≈ the
   90 % quoted), but recall is 0.31 / 0.31 / 0.34 / 0.30 / 0.24 / 0.20 (frames with ≥ 2 active vs ≥ 2 reference
   speakers). The ≥ 0.6 s exactly-two-speaker regions then hold only 11–25 % of the reference overlapped time.
2. **Inside those regions the anchor already has a segment of *both* speakers almost everywhere.** Share of
   (region, speaker) items with anchor coverage < 30 %: 4.8 % / 9.2 % (20260909-1), 27.5 % / 38.6 % (20260909-6),
   15.9 % / 15.2 % (20260915-6); median coverage 0.63–0.91. MOSS's missing overlapped words are mostly *inside* its
   own time-covered segments of the right speaker (shortened / merged text), not in time spans where the speaker is
   absent — a time-coverage test cannot address them, and inserting there would duplicate the speaker's own text.
3. **Where the deletions are**: total deletions 8.4–17.7 pp of reference chars per recording; only 1.0–4.1 pp fall
   (by char time) inside any Nemotron region; of these, 0.5–1.1 pp belong to the speaker the anchor *does* cover in
   that region, and 0.08–1.29 pp to the masked speaker (table above) — the latter is the ceiling's raw material.

Ceiling under other region definitions (same ORACLE text; per-speaker union so no char is inserted twice):

| region variant (post hoc) | D1 ceiling (gain) | R1 ceiling (gain) | masked time D1 / R1 s |
|---|---|---|---|
| **pre-registered** (Nemotron, exactly 2, ≥ 0.6 s, cover < 0.3) | 31.25 (−0.57) | 31.40 (−0.58) | 105 / 115 |
| Nemotron, exactly 2, any length | 30.14 (−1.67) | 30.42 (−1.57) | 405 / 441 |
| Nemotron, ≥ 2 active, any length | 30.00 (−1.82) | 30.31 (−1.68) | 439 / 469 |
| Nemotron, exactly 2, ≥ 0.6 s, cover < 0.6 | 31.03 (−0.78) | 31.19 (−0.79) | 174 / 160 |
| Nemotron, ≥ 2, any length, cover < 0.6 | 29.97 (−1.85) | 30.22 (−1.77) | 652 / 619 |
| REFERENCE regions, exactly 2, ≥ 0.6 s, cover < 0.3 | 29.50 (−2.31) | 29.66 (−2.33) | 616 / 688 |
| REFERENCE regions, ≥ 2, any length, cover < 0.3 | 27.61 (−4.20) | 27.74 (−4.25) | 1137 / 1242 |
| REFERENCE regions, ≥ 2, any length, cover < 0.6 | 31.79 (−0.03) | 30.93 (−1.06) | 2058 / 1982 |

Reading: even with perfect text and perfect (reference) overlap regions, a masked-speaker insertion mechanism is
worth ≤ 4.2 pp, not the ≈ 11 pp of overlapped deletions — the rest is words dropped inside segments the anchor
already attributes to the right speaker. With Nemotron regions the perfect-text ceiling is 0.6 pp as registered and
1.6–1.8 pp if short regions are allowed; a realistic candidate source recovers only a fraction of that (R7-B edit
accuracy 0.52–0.65 on easier, single-dominant-speaker segments; Phase-1 TSE/separation never improved CER_ovl, F1/F14),
so even the most permissive post-hoc variant would most likely land well below 1 pp. Raising the coverage threshold
lets inserts duplicate partially covered speakers (REF cover < 0.6: −0.03 D1).

## What was not done (gate) and what it would take
- Steps 2–6 not run: no enrolment / extraction / ASR / insert / LOSO / ORACLE-gated insert numbers exist; no
  leakage diagnostics; WeSep: only one checkpoint is present locally (`envs/wesep_model`, BSRNN + ECAPA, VoxCeleb1).
- The family was not extended. The post-hoc "any length" variant passes 1.0 pp only as a perfect-text ceiling found
  *after* seeing results; testing it would need a new pre-registration, and the 3.7 → ~14 min of masked audio would be
  dominated by sub-0.6 s fragments where TSE / ASR agreement is weakest (R1-B1: cascade-ASR char similarity to MOSS only 0.18 on < 1 s crops).
- Rules respected: D1 / R1 never combined; references only in ORACLE / dev columns; in-sample = LOSO for the ceiling
  (no parameter); no training; GPU 0 min.
