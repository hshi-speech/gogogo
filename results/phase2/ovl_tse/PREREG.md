# PREREG — R8 overlap-region TSE for the masked speaker (`mtasr/ensemble/ovl_tse.py`)

Written 2026-12-12 before any region, ceiling, extraction or ASR number was computed.

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording
D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01). D1 and R1 are independent tracks; parameters shared;
LOSO = hold out one session (both devices), choose the config with the lowest mean cpCER over the other 4 recordings
(ties → family order below). Scoring only via `p2score` / `scripts/score_systems.py`. References are read only by
the scorer, ORACLE rows and dev statistics (labelled).

## 1. Regions (reference-free, per recording)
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

## 2. ORACLE ceiling (dev, reference-aware) and GATE
For each masked item (region [a, b], anchor speaker s = map(k)): reference speaker r = cpCER assignment of s on
the anchor; insert one segment (speaker s, time [a, b]) whose text = the characters of r's reference utterances
falling in [a, b] (proportional character cut, `local_ops.cut_text`). Score per recording.
**Gate: steps 2–6 run only if the ceiling improves the anchor by ≥ 1.0 pp (mean over 3 sessions) on at least one
track.** Otherwise only the region table and ceiling are written and the experiment stops.

## 3. Enrolment
Per anchor speaker s mapped to Nemotron k: anchor segments of s with duration ≥ 1 s on which exactly one
Nemotron speaker, namely k, is active on ≥ 90 % of the frames; sorted by duration (longest first), concatenated
(16 kHz) up to 40 s. ERes2Net-aug (`iic/speech_eres2net_sv_zh-cn_16k-common`) embedding of the enrolment.

## 4. Extraction (per masked item; crop = [a − 0.5, b + 0.5] at 16 kHz)
- `tse`: WeSep BSRNN + ECAPA (the only WeSep checkpoint present locally: `envs/wesep_model`, VoxCeleb1 online
  mixtures), enrolment waveform of s (max 40 s).
- `sep`: MossFormer2_SS_16K 2-speaker separation of the crop; the stream with the higher ERes2Net-aug cosine to s's
  enrolment is kept.
- `raw`: the unprocessed crop (control only).
- Diagnostic (no clean reference exists → no SI-SDR): ERes2Net-aug cosine of each output to the masked speaker's
  enrolment vs the covered speaker's enrolment (leakage).

## 5. ASR + insert family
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

## 6. Adoption rule
A config (the family-LOSO composite) replaces the adopted best only if family-LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1)
and no recording is worse than the anchor by > 0.3 pp. The family is not extended after seeing results.
