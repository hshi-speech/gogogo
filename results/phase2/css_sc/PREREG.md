# R11-B pre-registration — re-transcribe strong-overlap anchor segments from NOTSOFAR-1 single-channel CSS streams

Written 2026-12-12, after the R11-A CSS diagnostics (stream–speaker cosines, reference-free) and BEFORE computing the
S_strong set, any ASR output on CSS audio, any feasibility number or any cpCER of this experiment.
Code: `mtasr/ensemble/ovl_css.py` (imports `ovl_retx` read-only; does not modify it).

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical). D1 and R1 are
independent tracks (CSS ran per recording; enrolments per recording); parameters shared across devices.
References only in the scorer, the ORACLE/dev feasibility table and the ORACLE accuracy columns.

## 1. Segment sets (reference-free)
- **S_all** = R10-A set S: anchor segments ≥ 1 s that overlap another anchor segment and are not in the R7-B dom80 set
  (`ovl_retx.s_set` → `clean_seg_asr.clean_flags`, `asr_ens2.ovl_targets(key, 0.8)` / `asr_ens2.dominance`).
- **S_strong** ⊂ S_all = segments on which ≥ 2 Nemotron-3 speakers (frames `results/phase2/diar_guided/frames/nemotron3`,
  probs ≥ 0.5) are simultaneously active on ≥ 50 % of the segment's 10-ms frames.
- Reported per recording: count, duration, segments with own-speaker enrolment.
- Segments whose own speaker has no enrolment (`ovl_tse.enrol_segments`, ≥ 1 s) keep the anchor text (counted).

## 2. Extraction (crop = [start − 0.3, end + 0.3] s)
CSS streams = `data/frontend/css_sc/<rec>/stream{0,1,2}.wav` (NOTSOFAR-1 SC Conformer, default settings, whole file).
Per segment: among non-silent streams (crop energy ≥ −20 dB relative to the mixture crop) pick the one with the highest
ERes2Net-aug cosine to the own speaker's enrolment (`results/phase2/css_sc/stream_choice.jsonl`).
**Fallback**: if that stream's cos_own − cos_other < 0.1 (other = `ovl_retx.other_speaker`), use the raw crop instead
(frequency reported). If the other speaker has no enrolment the margin is undefined: the chosen stream is used
(counted as matched, excluded from rule iii).
Audio version `css` = chosen stream crop or raw-crop fallback; control version `raw` = raw crop for every segment.

## 3. ASR and feasibility (dev) — GATE
FireRedASR2-AED and Qwen3-ASR-1.7B (existing workers `mtasr/ensemble/clean_seg_workers/`, own venvs,
`asr_ens.WORKER_BATCH`) on the css-stream crops (non-fallback segments) and on the raw crops; cache
`results/phase2/css_sc/asr/<version>/<model>/<rec>.json` (a raw cache from R10-A with an identical item signature may be
copied instead of recomputed). The `css` text of a fallback segment = its `raw` text.
Feasibility table on S_all and S_strong (per device and pooled): speaker-agnostic segment CER = Σ Levenshtein(text,
own-speaker reference chars in [start, end]) / Σ |target| (target = `ovl_retx.oracle_targets`, cpCER assignment of the
anchor) for MOSS, FR-css, QW-css, FR-raw, QW-raw; agreement rate (agreed-substitution slots / MOSS chars) and
**agreement precision** = (changed − net) / (2·changed) after applying all agreed substitutions (resp. insertions) of
FR and QW vs MOSS, error = semi-global distance to the own-speaker reference in [start − 1, end + 1] (identical to
R10-A §5). Also on the non-fallback subset.
**GATE: run §4 only if the pooled agreed-substitution precision on `css` audio is ≥ 0.55 on S_all or on S_strong.**
Otherwise write the table and stop (no hyps).

## 4. Family (6 configs, fixed order), each applied on its set only, all other segments = anchor
Voting on the MOSS backbone, MOSS weight 1.5, FR 1, QW 1 (a non-MOSS option needs both voters), FR/QW from `css` audio:
1. `all-sub`: `asr_ens.vote(..., sub_only=True)` on S_all (= the adopted rover3w1.5 rule, substitution-only);
2. `all-subins`: substitutions + agreed insertions (`ovl_retx.vote_subins`; deletions never applied) on S_all;
3. `all-unan20`: unanimity edits (`ovl_retx.agreed_edits` → substitutions and insertions where FR == QW, applied with
   `ovl_retx.apply_edits`) only on S_all segments whose chosen stream is not a fallback and has cos_own − cos_other ≥ 0.2;
4. `strong-sub`, 5. `strong-subins`, 6. `strong-unan20`: the same on S_strong.
LOSO over the family: hold out one session (both devices), pick the config with the lowest mean cpCER over the other
4 recordings (ties → family order) (`clean_seg_asr.loso_shared`). Reported: per recording in-sample and LOSO cpCER with
S/I/D rates, changed / inserted characters, ORACLE accuracy (own-speaker, `ovl_retx.oracle_own`; all-speaker,
`asr_ens.oracle_changes`), speaker-agnostic CER. cpCER via `p2score` (the library behind `scripts/score_systems.py`);
the delivered hyps are additionally scored with `scripts/score_systems.py`. Hyps `hyps/moss-ovlcss__<cfg>`,
`hyps/moss-ovlcss__loso`.

## 5. Adoption rule
The family-LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is
worse than the anchor by > 0.3 pp. The family is not extended after seeing results.

## Addendum A (2026-12-12, coordinator / user request; written before any ASR output on CSS audio was read and before any scoring)
1. **Cache layout for cross-front-end fusion.** `css` ASR outputs are computed for EVERY S_all segment with own-speaker
   enrolment (the chosen stream of §2 even when its margin is < 0.1; for the 4 segments where all streams are below
   −20 dB, the stream with the highest cos_own), crop = segment ± 0.3 s, in the R10-A schema
   (`{"sig": [[id, start, end], ...], "items": {id: text}, "meta": {...}}`, id = anchor segment index, start/end =
   0..crop length of `results/phase2/css_sc/audio/css/<rec>/<id>.wav`) under `results/phase2/css_sc/asr/css/<model>/<rec>.json`.
   The raw-crop control has exactly R10-A's segment set and signature → it is read from
   `results/phase2/ovl_retx/asr/raw/<model>/<rec>.json` (not duplicated). Marker `results/phase2/css_sc/asr/.done` when
   6 recordings × 2 models are written. The raw fallback of §2 is applied only inside this experiment's rules /
   feasibility (`css` text of a fallback segment = raw text), unchanged.
2. **Direct replacement arm (reported regardless of the gate; not part of the LOSO family).** On S_strong and on S_all,
   MOSS's text of each enrolled segment is replaced by single-speaker ASR output on the chosen CSS stream (no raw
   fallback, no MOSS vote): `<set>-fr` (FireRedASR2-AED), `<set>-qw` (Qwen3-ASR), `<set>-rover2` (FR and QW ROVER-ed
   without MOSS, uniform weights: character alignment `asr_ens.align` on the longer of the two outputs as backbone;
   with two equal-weight voters every disagreement is a tie, resolved toward the non-empty option and, for
   substitutions, toward the backbone, i.e. backbone + the other output's insertions). 6 configs, hyps
   `hyps/moss-ovlcss__direct-<set>-<asr>`, scored with `scripts/score_systems.py`; reported per recording in-sample
   cpCER and S/I/D next to the anchor, plus segment-level CER vs MOSS (dev). Each config is parameter-free, so
   in-sample = held-out; the adoption rule of §5 is applied to each of them as well (≤ 31.81 / 31.99, no recording
   worse by > 0.3 pp).
