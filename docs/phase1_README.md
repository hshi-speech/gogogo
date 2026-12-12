# Phase 1 — ensemble analysis framework

Code: `mtasr/ensemble/` (new package; imports from `mtasr.evaluate`, `mtasr.textnorm`, `mtasr.data`
and changes no existing file). Driver: `bash scripts/phase1_run_all.sh [--jobs N]`. It is
idempotent; re-run it whenever new systems appear. Log: `logs/phase1_run_all.log`.

```
results/<run>/<sess>_<dev>/segments.json ──export──> hyps/<system>/<sess>_<dev>.jsonl ──┬─ score            -> systems tables
data/refs/<sess>_<dev>.json ─────────────export──> hyps/reference/...                    ├─ complementarity  -> oracle tables
hyps/<external system>/*.jsonl (written by other tools) ────────────────────────────────┤─ fusion           -> fusion tables
                                                                                         └─ error_analysis   -> coverage / alignment
```

## 1. Unified hypothesis schema (`mtasr/ensemble/schema.py`)

JSONL, one segment per line, with exactly these keys:

| key | type | meaning |
|---|---|---|
| `session` | str | `20260909-1`, `20260909-6`, `20260915-6` |
| `device` | str | `D1` or `R1`: two microphones of the same conversation, always separate tracks |
| `speaker` | str | system-local speaker label |
| `start`, `end` | float | seconds |
| `text` | str or null | raw text as produced (not normalised) |
| `confidence` | float or null | segment confidence; null when the system has none (all current systems) |
| `system` | str | system name (= `hyps/<system>/` directory); `reference` for references |
| `provenance` | dict or null | run_name, diarizer, asr, separator, enhance flags, num_speakers_mode, segment config, diarizer_info, and `models` (model ids from the mtasr source + the revision found in the local HF / ModelScope cache, marked "current, not necessarily the one used at run time"), source path |

`export.py` copies segments one-to-one: no merging, no filtering, overlapping segments and
backchannels kept, text as stored. It skips unchanged files using size/mtime fingerprints in
`hyps/<run>/_export_meta.json`. It never writes into `hyps/moss_transcribe_diarize/`, which another
agent writes, and skips `results/moss_transcribe_diarize__e2e/` while that external directory
exists. Loaders: `schema.load_all()` returns `{system: {recording: [Hyp]}}`, and
`schema.load_dataframe()` returns a tidy pandas DataFrame with one row per segment.

## 2. How to add a system

* **Pipeline run**: drop `results/<run>/<session>_<device>/segments.json` (plus `config.json` and
  `run_meta.json` for provenance) and re-run the driver.
* **Any other system**: write `hyps/<name>/<session>_<device>.jsonl` in the schema above and re-run
  the driver. If the name should never be overwritten by export, add it to `EXTERNAL_HYPS` in
  `schema.py`.
* Systems that lack some recordings appear in the systems tables (mean rows marked `MEAN (k/3)`).
  They are left out of the oracle and fusion pools until complete.
* Systems whose name starts with `oracle__` (reference segmentation) or contains `nspk-oracle`
  (oracle speaker count) are reported but flagged, and excluded from complementarity and fusion.
* End-to-end systems are recognised by name (`moss_transcribe_diarize`, `*__e2e`). The
  e2e-vs-modular comparison in `docs/phase1_complementarity.md` then fills in automatically.

## 3. Tables (all under `results/phase1/`)

| file | content |
|---|---|
| `systems_{D1,R1}.{md,csv}` | per system × session + mean row: cpCER, cpCER S/I/D counts and rates, ref chars, n_ref/n_hyp speakers, speaker-count error and its absolute value, missed / false-alarm speakers (cp assignment), DER/miss/FA/confusion (collar 0.25, from the JSONL segments), CER, CER_ovl, CER_nonovl, tcpCER, #segments |
| `systems_all.csv` | everything, including the cp speaker assignment and the missed/FA speaker lists |
| `equivalence_check.{md,csv}` | JSONL re-scoring vs the existing `metrics.json` |
| `pairwise_oracle_{D1,R1}.{md,csv,png}` | N×N pairwise reference-aware candidate-selection **ORACLE** (mean cpCER over sessions; diagonal = single system) |
| `complementarity.md`, `complementarity_{D1,R1}.json` | best-system-per-session ORACLE, all-system ORACLE + windows won per system, uniquely-correct utterances (per system and per family), correct by none, missing-speaker matrices, windowing overhead, complementary-error Jaccard |
| `missing_speakers_{D1,R1}.csv` | per system × recording: missed reference speakers and the % of reference chars they carry |
| `error_jaccard_{all,ovl,nonovl}_{D1,R1}.csv` | Jaccard of the wrong-utterance sets (window CER > 0.2) per system pair |
| `fusion_{D1,R1}.{md,csv}` (+ `_mean.csv`, `_pairwise_summary.csv`), `fusion_all_runs.csv` | fusion results with the matching ORACLE alongside; see `docs/phase1_fusion.md` |
| `fusion_anchors.json`, `fusion_alignment.md`, `fusion/` | anchors used, speaker-alignment tables, fused / unmatched JSONL |
| `speaker_alignment_{D1,R1}.csv`, `coverage_{D1,R1}.csv` | error analysis: cp mappings, speaker-count errors, uncovered reference speech (time and chars, overlapped vs non-overlapped) per system, for the union of all systems, and for the fused outputs |
| `cache/` | score / oracle caches keyed by file fingerprints; safe to delete |

Docs: `docs/phase1_complementarity.md` and `docs/phase1_error_analysis.md` are regenerated on each
run; text below the `MANUAL NOTES` marker is preserved. `docs/phase1_fusion.md` describes the
fusion interface.

## 4. Definitions

* Text normalisation and tokenisation come from `mtasr.textnorm` (NFKC, lowercase, letters and
  digits only, single characters).
* cpCER, CER, DER, CER_ovl/nonovl and tcpCER call the functions in `mtasr.evaluate`. The one
  exception is fused outputs with more than 20 speakers, which meeteval refuses; those use
  `fusion.cpcer_hungarian`, which is exact and was verified against meeteval.
* Mean rows are unweighted means of per-recording rates over sessions, as in `results/summary.md`.
* **Oracle windows** (complementarity): each reference utterance is one window. The windows of a
  reference speaker tile the timeline, splitting at the midpoints between that speaker's consecutive
  utterances. Hypothesis characters are spread uniformly over their segment and assigned through
  the system's global cp mapping. Characters of hypothesis speakers mapped to no reference speaker
  form one "unassigned" bucket per system. Per window, the system with the fewest character errors
  is selected; ties go to the system with lower recording cpCER. For the unassigned bucket, the
  system with the fewest such characters is selected. The composite is re-scored with cpCER.
  Boundary effects make window-level error counts pessimistic, by 5–30 % here; the factor is
  reported as "windowing overhead". This affects the correct/wrong labels but not the re-scored
  composite cpCERs.
* "Correct" utterance: window CER ≤ 0.2. The complementary-error Jaccard is also given with
  wrong = window CER > 0.5 as a sensitivity check, because on this data 0.2 marks over 90 % of
  utterances wrong for every system.

## 5. Validation rules

* **D1 and R1 are never combined.** Every analysis and every fusion runs per device;
  `fusion.check_single_track` raises on mixed input. Tables report D1 and R1 separately and never
  pool them.
* **No training.** Nothing is trained. Fusion parameters are fixed defaults. Any future tuning must
  use leave-one-session-out CV with both devices of the held-out session held out together, and
  only the CV numbers may be reported next to the defaults.
* The "best" anchor is selected in-sample and labelled so; the `best_loso` anchor is the
  session-disjoint alternative.
* Every oracle is labelled ORACLE. Systems missing at run time are named in every table header; a
  missing system's results are unavailable, not zero.
