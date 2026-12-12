# Overlap-aware diarizers for MOSS speaker re-attribution: DiariZen (+ Nemotron-3-Diarization)

Code: `mtasr/diar/diarizen_run.py` (DiariZen worker, own venv), `mtasr/ensemble/diar_guided.py` (M1/M2/M3, ORACLE, LOSO, hyps),
`scripts/run_diarizen.sh`, `scripts/run_diar_guided.sh` (greedy segments), `scripts/run_diar_guided_beam2.sh` (beam2 segments),
`scripts/diar_guided_tables.py`. How to reproduce: `docs/diarizen_diar_guided.md`. Full tables: `summary_tables.md` (DER, every
LOSO family, ORACLE rows, key per-recording rows), `tables_methods.md` (every grid row, M3 decisions, full metrics of every
written system), `results.csv` (one row per written hyps system: per-recording cpCER + DER, MEAN_D1/MEAN_R1), `runs/<run>/`
(grid.csv, loso_cv.csv, loso_selection.csv, ORACLE_best_of_grid.csv, full_scores.csv, meta.json). Logs: `logs/phase2/diar_guided*.log`.

Rules followed: frozen models, no training; D1 and R1 processed independently; decision code never reads references
(ORACLE / dev rows are marked); LOSO = parameters shared across D1/R1, one session held out with both devices, chosen on the
other two sessions by mean cpCER of 4 recordings (`reattr_sens.loso_shared`, ties -> grid order); scoring only through
`mtasr.ensemble.p2score` (the module behind `scripts/score_systems.py`). `reattr2.py` is imported, not modified.

## Headline (D1 / R1, mean cpCER % over 3 sessions)

Primary anchor (changed during the task): `moss-reattr2-beam2__split_A-raw-cos-m0.05` = **34.09 / 35.84 in-sample, 34.53 / 36.09 LOSO**.

| system | in-sample | **LOSO** | note |
|---|---|---|---|
| `moss__beam2` (MOSS beam-2, raw) | 38.44 / 37.56 | — | segments + text of every beam2 row below |
| current best `moss-reattr2-beam2__split_A-raw-cos-m0.05` | 34.09 / 35.84 | 34.53 / 36.09 | anchor to beat |
| **Nemotron M3 `beam2:M3-diar+c0.05`** (count-guided split/merge from Nemotron, then the adopted centroid step) | 32.44 / 32.33 | **32.44 / 32.33** | same config chosen in all 3 folds (4-config family). `hyps/moss-diarg__nemotron3__beam2__loso-M3` |
| Nemotron M1 on best2 (`best2:M1-nonovl-s0.5-d0.1-new30s` in-sample) | 33.16 / 31.08 | **33.09 / 32.27** | `hyps/moss-diarg__nemotron3__best2__loso-M1` |
| Nemotron, all 28 configs + no-op, beam2 anchor | 32.44 / 32.33 | 32.52 / 32.75 | `..._beam2__loso-ALL_noop` |
| Nemotron, threshold {0.3,0.4,0.5} selected jointly (84 configs), beam2 | 32.13 / 32.37 | 32.56 / 32.61 | `hyps/moss-diarg__nemotron3-thr__beam2__loso-ALL` |
| Nemotron **streaming** M3 (`beam2:M3-diar+c0.05`) | 32.13 / 32.36 | **32.13 / 32.36** | same config in all folds; `hyps/moss-diarg__nemotron3_stream__beam2__loso-M3` |
| Nemotron streaming M1 on best2 | 33.47 / 32.74 | 33.40 / 33.94 | streaming activity is worse for label transfer (DER 26.53 / 29.85) |
| Nemotron streaming, all 28 configs + no-op, beam2 | 32.13 / 32.36 | 32.13 / 32.36 | |
| pre-registered chain M3→M1 (2-config family with M3 alone; §6b) | 32.90 / 30.95 | 32.58 / 32.48 | **rule failed, not adopted** |
| **DiariZen best**: M2 on best2 (`M2-dom-all-m0.05`) | 33.48 / 36.38 | **34.02 / 36.54** | ≈ anchor (−0.07 / +0.70 vs anchor in-sample) |
| DiariZen, all configs + no-op, best2 | 33.48 / 36.38 | 34.15 / 36.49 | |
| DiariZen M1 (relabel) best family LOSO | 43.17 / 39.32 | 43.17 / 39.32 | catastrophic |

Greedy-segment rows (secondary; anchor `moss-reattr2__split_A-raw-cos-m0.05` 34.19 / 36.46, LOSO 34.73 / 36.59):
Nemotron M3 on `moss` 32.81 / 32.95 (LOSO identical), Nemotron M1 on `best` LOSO 33.44 / 32.95, DiariZen M2 on `best` LOSO 34.16 / 37.15.

**Bottom line.** DiariZen does not help: its clustering under-counts (3 speakers on 4/6 recordings) and, on the hard session,
produces one garbage cluster plus two mixed ones (DER 56 / 55 % on 20260909-6 vs MOSS 49 / 52 %), so every label-transfer
method (M1, M3, ORACLE-map) is strongly negative, and its only usable output — single-speaker frame masks for M2 — gives no
LOSO gain. Nemotron-3-Diarization (other agent's outputs, same layout) has low confusion (2.4 / 2.6 %) and yields a large,
LOSO-stable gain: **−2.1 / −3.8 pp vs the beam2 best in LOSO** (32.44 / 32.33 vs 34.53 / 36.09). Caveats are below and are
material (three sessions; Nemotron's count was 4 on every recording here, so its count behaviour on 3- or 5-main-speaker
sessions is untested). Adopted candidate: fixed config `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` (§6c).

## 1. Install facts

| item | value |
|---|---|
| DiariZen code | https://github.com/BUTSpeechFIT/DiariZen commit `844f5555b0a9` (2026-08-04), MIT; vendored pyannote-audio 3.1.1 (editable), dscore submodule |
| weights | `BUT-FIT/diarizen-wavlm-large-s80-md-v2` snapshot `027b3e221b9d` (WavLM-Large pruned s80 + 4-layer Conformer, powerset, max 4 spk/chunk, 16 s chunks, step 0.1) + `pyannote/wespeaker-voxceleb-resnet34-LM` embeddings, VBx clustering (AHC 0.6, Fa 0.07, Fb 0.8, LDA 128) |
| **licence** | weights **CC BY-NC 4.0** (non-commercial; trained on a compound set incl. AliMeeting/AISHELL-4 (CC BY-SA) and RAMC/MSDWild/DIHARD-3); code MIT. **Caveat: the eligible-resources list was not available, so eligibility of this model (and of AliMeeting-trained models generally) for the evaluation is unverified.** |
| venv | `envs/diarizen/venv`, uv, CPython 3.10.20; torch 2.7.1+cu128, torchaudio 2.7.1+cu128, numpy 1.26.4, pyannote.audio 3.1.1 (vendored), pyannote.core 5.0.0, pyannote.metrics 3.2.1, lightning 2.6.6, speechbrain 1.1.2, huggingface-hub 2.7.0, scipy 1.15.3, accelerate 1.6.0 (`envs/diarizen/install.sh`). torch 2.7.1 instead of 2.9.1 because torchaudio ≥ 2.9 drops the `load` backends the pyannote fork uses; 2.7.1+cu128 supports Blackwell. |
| fixes needed | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` set inside the worker process (torch ≥ 2.6 `weights_only` default rejects the pyannote/lightning checkpoints); nothing else patched |
| run | one recording per process, batch 8, `set_per_process_memory_fraction` 6 GB, wait while < 8 GB free; peak 2.96 GB; 36–52 s segmentation + 43–62 s embeddings per 26-min recording |
| `num_speakers` | VBx ignores min/max clusters. `diarizen_v2_nmoss`: AHC `maxclust=N_MOSS` init + VBx; VBx pruned to 2–4 clusters on every recording, so the fallback (pyannote AHC centroid, `num_clusters=N`, same embeddings) was used everywhere (`meta/diarizen_v2_nmoss/*.json`) |
| frames | `frames/diarizen_v2*/<rec>.npz`: `t0` 0.0125 s (centre of frame 0), `hop` 0.02 s, `probs` = binarised per-speaker activity after clustering and count-constrained reconstruction (exactly what the RTTM contains; DiariZen's powerset output is hard), plus `agg` (aggregated clustered local-EEND activations before top-`count` binarisation) and `count` |
| **GPU minutes** | DiariZen 10.0 min (6 recordings, both variants share segmentation/embeddings) + ERes2Net-aug masked embeddings 12 runs × ~1.3 min ≈ 16 min (6 diarizer runs × greedy/beam2 segments, peak 1.1–1.6 GB) → **≈ 27 GPU-minutes total**, never above 3 GB, alongside the MOSS queue. CPU: ~5–8 min per grid run (12 runs) |

## 2. DER dev analysis (ORACLE / dev: references used; collar 0.25, overlap scored)

| system | D1 DER | miss | FA | conf | ovl recall | ovl prec | R1 DER | miss | FA | conf | ovl recall | ovl prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOSS greedy | 26.65 | 16.65 | 3.27 | 6.74 | 34.5 | 84.3 | 28.99 | 14.63 | 4.85 | 9.51 | 39.4 | 79.2 |
| MOSS + reattr2 (greedy best) | 24.41 | 16.65 | 3.27 | 4.49 | 34.4 | 84.4 | 28.36 | 14.63 | 4.85 | 8.88 | 38.7 | 79.2 |
| **DiariZen v2** | 29.39 | 13.82 | 4.07 | 11.50 | **43.0** | 84.9 | 31.49 | 16.76 | 4.23 | 10.50 | 31.1 | 84.5 |
| DiariZen v2, N = N_MOSS | 32.45 | 13.82 | 4.07 | 14.56 | 43.0 | 84.8 | 35.78 | 16.76 | 4.23 | 14.79 | 31.1 | 84.4 |
| Nemotron-3 (thr 0.5) | 25.93 | 21.34 | 2.17 | **2.42** | 29.9 | 90.3 | 27.48 | 22.96 | 1.88 | **2.64** | 27.0 | 90.5 |
| Nemotron-3 thr 0.4 | 25.03 | 18.95 | 3.26 | 2.82 | 35.2 | 87.9 | 26.45 | 20.16 | 3.04 | 3.25 | 32.9 | 86.4 |
| Nemotron-3 thr 0.3 | 25.07 | 16.99 | 5.29 | 2.80 | 40.5 | 84.6 | 26.56 | 17.51 | 5.47 | 3.58 | 39.2 | 81.8 |
| Nemotron-3 streaming | 26.53 | 21.73 | 2.22 | 2.58 | 29.1 | 90.2 | 29.85 | 23.57 | 1.88 | 4.40 | 26.1 | 89.8 |

Overlap recall = share of reference-overlapped time where the system has ≥ 2 active speakers. Per recording (DER / #speakers):

| recording | MOSS | DiariZen v2 (#spk) | DiariZen nmoss | Nemotron-3 | ref #spk |
|---|---|---|---|---|---|
| 20260909-1_D1 | 12.38 | 12.85 (3) | 15.95 (4) | 12.57 (4) | 4 |
| 20260909-6_D1 | 49.13 | 56.31 (3) | 63.35 (4) | 40.97 (4) | 4 |
| 20260915-6_D1 | 18.44 | 19.01 (6; 3 ≥ 3 %) | 18.04 (4) | 24.26 (4) | 5 (5th < 1 %) |
| 20260909-1_R1 | 12.78 | 17.20 (3) | 17.81 (4) | 12.36 (4) | 4 |
| 20260909-6_R1 | 51.52 | 54.81 (3) | 61.26 (4) | 44.24 (4) | 4 |
| 20260915-6_R1 | 22.67 | 22.46 (4) | 28.28 (5) | 25.83 (4) | 5 |

DiariZen's *local* EEND is overlap-aware (best overlap recall on D1: 43 %, and 54 % on 20260909-6 vs MOSS 32 %), but its global
clustering is the failure: speaker-count error on 5/6 recordings (3 speakers on four 4-speaker recordings) and confusion 11–28 %.
On 20260909-6_D1 its three clusters have time purities of at most 57 % (spk00 = 43/52/46/39 % of P015..P018 — a mixed cluster;
`ORACLE_ref_speaker_coverage.csv`). Forcing N = N_MOSS makes DER worse everywhere except 20260915-6_D1. This mirrors the
pyannote 3.1 / community-1 results (DER ≈ 35 % on this session): WeSpeaker-ResNet34 clustering cannot separate these voices.

## 3. Methods (all reference-free; grid = 28 configs per anchor: M1 16, M2 8, M3 4)

* **M1 relabel**: Hungarian map diarizer speakers ↔ anchor speakers on co-occurrence time (diarizer activity inside the anchor's segments); a segment takes the mapped label of its dominant diarizer speaker if that speaker's share ≥ s ∈ {0.5, 0.8} and beats the share of the diarizer speaker mapped to the current label by ≥ δ ∈ {0.1, 0.3}; scope ∈ {nonovl (≥ 0.6 s anchor-non-overlapped speech = reattr2 eligibility), all}; new ∈ {none, 30 s}: an unmapped diarizer speaker becomes a new hyp speaker if its winning segments cover ≥ 30 s.
* **M2 mask**: ERes2Net-aug embedding (reattr2's embedder code) of each segment's frames where exactly one diarizer speaker is active (mask dom = the segment's dominant diarizer speaker alone, single = any one speaker; ≥ 0.4 s); centroids = reattr2 centroids of the anchor's labels; moves by cosine margin ∈ {0.05, 0.10}; scope ∈ {ovl (only segments the anchor marks overlapped, i.e. not eligible in reattr2), all}. Caches: `emb/<model>/eres2net_aug_zh/[<seg>__]<rec>.npz`.
* **M3 count**: dissolve anchor speakers with < 1 % of chars (nearest ERes2Net-aug centroid); N_diar = diarizer speakers with ≥ 3 % of its speech time; N_diar > N_anchor → split (diar: the unmapped diarizer speaker's dominant segments with share ≥ 0.5 form the new speaker; emb: ERes2NetV2 2-means of the anchor speaker it co-occurs with most), N_diar < N_anchor → merge the anchor speaker without Hungarian partner into the speaker mapped to the diarizer speaker it co-occurs with most, else nothing; optional `+c0.05` = the adopted reattr2 centroid step afterwards. On the raw-MOSS anchors this *replaces* reattr2's heuristic vestigial split.
* **ORACLE** (headroom): `map` diarizer spk → reference spk → anchor label (both Hungarian on time), all segments with share ≥ 0.5; `map-nonovl` the same restricted to M1's nonovl scope; `select` per segment the right one of {anchor label, M1 candidate}; best-of-grid per recording.
* Activity threshold for Nemotron (posteriors) is a parameter: runs `nemotron3@t0.4`, `@t0.3` and their joint LOSO (`nemotron3-thr`). DiariZen frames are binary, so no threshold.

## 4. Results — beam2 segments (primary)

Anchors: `beam2` = `moss__beam2` (raw), `best2` = `moss-reattr2-beam2__split_A-raw-cos-m0.05`. IS = in-sample best of the family.

| diarizer | anchor | family | n | IS D1 / R1 | **LOSO D1 / R1** |
|---|---|---|---|---|---|
| nemotron3 | beam2 | M1 | 16 | 33.16 / 32.02 | **33.71 / 31.84** |
| nemotron3 | beam2 | M2 | 8 | 36.28 / 36.42 | **36.28 / 36.42** |
| nemotron3 | beam2 | M3 | 4 | 32.44 / 32.33 | **32.44 / 32.33** |
| nemotron3 | beam2 | ALL+noop | 29 | 32.44 / 32.33 | **32.52 / 32.75** |
| nemotron3 | best2 | M1 | 16 | 33.16 / 31.08 | **33.09 / 32.27** |
| nemotron3 | best2 | M2 | 8 | 33.29 / 36.02 | **33.98 / 36.01** |
| nemotron3 | best2 | M3 | 4 | 33.72 / 32.20 | **33.72 / 32.20** |
| nemotron3 | best2 | ALL+noop | 29 | 33.16 / 31.08 | **33.80 / 33.68** |
| nemotron3 thr {0.3,0.4,0.5} | beam2 | M1 / M3 / ALL | 48 / 12 / 84 | 32.96 / 31.79; 32.13 / 32.37; 32.13 / 32.37 | **33.59 / 31.87; 32.44 / 32.37; 32.56 / 32.61** |
| nemotron3 thr {0.3,0.4,0.5} | best2 | M1 / M3 / ALL | 48 / 12 / 84 | 32.57 / 31.46; 33.72 / 32.20; 32.57 / 31.46 | **32.80 / 32.83; 33.72 / 32.20; 33.78 / 33.78** |
| nemotron3_stream | beam2 | M3 / ALL | 4 / 28 | 32.13 / 32.36 | **32.13 / 32.36** |
| nemotron3_stream | best2 | M1 | 16 | 33.47 / 32.74 | **33.40 / 33.94** |
| diarizen_v2 | beam2 | M1 / M2 / M3 | 16 / 8 / 4 | 43.56 / 39.50; 36.38 / 36.55; 38.37 / 36.26 | **44.48 / 40.89; 36.76 / 36.95; 38.37 / 36.26** |
| diarizen_v2 | best2 | M1 / M2 / M3 | 16 / 8 / 4 | 43.17 / 39.32; 33.48 / 36.38; 42.63 / 36.06 | **43.17 / 39.32; 34.02 / 36.54; 42.63 / 36.06** |
| diarizen_v2 | best2 | ALL+noop | 29 | 33.48 / 36.38 | **34.15 / 36.49** |
| diarizen_v2_nmoss | beam2 | M3 | 4 | 35.72 / 35.79 | **35.91 / 35.79** |
| diarizen_v2_nmoss | best2 | M2 / M3 / ALL+noop | 8 / 4 / 29 | 33.39 / 36.53; 33.72 / 35.66; 33.72 / 35.66 | **34.03 / 36.50; 34.09 / 35.79; 34.16 / 36.26** |
| diarizen v2 + nmoss jointly | best2 | ALL+noop | 57 | 33.72 / 35.66 | **34.16 / 36.26** |

Per recording (in-sample cpCER %; moves relative to the anchor's labels, split into anchor-non-overlapped / anchor-overlapped segments; ORACLE move accuracy = share of moves on clean-labelled segments that land on the right speaker):

| diarizer | anchor | config | 1_D1 | 6_D1 | 15_D1 | 1_R1 | 6_R1 | 15_R1 | D1 | R1 | moves (nonovl / ovl) | ORACLE acc % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | beam2 | (anchor) | 31.30 | 64.12 | 19.92 | 32.64 | 59.09 | 20.95 | 38.44 | 37.56 | — | — |
| — | best2 | (anchor) | 29.40 | 52.95 | 19.92 | 32.76 | 53.82 | 20.95 | 34.09 | 35.84 | — | — |
| nemotron3 | beam2 | M3-diar | 31.30 | 53.30 | 19.92 | 29.03 | 59.09 | 14.92 | 34.84 | 34.34 | 103 / 61 | 81.8 |
| nemotron3 | beam2 | **M3-diar+c0.05** | 29.40 | **48.00** | 19.92 | **28.24** | 53.82 | **14.92** | **32.44** | **32.33** | 314 / 61 | 78.3 |
| nemotron3 | beam2 | M1-nonovl-s0.5-d0.1-new30s | 29.80 | 51.27 | 19.96 | 29.00 | 50.54 | 15.02 | 33.68 | 31.52 | 379 / 0 | 82.2 |
| nemotron3 | best2 | M1-nonovl-s0.5-d0.1-new30s | 29.78 | 49.75 | 19.96 | 29.00 | **49.23** | 15.02 | 33.16 | 31.08 | 317 / 0 | 70.0 |
| nemotron3 | best2 | M1-all-s0.5-d0.3-new30s | 29.41 | 49.16 | 20.22 | 29.50 | 49.86 | 15.47 | 32.93 | 31.61 | 295 / 443 | 71.0 |
| nemotron3 | best2 | M2-dom-ovl-m0.1 | 29.27 | 52.73 | 20.15 | 33.02 | 53.86 | 21.03 | 34.05 | 35.97 | 0 / 70 | 81.3 |
| nemotron3 | best2 | M3-diar+c0.05 | 29.40 | 51.86 | 19.92 | 28.24 | 53.45 | 14.92 | 33.72 | 32.20 | 62 / 6 | 93.8 |
| nemotron3 | best2 | ORACLE-map-nonovl | 29.84 | 49.76 | 19.96 | 29.00 | 49.49 | 15.02 | 33.19 | 31.17 | 326 / 0 | 70.0 |
| nemotron3 | best2 | ORACLE-select | 29.40 | 50.21 | 19.92 | 32.77 | 52.83 | 20.96 | 33.18 | 35.52 | 40 / 62 | 89.2 |
| nemotron3 | beam2 | ORACLE-map-nonovl | 29.85 | 51.08 | 19.96 | 28.95 | 50.80 | 15.02 | 33.63 | 31.59 | 391 / 0 | 82.2 |
| diarizen_v2 | best2 | M1-nonovl-s0.5-d0.1-new30s | 33.54 | 81.33 | 20.03 | 33.21 | 73.43 | 16.90 | 44.97 | 41.18 | 608 / 0 | 17.2 |
| diarizen_v2 | best2 | M2-dom-ovl-m0.1 | 29.45 | 52.55 | 20.15 | 33.22 | 53.94 | 22.02 | 34.05 | 36.39 | 0 / 140 | 85.0 |
| diarizen_v2 | best2 | M2-dom-all-m0.05 | 29.37 | 50.93 | 20.13 | 33.28 | 53.48 | 22.39 | 33.48 | 36.38 | 57 / 181 | 71.4 |
| diarizen_v2 | best2 | M3-diar+c0.05 | 33.37 | 72.06 | 22.47 | 32.59 | 58.38 | 17.22 | 42.63 | 36.06 | 304 / 203 | 34.4 |
| diarizen_v2 | best2 | ORACLE-map-nonovl | 33.59 | 81.64 | 20.30 | 33.21 | 74.78 | 15.38 | 45.18 | 41.12 | 632 / 0 | 17.2 |
| diarizen_v2 | best2 | ORACLE-select | 29.43 | 52.50 | 19.93 | 32.77 | 53.52 | 20.97 | 33.95 | 35.75 | 13 / 56 | 98.6 |

Full metrics of the LOSO composites (mean over sessions; sub / ins / del rates are % of reference chars; DER of the hyp segments):

| system | D1 cpCER | sub | ins | del | DER | R1 cpCER | sub | ins | del | DER | #spk / ref per rec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `moss__beam2` | 38.44 | 15.58 | 8.18 | 14.68 | 26.26 | 37.56 | 17.25 | 6.93 | 13.38 | 29.22 | 4/4 4/4 4/5 · 4/4 4/4 5/5 |
| best2 (anchor) | 34.09 | 15.36 | 6.11 | 12.61 | 24.34 | 35.84 | 17.25 | 6.07 | 12.52 | 28.08 | same |
| `moss-diarg__nemotron3__beam2__loso-M3` | **32.44** | 14.80 | 5.57 | 12.07 | 23.23 | **32.33** | 16.07 | 4.91 | 11.35 | 25.62 | 4/4 4/4 4/5 · 4/4 4/4 4/5 |
| `moss-diarg__nemotron3__best2__loso-M1` | 33.09 | 14.52 | 6.04 | 12.54 | 23.68 | 32.27 | 12.95 | 6.44 | 12.88 | 24.69 | 4/4 4/4 4/5 · 3/4 4/4 5/5 |
| `moss-diarg__nemotron3-thr__beam2__loso-ALL` | 32.56 | 14.87 | 5.60 | 12.10 | 23.28 | 32.61 | 16.20 | 4.98 | 11.43 | 25.75 | |

Per-recording metrics for every written system (cpCER, S/I/D, DER, speaker count error): `tables_methods.md`, `runs/*/full_scores.csv`.

## 5. Results — greedy segments (secondary; anchors `moss` = MOSS greedy, `best` = `moss-reattr2__split_A-raw-cos-m0.05`)

| diarizer | anchor | family | n | IS D1 / R1 | **LOSO D1 / R1** |
|---|---|---|---|---|---|
| nemotron3 | moss | M1 / M2 / M3 / ALL+noop | 16 / 8 / 4 / 29 | 34.01 / 31.69; 36.71 / 36.94; 32.81 / 32.95; 34.01 / 31.69 | **34.01 / 31.69; 36.71 / 36.94; 32.81 / 32.95; 33.01 / 33.17** |
| nemotron3 | best | M1 / M2 / M3 / ALL+noop | 16 / 8 / 4 / 29 | 33.64 / 31.37; 33.24 / 36.92; 33.44 / 32.77; 33.64 / 31.37 | **33.44 / 32.95; 34.24 / 36.75; 33.44 / 32.77; 33.60 / 34.41** |
| nemotron3 thr {0.3,0.4,0.5} | moss | M1 / M3 / ALL | 48 / 12 / 84 | 33.46 / 32.06; 32.58 / 32.95; 33.46 / 32.06 | **33.99 / 31.82; 32.81 / 32.95; 33.00 / 33.36** |
| nemotron3 thr {0.3,0.4,0.5} | best | M1 / M3 / ALL | 48 / 12 / 84 | 32.83 / 31.99; 33.44 / 32.77; 32.83 / 31.99 | **33.67 / 32.88; 33.44 / 32.77; 33.51 / 34.36** |
| diarizen_v2 | moss | M1 / M2 / M3 | 16 / 8 / 4 | 43.63 / 38.80; 36.87 / 37.07; 38.79 / 37.08 | **44.93 / 40.74; 36.92 / 37.35; 38.79 / 37.08** |
| diarizen_v2 | best | M2 / ALL+noop | 8 / 29 | 33.28 / 37.19; 33.28 / 37.19 | **34.16 / 37.15; 34.25 / 37.10** |
| diarizen_v2_nmoss | moss | M3 | 4 | 36.11 / 36.39 | **36.43 / 36.39** |
| diarizen_v2_nmoss | best | M2 / M3 | 8 / 4 | 33.47 / 37.14; 33.44 / 36.21 | **34.18 / 37.17; 34.19 / 36.39** |

ORACLE (greedy): DiariZen v2 `map` 49.0 / 45.0, `map-nonovl` 45.6 / 40.5, `select` on best 34.11 / 36.42; Nemotron `map-nonovl` on best 33.71 / 31.42, `select` 33.59 / 36.15.

## 6. Interpretation

**Does overlap-aware diarization recover the smeared speaker in 20260909-6_D1?** DiariZen: no. It finds 3 clusters, none
dominated by P015 (its best P015 cover is a mixed cluster); every DiariZen-label transfer makes the session worse
(M1 81 %, M3 72 % cpCER vs 52.95). Nemotron: partially. It has a dedicated P015 channel (spk0, 170 s, 75 % of its time is
P015, but only ~35 % of P015's time). Nemotron's 4 speakers vs MOSS's 3 non-vestigial ones trigger an M3 split that takes
that channel's dominant segments as the new speaker; after the centroid step the four output speakers each have a
distinct dominant reference speaker for the first time (new S01: 727 chars, 80 % P015 by time; previously the reattr2 split
produced a P016-dominated half and P015 stayed spread over S02/S03/S04). 20260909-6_D1: 64.12 (beam2) → 52.95 (best2) →
**48.00** (M3-diar+c0.05). P015 is still only partly collected (727 of 1228 reference chars at best, time share 32 %).

**Where do the moves happen?** The gains are almost entirely on segments the anchor marks non-overlapped, and on three
speaker-count decisions: (i) split on 20260909-6_D1 (above), (ii) split on 20260909-1_R1 (MOSS's vestigial S04 is the real
small speaker P012; Nemotron says 4, so instead of dissolving it the M3 split makes a proper 4th speaker: 32.64 → 28.24),
(iii) merge of MOSS's over-split 5th speaker on 20260915-6_R1 (20.95 → 14.92 — the known over-split every embedding-based
rule failed to fix). M1 adds a label-transfer gain where Nemotron's confusion is lowest relative to MOSS: 20260909-6_R1
53.82 → 49.23 (`best2`, nonovl scope, ORACLE move accuracy 70 %), which M3 cannot obtain (counts already agree there).
Moves on anchor-overlapped segments do not pay: M2 with diarizer-clean masks moves overlapped segments with high ORACLE
accuracy (81–93 % on clean-labelled ones) yet cpCER is flat or worse (34.05 / 35.97 vs 34.09 / 35.84) — a mixed segment
carries the other speaker's words, so relabelling the whole segment cannot fix it; the same holds for M1 scope=all
(443 overlapped moves, no gain over nonovl). The 82 % of error in overlapped speech is not reachable by re-labelling whole
MOSS segments; it would need splitting segment text at speaker changes.

**Regret vs ORACLE.** For M1 the reference-free Hungarian mapping is essentially as good as the reference mapping:
`ORACLE-map-nonovl` 33.19 / 31.17 vs M1-nonovl in-sample 33.16 / 31.08 on best2 (greedy: 33.71 / 31.42 vs 33.64 / 31.37), i.e.
the remaining M1 errors are Nemotron's activity errors, not mapping errors. `ORACLE-select` (per-segment perfect choice
between anchor label and M1 candidate, no new speakers) is only 33.18 / 35.52 because it cannot add the missing speaker;
the speaker-count decisions are worth more than per-segment selection. Best-of-grid per recording: `runs/*/ORACLE_best_of_grid.csv`.
LOSO regret vs in-sample: M3 0 (one config wins every fold); M1 +0.0 to +1.2 pp; "ALL" families lose 0.1–2.6 pp (fold-wise
switching between M1 and M3 picks a family that loses on the held-out session; with three sessions, family choice is noisy).
The activity threshold does not matter: LOSO over {0.3, 0.4, 0.5} is within ±0.3 pp of thr 0.5 alone; the streaming model is as
good for M3 (32.13 / 32.36) and worse for M1.

**Caveats (material).**
1. Nemotron's count was 4 on every recording here (it is configured for up to 8 speakers, `head_config.num_speakers = 8`,
   and chose 4 active channels on all 12 offline + streaming runs), matching the 4 speakers with ≥ 1 % of chars in every
   session (the 5th in 20260915-6 has < 1 %). Its count behaviour on 3- or 5-main-speaker sessions is therefore untested;
   on this data M3's decision coincides with what a constant "4 speakers" prior would do, so the M3 gain is a count gain
   whose generalisation rests on Nemotron counting correctly elsewhere. M1 and the choice of *which* segments form the new
   speaker use Nemotron's activity. Note the merge on 20260915-6_R1 removes the real < 1 % 5th speaker (count error 0 → −1)
   while lowering cpCER 20.95 → 14.92.
2. Three sessions; the 20260909-1_R1 and 20260915-6_R1 gains are one decision each (≈ 4.4 and 6.0 pp on one recording).
3. The grid (s, δ, x = 30 s, 3 % share) was designed before any diarizer result; M1's best values are on the grid edge
   (s 0.5, δ 0.1); no extension was run to avoid post-hoc tuning.
4. Eligible-resources list unavailable (DiariZen CC BY-NC weights; Nemotron licence per the other agent's notes).
6. Nemotron streaming gives the same M3 result as offline in LOSO (32.13 / 32.36 vs 32.44 / 32.33; it differs only through
   the new-speaker segment sets: 20260909-6_D1 47.08 vs 48.00, 20260909-1_R1 28.35 vs 28.24) but is worse for M1 (LOSO 33.40 / 33.94 on best2).
5. Hyps from re-attribution can put a segment on a speaker already talking (same caveat as R3-C); cpCER is unaffected.

**What could not run / was skipped.** Nothing failed. DiariZen `num_speakers` is not supported by VBx (fallback documented
above). Kalda (no checkpoint) was not my task. Embedding moves for M2 were done only with ERes2Net-aug.

## 6b. Pre-registered follow-up (written before running): M3 → M1 chain

Configs (beam2 segments, `beam2` anchor, nemotron3 thr 0.5 only, no grid extension): `M3-diar+c0.05` followed by
`M1-nonovl-s0.5-d0.1-new30s` (`chain:M3>M1`), and as control `M1-nonovl-s0.5-d0.1-new30s` followed by `M3-diar+c0.05`
(`chain:M1>M3`). Hypothesis: M1 adds the 20260909-6_R1 gain (53.82 → ~49) where M3 makes no count decision.
LOSO family = {M3 alone, M3>M1} (2 configs, shared across D1/R1, held-out session = both devices); the control is reported
in-sample and as its own 2-config family {M3, M1>M3}. **Adoption rule: adopt M3>M1 over M3 alone only if its LOSO is
≤ 32.44 / 32.33 on both tracks and no recording is worse than M3 alone by > 0.5 pp.**

**Result (beam2 segments, `beam2` anchor, nemotron3 thr 0.5; `runs/nemotron3__moss__beam2/chain/`):**

| config | 1_D1 | 6_D1 | 15_D1 | 1_R1 | 6_R1 | 15_R1 | D1 | R1 | moves |
|---|---|---|---|---|---|---|---|---|---|
| M3-diar+c0.05 | 29.40 | 48.00 | 19.92 | 28.24 | 53.82 | 14.92 | 32.44 | 32.33 | 375 |
| M3>M1 | 29.78 | 48.94 | 19.96 | 28.71 | 49.23 | 14.92 | 32.90 | 30.95 | 488 |
| M1>M3 (control) | 29.39 | 49.33 | 19.92 | 28.34 | 45.81 | 15.17 | 32.88 | 29.77 | 461 |

| LOSO family (2 configs) | LOSO D1 / R1 | selected per held-out session |
|---|---|---|
| {M3, M3>M1} | 32.58 / 32.48 | S1: M3>M1, S6: M3, S15: M3>M1 |
| {M3, M1>M3} (control) | 32.44 / 32.44 | S1: M1>M3, S6: M3, S15: M1>M3 |

**Decision: M3>M1 is not adopted.** LOSO 32.58 / 32.48 is above 32.44 / 32.33 on both tracks, and 20260909-6_D1 is worse by
0.94 pp (20260909-1_R1 +0.47, 20260909-1_D1 +0.38). The hypothesis holds in-sample on 20260909-6_R1 (53.82 → 49.23) but the
LOSO selection is decided by the other sessions: training on S1+S15 picks M3 alone, so the S6 gain is never realised on the
held-out fold, while the folds holding out S1 or S15 pick M3>M1 and lose there. The control M1>M3 is interesting in-sample
(R1 29.77; 20260909-6_R1 45.81) but also fails the same rule (LOSO R1 32.44 > 32.33) and was registered only as a control.

### 6c. Adopted candidate, fixed config: `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05`
(Speaker labels identical to `moss-diarg__nemotron3__beam2__M3-diar_c0.05` and to the LOSO composite `..._loso-M3`.)
Scored with `scripts/score_systems.py --out results/phase2/diar_guided/check_M3 ...` (sub / ins / del in % of reference chars;
speaker-count error = hyp − ref):

| track | session | cpCER | sub | ins | del | DER | #spk hyp / ref (err) | best2 anchor cpCER | best2 DER | best2 #spk (err) |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 20260909-1 | 29.40 | 15.73 | 5.05 | 8.62 | 10.56 | 4 / 4 (0) | 29.40 | 10.56 | 4 (0) |
| D1 | 20260909-6 | **48.00** | 20.65 | 9.71 | 17.65 | 40.80 | 4 / 4 (0) | 52.95 | 44.13 | 4 (0) |
| D1 | 20260915-6 | 19.92 | 8.03 | 1.95 | 9.94 | 18.32 | 4 / 5 (−1) | 19.92 | 18.32 | 4 (−1) |
| D1 | MEAN | **32.44** | 14.80 | 5.57 | 12.07 | 23.23 | (−0.33) | 34.09 | 24.34 | (−0.33) |
| R1 | 20260909-1 | **28.24** | 14.79 | 4.67 | 8.78 | 10.32 | 4 / 4 (0) | 32.76 | 13.71 | 4 (0) |
| R1 | 20260909-6 | 53.82 | 28.23 | 7.95 | 17.64 | 47.88 | 4 / 4 (0) | 53.82 | 47.88 | 4 (0) |
| R1 | 20260915-6 | **14.92** | 5.18 | 2.09 | 7.64 | 18.66 | 4 / 5 (−1) | 20.95 | 22.64 | 5 (0) |
| R1 | MEAN | **32.33** | 16.07 | 4.91 | 11.35 | 25.62 | (−0.33) | 35.84 | 28.08 | (0) |

LOSO of this config = in-sample (it is chosen in every fold of the M3 family): 32.44 / 32.33 vs the anchor's LOSO 34.53 / 36.09.
Reproduce: `docs/diarizen_diar_guided.md` §5.

## 7. Output layout

* `rttm/diarizen_v2{,_nmoss}/<rec>.rttm`, `frames/diarizen_v2{,_nmoss}/<rec>.npz`, `meta/diarizen_v2{,_nmoss}/<rec>.json` (DiariZen; shared layout with `rttm|frames/nemotron3*` from the other agent).
* `der.csv`, `ORACLE_ref_speaker_coverage.csv` (dev / ORACLE).
* `emb/<model>/eres2net_aug_zh/` M2 caches (`<rec>.npz` greedy segments, `moss__beam2__<rec>.npz` beam2 segments).
* `runs/<model>` (greedy) and `runs/<model>__moss__beam2` (beam2); `runs/nemotron3-thr*`, `runs/diarizen-both*` = joint LOSO over runs.
* hyps: `hyps/moss-diarg__<model>__<anchor>__<config|loso-family>/` (model `-t0.4` = threshold variant; anchors moss / best / beam2 / best2), 16 LOSO composites + 11 fixed systems (in-sample best per family, pre-declared representatives, 3 ORACLE rows) per run.
