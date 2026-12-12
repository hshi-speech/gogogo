# R8 pre-registration (written 2026-12-12 before any R8 scoring; FireRedASR2-LLM installed and smoke-tested on 8 segments of 20260909-1_D1 only, no reference looked at; no front-end run done)

Adopted best (comparison point): `hyps/moss-asrens2__ovldom__B-dom80` — D1 31.81 / R1 31.99 in-sample = family LOSO;
per recording D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01 (20260909-1 / 20260909-6 / 20260915-6).
Pipeline: MOSS beam-2 (`hyps/moss__beam2`) → Nemotron-3 offline M3 count-guided split/merge → ERes2Net-aug centroid
moves (m0.05) [= `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05`, the label anchor] → char-ROVER `rover3w1.5`
(MOSS w 1.5, FireRedASR2-AED 1, Qwen3-ASR-1.7B 1, k_min 1, ties → MOSS) on the "clean + ovl80" segment set (anchor
segments ≥ 1 s overlapping no other anchor segment, plus overlapped anchor segments ≥ 1 s on which one Nemotron speaker
is alone on ≥ 80 % of the 10 ms frames; crops ± 0.2 s).

**Adoption rule (every family below):** a config replaces the adopted best only if its family-LOSO cpCER (parameters
shared across D1/R1; held-out session = both devices; selection on the other two sessions by mean D1+R1 cpCER over
their 4 recordings, ties → grid order) is ≤ 31.81 on D1 **and** ≤ 31.99 on R1, **and** no recording of the LOSO
composite is worse than the adopted best's per-recording cpCER by > 0.3 pp. Families are fixed here; no config is added
after seeing results. Scoring: `asr_ens.score_many` (p2score fast cpCER = meeteval cpWER on NFKC chars), LOSO composites
and the best configs re-scored with `scripts/score_systems.py`.

## R8-A — FireRedASR2-LLM as a stronger voter
Model: HF `FireRedTeam/FireRedASR2-LLM` @ 2c5e0f41 (Apache-2.0, 18.87 GB), run with the package already installed in
`envs/fireredasr2/venv` (fireredasr2s 0.0.1 supports `asr_type="llm"`; no new venv). Decoding fixed now = the
model's documented default (README Python API / `examples_infer/asr/inference_asr_llm.sh`): beam 3,
repetition_penalty 3.0, llm_length_penalty 1.0, temperature 1.0, batch 1; weights in bf16 (the package's `use_half`)
because fp32 does not fit the 26 GB cap. Length guard = the package's own cap max_new_tokens = number of adapter
frames (≈ 12.5 tokens / s); segments that hit it are counted and reported; additionally reported (not used for
decisions): segments with > 2 × MOSS chars + 10 (the R7-A loop flag). Special tokens removed; residual `<…>` tags
stripped. Crops: exactly the adopted clean + ovl80 set, pad 0.2 (cache
`results/phase2/clean_seg_asr/beam2/fireredasr2llm-pad0.2{,-ovl80}/`).

Voters: MOSS (anchor text), FR = FireRedASR2-AED (cached), FL = FireRedASR2-LLM (new), QW = Qwen3-ASR-1.7B (cached).
Voting = `asr_ens.vote` via `asr_ens2.fuse` (unchanged). Segment set = clean + ovl80 for every config.
- **F1** (1 config) `F1-fl+qw`: MOSS 1.5, {FL 1, QW 1}, k_min 1.
- **F2** (2 configs) `F2-2of3`: MOSS 1.5, {FR 1, FL 1, QW 1}, k_min 2; `F2-3of3`: MOSS 2.5, {FR, FL, QW each 1}, k_min 3.
- **F3** (1 config) `F3-fl+fr`: MOSS 1.5, {FL 1, FR 1}, k_min 1.
4 configs in total. The adopted config is not a member of any family (as in R7), so a 1-config family's LOSO equals
its in-sample value. Reported: in-sample and LOSO per recording, changed characters, ORACLE change accuracy (vs the
label anchor and vs the adopted best), output speaker-agnostic CER; per-model speaker-agnostic CER on the set per
session (dev; MOSS, FR, QW, FL; clean, ovl80 and both).

## R8-B — front-ends for the auxiliary components only (MOSS keeps the raw audio and its `moss__beam2` decode)
Views: the cached `data/frontend/wpe10/` (nara_wpe taps 10, delay 3, 3 iterations) and `data/frontend/peaknorm/`
(gain to −1 dBFS peak). Each swap replaces one component's input audio with the view, everything else unchanged,
and re-runs only the downstream steps. Each swap is its own 2-config family {raw (= the adopted best), swap}; the
same adoption rule applies (LOSO per fold picks raw or swap on the training sessions).
- **B1a / B1b** Nemotron-3 offline (same code, `mtasr.diar.nemotron_run` with only the audio path swapped) on
  `wpe10` / `peaknorm` audio → frames `results/phase2/diar_guided/frames/nemotron3_<view>/`. Downstream re-run: M3 +
  centroid (labels), the ovl80 dominance set (defined by Nemotron frames, so it follows the view's frames), ROVER
  rover3w1.5 with FR + QW on raw-audio crops (new ovl80 segments that are not in the raw cache are transcribed with
  the same workers; cached texts are reused per segment). Dev: Nemotron DER / speaker count on the view.
- **B2** ERes2Net-aug segment embeddings computed from `wpe10` crops (same code path as `reattr2_anchor.embed_aug`,
  GPU cap 2.5 GB) replace the raw-audio embeddings in the centroid step only (M3's vestigial-speaker dissolve and the
  ROVER are unchanged; the segment sets do not depend on labels).
- **B3a / B3b** FireRedASR2-AED + Qwen3-ASR crops taken from `wpe10` / `peaknorm` audio (same segment set, times,
  pad, workers, batch sizes) replace the raw-audio voter texts in the ROVER; labels unchanged.
5 swap families. Reported per swap: in-sample and family-LOSO cpCER per recording vs the adopted best, verdict.
