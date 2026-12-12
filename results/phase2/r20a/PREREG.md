# R20-A pre-registration — additional independent extraction views on S for the CN fusion

Written 2026-12-12, after installing the candidates and running reference-free smoke tests on 5 crops of 20260909-1_D1,
**before any ASR decode on a new view and before any fusion output, precision or cpCER**. Known beforehand: all ledger
rows to R18, F28, F29, F34, F35, F36; `results/phase2/fe_fusion` (precision rises with the number of independent views).

**Adopted best** `hyps/moss-r18__compose-insample`: D1 31.18 / R1 31.41 in-sample, LOSO **31.21 / 31.44**; per recording
D1 28.48 / 46.48 / 18.57, R1 27.15 / 52.24 / 14.83. **Adoption rule**: family-LOSO ≤ 31.21 (D1) and ≤ 31.44 (R1) and no
recording of the LOSO system worse than the adopted best by > 0.3 pp. Protocol: D1 / R1 independent, never combined at
inference; one parameter set shared by both devices; LOSO = hold out one session (both devices), select on the other 4
recordings by their mean (`clean_seg_asr.loso_shared`, ties → family order as listed). References only in dev rows and the
scorer. No training. No family extension after results are seen.

## Candidates checked (availability, licence)
- WeSep model zoo: the ModelScope dataset `wenet/wesep_pretrained_models` holds one checkpoint only
  (`bsrnn_ecapa_vox1`, already used as `tse`); no TF-GridNet / DPCCN TSE checkpoint is published → none new.
- **TD-SpeakerBeam** 16 kHz, Libri2Mix-clean (HF `wyz/librimix_tse_clean_2mix_training_td_speakerbeam_16k`, ESPnet; no
  licence on the card; `last.ckpt` per its inference.yaml): installs and runs (venv `envs/spkbeam/venv`, espnet 202511),
  but the smoke probe shows it is **enrolment-insensitive** on this data: for 4 crops × 4 enrolments (own / other
  speakers) × {3 s, 40 s} × input gain {1, 10} the output differs from the mixture by −21…−24 dB with < 1 dB spread
  across enrolments, i.e. it returns the mixture whatever the target (the WeSep failure of F28, stronger). A copy of the
  raw view would only dilute the vote (F35) → **dropped before ASR**.
- **USEF-TSE** (github ZBang/USEF-TSE, HF `ZBang/USEF-TSE`), TF-GridNet trained on WHAMR! (noisy + reverberant WSJ0-2mix),
  **8 kHz**, **CC BY-NC 4.0** (research only). Enrolment-sensitive in the same probe (outputs differ by up to 7 dB across
  enrolments) → **view `usef`**.
- **SepFormer WHAMR! 16 kHz** (HF `speechbrain/sepformer-whamr16k`, Apache-2.0), blind 2-stream separator trained on a
  different corpus (WHAMR!) than MossFormer2 → **view `sfwhamr`**.
- Not set up: ConVoiFilter (code only in a Colab notebook), SpEx+ (8 kHz WSJ0-2mix, licence unclear),
  `AlvinLo62/sepformer-whamr16k-tuning-zh` (no licence / provenance), MossFormer2-WHAMR (same architecture as the
  existing sep view).

## Step 1 — extraction (GPU, one recording per process, ≤ 8 GB, wait while < 10 GB free)
Crops, ids and enrolments exactly as `ovl_retx` (1,238 S segments; crop = [start − 0.3, end + 0.3] s; enrolment =
concatenation of `ovl_tse.enrol_segments`, ≤ 40 s, ≥ 1 s; reproduced and asserted). Worker
`mtasr/ensemble/r20a_workers/extract_worker.py` in the view's own venv (`envs/usef_tse/venv`, `envs/sepformer_whamr/venv`,
torch 2.9.1+cu128). `usef`: crop and enrolment resampled to 8 kHz, output back to 16 kHz, least-squares gain vs the crop
(WeSep rule). `sfwhamr`: two streams, the one with the higher ERes2Net-aug cosine to the own enrolment is kept and scaled
by the least-squares gain (ovl_retx rule). Whole crops (≤ 17.6 s), no windowing. Cache `results/phase2/r20a/audio/<view>/<rec>/`.

## Step 2 — ASR
R18 n-best workers on each view: FireRedASR2-AED beam 5 / 5-best (`5:5`, batches 8 / 120 s), Qwen3-ASR-1.7B beam 5 /
5-best (`b5n5`, beam batches 2 / 40 s, greedy decode not run — it caused the 12.4 GB peak). Cache
`results/phase2/r20a/asr/<view>/<model>/<rec>.json` (R18 schema).

## Step 3 — fusion family (fixed, 5 configs; class S only, CD fixed at the adopted CN-n5)
Machinery = R18 F-CN: each FR / QW voter's merged 5-best list aligned to the MOSS base, hypothesis j votes with its
posterior π_j; VibeVoice 1-best weight 1; weighted plurality, ties → MOSS, sub + ins + del.

| config | S voters | MOSS anchor |
|---|---|---|
| `ADO` | adopted: FR, QW × {raw, tse, sep} (CN 5-best) + VV | 3 |
| `+usef` | ADO + FR_usef, QW_usef (CN 5-best) | 3 |
| `+sfwhamr` | ADO + FR_sfwhamr, QW_sfwhamr | 3 |
| `+ALL-w3` | ADO + both new views | 3 |
| `+ALL-w4` | ADO + both new views | 4 |

Reproduction check before scoring: `ADO` must equal `moss-r18__compose-insample` on every segment.
**Family LOSO** over the 5 configs (`hyps/moss-r20a__family-loso`); verdict under the rule above. In-sample results per
config and recording reported, labelled in-sample.

## Dev / ORACLE (no decision use)
- Segment CER vs the own-speaker reference in [start, end] (plain Levenshtein) for every voter: top-1 of the 5-best list,
  5-best oracle, share of segments whose text equals the same model's raw-crop text; existing voters also with their
  adopted 1-best (MOSS 45.9; existing views 57–61).
- Leakage: ERes2Net-aug cos(own enrolment) − cos(other speaker's enrolment) of the extracted audio, per view and recording,
  next to raw / tse / sep.
- Independence: Jaccard of error sets (R13-A / R14-A definition) between all voters and MOSS.
- Precision of the S changes vs MOSS (plain Levenshtein, F34) per config: by edit type, by support bin, by the support the
  new views give to the winning option, per recording; S / I / D rates of every system.
- GPU minutes.
