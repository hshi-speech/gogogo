## Summary and verdict

**Availability / licence.** Code: github.com/microsoft/NOTSOFAR1-Challenge (MIT licence), cloned (depth 1) to
`envs/notsofar/src`. Pretrained CSS checkpoints are distributed through the public, **non-gated** Hugging Face dataset
`microsoft/NOTSOFAR` (`css-models/notsofar/conformer1.0/{mc,sc}`). The repo's helper insists on an `HF_TOKEN`, but
anonymous `resolve/main` downloads work (HTTP 200). A **single-channel checkpoint exists**:
`css-models/notsofar/conformer1.0/sc/model_iter_0458000.pt` (698 MB, sha256 `036c1701…2f788c9` = LFS oid) +
`config.yaml` (Conformer-large: 18 blocks, 512-dim, 8 heads, 257 STFT bins, 3 output streams, trained on the NOTSOFAR
simulated set v1.5). Licence of the HF dataset (data and the models hosted in it): **CC BY 4.0** (`DATA_LICENSE`,
README "Data License"); there are no separate model terms. The legacy Azure blob (`notsofarsa.blob.core.windows.net/css-models`)
returns 403. Stored in `envs/notsofar/models/sc/`.

**Install.** Own venv `envs/notsofar/venv` (Python 3.11, torch 2.9.1+cu128, numpy/scipy/pandas/soundfile/omegaconf/
librosa/tqdm/matplotlib). The repo pins torch 1.13 + Whisper + NeMo; none of that is needed for CSS. Only code change
needed: the checkpoint pickles config dataclasses, so torch ≥ 2.6 `weights_only=True` loading needs an allow-list
(done in the worker, no unsafe unpickling). Repo code itself unmodified.

**Run cost.** Whole 26-min file at 16 kHz, default `CssCfg` (3 s windows, 1.5 s hop, mask-based permutation stitching,
activity threshold 0.4): **13–20 s per recording, peak 0.27 GiB** GPU (STFT on CPU), one process per recording.

**What the streams look like.** The model has 3 outputs but behaves as a 2-stream separator: stream 1 is fully silent
in 5/6 recordings (20260909-6_D1 uses 0/1/2 with stream 0 mostly idle). Two streams active at once on only 4–10 % of
frames. On single-speaker speech (a) the best stream keeps the speech (corr median 0.92, SI-SDR vs input median 7.6 dB,
the loss is mostly the activity gating and the mask) but in 38 % of segments the other stream carries > −10 dB leakage,
and in 12 % the speech is split. Speaker → stream assignment is not stable: purity 0.52–0.77, a speaker's consecutive
segments change stream 38–54 % of the time (CSS does not track speakers, as in R1-C2).

**Separation of overlapped segments (b)/(c).** On the R10-A set (1,194 segments with both speakers enrolled), the
own-speaker stream is identifiable (chosen-stream margin ≥ 0.1) in 58 % vs 55 % for the raw crop (+3 pp; 122 gained,
88 lost); exactly one matching stream in 52 % (lower than raw); a true separation (own and other speaker each on a
different stream) in only 21 % (4–6 % on session 20260909-6). Median margin unchanged (0.13 vs 0.13; CSS − raw −0.01).
For reference, R10-A WeSep TSE 61 % and MossFormer2 58 % on the same crops. **CSS does not separate these segments
clearly better than raw**; the step-5 criterion was therefore not met, and `stream_choice.jsonl` is written only because
the R11-B extension consumes it.

**R11-B (re-transcription).** S_strong (≥ 2 Nemotron speakers on ≥ 50 % of the segment) holds only 264 segments /
6.8 min (≈ 1,280 own-speaker reference chars, MOSS segment CER 86 %), and the CSS stream falls back to raw for 35–78 % of
them. FireRed / Qwen3 on CSS audio are **worse than on the raw crop** (S_all segment CER 67 / 69 % vs 59 / 58 %; MOSS 46 %),
also on the non-fallback subset (54 / 56 % vs 44 / 44 %; MOSS 35 %). Agreed-substitution precision vs MOSS: CSS 0.40
(S_all) / 0.38 (S_strong) vs raw 0.50 / 0.41 → **gate (≥ 0.55) FAILED, the 6-config family was not run, no
`moss-ovlcss__<rule>` / `__loso` hyps**. The direct replacement arm (reported regardless) is negative throughout:
replacing MOSS by single-speaker ASR on the CSS stream costs +1.0 / +1.0 pp (S_strong, FR; worst recording +1.6) and
+6.5 / +6.4 pp (S_all, FR), with ORACLE own-speaker accuracy of the changes 0.31–0.39 (< 0.5 = more wrong than right).
None passes the adoption rule; the adopted best stays 31.81 / 31.99.

**Verdict.** The NOTSOFAR-1 single-channel CSS model is obtainable (public HF, CC BY 4.0), cheap and easy to run, and
leaves single-speaker speech mostly intact, but on this far-field Chinese gaming chat it does not separate the
anchor's overlapped segments (true two-stream separation in 21 %, speaker identifiability ≈ raw) and its streams make
FireRed / Qwen3 worse than the raw mixture. It is **not usable** here as an extraction source for re-transcription,
neither via agreement gating nor by direct replacement. The only residual use is as one more (weak) view for a
cross-front-end fusion; its per-segment ASR outputs are cached for that (`asr/css/`, `.done` marker).
