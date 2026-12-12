# Audit checks A / B / C — pre-registration (written before any scoring)

Date 2026-12-12. Code `mtasr/ensemble/audit_checks.py`; logs `logs/phase2/audit*.log`; results `results/phase2/audit/results.md` (+ csv).
General rules: no training; decision code is reference-free and per recording (D1 and R1 never combined); references
are read only by the scorer (`p2score`, `mtasr.evaluate`) and by rows/columns labelled dev / ORACLE. Adopted systems
(`hyps/moss-fefuse__v6-F2-w3`, round-7 `hyps/moss-asrens2__ovldom__B-dom80`, round-4
`hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05`) are not modified; nothing is adopted by this audit.

## A. M3 small-speaker threshold sensitivity (CPU)
- Stage 3 of the adopted pipeline = `diar_guided.m3(key, "nemotron3", labels, mode="diar", post="c", min_share=thr)`
  on segments `moss__beam2` (anchor tag beam2 = `moss__beam2`), i.e. config `M3-diar+c0.05`. The module default
  `min_share=0.03` is not edited; the wrapper passes `min_share` explicitly.
- Grid thr ∈ {0.01, 0.015, 0.02, 0.03 (current), 0.05}. Sanity check: thr 0.03 must reproduce
  `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` exactly (labels per segment).
- Report per recording: Nemotron speakers with speech share (kept / dropped at each thr), M3 action, final speaker
  count, cpCER of the stage-3 output vs adopted (32.44 / 32.33 means), number of segments whose label differs from
  the thr-0.03 output. Dev/ORACLE: each reference speaker's share of reference characters and of reference speech
  time; each Nemotron speaker's dominant reference speaker (largest frame overlap) and purity.
- Decision statement (no change made): if dev outputs are identical for all thr ≤ 0.03, recommend the lowest
  identical value as the safer default for unseen data; if 0.05 differs, report the direction.
- Not a selection family; there is no LOSO (thr is a sensitivity probe). If outputs differ, per-thr in-sample rows only.

## B. Context biasing for the voters (GPU ≤ 8 GB)
- Interface check: Qwen3-ASR `Qwen3ASRModel.transcribe(..., context=str|list)` (context = system message);
  FireRedASR2-AED config/API inspected for any hotword option.
- Term list (reference-free, per recording, frozen rule): text = concatenation of the recording's `hyps/moss__beam2`
  segment texts (MOSS first pass only), NFKC; `jieba.lcut` (jieba 0.42.1, default dict, HMM on); candidate tokens are
  2–4 characters, all CJK; common-word list = the 20,000 highest-frequency entries of jieba's built-in `dict.txt`;
  drop candidates in the common list; keep tokens with count ≥ 2; rank by count desc (ties: first occurrence); top 30.
  Context string = terms joined by "，" (no instruction text). Same list for all segments of the recording.
- Qwen3-ASR-1.7B (same worker, bf16, language Chinese, batch 16 / 240 s, pad 0.2) re-run with that context on the
  adopted clean set (anchor's non-overlapped ≥ 1 s segments) and the ovl80 set (overlapped, ≥ 1 s, one Nemotron
  speaker ≥ 80 %), one recording per process; outputs `results/phase2/clean_seg_asr/beam2/qwen3asr-pad0.2-ctx[-ovl80]/`.
- Dev: speaker-agnostic CER on the clean set (asr_ens2.seg_errors definition, pooled over 6 recordings) for Qwen3
  with / without context (no-context reference value 29.9 pooled), also per session and on ovl80.
  ORACLE agreement precision O_acc = (chars_changed − net_window_err) / (2·chars_changed) of rover3w1.5-L1 with
  (FR, QW+ctx) on the clean set, vs 0.56 for (FR, QW).
- Family (2 configs, LOSO with parameters shared across D1/R1, both devices of held-out session; selection by
  `clean_seg_asr.loso_shared`): C1 = rover3w1.5-L1 (MOSS w1.5, FR 1, QW+ctx 1) on the clean set only;
  C2 = the same on clean + dom80 (= round-7 rule with QW+ctx). Evaluated in-sample and LOSO on stage-4 outputs vs
  the round-7 system 31.81 / 31.99.
- Adoption rule (reported only, not acted on): LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1), and no recording worse than the
  round-7 system by > 0.3 pp.
- If no context interface exists, B stops after the interface check.

## C. MOSS prompt check (GPU ≈ 10 GB, only with ≥ 12 GB free; one recording)
- Interface: `envs/moss/src` README "Custom Prompt and Hotwords": append "热词提示：w1, w2, ..." to the default prompt
  (`mtasr/e2e/moss_transcribe.py --hotwords`).
- Shortest dev recording = 20260909-6_R1 (1547.1 s). Decode once: `--num-beams 2 --max-new-tokens 40000`, bf16,
  hotwords = B's term list for that recording joined by ", " (fallback "游戏语音聊天" if B has no list).
  `--confidence` is not used (post-hoc scoring pass, does not change the decoded text).
- Report (dev): speaker-agnostic CER and cpCER vs `hyps/moss__beam2` for that recording; hyp speaker counts; label
  agreement = share of new-decode segment time whose label, mapped onto the beam2 labels by Hungarian on time
  overlap, equals the beam2 label at that time; and whether the cpCER reference→hyp assignments correspond under
  that mapping. Feasibility probe only; no adoption.
