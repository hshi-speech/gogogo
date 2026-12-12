# R20-B — pre-registration

Written 2026-12-12 before any audio-LLM output, segment CER or fusion score of this experiment was computed
(only a 3-segment smoke test of the worker was attempted; it failed with CUDA OOM before producing any output).

## Anchor and rule
Adopted best `hyps/moss-r18__compose-insample`: D1 31.18 / R1 31.41 in-sample, LOSO 31.21 / 31.44 (CD class CN-n5, S class
CN-n5: FireRed + Qwen3 5-best confusion networks on raw / WeSep-TSE / MossFormer2-sep crops, VibeVoice 1-best (w 1),
MOSS anchor w 3 on S). D1 and R1 are independent tracks, parameters shared; LOSO = hold out one session (both devices),
pick the config with the lowest mean cpCER over the 4 training recordings (`clean_seg_asr.loso_shared`).
**Adoption rule**: family LOSO ≤ 31.21 (D1) and ≤ 31.44 (R1) and no recording worse than the adopted in-sample system by
> 0.3 pp.

## Model and decoding
Qwen2.5-Omni-7B (Apache-2.0), thinker only (text output; talker and vision encoder not loaded), bf16, transformers
4.57.3, torch 2.9.1+cu128, own venv `envs/omni/venv`. Greedy (`do_sample=False`, `repetition_penalty=1.0`),
`max_new_tokens=256`, batch ≤ 4, default Qwen system prompt. GPU: start only when ≥ 20 GB free (poll 60 s, give up after
2 h), process capped at 20 GB (`set_per_process_memory_fraction`), one recording per process.
Qwen3-Omni-30B-A3B AWQ-4bit (local weights, 26 GB on disk) is the secondary candidate, tried only if time and memory
allow; it is not part of the family below.

## Inputs
- Mixture = the R10-A raw crop of each extracted S segment (anchor segment ± 0.3 s from the 16 kHz device wav;
  `ovl_retx.asr_items(key, "raw")`), 1,238 segments.
- Enrolment = the segment's own anchor speaker's Nemotron-single-speaker segments (`ovl_tse.enrol_segments`, longest
  first, ≤ 40 s), concatenated and **truncated to the first 10 s** (prompt length / speed; 10 s is enough for voice
  identity). Reference-free.
- Conditioned prompt (`cond`): [enrolment audio] [mixture audio] 「下面第一段音频是目标说话人的声音样本，第二段是多人同时说话的片段。
  请只转写第二段中目标说话人说的话，逐字输出，不要翻译、不要解释、不要输出其他说话人的话。」
- Unconditioned control (`uncond`): [mixture audio] 「请逐字转写这段音频中说的话，只输出转写文本，不要翻译、不要解释。」

## Output cleaning (fixed, logged per segment in the cache: `raw`, `flags`)
1. A leading `xxx：` prefix of ≤ 24 chars containing 说话人 / 转写 / 音频 / 内容 / 第二段 / 他说 / 她说 / 目标 is removed.
2. If the text contains an explanation / refusal phrase (无法, 抱歉, 没有目标, 听不清, 音频中, 说话人, 第一段, 第二段, …):
   quoted spans 「…」 / “…” are kept as the transcript if present, else the segment **abstains**.
3. Surrounding quotes stripped; any 2–12-char unit repeated ≥ 4 times consecutively is collapsed to one copy (`loop`).
4. Latin letters ≥ CJK characters (translation / English) → abstain; empty after normalisation → abstain.
An abstaining segment casts no vote (as VibeVoice abstentions in R14-A); in CER tables it counts as empty text.

## Step 1 — feasibility (gate)
60 segments of 20260909-6_D1 = extracted S ids at positions ⌊j·290/60⌋, j = 0…59. Segment CER (Levenshtein, pooled
over the 60) vs the own-speaker reference in [start, end] (`ovl_retx.oracle_targets(key, 0)`), for: cond, uncond, MOSS
(anchor text), FireRed raw, Qwen3 raw; plus a 10-segment qualitative dump (first 10 of the 60).
**Gate (continue to step 2) if** CER(cond) ≤ CER(MOSS) + 15 pp **or** CER(cond) ≤ CER(uncond) − 5 pp ("clearly
better"). Both numbers are reported either way.

## Step 2 — full S set, conditioned only. Cache `results/phase2/r20b/asr/qwen25omni/<rec>.json` (R10-A schema `sig` /
`items` (1-best text, "" for abstain) / `meta`, plus `abstain`, `raw`, `flags`).

## Step 3 — dev (ORACLE)
Segment CER per recording / session / device / pooled (all S, abstain = empty; and the non-abstaining subset); error-set
Jaccard (J_same, J_pos, R13-A / R14-A definition) between the LLM and MOSS / the 6 front-end voters / VibeVoice;
precision-by-support as R14-A: top non-MOSS option per slot / gap among the 7 old 1-best voters (6 FE + VV), split by
the number k7 of old voters supporting it and whether the LLM gives it; plus LLM-alone (k7 = 0) edits; precision =
(changed − net) / (2·changed), semi-global vs own-speaker reference in [start − 1, end + 1].

## Step 4 — family (fixed, 3 configs; CD class stays CN-n5, only the S class changes)
- **A-w1**: adopted S fusion (FR/QW 5-best CN ×3 front-ends + VV 1-best w 1, MOSS w 3) + LLM 1-best as an extra voter, weight 1.
- **A-w2**: same, LLM weight 2.
- **C-2ofN (control)**: the adopted S fusion output, then at every slot / gap where the LLM's option differs from MOSS
  and **≥ 2 of the N = 7 old 1-best voters** (6 FE 1-best + VV) give the same option, the LLM's option is taken
  (LLM as a precision-gated proposer instead of a voter).
LLM abstention → no vote / no proposal. In-sample per recording and family LOSO; S/I/D; Δ vs adopted per recording;
verdict by the adoption rule above. Systems `hyps/moss-r20b__S-<cfg>` and `hyps/moss-r20b__loso`.

If the gate fails, steps 2–4 are not run and the verdict is FAIL at gate.
