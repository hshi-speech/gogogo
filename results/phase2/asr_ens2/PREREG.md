# R7 pre-registration (written 2026-12-12 before any R7 scoring; Step-Audio-2-mini inference running, no output inspected beyond an 8-segment smoke test)

Adopted best (the comparison point): `hyps/moss-asrens__cleanrover__rover3w1.5-L1` — D1 32.19 / R1 32.13 in-sample,
family LOSO 32.22 / 32.22; per recording D1 29.12 / 47.76 / 19.68, R1 27.94 / 53.41 / 15.03.
Text anchor for all voting: `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` (labels, times unchanged; only text).

**Adoption rule (every family):** a config replaces the adopted best only if its family-LOSO cpCER (shared parameters
across D1/R1; held-out session = both devices; selection on the other two sessions by mean D1+R1 cpCER over their 4
recordings, ties → grid order) is ≤ 32.22 on D1 **and** ≤ 32.22 on R1, **and** no recording of the LOSO composite is
worse than the adopted best's in-sample per-recording cpCER by > 0.3 pp. The adopted config is not a member of any
family. Families are fixed here; no config is added after seeing results.

## Voters
MOSS = anchor text (beam2). FR = FireRedASR2-AED (cached R6-B), QW = Qwen3-ASR-1.7B (cached R6-B), SV = SenseVoice-Small
(cached R6-B), SA = **Step-Audio-2-mini** (new; chat interface with the official ASR instruction
"请记录下你所听到的语音内容。", greedy, bf16; leading language/dialect tag such as `<中文>` stripped). All on exactly the
R6-B crops: anchor segments overlapping no other anchor segment, ≥ 1 s, ± 0.2 s pad (584 segments).
Not run: **FireRedASR2-LLM** (HF `FireRedTeam/FireRedASR2-LLM`, Apache-2.0, but 18.9 GB of weights incl. Qwen2-7B-Instruct
> the 10 GB cap); **Kimi-Audio-7B-Instruct** (MIT/Apache, but the LLM alone is 19.5 GB bf16 + Whisper-large-v3 encoder +
GLM-4-voice tokenizer > the 20 GB GPU cap; modeling code expects flash-attn). So "new model A" = SA and there is no
model B; where the brief's family needs a 4th non-MOSS voter, SV is used.

Voting = `asr_ens.vote` (char ROVER on the MOSS backbone, Levenshtein star alignment, weighted plurality per slot and
gap, ties → MOSS, a non-MOSS winner needs ≥ k_min supporting voters; self-tested equal to `seg_fusion.rover`).
Min segment length L = 1 s throughout.

## R7-A families
- **F1** rover3, MOSS w 1.5 vs two voters including the new model (k_min 1): `F1-fr+sa`, `F1-qw+sa` (2 configs).
- **F2** MOSS w = k − 0.5 vs all other voters (each 1.0), k_min = k (a change needs ≥ k voters on the same alternative
  and net support k above MOSS's own voters): `F2-2of3` {FR,QW,SA} k=2; `F2-3of3` {FR,QW,SA} k=3; `F2-2of4`
  {FR,QW,SA,SV} k=2; `F2-3of4` {FR,QW,SA,SV} k=3 (4 configs).
- **F3** rank weights (fixed rule): voters ranked by pooled speaker-agnostic CER on the clean-segment set (R3-D
  time-window target, ≥ 1 s); rank 1 = best. `lin`: w = n + 1 − rank; `inv`: w = 1 / rank; k_min 1, ties → MOSS.
  Voter sets V4 = {MOSS, FR, QW, SA}, V5 = V4 + SV. Configs `F3-V4-lin`, `F3-V4-inv`, `F3-V5-lin`, `F3-V5-inv` (4).
  The rank uses references: in-sample rows use all three sessions; in the LOSO composite each fold's ranks come
  from its two training sessions only (configs rebuilt per fold), so the held-out session never informs its weights.

## R7-B overlapped extension
Adopted rule `rover3w1.5` {MOSS 1.5, FR, QW} applied to the clean ≥ 1 s segments (as adopted) **plus** anchor segments
that overlap another anchor segment, last ≥ 1 s, and have a single dominant Nemotron-3 speaker: share of the segment's
10 ms frames on which exactly one Nemotron speaker is active (posterior > 0.5, offline frames
`results/phase2/diar_guided/frames/nemotron3/`) ≥ 0.8 (`B-dom80`, the config) or ≥ 0.9 (`B-dom90`, the control). FR
and QW transcribe the new crops (same pad 0.2). The dominant speaker is not required to match the segment's own
speaker (as specified). Family = {B-dom80, B-dom90}; same adoption rule.

## Reported
In-sample and LOSO per family and per recording; changed characters; speaker-agnostic CER of the output; ORACLE change
accuracy (asr_ens.oracle_changes, dev only); per-model speaker-agnostic CER on the clean-segment set per session
(dev). Official scorer (`scripts/score_systems.py`) re-scores the LOSO composites and best configs.
