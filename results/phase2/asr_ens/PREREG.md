# R6 ASR-level ensembling on the adopted best — PRE-REGISTRATION (written 2026-12-12 before any R6 run)

Anchor: `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` — cpCER D1 32.44 / R1 32.33 (LOSO identical);
per recording D1 29.40 / 48.00 / 19.92, R1 28.24 / 53.82 / 14.92.

**Adoption rule (every experiment, every family):** adopt only if the LOSO cpCER (shared parameters across D1/R1,
held-out session = both devices, selection on the other two sessions by mean D1+R1 cpCER over their 4 recordings,
ties → grid order) is ≤ 32.44 on D1 **and** ≤ 32.33 on R1, **and** no recording of the LOSO composite is worse than
the anchor's by > 0.3 pp. The anchor itself is NOT a member of any family (no "do nothing" option).

## R6-B clean-segment ROVER (anchor segments = beam2 segments)
Segment set: anchor segments that overlap no other anchor segment (any speaker) and last ≥ 1.0 s; crop = segment
± 0.2 s of the 16 kHz mixture (R3-D rules). Candidates: FireRedASR2-AED (beam 3, fp32), Qwen3-ASR-1.7B (bf16, zh),
SenseVoice-Small (the R1-B1 funasr runner, main venv). Family (12 configs) = rule × L, L ∈ {1, 2, 3, 5} s:
- `rover3w1.5` char-ROVER {MOSS w=1.5, FireRed 1, Qwen 1}: a MOSS char changes only where FireRed and Qwen both agree
  against it (= the "agree" rule of the brief at char level);
- `rover4w2` char-ROVER {MOSS w=2, FireRed, Qwen, SenseVoice}: a change needs all three others to agree;
- `segagree` R3-D segment rule: replace the MOSS segment text by FireRed's when sim(FireRed, Qwen) ≥ 0.8 and both
  have sim < 0.6 to MOSS.

## R6-C Nemotron-anchored per-speaker char-ROVER across MOSS decodes
Decodes: greedy `moss_transcribe_diarize`, `moss__beam2` (= anchor text), `moss__sampleT0.7_s0..s5`,
`moss__fe-{wpe10,wpe20,wpe10_blk30,lufs23,peaknorm}` (13). Every decode's speakers (and the anchor's) are Hungarian-
mapped onto the Nemotron-3 speakers of the recording (diar_guided `Diar.seg_matrix` → `cooc` → `hungarian`, activity
threshold 0.5). Candidate text of decode d for anchor segment i (Nemotron speaker n_i): d's segments mapped to n_i that
overlap i by ≥ 50 % of their own duration (full text) or by ≥ 50 % of i's duration (text clipped to i's span by
uniform char spreading), concatenated in time order; no candidate → d abstains. Alignment: Levenshtein star alignment
to the anchor chars (the seg_fusion / fusion.RoverChar scheme: anchor chars = slots, gaps take insertions).
Grid (36 configs) = pool × weights × rule × ops:
- pool: P1 = {beam2(anchor), greedy} + 6 seeds (8 voters); P2 = {beam2, greedy} + 5 views (7); P3 = all 13;
- weights: `w` anchor 2.0, greedy 1.5, seeds/views 1.0; `u` all 1.0;
- rule: `plur` weighted plurality, ties → anchor; `k2` / `k3` additionally require the winning non-anchor option to be
  supported by ≥ 2 / ≥ 3 non-anchor voters;
- ops: `indel` substitutions, deletions and insertions allowed; `sub` substitutions only.
Anchor segmentation and labels are kept; only text changes.

## R6-D chunked MOSS re-linked by Nemotron
`hyps/moss__chunk600` (no chunk300 exists). Chunk membership of each output segment is reconstructed from the
decoder's dedup rule (midpoint between chunk boundaries, 600 s chunks, 30 s overlap); local speaker = (chunk, label).
Per chunk: Hungarian on co-occurrence (local speakers × Nemotron speakers, chunk segments only); a local speaker without a
Hungarian partner merges into its max-co-occurrence Nemotron speaker (kept as its own speaker if it never co-occurs).
Systems: `moss-chunk600-nemolink__hung` and `__hung+c0.05` (adopted centroid step, ERes2Net-aug, margin 0.05, on the
chunk600 segments). Family for the rule = these 2. Voter test: pool P4 = P3 + chunk600-nemolink (weight 1.0, its labels
are Nemotron ids so no further mapping) with the 12 weight × rule × ops configs (family of 12), and the union family
R6-C ∪ P4 (48).

## Reported for every experiment
In-sample and LOSO cpCER per device and per recording, changed characters (Levenshtein old→new summed over segments),
speaker-agnostic CER, ORACLE accuracy of the changes (per changed segment: semi-global edit distance of old and new
text against the reference chars in [start − 1 s, end + 1 s]; improved / worse / equal segments, net error change, and
approximate share of beneficial edit operations = (changed − net) / (2 · changed)). ORACLE rows are dev analysis only.
No grid is extended after seeing results.
