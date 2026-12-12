# R16 pre-registration — (A) deletion-focused rule on S after the adopted fusion; (B) soft attribution posterior

Written 2026-12-12, before any R16 number was computed (no R16 deletion count, precision, move or score existed).
Known beforehand: all ledger numbers up to R15 / AUD-B, in particular R12-A precision-by-support (agreed deletions
0.52–0.76 at every support level), R14-A V7 tables, R14-B (hard AND rule fails: Nemotron vetoes net-positive moves;
overlapped moves hurt), the error budget (insertions ≈ 4–5 pp of cpCER).

**Adopted best** = `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, family LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: a family's LOSO composite ≤ 31.29 (D1) and ≤ 31.54
(R1), and no recording worse than the adopted best (in-sample per recording) by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined; one parameter set shared by both devices; LOSO = hold out one
session (both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared` /
`reattr_sens.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (the library behind
`scripts/score_systems.py`); final systems re-scored with `scripts/score_systems.py` into `results/phase2/r16/scored/`.
References only in dev / ORACLE rows. No training. CPU only. Code `mtasr/ensemble/r16.py` (library reuse, nothing
modified: r14, fe_fusion, asr_ens, ovl_retx, diar_guided, reattr_sens, clean_seg_asr, p2score). No family is extended
after results are seen.

## R16-A — deletion-focused rule on S after the adopted fusion

Segment set S, MOSS base text and voters exactly as R14-A (`r14.a_seg`): 1,238 S segments, base = MOSS characters of
`moss-asrens2__ovldom__B-dom80`, voters = the 6 old voters (FR / QW × raw / tse / sep) + VibeVoice (VV) where it does not
abstain; each voter star-aligned to the MOSS characters (`asr_ens.align`). The adopted fusion is `asr_ens.vote(MOSS,
voters, w_anchor = 3, k_min = 1)` with all voter weights 1 (V7-F2-w3). R16 re-implements the vote slot-by-slot (same
`_pick`), and the joined output must reproduce `hyps/moss-r14a__V7-F2-w3` exactly on every segment (check reported).

Definitions (per S segment, per MOSS character position g):
- **present voters** = the voters that do not abstain on the segment (6 old voters always; + VV when covered); a voter
  whose text is empty is present. Rule applies only if ≥ 4 voters are present.
- character g is **unsupported by voter v** if v's aligned fill at g is not the MOSS character (deleted or a different
  character). u(g) = number of present voters for which g is unsupported.
- g is a **candidate** if u(g) ≥ k. A **run** is a maximal stretch of consecutive MOSS positions that are all candidates
  (voter insertions between positions do not break it); g is in a run of length ≥ r.
- **extra deletion**: g is deleted when it is a candidate in a run of length ≥ r and the adopted fusion still outputs
  the MOSS character at g (positions the fusion already substituted or deleted are left as fused; gap insertions of
  the fusion are kept).
- **Nemotron-inactive variant (N)**: own Nemotron speaker n_i of the segment = `asr_ens.nemo_of(B-dom80, key)[i]` (the
  R14-A VV mapping; None → no N deletion in that segment). Character g of the segment's n MOSS characters is assigned
  the time span [start + g·d/n, start + (g+1)·d/n] (d = duration, time-proportional). g is **Nemotron-inactive** if
  the mean of n_i's binary activity (`diar_guided.Diar`, threshold 0.5, 10 ms frames) over that span is < 0.5. N deletes
  candidates (u(g) ≥ k, no run condition, i.e. r = 1) that are Nemotron-inactive and still fused as the MOSS character.

**Configs (fixed, 6, order)**: `D-k3-r1`, `D-k3-r2`, `D-k4-r1`, `D-k4-r2`, `N-k3`, `N-k4`.

**Dev (ORACLE; reported regardless of gate)**: per config, extra characters deleted per recording; precision of the
extra deletions = (changed − net) / (2·changed) with base = adopted fused segment text, new = with the extra deletions,
net = Δ semiglobal edit distance vs the own-speaker reference in [start−1, end+1] (`ovl_retx.oracle_targets(key, 1.0)`,
R12-A definition), per recording and pooled; diagnostic: precision of the extra deletions split by u(g) = 3 … 7 and by
present-voter count. **Gate**: pooled precision ≥ 0.55 → system scoring. Family = gated configs (order above); LOSO
composite `hyps/moss-r16a__loso`; in-sample hyps `hyps/moss-r16a__<cfg>`. Reported: in-sample + LOSO cpCER per
recording, S / I / D rates per recording, Δ vs adopted. Secondary (information only, not the adoption family): gated
configs + the adopted system as a no-op member.

## R16-B — soft attribution posterior replacing the centroid step (stage 3)

Stage 3 as R14-B: L3 = `diar_guided.m3(key, "nemotron3", labels(moss__beam2), "diar")` (after M3, before the centroid
step); baseline = adopted centroid step `centroid_step(L3, 0.05)` = labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05`
(reproduction check: the baseline computed by this module's scorer with a = 1, b = 0, c = 0, strict margin 0.05 must
equal those labels on all 6 recordings).

**Score** for segment i with current label l = its L3 label, for every speaker k with an ERes2Net-aug centroid
(adopted centroids: `reattr2.per_model_scores` on L3, raw, as R14-B `b_emb`):
s(k) = a·cos(e_i, C_k) + b·share_i(k) + c·1[k = own_i], z(k) = s(k) − s(l),
where e_i = the segment's anchor-non-overlapped ERes2Net-aug embedding, share_i(k) = seconds the Nemotron speaker that
the M1 Hungarian map (Nemotron columns ↔ L3 labels by co-occurrence time, `diar_guided.cooc` / `hungarian`, as R14-B
`b_nemo`) pairs with k is active inside the segment / segment duration (0 if k has no Nemotron partner), and
own_i = **MOSS's own label = the L3 label** (the label MOSS's output carries into the step). Move to k* = argmax_{k≠l} z(k)
when z(k*) ≥ τ. One simultaneous pass. Scope: non-overlapped segments only (≥ 0.6 s anchor-non-overlapped speech and a
non-NaN embedding, exactly the adopted step's eligibility). a = 1, b ∈ {0.5, 1}, c ∈ {0, 0.05}, τ ∈ {0.05, 0.1}.
Note stated before any run: since l = own_i, the c term is a constant stay-bonus, z(k) = Δcos + b·Δshare − c, so c and τ
enter only as τ + c (c = 0.05, τ = 0.05 ≡ c = 0, τ = 0.1); the 8 configs give 6 distinct rules. The grid is kept as given.
**Configs (8, order)**: `P-b0.5-c0-t0.05`, `P-b0.5-c0-t0.1`, `P-b0.5-c0.05-t0.05`, `P-b0.5-c0.05-t0.1`, `P-b1-c0-t0.05`,
`P-b1-c0-t0.1`, `P-b1-c0.05-t0.05`, `P-b1-c0.05-t0.1`. Baseline `C-nonovl-m0.05`.

**Reported**: moves per recording vs L3 and vs the baseline (added / removed); ORACLE move accuracy (`r14.oracle_moves`:
clean-label accuracy new / old, dominant-ref accuracy new / old); stage-3 cpCER in-sample per recording (`p2score`
fast) and **LOSO primary = 8-config family** (`hyps/moss-r16b__loso-P`) vs 32.44 / 32.33; secondary 9 configs incl.
baseline. **Stage-3 pass**: LOSO ≤ 32.44 / 32.33 and no recording worse than the baseline by > 0.3 pp (in-sample per
recording of the LOSO composite). **Full pipeline** only for a passing family, by the R14-B CPU-exact criterion: stages
4–5 depend on labels only through the S labels and the TSE enrolments (`ovl_tse.enrol_segments`) and the anchor →
Nemotron map used for VV; if for a config no S label changes, the enrolments are identical and the VV mapping
(`asr_ens.nemo_of`) on S is unchanged on every recording, the full output = adopted texts with the new labels
(`hyps/moss-r16b__full-<cfg>`), scored vs 31.29 / 31.54 with the adoption rule; otherwise the config needs GPU re-
extraction → stage-3 result only, with the list of affected segments.
