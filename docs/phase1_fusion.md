# Phase 1 — speaker-aware fusion (`mtasr/ensemble/fusion.py`)

## Plugin interface

```python
from mtasr.ensemble.fusion import Fuser, FusionResult, check_single_track, align_all
from mtasr.ensemble.schema import Hyp

class MyFuser(Fuser):
    name = "my_fuser"                 # used in table rows and output paths
    defaults = {"alpha": 0.5}         # every tunable parameter, with its default

    def fuse(self, hyps_by_system: dict[str, list[Hyp]], anchor: str) -> FusionResult:
        check_single_track(hyps_by_system)          # raises if D1 and R1 (or two sessions) are mixed
        aligned, unmatched, log = align_all(hyps_by_system, anchor)   # optional helper
        ...
        return FusionResult(segments=[...], unmatched=[...], log={...})
```

What a fuser gets and must return:

* `hyps_by_system`: `{system_name: [Hyp, ...]}` for **one recording** (one session, one device).
  The anchor's hypotheses come first in the dict. A fuser never sees the reference.
* `anchor`: one of the keys.
* `FusionResult.segments`: the fused hypothesis (`Hyp` objects; `speaker` is whatever label the
  fuser uses — normally the anchor's speakers; extra speakers are allowed).
* `FusionResult.unmatched`: every non-anchor segment the fuser could not place: unaligned speakers,
  aligned content with no anchor counterpart, unsupported new content. Put the reason in
  `provenance["reason"]`. **Nothing may be dropped silently.** Segments that were matched to anchor
  content (a near-duplicate, or a candidate overlapping the anchor) are not "unmatched"; count them
  in `log`.
* `FusionResult.log`: JSON-serialisable dict (counts, choices, the alignment, ...).
* Parameters come in as keyword arguments (`MyFuser(alpha=0.7)`); unknown names raise. `label`
  shows the non-default parameters (e.g. `conservative[m=1]`).

To add the external **EAR-1 Fusion v1** prototype: subclass `Fuser` (or wrap the prototype in
`fuse()`), add it to `FUSERS` and `default_fusers()` in `fusion.py`, then re-run
`bash scripts/phase1_run_all.sh`. It is then run in pairwise and all-system mode, on D1 and R1
separately, scored, and placed next to the oracles like the built-in fusers.
`Hyp.confidence` is passed through. `rover_char` already weights votes by confidence when **every**
input segment has one; none of the current systems provide confidences.

## Built-in fusers (fixed default parameters; none tuned)

| fuser | what it does | parameters |
|---|---|---|
| `anchor_only` | anchor unchanged (baseline) | – |
| `global_speaker_alignment` | Hungarian matching of each system's speakers onto the anchor's speakers, maximising total temporal overlap (time only, no audio). Speakers with zero overlap, or left over when a system has more speakers than the anchor, are unmatched. Output = anchor; the product is the alignment (`alignment.json`, `results/phase1/fusion_alignment.md`) and `unmatched.jsonl`. Every other fuser (except anchor_only) uses this step first. | – |
| `rover_char` | per anchor segment, each other system whose aligned same-speaker segments cover ≥ `min_cover` of the anchor span contributes the characters (spread uniformly over its segments) that fall inside the span. Each contribution is aligned to the anchor characters by Levenshtein backtrace (star alignment onto the anchor backbone: each anchor char is a slot, each gap a null-slot that can receive an inserted string). Majority vote per slot; ties go to the anchor; confidence-weighted only when all segments carry a confidence. Output text is normalised characters. | `min_cover=0.5` |
| `conservative` | anchor + non-anchor segments of aligned speakers that overlap the anchor's same-speaker segments by ≤ 20 % of their own duration and are supported by ≥ `m` non-anchor systems (counting the segment's own system; support = a same-speaker segment with time IoU ≥ 0.5 and normalised char similarity ≥ 0.7). Each agreeing cluster is added once. Never deletes anchor content. | `m=2, max_anchor_overlap=0.2, iou=0.5, sim=0.7` |
| `conservative[m=1]` | same with `m=1`: a fixed variant, not chosen on data. With `m=2`, pairwise mode can never add anything because there is only one non-anchor system. | `m=1` |
| `union` | **analysis bound, expected to raise insertions**: all segments after alignment; unaligned speakers are kept as extra speakers `<system>:<speaker>`; near-duplicates (same aligned speaker, IoU ≥ 0.5, similarity ≥ 0.7) are removed, keeping the anchor's segment, else the one with more characters. | `iou=0.5, sim=0.7` |
| `medoid` | per anchor segment, the candidates are the anchor text plus the clipped aligned texts (as in rover_char). It picks the candidate with the smallest summed edit distance to all others (a selection, not a vote); ties go to the anchor. | `min_cover=0.5` |

Limitations of these fusers as implemented:

* In **pairwise** mode `rover_char`, `medoid` and `conservative` (m=2) cannot change the anchor:
  with two uniform voters every disagreement is a tie, so the anchor wins; a medoid of two candidates
  is a tie; and `m=2` needs two non-anchor systems. Only `union` and `conservative[m=1]` can differ
  from the anchor in pairwise mode. The tables report these runs anyway, and they reproduce the
  anchor exactly.
* Speaker alignment uses time only. When the anchor has fewer speakers than the reference (common
  here: the anchors find 2–3 of 4–5 speakers), the missing speakers' content can only enter through
  `union` (as extra speakers). `conservative` and `rover_char` restrict themselves to aligned
  speakers.
* Text from other systems is clipped to an anchor segment by spreading characters uniformly in
  time, which is an approximation.
* The 20-speaker cap in meeteval's cpCER is bypassed for `union` outputs by an exact Hungarian
  re-implementation (`cpcer_hungarian`). On 30 normal inputs it gave the same cpCER and S/I/D as
  meeteval.

## Runs, anchors, validation

* Pool: deployable systems that have all 6 recordings. Oracle-segmentation runs (`oracle__*`) and
  oracle-speaker-count runs (`*nspk-oracle*`) are excluded.
* **Pairwise**: every ordered pair (anchor, partner). **All-system**: every pool system, with three
  anchors:
  * `baseline` = `funasr_campplus__paraformer__none`;
  * `best_insample` = lowest mean cpCER over all 3 sessions × both devices. It is selected on the
    evaluation data, so it is in-sample and labelled as such. The same anchor is used for D1 and R1;
  * `best_loso` = for each held-out session, the best system on the other two sessions (both
    devices held out together).
* D1 and R1 are fused separately with identical parameters.
* **Tuning**: none. All numbers use the defaults above, so there are no cross-validated numbers to
  report. Tuning would require leave-one-session-out CV with both devices of the held-out session
  held out together (`SESSIONS` in `schema.py`).
* Oracles alongside: each pairwise row shows the pairwise reference-aware selection ORACLE for that
  pair, and each all-system row shows the all-system ORACLE (section 3,
  `mtasr/ensemble/complementarity.py`).

## Outputs

* `results/phase1/fusion_{D1,R1}.md`: all-system table, pairwise summary, named-anchor pairwise
  rows.
* `results/phase1/fusion_{D1,R1}.csv`: every fuser × anchor × partner × session row.
  `fusion_{D1,R1}_mean.csv` holds the means and `fusion_{D1,R1}_pairwise_summary.csv` the
  per-anchor summaries. `fusion_all_runs.csv` is the raw output.
* `results/phase1/fusion/<fuser>/<anchor-tag>/<partner|ALL>/<session>_<device>/`: `fused.jsonl`
  (omitted when identical to the anchor), `unmatched.jsonl`, `log.json`, and `alignment.json` for
  global_speaker_alignment. This full layout exists for all-system mode and for pairwise runs whose
  anchor is the baseline or the best system.
* `results/phase1/fusion/pairwise_compact/<anchor>/<partner>/<session>_<device>/`: for every other
  ordered pair, one deduplicated `unmatched.jsonl` covering all fusers. Each line lists the fusers
  that reported it (`provenance.fuser`) and the reason per fuser. The compact layout keeps disk use
  at about 0.3 GB instead of about 0.6 GB.
