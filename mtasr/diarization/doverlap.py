"""DOVER-Lap fusion of cached diarization outputs (no model is run).

``DoverLapDiarizer(systems=[run names])`` loads, for the current file, each system's
``results/<run>/<file_id>/diarization_orig.rttm`` (if present, i.e. before any enhancement)
else ``diarization.rttm`` and combines them with DOVER-Lap (Raj et al., SLT 2021; package
``dover-lap`` 1.3.1, Python API).

Options (defaults = the CLI defaults of dover-lap, except label mapping):
  label_mapping   "hungarian" (default) | "greedy"
  weight_type     "rank" (default) | "custom" | "norm"
  dover_weight    0.1  (rank weighting: w_i ∝ 1 / rank_i ** dover_weight, rank by mean
                  pairwise DER of system i against the others)
  custom_weight   list of floats, one per entry of ``systems`` (in the order given)
  gaussian_filter_std 0.5 (dover-lap CLI default; smoothing of the vote matrix over regions)
  exclusive       False (default) -> overlap-aware fused output.
                  True -> one speaker per instant. Rule: fused turns are merged per speaker;
                  each fused turn gets a *total vote weight* = ∫ over the turn of
                  Σ_i w_i · 1[system i (after label mapping) has that speaker active].
                  In every elementary region where >1 fused speaker is active, only the
                  speaker whose containing fused turn has the larger total vote weight is
                  kept (tie, |Δ| < 1e-6: the longer containing turn; then the lower label).
                  Remaining pieces are re-merged per speaker by the normal pipeline
                  post-processing (gap < 0.5 s merged, < 0.2 s dropped).

Note on the library: with ``label_mapping="hungarian"`` dover-lap 1.3.1 sorts the
hypotheses by their mean DER but zips the *unsorted* weights with the sorted list in
``DOVERLap.combine_turns_list``. We therefore call LabelMapping/HungarianMap and
LabelVoting ourselves and re-align the weights with the sorted hypothesis order.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import Diarizer
from ..data import PROJECT_ROOT
from ..segments import Segment


def file_id_for(wav_path: str) -> str:
    p = Path(wav_path)
    return f"{p.parent.name}_{p.stem}"


def resolve_run(name: str, results_root: Path) -> Path:
    for cand in (results_root / name, results_root / f"{name}__paraformer__none"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"doverlap: no results dir for system {name!r} under {results_root}")


def load_rttm_segments(path: Path) -> List[Segment]:
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER" and float(p[4]) > 0:
            st = float(p[3])
            out.append(Segment(st, st + float(p[4]), p[7]))
    return out


class DoverLapDiarizer(Diarizer):
    name = "doverlap"

    def __init__(self, systems: List[str] = (), label_mapping: str = "hungarian",
                 weight_type: str = "rank", dover_weight: float = 0.1,
                 custom_weight: Optional[List[float]] = None, gaussian_filter_std: float = 0.5,
                 exclusive: bool = False, results_root: Optional[str] = None, random_seed: int = 0,
                 **kw):
        if len(systems) < 2:
            raise ValueError("doverlap needs >= 2 systems")
        if weight_type == "custom" and (custom_weight is None or len(custom_weight) != len(systems)):
            raise ValueError("weight_type=custom needs one custom_weight per system")
        import dover_lap  # noqa: F401  (fail early if not installed)
        self.systems = list(systems)
        self.root = Path(results_root) if results_root else PROJECT_ROOT / "results"
        self.run_dirs = [resolve_run(s, self.root) for s in self.systems]
        self.opts = dict(label_mapping=label_mapping, weight_type=weight_type,
                         dover_weight=float(dover_weight),
                         custom_weight=[float(x) for x in custom_weight] if custom_weight else None,
                         gaussian_filter_std=float(gaussian_filter_std), exclusive=bool(exclusive),
                         random_seed=int(random_seed))
        self.last_info = None

    # ------------------------------------------------------------------
    def _load_inputs(self, fid):
        from dover_lap.libs.turn import Turn, merge_turns
        turns_list, used = [], []
        for sysname, rd in zip(self.systems, self.run_dirs):
            fd = rd / fid
            p = fd / "diarization_orig.rttm"
            if not p.exists():
                p = fd / "diarization.rttm"
            if not p.exists():
                raise FileNotFoundError(f"doverlap: {sysname} has no rttm for {fid} ({fd})")
            segs = load_rttm_segments(p)
            turns = [Turn(s.start, offset=s.end, speaker_id=f"{sysname}:{s.speaker}", file_id=fid)
                     for s in segs if s.end > s.start]
            turns_list.append(merge_turns(turns))
            used.append(str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p))
        return turns_list, used

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        from dover_lap.libs.turn import Turn, merge_turns
        from dover_lap.libs.utils import groupby
        from dover_lap.src.label_voting import LabelVoting
        from dover_lap.src.mapping import GreedyMap, HungarianMap
        o = self.opts
        random.seed(o["random_seed"])
        np.random.seed(o["random_seed"])
        fid = file_id_for(wav_16k_path)
        turns_list, used = self._load_inputs(fid)
        n = len(turns_list)

        # ---- label mapping (keeps track of the hypothesis order)
        if o["label_mapping"] == "hungarian" or n == 2:
            hm = HungarianMap()
            mapping, ders = hm.compute_mapping(turns_list)
            order = ders.argsort().tolist()  # hm.sorted_turns_list = [turns_list[i] for i in order]
            mapped_src = hm.sorted_turns_list
        else:
            gm = GreedyMap(second_maximal=False)
            mapping, ders = gm.compute_mapping(turns_list)
            order = list(range(n))
            mapped_src = turns_list
        ders = np.asarray(ders, dtype=np.float64)

        # ---- weights in the ORIGINAL system order
        if o["weight_type"] == "rank":
            ranks = np.empty(n, dtype=np.int64)
            ranks[ders.argsort()] = np.arange(n) + 1  # rank 1 = lowest mean pairwise DER
            w = 1.0 / np.power(ranks, o["dover_weight"])
            w = w / w.sum()
        elif o["weight_type"] == "custom":
            w = np.asarray(o["custom_weight"], dtype=np.float64)
        else:  # norm
            w = ders / ders.sum()
        w_sorted = np.array([w[i] for i in order])

        mapped = []
        for k, turns in enumerate(mapped_src):
            out = []
            for spk, grp in groupby(turns, lambda x: x.speaker_id):
                new = mapping[(k, spk)]
                out += [Turn(t.onset, offset=t.offset, speaker_id=new, file_id=fid) for t in grp]
            mapped.append(out)

        fused = LabelVoting.get_combined_turns(mapped, fid, "average", w_sorted,
                                               gaussian_filter_std=o["gaussian_filter_std"])
        fused = merge_turns(fused)
        segs = [Segment(float(t.onset), float(t.offset), f"D{t.speaker_id}") for t in fused
                if t.offset > t.onset]
        info = dict(systems=self.systems, rttms=used, options=o,
                    mean_pairwise_der={self.systems[i]: round(float(ders[i]), 4) for i in range(n)},
                    weights={self.systems[i]: round(float(w[i]), 4) for i in range(n)},
                    n_fused_speakers=len({s.speaker for s in segs}),
                    fused_overlap_s=round(_overlap_seconds(segs), 2))
        if o["exclusive"]:
            segs, xinfo = make_exclusive(segs, mapped, w_sorted)
            info["exclusive_resolution"] = xinfo
        self.last_info = info
        return segs


def _overlap_seconds(segs: List[Segment]) -> float:
    ev = sorted([(s.start, 1) for s in segs] + [(s.end, -1) for s in segs])
    tot, cur, prev = 0.0, 0, None
    for t, d in ev:
        if prev is not None and cur >= 2:
            tot += t - prev
        cur += d
        prev = t
    return tot


def make_exclusive(segs: List[Segment], mapped_turns, weights):
    """Resolve fused overlap: see module docstring. ``mapped_turns[k]`` are the label-mapped
    turns of hypothesis k with weight ``weights[k]``; fused speaker 'D<j>' == mapped label j."""
    # per mapped label: list of (onset, offset, weight)
    votes = {}
    for turns, w in zip(mapped_turns, weights):
        for t in turns:
            votes.setdefault(f"D{t.speaker_id}", []).append((t.onset, t.offset, float(w)))

    def vote_weight(s: Segment) -> float:
        tot = 0.0
        for a, b, w in votes.get(s.speaker, []):
            ov = min(b, s.end) - max(a, s.start)
            if ov > 0:
                tot += w * ov
        return tot

    segs = sorted(segs, key=lambda s: (s.start, s.end))
    vw = [vote_weight(s) for s in segs]
    bounds = sorted({x for s in segs for x in (s.start, s.end)})
    out, n_regions, ovl_s, by_vote, by_len, by_label = [], 0, 0.0, 0, 0, 0
    import bisect
    starts = [s.start for s in segs]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a <= 1e-9:
            continue
        hi = bisect.bisect_left(starts, b)
        act = [i for i in range(hi) if segs[i].end > a]
        if not act:
            continue
        if len(act) == 1:
            i = act[0]
        else:
            n_regions += 1
            ovl_s += b - a
            act.sort(key=lambda i: (-vw[i], -segs[i].dur, segs[i].speaker))
            i = act[0]
            top, second = act[0], act[1]
            if abs(vw[top] - vw[second]) >= 1e-6:
                by_vote += 1
            elif abs(segs[top].dur - segs[second].dur) >= 1e-6:
                by_len += 1
            else:
                by_label += 1
        out.append(Segment(a, b, segs[i].speaker))
    # merge contiguous pieces of the same speaker
    merged = []
    for s in out:
        if merged and merged[-1].speaker == s.speaker and abs(merged[-1].end - s.start) < 1e-6:
            merged[-1].end = s.end
        else:
            merged.append(Segment(s.start, s.end, s.speaker))
    return merged, dict(n_overlap_regions=n_regions, overlap_s_resolved=round(ovl_s, 2),
                        decided_by_vote_weight=by_vote, decided_by_length=by_len,
                        decided_by_label=by_label)
