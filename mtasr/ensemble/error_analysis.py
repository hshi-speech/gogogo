"""Error analysis: speaker alignment (cp mapping, missed / false-alarm speakers, speaker-count
error distribution) and missing speech (coverage) for every system and for the all-system fused
outputs. Writes results/phase1/{speaker_alignment,coverage}_{D1,R1}.csv and
docs/phase1_error_analysis.md (regenerated; text below the manual-notes marker is preserved).

Coverage: reference speech time = union of reference utterances; it is split into the overlapped
region (>= 2 reference speakers active) and the non-overlapped region (exactly 1). A reference
character (spread uniformly over its utterance) is 'covered' when its time lies inside the union of
ALL hypothesis segments of the system (speaker-agnostic). 'any-system' = union over all deployable
systems (an upper bound on what selection/fusion over segments could cover).

    python -m mtasr.ensemble.error_analysis
"""
from __future__ import annotations

import bisect
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .common import (union, intersect_len, spread_chars, md_table, presence_note, analysis_systems,
                     excluded_note, short)
from .schema import HYPS_ROOT, PHASE1_ROOT, DEVICES, SESSIONS, list_systems, read_jsonl, load_reference
from .score import SCORE_CACHE

DOC = Path(__file__).resolve().parents[2] / "docs" / "phase1_error_analysis.md"
MANUAL_MARK = "<!-- MANUAL NOTES BELOW (preserved on regeneration) -->"


def regions(ref_hyps):
    ev = []
    for h in ref_hyps:
        if h.end > h.start:
            ev += [(h.start, 1), (h.end, -1)]
    ev.sort()
    one, ovl, n, prev = [], [], 0, None
    for t, d in ev:
        if prev is not None and t > prev:
            if n == 1:
                one.append([prev, t])
            elif n >= 2:
                ovl.append([prev, t])
        n += d
        prev = t
    return union(one), union(ovl)


def _inside(ivs, starts, t):
    i = bisect.bisect_right(starts, t) - 1
    return i >= 0 and ivs[i][0] <= t <= ivs[i][1]


def coverage(ref_hyps, hyp_segs, reg=None):
    one, ovl = reg or regions(ref_hyps)
    H = union([(h.start, h.end) for h in hyp_segs])
    hs = [a for a, _ in H]
    os_ = [a for a, _ in ovl]
    out = {}
    for name, R in (("nonovl", one), ("ovl", ovl)):
        tot = sum(b - a for a, b in R)
        out[f"ref_time_{name}_s"] = tot
        out[f"uncovered_time_{name}_s"] = tot - intersect_len(R, H)
    ch = {"ovl": [0, 0], "nonovl": [0, 0]}
    for u in ref_hyps:
        for t, _ in spread_chars(u.start, u.end, u.text):
            k = "ovl" if _inside(ovl, os_, t) else "nonovl"
            ch[k][0] += 1
            if not _inside(H, hs, t):
                ch[k][1] += 1
    for k, (n, m) in ch.items():
        out[f"ref_chars_{k}"] = n
        out[f"uncovered_chars_{k}"] = m
    for k in ("ovl", "nonovl"):
        out[f"uncovered_time_{k}_%"] = 100 * out[f"uncovered_time_{k}_s"] / out[f"ref_time_{k}_s"] if out[f"ref_time_{k}_s"] else math.nan
        out[f"uncovered_chars_{k}_%"] = 100 * out[f"uncovered_chars_{k}"] / out[f"ref_chars_{k}"] if out[f"ref_chars_{k}"] else math.nan
    tt = out["ref_time_ovl_s"] + out["ref_time_nonovl_s"]
    out["uncovered_time_all_%"] = 100 * (out["uncovered_time_ovl_s"] + out["uncovered_time_nonovl_s"]) / tt
    tc = out["ref_chars_ovl"] + out["ref_chars_nonovl"]
    out["uncovered_chars_all_%"] = 100 * (out["uncovered_chars_ovl"] + out["uncovered_chars_nonovl"]) / tc
    return out


def fused_outputs():
    """{label: {key: path}} for all-system fused outputs (falls back to anchor_only when a fuser's
    output was identical to its anchor and therefore not written)."""
    root = PHASE1_ROOT / "fusion"
    out = {}
    if not root.exists():
        return out
    for fdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "pairwise_compact"):
        for adir in sorted(p for p in fdir.iterdir() if p.is_dir()):
            alld = adir / "ALL"
            if not alld.exists():
                continue
            lab = f"FUSED {fdir.name} @ {adir.name.split('-', 1)[0]}"
            m = {}
            for kd in sorted(p for p in alld.iterdir() if p.is_dir()):
                f = kd / "fused.jsonl"
                if not f.exists():
                    f = root / "anchor_only" / adir.name / "ALL" / kd.name / "fused.jsonl"
                if f.exists():
                    m[kd.name] = f
            out[lab] = m
    return out


def run():
    import pandas as pd
    all_systems = list_systems()
    deploy = analysis_systems(all_systems)
    fused = fused_outputs()
    spk_rows, cov_rows = [], []
    for dev in DEVICES:
        for sess in SESSIONS:
            key = f"{sess}_{dev}"
            ref = load_reference(key)
            reg = regions(ref)
            any_segs = []
            for s in all_systems:
                p = HYPS_ROOT / s / f"{key}.jsonl"
                if not p.exists():
                    continue
                hyps = read_jsonl(p)
                if s in deploy:
                    any_segs += hyps
                c = coverage(ref, hyps, reg)
                cov_rows.append({"system": s, "kind": "system", "device": dev, "session": sess, **c})
                sc = SCORE_CACHE / s / f"{key}.json"
                if sc.exists():
                    m = json.loads(sc.read_text("utf-8"))
                    spk_rows.append({"system": s, "device": dev, "session": sess,
                                     "n_ref_spk": m["n_ref_spk"], "n_hyp_spk": m["n_hyp_spk"],
                                     "spk_count_err": m["spk_count_err"],
                                     "missed_ref_speakers": " ".join(m["missed_ref_speakers"]) or "-",
                                     "falarm_hyp_speakers": " ".join(m["falarm_hyp_speakers"]) or "-",
                                     "cp_mapping": ", ".join(f"{r}->{h}" for r, h in m["speaker_assignment"].items())})
            cov_rows.append({"system": "ANY deployable system (union)", "kind": "union-bound", "device": dev,
                             "session": sess, **coverage(ref, any_segs, reg)})
            for lab, m in fused.items():
                if key in m:
                    cov_rows.append({"system": lab, "kind": "fused", "device": dev, "session": sess,
                                     **coverage(ref, read_jsonl(m[key]), reg)})
    spk = pd.DataFrame(spk_rows)
    cov = pd.DataFrame(cov_rows)
    for dev in DEVICES:
        spk[spk.device == dev].to_csv(PHASE1_ROOT / f"speaker_alignment_{dev}.csv", index=False)
        cov[cov.device == dev].to_csv(PHASE1_ROOT / f"coverage_{dev}.csv", index=False)
    write_doc(spk, cov, all_systems)
    return spk, cov


def write_doc(spk, cov, all_systems):
    import pandas as pd
    old = DOC.read_text("utf-8") if DOC.exists() else ""
    manual = old.split(MANUAL_MARK, 1)[1] if MANUAL_MARK in old else "\n"
    L = ["# Phase 1 — error analysis", "",
         "*Regenerated by `python -m mtasr.ensemble.error_analysis`; everything above the manual-notes marker "
         "is computed from the current hyps/ and fusion outputs.*", "",
         presence_note(all_systems), "", excluded_note(all_systems).replace("this analysis", "the fusion pool") +
         " Here they are listed too, marked as oracle-information systems.", "",
         "CSV: `results/phase1/speaker_alignment_{D1,R1}.csv`, `results/phase1/coverage_{D1,R1}.csv`.", ""]
    for dev in DEVICES:
        s = spk[spk.device == dev]
        L += [f"## Device {dev}", "", "### Speaker alignment (cpCER assignment)", "",
              "Speaker-count error (n_hyp - n_ref) per session and its distribution; missed reference speakers "
              "and false-alarm hypothesis speakers per session (S1=20260909-1, S2=20260909-6, S3=20260915-6).", ""]
        rows = []
        for sysname, g in s.groupby("system"):
            g = g.set_index("session").reindex(SESSIONS)
            errs = [x for x in g.spk_count_err if not pd.isna(x)]
            rows.append({"system": sysname,
                         "spk_err S1/S2/S3": "/".join("-" if pd.isna(x) else f"{int(x):+d}" for x in g.spk_count_err),
                         "distribution": ", ".join(f"{k:+d}:{v}" for k, v in sorted(Counter(int(x) for x in errs).items())),
                         "mean |err|": float(np.mean(np.abs(errs))) if errs else math.nan,
                         "missed ref spk S1 | S2 | S3": " | ".join("?" if pd.isna(x) else x for x in g.missed_ref_speakers),
                         "FA hyp spk S1 | S2 | S3": " | ".join("?" if pd.isna(x) else x for x in g.falarm_hyp_speakers)})
        L += [md_table(pd.DataFrame(rows)), ""]
        allerr = Counter(int(x) for x in s[s.system.isin(analysis_systems(all_systems))].spk_count_err)
        L += ["Pooled distribution of speaker-count error over deployable systems x sessions: "
              + ", ".join(f"{k:+d}: {v}" for k, v in sorted(allerr.items())) + ".", "",
              "cp mappings (reference speaker -> hypothesis speaker, None = missed):", "",
              md_table(s[["system", "session", "cp_mapping"]]), ""]
        c = cov[cov.device == dev]
        g = c.groupby(["kind", "system"], as_index=False).agg(
            **{"uncovered time ovl %": ("uncovered_time_ovl_%", "mean"),
               "uncovered time nonovl %": ("uncovered_time_nonovl_%", "mean"),
               "uncovered time all %": ("uncovered_time_all_%", "mean"),
               "uncovered chars ovl %": ("uncovered_chars_ovl_%", "mean"),
               "uncovered chars nonovl %": ("uncovered_chars_nonovl_%", "mean"),
               "uncovered chars all %": ("uncovered_chars_all_%", "mean"),
               "n_sessions": ("session", "nunique")})
        tot = c.groupby("session").first()
        L += ["### Missing speech (coverage by hypothesis segments, speaker-agnostic)", "",
              "Mean over sessions of the share of reference speech time / reference characters that no "
              "hypothesis segment of the system covers. 'ANY deployable system (union)' is the union over all "
              "deployable systems — speech no system covers cannot be recovered by any selection or fusion of "
              "segments. Reference totals per session (ovl / nonovl time, s): "
              + "; ".join(f"{k}: {r['ref_time_ovl_s']:.0f} / {r['ref_time_nonovl_s']:.0f}" for k, r in tot.iterrows()) + ".", "",
              md_table(g.sort_values(["kind", "uncovered chars all %"])), ""]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L) + "\n" + MANUAL_MARK + manual, "utf-8")


def main():
    spk, cov = run()
    print(f"[error_analysis] {len(spk)} speaker rows, {len(cov)} coverage rows -> {DOC}")


if __name__ == "__main__":
    main()
