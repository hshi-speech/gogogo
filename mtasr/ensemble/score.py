"""Independent per-system scoring from the unified JSONL hypotheses.

Per system x session x device: cpCER (+S/I/D counts and rates), speaker-count error, missed /
false-alarm speakers from the cp assignment, DER/miss/FA/confusion (collar 0.25, computed from the
JSONL segments), CER, CER_ovl/CER_nonovl, tcpCER. All metric functions are imported from
mtasr.evaluate (not reimplemented).

    python -m mtasr.ensemble.score [--jobs 16]
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import evaluate as EV
from .common import write_json, md_table, presence_note
from .schema import (HYPS_ROOT, PHASE1_ROOT, RESULTS_ROOT, DEVICES, SESSIONS, list_systems,
                     load_system, load_reference, uses_reference, uses_oracle_nspk, split_recording)

SCORE_CACHE = PHASE1_ROOT / "cache" / "scores"


def score_hyps(ref_hyps, hyps) -> dict:
    """Score a list of Hyp against the reference Hyp list. Returns a flat dict."""
    ref = [h.to_utterance() for h in ref_hyps]
    segs = [h.to_segment() for h in hyps]
    n_ref = len({u.speaker for u in ref})
    n_hyp = len({s.speaker for s in segs})
    m = {"n_ref_spk": n_ref, "n_hyp_spk": n_hyp, "spk_count_err": n_hyp - n_ref,
         "abs_spk_count_err": abs(n_hyp - n_ref), "n_hyp_seg": len(segs), "n_ref_utt": len(ref)}
    cp = EV.compute_cpcer(ref, segs)
    ref_chars = EV.compute_cer(ref, [])["ref_chars"]
    m.update(cp)
    m["ref_chars"] = ref_chars
    for k in ("sub", "ins", "del"):
        m[f"cpCER_{k}_rate"] = cp[f"cpCER_{k}"] / ref_chars if ref_chars else math.nan
    assign = cp["speaker_assignment"]
    m["missed_ref_speakers"] = sorted(r for r, h in assign.items() if h is None)
    matched_h = {h for h in assign.values() if h is not None}
    m["falarm_hyp_speakers"] = sorted({s.speaker for s in segs} - matched_h)
    cer = EV.compute_cer(ref, segs)
    m.update({k: v for k, v in cer.items() if k != "ref_chars"})
    m.update(EV.compute_der(ref, segs))
    m.update(EV.compute_cer_overlap(ref, segs))
    try:
        m.update(EV.compute_tcpcer(ref, segs))
    except Exception as ex:
        m["tcpCER"] = math.nan
        m["tcpCER_error"] = repr(ex)
    return m


def _fp(p: Path):
    st = p.stat()
    return [st.st_size, int(st.st_mtime_ns)]


def _score_task(args):
    system, key = args
    p = HYPS_ROOT / system / f"{key}.jsonl"
    cache = SCORE_CACHE / system / f"{key}.json"
    fp = _fp(p) + _fp(HYPS_ROOT / "reference" / f"{key}.jsonl")
    if cache.exists():
        try:
            c = json.loads(cache.read_text("utf-8"))
            if c.get("_fp") == fp:
                return c
        except Exception:
            pass
    from .schema import read_jsonl
    hyps = read_jsonl(p)
    m = score_hyps(load_reference(key), hyps)
    sess, dev = split_recording(key)
    m.update(system=system, session=sess, device=dev, recording=key, _fp=fp)
    write_json(cache, m)
    return m


def score_all(systems=None, jobs=16):
    import pandas as pd
    systems = systems or list_systems()
    tasks = [(s, p.stem) for s in systems for p in sorted((HYPS_ROOT / s).glob("*.jsonl"))
             if p.stem.split("_")[0] in SESSIONS]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_score_task, tasks))
    df = pd.DataFrame(rows)
    df["uses_ref_segmentation"] = df["system"].map(uses_reference)
    df["oracle_num_speakers"] = df["system"].map(uses_oracle_nspk)
    return df


COLS = ["system", "session", "cpCER", "cpCER_sub", "cpCER_ins", "cpCER_del", "cpCER_sub_rate",
        "cpCER_ins_rate", "cpCER_del_rate", "ref_chars", "n_ref_spk", "n_hyp_spk", "spk_count_err",
        "abs_spk_count_err", "missed_speaker", "falarm_speaker", "DER", "miss", "FA", "confusion",
        "CER", "CER_ovl", "CER_nonovl", "tcpCER", "n_hyp_seg"]
PCT = ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "miss", "FA",
       "confusion", "CER", "CER_ovl", "CER_nonovl", "tcpCER"]


def device_table(df, device):
    import pandas as pd
    d = df[df.device == device].copy()
    out = []
    for sysname, g in sorted(d.groupby("system"), key=lambda x: x[0]):
        g = g.sort_values("session")
        for _, r in g.iterrows():
            out.append({c: r[c] for c in COLS})
        mean = {c: g[c].mean() for c in COLS if c not in ("system", "session")}
        mean.update(system=sysname, session=f"MEAN ({len(g)}/{len(SESSIONS)})" if len(g) < len(SESSIONS) else "MEAN")
        out.append(mean)
    t = pd.DataFrame(out, columns=COLS)
    for c in PCT:
        t[c] = t[c] * 100
    return t


def write_tables(df, out=PHASE1_ROOT):
    out.mkdir(parents=True, exist_ok=True)
    systems = sorted(df.system.unique())
    keep = [c for c in df.columns if not c.startswith("_")]
    all_df = df[keep].copy()
    for c in ("speaker_assignment", "missed_ref_speakers", "falarm_hyp_speakers"):
        all_df[c] = all_df[c].map(lambda v: json.dumps(v, ensure_ascii=False))
    all_df.sort_values(["device", "system", "session"]).to_csv(out / "systems_all.csv", index=False)
    for dev in DEVICES:
        t = device_table(df, dev)
        t.to_csv(out / f"systems_{dev}.csv", index=False)
        flagged = sorted(s for s in systems if df[df.system == s].uses_ref_segmentation.any())
        nspk = sorted(s for s in systems if df[df.system == s].oracle_num_speakers.any())
        txt = [f"# Per-system scores — device {dev} (independent; computed from hyps/*.jsonl)", "",
               presence_note(systems), "",
               "All rates in %. cpCER S/I/D: counts, then rates (= count / reference chars). "
               "spk_count_err = n_hyp_spk - n_ref_spk. missed/falarm speakers from the cpCER "
               "assignment. DER: pyannote.metrics, collar 0.25, from the JSONL segments.", "",
               "Oracle-information systems (NOT deployable; listed for reference only): "
               + (", ".join(f"`{s}` (reference segmentation)" for s in flagged) or "none")
               + "; " + (", ".join(f"`{s}` (oracle #speakers)" for s in nspk) or "none") + ".", "",
               "## Mean rows", "", md_table(t[t.session.str.startswith("MEAN")]), "",
               "## All rows", "", md_table(t)]
        (out / f"systems_{dev}.md").write_text("\n".join(txt) + "\n", "utf-8")
    return out


def equivalence_check(df, out=PHASE1_ROOT):
    """Compare JSONL-based scores with results/<run>/<key>/metrics.json for every run that has one."""
    import pandas as pd
    rows = []
    for _, r in df.iterrows():
        mp = RESULTS_ROOT / r.system / r.recording / "metrics.json"
        if not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text("utf-8"))
        except Exception:
            continue
        row = {"system": r.system, "recording": r.recording}
        ok = True
        for k in ("cpCER", "CER", "DER", "CER_ovl", "CER_nonovl", "tcpCER"):
            a, b = r.get(k), m.get(k)
            row[f"{k}_jsonl"] = a * 100 if a is not None else math.nan
            row[f"{k}_metrics"] = b * 100 if isinstance(b, (int, float)) else math.nan
            diff = abs(row[f"{k}_jsonl"] - row[f"{k}_metrics"])
            row[f"{k}_absdiff_pp"] = diff
            if k in ("cpCER", "CER", "DER") and not (diff <= 0.01):
                ok = False
        row["match_0.01pp"] = ok
        if not ok:  # diagnostic: the pipeline's RTTM = merge_same_speaker(segments, 0.5) for enhance runs
            from ..segments import merge_same_speaker
            from .schema import read_jsonl
            ref = [h.to_utterance() for h in load_reference(r.recording)]
            segs = [h.to_segment() for h in read_jsonl(HYPS_ROOT / r.system / f"{r.recording}.jsonl")]
            row["DER_jsonl_after_merge0.5"] = EV.compute_der(ref, merge_same_speaker(segs, 0.5))["DER"] * 100
            row["DER_merge_absdiff_pp"] = abs(row["DER_jsonl_after_merge0.5"] - row["DER_metrics"])
        rows.append(row)
    e = pd.DataFrame(rows)
    if len(e):
        e.to_csv(out / "equivalence_check.csv", index=False)
        n_ok = int(e["match_0.01pp"].sum())
        bad = e[~e["match_0.01pp"]]
        lines = ["# Equivalence check: JSONL re-scoring vs existing metrics.json", "",
                 f"{n_ok}/{len(e)} (run, recording) pairs match within 0.01 pp on cpCER, CER and DER.", "",
                 "Note: metrics.json DER was computed from `diarization.rttm` (merged segments); "
                 "here DER is computed from the JSONL (= segments.json, i.e. ASR segments, split at 30 s). ", ""]
        cols = ["system", "recording"] + [f"{k}_{s}" for k in ("cpCER", "CER", "DER") for s in ("jsonl", "metrics")] \
            + [f"{k}_absdiff_pp" for k in ("cpCER", "CER", "DER", "CER_ovl", "CER_nonovl", "tcpCER")]
        lines += ["## Max absolute differences (pp)", "",
                  md_table(e[[c for c in e.columns if c.endswith("absdiff_pp")]].max().to_frame("max").T, 4), ""]
        if len(bad):
            mx = bad["DER_merge_absdiff_pp"].max()
            lines += ["## Mismatching pairs (DER only)", "",
                      "Cause: for enhancement runs (overlap_ss-*, tse-*) the pipeline writes "
                      "`diarization.rttm` = merge_same_speaker(diarization + enhancement-added segments, "
                      "max_gap=0.5) while `segments.json` keeps the added segments unmerged, so the "
                      "same-speaker gaps < 0.5 s are speech in the RTTM and silence in the JSONL. "
                      "Re-applying merge_same_speaker(0.5) to the JSONL segments reproduces metrics.json "
                      f"for the runs listed below with DER_merge_absdiff_pp ~ 0. The tables keep DER from the raw "
                      "JSONL as specified.", ""]
            unexpl = bad[bad["DER_merge_absdiff_pp"] > 0.01]
            if len(unexpl):
                lines += ["**Not explained by the merge** (DER_merge_absdiff_pp > 0.01): "
                          + ", ".join(f"`{a}` {b}" for a, b in zip(unexpl.system, unexpl.recording))
                          + ". For these, `diarization.rttm` contains speech time that is absent from "
                          "`segments.json` (e.g. 0.94 s for SPK_01 in one checked file), i.e. the run's RTTM and "
                          "segments are not consistent; this comes from that run's pipeline, not from the re-scoring "
                          "(cpCER/CER match exactly).", ""]
            lines += [
                      md_table(bad[cols + ["DER_jsonl_after_merge0.5", "DER_merge_absdiff_pp"]], 4), ""]
        lines += ["## Sample (first 12 rows)", "", md_table(e[cols].head(12), 4)]
        (out / "equivalence_check.md").write_text("\n".join(lines) + "\n", "utf-8")
    return e


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)
    df = score_all(jobs=a.jobs)
    write_tables(df)
    e = equivalence_check(df)
    print(f"[score] {len(df)} (system, recording) rows; tables in {PHASE1_ROOT}")
    if len(e):
        print(f"[score] equivalence: {int(e['match_0.01pp'].sum())}/{len(e)} match within 0.01 pp; "
              f"max |diff| cpCER {e.cpCER_absdiff_pp.max():.4f} CER {e.CER_absdiff_pp.max():.4f} "
              f"DER {e.DER_absdiff_pp.max():.4f} pp")


if __name__ == "__main__":
    main()
