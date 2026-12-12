"""separator -> diarizer -> segment post-processing -> ASR -> outputs."""
from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

from .segments import Segment, postprocess, sort_segments

log = logging.getLogger("mtasr")


def fmt_ts(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def write_rttm(segs: List[Segment], path: Path, file_id: str):
    with open(path, "w", encoding="utf-8") as f:
        for s in sort_segments(segs):
            f.write(f"SPEAKER {file_id} 1 {s.start:.3f} {s.dur:.3f} <NA> <NA> {s.speaker} <NA> <NA>\n")


def read_rttm(path: Path) -> List[Segment]:
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            st, du = float(p[3]), float(p[4])
            out.append(Segment(st, st + du, p[7]))
    return out


def write_outputs(out_dir: Path, file_id: str, merged: List[Segment], asr_segs: List[Segment],
                  meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rttm(merged, out_dir / "diarization.rttm", file_id)
    asr_segs = sort_segments(asr_segs)
    (out_dir / "segments.json").write_text(
        json.dumps([s.to_dict() for s in asr_segs], ensure_ascii=False, indent=1), "utf-8")
    with open(out_dir / "transcript_timeline.txt", "w", encoding="utf-8") as f:
        for s in asr_segs:
            if s.text:
                f.write(f"[{fmt_ts(s.start)} - {fmt_ts(s.end)}] {s.speaker}: {s.text}\n")
    by_spk = OrderedDict()
    for s in asr_segs:
        by_spk.setdefault(s.speaker, []).append(s)
    with open(out_dir / "transcript_by_speaker.md", "w", encoding="utf-8") as f:
        f.write(f"# {file_id} — transcript by speaker\n\n")
        f.write(f"diarizer=`{meta.get('diarizer')}` asr=`{meta.get('asr')}` "
                f"separator=`{meta.get('separator')}` num_speakers=`{meta.get('num_speakers_mode', 'auto')}`"
                f" ({len(by_spk)} hypothesized speakers)\n\n")
        for spk in sorted(by_spk):
            lst = by_spk[spk]
            tot = sum(s.dur for s in lst)
            f.write(f"## {spk}  ({len(lst)} segments, {tot:.1f} s)\n\n")
            for s in lst:
                if s.text:
                    f.write(f"- [{fmt_ts(s.start)} - {fmt_ts(s.end)}] {s.text}\n")
            f.write("\n")
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")


def run(audio: str, diarizer, asr, separator, out_dir, num_speakers: Optional[int] = None,
        file_id: Optional[str] = None, seg_cfg: Optional[dict] = None, meta: Optional[dict] = None,
        enhancer=None):
    out_dir = Path(out_dir)
    file_id = file_id or Path(audio).stem
    seg_cfg = seg_cfg or {}
    meta = dict(meta or {})
    t0 = time.time()
    streams = separator.separate(str(audio), out_dir=str(out_dir / "streams"))
    t_sep = time.time() - t0

    merged_all, asr_all, t_diar, t_asr = [], [], 0.0, 0.0
    t_enh, enh_logs = 0.0, []
    for k, stream in enumerate(streams):
        t0 = time.time()
        raw = diarizer.diarize(stream, num_speakers=num_speakers)
        t_diar += time.time() - t0
        if len(streams) > 1:
            raw = [Segment(s.start, s.end, f"s{k}_{s.speaker}") for s in raw]
        merged, to_asr = postprocess(raw, **seg_cfg)
        if enhancer is not None:
            # SS / TSE enhancement between diarization and ASR (see mtasr/enhance.py)
            from .asr.base import load_audio
            from .segments import merge_same_speaker
            wav = load_audio(stream)
            out_dir.mkdir(parents=True, exist_ok=True)
            write_rttm(merged, out_dir / "diarization_orig.rttm", file_id)  # before enhancement
            if hasattr(enhancer, "set_context"):  # per-file context (tse_overlap loads cached rttms)
                enhancer.set_context(file_id=file_id, audio=str(stream))
            to_asr, added, elog = enhancer.apply(wav, merged, to_asr, asr)
            # final hypothesis for DER = diarization + segments added by enhancement
            merged = merge_same_speaker(merged + added, seg_cfg.get("max_gap", 0.5))
            t_enh += elog["time_enhance_s"]
            t_asr += elog["time_asr_s"]
            enh_logs.append(elog)
        elif getattr(diarizer, "separated_asr", False):
            # joint diarization + separation (PixIT): ASR on each speaker's separated source
            t0 = time.time()
            to_asr = diarizer.transcribe_separated(stream, to_asr, asr)
            t_asr += time.time() - t0
        else:
            t0 = time.time()
            to_asr = asr.transcribe_segments(stream, to_asr)
            t_asr += time.time() - t0
        merged_all += merged
        asr_all += to_asr
    # consistent SPK_xx labels across rttm and transcripts
    mapping = {}
    for s in sort_segments(merged_all):
        if not s.speaker.startswith("SPK_new_"):
            mapping.setdefault(s.speaker, f"SPK_{len(mapping) + 1:02d}")
    for s in sort_segments(merged_all):  # speakers created by enhancement keep their name
        mapping.setdefault(s.speaker, s.speaker)
    merged_all = [Segment(s.start, s.end, mapping[s.speaker]) for s in merged_all]
    asr_all = [Segment(s.start, s.end, mapping[s.speaker], s.text) for s in asr_all]

    meta.update(file_id=file_id, audio=str(audio), num_speakers=num_speakers,
                n_streams=len(streams), n_hyp_speakers=len(mapping),
                n_segments_merged=len(merged_all), n_segments_asr=len(asr_all),
                time_separation_s=round(t_sep, 2), time_diarization_s=round(t_diar, 2),
                time_asr_s=round(t_asr, 2))
    if getattr(diarizer, "last_info", None):  # e.g. PixIT chunking / column<->label check
        meta["diarizer_info"] = diarizer.last_info
    if enhancer is not None:
        meta["time_enhance_s"] = round(t_enh, 2)
        meta["time_total_s"] = round(t_sep + t_diar + t_enh + t_asr, 2)
        for el in enh_logs:  # map internal labels to SPK_xx in the log
            el["attributed_per_speaker"] = {mapping.get(k, k): v for k, v in el["attributed_per_speaker"].items()}
            el["enrollment"] = {mapping.get(k, k): v for k, v in el["enrollment"].items()}
            el["enrollment_cosine"] = {mapping.get(a, a): {mapping.get(b, b): x for b, x in row.items()}
                                       for a, row in el["enrollment_cosine"].items()}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "enhance_log.json").write_text(
            json.dumps(enh_logs[0] if len(enh_logs) == 1 else enh_logs, ensure_ascii=False, indent=1), "utf-8")
        orig = out_dir / "diarization_orig.rttm"
        if orig.exists():  # relabel to SPK_xx as well
            segs = [Segment(s.start, s.end, mapping.get(s.speaker, s.speaker)) for s in read_rttm(orig)]
            write_rttm(segs, orig, file_id)
    write_outputs(out_dir, file_id, merged_all, asr_all, meta)
    log.info("%s: %d hyp spk, %d segs, diar %.1fs, asr %.1fs", file_id, len(mapping),
             len(asr_all), t_diar, t_asr)
    return meta
