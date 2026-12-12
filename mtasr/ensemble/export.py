"""Export results/<run>/<session>_<device>/segments.json -> hyps/<run>/<session>_<device>.jsonl,
and data/refs/<key>.json -> hyps/reference/<key>.jsonl.

Raw segments are preserved exactly (no merging, no filtering, overlapping segments and short
backchannels kept, text as stored). Idempotent: a jsonl is rewritten only when its source changed
(mtime/size fingerprint stored in hyps/<run>/_export_meta.json). Never writes into
hyps/<EXTERNAL_HYPS>/ (written by other agents/tools).

    python -m mtasr.ensemble.export [--force]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from ..data import REF_ROOT
from .schema import (HYPS_ROOT, RESULTS_ROOT, REFERENCE, EXTERNAL_HYPS, RESULT_ALIASES, Hyp,
                     write_jsonl, split_recording)

# Model ids used by each registered component, taken from the mtasr source code
# (mtasr/asr/*.py, mtasr/diarization/*.py, mtasr/separation/*.py, mtasr/tse/*.py).
COMPONENT_MODELS = {
    "funasr_campplus": [("modelscope", "iic/speech_campplus_speaker-diarization_common")],
    "pyannote31": [("hf", "pyannote/speaker-diarization-3.1")],
    "pyannote_community1": [("hf", "pyannote/speaker-diarization-community-1")],
    "pyannote_community1_exclusive": [("hf", "pyannote/speaker-diarization-community-1")],
    "pixit": [("hf", "pyannote/speech-separation-ami-1.0")],
    "embcluster": [("modelscope", "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch")],
    "oracle": [],
    "paraformer": [("modelscope", "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")],
    "sensevoice": [("modelscope", "iic/SenseVoiceSmall")],
    "whisper_large_v3": [("hf", "Systran/faster-whisper-large-v3")],
    "none": [],
    "mossformer2_ss16k": [("hf", "alibabasglab/MossFormer2_SS_16K")],
    "sepformer_libri2mix": [("hf", "speechbrain/sepformer-libri2mix")],
    "sepformer_libri3mix": [("hf", "speechbrain/sepformer-libri3mix")],
    "convtasnet_libri2mix16k": [("hf", "JorisCos/ConvTasNet_Libri2Mix_sepclean_16k")],
    "wesep": [("local", "envs/wesep_model/bsrnn_ecapa_vox1")],
    "ss_select": [],
    # speaker embedders used by embcluster (diarizer_info.embedder)
    "eres2netv2_zh": [("modelscope", "iic/speech_eres2netv2_sv_zh-cn_16k-common")],
    "campplus_zh": [("modelscope", "iic/speech_campplus_sv_zh-cn_16k-common")],
}


def _hf_revision(repo: str) -> Optional[str]:
    p = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    try:
        return p.read_text().strip() or None
    except OSError:
        return None


def _ms_revision(repo: str) -> Optional[str]:
    p = Path.home() / ".cache/modelscope/hub/models" / repo / ".mv"
    try:
        return p.read_text().strip() or None
    except OSError:
        return None


def _models_for(*names) -> list:
    out = []
    for n in names:
        for hub, repo in COMPONENT_MODELS.get(n or "", []):
            rev = _hf_revision(repo) if hub == "hf" else _ms_revision(repo) if hub == "modelscope" else None
            out.append({"component": n, "hub": hub, "model_id": repo,
                        "revision": rev, "revision_source": "local hub cache (current, not "
                        "necessarily the one used at run time)" if rev else None})
    return out


def provenance(run_dir: Path, rec_dir: Path) -> dict:
    cfg, meta = {}, {}
    try:
        cfg = json.loads((run_dir / "config.json").read_text("utf-8"))
    except Exception:
        pass
    try:
        meta = json.loads((rec_dir / "run_meta.json").read_text("utf-8"))
    except Exception:
        pass

    def name(k):
        v = cfg.get(k)
        if isinstance(v, dict):
            return v.get("name")
        return v if v is not None else meta.get(k)
    enh = cfg.get("enhance") or meta.get("enhance")
    dinfo = meta.get("diarizer_info") or {}
    comps = [name("diarizer"), name("asr"), name("separator")]
    if isinstance(enh, dict):
        comps += [enh.get("separator"), enh.get("tse")]
    if isinstance(dinfo, dict) and dinfo.get("embedder"):
        comps.append(dinfo["embedder"])
    return {
        "run_name": run_dir.name,
        "diarizer": name("diarizer"), "asr": name("asr"), "separator": name("separator"),
        "diarizer_kwargs": (cfg.get("diarizer") or {}).get("kwargs") if isinstance(cfg.get("diarizer"), dict) else None,
        "asr_kwargs": (cfg.get("asr") or {}).get("kwargs") if isinstance(cfg.get("asr"), dict) else None,
        "enhance": enh if enh else None,
        "num_speakers_mode": meta.get("num_speakers_mode", cfg.get("num_speakers")),
        "segments_cfg": cfg.get("segments"),
        "diarizer_info": {k: v for k, v in dinfo.items() if not isinstance(v, (list, dict))} or None,
        "models": _models_for(*comps) or None,
        "source": str(rec_dir / "segments.json"),
    }


def _fingerprint(p: Path) -> list:
    st = p.stat()
    return [st.st_size, int(st.st_mtime_ns)]


def export_run(run_dir: Path, out_root: Path = HYPS_ROOT, force=False) -> dict:
    run = run_dir.name
    if run in EXTERNAL_HYPS:
        return {"run": run, "skipped": "external hyps name"}
    alias = RESULT_ALIASES.get(run)
    if alias and (out_root / alias).exists() and any((out_root / alias).glob("*.jsonl")):
        return {"run": run, "skipped": f"external hyps/{alias}/ exists"}
    out_dir = out_root / run
    meta_p = out_dir / "_export_meta.json"
    old = {}
    if meta_p.exists():
        try:
            old = json.loads(meta_p.read_text("utf-8"))
        except Exception:
            old = {}
    new_meta, n_written, n_skipped, errors = {}, 0, 0, []
    for rec_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        seg_p = rec_dir / "segments.json"
        if not seg_p.exists() or "_" not in rec_dir.name:
            continue
        key = rec_dir.name
        fp = _fingerprint(seg_p)
        out_p = out_dir / f"{key}.jsonl"
        if not force and old.get(key) == fp and out_p.exists():
            new_meta[key] = fp
            n_skipped += 1
            continue
        try:
            segs = json.loads(seg_p.read_text("utf-8"))
        except Exception as ex:  # being written concurrently
            errors.append(f"{seg_p}: {ex!r}")
            continue
        sess, dev = split_recording(key)
        prov = provenance(run_dir, rec_dir)
        hyps = [Hyp(sess, dev, str(s["speaker"]), float(s["start"]), float(s["end"]), s.get("text"),
                    s.get("confidence"), run, prov) for s in segs]
        write_jsonl(hyps, out_p)
        new_meta[key] = fp
        n_written += 1
    if new_meta:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(new_meta, indent=1), "utf-8")
    return {"run": run, "written": n_written, "unchanged": n_skipped, "errors": errors}


def export_references(out_root: Path = HYPS_ROOT) -> int:
    n = 0
    for p in sorted(REF_ROOT.glob("*.json")):
        d = json.loads(p.read_text("utf-8"))
        sess, dev = split_recording(p.stem)
        prov = {"run_name": REFERENCE, "source": str(p), "textgrid": d.get("textgrid")}
        hyps = [Hyp(sess, dev, u["speaker"], float(u["start"]), float(u["end"]), u["text"], None,
                    REFERENCE, prov) for u in d["utterances"]]
        write_jsonl(hyps, out_root / REFERENCE / f"{p.stem}.jsonl")
        n += 1
    return n


def export_all(results_root: Path = RESULTS_ROOT, out_root: Path = HYPS_ROOT, force=False):
    out_root.mkdir(parents=True, exist_ok=True)
    n_ref = export_references(out_root)
    print(f"[export] references: {n_ref} recordings -> {out_root / REFERENCE}")
    reports = []
    for run_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if run_dir.name == "phase1" or not any(run_dir.glob("*/segments.json")):
            continue
        r = export_run(run_dir, out_root, force)
        reports.append(r)
        msg = r.get("skipped") or f"written {r['written']}, unchanged {r['unchanged']}"
        print(f"[export] {r['run']}: {msg}")
        for e in r.get("errors", []):
            print(f"[export]   ERROR {e}")
    ext = [d.name for d in out_root.iterdir() if d.is_dir() and d.name in EXTERNAL_HYPS]
    print(f"[export] external hyps dirs present (read, not written): {ext or 'none'}")
    return reports


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    export_all(force=a.force)


if __name__ == "__main__":
    main()
