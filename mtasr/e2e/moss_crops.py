"""MOSS-Transcribe-Diarize on a list of 16 kHz crops -> plain text per crop (R13-A voter).

Thin wrapper around `mtasr.e2e.moss_transcribe` (unchanged): same model id / revision / dtype / attention, official
default prompt and official `generate_transcription` (greedy).  Each crop is decoded on its own; the output's
timestamps ("[1.23]") and speaker tags ("[S01]") are stripped and ALL speakers' text is concatenated in output order
(no speaker selection).  A length guard `--max-new-tokens` (default 512; crops are <= 17 s, ~100 chars) is recorded
per crop (hit_cap).  Runs in envs/moss/venv.

    HF_HUB_OFFLINE=1 envs/moss/venv/bin/python -m mtasr.e2e.moss_crops --in spec.json --out out.json

spec.json / out.json follow `mtasr/ensemble/clean_seg_workers/common_io.py`:
  in  {"pad": 0, "items": [{"id", "wav", "start", "end"}]}   (a crop equal to the whole file is passed as the path)
  out {"items": [{"id", "text", "confidence": {"raw", "n_tok", "hit_cap"}}], "meta": {...}}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.e2e import moss_transcribe as MT  # noqa: E402

SR = 16000
_TAG = re.compile(r"\[[^\[\]]*\]")


def strip(raw: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", raw or "")).strip()


def local_revision():
    snap = Path.home() / ".cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Transcribe-Diarize/snapshots"
    s = sorted(p.name for p in snap.iterdir()) if snap.exists() else []
    return s[-1] if len(s) == 1 else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    import soundfile as sf
    import torch
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
    spec = json.loads(Path(a.inp).read_text("utf-8"))
    items = spec["items"][: a.limit] if a.limit else spec["items"]
    pad = float(spec.get("pad", 0.0))
    revision = local_revision() or MT.hf_revision(MT.MODEL_ID)
    t0 = time.time()
    model, processor, dtype = MT.load_model(a.dtype, a.attn, revision)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    tmp = Path(tempfile.mkdtemp(prefix="moss_crops_"))
    ids, texts, confs = [], [], []
    n_cap, audio_s = 0, 0.0
    t1 = time.time()
    for it in items:
        info = sf.info(it["wav"])
        assert info.samplerate == SR, it
        s, e = max(0.0, it["start"] - pad), min(info.frames / SR, it["end"] + pad)
        audio_s += e - s
        if s <= 1e-3 and e >= info.frames / SR - 1e-3:
            src = it["wav"]
        else:
            x, _ = sf.read(it["wav"], dtype="float32", start=int(round(s * SR)), stop=int(round(e * SR)))
            src = str(tmp / f"{it['id']}.wav")
            sf.write(src, x, SR)
        if e - s < 0.1:
            raw, n = "", 0
        else:
            res = MT.transcribe(model, processor, dtype, src, DEFAULT_PROMPT, a.max_new_tokens)
            raw, n = res["text"], int(res["generated_tokens"])
        hit = n >= a.max_new_tokens
        n_cap += hit
        ids.append(it["id"])
        texts.append(strip(raw))
        confs.append({"raw": raw, "n_tok": n, "hit_cap": hit})
    wall = time.time() - t1
    meta = {"model": MT.MODEL_ID, "revision": revision, "dtype": a.dtype, "attn": a.attn, "decoding": "greedy "
            "(official generate_transcription)", "prompt": DEFAULT_PROMPT, "max_new_tokens": a.max_new_tokens,
            "postproc": "timestamps + speaker tags stripped, all speakers concatenated", "load_s": round(load_s, 1),
            "wall_s": round(wall, 1), "audio_s": round(audio_s, 1), "n_hit_cap": n_cap,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": pad}
    items_out = [{"id": i, "text": t, "confidence": c} for i, t, c in zip(ids, texts, confs)]
    Path(a.out).write_text(json.dumps({"items": items_out, "meta": meta}, ensure_ascii=False), "utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
