"""Phase 2 / C3: cascade pyannote_community1_exclusive + paraformer on a cached front-end view.

The existing CLI accepts wav paths (file_id = stem), so the view wavs are symlinked as
data/frontend/<view>/_keyed/<session>_<device>.wav; the run lands in
results/pyc1ex__paraformer__fe-<view>/<key>/ and is converted to hyps/pyc1ex__paraformer__fe-<view>/<key>.jsonl.
Config = configs/baseline.yaml with diarizer pyannote_community1_exclusive (as the phase-1 cascade run).

    .venv/bin/python scripts/run_cascade_frontend.py frcrn_se16k mossformer2_se48k
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtasr.ensemble.schema import Hyp, write_jsonl, recordings  # noqa

for view in sys.argv[1:]:
    name = f"pyc1ex__paraformer__fe-{view}"
    kd = ROOT / "data" / "frontend" / view / "_keyed"
    kd.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in recordings():
        s, d = k.rsplit("_", 1)
        src = ROOT / "data" / "frontend" / view / s / f"{d}.wav"
        dst = kd / f"{k}.wav"
        if not dst.exists():
            dst.symlink_to(src)
        if not (ROOT / "results" / name / k / "segments.json").exists():
            paths.append(str(dst))
    if paths:
        subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "mtasr.cli", "run", *paths, "--config",
                        str(ROOT / "configs/baseline.yaml"), "--diarizer", "pyannote_community1_exclusive",
                        "--asr", "paraformer", "--run-name", name], check=True, cwd=ROOT)
    for k in recordings():
        s, d = k.rsplit("_", 1)
        rd = ROOT / "results" / name / k
        if not (rd / "segments.json").exists():
            print("missing", rd)
            continue
        meta = json.loads((rd / "run_meta.json").read_text()) if (rd / "run_meta.json").exists() else {}
        fe = json.loads((ROOT / "data/frontend" / view / s / f"{d}.meta.json").read_text())
        prov = {"run_name": name, "diarizer": "pyannote_community1_exclusive", "asr": "paraformer",
                "separator": "none", "frontend": {"view": view, "params": fe.get("params")},
                "audio": meta.get("audio"), "segments_cfg": {"max_gap": 0.5, "max_len": 30.0, "min_len": 0.2}}
        segs = json.loads((rd / "segments.json").read_text())
        write_jsonl([Hyp(s, d, x["speaker"], x["start"], x["end"], x["text"], None, name, prov) for x in segs],
                    ROOT / "hyps" / name / f"{k}.jsonl")
    print("done", name)
