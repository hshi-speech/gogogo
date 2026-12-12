"""NOTSOFAR-1 single-channel Conformer CSS worker (R11-A).

Runs under envs/notsofar/venv (NOT the main .venv). Standalone: no mtasr imports.

    envs/notsofar/venv/bin/python -m mtasr.frontend.css_sc --rec 20260909-1_D1

Input : data/ear1_16k/<session>/<dev>.wav (16 kHz mono)
Output: data/frontend/css_sc/<rec>/stream{0,1,2}.wav (16 kHz) + meta.json

Uses the NOTSOFAR baseline `separate_and_stitch` with the default CssCfg
(3 s segments, 1.5 s hop, mask stitching, activity th 0.4, sc_mask_floor -inf).
Checkpoint: HF dataset microsoft/NOTSOFAR, css-models/notsofar/conformer1.0/sc/
model_iter_0458000.pt (sha256 036c1701...), loaded with weights_only=True and an
explicit allow-list of the config dataclasses pickled into it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "envs" / "notsofar" / "src"
MODEL_DIR = ROOT / "envs" / "notsofar" / "models" / "sc"
IN16 = ROOT / "data" / "ear1_16k"
OUT = ROOT / "data" / "frontend" / "css_sc"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402


def load_model():
    from css.training.train import TrainCfg, get_model
    from utils.conf import load_yaml_to_dataclass
    import css.training.schedulers as sch
    import css.training.conformer_wrapper as cw
    import css.training.train as tr
    import dataclasses

    cfg = load_yaml_to_dataclass(str(MODEL_DIR / "config.yaml"), TrainCfg)
    sep = get_model(cfg)
    allowed = [obj for mod in (sch, cw, tr) for obj in vars(mod).values()
               if isinstance(obj, type) and dataclasses.is_dataclass(obj)]
    ckpt_path = next(MODEL_DIR.glob("*.pt"))
    try:
        with torch.serialization.safe_globals(allowed):
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception as e:  # report what else is pickled rather than silently unpickling
        raise RuntimeError(f"weights_only load failed: {e}")
    sd = {k[len("module."):]: v for k, v in ck["model"].items() if k.startswith("module.")}
    sep.load_state_dict(sd)
    return sep, str(ckpt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True, help="<session>_<device>, e.g. 20260909-1_D1")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    session, device = a.rec.rsplit("_", 1)
    od = OUT / a.rec
    if (od / "meta.json").exists() and not a.force:
        print(f"[css_sc] {a.rec} cached"); return
    od.mkdir(parents=True, exist_ok=True)

    from css.css import CssCfg, separate_and_stitch
    cfg = CssCfg(show_progressbar=False)
    x, sr = sf.read(str(IN16 / session / f"{device}.wav"), dtype="float32")
    assert sr == 16000 and x.ndim == 1
    sep, ckpt = load_model()
    sep.eval()
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    wavs, side = separate_and_stitch(x[None, :, None], sep, sr, dev, cfg)
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    act = side["activity_final"][0].numpy()  # [T, 3] after dilate/erode, frame hop 256
    for i, w in enumerate(wavs):
        w = w[: len(x)]
        if len(w) < len(x):
            w = np.pad(w, (0, len(x) - len(w)))
        sf.write(str(od / f"stream{i}.wav"), w.astype(np.float32), sr, subtype="FLOAT")
    np.savez_compressed(od / "activity.npz", activity=act.astype(np.uint8), hop_s=256 / sr)
    meta = dict(rec=a.rec, input=str(IN16 / session / f"{device}.wav"), checkpoint=ckpt,
                cfg={k: (v if not isinstance(v, float) or np.isfinite(v) else str(v))
                     for k, v in vars(cfg).items()},
                wall_s=round(wall, 1), audio_s=round(len(x) / sr, 1),
                peak_gpu_alloc_gib=round(peak, 3),
                stream_active_frac=[float(act[:, i].mean()) for i in range(act.shape[1])],
                torch=torch.__version__)
    (od / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[css_sc] {a.rec} wall {wall:.1f}s peak {peak:.2f} GiB active {meta['stream_active_frac']}")


if __name__ == "__main__":
    main()
