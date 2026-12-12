"""Stage runners executed with another venv's python (stdlib + that venv only; no main-venv imports).

    envs/nemotron_diar/venv/bin/python -m mtasr.pipeline.venv_stages nemotron \
        --wav <16k mono wav> --key <key> --out <dir> [--threshold 0.5] [--mode offline]

nemotron: runs mtasr.diar.nemotron_run.main() unchanged, with its output root (OUT_ROOT) re-pointed to --out and
its audio loader re-pointed to --wav (same read as nemotron_run.load_wav16: soundfile float32, mono mean).
Writes <out>/rttm/nemotron3/<key>.rttm, <out>/frames/nemotron3/<key>.npz (+ .meta.json).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def nemotron(a):
    import numpy as np
    import soundfile as sf
    import mtasr.diar.nemotron_run as N

    def load_wav16(_rec):
        wav, sr = sf.read(a.wav, dtype="float32", always_2d=False)
        assert sr == 16000, sr
        if wav.ndim == 2:
            wav = wav.mean(1)
        return wav

    N.OUT_ROOT = Path(a.out)
    N.load_wav16 = load_wav16
    sys.argv = ["nemotron_run", "--rec", a.key, "--mode", a.mode, "--threshold", str(a.threshold)]
    N.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nemotron"])
    ap.add_argument("--wav", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--mode", default="offline")
    a = ap.parse_args()
    if a.cmd == "nemotron":
        nemotron(a)


if __name__ == "__main__":
    main()
