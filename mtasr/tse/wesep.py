"""WeSep pretrained TSE: BSRNN + (frozen, jointly used) ECAPA-TDNN-512 speaker encoder,
16 kHz, trained on VoxCeleb1 online mixtures (English), from the wesep_2024 branch.

Checkpoint (no token needed; it is hosted on ModelScope, not Hugging Face):
  https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/master/bsrnn_ecapa_vox1.tar.gz
(hard-coded in wesep_2024 `wesep/cli/hub.py`). The master branch README lists official
pretrained models as "Coming soon"; there is no Libri2Mix audio-only checkpoint published.

Code: wesep (branch wesep_2024) and wespeaker @58071902 are cloned under
envs/wesep_src/ and put on sys.path; the deps that matter (torch, torchaudio, yaml) are
already in .venv, so no separate venv is needed. ``silero_vad`` (imported by the wesep
CLI module only) is stubbed. This backend takes an enrollment *waveform* (it runs its own
ECAPA encoder on fbank features of the enrollment audio).
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np

from .base import TSE
from ..data import PROJECT_ROOT

SRC = PROJECT_ROOT / "envs" / "wesep_src"
MODEL_DIR = PROJECT_ROOT / "envs" / "wesep_model"
URL = ("https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/master/"
       "bsrnn_ecapa_vox1.tar.gz")


class WeSepTSE(TSE):
    name = "wesep"
    enroll_kind = "wav"

    def __init__(self, model_dir: str | None = None, device: str = "cuda", max_enroll_s: float = 30.0, **kw):
        import torch
        import yaml
        model_dir = str(model_dir or MODEL_DIR)
        if not (os.path.exists(os.path.join(model_dir, "avg_model.pt"))
                and (SRC / "repo" / "wesep").exists() and (SRC / "wespeaker" / "wespeaker").exists()):
            raise RuntimeError(
                "wesep backend not set up. Run:\n"
                f"  git clone -b wesep_2024 https://github.com/wenet-e2e/wesep.git {SRC}/repo\n"
                f"  git clone https://github.com/wenet-e2e/wespeaker.git {SRC}/wespeaker && "
                f"git -C {SRC}/wespeaker checkout 58071902625ae6b072befda2932a38e9b38d5f26\n"
                f"  mkdir -p {MODEL_DIR} && curl -L {URL} | tar xz -C {MODEL_DIR}")
        for p in (str(SRC / "repo"), str(SRC / "wespeaker")):
            if p not in sys.path:
                sys.path.insert(0, p)
        if "silero_vad" not in sys.modules:  # only used by wesep.cli / wespeaker.cli (VAD)
            stub = types.ModuleType("silero_vad")
            stub.load_silero_vad = lambda *a, **k: None
            stub.get_speech_timestamps = lambda *a, **k: []
            stub.read_audio = lambda *a, **k: None
            sys.modules["silero_vad"] = stub
        from wesep.models import get_model
        from wesep.utils.checkpoint import load_pretrained_model
        cfg = yaml.load(open(os.path.join(model_dir, "config.yaml")), Loader=yaml.FullLoader)
        margs = cfg["model_args"]["tse_model"]
        margs["spk_model_init"] = False
        self.model = get_model(cfg["model"]["tse_model"])(**margs)
        load_pretrained_model(self.model, os.path.join(model_dir, "avg_model.pt"))
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.max_enroll = int(max_enroll_s * 16000)
        self._fb_cache = {}

    def _fbank(self, enroll: np.ndarray):
        import torchaudio.compliance.kaldi as kaldi
        key = (id(enroll), len(enroll))
        if key not in self._fb_cache:
            x = self.torch.from_numpy(np.ascontiguousarray(enroll[:self.max_enroll], dtype=np.float32))[None]
            f = kaldi.fbank(x, num_mel_bins=80, frame_length=25, frame_shift=10, sample_frequency=16000)
            f = f - f.mean(0)
            self._fb_cache = {key: f[None].to(self.device)}  # keep only the latest
        return self._fb_cache[key]

    def extract(self, wav: np.ndarray, enrollment) -> np.ndarray:
        torch = self.torch
        enrollment = np.asarray(enrollment, dtype=np.float32)
        if enrollment.ndim != 1 or len(enrollment) < 16000:
            raise ValueError("wesep needs an enrollment waveform (>= 1 s, 16 kHz)")
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None].to(self.device)
            out = self.model(x, self._fbank(enrollment))
            out = out[0] if isinstance(out, (list, tuple)) else out
            y = out[0, :len(wav)].float().cpu().numpy()
        if len(y) < len(wav):
            y = np.pad(y, (0, len(wav) - len(y)))
        # rescale: least-squares gain against the mixture (model output is scale-free)
        g = float(np.dot(y, wav) / (np.dot(y, y) + 1e-9))
        return y * g if g > 0 else y * (np.sqrt((wav ** 2).mean()) / (np.sqrt((y ** 2).mean()) + 1e-9))
