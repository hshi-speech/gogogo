"""SpeechBrain SepFormer trained on Libri2Mix / Libri3Mix (16 kHz version? see note).

speechbrain/sepformer-libri2mix and -libri3mix are trained on 8 kHz LibriMix
(`sample_rate: 8000` in hyperparams). We therefore resample 16k -> 8k, separate, and
resample the streams back to 16 kHz (band-limited to 4 kHz).
"""
from __future__ import annotations

import os

import numpy as np

from .base import ChunkedSeparator


class SepformerSeparator(ChunkedSeparator):
    name = "sepformer"
    source = "speechbrain/sepformer-libri2mix"
    n_streams = 2

    def __init__(self, source: str | None = None, device: str = "cuda", win_s: float = 8.0,
                 ovl_s: float = 1.0, **kw):
        import torch
        import torchaudio
        if not hasattr(torchaudio, "list_audio_backends"):
            # torchaudio>=2.9 removed it; speechbrain 1.0.x calls it at import time.
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.separation import SepformerSeparation
        self.torch, self.torchaudio = torch, torchaudio
        self.win_s, self.ovl_s = win_s, ovl_s
        src = source or self.source
        dev = device if torch.cuda.is_available() else "cpu"
        savedir = os.path.expanduser(f"~/.cache/speechbrain/{src.split('/')[-1]}")
        self.model = SepformerSeparation.from_hparams(source=src, savedir=savedir,
                                                      run_opts={"device": dev})
        self.model_sr = int(self.model.hparams.sample_rate)
        self.device = torch.device(dev)

    def _separate_window(self, wav: np.ndarray) -> np.ndarray:
        torch, F = self.torch, self.torchaudio.functional
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None].to(self.device)
            if self.model_sr != 16000:
                x = F.resample(x, 16000, self.model_sr)
            est = self.model.separate_batch(x)  # [1, t, K]
            est = est[0].T  # [K, t]
            if self.model_sr != 16000:
                est = F.resample(est, self.model_sr, 16000)
            est = est[:, :len(wav)]
            if est.shape[1] < len(wav):
                est = torch.nn.functional.pad(est, (0, len(wav) - est.shape[1]))
            return est.float().cpu().numpy()


class SepformerLibri2Mix(SepformerSeparator):
    name = "sepformer_libri2mix"
    source = "speechbrain/sepformer-libri2mix"
    n_streams = 2


class SepformerLibri3Mix(SepformerSeparator):
    name = "sepformer_libri3mix"
    source = "speechbrain/sepformer-libri3mix"
    n_streams = 3
