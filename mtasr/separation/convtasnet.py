"""Asteroid ConvTasNet trained on Libri2Mix sep_clean at 16 kHz (JorisCos/ConvTasNet_Libri2Mix_sepclean_16k).

asteroid 0.7.0 is installed with --no-deps: its pinned torchmetrics==0.11.4 would
downgrade the torchmetrics used by pyannote.audio; the remaining deps (asteroid-filterbanks,
pytorch-lightning, huggingface_hub) are already in .venv.
"""
from __future__ import annotations

import numpy as np

from .base import ChunkedSeparator


class ConvTasNetLibri2Mix16k(ChunkedSeparator):
    name = "convtasnet_libri2mix16k"
    n_streams = 2

    def __init__(self, model: str = "JorisCos/ConvTasNet_Libri2Mix_sepclean_16k", device: str = "cuda",
                 win_s: float = 8.0, ovl_s: float = 1.0, **kw):
        import torch
        from asteroid.models import ConvTasNet
        self.torch = torch
        self.win_s, self.ovl_s = win_s, ovl_s
        self.model = ConvTasNet.from_pretrained(model)
        # The checkpoint was trained on 16 kHz Libri2Mix (see the model card), but its saved
        # model_args predate asteroid's `sample_rate` field, so the attribute defaults to 8000.
        self.model.sample_rate = 16000
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def _separate_window(self, wav: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None].to(self.device)
            est = self.model(x)[0]  # [K, t]
            return est[:, :len(wav)].float().cpu().numpy()
