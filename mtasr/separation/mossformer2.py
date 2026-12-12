"""MossFormer2_SS_16K (ClearerVoice-Studio, 2 speakers, 16 kHz, trained on WSJ0-2mix-style data).

`clearvoice` is installed with --no-deps (its requirements would replace torch); we
build the network directly and load weights from HF `alibabasglab/MossFormer2_SS_16K`.
"""
from __future__ import annotations

import os
from argparse import Namespace

import numpy as np

from .base import ChunkedSeparator


class MossFormer2SS16K(ChunkedSeparator):
    name = "mossformer2_ss16k"
    n_streams = 2

    def __init__(self, device: str = "cuda", win_s: float = 8.0, ovl_s: float = 1.0, **kw):
        import torch
        import yaml
        import clearvoice
        from huggingface_hub import snapshot_download
        from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
        self.torch = torch
        self.win_s, self.ovl_s = win_s, ovl_s
        cfg_p = os.path.join(os.path.dirname(clearvoice.__file__), "config/inference/MossFormer2_SS_16K.yaml")
        args = Namespace(**yaml.safe_load(open(cfg_p)))
        self.model = MossFormer2_SS_16K(args).model
        ckdir = snapshot_download("alibabasglab/MossFormer2_SS_16K")
        best = open(os.path.join(ckdir, "last_best_checkpoint")).readline().strip()
        ck = torch.load(os.path.join(ckdir, best), map_location="cpu")
        sd = ck.get("model", ck)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"MossFormer2_SS_16K: missing keys {missing[:5]}...")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def _separate_window(self, wav: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None].to(self.device)
            outs = self.model(x)
            return np.stack([o[0, :len(wav)].float().cpu().numpy() for o in outs])
