"""SenseVoiceSmall (FunASR)."""
from __future__ import annotations

from typing import List

import numpy as np

from .base import ASR
from .paraformer import _funasr_batch
from ..textnorm import strip_tags


class SenseVoiceASR(ASR):
    name = "sensevoice"

    def __init__(self, model: str = "iic/SenseVoiceSmall", device: str = "cuda",
                 batch_size: int = 32, language: str = "zh", use_itn: bool = True, **kw):
        from funasr import AutoModel
        self.batch_size, self.language, self.use_itn = batch_size, language, use_itn
        model = _resolve(model)
        self.model = AutoModel(model=model, device=device, disable_update=True,
                               disable_pbar=True, log_level="ERROR")

    def transcribe_arrays(self, arrays: List[np.ndarray]) -> List[str]:
        texts = _funasr_batch(self.model, arrays, self.batch_size,
                              language=self.language, use_itn=self.use_itn)
        return [strip_tags(t).strip() for t in texts]


def _resolve(model: str) -> str:
    """Prefer a complete local copy. The ModelScope download of model.pt is very slow
    (~0.5 MB/s) from this machine, so if the ModelScope cache lacks model.pt we use the
    HuggingFace mirror FunAudioLLM/SenseVoiceSmall (same weights) instead."""
    import os
    if os.path.isdir(model) or model != "iic/SenseVoiceSmall":
        return model
    ms = os.path.expanduser("~/.cache/modelscope/hub/models/iic/SenseVoiceSmall")
    if os.path.exists(os.path.join(ms, "model.pt")):
        return ms
    from huggingface_hub import snapshot_download
    return snapshot_download("FunAudioLLM/SenseVoiceSmall")
