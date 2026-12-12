"""SeACo-Paraformer-large (FunASR), batch inference over pre-cut segments."""
from __future__ import annotations

import re
from typing import List

import numpy as np

from .base import ASR

MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"


def _funasr_batch(model, arrays, batch_size, **gen_kw):
    """Run funasr AutoModel.generate on arrays sorted by length; return texts in input order."""
    order = np.argsort([-len(a) for a in arrays])
    texts = [""] * len(arrays)
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        res = model.generate(input=[arrays[i] for i in ids], batch_size=len(ids),
                             disable_pbar=True, **gen_kw)
        for i, r in zip(ids, res):
            texts[i] = r.get("text", "") if isinstance(r, dict) else str(r)
    return texts


class ParaformerASR(ASR):
    name = "paraformer"

    def __init__(self, model: str = MODEL_ID, device: str = "cuda", batch_size: int = 32, **kw):
        from funasr import AutoModel
        self.batch_size = batch_size
        self.model = AutoModel(model=model, device=device, disable_update=True,
                               disable_pbar=True, log_level="ERROR")

    def transcribe_arrays(self, arrays: List[np.ndarray]) -> List[str]:
        texts = _funasr_batch(self.model, arrays, self.batch_size)
        return [join_cjk(t) for t in texts]


_CJK_SPACE = re.compile(r"(?<=[\u2e80-\u9fff\uff00-\uffef])\s+|\s+(?=[\u2e80-\u9fff\uff00-\uffef])")


def join_cjk(text: str) -> str:
    """Remove spaces adjacent to CJK characters (keep spaces between Latin words)."""
    return _CJK_SPACE.sub("", text or "").strip()
