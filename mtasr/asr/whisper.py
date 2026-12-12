"""faster-whisper large-v3 (CTranslate2, fp16 on GPU)."""
from __future__ import annotations

import re
from typing import List

import numpy as np

from .base import ASR

# Well-known Whisper hallucinations on Chinese audio (YouTube-subtitle artifacts).
# A decoded segment matching any of these is dropped.
_HALLUCINATION_RE = re.compile(
    r"明镜|点点栏目|点赞|订阅|转发|打赏|字幕|MING\s*PAO|谢谢观看|感谢观看|请不吝|Amara|中文字幕|普通话的句子|普通话|优优独播剧场|YoYo Television",
    re.I)
# Collapse a unit (1-8 chars, optionally followed by punctuation) repeated more than 4 times.
_REPEAT_RE = re.compile(r"((.{1,8}?)[,，。、 ]?)\1{4,}")


def clean_whisper_text(text: str) -> str:
    text = (text or "").strip()
    if _HALLUCINATION_RE.search(text):
        return ""
    return _REPEAT_RE.sub(lambda m: m.group(1) * 4, text)


class WhisperASR(ASR):
    name = "whisper_large_v3"

    def __init__(self, model: str = "large-v3", device: str = "cuda", compute_type: str = "float16",
                 language: str = "zh", beam_size: int = 5,
                 initial_prompt: str = "以下是普通话的句子。", filter_hallucinations: bool = True, **kw):
        import mtasr  # noqa: F401  (preloads cuDNN/cuBLAS for ctranslate2)
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.filter = filter_hallucinations
        self.kw = dict(language=language, beam_size=beam_size, condition_on_previous_text=False,
                       vad_filter=False, initial_prompt=initial_prompt, without_timestamps=True)

    def transcribe_arrays(self, arrays: List[np.ndarray]) -> List[str]:
        out = []
        for a in arrays:
            segs, _ = self.model.transcribe(a.astype(np.float32), **self.kw)
            if self.filter:
                text = "".join(clean_whisper_text(s.text) for s in segs)
            else:
                text = "".join(s.text for s in segs)
            out.append(text.strip())
        return out
