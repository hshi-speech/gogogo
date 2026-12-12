from __future__ import annotations

from typing import List

import numpy as np
import soundfile as sf

from ..segments import Segment

SR = 16000


def load_audio(path: str) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    return wav


def slice_segments(wav: np.ndarray, segments: List[Segment]) -> List[np.ndarray]:
    n = len(wav)
    return [wav[max(0, int(round(s.start * SR))):min(n, int(round(s.end * SR)))] for s in segments]


class ASR:
    """Base class. Subclasses load models in __init__ and implement transcribe_arrays."""
    name = "base"

    def transcribe_arrays(self, arrays: List[np.ndarray]) -> List[str]:
        raise NotImplementedError

    def transcribe_segments(self, wav_16k_path: str, segments: List[Segment]) -> List[Segment]:
        wav = load_audio(wav_16k_path)
        arrays = slice_segments(wav, segments)
        # very short slices -> skip
        idx = [i for i, a in enumerate(arrays) if len(a) >= int(0.1 * SR)]
        texts = self.transcribe_arrays([arrays[i] for i in idx]) if idx else []
        out = [Segment(s.start, s.end, s.speaker, "") for s in segments]
        for i, t in zip(idx, texts):
            out[i].text = (t or "").strip()
        return out
