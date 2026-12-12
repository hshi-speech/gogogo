"""Speech separation (SS) backends. Baseline uses NoSeparation.

Contract:
  separate_array(wav, sr=16000) -> np.ndarray [n_streams, T]   (inputs up to ~30 s)
  separate(wav_16k_path, out_dir) -> list of 16 kHz wav paths  (file-level, used by
                                     the pipeline's --separator pre-processing hook)
Model backends subclass ``ChunkedSeparator`` and only implement ``_separate_window``
(one <= 8 s window -> [K, t]); chunking/permutation/stitching lives in chunking.py.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np

SR = 16000


class Separator:
    name = "base"
    n_streams = 1

    def separate_array(self, wav: np.ndarray, sr: int = SR) -> np.ndarray:
        raise NotImplementedError

    def separate(self, wav_16k_path: str, out_dir: str | None = None) -> List[str]:
        """Return a list of 16 kHz mono wav paths (one per output stream)."""
        import soundfile as sf
        wav, sr = sf.read(str(wav_16k_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        est = self.separate_array(wav, sr)
        out_dir = out_dir or os.path.dirname(os.path.abspath(wav_16k_path))
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(wav_16k_path))[0]
        paths = []
        for k, s in enumerate(est):
            p = os.path.join(out_dir, f"{stem}_s{k}.wav")
            sf.write(p, s, sr)
            paths.append(p)
        return paths


class NoSeparation(Separator):
    name = "none"

    def __init__(self, **kw):
        pass

    def separate_array(self, wav: np.ndarray, sr: int = SR) -> np.ndarray:
        return np.asarray(wav, dtype=np.float32)[None]

    def separate(self, wav_16k_path: str, out_dir: str | None = None) -> List[str]:
        return [str(wav_16k_path)]


class ChunkedSeparator(Separator):
    """Base for neural SS models: windows <= win_s with ovl_s overlap (see chunking.py)."""
    win_s = 8.0
    ovl_s = 1.0

    def _separate_window(self, wav: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def separate_array(self, wav: np.ndarray, sr: int = SR) -> np.ndarray:
        from .chunking import separate_chunked
        if sr != SR:
            raise ValueError(f"{self.name} expects {SR} Hz input, got {sr}")
        return separate_chunked(self._separate_window, wav, sr, self.win_s, self.ovl_s)
