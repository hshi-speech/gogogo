"""Target speaker extraction (TSE) backends.

Contract: ``extract(wav, enrollment) -> np.ndarray [T]`` where ``enrollment`` is either a
CAM++ embedding (1-D, 192) or an enrollment waveform, depending on ``enroll_kind``
("embedding" or "wav"). ``extract_many(wav, enrollments: dict) -> dict`` extracts
several targets from the same mixture; backends override it when they can share work
(e.g. ss_select runs the separator once per mixture).
"""
from __future__ import annotations

from typing import Dict

import numpy as np


class TSE:
    name = "base"
    enroll_kind = "embedding"  # or "wav"

    def extract(self, wav: np.ndarray, enrollment) -> np.ndarray:
        raise NotImplementedError

    def extract_many(self, wav: np.ndarray, enrollments: Dict[str, object]) -> Dict[str, np.ndarray]:
        return {k: self.extract(wav, e) for k, e in enrollments.items()}
