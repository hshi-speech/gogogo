"""Generic TSE surrogate: run an SS backend, embed each stream with CAM++, return the
stream whose embedding has the highest cosine to the target enrollment embedding.
``extract_many`` separates the mixture once and selects per target."""
from __future__ import annotations

from typing import Dict

import numpy as np

from .base import TSE
from ..speaker.embedding import cosine


class SSSelectTSE(TSE):
    name = "ss_select"
    enroll_kind = "embedding"

    def __init__(self, separator: str = "mossformer2_ss16k", embedder=None, separator_kwargs=None, **kw):
        from .. import registry
        from ..speaker.embedding import SpeakerEmbedder
        self.separator_name = separator
        self.sep = registry.build("separator", separator, **(separator_kwargs or {}))
        self.embedder = embedder or SpeakerEmbedder()

    def separate_and_embed(self, wav: np.ndarray):
        streams = self.sep.separate_array(wav)
        return streams, self.embedder.embed(list(streams))

    def extract(self, wav: np.ndarray, enrollment) -> np.ndarray:
        streams, E = self.separate_and_embed(wav)
        return streams[int(np.argmax(cosine(E, np.asarray(enrollment)[None])[:, 0]))]

    def extract_many(self, wav: np.ndarray, enrollments: Dict[str, object]) -> Dict[str, np.ndarray]:
        streams, E = self.separate_and_embed(wav)
        out = {}
        for k, e in enrollments.items():
            out[k] = streams[int(np.argmax(cosine(E, np.asarray(e)[None])[:, 0]))]
        return out
