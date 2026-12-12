"""pyannote/speaker-diarization-community-1 (pyannote.audio >= 4).

Output is a DiarizeOutput with an overlap-aware ``speaker_diarization`` (default here) and an
``exclusive_speaker_diarization`` (one speaker per frame); ``exclusive=True`` selects the latter.
"""
from __future__ import annotations

from .pyannote31 import PyannoteDiarizer


class PyannoteCommunity1Diarizer(PyannoteDiarizer):
    name = "pyannote_community1"

    def __init__(self, model: str = "pyannote/speaker-diarization-community-1", device: str = "cuda",
                 exclusive: bool = False, **kw):
        super().__init__(model=model, device=device, exclusive=exclusive, **kw)


class PyannoteCommunity1ExclusiveDiarizer(PyannoteCommunity1Diarizer):
    """Registry alias so that the exclusive variant gets its own run directory name."""
    name = "pyannote_community1_exclusive"

    def __init__(self, exclusive: bool = True, **kw):
        super().__init__(exclusive=exclusive, **kw)
