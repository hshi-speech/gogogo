from __future__ import annotations

from typing import List, Optional
from ..segments import Segment


class Diarizer:
    """Base class. Subclasses load models in __init__ (once per run)."""
    name = "base"

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        raise NotImplementedError
