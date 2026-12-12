"""pyannote.audio speaker diarization (gated models; needs HF_TOKEN or a cached `hf auth login` token).

Shared helpers (token lookup, pipeline loading, in-memory audio, 4.x output handling) are also
used by ``pyannote_community1.py`` and ``pixit.py``.
"""
from __future__ import annotations

import os
from typing import List, Optional

from .base import Diarizer
from ..segments import Segment

_MSG = ("set HF_TOKEN (or run `hf auth login`) and accept the model terms at "
        "https://huggingface.co/{model} (and of every gated model it depends on)")


def _patch_torchaudio():
    # speechbrain (imported by pyannote.audio.pipelines) calls torchaudio.list_audio_backends,
    # which torchaudio 2.9 removed
    import torchaudio
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]


def hf_token() -> Optional[str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token
            token = get_token()   # cached by `hf auth login` (~/.cache/huggingface/token or HF_TOKEN_PATH)
        except Exception:
            token = None
    return token


def load_pipeline(model: str, device: str = "cuda"):
    token = hf_token()
    if not token:
        raise RuntimeError(_MSG.format(model=model))
    _patch_torchaudio()
    import torch
    from pyannote.audio import Pipeline
    try:
        pipe = Pipeline.from_pretrained(model, token=token)            # pyannote.audio >= 4
    except TypeError:
        pipe = Pipeline.from_pretrained(model, use_auth_token=token)   # pyannote.audio 3.x
    if pipe is None:
        raise RuntimeError(_MSG.format(model=model))
    pipe.to(torch.device(device))
    return pipe


def audio_dict(wav_16k_path: str):
    """In-memory audio for pyannote: torchcodec (pyannote's default decoder) fails to load here."""
    import soundfile as sf
    import torch
    wav, sr = sf.read(str(wav_16k_path), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(wav.mean(axis=1, keepdims=True).T.copy()), "sample_rate": sr}


def pick_annotation(out, exclusive: bool = False):
    """pyannote.audio 3.x returns an Annotation; 4.x returns DiarizeOutput with
    .speaker_diarization (overlap-aware) and .exclusive_speaker_diarization (one speaker per frame)."""
    if exclusive:
        if not hasattr(out, "exclusive_speaker_diarization"):
            raise RuntimeError("this pipeline has no exclusive_speaker_diarization output")
        return out.exclusive_speaker_diarization
    return getattr(out, "speaker_diarization", out)


def to_segments(ann) -> List[Segment]:
    # overlapping turns of different speakers are kept (postprocess only merges same-speaker turns)
    return [Segment(float(t.start), float(t.end), str(spk))
            for t, _, spk in ann.itertracks(yield_label=True)]


class PyannoteDiarizer(Diarizer):
    name = "pyannote31"

    def __init__(self, model: str = "pyannote/speaker-diarization-3.1", device: str = "cuda",
                 exclusive: bool = False, **kw):
        self.exclusive = exclusive
        self.pipe = load_pipeline(model, device)

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        kw = {"num_speakers": int(num_speakers)} if num_speakers else {}
        out = self.pipe(audio_dict(wav_16k_path), **kw)
        return to_segments(pick_annotation(out, self.exclusive))
