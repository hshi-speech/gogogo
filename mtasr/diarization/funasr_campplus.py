"""CAM++ speaker diarization via the ModelScope pipeline.

Model: iic/speech_campplus_speaker-diarization_common (task='speaker-diarization').
Internally: FSMN-VAD -> 1.5 s sliding windows -> CAM++ speaker embeddings ->
spectral clustering (UMAP+HDBSCAN for long audio) -> transformer change-locator
refinement of speaker-change points. Passing ``oracle_num`` fixes the number
of clusters.

Note: we snapshot_download the repo with onnx/ and examples/ excluded, because
the repo also ships ~300 MB of unrelated face-recognition ONNX files which the
plain ``pipeline(model='iic/...')`` call would download.
"""
from __future__ import annotations

from typing import List, Optional

from .base import Diarizer
from ..segments import Segment

MODEL_ID = "iic/speech_campplus_speaker-diarization_common"


class CampplusDiarizer(Diarizer):
    name = "funasr_campplus"

    def __init__(self, model: str = MODEL_ID, merge_thr: float | None = None, **kw):
        import os
        from modelscope.hub.snapshot_download import snapshot_download
        from modelscope.pipelines import pipeline
        local = model if os.path.isdir(model) else snapshot_download(
            model, ignore_file_pattern=[r"onnx/.*", r"examples/.*", r".*\.png"])
        pkw = {}
        if merge_thr is not None:
            pkw["model_config"] = {"merge_thr": merge_thr}
        self.pipe = pipeline(task="speaker-diarization", model=local, **pkw)

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        kw = {"oracle_num": int(num_speakers)} if num_speakers else {}
        res = self.pipe(str(wav_16k_path), **kw)
        rows = res["text"] if isinstance(res, dict) else res
        return [Segment(float(st), float(en), f"spk{int(lab)}") for st, en, lab in rows]
