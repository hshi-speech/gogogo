"""name -> class maps. To add a component: write one class, add one line here.

Entries are "module:Class" strings so that heavy deps are imported lazily.
"""
import importlib

DIARIZERS = {
    "funasr_campplus": "mtasr.diarization.funasr_campplus:CampplusDiarizer",
    "pyannote31": "mtasr.diarization.pyannote31:PyannoteDiarizer",
    "pyannote_community1": "mtasr.diarization.pyannote_community1:PyannoteCommunity1Diarizer",
    "pyannote_community1_exclusive": "mtasr.diarization.pyannote_community1:PyannoteCommunity1ExclusiveDiarizer",
    "pixit": "mtasr.diarization.pixit:PixITDiarizer",  # joint diarization + separation
    "oracle": "mtasr.diarization.oracle:OracleDiarizer",
    "embcluster": "mtasr.diarization.embcluster:EmbClusterDiarizer",
    "doverlap": "mtasr.diarization.doverlap:DoverLapDiarizer",  # fusion of cached RTTMs, no model
}
ASRS = {
    "paraformer": "mtasr.asr.paraformer:ParaformerASR",
    "sensevoice": "mtasr.asr.sensevoice:SenseVoiceASR",
    "whisper_large_v3": "mtasr.asr.whisper:WhisperASR",
}
SEPARATORS = {
    "none": "mtasr.separation.base:NoSeparation",
    "mossformer2_ss16k": "mtasr.separation.mossformer2:MossFormer2SS16K",
    "sepformer_libri2mix": "mtasr.separation.sepformer:SepformerLibri2Mix",
    "sepformer_libri3mix": "mtasr.separation.sepformer:SepformerLibri3Mix",
    "convtasnet_libri2mix16k": "mtasr.separation.convtasnet:ConvTasNetLibri2Mix16k",
}
# target speaker extraction: extract(wav, enrollment) -> [T]
TSES = {
    "ss_select": "mtasr.tse.ss_select:SSSelectTSE",
    "wesep": "mtasr.tse.wesep:WeSepTSE",
}


def _load(table, name):
    if name not in table:
        raise KeyError(f"unknown component {name!r}; choose from {sorted(table)}")
    mod, cls = table[name].split(":")
    return getattr(importlib.import_module(mod), cls)


def build(kind: str, name: str, **kwargs):
    table = {"diarizer": DIARIZERS, "asr": ASRS, "separator": SEPARATORS, "tse": TSES}[kind]
    return _load(table, name)(**kwargs)
