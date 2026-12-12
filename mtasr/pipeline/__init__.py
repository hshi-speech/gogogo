"""mtasr.pipeline package.

This directory shadows the legacy module ``mtasr/pipeline.py`` (Phase-1 cascade helpers: write_outputs,
write_rttm, read_rttm, run, ...), which many modules import as ``mtasr.pipeline``. To keep every existing
import working unchanged, the legacy file is loaded here under the name ``mtasr._pipeline_legacy`` and its
public names are re-exported. The legacy file itself is not modified.

New code: ``mtasr.pipeline.best_system`` (packaged best speaker-attributed ASR system, see
docs/best_system_pipeline.md) and ``mtasr.pipeline.venv_stages`` (stage runners executed in other venvs).
"""
import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

_LEGACY = _Path(__file__).resolve().parent.parent / "pipeline.py"
if "mtasr._pipeline_legacy" in _sys.modules:
    _legacy = _sys.modules["mtasr._pipeline_legacy"]
else:
    _spec = _ilu.spec_from_file_location("mtasr._pipeline_legacy", _LEGACY)
    _legacy = _ilu.module_from_spec(_spec)
    _sys.modules["mtasr._pipeline_legacy"] = _legacy
    _spec.loader.exec_module(_legacy)
globals().update({_k: _v for _k, _v in vars(_legacy).items() if not _k.startswith("__")})
