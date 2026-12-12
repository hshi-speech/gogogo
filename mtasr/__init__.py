"""mtasr: multi-speaker ASR baseline (diarization + ASR, with a separation hook)."""
import os as _os
import glob as _glob
import sys as _sys

__version__ = "0.1.0"


def _setup_cuda_libs():
    """Make pip-installed cuDNN/cuBLAS visible to ctranslate2 (faster-whisper).

    ctranslate2 dlopen()s libcudnn*.so.9 / libcublas*.so.12 by soname. These are
    shipped by the nvidia-* wheels that torch pulls in, but are not on the
    loader path. We preload them with ctypes (RTLD_GLOBAL) so that later
    dlopen() calls by soname resolve to the already-loaded libraries.
    Also prepend to LD_LIBRARY_PATH for any subprocesses.
    """
    import ctypes
    site = [p for p in _sys.path if p.endswith("site-packages")]
    libdirs = []
    for s in site:
        for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            d = _os.path.join(s, "nvidia", sub, "lib")
            if _os.path.isdir(d):
                libdirs.append(d)
    if not libdirs:
        return
    cur = _os.environ.get("LD_LIBRARY_PATH", "")
    _os.environ["LD_LIBRARY_PATH"] = ":".join(libdirs + ([cur] if cur else []))
    order = ["libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9",
             "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_graph.so.9",
             "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9",
             "libcudnn_heuristic.so.9", "libcudnn_adv.so.9"]
    for name in order:
        for d in libdirs:
            p = _os.path.join(d, name)
            if _os.path.exists(p):
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


_setup_cuda_libs()
