"""Packaged best speaker-attributed ASR system `moss-fefuse__v6-F2-w3` as ONE reproducible inference pipeline.

    scripts/run_best_system.sh --wav <file.wav ...|dir> --out <dir> [--jobs N] [--reuse-moss <hyps dir>]
                               [--no-fusion] [--no-text-steps] [--score --ref-dir <dir>]
    .venv/bin/python -m mtasr.pipeline.best_system compare --out <dir> --ref-system <hyps dir>   # dev check

Recording id = audio basename without extension. Every recording is processed on its own (no information is
shared between files; D1 and R1 are independent). No reference is read unless --score is given.

Stages (work dir <out>/work/<rec>/<stage>/, a stage is skipped when its done.json exists -> resumable):
  audio       any format / rate / channel count -> audio16k.wav (mtasr.data.resample_16k, ffmpeg)
  moss        1. MOSS-Transcribe-Diarize beam 2, whole file (mtasr.e2e.moss_transcribe, envs/moss/venv)
  nemotron    2. Nemotron-3-Diarization offline, threshold 0.5 (mtasr.diar.nemotron_run, envs/nemotron_diar/venv)
  embed       ERes2Net-aug embeddings of the MOSS segments (reattr2_anchor.embed_aug, main venv)
  speakers    3. M3 count-guided split/merge + centroid re-attribution m0.05 (diar_guided.m3)   -> round-4 system
  asr_seg     FireRedASR2-AED + Qwen3-ASR on clean and dom80 segments (asr_ens / asr_ens2 run_worker)
  text_rover  4. agreement char-ROVER rover3w1.5-L1 + B-dom80 (asr_ens2.fuse, as asr_ens2.r7b)   -> round-7 system
  fe_extract  WeSep TSE + MossFormer2 separation of the remaining overlapped segments (ovl_retx.cmd_extract)
  fe_asr      FireRed + Qwen3 on raw / tse / sep crops (ovl_retx.run_asr)
  fusion      5. weighted char-ROVER, MOSS w3 vs 6 voters (fe_fusion.seg_outputs F2-w3)        -> final system

The research modules are used unchanged: each stage runs in its own process, which re-points the modules' path
constants (hyps root, 16 kHz audio root, caches) to the recording's work dir (`bind`) and then calls their
functions with an internal key `<rec>_audio`. Fallbacks: --no-fusion = round-7 system, --no-text-steps = round-4
system; a failing stage stops the chain for that recording and its output is the last complete system (logged).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CFG_DEFAULT = PROJECT_ROOT / "configs" / "best_system.yaml"
MAIN_PY = PROJECT_ROOT / ".venv" / "bin" / "python"
SEG_SYS = "moss__beam2"
R4 = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
R7 = "moss-asrens2__ovldom__B-dom80"
FINAL6 = "moss-fefuse__v6-F2-w3"               # round 12 (6 voters; --no-vibevoice)
FINAL = "moss-r14a__V7-F2-w3"                  # round 14 (adopted): + VibeVoice-ASR v2 as 7th fusion voter
VV_SYS = "vibevoice_asr-v2"
FINAL18 = "moss-r18__compose-insample"         # round 18: FireRed / Qwen3 5-best confusion networks in both text steps
NBEST_CFG = "CN-n5"                            # r18 config used for both classes (compose in-sample = CN-n5 | CN-n5)
NBEST_DECODES = {"fireredasr2": "5:5", "qwen3asr": "b5n5"}   # only the decodes CN-n5 reads (no greedy full-logit pass)
DEV = "audio"                                  # internal key = <rec>_audio, audio at <sandbox>/wav16/<rec>/audio.wav
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff", ".aif"}
STAGES = ["audio", "moss", "nemotron", "moss_link", "embed", "speakers", "asr_seg", "text_rover", "fe_extract", "fe_asr",
          "asr_nbest", "vibevoice", "fusion"]
GPU_STAGES = {"moss", "nemotron", "embed", "asr_seg", "fe_extract", "fe_asr", "asr_nbest", "vibevoice"}
CHUNK_SYS = "moss__chunk600"                  # long-recording fallback (asr_ens R6-D: chunk600 + Nemotron linking)
DEPS = {"audio": [], "moss": ["audio"], "nemotron": ["audio"], "moss_link": ["moss"],
        "embed": ["moss_link"], "speakers": ["moss_link", "embed"],          # nemotron failure -> degraded speakers
        "asr_seg": ["speakers"], "text_rover": ["asr_seg"], "fe_extract": ["text_rover"],
        "fe_asr": ["fe_extract"], "asr_nbest": ["fe_asr"], "vibevoice": ["audio"],
        "fusion": ["fe_asr"]}                     # asr_nbest / vibevoice failure -> fusion falls back (logged)   # vibevoice failure -> 6 voters
HASH_DEPS = {**{}, "fusion": ["fe_asr", "asr_nbest", "vibevoice", "text_rover"]}   # filled below for the others
FAULTS = set(x for x in os.environ.get("BEST_SYSTEM_FAULT", "").split(",") if x)      # test-only fault injection


def fault(name):
    """Test-only hook: BEST_SYSTEM_FAULT=<name>[,<name>...] makes the named step fail (see scripts/test_best_system_faults.sh)."""
    if name in FAULTS:
        raise RuntimeError(f"injected test fault '{name}' (BEST_SYSTEM_FAULT)")


SYSTEM_OF = [(SEG_SYS, "moss"), (R4, "speakers"), (R7, "text_rover"), (FINAL, "fusion")]   # fusion: FINAL or FINAL6
HYPS_DIR_OF = {SEG_SYS: "moss/hyps", R4: "speakers", R7: "text_rover", FINAL: "fusion", FINAL6: "fusion", FINAL18: "fusion",
               VV_SYS: "vibevoice/hyps"}

log = logging.getLogger("best_system")


for _s, _d in list(DEPS.items()):
    HASH_DEPS.setdefault(_s, list(_d) + (["nemotron"] if _s in ("moss_link", "speakers", "asr_seg", "text_rover",
                                                                  "fe_extract") else []))


class Fallback(Exception):
    """An expected condition under which a step cannot be applied (the chain stops, previous system is output)."""


# ============================================================================== workspace ====
class WS:
    def __init__(self, out, rec):
        self.out = Path(out).resolve()
        self.rec = rec
        self.dir = self.out / "work" / rec
        self.key = f"{rec}_{DEV}"
        self.audio = self.dir / "audio16k.wav"
        self.sandbox = self.dir / "_sandbox"

    def stage(self, name):
        return self.dir / name

    def done(self, name):
        p = self.stage(name) / "done.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:                       # corrupted marker -> the stage is recomputed
            return None

    def hyps_file(self, system):
        return self.dir / HYPS_DIR_OF[system] / f"{self.key}.jsonl"

    def setup(self):
        """Stage dirs + the sandbox the research modules are re-pointed at (symlinks into the stage dirs)."""
        for s in STAGES:
            self.stage(s).mkdir(parents=True, exist_ok=True)
        (self.stage("moss") / "hyps").mkdir(exist_ok=True)
        (self.stage("vibevoice") / "hyps").mkdir(exist_ok=True)
        links = {self.sandbox / "wav16" / self.rec / f"{DEV}.wav": self.audio,
                 self.sandbox / "emb" / "eres2net_aug_zh" / f"{self.key}.npz":
                     self.stage("embed") / "emb" / "eres2net_aug_zh" / f"{SEG_SYS}__{self.key}.npz"}
        for sysn, d in HYPS_DIR_OF.items():
            links[self.sandbox / "hyps" / sysn] = self.dir / d
        # long-recording fallback: chunk decode in the layout asr_ens.nemolink / chunk_index expect
        links[self.sandbox / "hyps" / CHUNK_SYS] = self.stage("moss") / "chunk_hyps"
        links[self.sandbox / "results" / CHUNK_SYS / self.key] = self.stage("moss") / "chunk" / CHUNK_SYS / DEV
        for dst, src in links.items():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or dst.exists():
                if dst.is_symlink() and Path(os.readlink(dst)) == src:
                    continue
                dst.unlink()
            dst.symlink_to(src)


class _ServerShim:
    """Stand-in for the `subprocess` module inside asr_ens / asr_ens2 / ovl_retx / r18 (stage-major schedule): a worker
    command whose script has a running persistent server (mtasr/pipeline/worker_server.py) is sent to it as a job;
    everything else (or a dead server) goes to the real subprocess.run."""

    def __init__(self, root):
        self.root = Path(root)

    def __getattr__(self, k):
        return getattr(subprocess, k)

    def run(self, cmd, check=False, cwd=None, **kw):
        idx = next((j for j, c in enumerate(cmd) if str(c).endswith("_worker.py")), None)
        q = self.root / Path(cmd[idx]).name if idx is not None else None
        t_wait = time.time()
        while q is not None and q.exists() and not (q / "READY").exists() and time.time() - t_wait < 600:
            time.sleep(1)                              # server still loading
        if q is None or not (q / "READY").exists():
            return subprocess.run(cmd, check=check, cwd=cwd, **kw)
        pid = int((q / "READY").read_text() or 0)
        jid = f"{time.time_ns()}_{os.getpid()}"
        tmp = q / f"{jid}.tmp"
        tmp.write_text(json.dumps({"argv": [str(c) for c in cmd[idx + 1:]]}), "utf-8")
        tmp.rename(q / f"{jid}.job.json")
        done = q / f"{jid}.done.json"
        while not done.exists():
            try:
                os.kill(pid, 0)
            except OSError:
                print(f"[best_system] worker server {q.name} died: running the worker directly", flush=True)
                (q / f"{jid}.job.json").unlink(missing_ok=True)
                return subprocess.run(cmd, check=check, cwd=cwd, **kw)
            time.sleep(0.3)
        res = json.loads(done.read_text("utf-8"))
        done.unlink()
        print(f"[best_system] job on server {q.name}: rc {res['rc']} ({res.get('wall_s')} s)", flush=True)
        if res.get("error"):
            print(res["error"], flush=True)             # e.g. a CUDA OOM -> the stage's OOM retry sees it
        if check and res["rc"] != 0:
            raise subprocess.CalledProcessError(res["rc"], cmd, output=res.get("error"))
        return subprocess.CompletedProcess(cmd, res["rc"])


def bind(ws):
    """Re-point the research modules' path constants at this recording's work dir (stage process only)."""
    import mtasr.data as D
    from mtasr.ensemble import (diar_guided as dg, reattr2 as R, reattribute as RA, reattr_sens as RS,
                                reattr2_anchor as R2A, asr_ens as E, asr_ens2 as E2, clean_seg_asr as CS,
                                ovl_tse as OT, ovl_retx as RX, fe_fusion as FF, r14 as R14, r17 as R17,
                                pipeline_fusion as PF, r18 as R18)
    hy, wv = ws.sandbox / "hyps", ws.sandbox / "wav16"
    for m in (D, dg, R, RA, RS, R2A, E, E2, CS, OT, RX, FF, R14, R17, PF, R18):
        if hasattr(m, "HYPS_ROOT"):
            m.HYPS_ROOT = hy
        if hasattr(m, "WAV16_ROOT"):
            m.WAV16_ROOT = wv
    dg.OUT = ws.stage("nemotron")                 # frames/nemotron3/<key>.npz, rttm/nemotron3/<key>.rttm
    dg.EMB = ws.sandbox / "diar_emb"              # (M2 cache; not used by M3)
    dg.SEG = SEG_SYS
    dg.ANCHORS.clear()
    dg.ANCHORS.update({"beam2": SEG_SYS})
    R.OUT = ws.stage("embed")                     # embed_aug writes <OUT>/emb/eres2net_aug_zh/moss__beam2__<key>.npz
    R.EMB_OLD = R.EMB_NEW = ws.sandbox / "emb"    # seg_E reads <EMB_NEW>/eres2net_aug_zh/<key>.npz (symlink)
    R2A.recordings = lambda: [ws.key]
    E.BCACHE = E2.BCACHE = ws.stage("asr_seg")
    E.OUT = E2.OUT = ws.stage("asr_seg")
    E2.NEMO_FR = ws.stage("nemotron") / "frames" / "nemotron3"
    RX.OUT = ws.stage("fe_extract")
    RX.AUDIO = ws.stage("fe_extract") / "audio"
    RX.ASR = ws.stage("fe_asr")
    OT.OUT = ws.stage("fe_extract") / "_ovl_tse"
    R14.OUT = ws.sandbox / "r14"
    R17.OUT = ws.sandbox / "r17"
    R18.OUT = ws.stage("asr_nbest")
    R18.ASR = ws.stage("asr_nbest")               # <set>/<version>/<model>/<key>.json, same format as r18's caches
    R18.DECODES = dict(NBEST_DECODES)
    for c in (dg._D, dg._SEGC, dg._A, R._C, R._TC, R._SPLIT):
        c.clear()
    if not ws.done("nemotron"):          # Nemotron unavailable: no Nemotron-single-speaker (dom80) segment
        E2.dominance = lambda key: tuple(0.0 for _ in E.load(E.ANCHOR, key))
    for m in ("fireredasr2", "qwen3asr"):          # test-only: the ASR worker exits non-zero
        if f"asr:{m}" in FAULTS:
            for reg in (CS.MODELS, E2.OLD_MODELS, E2.ALL_MODELS):
                if m in reg:
                    reg[m] = dict(reg[m], py=Path("/bin/false"))
    if os.environ.get("BEST_SYSTEM_SERVER_DIR"):
        shim = _ServerShim(os.environ["BEST_SYSTEM_SERVER_DIR"])
        for m in (E, E2, RX, R18):
            m.subprocess = shim
        # the persistent servers already hold their GPU memory: the research per-job "wait until N GB free" checks
        # would count it as used by others and could wait forever -> no-ops (the orchestrator waits before start)
        CS.wait_gpu = lambda need=None: 0.0
        OT._gpu_wait = lambda need=8.0: 0.0
    return dict(dg=dg, R=R, R2A=R2A, E=E, E2=E2, CS=CS, OT=OT, RX=RX, FF=FF, R14=R14, R18=R18)


# ================================================================================= config ====
def load_cfg(path):
    import yaml
    return yaml.safe_load(Path(path).read_text("utf-8"))


def check_frozen(cfg):
    """The (checked) values of the config must equal the research modules' constants."""
    import inspect
    from mtasr.ensemble import (diar_guided as dg, reattribute as RA, reattr2_anchor as R2A, asr_ens as E,
                                ovl_tse as OT, ovl_retx as RX, fe_fusion as FF, r14 as R14, r18 as R18)
    s, t, f = cfg["speakers"], cfg["text_rover"], cfg["fusion"]
    m3_src = inspect.getsource(dg.m3)
    checks = {
        "nemotron.threshold (diar_guided default activity threshold)": (cfg["nemotron"]["threshold"], dg.parse_model("nemotron3")[1]),
        "speakers.config in diar_guided grid": (True, s["config"] in dg.build_grid() and dg.build_grid()[s["config"]][0] == "M3"),
        "speakers.centroid_margin (m3 post='c')": (True, f"centroid_step(key, new, {s['centroid_margin']})" in m3_src),
        "speakers.min_segment_s (reattribute.MIN_S)": (s["min_segment_s"], RA.MIN_S),
        "speakers.centroid_long_s (reattribute.LONG_S)": (s["centroid_long_s"], RA.LONG_S),
        "speakers.vestigial_share (diar_guided.VEST)": (s["vestigial_share"], dg.VEST),
        "speakers.diar_min_share is an m3 argument": (True, "min_share" in inspect.signature(dg.m3).parameters),
        "speakers.embed_max_batch (embed_aug default)": (s["embed_max_batch"], inspect.signature(R2A.embed_aug).parameters["max_batch"].default),
        "text_rover.min_len_s (asr_ens.b_targets default L)": (t["min_len_s"], inspect.signature(E.b_targets).parameters["L"].default),
        "text_rover.pad_s (asr_ens.PAD)": (t["pad_s"], E.PAD),
        "text_rover.dom_thr (ovl_retx.s_set uses 0.8)": (True, f"ovl_targets(key, {t['dom_thr']})" in inspect.getsource(RX.s_set.__wrapped__)),
        "text_rover.worker_batch (asr_ens.WORKER_BATCH)": ({k: tuple(v) for k, v in t["worker_batch"].items()}, E.WORKER_BATCH),
        "text_fusion value": (True, cfg.get("text_fusion", "onebest") in ("onebest", "nbest_cn")),
        "nbest_cn = r18 CN-n5 (5-best CN, no confidences), MOSS weights 1.5 / 3": (
            (("cn", 5, 0), {"CD": float(t["moss_weight"]), "S": float(f["moss_weight"])}), (R18.CONFIGS[NBEST_CFG], R18.W_ANCHOR)),
        "nbest decodes used by CN-n5": (True, all(R18.NBEST[m][5] == ("b5n5") for m in NBEST_DECODES)),
        "fusion.voters": (True, f["voters"] in ("v6", "v7")),
        "fusion v7 = r14 config (vibevoice weight, MOSS weight)": (True, f"V7-F2-w{f['moss_weight']}" not in R14.A_CONFIGS or
            R14.A_CONFIGS[f"V7-F2-w{f['moss_weight']}"] == (float(cfg["vibevoice"]["voter_weight"]), float(f["moss_weight"]))),
        "fusion.moss_weight (fe_fusion config exists)": (True, f"F2-w{f['moss_weight']}" in FF.CONFIGS),
        "fusion.min_dur_s (ovl_retx.MIN_DUR)": (f["min_dur_s"], RX.MIN_DUR),
        "fusion.crop_s (ovl_retx.CROP)": (f["crop_s"], RX.CROP),
        "fusion.enrol_max_s (ovl_tse.ENR_MAX)": (f["enrol_max_s"], OT.ENR_MAX),
        "fusion.enrol_min_seg_s (ovl_tse.ENR_MIN)": (f["enrol_min_seg_s"], OT.ENR_MIN),
        "fusion.enrol_single_share (ovl_tse.ENR_SINGLE)": (f["enrol_single_share"], OT.ENR_SINGLE),
        "fusion.tse_window_s (ovl_retx.TSE_WIN)": (f["tse_window_s"], RX.TSE_WIN),
        "fusion.tse_overlap_s (ovl_retx.TSE_OVL)": (f["tse_overlap_s"], RX.TSE_OVL),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"configs/best_system.yaml disagrees with the frozen research constants: {bad}")
    return {k: v[1] for k, v in checks.items()}


# ================================================================================== utils ====
def gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        used, tot = (float(x) for x in out.split(","))
        return (tot - used) / 1024
    except Exception:
        return float("inf")


def wait_gpu(need_gb):
    t0 = time.time()
    while gpu_free_gb() < need_gb:
        print(f"[best_system] GPU free {gpu_free_gb():.1f} GB < {need_gb} GB, waiting 60 s", flush=True)
        time.sleep(60)
    return time.time() - t0


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), "utf-8")
    tmp.replace(p)


def session_device(rec):
    m = re.fullmatch(r"(.+)_(D1|R1)", rec)
    return (m.group(1), m.group(2)) if m else (rec, "")


# ============================================================================ stage bodies ====
def _probe_channels(src, seconds):
    """First `seconds` of the input at 16 kHz with its original channels (ffmpeg) -> float32 [n, ch]."""
    import numpy as np
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                         "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    ch = int((pr.stdout.strip().splitlines() or ["1"])[0] or 1)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", str(seconds), "-i", str(src), "-ar", "16000", "-f", "f32le",
                          "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch), ch


def audio_levels(path):
    """Informational level checks on the 16 kHz mono audio: clipping, RMS / peak level, DC offset."""
    import numpy as np
    import soundfile as sf
    n = clip = 0
    s1 = s2 = 0.0
    peak = 0.0
    for blk in sf.blocks(str(path), blocksize=16000 * 60, dtype="float32"):
        n += len(blk)
        s1 += float(blk.sum())
        s2 += float((blk.astype(np.float64) ** 2).sum())
        clip += int((np.abs(blk) >= 0.999).sum())
        peak = max(peak, float(np.abs(blk).max()) if len(blk) else 0.0)
    n = max(n, 1)
    rms = (s2 / n) ** 0.5
    return dict(clip_frac=round(clip / n, 6), rms_dbfs=round(20 * np.log10(max(rms, 1e-10)), 2),
                peak_dbfs=round(20 * np.log10(max(peak, 1e-10)), 2), dc_offset=round(s1 / n, 5))


def st_audio(ws, cfg, a):
    import numpy as np
    from mtasr.data import resample_16k
    import soundfile as sf
    ac = cfg["audio"]
    src = Path(json.loads((ws.dir / "source.json").read_text("utf-8"))["source"])
    info_in = {}
    try:
        i = sf.info(str(src))
        info_in = dict(samplerate=i.samplerate, channels=i.channels, duration_s=round(i.duration, 3), format=i.format)
    except Exception as ex:                      # formats libsndfile cannot read: ffmpeg still converts them
        info_in = dict(note=f"soundfile cannot read input ({ex.__class__.__name__}); converted by ffmpeg")
    x, ch = _probe_channels(src, ac["channel_check_s"])
    info_in["channels"] = ch
    if ch > 1:
        c = np.corrcoef(x[:, :].T) if x.shape[0] > 1 else np.ones((ch, ch))
        cmin = float(np.nanmin(c))
        info_in["min_interchannel_corr"] = round(cmin, 4)
        if cmin < ac["min_channel_corr"] and not a.allow_downmix:
            raise Fallback(f"REFUSED: {ch}-channel input whose channels are not near-identical (min inter-channel "
                           f"correlation {cmin:.3f} < {ac['min_channel_corr']} on the first {ac['channel_check_s']} s). "
                           "The file may contain two devices (e.g. D1 and R1), which must be processed as separate "
                           "recordings: split the channels into separate files (or pass --allow-downmix).")
    resample_16k(src, ws.audio)
    o = sf.info(str(ws.audio))
    assert o.samplerate == ac["sample_rate"] and o.channels == 1, (o.samplerate, o.channels)
    return dict(source=str(src), input=info_in, levels=audio_levels(ws.audio),
                output=dict(path=str(ws.audio), samplerate=o.samplerate, channels=o.channels,
                            duration_s=round(o.duration, 3)))


def _moss_run(ws, cfg, run_name, hyps_dir, system, extra):
    mc = cfg["moss"]
    wav = ws.sandbox / "wav16" / ws.rec / f"{DEV}.wav"
    cmd = [str(PROJECT_ROOT / cfg["venvs"]["moss"] / "bin" / "python"), "-m", "mtasr.e2e.moss_transcribe", str(wav),
           "--run-name", run_name, "--out", str(ws.stage("moss") / ("chunk" if system == CHUNK_SYS else "")),
           "--hyps", str(hyps_dir), "--system-name", system, "--max-new-tokens", str(mc["max_new_tokens"]),
           "--dtype", mc["dtype"]] + (["--confidence"] if mc["confidence"] else []) + list(extra)
    print("[best_system] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    out = ws.stage("moss") / ("chunk" if system == CHUNK_SYS else "") / run_name / DEV / "raw_output.json"
    return json.loads(out.read_text("utf-8"))


def st_moss(ws, cfg, a):
    """Whole-file MOSS beam 2 (or a reused decode). Long-recording fallback (only when the audio is longer than
    moss.long_audio_limit_s or the whole-file decode stopped at max_new_tokens): chunked decode as moss__chunk600;
    its speakers are linked to Nemotron in stage moss_link."""
    mc, lf = cfg["moss"], cfg["moss"]["long_fallback"]
    hyp = ws.hyps_file(SEG_SYS)
    dur = ws.done("audio")["info"]["output"]["duration_s"]
    info, whole = {"audio_dur_s": dur}, None
    if a.reuse_moss and (Path(a.reuse_moss) / f"{ws.rec}.jsonl").exists():
        src = Path(a.reuse_moss) / f"{ws.rec}.jsonl"
        whole = ws.stage("moss") / "hyps_wholefile" / f"{ws.key}.jsonl"
        whole.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, whole)
        first = next((json.loads(l) for l in src.read_text("utf-8").splitlines() if l.strip()), None)
        prov = (first or {}).get("provenance") or {}
        dec = prov.get("decoding") or {}
        gen = prov.get("generated_tokens")
        info.update(reused_from=str(src), generated_tokens=gen,
                    hit_max_new_tokens=None if gen is None else gen >= mc["max_new_tokens"],
                    decoding_of_reused=dec, gpu_peak_gb=prov.get("peak_vram_gb"),
                    wall_s_original_decode=prov.get("wall_time_s"))
        if dec and (dec.get("num_beams") != mc["num_beams"] or dec.get("max_new_tokens") != mc["max_new_tokens"]):
            info["warning"] = f"reused MOSS output was decoded with {dec}, not the configured beam/max tokens"
    else:
        if a.reuse_moss:
            print(f"[best_system] --reuse-moss: {ws.rec}.jsonl missing, decoding MOSS", flush=True)
        if dur > lf["long_audio_limit_s"]:
            info.update(whole_file="not attempted", hit_max_new_tokens=None)
        else:
            info["gpu_wait_s"] = round(wait_gpu(cfg["gpu"]["min_free_gb_moss"]), 1)
            raw = _moss_run(ws, cfg, "run", ws.stage("moss") / "hyps_wholefile", SEG_SYS,
                            ["--num-beams", str(mc["num_beams"])])
            whole = ws.stage("moss") / "hyps_wholefile" / f"{ws.key}.jsonl"
            info.update(generated_tokens=raw["generated_tokens"], hit_max_new_tokens=raw["hit_max_new_tokens"],
                        wall_gen_s=round(raw.get("wall_gen_s", raw["wall_s"]), 1),
                        wall_conf_s=round(raw.get("wall_conf_s", 0), 1), gpu_peak_gb=round(raw["peak_vram_gb"], 2))
    info["whole_file_hit_max_new_tokens"] = info.get("hit_max_new_tokens")
    if whole is not None and not info.get("hit_max_new_tokens"):
        shutil.copyfile(whole, hyp)
        info["long_fallback"] = None
        return info
    # ---------------- long-recording fallback
    why = (f"audio {dur / 60:.1f} min > long_audio_limit_s {lf['long_audio_limit_s'] / 60:.1f} min"
           if whole is None else f"whole-file decode stopped at max_new_tokens={mc['max_new_tokens']}")
    hyp.unlink(missing_ok=True)
    info["gpu_wait_s_chunk"] = round(wait_gpu(cfg["gpu"]["min_free_gb_moss"]), 1)
    raw = _moss_run(ws, cfg, CHUNK_SYS, ws.stage("moss") / "chunk_hyps", CHUNK_SYS,
                    ["--num-beams", str(lf["num_beams"]), "--chunk-s", str(lf["chunk_s"]),
                     "--chunk-overlap-s", str(lf["chunk_overlap_s"])])
    info["long_fallback"] = dict(reason=why, chunk_s=lf["chunk_s"], chunk_overlap_s=lf["chunk_overlap_s"],
                                 num_beams=lf["num_beams"], n_chunks=len(raw["chunks"]),
                                 generated_tokens=raw["generated_tokens"], any_chunk_hit_max_new_tokens=raw["hit_max_new_tokens"],
                                 wall_s=round(raw["wall_s"], 1))
    info["gpu_peak_gb"] = max(info.get("gpu_peak_gb") or 0, round(raw["peak_vram_gb"], 2))
    info["warning"] = (f"LONG-RECORDING FALLBACK USED ({why}): MOSS decoded in {lf['chunk_s']:g} s chunks "
                       f"(moss__chunk600 mode) with chunk speakers linked to Nemotron (R6-D); on dev this path is "
                       "about 2 pp cpCER worse than the whole-file decode")
    return info


def st_moss_link(ws, cfg, a):
    """Long-recording fallback only: asr_ens.nemolink (R6-D r6d-link, unchanged) -> the moss__beam2 slot."""
    m = ws.done("moss")["info"]
    if not m.get("long_fallback"):
        assert ws.hyps_file(SEG_SYS).exists()
        return dict(linked=False, note="whole-file decode used; nothing to link")
    M = bind(ws)
    E, dg = M["E"], M["dg"]
    E.RESULTS_ROOT = ws.sandbox / "results"
    k = ws.key
    hs = list(E.load(CHUNK_SYS, k))
    from mtasr.ensemble.schema import write_jsonl
    if not hs:
        raise Fallback("chunked MOSS decode produced no segments")
    D = dg.diar(cfg["nemotron"]["name"], k) if ws.done("nemotron") else None
    if D is None or D.K == 0:
        lab, info = [h.speaker for h in hs], "Nemotron unavailable / no speaker: chunk-linked MOSS labels kept"
    else:
        lab, info = E.nemolink(k)
    out = [h.replace(speaker=l, system=SEG_SYS, provenance={**(h.provenance or {}), "chunk600_label": h.speaker,
                                                            "nemolink": "hungarian per chunk", "long_fallback": True})
           for h, l in zip(hs, lab)]
    write_jsonl(out, ws.hyps_file(SEG_SYS))
    return dict(linked=True, n_segments=len(out), n_speakers=len(set(lab)), link_info=info)


def st_nemotron(ws, cfg, a):
    fault("nemotron")
    nc = cfg["nemotron"]
    cmd = [str(PROJECT_ROOT / cfg["venvs"]["nemotron"] / "bin" / "python"), "-m", "mtasr.pipeline.venv_stages",
           "nemotron", "--wav", str(ws.audio), "--key", ws.key, "--out", str(ws.stage("nemotron")),
           "--threshold", str(nc["threshold"]), "--mode", nc["mode"]]
    print("[best_system] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    meta = json.loads((ws.stage("nemotron") / "frames" / nc["name"] / f"{ws.key}.meta.json").read_text("utf-8"))
    return dict(n_speakers=meta["n_channels_active"], n_segments=meta["n_segments"], inference_s=meta["inference_s"],
                gpu_peak_gb=meta["peak_gpu_mem_gb"], frames=meta["frames"], frames_expected=meta["frames_expected"])


def st_embed(ws, cfg, a):
    import torch
    M = bind(ws)
    (ws.stage("embed") / "emb" / "eres2net_aug_zh").mkdir(parents=True, exist_ok=True)
    mb, oom = M["R2A"].embed_aug.__defaults__[0], []
    while True:
        try:
            times = M["R2A"].embed_aug([SEG_SYS], max_batch=mb)
            break
        except torch.OutOfMemoryError as ex:
            free = gpu_free_gb()
            cap = M["R2A"].GPU_CAP_GB
            torch.cuda.empty_cache()
            if free < cap + 1.0 or mb == 1:      # the device itself is full (other jobs): orchestrator OOM retry
                print(f"[best_system] embed OOM with {free:.1f} GB free: device full (shared GPU)", flush=True)
                raise
            # allocation above the research module's own {cap} GB cap while the device has room: halve the batch
            # (ERes2Net-aug batches only equal-length crops, so the batch size does not change any embedding)
            oom.append(dict(max_batch=mb, free_gb=round(free, 1), cause=f"allocation above the module cap {cap} GB"))
            print(f"[best_system] embed OOM above the module cap ({cap} GB, {free:.1f} GB free on the device): "
                  f"max_batch {mb} -> {max(1, mb // 2)}", flush=True)
            mb = max(1, mb // 2)
    import numpy as np
    z = np.load(ws.sandbox / "emb" / "eres2net_aug_zh" / f"{ws.key}.npz")
    return dict(n_segments=int(len(z["nonovl_s"])), n_full=int((~np.isnan(z["full"]).any(1)).sum()) if len(z["full"]) else 0,
                n_nonovl=int((~np.isnan(z["nonovl"]).any(1)).sum()) if len(z["nonovl"]) else 0,
                times=times, gpu_peak_gb=times.get("_peak_alloc_gb"), max_batch=mb,
                **({"oom_module_cap": oom, "degraded": f"embedding batch reduced to {mb} after OOM above the module "
                                                       "cap (embeddings unchanged)"} if oom else {}))


def st_speakers(ws, cfg, a):
    M = bind(ws)
    dg, R = M["dg"], M["R"]
    hyps = dg.anchor(ws.key)
    if not hyps:
        raise Fallback("MOSS produced no segments")
    D = dg.diar(cfg["nemotron"]["name"], ws.key) if ws.done("nemotron") else None
    if D is None or D.K == 0:
        # degraded path: the round-2 rule (vestigial split on ERes2NetV2 + ERes2Net-aug centroid moves m0.05),
        # i.e. reattr2 config split+A-raw-cos-m0.05, without any Nemotron information
        from mtasr.ensemble.schema import read_jsonl
        R.anchor = lambda key: read_jsonl(ws.hyps_file(SEG_SYS))
        times, _ = R.embed_segments_model("eres2netv2_zh", [ws.key])
        lab0 = [h.speaker for h in hyps]
        lab_split, sinfo = R.split_labels(ws.key, hyps, "E")
        lab = dg.centroid_step(ws.key, lab_split, cfg["speakers"]["centroid_margin"])
        dg.write_hyps(R4, {ws.key: lab}, {"anchor": SEG_SYS, "method": "DEGRADED: reattr2 split+A-raw-cos-m0.05 "
                                                                         "(Nemotron unavailable, no M3)"})
        why = "Nemotron unavailable" if D is None else "Nemotron detected no active speaker"
        return dict(degraded=f"{why}: round-2 vestigial-split rule (reattr2 split E + ERes2Net-aug centroids "
                             f"m{cfg['speakers']['centroid_margin']}) used instead of M3; no dom80 segments, no stage 5",
                    warning=f"DEGRADED speaker step ({why}): vestigial split + centroids instead of Nemotron M3",
                    split=str(sinfo)[:300], min_share=cfg["speakers"]["diar_min_share"],
                    n_moss_speakers=len(set(lab0)), n_speakers=len(set(lab)), n_nemotron_speakers=None if D is None else 0,
                    n_relabelled=sum(x != y for x, y in zip(lab0, lab)), n_segments=len(lab))
    meth, prm = dg.build_grid()[cfg["speakers"]["config"]]
    assert meth == "M3"
    info = {}
    labels0 = dg.anchor_labels("beam2", ws.key)
    if a.no_self_overlap:              # optional R3-C constraint (reattr3.centroid_step_noselfovl, tol 0.2 s)
        from mtasr.ensemble import reattr3 as R3
        R3.anchor = dg.anchor
        R3._C.clear()
        lab = dg.m3(ws.key, cfg["nemotron"]["name"], list(labels0), **dict(prm, post=None),
                    min_share=cfg["speakers"]["diar_min_share"], info=info)
        lab, n_blocked = R3.centroid_step_noselfovl(ws.key, "eres2net_aug_zh", lab, cfg["speakers"]["centroid_margin"],
                                                    cfg["speakers"]["no_self_overlap_tol_s"])
        info["no_self_overlap"] = {"tol_s": cfg["speakers"]["no_self_overlap_tol_s"], "n_blocked": n_blocked}
    else:
        lab = m3_guarded(M, ws, cfg, labels0, prm, info)  # = diar_guided.chain one step (+ merge guard)
    dg.write_hyps(R4, {ws.key: lab}, {"anchor": SEG_SYS, "diarizer": cfg["nemotron"]["name"],
                                       "method": "diar_guided chain", "steps": json.dumps((cfg["speakers"]["config"],))})
    return dict(m3=info, min_share=cfg["speakers"]["diar_min_share"], n_moss_speakers=len(set(labels0)), n_speakers=len(set(lab)),
                n_nemotron_speakers=D.K, n_relabelled=sum(x != y for x, y in zip(labels0, lab)), n_segments=len(lab))


def _vestigial_dissolved(dg, key, labels):
    """The first step of diar_guided.m3 (vestigial anchor speakers < VEST of the characters dissolved to the nearest
    ERes2Net-aug centroid), verbatim, to obtain the labels M3's merge step starts from."""
    from collections import defaultdict
    import numpy as np
    hyps = dg.anchor(key)
    ns = dg.nonovl_s(key)
    chars = defaultdict(int)
    for h, l in zip(hyps, labels):
        chars[l] += len(dg.tokenize(h.text))
    tot = sum(chars.values()) or 1
    vest = sorted(s_ for s_ in chars if chars[s_] / tot < dg.VEST)
    keep = [s_ for s_ in chars if s_ not in vest]
    new = list(labels)
    if vest:
        Ea = dg.transform(dg.seg_E("eres2net_aug_zh", key)[0], "raw")
        C = dg.centroids(hyps, Ea, ns, labels)
        for i, l in enumerate(labels):
            if l in vest:
                cand = [s_ for s_ in keep if s_ in C]
                if not np.isnan(Ea[i]).any() and cand:
                    new[i] = max(cand, key=lambda s_: float(Ea[i] @ C[s_]))
                else:
                    new[i] = max(keep, key=lambda s_: chars[s_])
    return new, chars, tot


def m3_guarded(M, ws, cfg, labels0, prm, info):
    """diar_guided.m3 (unchanged) + the pre-registered merge guard (F39): a MOSS speaker that M3 merges away because
    Nemotron has no channel for it is merged only if (a) its ERes2Net-aug centroid has cosine >= min_centroid_cos to the
    target speaker's centroid (same voice) or (b) it holds < stray_char_share of the recording's characters; otherwise
    the merge is undone (the speaker keeps its own label). Splits are unchanged. The centroid post-step is then applied
    exactly as in m3(post="c")."""
    dg = M["dg"]
    sc = cfg["speakers"]
    g = sc.get("merge_guard", {}) or {}
    k = ws.key
    lab = dg.m3(k, cfg["nemotron"]["name"], list(labels0), **dict(prm, post=None),
                min_share=sc["diar_min_share"], info=info)
    decisions = []
    if str(info.get("action", "")).startswith("merge"):
        L0, chars, tot = _vestigial_dissolved(dg, k, labels0)
        spks, Mc = dg._cent_M(k, L0)
        present = set(lab)
        for s_ in sorted(set(L0) - present):              # MOSS speakers merged away by M3
            idx = [i for i, l in enumerate(L0) if l == s_]
            into = lab[idx[0]]
            cos = float(Mc[spks.index(s_)] @ Mc[spks.index(into)]) if s_ in spks and into in spks else None
            share = chars[s_] / tot
            same_voice = cos is not None and cos >= g.get("min_centroid_cos", -1.0)
            stray = share < g.get("stray_char_share", 0.0)
            keep_merge = (not g.get("enabled", False)) or same_voice or stray
            if not keep_merge:
                for i in idx:
                    lab[i] = s_
            decisions.append(dict(speaker=s_, into=into, centroid_cos=None if cos is None else round(cos, 4),
                                  char_share=round(share, 4), same_voice=same_voice, stray=stray,
                                  merged=keep_merge))
    info["merge_guard"] = decisions
    if prm.get("post") == "c":
        lab = dg.centroid_step(k, lab, sc["centroid_margin"])
    return lab


def _empty_cache(path, sig, pad):
    write_json(path, {"sig": sig, "items": {}, "meta": {"skipped": "empty segment set"}, "pad": pad})


def st_asr_seg(ws, cfg, a):
    M = bind(ws)
    E, E2 = M["E"], M["E2"]
    k = ws.key
    clean, ovl = E.b_targets(k), E2.targets(k, "ovl80")
    info = dict(n_clean=len(clean), n_dom80=len(ovl), workers={})
    for model in ("fireredasr2", "qwen3asr"):
        if clean:
            E.run_worker(model, k)                        # asr_ens gpu-b (clean, >= 1 s, pad 0.2)
        else:
            _empty_cache(E.bcache(model, k), E._sig(k), E.PAD)
        if ovl:
            E2.run_worker(model, k, "ovl80")              # asr_ens2 gpu --set ovl80
        else:
            _empty_cache(E2.cdir(model, "ovl80") / f"{k}.json", E2.sig(k, "ovl80"), E.PAD)
        for sset, p in (("clean", E.bcache(model, k)), ("ovl80", E2.cdir(model, "ovl80") / f"{k}.json")):
            info["workers"][f"{model}/{sset}"] = json.loads(p.read_text("utf-8"))["meta"]
    info["gpu_peak_gb"] = max([w.get("peak_mem_gb", 0) for w in info["workers"].values()] or [0])
    return info


def st_text_rover(ws, cfg, a):
    """asr_ens2.r7b for one recording, B-dom80 (its clean part = asr_ens r6b rover3w1.5-L1)."""
    M = bind(ws)
    E, E2 = M["E"], M["E2"]
    t = cfg["text_rover"]
    k = ws.key
    anc = list(E.load(R4, k))
    clean = E.b_targets(k, t["min_len_s"])
    tx = {v: {**E2.cand(E2.VOTER_MODEL[v], k, "clean"), **E2.cand(E2.VOTER_MODEL[v], k, "ovl80")} for v in ("FR", "QW")}
    w = {v: float(x) for v, x in t["voter_weights"].items()}
    base_new = E2.fuse(k, clean, tx, t["moss_weight"], w, t["k_min"])
    ov = E2.ovl_targets(k, t["dom_thr"])
    new = {**base_new, **E2.fuse(k, ov, tx, t["moss_weight"], w, t["k_min"])}
    out = E.with_texts(anc, new, R7, r7b="B-dom80", dom_thr=t["dom_thr"])
    from mtasr.ensemble.schema import write_jsonl
    write_jsonl(out, ws.hyps_file(R7))
    n_seg, n_ch = E.change_stats(anc, out)
    n_seg_c, n_ch_c = E.change_stats(anc, E.with_texts(anc, base_new, "x"))
    return dict(n_clean=len(clean), n_dom80=len(ov), segs_changed=n_seg, chars_changed=n_ch,
                clean_segs_changed=n_seg_c, clean_chars_changed=n_ch_c)


def _fe_plan(M, k):
    RX, OT = M["RX"], M["OT"]
    S = list(RX.s_set(k))
    hs = RX.load(RX.ANCHOR, k)
    if not S:
        return S, {}, [], []
    enr_segs = OT.enrol_segments(k)
    import numpy as np
    SR = RX.SR
    x = OT._read16(k)
    enr_len = {s: min(len(np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])), int(OT.ENR_MAX * SR))
               for s, v in enr_segs.items() if v}
    usable = {s for s, n in enr_len.items() if n >= SR}         # same rule as ovl_retx.cmd_extract (>= 1 s)
    ids = [i for i in S if hs[i].speaker in usable]
    no_enrol = sorted({hs[i].speaker for i in S} - usable)
    return S, enr_len, ids, no_enrol


def _ext_status(ws):
    return (ws.done("fe_extract") or {}).get("info", {}).get("status")


def st_fe_extract(ws, cfg, a):
    M = bind(ws)
    RX = M["RX"]
    k = ws.key
    if not ws.done("nemotron"):
        return dict(status="skipped", reason="Nemotron unavailable: no enrolment / no overlapped-segment set for stage 5")
    S, enr_len, ids, no_enrol = _fe_plan(M, k)
    info = dict(n_S=len(S), n_extractable=len(ids), no_enrol_speakers=no_enrol,
                n_S_without_enrolment=len(S) - len(ids),
                enrol_s={s: round(n / RX.SR, 1) for s, n in enr_len.items()})
    if no_enrol:
        info["note"] = ("speakers without a usable enrolment (< 1 s of Nemotron-single-speaker segments): their "
                        f"{len(S) - len(ids)} overlapped segments keep the MOSS text (as in R10-A, ovl_retx.cmd_extract)")
    if not ids:
        info["status"] = "skipped"
        info["reason"] = "no overlapped segment left for fusion" if not S else "no speaker with a usable enrolment"
        return info
    from mtasr.tse import wesep as W
    from mtasr.separation import mossformer2 as MF
    for name, cls, meth in (("tse", W.WeSepTSE, "extract"), ("sep", MF.MossFormer2SS16K, "_separate_window")):
        if name in FAULTS:                         # test-only: the front-end crashes
            setattr(cls, meth, lambda *x, _n=name, **y: fault(_n))
    try:
        RX.cmd_extract(k)
    except Exception as ex:
        # degraded path: the remaining overlapped segments are fused with the raw-crop voters only
        import traceback as _tb
        _tb.print_exc()
        diag = [dict(recording=k, i=i, version="raw", dur=None, own=None, other=None, cos_own=None, cos_other=None)
                for i in S]
        write_json(RX.OUT / "extract" / f"{k}.json", {"meta": {"recording": k, "n_S": len(S), "n_extracted": len(S),
                                                               "degraded_raw_only": repr(ex)}, "diag": diag,
                                                      "sep_select": {}})
        info.update(status="degraded_raw_only", n_raw_only=len(S),
                    warning=f"DEGRADED: target-speaker extraction / separation failed ({ex!r}); the {len(S)} overlapped "
                            "segments are fused with the raw-crop FireRed / Qwen3 voters (+ VibeVoice) only")
        return info
    meta = json.loads((RX.OUT / "extract" / f"{k}.json").read_text("utf-8"))["meta"]
    assert meta["n_extracted"] == len(ids), (meta["n_extracted"], len(ids))
    info.update(extract_meta=meta, gpu_peak_gb=max(meta["peak_gb_tse"], meta["peak_gb_sep"]))
    return info


def st_fe_asr(ws, cfg, a):
    if (ws.done("fe_extract") or {}).get("info", {}).get("status") == "skipped":
        return dict(status="skipped", reason="fe_extract skipped")
    M = bind(ws)
    RX = M["RX"]
    info = {}
    versions = ["raw"] if _ext_status(ws) == "degraded_raw_only" else RX.VERSIONS
    for v in versions:
        for m in RX.MODELS:
            RX.run_asr(v, m, ws.key)
            info[f"{v}/{m}"] = json.loads(RX.asr_cache(v, m, ws.key).read_text("utf-8"))["meta"]
    info["gpu_peak_gb"] = max([x.get("peak_mem_gb", 0) for x in info.values()] or [0])
    return info


def st_vibevoice(ws, cfg, a):
    """Whole-file VibeVoice-ASR v2 (loop recovery + repetition penalty 1.05; = hyps/vibevoice_asr-v2), or reused."""
    fault("vibevoice")
    vc = cfg["vibevoice"]
    hyp = ws.hyps_file(VV_SYS)
    if a.reuse_vibevoice and (Path(a.reuse_vibevoice) / f"{ws.rec}.jsonl").exists():
        src = Path(a.reuse_vibevoice) / f"{ws.rec}.jsonl"
        shutil.copyfile(src, hyp)
        first = next((json.loads(l) for l in src.read_text("utf-8").splitlines() if l.strip()), None)
        prov = (first or {}).get("provenance") or {}
        return dict(reused_from=str(src), decoding_of_reused=prov.get("decoding"),
                    n_segments=sum(1 for l in src.read_text("utf-8").splitlines() if l.strip()))
    waited = wait_gpu(vc["min_free_gb"])
    wav = ws.sandbox / "wav16" / ws.rec / f"{DEV}.wav"
    cmd = [str(PROJECT_ROOT / cfg["venvs"]["vibevoice"] / "bin" / "python"), "-m", "mtasr.e2e.vibevoice_asr", str(wav),
           "--run-name", "run", "--out", str(ws.stage("vibevoice")), "--hyps", str(ws.stage("vibevoice") / "hyps"),
           "--system-name", VV_SYS, "--repetition-penalty", str(vc["repetition_penalty"]),
           "--audio-source", "16k", "--seed", str(vc["seed"]), "--min-free-gb", str(vc["min_free_gb"])]
    print("[best_system] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    assert hyp.exists(), hyp
    info = dict(n_segments=sum(1 for l in hyp.read_text("utf-8").splitlines() if l.strip()), gpu_wait_s=round(waited, 1))
    rm = ws.stage("vibevoice") / "run" / DEV / "run_meta.json"
    if rm.exists():
        m = json.loads(rm.read_text("utf-8"))
        info.update({k: m.get(k) for k in ("generated_tokens", "wall_time_s", "peak_vram_gb", "n_resumes", "truncated")
                     if k in m})
        info["gpu_peak_gb"] = m.get("peak_vram_gb")
    return info


def st_asr_nbest(ws, cfg, a):
    """FireRed beam 5 / 5-best and Qwen3 beam 5 / 5-best on the clean, dom80 and S raw / tse / sep crops
    (r18.run_one with the r18 n-best workers, unchanged; only the decodes CN-n5 reads are run)."""
    M = bind(ws)
    R18 = M["R18"]
    k = ws.key
    ext_skipped = _ext_status(ws) in ("skipped", "degraded_raw_only")
    info = {"decodes": dict(NBEST_DECODES), "sets": {}}
    for sname in R18.SETS:
        for model in NBEST_DECODES:
            if sname.startswith("S-") and ext_skipped:
                continue
            pad, it = R18.items(sname, k)
            if not it:
                write_json(R18.cache_path(sname, model, k), {"sig": R18.sig(sname, k), "items": {},
                                                             "meta": {"skipped": "empty segment set"}})
            else:
                R18.run_one(sname, model, k)
            m = json.loads(R18.cache_path(sname, model, k).read_text("utf-8"))["meta"]
            info["sets"][f"{sname}/{model}"] = m
    info["gpu_peak_gb"] = max([m.get("peak_mem_gb", 0) for m in info["sets"].values()] or [0])
    info["s_sets_skipped"] = ext_skipped
    return info


def _raw_only_vote(M, k, i, use_vv, w_moss):
    """Degraded stage 5 (extraction failed): MOSS (weight w_moss) vs the raw-crop FireRed / Qwen3 voters (+ VibeVoice),
    asr_ens.vote mechanics (= fe_fusion F2 / r14 V7 with the tse / sep voters missing)."""
    RX, E, R14 = M["RX"], M["E"], M["R14"]
    base = RX.toks(RX.load(RX.ANCHOR, k)[i].text)
    vs = [RX.toks(RX.asr_texts("raw", m, k)[i]) for m in RX.MODELS]
    if use_vv:
        v = R14.vv_info(k)[0].get(i)
        if v is not None:
            vs.append(list(v))
    return E.vote(base, [(*E.align(base, c), 1.0) for c in vs], float(w_moss), 1, False)


def st_fusion(ws, cfg, a):
    """v7 (default): r14.a_seg V7-F2-w3 (= r14 `a`, MOSS w3 vs 6 voters + VibeVoice w1; VibeVoice abstains where it has
    no mapped segment). v6 (--no-vibevoice, or VibeVoice unavailable): fe_fusion.seg_outputs F2-w3."""
    M = bind(ws)
    RX, FF, E, R14, R18 = M["RX"], M["FF"], M["E"], M["R14"], M["R18"]
    f = cfg["fusion"]
    k = ws.key
    use_vv = f["voters"] == "v7" and not a.no_vibevoice
    info = {}
    if use_vv and not (ws.done("vibevoice") and ws.hyps_file(VV_SYS).exists()):
        use_vv = False
        info["vibevoice_fallback"] = "VibeVoice output unavailable: fused with the 6 round-12 voters"
    if a.text_fusion == "nbest_cn":
        if not use_vv:
            info["nbest_fallback"] = "n-best text fusion is defined with the VibeVoice voter only: 1-best fusion used"
        elif not ws.done("asr_nbest"):
            info["nbest_fallback"] = "n-best ASR stage unavailable: 1-best fusion (round 14) used"
        else:
            skipped = _ext_status(ws) == "skipped"
            degraded = _ext_status(ws) == "degraded_raw_only"
            if skipped:                       # no S segment: the S class of r18 is empty
                RX.extract_info = lambda key: ([], {}, {})
            if degraded:                      # CD class: n-best CN; S class: raw-only 1-best vote
                from mtasr.ensemble import r17 as R17
                texts = ["".join(E.toks(h.text)) for h in E.load(E.ANCHOR, k)]
                for i, (_, t, _) in R18.class_out(k, "CD", NBEST_CFG).items():
                    texts[i] = t
                for i in RX.extract_info(k)[0]:
                    texts[i] = _raw_only_vote(M, k, i, True, f["moss_weight"])
                out = R17.hyps_from_texts(k, texts, FINAL18, r18=f"CD:{NBEST_CFG}|S:DEGRADED-raw-only")
                info["degraded"] = "stage 5 with raw-crop voters only (extraction failed)"
            else:
                out = R18.build(k, NBEST_CFG, NBEST_CFG, FINAL18)    # = r18 compose-insample for one recording
            from mtasr.ensemble.schema import write_jsonl
            write_jsonl(out, ws.hyps_file(FINAL18))
            anc = list(E.load(E.ANCHOR, k))
            n_seg, n_ch = E.change_stats(anc, out)
            info.update(system=FINAL18, config=f"CD:{NBEST_CFG}|S:{NBEST_CFG}", segs_changed_vs_round4=n_seg,
                        chars_changed_vs_round4=n_ch, extract_skipped=skipped,
                        n_cd=len(R18.cls_ids(k)[0]["CD"]), n_s=len(R18.cls_ids(k)[0]["S"]),
                        charconf_fallbacks=dict(R18.FALLBACK))
            return info
    system = FINAL if use_vv else FINAL6
    cname = f"V7-F2-w{f['moss_weight']}" if use_vv else f"F2-w{f['moss_weight']}"
    new = {}
    skipped = _ext_status(ws) == "skipped"
    degraded = _ext_status(ws) == "degraded_raw_only"
    if degraded:
        info["degraded"] = "stage 5 with raw-crop voters only (extraction failed)"
    if not skipped:
        ids, _, _ = RX.extract_info(k)
        for i in ids:
            if degraded:
                new[i] = _raw_only_vote(M, k, i, use_vv, f["moss_weight"])
            elif use_vv:
                new[i] = R14.a_seg(k, i)[3][cname]                    # = r14.a_build for one recording
            else:
                new[i] = FF.seg_outputs("v6", k, i)[2][cname]         # = fe_fusion.build for one recording
        if use_vv and ids:
            vv, why, diag = R14.vv_info(k)
            info.update(vv_diag=diag, vv_covered=sum(1 for i in ids if vv[i] is not None),
                        vv_abstain={w: sum(1 for i in ids if why[i] == w) for w in ("anchor_unmapped", "no_vv_segment")})
    out = RX.with_texts(k, new, system, **({"r14a": cname} if use_vv else {"fefuse": f"v6-{cname}"}))
    from mtasr.ensemble.schema import write_jsonl
    write_jsonl(out, ws.hyps_file(system))
    anc = list(RX.load(RX.ANCHOR, k))
    n_seg, n_ch = E.change_stats(anc, out)
    info.update(system=system, config=cname, n_fused_segments=len(new), segs_changed=n_seg, chars_changed=n_ch,
                extract_skipped=skipped)
    return info


STAGE_FN = {"audio": st_audio, "moss": st_moss, "nemotron": st_nemotron, "moss_link": st_moss_link, "embed": st_embed, "speakers": st_speakers,
            "asr_seg": st_asr_seg, "text_rover": st_text_rover, "fe_extract": st_fe_extract, "fe_asr": st_fe_asr,
            "asr_nbest": st_asr_nbest, "vibevoice": st_vibevoice, "fusion": st_fusion}


def _file_sig(p):
    import hashlib
    p = Path(p)
    if not p.exists():
        return None
    return hashlib.sha1(p.read_bytes()).hexdigest()


def stage_params(name, cfg, a, ws):
    """Effective parameters of a stage (everything that can change its result, apart from upstream results)."""
    c = cfg
    src = json.loads((ws.dir / "source.json").read_text("utf-8"))["source"] if (ws.dir / "source.json").exists() else None
    sp = Path(src) if src else None
    reuse = lambda d: _file_sig(Path(d) / f"{ws.rec}.jsonl") if d else None
    P = {"audio": {"audio": c["audio"], "src": [str(sp), sp.stat().st_size, int(sp.stat().st_mtime)] if sp and sp.exists() else None,
                   "allow_downmix": bool(getattr(a, "allow_downmix", False))},
         "moss": {"moss": c["moss"], "reuse": reuse(getattr(a, "reuse_moss", None))},
         "nemotron": c["nemotron"],
         "moss_link": {"nemotron": c["nemotron"]["name"]},
         "embed": {k: c["speakers"][k] for k in ("embedder", "embed_max_batch")},
         "speakers": {"speakers": c["speakers"], "no_self_overlap": bool(getattr(a, "no_self_overlap", False))},
         "asr_seg": {"text_rover": c["text_rover"], "asr_models": c["asr_models"]},
         "text_rover": c["text_rover"],
         "fe_extract": {k: v for k, v in c["fusion"].items() if k not in ("voters", "moss_weight")},
         "fe_asr": c["asr_models"],
         "asr_nbest": {"decodes": NBEST_DECODES, "asr_models": c["asr_models"]},
         "vibevoice": {"vibevoice": c["vibevoice"], "reuse": reuse(getattr(a, "reuse_vibevoice", None))},
         "fusion": {"fusion": c["fusion"], "text_fusion": getattr(a, "text_fusion", "onebest"),
                    "no_vibevoice": bool(getattr(a, "no_vibevoice", False))}}
    return P[name]


def stage_hash(name, cfg, a, ws, upstream):
    import hashlib
    blob = json.dumps({"stage": name, "params": stage_params(name, cfg, a, ws), "upstream": upstream},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def corrupted_files(sd):
    """JSON / JSONL / NPZ files of a stage dir that do not parse (a corrupted cache -> recompute the stage)."""
    import numpy as np
    bad = []
    for f in sd.rglob("*"):
        if not f.is_file() or "_sandbox" in f.parts:
            continue
        try:
            if f.suffix == ".json":
                json.loads(f.read_text("utf-8"))
            elif f.suffix == ".jsonl":
                for l in f.read_text("utf-8").splitlines():
                    if l.strip():
                        json.loads(l)
            elif f.suffix == ".npz":
                with np.load(f, allow_pickle=False) as z:
                    [z[k].shape for k in z.files]
        except Exception:
            bad.append(f)
    return bad


def stage_main(a):
    """Body of one stage process: run, then write done.json (or failed.json)."""
    cfg = load_cfg(a.config)
    ws = WS(a.out, a.rec)
    sd = ws.stage(a.name)
    (sd / "failed.json").unlink(missing_ok=True)
    t0 = time.time()
    try:
        info = STAGE_FN[a.name](ws, cfg, a)
    except Fallback as ex:
        write_json(sd / "failed.json", {"stage": a.name, "kind": "fallback", "reason": str(ex),
                                         "wall_s": round(time.time() - t0, 1)})
        print(f"[best_system] FALLBACK {a.rec} {a.name}: {ex}", flush=True)
        sys.exit(3)
    except BaseException as ex:
        write_json(sd / "failed.json", {"stage": a.name, "kind": "error", "reason": repr(ex),
                                         "traceback": traceback.format_exc(), "wall_s": round(time.time() - t0, 1)})
        traceback.print_exc()
        sys.exit(1)
    write_json(sd / "done.json", {"stage": a.name, "rec": a.rec, "key": ws.key, "wall_s": round(time.time() - t0, 1),
                                  "param_hash": a.param_hash,
                                  "info": info, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})


# ============================================================================ orchestrator ====
def collect_inputs(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXT)
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"--wav: {p} does not exist")
    recs = {}
    for f in files:
        rec = f.name[: -len(f.suffix)] if f.suffix else f.name
        if rec in recs:
            raise SystemExit(f"duplicate recording id {rec}: {recs[rec]} and {f}")
        recs[rec] = f.resolve() if not f.is_symlink() else Path(os.path.abspath(f))
    if not recs:
        raise SystemExit("no audio input found")
    return recs


def run_stage(ws, name, a, extra=(), phash=None, notes=None):
    sd = ws.stage(name)
    marker = sd / "done.json"
    d = ws.done(name)
    if d is None and marker.exists():
        log.warning("%s %-10s done.json corrupted: recomputing the stage", ws.rec, name)
        (notes if notes is not None else []).append(f"{name}: corrupted done.json -> stage recomputed")
        marker.unlink()
    if d is not None:
        bad = corrupted_files(sd)
        if bad:
            log.warning("%s %-10s corrupted cache file(s) %s: recomputing the stage", ws.rec, name, [str(b) for b in bad])
            (notes if notes is not None else []).append(f"{name}: corrupted cache {[b.name for b in bad]} -> stage recomputed")
            for b in bad:
                b.unlink()
            marker.unlink(missing_ok=True)
            d = None
        elif phash is not None and d.get("param_hash") != phash:      # (a marker without hash is recomputed too)
            log.info("%s %-10s parameters / inputs changed (hash %s -> %s): recomputing", ws.rec, name,
                     d.get("param_hash"), phash)
            marker.unlink()
            d = None
    if d is not None:
        log.info("%s %-10s cached (done.json, %.1f s originally)", ws.rec, name, d["wall_s"])
        return "ok", d, 0.0, True
    cmd = [str(MAIN_PY), "-m", "mtasr.pipeline.best_system", "_stage", "--name", name, "--out", str(ws.out),
           "--rec", ws.rec, "--config", str(a.config)] + list(extra) + (["--param-hash", phash] if phash else [])
    log.info("%s %-10s START", ws.rec, name)
    t0 = time.time()
    gcfg = getattr(a, "gpu_cfg", {}) or {}
    for attempt in range(1 + int(gcfg.get("oom_retries", 3))):
        with open(sd / "stage.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {time.strftime('%F %T')} {' '.join(cmd)}\n")
            lf.flush()
            pos = lf.tell()
            rc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc == 0 or name not in GPU_STAGES:
            break
        with open(sd / "stage.log", "rb") as lf:          # shared GPU: an OOM caused by other jobs is transient
            lf.seek(pos)
            tail = lf.read().decode("utf-8", "replace")
        if not re.search(r"OutOfMemoryError|out of memory|CUBLAS_STATUS_ALLOC_FAILED|GPU memory free \(<", tail, re.I):
            break
        wait = float(gcfg.get("oom_retry_wait_s", 120))
        log.warning("%s %-10s CUDA out of memory: retry %d in %.0f s", ws.rec, name, attempt + 1, wait)
        cause = ("allocation above a module memory cap" if re.search(r"above the module cap|memory fraction|allowed", tail)
                 else "device full (GPU shared with other jobs)")
        (notes if notes is not None else []).append(f"{name}: CUDA OOM, {cause} -> retried")
        time.sleep(wait)
    wall = time.time() - t0
    if rc == 0 and ws.done(name):
        d = ws.done(name)
        st = d["info"].get("status", "ok") if isinstance(d.get("info"), dict) else "ok"
        log.info("%s %-10s %s in %.1f s", ws.rec, name, "SKIPPED (" + d["info"].get("reason", "") + ")"
                 if st == "skipped" else "done", wall)
        w = d["info"].get("warning") if isinstance(d.get("info"), dict) else None
        if w:
            log.warning("%s %s: %s", ws.rec, name, w)
        return "ok", d, wall, False
    fj = sd / "failed.json"
    fail = json.loads(fj.read_text("utf-8")) if fj.exists() else {"kind": "error", "reason": f"exit code {rc}"}
    log.error("%s %-10s FAILED (%s): %s  [log: %s]", ws.rec, name, fail["kind"], fail["reason"], sd / "stage.log")
    return fail["kind"], fail, wall, False


def write_textgrid(path, rows, xmax):
    """Praat long-format TextGrid, one IntervalTier per speaker (the layout of ear1/<session>/<mic>.TextGrid).
    Same-speaker segments that overlap in time are merged into one interval (texts joined in time order), because a
    tier cannot hold overlapping intervals; the per-speaker character order is unchanged, so cpCER is unchanged."""
    by = {}
    for r in sorted(rows, key=lambda r: (r["start"], r["end"])):
        if r["end"] <= r["start"]:
            continue
        iv = by.setdefault(r["speaker"], [])
        t = (r["text"] or "").strip()
        if iv and r["start"] < iv[-1][1]:
            iv[-1] = (iv[-1][0], max(iv[-1][1], r["end"]), (iv[-1][2] + " " + t).strip())
        else:
            iv.append((r["start"], r["end"], t))
    xmax = max([xmax] + [iv[-1][1] for iv in by.values() if iv])
    q = lambda t: t.replace('"', '""')
    L = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0 ", f"xmax = {xmax} ", "tiers? <exists> ",
         f"size = {len(by)} ", "item []: "]
    for n, spk in enumerate(sorted(by, key=lambda s_: by[s_][0][0]), 1):
        ivs, full, t0 = by[spk], [], 0.0
        for a_, b_, t in ivs:
            if a_ > t0:
                full.append((t0, a_, ""))
            full.append((max(a_, t0), b_, t))
            t0 = b_
        if t0 < xmax:
            full.append((t0, xmax, ""))
        L += [f"    item [{n}]:", '        class = "IntervalTier" ', f'        name = "{q(spk)}" ', "        xmin = 0 ",
              f"        xmax = {xmax} ", f"        intervals: size = {len(full)} "]
        for m, (a_, b_, t) in enumerate(full, 1):
            L += [f"        intervals [{m}]:", f"            xmin = {a_} ", f"            xmax = {b_} ",
                  f'            text = "{q(t)}" ']
    Path(path).write_text("\n".join(L) + "\n", "utf-8")


def write_outputs(ws, system, cfg, out_dir, textgrid=True):
    """<out>/<rec>.jsonl / .rttm / .speakers.txt from the given system's hyps of this recording."""
    from mtasr.ensemble.schema import read_jsonl
    sess, dev = session_device(ws.rec)
    hyps = read_jsonl(ws.hyps_file(system))
    rows = []
    for h in hyps:
        prov = dict(h.provenance or {})
        prov.pop("char_conf", None)
        prov.update(pipeline="mtasr.pipeline.best_system", recording=ws.rec, stage_system=system)
        rows.append({"session": sess, "device": dev, "speaker": h.speaker, "start": h.start, "end": h.end,
                     "text": h.text, "confidence": h.confidence, "system": system, "provenance": prov})
    with open(out_dir / f"{ws.rec}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / f"{ws.rec}.rttm", "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: (r["start"], r["end"], r["speaker"])):
            if r["end"] > r["start"]:
                f.write(f"SPEAKER {ws.rec} 1 {r['start']:.2f} {r['end'] - r['start']:.2f} <NA> <NA> {r['speaker']} <NA> <NA>\n")
    if textgrid:
        au = ws.done("audio")
        write_textgrid(out_dir / f"{ws.rec}.TextGrid", rows, au["info"]["output"]["duration_s"] if au else 0.0)
    by = {}
    for r in rows:
        by.setdefault(r["speaker"], []).append(r)
    with open(out_dir / f"{ws.rec}.speakers.txt", "w", encoding="utf-8") as f:
        f.write(f"# {ws.rec}  system={system}  speakers={len(by)}  segments={len(rows)}\n\n")
        for spk in sorted(by, key=lambda s: min(r["start"] for r in by[s])):
            rs = sorted(by[spk], key=lambda r: (r["start"], r["end"]))
            f.write(f"## {spk}  ({len(rs)} segments, {sum(r['end'] - r['start'] for r in rs):.1f} s)\n")
            for r in rs:
                f.write(f"[{r['start']:8.2f} - {r['end']:8.2f}] {r['text'] or ''}\n")
            f.write("\n")
    return hyps


def rec_summary(ws, statuses, system, hyps, cfg):
    from mtasr.ensemble.schema import read_jsonl
    from mtasr.ensemble.asr_ens import change_stats
    st = {}
    for s in STAGES:
        x = statuses.get(s)
        if x is None:
            continue
        status, d, wall, cached = x
        info = d.get("info", {}) if status == "ok" else {}
        st[s] = dict(status=("skipped" if info.get("status") == "skipped" else status),
                     wall_s=round(d.get("wall_s", wall) if cached else wall, 1),   # cached: wall of the original run
                     this_run_wall_s=round(wall, 1), cached=cached, gpu=s in GPU_STAGES,
                     gpu_peak_gb=info.get("gpu_peak_gb"), info=info if status == "ok" else d)
    if st.get("moss", {}).get("info", {}).get("reused_from") and st["moss"]["info"].get("wall_s_original_decode"):
        st["moss"]["wall_s"] = st["moss"]["info"]["wall_s_original_decode"]    # reused: wall of the original decode
        st["moss"]["wall_note"] = "MOSS output reused; wall_s = the original decode's wall time"
    fallbacks, warnings = [], []
    for s, x in st.items():
        if x["status"] in ("fallback", "error"):
            fallbacks.append(f"{s}: {x['status']}: {x['info'].get('reason')}" +
                             (f" -> {CHAIN_MSG[s]}" if s in CHAIN_MSG else ""))
        if x["status"] == "ok" and x["info"].get("degraded"):
            fallbacks.append(f"{s}: DEGRADED: {x['info']['degraded']}")
        if x["status"] == "ok" and x["info"].get("status") == "degraded_raw_only":
            fallbacks.append(f"{s}: DEGRADED: extraction failed -> stage 5 uses the raw-crop voters only")
        if x["status"] == "skipped":
            fallbacks.append(f"{s}: skipped: {x['info'].get('reason')}")
        if x["status"] == "ok" and x["info"].get("warning"):
            warnings.append(f"{s}: {x['info']['warning']}")
        if s == "fusion" and x["status"] == "ok" and x["info"].get("nbest_fallback"):
            fallbacks.append("fusion: " + x["info"]["nbest_fallback"])
        if s == "fusion" and x["status"] == "ok" and x["info"].get("vibevoice_fallback"):
            fallbacks.append("fusion: " + x["info"]["vibevoice_fallback"])
        if s == "moss" and x["status"] == "ok" and x["info"].get("long_fallback"):
            fallbacks.append("moss: LONG-RECORDING FALLBACK (chunk600 + Nemotron linking): " + x["info"]["long_fallback"]["reason"])
        if s == "fe_extract" and x["status"] == "ok" and x["info"].get("no_enrol_speakers"):
            fallbacks.append(f"fe_extract: no usable enrolment for {x['info']['no_enrol_speakers']} "
                             f"({x['info']['n_S_without_enrolment']} segments keep the MOSS text)")
    text = {}
    for a_, b_, name in ((R4, R7, "step4_text_rover"), (R7, FINAL, "final_vs_round7")):
        if ws.hyps_file(a_).exists() and ws.hyps_file(b_).exists() and \
                st.get(HYPS_STAGE[b_], {}).get("status") == "ok":
            ns, nc = change_stats(read_jsonl(ws.hyps_file(a_)), read_jsonl(ws.hyps_file(b_)))
            text[name] = dict(segments_changed=ns, chars_changed=nc)
    moss = read_jsonl(ws.hyps_file(SEG_SYS)) if ws.hyps_file(SEG_SYS).exists() else []
    counts = dict(moss_segments=len(moss), moss_speakers=len({h.speaker for h in moss}),
                  output_segments=len(hyps or []), output_speakers=len({h.speaker for h in hyps or []}))
    for s, keys in (("nemotron", ["n_speakers"]), ("asr_seg", ["n_clean", "n_dom80"]),
                    ("fe_extract", ["n_S", "n_extractable"])):
        if st.get(s, {}).get("status") in ("ok", "skipped"):
            for kk in keys:
                if kk in st[s]["info"]:
                    counts[f"{s}.{kk}"] = st[s]["info"][kk]
    audio = st.get("audio", {}).get("info", {})
    gpu_peaks = [x["gpu_peak_gb"] for x in st.values() if isinstance(x.get("gpu_peak_gb"), (int, float))]
    return dict(recording=ws.rec, key=ws.key, output_system=system, audio=audio, stages=st,
                wall_s_total=round(sum(x["wall_s"] for x in st.values()), 1),
                wall_s_this_run=round(sum(x["this_run_wall_s"] for x in st.values()), 1),
                gpu_peak_gb=max(gpu_peaks) if gpu_peaks else None, counts=counts, text_changes=text,
                fallbacks=fallbacks, warnings=warnings)


# ============================================================================ health ====
HEALTH_BASELINES = [PROJECT_ROOT / "results" / "phase2" / "validation" / "health_baseline.json",
                    PROJECT_ROOT / "configs" / "best_system_health_dev.json"]
FRAC_KEYS = ["frac_chars_changed_step4_clean", "frac_chars_changed_step4_dom80", "frac_chars_changed_step5_fusion"]


def _union_len(iv):
    tot, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(iv):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    return tot + ((cur_b - cur_a) if cur_b is not None else 0.0)


def health_main(a):
    """Reference-free health metrics of one recording (computed from the work dir; never changes any output)."""
    from rapidfuzz.distance import Levenshtein
    ws = WS(a.out, a.rec)
    cfg = load_cfg(a.config)
    system = a.system
    M = bind(ws)
    dg, E, E2 = M["dg"], M["E"], M["E2"]
    from mtasr.ensemble.schema import read_jsonl
    from mtasr.textnorm import tokenize
    k = ws.key
    h = {}
    toks = lambda t: tokenize(t or "")
    out = read_jsonl(ws.hyps_file(system)) if system else []
    au = ws.done("audio")
    audio_s = au["info"]["output"]["duration_s"] if au else None
    h["audio_s"] = audio_s
    fu = (ws.done("fusion") or {}).get("info", {})
    h["vibevoice_voter_used"] = fu.get("system") == FINAL if fu else None
    if fu.get("vv_covered") is not None and fu.get("n_fused_segments"):
        h["frac_S_vibevoice_covered"] = round(fu["vv_covered"] / fu["n_fused_segments"], 4)
    ai = (ws.done("audio") or {}).get("info", {})
    for kk, v in (ai.get("levels") or {}).items():
        h["audio_" + kk] = v
    h["audio_input_channels"] = (ai.get("input") or {}).get("channels")
    h["audio_min_interchannel_corr"] = (ai.get("input") or {}).get("min_interchannel_corr")
    mi = (ws.done("moss") or {}).get("info", {})
    h["moss_long_fallback_used"] = bool(mi.get("long_fallback"))
    h["moss_whole_file_hit_token_limit"] = mi.get("whole_file_hit_max_new_tokens")
    moss = read_jsonl(ws.hyps_file(SEG_SYS)) if ws.hyps_file(SEG_SYS).exists() else []
    h["n_speakers_moss"] = len({x.speaker for x in moss})
    h["n_speakers_final"] = len({x.speaker for x in out})
    nd = ws.done("nemotron")
    h["n_speakers_nemotron"] = nd["info"]["n_speakers"] if nd else None
    h["abs_diff_speakers_nemotron_vs_moss"] = (abs(h["n_speakers_nemotron"] - h["n_speakers_moss"])
                                               if h["n_speakers_nemotron"] is not None else None)
    # M3 split / merge and centroid moves (M3 re-run without its centroid post-step; pure CPU, same code)
    sp = ws.done("speakers")
    h["m3_action"] = h["m3_segments_moved"] = h["centroid_moves"] = None
    if sp and ws.hyps_file(R4).exists() and ws.done("nemotron") and not sp["info"].get("degraded"):
        meth, prm = dg.build_grid()[cfg["speakers"]["config"]]
        lab0 = list(dg.anchor_labels("beam2", k))
        lab_m3 = dg.m3(k, cfg["nemotron"]["name"], list(lab0), **dict(prm, post=None),
                       min_share=cfg["speakers"]["diar_min_share"])
        lab_r4 = [x.speaker for x in read_jsonl(ws.hyps_file(R4))]
        act = sp["info"]["m3"].get("action", "")
        h["m3_action"] = "split" if act.startswith("split") else ("merge" if act.startswith("merge") else "none")
        h["m3_detail"] = act
        h["m3_segments_moved"] = sum(x != y for x, y in zip(lab0, lab_m3))
        h["m3_merges"] = sp["info"]["m3"].get("merge_guard")
        h["centroid_moves"] = sum(x != y for x, y in zip(lab_m3, lab_r4))
    h["n_segments"] = len(out)
    h["speech_s_sum"] = round(sum(max(0.0, x.end - x.start) for x in out), 1)
    h["speech_s_union"] = round(_union_len([(x.start, x.end) for x in out if x.end > x.start]), 1)
    h["speech_frac_of_audio"] = round(h["speech_s_union"] / audio_s, 4) if audio_s else None
    h["chars_total"] = sum(len(toks(x.text)) for x in out)
    by = {}
    for x in out:
        by.setdefault(x.speaker, []).append((x.start, x.end))
    h["self_overlap_s"] = _so = round(sum(sum(b - a for a, b in v if b > a) - _union_len([(a, b) for a, b in v if b > a])
                                    for v in by.values()), 2)
    h["self_overlap_frac"] = round(_so / h["speech_s_union"], 5) if h["speech_s_union"] else None
    h["n_empty_text"] = sum(1 for x in out if not toks(x.text))
    srt = sorted(out, key=lambda x: (x.start, x.end))
    last = {}
    dup = echo = 0
    for i, x in enumerate(srt):
        t = "".join(toks(x.text))
        if t and last.get(x.speaker) == t:
            dup += 1
        last[x.speaker] = t
        for y in srt[i + 1:]:
            if y.start >= x.end:
                break
            if y.speaker != x.speaker and t and "".join(toks(y.text)) == t:
                echo += 1
    h["n_duplicate_adjacent_same_speaker"] = dup
    h["n_echo_overlapping_other_speaker"] = echo
    # characters changed by the text steps, absolute and as a fraction of all (round-4 = MOSS-text) characters
    for kk in ("chars_changed_step4_clean", "chars_changed_step4_dom80", "chars_changed_step5_fusion"):
        h[kk] = None
        h["frac_" + kk] = None
    if ws.hyps_file(R4).exists():
        r4 = read_jsonl(ws.hyps_file(R4))
        base = sum(len(toks(x.text)) for x in r4) or 1
        h["chars_total_moss"] = base
        if system in (R7, FINAL, FINAL6, FINAL18) and ws.done("text_rover"):
            fin = read_jsonl(ws.hyps_file(system))           # all text changes are relative to the round-4 (MOSS) text
            d = [Levenshtein.distance(toks(x.text), toks(y.text)) for x, y in zip(r4, fin)]
            clean = set(E.b_targets(k, cfg["text_rover"]["min_len_s"]))
            ov = set(E2.ovl_targets(k, cfg["text_rover"]["dom_thr"]))
            h["chars_changed_step4_clean"] = sum(d[i] for i in clean)
            h["chars_changed_step4_dom80"] = sum(d[i] for i in ov)
            if system != R7:
                h["chars_changed_step5_fusion"] = sum(x for i, x in enumerate(d) if i not in clean and i not in ov)
        for kk in ("chars_changed_step4_clean", "chars_changed_step4_dom80", "chars_changed_step5_fusion"):
            if h[kk] is not None:
                h["frac_" + kk] = round(h[kk] / base, 5)
    write_json(ws.dir / "health.json", h)


def load_health_baseline():
    """{metric: (mean, lo, hi)} from the first existing baseline file (several layouts accepted)."""
    for p in HEALTH_BASELINES:
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text("utf-8"))
        except Exception:
            continue
        m = d.get("metrics", d) if isinstance(d, dict) else {}
        out = {}
        for key, v in m.items():
            if not isinstance(v, dict):
                continue
            lo = v.get("min", (v.get("range") or [None, None])[0])
            hi = v.get("max", (v.get("range") or [None, None])[1])
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                out[key] = (v.get("mean"), lo, hi)
        if out:
            return p, out
    return None, {}


# length-independent metrics compared with the dev range (absolute counts / seconds depend on the recording length
# and are only displayed); timings: only the total RTF, and only when > 2x the dev maximum
FLAG_RANGE_KEYS = ("speech_frac_of_audio", "self_overlap_frac", "frac_S_vibevoice_covered") + tuple(FRAC_KEYS)


def health_flags(h, base):
    flags = []
    if h.get("moss_long_fallback_used"):
        flags.append("LONG-RECORDING FALLBACK USED (chunked MOSS + Nemotron linking; ~2 pp worse on dev)")
    if h.get("moss_whole_file_hit_token_limit"):
        flags.append("whole-file MOSS decode hit the max_new_tokens limit")
    if h.get("vibevoice_voter_used") is False and h.get("_vv_expected"):
        flags.append("VibeVoice voter not used (stage 5 fused with 6 voters)")
    if (h.get("audio_clip_frac") or 0) > 1e-3:
        flags.append(f"clipping: {100 * h['audio_clip_frac']:.2f} % of samples at full scale")
    if h.get("audio_rms_dbfs") is not None and h["audio_rms_dbfs"] < -45:
        flags.append(f"very low level: RMS {h['audio_rms_dbfs']} dBFS")
    if abs(h.get("audio_dc_offset") or 0) > 0.01:
        flags.append(f"DC offset {h['audio_dc_offset']}")
    dsp = h.get("abs_diff_speakers_nemotron_vs_moss") or 0
    if dsp >= 2:
        flags.append(f"WARNING: Nemotron ({h.get('n_speakers_nemotron')}) vs MOSS ({h.get('n_speakers_moss')}) speaker "
                     f"count differ by {dsp}")
    elif dsp == 1:
        flags.append(f"INFO: Nemotron ({h.get('n_speakers_nemotron')}) vs MOSS ({h.get('n_speakers_moss')}) speaker "
                     "count differ by 1")
    for d in h.get("m3_merges") or []:
        if d.get("merged") and d.get("char_share", 0) >= 0.03:
            flags.append(f"WARNING: M3 merged MOSS speaker {d['speaker']} holding {100 * d['char_share']:.1f} % of the "
                         f"characters into {d['into']} (centroid cos {d.get('centroid_cos')})")
        if d.get("merged") and not d.get("same_voice"):
            flags.append(f"WARNING: M3 merged {d['speaker']} into {d['into']} although their centroids are dissimilar "
                         f"(cos {d.get('centroid_cos')}; merged as stray-sized {100 * d['char_share']:.2f} %)")
        if not d.get("merged"):
            flags.append(f"INFO: merge guard kept MOSS speaker {d['speaker']} ({100 * d['char_share']:.1f} %, centroid "
                         f"cos {d.get('centroid_cos')} to {d['into']}) although Nemotron has no channel for it")
    for key in FRAC_KEYS:
        if key in base and h.get(key) is not None and h[key] > 2 * base[key][2] > 0:
            flags.append(f"WARNING: {key} = {h[key]:.4f} > 2x dev max {base[key][2]:.4f}")
    if "rtf.total" in base and isinstance(h.get("rtf.total"), (int, float)) and h["rtf.total"] > 2 * base["rtf.total"][2]:
        flags.append(f"rtf.total = {h['rtf.total']:g} > 2x dev max {base['rtf.total'][2]:g}")
    for key in FLAG_RANGE_KEYS:
        if key not in base:
            continue
        _, lo, hi = base[key]
        v = h.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (v < lo - 1e-9 or v > hi + 1e-9):
            sev = "INFO" if (key in FRAC_KEYS and v < lo) else "WARNING"   # fewer text changes than dev: info
            flags.append(f"{sev}: {key} = {v:g} outside dev range [{lo:g}, {hi:g}]")
    return flags


def write_health_md(out, summary, bpath, base):
    lines = ["# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)", "",
             f"dev baseline: `{bpath}`" if bpath else "dev baseline: none found (" +
             ", ".join(f"`{p}`" for p in HEALTH_BASELINES) + ")", ""]
    for rec, r in summary["recordings"].items():
        h = r.get("health") or {}
        lines += [f"## {rec}  (output system {r['output_system']})", ""]
        fl = h.get("_flags", [])
        lines += ["**flags:** " + ("; ".join(fl) if fl else "none"), "",
                  "| metric | value | dev mean | dev range | |", "|---|---|---|---|---|"]
        for key, v in h.items():
            if key.startswith("_") or isinstance(v, dict):
                continue
            b = base.get(key)
            out_of = (key in FLAG_RANGE_KEYS and b is not None and isinstance(v, (int, float)) and not isinstance(v, bool)
                      and (v < b[1] - 1e-9 or v > b[2] + 1e-9))
            fmtv = lambda x: "" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))
            lines.append(f"| {key} | {fmtv(v)} | {fmtv(b[0]) if b else ''} | "
                         f"{(fmtv(b[1]) + ' – ' + fmtv(b[2])) if b else ''} | {'**outside**' if out_of else ''} |")
        lines.append("")
    (out / "health.md").write_text("\n".join(lines) + "\n", "utf-8")


def run_health(ws, system, a):
    cmd = [str(MAIN_PY), "-m", "mtasr.pipeline.best_system", "_health", "--out", str(ws.out), "--rec", ws.rec,
           "--config", str(a.config), "--system", system or ""]
    (ws.dir / "health.json").unlink(missing_ok=True)
    with open(ws.dir / "health.log", "w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=lf, stderr=subprocess.STDOUT).returncode
    p = ws.dir / "health.json"
    if rc != 0 or not p.exists():
        log.warning("%s: health diagnostics failed (see %s)", ws.rec, ws.dir / "health.log")
        return {"_error": f"health step failed, see {ws.dir / 'health.log'}"}
    return json.loads(p.read_text("utf-8"))


CHAIN_MSG = {"nemotron": "speaker step degraded to the round-2 vestigial-split rule, no dom80 set, no stage 5",
             "embed": "speaker post-processing and text steps skipped: output = MOSS",
             "speakers": "text steps skipped: output = MOSS",
             "asr_seg": "text steps 4 and 5 skipped (both need FireRedASR2-AED and Qwen3-ASR): output = round-4 system",
             "text_rover": "text steps 4 and 5 skipped: output = round-4 system",
             "fe_extract": "stage 5 skipped: output = round-7 system",
             "fe_asr": "stage 5 skipped (needs FireRedASR2-AED and Qwen3-ASR): output = round-7 system",
             "asr_nbest": "n-best text fusion skipped: 1-best fusion (round 14) used",
             "vibevoice": "VibeVoice voter skipped: stage 5 with 6 voters",
             "fusion": "stage 5 failed: output = round-7 system"}
HYPS_STAGE = {SEG_SYS: "moss", R4: "speakers", R7: "text_rover", FINAL: "fusion", FINAL6: "fusion", FINAL18: "fusion"}


def load_ref(ref_dir, rec):
    """Reference of one recording: <rec>.jsonl (project schema), <rec>.json (data/refs), <rec>.TextGrid, or
    <session>/<device>.TextGrid."""
    from mtasr.ensemble.schema import read_jsonl, Hyp
    from mtasr.data import load_reference
    ref_dir = Path(ref_dir)
    sess, dev = session_device(rec)
    cands = {f.name.lower(): f for f in ref_dir.iterdir() if f.is_file()} if ref_dir.is_dir() else {}
    if f"{rec}.jsonl".lower() in cands:
        return read_jsonl(cands[f"{rec}.jsonl".lower()])
    if f"{rec}.json".lower() in cands:
        d = json.loads(cands[f"{rec}.json".lower()].read_text("utf-8"))
        return [Hyp(sess, dev, u["speaker"], u["start"], u["end"], u["text"], None, "reference", None)
                for u in d["utterances"]]
    tg = cands.get(f"{rec}.textgrid")
    if tg is None and dev and (ref_dir / sess).is_dir():
        sub = {f.name.lower(): f for f in (ref_dir / sess).iterdir()}
        tg = sub.get(f"{dev}.textgrid".lower())
    if tg is not None:
        return [Hyp(sess, dev, u.speaker, u.start, u.end, u.text, None, "reference", None) for u in load_reference(tg)]
    return None


def score_outputs(out_dir, recs, ref_dir):
    import math
    from mtasr.ensemble.schema import read_jsonl
    from mtasr.ensemble.score import score_hyps
    rows = []
    for rec in recs:
        p = out_dir / f"{rec}.jsonl"
        if not p.exists():
            continue
        ref = load_ref(ref_dir, rec)
        if ref is None:
            log.warning("score: no reference for %s in %s", rec, ref_dir)
            continue
        m = score_hyps(ref, read_jsonl(p))
        tg = out_dir / f"{rec}.TextGrid"
        if tg.exists():                                   # round trip: cpCER of the exported TextGrid
            from mtasr.data import load_reference as _lr
            from mtasr.ensemble.schema import Hyp as _H
            from mtasr import evaluate as EV
            th = [_H("", "", u.speaker, u.start, u.end, u.text, None, "tg", None) for u in _lr(tg)]
            m["cpCER_textgrid"] = EV.compute_cpcer([h.to_utterance() for h in ref], [h.to_segment() for h in th])["cpCER"]
        rows.append(dict(recording=rec, device=session_device(rec)[1] or "-", system=read_jsonl(p)[0].system if
                         p.stat().st_size else "", **{k: m.get(k) for k in (
                             "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER", "DER",
                             "n_hyp_spk", "n_ref_spk", "ref_chars", "cpCER_textgrid")}))
    pct = ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER", "DER"]
    lines = [f"# Scores ({out_dir})", "", f"reference dir: `{ref_dir}`; scorer: mtasr.ensemble.score.score_hyps "
             "(cpCER = meeteval cpWER on normalised characters; DER collar 0.25). Rates in %.", "",
             "| recording | system | cpCER | sub | ins | del | CER | DER | hyp spk | ref spk |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.2f}"
    for r in rows:
        lines.append(f"| {r['recording']} | {r['system']} | " + " | ".join(fmt(r[c]) for c in pct) +
                     f" | {r['n_hyp_spk']} | {r['n_ref_spk']} |")
    means = {}
    for dev in sorted({r["device"] for r in rows}) + ["ALL"]:
        rr = [r for r in rows if dev == "ALL" or r["device"] == dev]
        if rr:
            means[dev] = {c: sum(r[c] for r in rr) / len(rr) for c in pct}
            lines.append(f"| **MEAN {dev}** ({len(rr)} rec.) | | " + " | ".join(fmt(means[dev][c]) for c in pct) + " | | |")
    tgd = [abs(r["cpCER"] - r["cpCER_textgrid"]) for r in rows if r.get("cpCER_textgrid") is not None]
    lines += ["", "MEAN = unweighted mean over recordings (per device: the project's per-track metric)."]
    if tgd:
        lines += [f"TextGrid round trip: cpCER of `<rec>.TextGrid` re-read with mtasr.data.load_reference differs from "
                  f"the jsonl cpCER by at most {max(tgd):.2e} (over {len(tgd)} recordings)."]
    (out_dir / "score.md").write_text("\n".join(lines) + "\n", "utf-8")
    write_json(out_dir / "score.json", {"rows": rows, "means": means, "ref_dir": str(ref_dir)})
    return rows, means


SERVER_WORKERS = {"asr_seg": ["fireredasr2_worker.py", "qwen3asr_worker.py"],
                  "fe_asr": ["fireredasr2_worker.py", "qwen3asr_worker.py"],
                  "asr_nbest": ["fireredasr2_nbest_worker.py", "qwen3asr_nbest_worker.py"]}


def start_servers(out, stage, cfg):
    """stage-major: one persistent server per ASR worker of this stage (model loaded once for all recordings)."""
    if stage not in SERVER_WORKERS:
        return None
    root = out / "work" / "_servers" / stage
    procs = []
    wait_gpu(float(cfg["gpu"].get("min_free_gb_servers", 12)))
    for w in SERVER_WORKERS[stage]:
        model = "fireredasr2" if w.startswith("fireredasr2") else "qwen3asr"
        q = root / w
        if q.exists():
            shutil.rmtree(q)
        q.mkdir(parents=True)
        py = PROJECT_ROOT / cfg["asr_models"][model]["venv"] / "bin" / "python"
        lf = open(q.parent / f"{w}.log", "a", encoding="utf-8")
        procs.append((subprocess.Popen([str(py), "-I", str(PROJECT_ROOT / "mtasr/pipeline/worker_server.py"),
                                        "--worker", str(PROJECT_ROOT / "mtasr/ensemble/clean_seg_workers" / w),
                                        "--queue", str(q)], stdout=lf, stderr=subprocess.STDOUT), q, lf))
    os.environ["BEST_SYSTEM_SERVER_DIR"] = str(root)
    log.info("stage-major: %s servers started for %s", len(procs), stage)
    return procs


def stop_servers(procs):
    if not procs:
        return
    os.environ.pop("BEST_SYSTEM_SERVER_DIR", None)
    for p_, q, lf in procs:
        (q / "STOP").touch()
    for p_, q, lf in procs:
        try:
            p_.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p_.kill()                                  # our own server process
        lf.close()


def orchestrate(a):
    a.config = str(Path(a.config).resolve())
    cfg = load_cfg(a.config)
    a.gpu_cfg = cfg.get("gpu", {})
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logdir = PROJECT_ROOT / "logs" / "phase2"
    logdir.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", out.name)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(out / "pipeline.log", encoding="utf-8"),
              logging.FileHandler(logdir / f"best_system_{tag}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    checked = check_frozen(cfg)
    recs = collect_inputs(a.wav)
    end_stage = "speakers" if a.no_text_steps else ("text_rover" if a.no_fusion else "fusion")
    stages = STAGES[: STAGES.index(end_stage) + 1]
    use_vv = end_stage == "fusion" and cfg["fusion"]["voters"] == "v7" and not a.no_vibevoice
    tf = "onebest" if a.onebest else ("nbest_cn" if a.nbest_cn else cfg.get("text_fusion", "onebest"))
    a.text_fusion = tf
    use_nb = use_vv and tf == "nbest_cn"
    if not use_vv:
        stages = [x for x in stages if x != "vibevoice"]
    if not use_nb:
        stages = [x for x in stages if x != "asr_nbest"]
    target = {"speakers": R4, "text_rover": R7, "fusion": FINAL18 if use_nb else (FINAL if use_vv else FINAL6)}[end_stage]
    log.info("best_system: %d recording(s) -> %s; target system %s; stages %s; jobs %d%s", len(recs), out, target,
             stages, a.jobs, f"; reuse MOSS from {a.reuse_moss}" if a.reuse_moss else "")
    log.info("config %s: %s", a.config, json.dumps(cfg, ensure_ascii=False))
    write_json(out / "config_used.json", {"config_file": str(a.config), "config": cfg, "checked_constants": checked,
                                          "argv": sys.argv, "target_system": target, "stages": stages})
    wss = {}
    for rec, src in recs.items():
        ws = WS(out, rec)
        ws.setup()
        write_json(ws.dir / "source.json", {"source": str(src), "rec": rec})
        wss[rec] = ws
    status = {rec: {} for rec in recs}
    notes = {rec: [] for rec in recs}
    t_all = time.time()
    extra = {"moss": ["--reuse-moss", str(Path(a.reuse_moss).resolve())] if a.reuse_moss else [],
             "vibevoice": ["--reuse-vibevoice", str(Path(a.reuse_vibevoice).resolve())] if a.reuse_vibevoice else [],
             "fusion": (["--no-vibevoice"] if not use_vv else []) + ["--text-fusion", tf],
             "speakers": ["--no-self-overlap"] if a.no_self_overlap else [],
             "audio": ["--allow-downmix"] if a.allow_downmix else []}

    def blocked(rec, s):
        return any(status[rec].get(d, ("missing",))[0] != "ok" for d in DEPS[s])

    def one(rec, s):
        if blocked(rec, s):
            return
        if s == "fusion":       # cheap CPU stage: recompute when the cached result was fused for another voter set
            d = wss[rec].done("fusion")
            want_vv = use_vv and status[rec].get("vibevoice", ("missing",))[0] == "ok"
            want_nb = want_vv and use_nb and status[rec].get("asr_nbest", ("missing",))[0] == "ok"
            if d is not None and d["info"].get("system") != (FINAL18 if want_nb else FINAL if want_vv else FINAL6):
                (wss[rec].stage("fusion") / "done.json").unlink()
        up = {}
        for d in HASH_DEPS[s]:
            x = status[rec].get(d)
            if x and x[0] == "ok":      # param hash (+ result status when it is not a normal result, e.g. degraded)
                inf = x[1].get("info") if isinstance(x[1].get("info"), dict) else {}
                tag = inf.get("status") or ("degraded" if inf.get("degraded") else "")
                up[d] = (x[1].get("param_hash") or "legacy") + (f"|{tag}" if tag else "")
            else:
                up[d] = x[0] if x else "absent"
        ph = stage_hash(s, cfg, a, wss[rec], up)
        status[rec][s] = run_stage(wss[rec], s, a, extra.get(s, ()), ph, notes[rec])

    for s in stages:
        servers = start_servers(out, s, cfg) if a.schedule == "stage-major" else None
        if s in GPU_STAGES or a.jobs <= 1:
            try:
                for rec in recs:
                    one(rec, s)
            finally:
                stop_servers(servers)
        else:
            with ThreadPoolExecutor(a.jobs) as ex:
                list(ex.map(lambda r: one(r, s), recs))
    summary = {"out": str(out), "target_system": target, "config": str(a.config), "recordings": {},
               "started": time.strftime("%F %T", time.localtime(t_all))}
    for rec, ws in wss.items():
        system, hyps = None, None
        for sysn, s in SYSTEM_OF:
            if s in stages and status[rec].get(s, ("missing",))[0] == "ok":
                system = status[rec][s][1]["info"]["system"] if s == "fusion" else sysn
        if system is not None:
            hyps = write_outputs(ws, system, cfg, out, a.textgrid)
            if system != target:
                log.warning("%s: output is the fallback system %s (target %s)", rec, system, target)
        else:
            log.error("%s: no output (MOSS stage failed)", rec)
        summary["recordings"][rec] = rec_summary(ws, status[rec], system, hyps, cfg)
        summary["recordings"][rec]["fallbacks"] += notes[rec]
    bpath, base = load_health_baseline()
    systems = {rec: summary["recordings"][rec]["output_system"] for rec in wss}
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        hs = dict(zip(wss, ex.map(lambda r: run_health(wss[r], systems[r], a), wss)))
    for rec, h in hs.items():
        r = summary["recordings"][rec]
        aud = h.get("audio_s")
        for s_, x in r["stages"].items():
            h[f"wall_s.{s_}"] = x["wall_s"]
            h[f"rtf.{s_}"] = round(x["wall_s"] / aud, 4) if aud else None
        h["wall_s.total"] = r["wall_s_total"]
        h["rtf.total"] = round(r["wall_s_total"] / aud, 4) if aud else None
        h["_vv_expected"] = target == FINAL
        h["_flags"] = (health_flags(h, base) if "_error" not in h else []) + \
            [f"FALLBACK/DEGRADATION: {x}" for x in summary["recordings"][rec]["fallbacks"]]
        r["health"] = h
        for f_ in h["_flags"]:
            log.warning("%s health: %s", rec, f_)
    summary["health_baseline"] = str(bpath) if bpath else None
    write_health_md(out, summary, bpath, base)
    summary["wall_s_total"] = round(time.time() - t_all, 1)
    if a.score:
        if not a.ref_dir:
            raise SystemExit("--score needs --ref-dir")
        rows, means = score_outputs(out, list(recs), Path(a.ref_dir))
        summary["score"] = {"means": means, "rows": rows}
        for dev, m in means.items():
            log.info("score MEAN %s: cpCER %.2f", dev, 100 * m["cpCER"])
    write_json(out / "summary.json", summary)
    log.info("done in %.1f s; outputs in %s", summary["wall_s_total"], out)
    bad = [r for r, s in summary["recordings"].items() if s["output_system"] is None]
    return 1 if bad else 0


# ============================================================================ dev compare ====
def compare(a):
    """Segment-by-segment comparison of <out>/<rec>.jsonl with <ref-system>/<rec>.jsonl: start, end, text equal and
    speaker labels equal up to one bijection per recording."""
    from mtasr.ensemble.schema import read_jsonl
    out = Path(a.out)
    res, allok = {}, True
    for p in sorted(out.glob("*.jsonl")):
        rec = p.stem
        q = Path(a.ref_system) / f"{rec}.jsonl"
        if not q.exists():
            continue
        A, B = read_jsonl(p), read_jsonl(q)
        r = dict(n_out=len(A), n_ref=len(B))
        if len(A) != len(B):
            r["identical"] = False
            r["reason"] = "different number of segments"
        else:
            fwd, bwd, diffs = {}, {}, []
            for i, (x, y) in enumerate(zip(A, B)):
                why = []
                if abs(x.start - y.start) > 1e-9 or abs(x.end - y.end) > 1e-9:
                    why.append("time")
                if (x.text or "") != (y.text or ""):
                    why.append("text")
                if fwd.setdefault(x.speaker, y.speaker) != y.speaker or bwd.setdefault(y.speaker, x.speaker) != x.speaker:
                    why.append("speaker")
                if why:
                    diffs.append(dict(i=i, what=why, out=[x.speaker, x.start, x.end, x.text],
                                      ref=[y.speaker, y.start, y.end, y.text]))
            r.update(identical=not diffs, n_diff=len(diffs), speaker_map=fwd, diffs=diffs[:20],
                     n_text_diff=sum("text" in d["what"] for d in diffs),
                     n_speaker_diff=sum("speaker" in d["what"] for d in diffs),
                     n_time_diff=sum("time" in d["what"] for d in diffs))
        allok &= r["identical"]
        res[rec] = r
        print(f"{rec}: {'IDENTICAL' if r['identical'] else 'DIFFERS'} ({r['n_out']} vs {r['n_ref']} segments"
              + ("" if r["identical"] else f"; {r.get('n_diff', '?')} differing: text {r.get('n_text_diff')}, "
                 f"speaker {r.get('n_speaker_diff')}, time {r.get('n_time_diff')})") + ")")
    write_json(Path(a.report or out / "compare.json"), {"ref_system": str(a.ref_system), "all_identical": allok, "recordings": res})
    print("ALL IDENTICAL" if allok and res else "NOT ALL IDENTICAL")
    return 0 if allok and res else 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_stage":
        ap = argparse.ArgumentParser()
        ap.add_argument("--name", required=True, choices=STAGES)
        ap.add_argument("--out", required=True)
        ap.add_argument("--rec", required=True)
        ap.add_argument("--config", default=str(CFG_DEFAULT))
        ap.add_argument("--reuse-moss", default=None)
        ap.add_argument("--reuse-vibevoice", default=None)
        ap.add_argument("--no-vibevoice", action="store_true")
        ap.add_argument("--text-fusion", default="onebest", choices=["onebest", "nbest_cn"])
        ap.add_argument("--param-hash", default=None)
        ap.add_argument("--no-self-overlap", action="store_true")
        ap.add_argument("--allow-downmix", action="store_true")
        return stage_main(ap.parse_args(argv[1:]))
    if argv and argv[0] == "_health":
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--rec", required=True)
        ap.add_argument("--config", default=str(CFG_DEFAULT))
        ap.add_argument("--system", default="")
        return health_main(ap.parse_args(argv[1:]))
    if argv and argv[0] == "health-baseline":
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True, help="a pipeline output dir (e.g. the dev check run)")
        ap.add_argument("--dest", default=str(HEALTH_BASELINES[1]))
        a = ap.parse_args(argv[1:])
        summ = json.loads((Path(a.out) / "summary.json").read_text("utf-8"))
        hs = [r["health"] for r in summ["recordings"].values() if r.get("health") and "_error" not in r["health"]]
        keys = [k for k in hs[0] if not k.startswith("_") and all(isinstance(h.get(k), (int, float)) and
                                                                    not isinstance(h.get(k), bool) for h in hs)]
        write_json(a.dest, {"source": str(Path(a.out).resolve()), "n_recordings": len(hs), "recordings": list(summ["recordings"]),
                            "metrics": {k: {"mean": sum(h[k] for h in hs) / len(hs), "min": min(h[k] for h in hs),
                                            "max": max(h[k] for h in hs)} for k in keys}})
        print(f"wrote {a.dest} ({len(keys)} metrics over {len(hs)} recordings)")
        return 0
    if argv and argv[0] == "compare":
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--ref-system", required=True, help="hyps dir of the system to compare with")
        ap.add_argument("--report", default=None)
        return compare(ap.parse_args(argv[1:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", nargs="+", required=True, help="audio files and/or directories (non-recursive)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="parallel recordings for CPU stages (GPU stages sequential)")
    ap.add_argument("--reuse-moss", default=None, help="hyps dir with <rec>.jsonl MOSS beam-2 outputs to reuse")
    ap.add_argument("--reuse-vibevoice", default=None, help="hyps dir with <rec>.jsonl VibeVoice-ASR v2 outputs to reuse")
    ap.add_argument("--no-vibevoice", action="store_true",
                    help="stage 5 with the 6 round-12 voters only (round-12 system moss-fefuse__v6-F2-w3)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--nbest-cn", action="store_true", help="text_fusion = nbest_cn (round-18 system)")
    g.add_argument("--onebest", action="store_true", help="text_fusion = onebest (round-14 system)")
    ap.add_argument("--no-fusion", action="store_true", help="stop after stage 4 (round-7 system)")
    ap.add_argument("--no-text-steps", action="store_true", help="stop after stage 3 (round-4 system)")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--config", default=str(CFG_DEFAULT))
    ap.add_argument("--no-self-overlap", action="store_true",
                    help="optional R3-C constraint: centroid moves never create same-speaker overlap (off by default)")
    ap.add_argument("--allow-downmix", action="store_true",
                    help="downmix multichannel input even if the channels are not near-identical")
    ap.add_argument("--schedule", choices=["per-recording", "stage-major"], default="per-recording",
                    help="stage-major: ASR workers run as persistent servers (each model loaded once per stage)")
    ap.add_argument("--textgrid", action=argparse.BooleanOptionalAction, default=True,
                    help="also write <rec>.TextGrid (one tier per speaker)")
    return orchestrate(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main() or 0)
