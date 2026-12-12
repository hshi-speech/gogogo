"""Phase 2 R21: complete separation + single-speaker-ASR pipelines (P-TSE, P-CSS, P-MF2) with their own segmentation and
speaker attribution, scored standalone and fused with the adopted system at the system level (A anchor-privileged CN
voters, B pipeline ROVER without MOSS + MBR, C union). Pre-registration: results/phase2/r21/PREREG.md.

Library reuse (nothing modified): asr_ens (load / toks / nemo_of / candidates / align / ANCHOR / NEMO / WORKER_BATCH),
clean_seg_asr (MODELS / WORKERS / wait_gpu / gpu_free_gb / loso_shared), ovl_tse (enrol_segments / nemo_map / ENR_MAX /
_read16), ovl_retx (apply_edits), r17 (hyps_from_texts), r18 (seg_voters / nbest_list / votes_of / vote_detail / vv /
cls_ids / W_ANCHOR / texts_for), pipeline_fusion (score_many / oracle_own / p1_segments / mbr_dist), fe_fusion
(top_edits / apply / medoid_rover), fe_fusion2 (err_sets), diar_guided (diar), reattr2 (ERes2NetAugEmbedder),
tse.wesep (WeSepTSE), p2score. References only in `dev_*` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.r21 tse --key K          # GPU: WeSep whole-file streams, one recording / process
    .venv/bin/python -m mtasr.ensemble.r21 vad                  # CPU: Silero VAD on every stream
    .venv/bin/python -m mtasr.ensemble.r21 emb --key K          # GPU: ERes2Net-aug attribution of CSS / MF2 segments
    .venv/bin/python -m mtasr.ensemble.r21 asr --key K --model M  # GPU: ASR worker (all segment sets of that model)
    .venv/bin/python -m mtasr.ensemble.r21 gpu-all              # all of the above in order
    .venv/bin/python -m mtasr.ensemble.r21 standalone | a | b | c | report
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, Hyp, read_jsonl, write_jsonl, split_recording, \
    recordings
from . import asr_ens as E
from . import clean_seg_asr as CS

OUT = RESULTS_ROOT / "phase2" / "r21"
TSE_DIR = PROJECT_ROOT / "data" / "frontend" / "tse_wesep"
CSS_DIR = PROJECT_ROOT / "data" / "frontend" / "css_sc"
MF2_DIR = PROJECT_ROOT / "data" / "frontend" / "ss2"
SILERO = os.path.expanduser("~/.cache/torch/hub/snakers4_silero-vad_master")
RECS = recordings()
SR = 16000
NEED_GB = 10.0
WIN, OVL = 20.0, 2.0
VAD_DB, VAD_FLOOR_DB = -30.0, -90.0
VAD_KW = dict(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=100,
              max_speech_duration_s=15)
MIN_SEG, MAX_SEG, DIL = 0.6, 15.0, 0.3
MARGIN = 0.05
ADOPTED = "moss-r18__compose-insample"
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
PREFIX = "moss-r21"
SSP = "ss-asr"
GATE = 0.55
toks = E.toks

# segment sets: name -> models that transcribe it
SETS = {"tse-vad": ["fireredasr2", "qwen3asr"], "tse-nemo": ["fireredasr2", "qwen3asr"], "css": ["fireredasr2"],
        "mf2": ["fireredasr2"]}
# standalone pipelines: name -> (segment set, model)
PIPES = {"tse-fr": ("tse-vad", "fireredasr2"), "tse-qw": ("tse-vad", "qwen3asr"),
         "tse-fr-nemoseg": ("tse-nemo", "fireredasr2"), "tse-qw-nemoseg": ("tse-nemo", "qwen3asr"),
         "css-fr": ("css", "fireredasr2"), "mf2-fr": ("mf2", "fireredasr2")}
FUSE = ["tse-fr", "tse-qw", "css-fr", "mf2-fr"]


def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ============================================================================ enrolment / streams ====
@functools.lru_cache(maxsize=None)
def enrol(key):
    """{speaker: [(start, end)]} with >= 1 s of enrolment (ovl_retx rule)."""
    from . import ovl_tse as OT
    es = OT.enrol_segments(key)
    out = {}
    for s, v in es.items():
        tot = min(OT.ENR_MAX, sum(b - a for a, b in v))
        if tot >= 1.0:
            out[s] = v
    return dict(sorted(out.items()))


def enrol_audio(key, x):
    from . import ovl_tse as OT
    return {s: np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])[:int(OT.ENR_MAX * SR)]
            for s, v in enrol(key).items()}


def streams(key):
    """{stream name: (wav path, set kind)}; tse:<spk>, css:<j>, mf2:<j>."""
    sess, dev = split_recording(key)
    out = {f"tse:{s}": (TSE_DIR / key / f"{s}.wav", "tse") for s in enrol(key)}
    for j in range(3):
        out[f"css:{j}"] = (CSS_DIR / key / f"stream{j}.wav", "css")
    for j in (1, 2):
        out[f"mf2:{j}"] = (MF2_DIR / sess / f"{dev}.s{j}.wav", "mf2")
    return out


def _tse_whole(tse, y, enr):
    """WeSep over WIN s windows advanced by WIN s with OVL s overlap and linear cross-fade."""
    W, O = int(WIN * SR), int(OVL * SR)
    out = np.zeros(len(y), np.float32)
    wsum = np.zeros(len(y), np.float32)
    s = 0
    while s < len(y):
        e = min(len(y), s + W + O)
        seg = tse.extract(y[s:e], enr)
        w = np.ones(e - s, np.float32)
        if s > 0:
            w[:O] = np.linspace(0, 1, O, dtype=np.float32)[:e - s]
        if e < len(y):
            w[-O:] = np.minimum(w[-O:], np.linspace(1, 0, O, dtype=np.float32))
        out[s:e] += seg * w
        wsum[s:e] += w
        if e == len(y):
            break
        s += W
    return out / np.maximum(wsum, 1e-6)


def cmd_tse(key):
    import soundfile as sf
    import torch
    from . import ovl_tse as OT
    d = TSE_DIR / key
    if (d / "meta.json").exists():
        print(f"[r21] tse {key}: exists", flush=True)
        return
    waited = CS.wait_gpu(NEED_GB)
    t0 = time.time()
    x = OT._read16(key)
    enr = enrol_audio(key, x)
    from ..tse.wesep import WeSepTSE
    tse = WeSepTSE(device="cuda", max_enroll_s=OT.ENR_MAX)
    torch.cuda.reset_peak_memory_stats()
    d.mkdir(parents=True, exist_ok=True)
    per = {}
    for s, w in enr.items():
        t1 = time.time()
        y = _tse_whole(tse, x, w)
        sf.write(str(d / f"{s}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
        per[s] = round(time.time() - t1, 1)
        print(f"[r21] tse {key} {s}: {per[s]} s", flush=True)
    meta = dict(step="tse", recording=key, speakers=list(enr), enrol_s={s: round(len(w) / SR, 1) for s, w in enr.items()},
                no_enrol=sorted({h.speaker for h in E.load(E.ANCHOR, key)} - set(enr)), per_speaker_s=per,
                audio_s=round(len(x) / SR * len(enr), 1), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                gpu_wait_s=round(waited, 1), process_wall_s=round(time.time() - t0, 1), win_s=WIN, ovl_s=OVL)
    write_json(d / "meta.json", meta)
    log_gpu(meta)
    print(json.dumps(meta), flush=True)


# ============================================================================ VAD (CPU) ====
def _vad_one(key):
    import soundfile as sf
    import torch
    torch.set_num_threads(4)
    m, u = torch.hub.load(SILERO, "silero_vad", source="local", onnx=False, trust_repo=True)
    out = {}
    for name, (p, _) in streams(key).items():
        x, sr = sf.read(str(p), dtype="float32")
        assert sr == SR, p
        if x.ndim > 1:
            x = x.mean(1)
        r = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
        db = 20 * np.log10(r + 1e-12)
        if db < VAD_FLOOR_DB:
            out[name] = dict(rms_db=round(db, 1), segs=[])
            continue
        y = np.clip(x * (10 ** (VAD_DB / 20) / r), -1, 1).astype(np.float32)
        ts = u[0](torch.from_numpy(y), m, sampling_rate=SR, return_seconds=False, **VAD_KW)
        segs = [[round(t["start"] / SR, 3), round(t["end"] / SR, 3)] for t in ts]
        segs = [s for s in segs if s[1] - s[0] >= MIN_SEG]
        out[name] = dict(rms_db=round(db, 1), segs=segs)
    write_json(OUT / "vad" / f"{key}.json", out)
    return key, {n: round(sum(b - a for a, b in v["segs"]), 1) for n, v in out.items()}


def cmd_vad():
    from concurrent.futures import ProcessPoolExecutor
    todo = [k for k in RECS if not (OUT / "vad" / f"{k}.json").exists()]
    with ProcessPoolExecutor(6) as ex:
        for k, st in ex.map(_vad_one, todo):
            print(f"[r21] vad {k}: {st}", flush=True)


@functools.lru_cache(maxsize=None)
def vad(key):
    return json.loads((OUT / "vad" / f"{key}.json").read_text("utf-8"))


@functools.lru_cache(maxsize=None)
def nemoseg(key):
    """{speaker: [(a, b)]}: own Nemotron activity dilated by DIL, merged, >= MIN_SEG, split to <= MAX_SEG."""
    from . import ovl_tse as OT
    from .diar_guided import diar
    D = diar(E.NEMO, key)
    inv = {s: k for k, s in OT.nemo_map(key).items()}
    out = {}
    for s in enrol(key):
        k = inv.get(s)
        if k is None:
            out[s] = []
            continue
        a = np.concatenate([[False], D.act[:, k], [False]])
        on = np.flatnonzero(a[1:] & ~a[:-1])
        off = np.flatnonzero(~a[1:] & a[:-1])
        iv = [(max(0.0, D.t0 + i * D.hop - DIL), D.t0 + j * D.hop + DIL) for i, j in zip(on, off)]
        mg = []
        for x, y in iv:
            if mg and x <= mg[-1][1]:
                mg[-1][1] = max(mg[-1][1], y)
            else:
                mg.append([x, y])
        segs = []
        for x, y in mg:
            if y - x < MIN_SEG:
                continue
            n = int(np.ceil((y - x) / MAX_SEG))
            for t in range(n):
                segs.append((round(x + t * (y - x) / n, 3), round(x + (t + 1) * (y - x) / n, 3)))
        out[s] = segs
    return out


# ============================================================================ attribution (GPU) ====
def cmd_emb(key):
    import soundfile as sf
    import torch
    from . import ovl_tse as OT
    p = OUT / "emb" / f"{key}.json"
    if p.exists():
        print(f"[r21] emb {key}: exists", flush=True)
        return
    waited = CS.wait_gpu(NEED_GB)
    t0 = time.time()
    x = OT._read16(key)
    enr = enrol_audio(key, x)
    from .reattr2 import ERes2NetAugEmbedder
    emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)
    torch.cuda.reset_peak_memory_stats()

    def EMB(ws):
        e = np.asarray(emb.embed(list(ws)), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    spk = list(enr)
    EN = EMB([enr[s] for s in spk])
    out = {}
    for name, (wp, kind) in streams(key).items():
        if kind == "tse":
            continue
        segs = vad(key)[name]["segs"]
        if not segs:
            out[name] = []
            continue
        y, _ = sf.read(str(wp), dtype="float32")
        es = EMB([y[int(a * SR):int(b * SR)] for a, b in segs])
        rows = []
        for (a, b), e in zip(segs, es):
            c = EN @ e
            o = np.argsort(-c)
            best, sec = float(c[o[0]]), float(c[o[1]]) if len(o) > 1 else -1.0
            rows.append([a, b, spk[o[0]], round(best, 4), round(sec, 4), spk[o[0]] if best - sec >= MARGIN else None])
        out[name] = rows
    write_json(p, {"speakers": spk, "segs": out})
    meta = dict(step="emb", recording=key, n=sum(len(v) for v in out.values()),
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), gpu_wait_s=round(waited, 1),
                process_wall_s=round(time.time() - t0, 1))
    log_gpu(meta)
    print(json.dumps(meta), flush=True)


@functools.lru_cache(maxsize=None)
def attrib(key):
    return json.loads((OUT / "emb" / f"{key}.json").read_text("utf-8"))


# ============================================================================ ASR (GPU workers) ====
@functools.lru_cache(maxsize=None)
def seg_set(sname, key):
    """[(id, wav, start, end, speaker)] of a segment set, time order within stream."""
    st = streams(key)
    out = []
    if sname == "tse-vad":
        for s in enrol(key):
            n = f"tse:{s}"
            out += [(f"{n}|{j}", str(st[n][0]), a, b, s) for j, (a, b) in enumerate(vad(key)[n]["segs"])]
    elif sname == "tse-nemo":
        for s, segs in nemoseg(key).items():
            out += [(f"tse:{s}|{j}", str(st[f"tse:{s}"][0]), a, b, s) for j, (a, b) in enumerate(segs)]
    else:
        for n, rows in attrib(key)["segs"].items():
            if not n.startswith(sname + ":"):
                continue
            out += [(f"{n}|{j}", str(st[n][0]), r[0], r[1], r[5]) for j, r in enumerate(rows) if r[5] is not None]
    return tuple(out)


def asr_path(sname, model, key):
    return OUT / "asr" / sname / model / f"{key}.json"


def _sig(sname, key):
    return [[i, round(a, 3), round(b, 3)] for i, _, a, b, _ in seg_set(sname, key)]


def asr_cached(sname, model, key):
    p = asr_path(sname, model, key)
    return p.exists() and json.loads(p.read_text("utf-8")).get("sig") == _sig(sname, key)


def cmd_asr(key, model):
    todo = [s for s, ms in SETS.items() if model in ms and not asr_cached(s, model, key)]
    if not todo:
        print(f"[r21] asr {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    tmp = OUT / "asr" / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{model}-{key}-in.json", tmp / f"{model}-{key}-out.json"
    items = [{"id": f"{s}#{i}", "wav": w, "start": a, "end": b} for s in todo for i, w, a, b, _ in seg_set(s, key)]
    inp.write_text(json.dumps({"pad": 0.0, "items": items}), "utf-8")
    waited = CS.wait_gpu(NEED_GB)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[r21] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    by = {it["id"]: it for it in res["items"]}
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    for s in todo:
        its = {i: {"text": by[f"{s}#{i}"]["text"], "confidence": by[f"{s}#{i}"]["confidence"]}
               for i, *_ in seg_set(s, key)}
        write_json(asr_path(s, model, key), {"sig": _sig(s, key), "items": its, "meta": meta})
    log_gpu({"step": "asr", "model": model, "recording": key, "sets": todo, "n": len(items), **meta})
    out.unlink()
    inp.unlink()


def cmd_gpu_all():
    py = sys.executable
    for k in RECS:
        subprocess.run([py, "-m", "mtasr.ensemble.r21", "tse", "--key", k], check=True, cwd=str(PROJECT_ROOT))
    cmd_vad()
    for k in RECS:
        subprocess.run([py, "-m", "mtasr.ensemble.r21", "emb", "--key", k], check=True, cwd=str(PROJECT_ROOT))
    for m in ("qwen3asr", "fireredasr2"):
        for k in RECS:
            subprocess.run([py, "-m", "mtasr.ensemble.r21", "asr", "--key", k, "--model", m], check=True,
                           cwd=str(PROJECT_ROOT))


# ============================================================================ pipelines ====
@functools.lru_cache(maxsize=None)
def pipe_hyps(p, key):
    sname, model = PIPES[p]
    c = json.loads(asr_path(sname, model, key).read_text("utf-8"))
    assert c["sig"] == _sig(sname, key), (p, key)
    sess, dev = split_recording(key)
    name = f"{SSP}__{p}"
    hs = []
    for i, w, a, b, s in seg_set(sname, key):
        t = c["items"][i]["text"] or ""
        if toks(t):
            hs.append(Hyp(sess, dev, s, a, b, t, None, name, {"r21": p, "seg": i}))
    return tuple(sorted(hs, key=lambda h: (h.start, h.end)))


def score_many(items):
    from . import pipeline_fusion as PF
    return PF.score_many(items, jobs=12)


def dmean(per, dev, x="cpCER"):
    return float(np.mean([per[k][x] for k in RECS if k.endswith(dev)]))


def cmd_standalone():
    names = {p: f"{SSP}__{p}" for p in PIPES}
    for p, n in names.items():
        for k in RECS:
            write_jsonl(list(pipe_hyps(p, k)), HYPS_ROOT / n / f"{k}.jsonl")
    sc = score_many([(n, k, list(pipe_hyps(p, k))) for p, n in names.items() for k in RECS])
    rows = []
    for p, n in names.items():
        sname, _ = PIPES[p]
        for k in RECS:
            hs = pipe_hyps(p, k)
            rows.append(dict(system=n, recording=k, n_speakers=len({h.speaker for h in hs}), n_segs=len(hs),
                             seg_audio_min=round(sum(b - a for _, _, a, b, _ in seg_set(sname, k)) / 60, 1),
                             **sc[(n, k)]))
    write_json(OUT / "standalone.json", rows)
    subprocess.run([sys.executable, "scripts/score_systems.py", "--out", str(OUT / "scored" / "standalone"), "--title",
                    "R21 SS+ASR pipelines (standalone)", *names.values()], check=True, cwd=str(PROJECT_ROOT))


# ============================================================================ mapping ====
@functools.lru_cache(maxsize=None)
def anchor_nemo(key):
    return tuple(E.nemo_of(E.ANCHOR, key))


@functools.lru_cache(maxsize=None)
def lab2col(key):
    m = {}
    for h, n in zip(E.load(E.ANCHOR, key), anchor_nemo(key)):
        if n is not None:
            m[h.speaker] = n
    return m


@functools.lru_cache(maxsize=None)
def pipe_cols(p, key):
    hs = list(pipe_hyps(p, key))
    l2c = lab2col(key)
    return hs, [l2c.get(h.speaker) for h in hs]


def cands_for(p, key, spans):
    hs, nm = pipe_cols(p, key)
    starts = [h.start for h in hs]
    md = max((h.end - h.start for h in hs), default=0.0)
    return [E.candidates(a, b, n, hs, nm, starts, md) for a, b, n in spans]


@functools.lru_cache(maxsize=None)
def cls_ids(key):
    from . import r18
    return r18.cls_ids(key)[0]


@functools.lru_cache(maxsize=None)
def pipe_cand(p, key):
    """{i: chars | None} for every anchor segment of CD | S."""
    anc = E.load(E.ANCHOR, key)
    an = anchor_nemo(key)
    ids = sorted(cls_ids(key)["CD"] + cls_ids(key)["S"])
    return dict(zip(ids, cands_for(p, key, [(anc[i].start, anc[i].end, an[i]) for i in ids])))


# ============================================================================ A ====
XSETS = {"TSEfr": ["tse-fr"], "TSEfrqw": ["tse-fr", "tse-qw"], "CSS": ["css-fr"], "MF2": ["mf2-fr"],
         "ALL": ["tse-fr", "tse-qw", "css-fr", "mf2-fr"]}
CONFIGS = {f"{c}-{x}": (c, x) for c in ("CD", "S") for x in XSETS}


def seg_fuse(key, cls, i, extra):
    from . import r18
    base = toks(E.load(E.ANCHOR, key)[i].text)
    hyps = []
    for name, model, recs, old in r18.seg_voters(key, cls, i):
        for c, cf, cb, p in r18.nbest_list(model, recs, 5):
            hyps.append(r18.votes_of(base, c, cf, cb, p, 0))
    if cls == "S":
        v = r18.vv(key).get(i)
        if v is not None:
            v = list(v)
            hyps.append(r18.votes_of(base, v, [1.0] * len(v), 1.0, 1.0, 0))
    for p in extra:
        c = pipe_cand(p, key)[i]
        if c is not None:
            c = list(c)
            hyps.append(r18.votes_of(base, c, [1.0] * len(c), 1.0, 1.0, 0))
    t, ed = r18.vote_detail(base, hyps, r18.W_ANCHOR[cls])
    return base, t, ed


@functools.lru_cache(maxsize=None)
def class_out(key, cls, x):
    extra = tuple(XSETS[x]) if x else ()
    return {i: seg_fuse(key, cls, i, extra) for i in cls_ids(key)[cls]}


@functools.lru_cache(maxsize=None)
def adopted(key):
    return tuple(read_jsonl(HYPS_ROOT / ADOPTED / f"{key}.jsonl"))


def texts_for(key, cd_x, s_x):
    t = ["".join(toks(h.text)) for h in adopted(key)]
    for cls, x in (("CD", cd_x), ("S", s_x)):
        if x is None:
            continue
        for i, (_, s, _) in class_out(key, cls, x).items():
            t[i] = s
    return t


def build(key, cd_x, s_x, name):
    from . import r17
    return r17.hyps_from_texts(key, texts_for(key, cd_x, s_x), name, r21=f"CD:{cd_x}|S:{s_x}")


def repro_check():
    mism = {}
    for k in RECS:
        t = ["".join(toks(h.text)) for h in E.load(E.ANCHOR, k)]
        for cls in ("CD", "S"):
            for i, (_, s, _) in class_out(k, cls, "").items():
                t[i] = s
        mism[k] = sum(a != "".join(toks(h.text)) for a, h in zip(t, adopted(k)))
    return mism


def cfg_spec(c):
    cls, x = CONFIGS[c]
    return (x, None) if cls == "CD" else (None, x)


def vs_adopted(key, hyps):
    ad = adopted(key)
    if len(hyps) != len(ad):
        ins = [h for h in hyps if (h.provenance or {}).get("r21_union")]
        return dict(seg_changed=len(ins), chars_changed=sum(len(toks(h.text)) for h in ins))
    seg = ch = 0
    for a, h in zip(ad, hyps):
        if toks(a.text) != toks(h.text):
            seg += 1
            ch += Levenshtein.distance(toks(a.text), toks(h.text))
    return dict(seg_changed=seg, chars_changed=ch)


@functools.lru_cache(maxsize=None)
def adopted_scores():
    sc = score_many([(ADOPTED, k, list(adopted(k))) for k in RECS])
    return {k: sc[(ADOPTED, k)] for k in RECS}


def family_eval(fam, variants):
    """variants {cfg: {key: hyps}} -> rows (in-sample + LOSO composite written to hyps/), selection."""
    items = [(f"{PREFIX}__{c}", k, per[k]) for c, per in variants.items() for k in RECS]
    sc = score_many(items)
    rows = []
    for c, per in variants.items():
        for k in RECS:
            write_jsonl(per[k], HYPS_ROOT / f"{PREFIX}__{c}" / f"{k}.jsonl")
            rows.append(dict(family=fam, kind="in-sample", system=f"{PREFIX}__{c}", cfg=c, recording=k,
                             **sc[(f"{PREFIX}__{c}", k)], **vs_adopted(k, per[k])))
    grid = {c: {k: sc[(f"{PREFIX}__{c}", k)]["cpCER"] for k in RECS} for c in variants}
    sel = CS.loso_shared(grid)
    name = f"{PREFIX}__loso-{fam}"
    per = {}
    for k in RECS:
        c = sel[split_recording(k)[0]]
        per[k] = [h.replace(system=name) for h in variants[c][k]]
        write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        r = dict(family=fam, kind="LOSO", system=name, cfg=c, recording=k, **sc[(f"{PREFIX}__{c}", k)],
                 **vs_adopted(k, per[k]))
        if len(per[k]) == len(adopted(k)):
            r.update(E.oracle_changes(k, list(adopted(k)), per[k]))
        rows.append(r)
    return rows, sel


def rule(rows):
    lo = [r for r in rows if r["kind"] == "LOSO"]
    ad = adopted_scores()
    m = {d: float(np.mean([r["cpCER"] for r in lo if r["recording"].endswith(d)])) for d in DEVICES}
    worst = max(r["cpCER"] - ad[r["recording"]]["cpCER"] for r in lo)
    ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
    return dict(D1=m["D1"], R1=m["R1"], worst=worst, passed=ok)


# ---------------------------------------------------------------------------- dev (ORACLE) ----
def old_voters(key, cls, i):
    """Existing voters' 1-best [(name, chars)] (CD: FR, QW; S: 6 front-end voters + VV if covered)."""
    from . import r18
    vs = [(n, toks(old)) for n, _, _, old in r18.seg_voters(key, cls, i)]
    if cls == "S":
        v = r18.vv(key).get(i)
        if v is not None:
            vs.append(("VV", list(v)))
    return vs


NEW_GROUPS = {"TSEfr": ["tse-fr"], "TSEqw": ["tse-qw"], "TSE": ["tse-fr", "tse-qw"], "CSS": ["css-fr"],
              "MF2": ["mf2-fr"], "ANY": FUSE}


def dev_rows():
    from . import fe_fusion as FF
    from . import fe_fusion2 as FF2
    from . import pipeline_fusion as PF
    from . import ovl_retx as RX
    cer, prec, ab = [], [], []
    errs = defaultdict(set)
    for k in RECS:
        ref = PF.oracle_own(k, 0.0)
        pc = {p: pipe_cand(p, k) for p in FUSE}
        for cls in ("CD", "S"):
            ids = cls_ids(k)[cls]
            for p in FUSE:
                ab.append(dict(recording=k, cls=cls, pipeline=p, n=len(ids),
                               abstain=sum(pc[p][i] is None for i in ids)))
            for i in ids:
                r = ref[i]
                base = toks(E.load(E.ANCHOR, k)[i].text)
                old = old_voters(k, cls, i)
                hyp = {"MOSS": base, **dict(old)}
                for p in FUSE:
                    if pc[p][i] is not None:
                        hyp[p] = list(pc[p][i])
                row = dict(recording=k, cls=cls, i=i, n_ref=len(r))
                for n, h in hyp.items():
                    row[n] = Levenshtein.distance(h, r)
                    errs[(cls, n)] |= {(k, i, *x) for x in FF2.err_sets(h, r)[0]}
                cer.append(row)
                e0 = Levenshtein.distance(base, r)

                def rec(var, new):
                    new = list(new)
                    if new != base:
                        prec.append(dict(recording=k, cls=cls, i=i, var=var, changed=Levenshtein.distance(base, new),
                                         net=Levenshtein.distance(new, r) - e0))
                oa = [(n, *E.align(base, c)) for n, c in old]
                rec("old-only", FF.apply(base, FF.top_edits(base, oa)))
                for g, members in NEW_GROUPS.items():
                    na = [(p, *E.align(base, list(pc[p][i]))) for p in members if pc[p][i] is not None]
                    if not na:
                        continue
                    cells = defaultdict(list)
                    for e in FF.top_edits(base, oa + na):
                        ko = sum(1 for n in e[3] if n not in members)
                        cells[(ko, any(n in members for n in e[3]))].append(e)
                    for (ko, v), es in cells.items():
                        rec(f"{g}|k_old={ko}|new={int(v)}", FF.apply(base, es))
                for c, (cc, x) in [*CONFIGS.items(), ("CHK-" + cls, (cls, ""))]:
                    if cc != cls:
                        continue
                    _, t, ed = class_out(k, cls, x)[i]
                    if ed:
                        sub = {g: o for kd, g, o, _ in ed if kd != "ins"}
                        ins = {g: o for kd, g, o, _ in ed if kd == "ins"}
                        rec(f"cfg:{c}", RX.apply_edits(base, sub, ins))
    return cer, prec, ab, errs


def dev_jaccard(cer, errs):
    out = []
    for cls in ("CD", "S"):
        olds = ["MOSS", "FR", "QW"] if cls == "CD" else ["MOSS", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse",
                                                          "QW_sep", "VV"]
        for p in FUSE:
            cov = {(r["recording"], r["i"]) for r in cer if r["cls"] == cls and p in r and r[p] is not None
                   and not (isinstance(r[p], float) and np.isnan(r[p]))}
            sets = {v: {e for e in errs[(cls, v)] if (e[0], e[1]) in cov} for v in olds + FUSE}
            for v in olds + FUSE:
                if v == p:
                    continue
                a, b = sets[p], sets[v]
                out.append(dict(cls=cls, pipeline=p, other=v, n_cov=len(cov), J_same=len(a & b) / max(1, len(a | b))))
    return out


def prec_table(df):
    import pandas as pd
    out = []
    groups = [(f"{c}|pooled", df[df.cls == c]) for c in ("CD", "S")]
    groups += [(f"{c}|{k}", df[(df.cls == c) & (df.recording == k)]) for c in ("CD", "S") for k in RECS]
    for name, g in groups:
        a = g.groupby("var").agg(changed=("changed", "sum"), net=("net", "sum"), n_seg=("i", "size"))
        for var, r in a.iterrows():
            out.append(dict(group=name, var=var, n_seg=int(r.n_seg), changed=int(r.changed), net=int(r.net),
                            prec=(r.changed - r.net) / (2 * r.changed) if r.changed else float("nan")))
    return pd.DataFrame(out)


def cmd_a():
    import pandas as pd
    od = OUT / "a"
    od.mkdir(parents=True, exist_ok=True)
    mism = repro_check()
    print("[r21] reproduction mismatches vs adopted:", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    cer, prec, ab, errs = dev_rows()
    pd.DataFrame(cer).to_csv(od / "dev_cer.csv", index=False)
    pd.DataFrame(ab).to_csv(od / "abstention.csv", index=False)
    pd.DataFrame(dev_jaccard(cer, errs)).to_csv(od / "dev_jaccard.csv", index=False)
    df = pd.DataFrame(prec)
    df.to_csv(od / "dev_prec_segments.csv", index=False)
    pt = prec_table(df)
    pt.to_csv(od / "prec.csv", index=False)

    def pooled(c, cls):
        r = pt[(pt.group == f"{cls}|pooled") & (pt["var"] == f"cfg:{c}")]
        return float(r.prec.iloc[0]) if len(r) else float("nan")
    pp = {c: pooled(c, CONFIGS[c][0]) for c in CONFIGS}
    pp.update({f"CHK-{c}": pooled(f"CHK-{c}", c) for c in ("CD", "S")})
    gated = [c for c in CONFIGS if pp[c] >= GATE]
    print("[r21] pooled precision", json.dumps(pp), "gated", gated, flush=True)
    rows_all, sels = [], {}
    for fam in ("CD", "S"):
        g = [c for c in CONFIGS if CONFIGS[c][0] == fam and c in gated]
        if not g:
            continue
        var = {c: {k: build(k, *cfg_spec(c), f"{PREFIX}__{c}") for k in RECS} for c in g}
        rows, sel = family_eval(fam, var)
        rows_all += rows
        sels[fam] = sel
        print(f"[r21] family {fam}", sel, json.dumps(rule(rows)), flush=True)
    if "CD" in sels and "S" in sels:
        name = f"{PREFIX}__loso-CDxS"
        per = {}
        for k in RECS:
            s = split_recording(k)[0]
            per[k] = build(k, CONFIGS[sels["CD"][s]][1], CONFIGS[sels["S"][s]][1], name)
            write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        sc = score_many([(name, k, per[k]) for k in RECS])
        for k in RECS:
            s = split_recording(k)[0]
            r = dict(family="CDxS", kind="LOSO", system=name, cfg=f"{sels['CD'][s]}+{sels['S'][s]}", recording=k,
                     **sc[(name, k)], **vs_adopted(k, per[k]))
            r.update(E.oracle_changes(k, list(adopted(k)), per[k]))
            rows_all.append(r)
        print("[r21] CDxS", json.dumps(rule([r for r in rows_all if r["family"] == "CDxS"])), flush=True)
    write_json(od / "scores.json", {"pooled_prec": pp, "gated": gated, "sel": sels, "rows": rows_all,
                                    "adopted": adopted_scores(), "repro_mismatch": mism})


# ============================================================================ B ====
def b_rover(key):
    from . import fe_fusion as FF
    from . import pipeline_fusion as PF
    from .diar_guided import diar
    spk = diar(E.NEMO, key).speakers
    spans = [(a, b, spk.index(s)) for a, b, s in PF.p1_segments(key)]
    cand = {p: cands_for(p, key, spans) for p in FUSE}
    sess, dev = split_recording(key)
    name = f"{SSP}__B-rover"
    out, st = [], defaultdict(int)
    for j, (a, b, n) in enumerate(spans):
        cs = [list(cand[p][j]) for p in FUSE if cand[p][j] is not None]
        st[f"n_voters_{len(cs)}"] += 1
        t = FF.medoid_rover(cs)
        if toks("".join(t)):
            out.append(Hyp(sess, dev, f"N{n}", a, b, "".join(t), None, name, {"n_voters": len(cs)}))
    return out, dict(st)


def b_systems(key):
    sy = {"adopted": list(adopted(key)),
          "B-rover": list(read_jsonl(HYPS_ROOT / f"{SSP}__B-rover" / f"{key}.jsonl"))}
    for p in FUSE:
        sy[p] = list(pipe_hyps(p, key))
    return sy


def _mbr_task(key):
    from . import pipeline_fusion as PF
    sy = b_systems(key)
    D = {}
    for a in ("adopted", "B-rover"):
        for b in sy:
            if a == b:
                continue
            for x, y in ((a, b), (b, a)):
                if f"{x}>{y}" not in D:
                    D[f"{x}>{y}"] = PF.mbr_dist(sy[x], sy[y])
    tot = {a: sum(0.5 * (D[f"{a}>{b}"] + D[f"{b}>{a}"]) for b in sy if b != a) for a in ("adopted", "B-rover")}
    pick = min(("adopted", "B-rover"), key=lambda a: (tot[a], a != "adopted"))
    return key, D, tot, pick


def cmd_b():
    from concurrent.futures import ProcessPoolExecutor
    od = OUT / "b"
    od.mkdir(parents=True, exist_ok=True)
    rov, stats = {}, {}
    for k in RECS:
        rov[k], stats[k] = b_rover(k)
        write_jsonl(rov[k], HYPS_ROOT / f"{SSP}__B-rover" / f"{k}.jsonl")
    with ProcessPoolExecutor(6) as ex:
        mbr = {k: (D, tot, pick) for k, D, tot, pick in ex.map(_mbr_task, RECS)}
    name = f"{PREFIX}__B-mbr"
    mb = {}
    for k in RECS:
        mb[k] = [h.replace(system=name) for h in b_systems(k)[mbr[k][2]]]
        write_jsonl(mb[k], HYPS_ROOT / name / f"{k}.jsonl")
    sc = score_many([(f"{SSP}__B-rover", k, rov[k]) for k in RECS] + [(name, k, mb[k]) for k in RECS])
    rows = [dict(system=n, recording=k, kind="in-sample" if "rover" in n else "LOSO (reference-free pick)",
                 n_speakers=len({h.speaker for h in (rov[k] if "rover" in n else mb[k])}), **m)
            for (n, k), m in sc.items()]
    write_json(od / "scores.json", {"rows": rows, "rover_stats": stats,
                                    "mbr": {k: {"dist": v[0], "total": v[1], "pick": v[2]} for k, v in mbr.items()}})
    print("[r21] B-mbr picks", json.dumps({k: v[2] for k, v in mbr.items()}), flush=True)


# ============================================================================ C ====
C_CONFIGS = {"C-vad-t0.3": ("tse-fr", 0.3), "C-vad-t0.5": ("tse-fr", 0.5),
             "C-nemo-t0.3": ("tse-fr-nemoseg", 0.3), "C-nemo-t0.5": ("tse-fr-nemoseg", 0.5)}


def union(key, cfg):
    p, t = C_CONFIGS[cfg]
    ad = list(adopted(key))
    by = defaultdict(list)
    for h in ad:
        by[h.speaker].append((h.start, h.end))
    name = f"{PREFIX}__{cfg}"
    ins, st = [], defaultdict(int)
    for h in pipe_hyps(p, key):
        a, b = h.start, h.end
        if b - a < 1.0 or not toks(h.text):
            continue
        ov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in by[h.speaker])
        if ov < t * (b - a):
            ins.append(h.replace(system=name, text="".join(toks(h.text)),
                                 provenance={"r21_union": cfg, "src": p, "seg": (h.provenance or {}).get("seg")}))
            st["inserted"] += 1
            st["inserted_chars"] += len(toks(h.text))
            st["inserted_s"] += round(b - a, 2)
    out = sorted([h.replace(system=name) for h in ad] + ins, key=lambda h: (h.start, h.end))
    return out, dict(st)


def cmd_c():
    od = OUT / "c"
    od.mkdir(parents=True, exist_ok=True)
    var, stats = {}, {}
    for c in C_CONFIGS:
        var[c] = {}
        for k in RECS:
            var[c][k], stats[f"{c}|{k}"] = union(k, c)
    rows, sel = family_eval("C", var)
    print("[r21] C", sel, json.dumps(rule(rows)), flush=True)
    write_json(od / "scores.json", {"rows": rows, "sel": sel, "stats": stats, "adopted": adopted_scores()})


# ============================================================================ report ====
def _sys_table(rows, csv, part):
    import pandas as pd
    ad = {k: v["cpCER"] for k, v in adopted_scores().items()}
    t = []
    for name in dict.fromkeys(r["system"] for r in rows):
        rr = [r for r in rows if r["system"] == name]
        d = dict(system=name, kind=rr[0]["kind"],
                 D1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("D1")])), 2),
                 R1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("R1")])), 2))
        for r in rr:
            d[r["recording"].replace("2026", "")] = f"{r['cpCER']:.2f} ({r['cpCER'] - ad[r['recording']]:+.2f})"
        d["worst Δ"] = round(max(r["cpCER"] - ad[r["recording"]] for r in rr), 2)
        for dv in DEVICES:
            d[f"S/I/D {dv}"] = "/".join(f"{np.mean([r[x] for r in rr if r['recording'].endswith(dv)]):.2f}"
                                        for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["chars changed/inserted"] = sum(r.get("chars_changed", 0) for r in rr)
        if rr[0]["kind"] == "LOSO":
            d["picks"] = " ".join(f"{split_recording(r['recording'])[0]}:{r['cfg']}" for r in rr
                                  if r["recording"].endswith("D1"))
            if "o_improved" in rr[0]:
                d["ORACLE better/worse segs"] = f"{sum(r['o_improved'] for r in rr)}/{sum(r['o_worse'] for r in rr)}"
        t.append(d)
        for r in rr:
            csv.append(dict(part=part, **r))
    return md_table(pd.DataFrame(t))


def _std_table(rows, csv, part):
    import pandas as pd
    t = []
    for name in dict.fromkeys(r["system"] for r in rows):
        rr = {r["recording"]: r for r in rows if r["system"] == name}
        d = dict(system=name, **{dv: round(np.mean([rr[k]["cpCER"] for k in RECS if k.endswith(dv)]), 2)
                                  for dv in DEVICES})
        for k in RECS:
            d[k.replace("2026", "")] = round(rr[k]["cpCER"], 2)
        for dv in DEVICES:
            d[f"S/I/D {dv}"] = "/".join(f"{np.mean([rr[k][x] for k in RECS if k.endswith(dv)]):.1f}"
                                        for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["CER D1/R1"] = "/".join(f"{np.mean([rr[k]['CER'] for k in RECS if k.endswith(x)]):.1f}" for x in DEVICES)
        d["DER D1/R1"] = "/".join(f"{np.mean([rr[k]['DER'] for k in RECS if k.endswith(x)]):.1f}"
                                  if all(rr[k].get('DER') is not None for k in RECS) else "-" for x in DEVICES)
        if "n_speakers" in next(iter(rr.values())):
            d["#spk per rec"] = " ".join(str(rr[k]["n_speakers"]) for k in RECS)
        t.append(d)
        for r in rr.values():
            csv.append(dict(part=part, **r))
    return md_table(pd.DataFrame(t))


def gpu_minutes():
    g = [json.loads(x) for x in (OUT / "gpu_runs.jsonl").read_text().splitlines() if x.strip()]
    by = defaultdict(float)
    peak = defaultdict(float)
    for x in g:
        st = x.get("step") if x.get("step") != "asr" else f"asr-{x.get('model')}"
        by[st] += x.get("process_wall_s", 0) / 60
        peak[st] = max(peak[st], x.get("peak_mem_gb", 0))
    return {k: (round(v, 1), round(peak[k], 2)) for k, v in by.items()}


def cmd_report():
    import pandas as pd
    L = ["# R21 — complete SS + single-speaker-ASR pipelines (P-TSE, P-CSS, P-MF2), standalone and fused with the "
         "adopted system", ""]
    it = OUT / "interpretation.md"
    if it.exists():
        L += [it.read_text("utf-8"), ""]
    csv = []
    ad = adopted_scores()
    L += [f"Adopted `{ADOPTED}`: D1 {np.mean([ad[k]['cpCER'] for k in RECS if k.endswith('D1')]):.2f} / R1 "
          f"{np.mean([ad[k]['cpCER'] for k in RECS if k.endswith('R1')]):.2f} in-sample, LOSO 31.21 / 31.44. "
          "All standalone numbers are in-sample with no tuned parameter (= their LOSO).", ""]
    # ---- front-end / segmentation stats
    st = []
    for k in RECS:
        v = vad(k)
        m = json.loads((TSE_DIR / k / "meta.json").read_text())
        at = attrib(k)["segs"]
        for kind in ("tse", "css", "mf2"):
            names = [n for n in v if n.startswith(kind + ":")]
            d = dict(recording=k, front_end=kind, streams=len(names),
                     vad_speech_min=round(sum(b - a for n in names for a, b in v[n]["segs"]) / 60, 1),
                     vad_segs=sum(len(v[n]["segs"]) for n in names))
            if kind == "tse":
                d["nemoseg_min"] = round(sum(b - a for s in nemoseg(k).values() for a, b in s) / 60, 1)
                d["enrol_s"] = " ".join(f"{a}:{b}" for a, b in m["enrol_s"].items())
                d["no_stream"] = ",".join(m["no_enrol"])
            else:
                rows = [r for n in names for r in at.get(n, [])]
                d["assigned"] = sum(r[5] is not None for r in rows)
                d["abstain_rate"] = round(sum(r[5] is None for r in rows) / max(1, len(rows)), 3)
                d["median_margin"] = round(float(np.median([r[3] - r[4] for r in rows])) if rows else float("nan"), 3)
            st.append(d)
    L += ["## Front-ends, segmentation, attribution (reference-free)", "",
          md_table(pd.DataFrame(st).fillna("")), "",
          "Nemotron speech per recording ≈ 20 min; TSE streams are one per enrolled speaker, so the summed VAD time of "
          "the TSE streams is K × the speech the VAD hears on a stream.", ""]
    # ---- standalone
    sa = json.loads((OUT / "standalone.json").read_text())
    L += ["## Standalone SS+ASR pipelines (cpCER %, dev, in-sample = LOSO; no parameters)", "",
          _std_table(sa, csv, "standalone"), "",
          "Reference points: adopted 31.18 / 31.41; MOSS alone 38.72 / ≈37; P1 Nemotron-segmented FireRed cascade "
          "39.27 / 37.35. Re-scored with `scripts/score_systems.py` → `scored/standalone/`.", ""]
    # ---- A
    od = OUT / "a"
    ab = pd.read_csv(od / "abstention.csv")
    ab["rate"] = ab.abstain / ab.n
    piv = ab.assign(rec=ab.recording.str.replace("2026", "")).pivot_table(index=["pipeline", "cls"], columns="rec",
                                                                         values="rate").round(3)
    pooled = ab.groupby(["pipeline", "cls"]).apply(lambda g: round(g.abstain.sum() / g.n.sum(), 3)).rename("pooled")
    L += ["## A. Pipelines as 1-best voters in the adopted CN fusion", "",
          "### Abstention per pipeline × class (no same-speaker segment ≥ 50 % overlap, or speaker unmapped)", "",
          md_table(piv.join(pooled).reset_index()), ""]
    cer = pd.read_csv(od / "dev_cer.csv")
    L += ["### Dev (ORACLE): segment CER vs own-speaker reference in [start, end] (%) on each pipeline's covered "
          "subset", ""]
    for cls in ("CD", "S"):
        olds = ["MOSS", "FR", "QW"] if cls == "CD" else ["MOSS", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse",
                                                          "QW_sep", "VV"]
        t = []
        g0 = cer[cer.cls == cls]
        for p in FUSE:
            for grp, gg in [("pooled", g0), *((d, g0[g0.recording.str.endswith(d)]) for d in DEVICES)]:
                g = gg[gg[p].notna()]
                d = dict(pipeline=p, group=grp, n_cov=len(g), n_all=len(gg),
                         **{o: round(100 * g[o].fillna(g.n_ref).sum() / max(1, g.n_ref.sum()), 1) for o in olds},
                         new=round(100 * g[p].sum() / max(1, g.n_ref.sum()), 1),
                         **{"new (all, abst.=empty)": round(100 * gg[p].fillna(gg.n_ref).sum() / max(1, gg.n_ref.sum()), 1)})
                t.append(d)
                csv.append(dict(part="A", kind=f"dev-segCER-{cls}", **d))
        L += [f"**Class {cls}**", "", md_table(pd.DataFrame(t)), ""]
    j = pd.read_csv(od / "dev_jaccard.csv")
    L += ["### Error overlap J_same (identical errors vs own-speaker reference) on each pipeline's covered subset", ""]
    for cls in ("CD", "S"):
        pv = j[j.cls == cls].pivot(index="pipeline", columns="other", values="J_same").round(3)
        cols = [c for c in ["MOSS", "FR", "QW", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse", "QW_sep", "VV",
                            *FUSE] if c in pv.columns]
        L += [f"**Class {cls}**", "", md_table(pv[cols].reset_index()), ""]
    for r in j.to_dict("records"):
        csv.append(dict(part="A", kind="dev-jaccard", **r))
    pt = pd.read_csv(od / "prec.csv")
    for r in pt.to_dict("records"):
        csv.append(dict(part="A", kind="dev-precision", **r))
    L += ["### Precision-by-support (ORACLE/dev, plain Levenshtein vs own-speaker reference in [start, end], F34)", "",
          "Top non-MOSS option per slot / gap among the existing voters' 1-best (CD: FR, QW; S: 6 front-end voters + "
          "VV) and the new group; rows = support among the existing voters (k_old); cells = precision (changed chars) "
          "when the new group does / does not support the option. `old-only` = the same statistic without any new "
          "voter.", ""]
    for cls in ("CD", "S"):
        grp = f"{cls}|pooled"
        r0 = pt[(pt.group == grp) & (pt["var"] == "old-only")]
        kmax = 2 if cls == "CD" else 7
        t = []
        for g in NEW_GROUPS:
            for ko in range(0, kmax + 1):
                d = dict(new_group=g, k_old=ko)
                for v in (1, 0):
                    r = pt[(pt.group == grp) & (pt["var"] == f"{g}|k_old={ko}|new={v}")]
                    d["new supports" if v else "new does not support"] = \
                        f"{float(r.prec.iloc[0]):.3f} ({int(r.changed.iloc[0])})" if len(r) else ""
                t.append(d)
        L += [f"**{cls}** (old-only top option: precision {float(r0.prec.iloc[0]):.3f}, {int(r0.changed.iloc[0])} chars)",
              "", md_table(pd.DataFrame(t)), ""]
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    t = []
    for c in [*CONFIGS, "CHK-CD", "CHK-S"]:
        cls = c.split("-")[1] if c.startswith("CHK") else CONFIGS[c][0]
        d = dict(cfg=c)
        for k in RECS:
            r = pt[(pt.group == f"{cls}|{k}") & (pt["var"] == f"cfg:{c}")]
            d[k.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        r = pt[(pt.group == f"{cls}|pooled") & (pt["var"] == f"cfg:{c}")]
        d.update(pooled=round(float(r.prec.iloc[0]), 3) if len(r) else None,
                 changed=int(r.changed.iloc[0]) if len(r) else 0, net=int(r.net.iloc[0]) if len(r) else 0)
        d["gate"] = "adopted (reference)" if c.startswith("CHK") else ("PASS" if c in sc["gated"] else "fail")
        t.append(d)
    L += ["### Per-config precision of its edits vs MOSS base (ORACLE/dev, plain Levenshtein) and gate (pooled ≥ "
          "0.55); CHK = the adopted CN-n5 rule without any new voter", "", md_table(pd.DataFrame(t)), "",
          f"Reproduction check (no new voter → adopted text; segments differing): {sc['repro_mismatch']}.", ""]
    if sc["rows"]:
        L += ["### Scores (cpCER %, Δ vs adopted per recording; in-sample configs and LOSO composites)", "",
              _sys_table(sc["rows"], csv, "A"), ""]
        for fam in dict.fromkeys(r["family"] for r in sc["rows"]):
            rr = rule([r for r in sc["rows"] if r["family"] == fam])
            L += [f"- family {fam}: LOSO D1 {rr['D1']:.2f} / R1 {rr['R1']:.2f} vs 31.21 / 31.44, worst recording "
                  f"{rr['worst']:+.2f} → **{'PASS' if rr['passed'] else 'FAIL'}**"]
        L += [""]
    else:
        L += ["No config passed the gate → no scoring for A.", ""]
    # ---- B
    b = json.loads((OUT / "b" / "scores.json").read_text("utf-8"))
    L += ["## B. SS+ASR pipelines fused without MOSS (equal-weight ROVER on the Nemotron frame) and MBR vs adopted", "",
          _std_table(b["rows"], csv, "B"), "",
          "B-mbr picks (reference-free): " + ", ".join(f"{k}: {v['pick']}" for k, v in b["mbr"].items()), "",
          "Summed symmetric cp distance to the other 5 systems of the evidence set (lower = more central): " +
          "; ".join(f"{k.replace('2026', '')}: adopted {v['total']['adopted']:.2f}, B-rover {v['total']['B-rover']:.2f}"
                    for k, v in b["mbr"].items()), "",
          "B-rover voters per Nemotron segment: " + "; ".join(
              f"{k.replace('2026', '')}: " + ", ".join(f"{x[-1]}→{n}" for x, n in sorted(v.items()))
              for k, v in b["rover_stats"].items()), ""]
    mrows = [dict(r, cpCER=r["cpCER"]) for r in b["rows"] if r["system"].endswith("B-mbr")]
    if mrows:
        for r in mrows:
            r.setdefault("kind", "LOSO")
        rr = rule([dict(r, kind="LOSO") for r in mrows])
        L += [f"B-mbr vs the adoption rule: D1 {rr['D1']:.2f} / R1 {rr['R1']:.2f}, worst {rr['worst']:+.2f} → "
              f"**{'PASS' if rr['passed'] else 'FAIL'}**", ""]
    # ---- C
    c = json.loads((OUT / "c" / "scores.json").read_text("utf-8"))
    stt = pd.DataFrame([dict(cfg=x.split("|")[0], recording=x.split("|")[1], **v)
                        for x, v in c["stats"].items()]).fillna(0)
    L += ["## C. Union: P-TSE-fr segments ≥ 1 s where the adopted system has no segment of that speaker", "",
          md_table(stt), "", _sys_table(c["rows"], csv, "C"), ""]
    rr = rule(c["rows"])
    L += [f"Family C: LOSO D1 {rr['D1']:.2f} / R1 {rr['R1']:.2f} vs 31.21 / 31.44, worst {rr['worst']:+.2f} → "
          f"**{'PASS' if rr['passed'] else 'FAIL'}**", ""]
    # ---- GPU
    gm = gpu_minutes()
    L += ["## GPU", "", "Process minutes (wall incl. model load and GPU waits excluded) and peak memory per step: " +
          "; ".join(f"{k} {v[0]} min (peak {v[1]} GB)" for k, v in gm.items()) +
          f"; total {sum(v[0] for v in gm.values()):.1f} min. VAD, mapping, fusion, scoring on CPU.", "",
          "## Pre-registration (verbatim, written before any output)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--key")
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "tse":
        cmd_tse(a.key)
    elif a.cmd == "emb":
        cmd_emb(a.key)
    elif a.cmd == "asr":
        cmd_asr(a.key, a.model)
    else:
        globals()[f"cmd_{a.cmd.replace('-', '_')}"]()


if __name__ == "__main__":
    main()
