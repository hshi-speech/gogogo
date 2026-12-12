"""Phase 2 R20d: (1) Kimi-Audio-7B-Instruct as a different-family voter; (2) MOSS beam-5 n-best as the anchor's
confusion network. Pre-registration: results/phase2/r20d/PREREG.md (families fixed before any fusion score).

GPU (one job of ours at a time, polls nvidia-smi every 60 s until enough memory is free, never touches other processes):
    .venv/bin/python -m mtasr.ensemble.r20d gpu-moss [--keys ...]    # mtasr/e2e/moss_nbest.py, one recording / process
    .venv/bin/python -m mtasr.ensemble.r20d gpu-kimi [--sets ...] [--keys ...]   # clean_seg_workers/kimiaudio_worker.py
CPU:
    .venv/bin/python -m mtasr.ensemble.r20d dev-kimi | dev-moss | run | report

Library reuse (nothing modified): r18 (items / old_text / nb / nbest_list / votes_of / vote_detail / cls_ids /
seg_voters / vv / sysname conventions), r17 (hyps_from_texts / classes), asr_ens (load / toks / ANCHOR),
clean_seg_asr (wait_gpu / gpu_free_gb / loso_shared), pipeline_fusion (score_many / oracle_own), p2score.
References only in `dev_*` functions and the scorer.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import r18 as R

OUT = RESULTS_ROOT / "phase2" / "r20d"
ASR = OUT / "asr"
MNB = OUT / "moss_nbest"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
toks = E.toks

MOSS_PY = PROJECT_ROOT / "envs/moss/venv/bin/python"
KIMI_PY = PROJECT_ROOT / "envs/kimiaudio/venv/bin/python"
KIMI_DIR = PROJECT_ROOT / "envs/models/Kimi-Audio-7B-Instruct"
GLM_DIR = PROJECT_ROOT / "envs/models/glm-4-voice-tokenizer"
KIMI_REV = "9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b"
# free GPU memory required before launching (GB): brief minimum 18 (MOSS) / 22 (Kimi); the long 20260909-6 decodes
# need more (shared-prefix beam-5 estimate ~20 GB peak) -> 22
MOSS_NEED = {k: 23.0 for k in RECS}   # measured: prefill + 5-beam KV ~ 19-21 GB on a full recording
KIMI_NEED = 22.0
MOSS_ORDER = ["20260915-6_R1", "20260915-6_D1", "20260909-1_R1", "20260909-1_D1", "20260909-6_R1", "20260909-6_D1"]


# ============================================================================ GPU ====
class gpu_slot:
    """Serialises our own GPU jobs (file lock), then waits until `need` GB are free on the shared GPU."""

    def __init__(self, need):
        self.need = need

    def __enter__(self):
        import fcntl
        OUT.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:      # take the lock only when this job's memory need is met (other r20d job may fit earlier)
            self.f = open(OUT / "gpu.lock", "w")
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                f = CS.gpu_free_gb()
                if f >= self.need:
                    self.waited = time.time() - t0
                    return self
                print(f"[gpu_slot] GPU free {f:.1f} GB < {self.need}; waiting 60 s", flush=True)
                fcntl.flock(self.f, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            self.f.close()
            time.sleep(60)

    def __exit__(self, *a):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def _log_run(d):
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def gpu_moss(keys):
    MNB.mkdir(parents=True, exist_ok=True)
    for k in [k for k in MOSS_ORDER if k in keys]:
        if (MNB / f"{k}.json").exists():
            print(f"[r20d] moss nbest {k}: cached", flush=True)
            continue
        with gpu_slot(MOSS_NEED[k]) as g:
            cmd = [str(MOSS_PY), "-m", "mtasr.e2e.moss_nbest", k, "--num-beams", "5", "--num-return", "5",
                   "--max-new-tokens", "40000", "--out", str(MNB)]
            print(f"[r20d] {time.strftime('%H:%M:%S')} waited {g.waited:.0f}s; " + " ".join(cmd), flush=True)
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env={**os.environ, "HF_HUB_OFFLINE": "1"})
            wall = time.time() - t0
        _log_run({"job": "moss_nbest", "key": k, "rc": r.returncode, "process_wall_s": round(wall, 1),
                  "gpu_wait_s": round(g.waited, 1)})
        if r.returncode != 0:
            print(f"[r20d] moss nbest {k} FAILED rc={r.returncode}", flush=True)


# Kimi: same crops as the adopted voters (r18.items: clean / dom80 pad 0.2 on the 16 kHz recording, S raw / tse / sep
# crop files pad 0); all 5 sets of one recording in one process (pad folded into start / end, identical samples).
KSETS = ["clean", "dom80", "S-raw", "S-tse", "S-sep"]


def kimi_path(sname, key):
    s, v = R.SETS[sname]
    return ASR / s / v / "kimiaudio" / f"{key}.json"


def kimi_spec(key, sets):
    items = []
    for sn in sets:
        pad, it = R.items(sn, key)
        for x in it:
            items.append({"id": f"{sn}|{x['id']}", "wav": x["wav"], "start": x["start"] - pad, "end": x["end"] + pad})
    return items


def gpu_kimi(keys, sets):
    tmp = ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    for k in [k for k in MOSS_ORDER if k in keys]:
        todo = [sn for sn in sets if not (kimi_path(sn, k).exists() and
                json.loads(kimi_path(sn, k).read_text("utf-8")).get("sig") == R.sig(sn, k))]
        if not todo:
            print(f"[r20d] kimi {k}: cached", flush=True)
            continue
        inp, out = tmp / f"kimi-{k}-in.json", tmp / f"kimi-{k}-out.json"
        inp.write_text(json.dumps({"pad": 0.0, "items": kimi_spec(k, todo)}), "utf-8")
        with gpu_slot(KIMI_NEED) as g:
            cmd = [str(KIMI_PY), "-I", str(CS.WORKERS / "kimiaudio_worker.py"), "--in", str(inp), "--out", str(out),
                   "--model_dir", str(KIMI_DIR), "--glm_dir", str(GLM_DIR)]
            print(f"[r20d] {time.strftime('%H:%M:%S')} waited {g.waited:.0f}s; " + " ".join(cmd), flush=True)
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(CS.WORKERS), env={**os.environ, "HF_HUB_OFFLINE": "1"})
            wall = time.time() - t0
        if r.returncode != 0:
            print(f"[r20d] kimi {k} FAILED rc={r.returncode}", flush=True)
            _log_run({"job": "kimi", "key": k, "rc": r.returncode, "process_wall_s": round(wall, 1)})
            continue
        res = json.loads(out.read_text("utf-8"))
        meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(g.waited, 1),
                    hf="moonshotai/Kimi-Audio-7B-Instruct", rev=KIMI_REV)
        by = defaultdict(dict)
        for x in res["items"]:
            sn, i = x["id"].split("|")
            by[sn][i] = x["text"]
        for sn in todo:
            write_json(kimi_path(sn, k), {"sig": R.sig(sn, k), "items": by[sn], "meta": meta})
        _log_run({"job": "kimi", "key": k, "sets": todo, "n": len(res["items"]), **meta})
        out.unlink()


# ============================================================================ data ====
PREFIX = "moss-r20d"
ADOPTED = "moss-r18__compose-insample"
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
CLASSES = ("CD", "S")
KIMI_S = [("KI_raw", "S-raw"), ("KI_tse", "S-tse"), ("KI_sep", "S-sep")]
CONFIGS = ["K-CD", "K-S", "K-both", "K-2ofN", "A-w3", "A-w4"]
FAMILIES = {"F-K": ["K-CD", "K-S", "K-both", "K-2ofN"], "F-A": ["A-w3", "A-w4"]}
A_SCALE = {"A-w3": 1.0, "A-w4": 4.0 / 3.0}
NSEQ = 5
MNB_SYS = "moss__beam5n5_s{}"


@functools.lru_cache(maxsize=None)
def kimi(sname, key):
    c = json.loads(kimi_path(sname, key).read_text("utf-8"))
    assert c["sig"] == R.sig(sname, key), (sname, key)
    return {int(i): t for i, t in c["items"].items()}


def kimi_texts(key, cls, i):
    if cls == "CD":
        sn = "clean" if i in R.cls_ids(key)[1] else "dom80"
        return [("KI", kimi(sn, key).get(i, ""))]
    return [(n, kimi(sn, key)[i]) for n, sn in KIMI_S]


@functools.lru_cache(maxsize=None)
def mnb(key):
    return json.loads((MNB / f"{key}.json").read_text("utf-8"))


def write_mnb_hyps(key):
    """Each beam-5 sequence as a hyps system (dev / mapping input), times / labels as decoded."""
    from .schema import Hyp
    sess, dev = split_recording(key)
    for j, sq in enumerate(mnb(key)["sequences"]):
        hs = sorted([Hyp(sess, dev, x["speaker"], x["start"], x["end"], x["text"], None, MNB_SYS.format(j),
                         {"r20d": "beam5 n-best", "rank": j}) for x in sq["segments"]],
                    key=lambda h: (h.start, h.end, h.speaker))
        write_jsonl(hs, HYPS_ROOT / MNB_SYS.format(j) / f"{key}.jsonl")


@functools.lru_cache(maxsize=None)
def mnb_post(key):
    L = np.array([sq["sum_logp"] for sq in mnb(key)["sequences"]])
    p = np.exp(L - L.max())
    return p / p.sum()


@functools.lru_cache(maxsize=None)
def mnb_alts(key):
    """{anchor index: [chars | None (abstain)] for sequences 0..4} on CD and S segments (PREREG candidate rule)."""
    import bisect  # noqa: F401
    if not (HYPS_ROOT / MNB_SYS.format(0) / f"{key}.jsonl").exists():
        write_mnb_hyps(key)
    anc = E.load(E.ANCHOR, key)
    an = E.nemo_of(E.ANCHOR, key)
    per = []
    for j in range(len(mnb(key)["sequences"])):
        name = MNB_SYS.format(j)
        hs, nm = list(E.load(name, key)), E.nemo_of(name, key)
        order = sorted(range(len(hs)), key=lambda t: hs[t].start)
        segs, nms = [hs[t] for t in order], [nm[t] for t in order]
        per.append((segs, nms, [h.start for h in segs], max((h.end - h.start for h in segs), default=0.0)))
    ids = R.cls_ids(key)[0]
    out = {}
    for i in ids["CD"] + ids["S"]:
        h = anc[i]
        out[i] = [E.candidates(h.start, h.end, an[i], *p) for p in per]
    return out


# ============================================================================ fusion ====
def _v(base, chars, w):
    return R.votes_of(base, chars, [1.0] * len(chars), 1.0, w, 0)


def seg_fuse(key, cls, i, cfg):
    """cfg in CONFIGS or 'ADO' (= adopted r18 CN-n5 on both classes). Returns (base, text, edits)."""
    base = toks(E.load(E.ANCHOR, key)[i].text)
    w_anchor = R.W_ANCHOR[cls]
    hyps = []
    if cfg == "K-2ofN" and cls == "CD":
        for _, _, _, old in R.seg_voters(key, cls, i):
            hyps.append(_v(base, toks(old), 1.0))
        for _, t in kimi_texts(key, cls, i):
            hyps.append(_v(base, toks(t), 1.0))
        t, ed = R.vote_detail(base, hyps, 1.5)
        return base, t, ed
    for _, model, recs, _ in R.seg_voters(key, cls, i):
        for c, cf, cb, p in R.nbest_list(model, recs, 5):
            hyps.append(R.votes_of(base, c, cf, cb, p, 0))
    if cls == "S":
        v = R.vv(key).get(i)
        if v is not None:
            hyps.append(_v(base, list(v), 1.0))
    if (cfg in ("K-CD", "K-both") and cls == "CD") or (cfg in ("K-S", "K-both") and cls == "S"):
        for _, t in kimi_texts(key, cls, i):
            hyps.append(_v(base, toks(t), 1.0))
    if cfg in A_SCALE:
        W = w_anchor * A_SCALE[cfg]
        post = mnb_post(key)
        alts = mnb_alts(key)[i]
        share = float(post[0])
        for j in range(1, len(alts)):
            if alts[j] is None:
                share += float(post[j])
            else:
                hyps.append(_v(base, list(alts[j]), W * float(post[j])))
        w_anchor = W * share
    t, ed = R.vote_detail(base, hyps, w_anchor)
    return base, t, ed


@functools.lru_cache(maxsize=None)
def class_out(key, cls, cfg):
    return {i: seg_fuse(key, cls, i, cfg) for i in R.cls_ids(key)[0][cls]}


def texts_for(key, cfg):
    t = ["".join(toks(h.text)) for h in E.load(E.ANCHOR, key)]
    for cls in CLASSES:
        for i, (_, x, _) in class_out(key, cls, cfg).items():
            t[i] = x
    return t


def build(key, cfg, name):
    from . import r17
    return r17.hyps_from_texts(key, texts_for(key, cfg), name, r20d=cfg)


def sysname(cfg):
    return f"{PREFIX}__{cfg}"


def check_adopted():
    mism = {}
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        new = build(k, "ADO", "x")
        mism[k] = sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, new))
    return mism


def score_systems(systems):
    """systems {name: cfg | {key: cfg}} -> {name: {key: metrics}}; writes hyps/."""
    from . import pipeline_fusion as PF
    items = []
    for name, spec in systems.items():
        for k in RECS:
            c = spec[k] if isinstance(spec, dict) else spec
            hs = build(k, c, name)
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            items.append((name, k, hs))
    sc = PF.score_many(items, jobs=12)
    out = defaultdict(dict)
    for (n, k), m in sc.items():
        out[n][k] = m
    return dict(out)


def vs_adopted_chars(key, hyps):
    ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{key}.jsonl")
    seg = ch = 0
    for a, h in zip(ad, hyps):
        if toks(a.text) != toks(h.text):
            seg += 1
            ch += Levenshtein.distance(toks(a.text), toks(h.text))
    return seg, ch


def cmd_run(a=None):
    import pandas as pd
    t0 = time.time()
    mism = check_adopted()
    print("adopted reproduction (segments differing):", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    cfgs = [c for c in CONFIGS if not (a and a.sets) or c in a.sets]
    systems = {sysname("ADO"): "ADO", **{sysname(c): c for c in cfgs}}
    sc = score_systems(systems)
    grid = {c: {k: sc[sysname(c)][k]["cpCER"] for k in RECS} for c in cfgs}
    loso_sys, sel = {}, {}
    for fam, fc in FAMILIES.items():
        fc = [c for c in fc if c in cfgs]
        if not fc:
            continue
        s = CS.loso_shared({c: grid[c] for c in fc})
        sel[fam] = s
        loso_sys[f"{PREFIX}__{fam}-loso"] = {k: s[split_recording(k)[0]] for k in RECS}
    sc.update(score_systems(loso_sys))
    rows = []
    for name, spec in {**systems, **loso_sys}.items():
        for k in RECS:
            m = sc[name][k]
            hs = read_jsonl(HYPS_ROOT / name / f"{k}.jsonl")
            seg, ch = vs_adopted_chars(k, hs)
            rows.append(dict(system=name, recording=k, device=split_recording(k)[1],
                             cfg=spec[k] if isinstance(spec, dict) else spec,
                             kind="LOSO" if name.endswith("-loso") else "in-sample", **m,
                             d_vs_adopted=m["cpCER"] - sc[sysname("ADO")][k]["cpCER"],
                             seg_changed_vs_adopted=seg, chars_changed_vs_adopted=ch))
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": sel, "grid": grid})
    print(f"[r20d] scored {len(rows) // 6} systems in {time.time() - t0:.0f} s; loso sel {sel}", flush=True)


# ============================================================================ dev / ORACLE ====
def _err_same(h, r):
    from . import fe_fusion2 as FF2
    return FF2.err_sets(h, r)[0]


@functools.lru_cache(maxsize=None)
def _ref(key):
    from . import pipeline_fusion as PF
    return PF.oracle_own(key, 0.0)


def dev_kimi():
    """ORACLE/dev: segment CER per crop set (Kimi vs MOSS / FR / QW 1-best, VV on S), Jaccard of error sets."""
    import pandas as pd
    rows, E_ = [], defaultdict(set)
    for k in RECS:
        ref = _ref(k)
        anc = E.load(E.ANCHOR, k)
        ids, clean = R.cls_ids(k)
        for cls in CLASSES:
            for i in ids[cls]:
                r = ref[i]
                base = toks(anc[i].text)
                vt = {"MOSS": base}
                for name, model, recs, old in R.seg_voters(k, cls, i):
                    vt[name] = toks(old)
                for name, t in kimi_texts(k, cls, i):
                    vt[name] = toks(t)
                if cls == "S":
                    v = R.vv(k).get(i)
                    vt["VV"] = list(v) if v is not None else None
                sets = {"CD": ["clean" if i in clean else "dom80"]}.get(cls, ["S-raw", "S-tse", "S-sep"])
                for sn in sets:
                    sfx = "" if cls == "CD" else "_" + sn.split("-")[1]
                    names = {"MOSS": "MOSS", "FR": "FR" + sfx, "QW": "QW" + sfx, "KI": "KI" + sfx}
                    if cls == "S":
                        names["VV"] = "VV"
                    d = dict(recording=k, cls=cls, set=sn, i=i, n_ref=len(r))
                    for short, full in names.items():
                        h = vt[full]
                        d[f"e_{short}"] = Levenshtein.distance(h if h is not None else [], r)
                        if short == "VV":
                            d["vv_covered"] = h is not None
                    rows.append(d)
                grp = "CD" if cls == "CD" else "S"
                for name, h in vt.items():
                    if h is None:
                        continue
                    for x in _err_same(h, r):
                        E_[(grp, name)].add((k, i, *x))
    df = pd.DataFrame(rows)
    cer = []
    for sn, g in df.groupby("set", sort=False):
        n = g.n_ref.sum()
        d = dict(set=sn, n_seg=len(g), n_ref_chars=int(n))
        for c in [c for c in g.columns if c.startswith("e_")]:
            d[c[2:]] = round(100 * g[c].sum() / n, 2)
        if "vv_covered" in g:
            cv = g[g.vv_covered == True]  # noqa: E712
            d["VV_covered_only"] = round(100 * cv.e_VV.sum() / max(1, cv.n_ref.sum()), 2)
            d["MOSS_on_VV_covered"] = round(100 * cv.e_MOSS.sum() / max(1, cv.n_ref.sum()), 2)
        cer.append(d)
    for (cls, k), g in df.groupby(["cls", "recording"], sort=False):
        pass
    per_rec = []
    for (sn, k), g in df.groupby(["set", "recording"], sort=False):
        n = g.n_ref.sum()
        per_rec.append(dict(set=sn, recording=k, **{c[2:]: round(100 * g[c].sum() / n, 2)
                                                     for c in g.columns if c.startswith("e_")}))
    jac = []
    for grp in ("CD", "S"):
        names = sorted({n for (g, n) in E_ if g == grp})
        for a_ in range(len(names)):
            for b_ in range(a_ + 1, len(names)):
                A, B = E_[(grp, names[a_])], E_[(grp, names[b_])]
                if not A or not B:
                    continue
                jac.append(dict(cls=grp, a=names[a_], b=names[b_], jaccard=round(len(A & B) / len(A | B), 3),
                                n_a=len(A), n_b=len(B)))
    pd.DataFrame(cer).to_csv(OUT / "dev_kimi_cer.csv", index=False)
    pd.DataFrame(per_rec).to_csv(OUT / "dev_kimi_cer_rec.csv", index=False)
    pd.DataFrame(jac).to_csv(OUT / "dev_kimi_jaccard.csv", index=False)
    print(pd.DataFrame(cer).to_string())
    return cer, jac


def cmd_dev_kimi(a=None):
    dev_kimi()
    from . import r18  # noqa: F401
    # Kimi output sanity: empty / length-cap counts per set
    import pandas as pd
    rows = []
    for sn in KSETS:
        for k in RECS:
            c = json.loads(kimi_path(sn, k).read_text("utf-8"))
            t = list(c["items"].values())
            rows.append(dict(set=sn, recording=k, n=len(t), empty=sum(1 for x in t if not toks(x)),
                             chars=sum(len(toks(x)) for x in t), len_cap_hits=c["meta"].get("n_len_cap")))
    pd.DataFrame(rows).to_csv(OUT / "dev_kimi_outputs.csv", index=False)


def _label_agreement(A, B):
    """Time-weighted label agreement of two segment lists after Hungarian mapping of A's labels onto B's."""
    from scipy.optimize import linear_sum_assignment
    la, lb = sorted({h.speaker for h in A}), sorted({h.speaker for h in B})
    M = np.zeros((len(la), len(lb)))
    sb = sorted(B, key=lambda h: h.start)
    starts = [h.start for h in sb]
    import bisect
    md = max((h.end - h.start for h in sb), default=0)
    for h in A:
        lo = bisect.bisect_left(starts, h.start - md)
        for g in sb[lo:bisect.bisect_left(starts, h.end)]:
            ov = min(h.end, g.end) - max(h.start, g.start)
            if ov > 0:
                M[la.index(h.speaker), lb.index(g.speaker)] += ov
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / M.sum()) if M.sum() else float("nan")


def dev_moss():
    """ORACLE/dev: n-best oracle headroom, diversity, posterior; label agreement beam-5 top vs beam-2 (F21)."""
    import pandas as pd
    head, segrows, recrows = [], [], []
    for k in RECS:
        ref = _ref(k)
        anc = E.load(E.ANCHOR, k)
        alts = mnb_alts(k)
        post = mnb_post(k)
        ids = R.cls_ids(k)[0]
        M = mnb(k)
        b2 = list(E.load("moss__beam2", k))
        s0 = list(E.load(MNB_SYS.format(0), k))
        recrows.append(dict(recording=k, tokens=" / ".join(str(sq["n_tokens"]) for sq in M["sequences"]),
                            tokens_beam2=len(json.loads((PROJECT_ROOT / "results/moss__beam2" / k / "raw_output.json")
                                                        .read_text("utf-8"))["gen_ids"]),
                            sum_logp=" / ".join(f"{sq['sum_logp']:.1f}" for sq in M["sequences"]),
                            posterior=" / ".join(f"{x:.3f}" for x in post),
                            n_seg=" / ".join(str(len(sq["segments"])) for sq in M["sequences"]),
                            n_seg_beam2=len(b2),
                            spk=" / ".join(str(len({x["speaker"] for x in sq["segments"]})) for sq in M["sequences"]),
                            label_agree_top_vs_beam2=round(_label_agreement(s0, b2), 3),
                            label_agree_top_vs_s1=round(_label_agreement(s0, list(E.load(MNB_SYS.format(1), k))), 3),
                            wall_gen_min=round(M["wall_gen_s"] / 60, 1), peak_gb=M["peak_vram_gb"],
                            hit_cap=sum(sq["hit_max_new_tokens"] for sq in M["sequences"])))
        for cls in CLASSES:
            for i in ids[cls]:
                r, base = ref[i], toks(anc[i].text)
                al = alts[i]
                d = dict(recording=k, cls=cls, i=i, n_ref=len(r), e_base=Levenshtein.distance(base, r))
                for j in range(NSEQ):
                    d[f"e_s{j}"] = Levenshtein.distance(al[j], r) if al[j] is not None else None
                    d[f"diff_s{j}"] = (al[j] is not None) and list(al[j]) != base
                d["abstain_alts"] = sum(1 for j in range(1, NSEQ) if al[j] is None)
                es = [d["e_base"]] + [d[f"e_s{j}"] for j in range(1, NSEQ) if d[f"e_s{j}"] is not None]
                d["e_oracle_alts"] = min(es)
                d["e_oracle_all"] = min(es + ([d["e_s0"]] if d["e_s0"] is not None else []))
                segrows.append(d)
                # char-level headroom: wrong base slots (sub / del) and missing-ref gaps (ins)
                fills = {j: E.align(base, list(al[j])) for j in range(NSEQ) if al[j] is not None}
                for op in Levenshtein.opcodes(base, r):
                    if op.tag == "replace" or op.tag == "delete":
                        for t in range(op.src_end - op.src_start):
                            g = op.src_start + t
                            want = r[op.dest_start + t] if (op.tag == "replace" and op.dest_start + t < op.dest_end) else ""
                            hit_a = any(fills[j][0][g] == want for j in fills if j >= 1)
                            hit_0 = any(fills[j][0][g] == want for j in fills)
                            head.append(dict(recording=k, cls=cls, kind="sub" if want else "del",
                                             hit_alts=hit_a, hit_all=hit_0))
                    elif op.tag == "insert":
                        want = "".join(r[op.dest_start:op.dest_end])
                        g = op.src_start
                        hit_a = any(want in fills[j][1][g] for j in fills if j >= 1 and fills[j][1][g])
                        hit_0 = any(want in fills[j][1][g] for j in fills if fills[j][1][g])
                        head.append(dict(recording=k, cls=cls, kind="ins", hit_alts=hit_a, hit_all=hit_0))
    hd, sd = pd.DataFrame(head), pd.DataFrame(segrows)
    ht = hd.groupby(["cls", "kind"]).agg(n_wrong=("hit_alts", "size"), alts_contain_correct=("hit_alts", "mean"),
                                         all5_contain_correct=("hit_all", "mean")).reset_index()
    tot = hd.groupby("cls").agg(n_wrong=("hit_alts", "size"), alts_contain_correct=("hit_alts", "mean"),
                                all5_contain_correct=("hit_all", "mean")).reset_index().assign(kind="all")
    ht = pd.concat([ht, tot])
    st = []
    for cls, g in sd.groupby("cls"):
        n = g.n_ref.sum()
        d = dict(cls=cls, n_seg=len(g), cer_base=round(100 * g.e_base.sum() / n, 2),
                 cer_oracle_alts=round(100 * g.e_oracle_alts.sum() / n, 2),
                 cer_oracle_all=round(100 * g.e_oracle_all.sum() / n, 2))
        for j in range(NSEQ):
            d[f"seg_differs_s{j}"] = round(float(g[f"diff_s{j}"].mean()), 3)
        d["seg_any_alt_differs"] = round(float(g[[f"diff_s{j}" for j in range(1, NSEQ)]].any(axis=1).mean()), 3)
        d["alt_abstain_rate"] = round(float(g.abstain_alts.mean() / (NSEQ - 1)), 3)
        st.append(d)
    pd.DataFrame(recrows).to_csv(OUT / "dev_moss_rec.csv", index=False)
    ht.to_csv(OUT / "dev_moss_headroom.csv", index=False)
    pd.DataFrame(st).to_csv(OUT / "dev_moss_seg.csv", index=False)
    print(pd.DataFrame(recrows).to_string(), ht.to_string(), pd.DataFrame(st).to_string(), sep="\n")


def cmd_dev_moss(a=None):
    dev_moss()
    # context: the raw beam-5 top sequence scored as a system (dev)
    from . import pipeline_fusion as PF
    items = [(MNB_SYS.format(0), k, list(E.load(MNB_SYS.format(0), k))) for k in RECS] + \
            [("moss__beam2", k, list(E.load("moss__beam2", k))) for k in RECS]
    sc = PF.score_many(items, jobs=12)
    write_json(OUT / "dev_moss_raw_scores.json", {f"{n}|{k}": {x: m[x] for x in m if isinstance(m[x], (int, float))}
                                                  for (n, k), m in sc.items()})


def dev_prec_rows(cfgs):
    """ORACLE/dev (as r18.dev_prec_rows): changed chars and net error change vs the own-speaker reference."""
    from . import ovl_retx as RX
    rows = []
    for k in RECS:
        ref = _ref(k)
        for cls in CLASSES:
            for cfg in cfgs:
                for i, (base, t, ed) in class_out(k, cls, cfg).items():
                    if not ed:
                        continue
                    r = ref[i]
                    e0 = Levenshtein.distance(base, r)
                    subsets = {"all": ed}
                    for typ in ("sub", "ins", "del"):
                        subsets[typ] = [e for e in ed if e[0] == typ]
                    for name, es in subsets.items():
                        if not es:
                            continue
                        sub = {g: o for kd, g, o, _ in es if kd != "ins"}
                        ins = {g: o for kd, g, o, _ in es if kd == "ins"}
                        new = RX.apply_edits(base, sub, ins)
                        rows.append(dict(recording=k, cls=cls, cfg=cfg, i=i, subset=name,
                                         changed=Levenshtein.distance(base, new), net=Levenshtein.distance(new, r) - e0))
    return rows


def cmd_dev_prec(a=None):
    import pandas as pd
    cfgs = ["ADO"] + [c for c in CONFIGS if not (a and a.sets) or c in a.sets]
    dv = pd.DataFrame(dev_prec_rows(cfgs))
    pt = R.prec_table(dv)
    pt.to_csv(OUT / "dev_prec.csv", index=False)
    pr = dv[dv.subset == "all"].groupby(["cls", "cfg", "recording"]).agg(changed=("changed", "sum"),
                                                                       net=("net", "sum")).reset_index()
    pr["prec"] = (pr.changed - pr.net) / (2 * pr.changed)
    pr.to_csv(OUT / "dev_prec_rec.csv", index=False)
    print(pt[pt.subset == "all"].to_string())


# ============================================================================ report ====
def _f(x):
    return f"{x:.2f}"


def gpu_cost():
    rows = [json.loads(l) for l in open(OUT / "gpu_runs.jsonl", encoding="utf-8")]
    out = []
    kr = [r for r in rows if r["job"] == "kimi" and r.get("rc", 0) == 0 and "wall_s" in r]
    if kr:
        out.append(dict(job="Kimi-Audio-7B-Instruct (5 crop sets / recording)", processes=len(kr),
                        crops=sum(r["n"] for r in kr), audio_min=round(sum(r["audio_s"] for r in kr) / 60, 1),
                        process_min=round(sum(r["process_wall_s"] for r in kr) / 60, 1),
                        decode_min=round(sum(r["wall_s"] for r in kr) / 60, 1),
                        peak_gb=max(r["peak_mem_gb"] for r in kr)))
    mr = [r for r in rows if r["job"] == "moss_nbest" and r["rc"] == 0]
    if mr:
        ms = [mnb(r["key"]) for r in mr]
        out.append(dict(job="MOSS beam-5 / 5-best (whole file)", processes=len(mr), crops="—",
                        audio_min=round(sum(m["audio_dur_s"] for m in ms) / 60, 1),
                        process_min=round(sum(r["process_wall_s"] for r in mr) / 60, 1),
                        decode_min=round(sum(m["wall_gen_s"] + m["wall_conf_s"] for m in ms) / 60, 1),
                        peak_gb=max(m["peak_vram_gb"] for m in ms)))
    fails = [r for r in rows if r.get("rc", 0) != 0]
    return out, fails


def cmd_report(a=None):
    import pandas as pd
    Rj = json.loads((OUT / "run.json").read_text("utf-8"))
    df = pd.read_csv(OUT / "results.csv")
    ado = df[df.system == sysname("ADO")].set_index("recording")
    short = {k: k.replace("2026", "") for k in RECS}

    def sysrow(label, name):
        g = df[df.system == name].set_index("recording")
        d = dict(system=label)
        for dv in ("D1", "R1"):
            d[dv] = _f(g.loc[[k for k in RECS if k.endswith(dv)], "cpCER"].mean())
        for k in RECS:
            d[short[k]] = f"{g.loc[k, 'cpCER']:.2f} ({g.loc[k, 'cpCER'] - ado.loc[k, 'cpCER']:+.2f})"
        d["worst Δ"] = _f(max(g.loc[k, "cpCER"] - ado.loc[k, "cpCER"] for k in RECS))
        for dv in ("D1", "R1"):
            kk = [k for k in RECS if k.endswith(dv)]
            d[f"S/I/D {dv}"] = "/".join(f"{g.loc[kk, x].mean():.2f}" for x in
                                        ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["chars Δ vs adopted"] = int(g.chars_changed_vs_adopted.sum())
        return d

    def verdict(name):
        g = df[df.system == name].set_index("recording")
        m = {dv: g.loc[[k for k in RECS if k.endswith(dv)], "cpCER"].mean() for dv in ("D1", "R1")}
        worst = max(g.loc[k, "cpCER"] - ado.loc[k, "cpCER"] for k in RECS)
        ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
        return ok, m, worst

    L = ["# R20d — Kimi-Audio-7B-Instruct as a different-family voter; MOSS beam-5 n-best as the anchor's confusion network",
         "", "Code `mtasr/ensemble/r20d.py`, `mtasr/e2e/moss_nbest.py`, `mtasr/ensemble/clean_seg_workers/kimiaudio_worker.py`; "
         "logs `logs/phase2/r20d*.log`; caches `results/phase2/r20d/asr/` (Kimi), `results/phase2/r20d/moss_nbest/` (MOSS "
         f"5-best); pre-registration copied below. Adopted best `hyps/{ADOPTED}`: D1 31.18 / R1 31.41 in-sample, LOSO "
         "31.21 / 31.44. Δ columns are vs the adopted system rebuilt by this code (`moss-r20d__ADO`, identical to it: "
         f"segments differing {Rj['repro_mismatch']}).", "", "<!-- INTERPRETATION -->", ""]
    cost, fails = gpu_cost()
    L += ["## Cost", "", md_table(pd.DataFrame(cost)), "",
          f"Failed / aborted GPU runs: {len(fails)} " + (str(fails) if fails else ""), ""]
    # ---------------- Kimi dev
    L += ["## Part 1 — Kimi-Audio-7B-Instruct", "",
          "### Segment CER per crop set (ORACLE/dev, % vs the own-speaker reference in [start, end], pooled)", "",
          "Columns: MOSS = anchor text; FR / QW / KI = FireRed-AED / Qwen3 / Kimi 1-best on that crop set; VV = "
          "VibeVoice (abstention = empty; `VV_covered_only` on its covered subset).", "",
          md_table(pd.read_csv(OUT / "dev_kimi_cer.csv")), ""]
    pr = pd.read_csv(OUT / "dev_kimi_cer_rec.csv")
    L += ["Per recording:", "", md_table(pr), ""]
    L += ["Kimi outputs (empty transcripts, length-cap hits):", "", md_table(pd.read_csv(OUT / "dev_kimi_outputs.csv")
          .groupby("set").sum(numeric_only=True).reset_index()), ""]
    jac = pd.read_csv(OUT / "dev_kimi_jaccard.csv")
    L += ["### Error overlap (Jaccard of error sets, ORACLE/dev; same position and same wrong output)", "",
          md_table(jac[jac.a.str.startswith("KI") | jac.b.str.startswith("KI")]), "",
          "Existing voters among themselves (for comparison):", "",
          md_table(jac[~(jac.a.str.startswith("KI") | jac.b.str.startswith("KI"))]), ""]
    # ---------------- MOSS dev
    L += ["## Part 2 — MOSS beam-5 n-best", "", "### Decodes (reference-free)", "",
          md_table(pd.read_csv(OUT / "dev_moss_rec.csv")), ""]
    rs = json.loads((OUT / "dev_moss_raw_scores.json").read_text("utf-8"))
    t = []
    for n in ("moss__beam2", MNB_SYS.format(0)):
        d = dict(system=n)
        for k in RECS:
            m = rs[f"{n}|{k}"]
            d[short[k]] = f"{m['cpCER']:.2f}"
        for dv in ("D1", "R1"):
            d[dv] = _f(np.mean([rs[f"{n}|{k}"]["cpCER"] for k in RECS if k.endswith(dv)]))
        t.append(d)
    L += ["Raw decodes scored as systems (dev; no post-processing):", "", md_table(pd.DataFrame(t)), "",
          "### Oracle headroom (ORACLE/dev)", "",
          "Wrong anchor characters (Levenshtein vs reference; sub = wrong character, del = extra character, ins = missing "
          "reference string at a gap) and the share for which some aligned alternative carries the correct option "
          "(`alts` = sequences 1–4 as used by the anchor CN; `all5` incl. the top beam-5 sequence):", "",
          md_table(pd.read_csv(OUT / "dev_moss_headroom.csv")), "",
          "Segment level: CER of the base, n-best oracle CER, share of segments where an alternative differs from the "
          "base, abstention rate of the alternatives:", "", md_table(pd.read_csv(OUT / "dev_moss_seg.csv")), ""]
    # ---------------- fusion
    L += ["## Fusion", "", "In-sample; Δ vs the adopted system per recording:", "",
          md_table(pd.DataFrame([sysrow(c, sysname(c)) for c in CONFIGS])), ""]
    t, v = [], []
    for fam in FAMILIES:
        name = f"{PREFIX}__{fam}-loso"
        d = sysrow(f"{fam} LOSO", name)
        d["folds pick"] = " / ".join(Rj["loso_sel"][fam][s] for s in SESSIONS)
        t.append(d)
        ok, m, worst = verdict(name)
        v.append(f"- **{fam}**: LOSO {m['D1']:.2f} / {m['R1']:.2f} vs 31.21 / 31.44, worst recording {worst:+.2f} → "
                 f"**{'PASS' if ok else 'FAIL'}**")
    L += ["Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6):", "", md_table(pd.DataFrame(t)), "",
          *v, ""]
    pt = pd.read_csv(OUT / "dev_prec.csv")
    t = []
    for cls in CLASSES:
        for c in ["ADO"] + CONFIGS:
            d = dict(cls=cls, cfg="adopted" if c == "ADO" else c)
            for sb in ("all", "sub", "ins", "del"):
                r = pt[(pt.cls == cls) & (pt.cfg == c) & (pt.subset == sb)]
                d[sb] = f"{r.prec.iloc[0]:.3f} ({int(r.changed.iloc[0])}, {int(r.net.iloc[0]):+d})" if len(r) else "—"
            t.append(d)
    L += ["### Precision of the changes vs MOSS (ORACLE/dev, plain Levenshtein; cells `prec (changed chars, net error "
          "change)`, net < 0 = fewer errors)", "", md_table(pd.DataFrame(t)), ""]
    L += ["## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8")]
    (OUT / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L[:300]))


def _retry(fn, keys, *a, attempts=4):
    """Run fn over keys repeatedly until every key is cached or has failed `attempts` times (shared-GPU OOM races)."""
    for _ in range(attempts):
        fn(keys, *a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--keys", nargs="*", default=RECS)
    ap.add_argument("--sets", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "gpu-moss":
        _retry(gpu_moss, a.keys)
    elif a.cmd == "gpu-kimi":
        _retry(gpu_kimi, a.keys, a.sets or KSETS)
    else:
        globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
