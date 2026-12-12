"""Phase 2 R18: richer voter outputs (n-best lists, character confidences) for the text fusion on the adopted system.
Pre-registration: results/phase2/r18/PREREG.md (families fixed before any fusion score).

Step 1 (GPU): FireRedASR2-AED (beam 3 / 3-best with per-token log-probs = the adopted decode, and beam 5 / 5-best) and
Qwen3-ASR-1.7B (greedy with per-token log-probs = the adopted decode, beam 3 / 3-best, beam 5 / 5-best) on the adopted
crops: clean + dom80 (pad 0.2, `asr_ens` / `asr_ens2` target sets) and S raw / tse / sep (`ovl_retx.asr_items`).
New workers `clean_seg_workers/{fireredasr2,qwen3asr}_nbest_worker.py`; one recording per process.
Step 2 (CPU): families F-CN / F-CW / F-CNW per class (C+D = clean + dom80; S), LOSO, composition.

Library reuse (nothing modified): asr_ens (load / toks / align / vote / b_targets / ANCHOR / PAD / WORKER_BATCH),
asr_ens2 (targets / cand), ovl_retx (asr_items / asr_texts / extract_info / oracle_targets), clean_seg_asr (MODELS /
WORKERS / wait_gpu / loso_shared / semiglobal), r14 (vv_info), r17 (classes / hyps_from_texts / voter_chars /
fast_cp / sys_scores), pipeline_fusion (old_texts_cd), p2score.  References only in `dev_*` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.r18 gpu --model fireredasr2|qwen3asr [--sets ...] [--keys ...]
    .venv/bin/python -m mtasr.ensemble.r18 check          # 1-best equality vs the adopted caches
    .venv/bin/python -m mtasr.ensemble.r18 run            # families, scoring, LOSO, composition
    .venv/bin/python -m mtasr.ensemble.r18 report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import time
import unicodedata
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from ..textnorm import normalize, strip_tags
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import asr_ens2 as E2
from . import clean_seg_asr as CS
from . import ovl_retx as RX

OUT = RESULTS_ROOT / "phase2" / "r18"
ASR = OUT / "asr"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
toks = E.toks

# crop sets: name -> (set dir, version)
SETS = {"clean": ("clean", "raw"), "dom80": ("dom80", "raw"), "S-raw": ("S", "raw"), "S-tse": ("S", "tse"),
        "S-sep": ("S", "sep")}
NB_WORKER = {"fireredasr2": "fireredasr2_nbest_worker.py", "qwen3asr": "qwen3asr_nbest_worker.py"}
DECODES = {"fireredasr2": "3:3,5:5", "qwen3asr": "g1,b3n3,b5n5"}
ONEBEST = {"fireredasr2": "b3n3", "qwen3asr": "g1"}          # decode whose top hypothesis = the adopted voter text
NBEST = {"fireredasr2": {3: "b3n3", 5: "b5n5"}, "qwen3asr": {3: "b3n3", 5: "b5n5"}}
NEED_FREE_GB = 10.0


# ============================================================================ step 1: GPU ====
def items(sname, key):
    """Worker input spec, identical to the one that produced the adopted cache."""
    if sname in ("clean", "dom80"):
        hs = E.load(E.ANCHOR, key)
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        idx = E2.targets(key, "clean" if sname == "clean" else "ovl80")
        return E.PAD, [{"id": str(i), "wav": wav, "start": hs[i].start, "end": hs[i].end} for i in idx]
    return 0.0, RX.asr_items(key, SETS[sname][1])


def cache_path(sname, model, key):
    s, v = SETS[sname]
    return ASR / s / v / model / f"{key}.json"


def sig(sname, key):
    pad, it = items(sname, key)
    return [pad] + [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in it]


def run_one(sname, model, key):
    p = cache_path(sname, model, key)
    sg = sig(sname, key)
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sg:
        print(f"[r18] {sname} {model} {key}: cached", flush=True)
        return
    pad, it = items(sname, key)
    cfg = CS.MODELS[model]
    tmp = ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{sname}-{model}-{key}-in.json", tmp / f"{sname}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": pad, "items": it}), "utf-8")
    waited = CS.wait_gpu(NEED_FREE_GB)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / NB_WORKER[model]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma),
           "--decodes", DECODES[model]]
    print("[r18] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    write_json(p, {"sig": sg, "items": {x["id"]: x["decodes"] for x in res["items"]}, "meta": meta})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"set": sname, "model": model, "key": key, "n": len(it), **meta}, ensure_ascii=False) + "\n")
    out.unlink()


def cmd_gpu(model, sets, keys):
    for s in sets:
        for k in keys:
            run_one(s, model, k)


@functools.lru_cache(maxsize=None)
def nb(sname, model, key):
    c = json.loads(cache_path(sname, model, key).read_text("utf-8"))
    assert c["sig"] == sig(sname, key), (sname, model, key)
    return {int(i): v for i, v in c["items"].items()}


def old_text(sname, model, key):
    """The adopted (existing) 1-best cache."""
    if sname in ("clean", "dom80"):
        return E2.cand(model, key, "clean" if sname == "clean" else "ovl80")
    return RX.asr_texts(SETS[sname][1], model, key)


def cmd_check():
    rows = []
    for s in SETS:
        for m in NB_WORKER:
            for k in RECS:
                o, n = old_text(s, m, k), nb(s, m, k)
                assert set(o) == set(n), (s, m, k)
                mism = [i for i in o if (n[i][ONEBEST[m]][0]["text"] if n[i] else "") != (o[i] or "")]
                mism_norm = [i for i in mism if toks(n[i][ONEBEST[m]][0]["text"] if n[i] else "") != toks(o[i])]
                d = dict(set=s, model=m, recording=k, n=len(o), onebest_mismatch=len(mism),
                         onebest_mismatch_norm=len(mism_norm))
                for nn, dec in NBEST[m].items():
                    top = [i for i in o if n[i] and toks(n[i][dec][0]["text"]) != toks(o[i])]
                    d[f"top1_of_{dec}_differs_norm"] = len(top)
                    d[f"distinct_norm_{dec}"] = float(np.mean([len({tuple(toks(h["text"])) for h in n[i][dec]})
                                                               for i in o if n[i]] or [0]))
                rows.append(d)
    write_json(OUT / "onebest_check.json", rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.groupby(["set", "model"])[[c for c in df.columns if c not in ("set", "model", "recording")]].sum()
          .to_string())
    return rows


# ============================================================================ step 2: hypotheses ====
PREFIX = "moss-r18"
ADOPTED = "moss-r14a__V7-F2-w3"
ADOPTED_LOSO = {"D1": 31.29, "R1": 31.54}
CLASSES = ("CD", "S")
W_ANCHOR = {"CD": 1.5, "S": 3.0}
S_VOTERS = [("FR_raw", "fireredasr2", "S-raw"), ("FR_tse", "fireredasr2", "S-tse"), ("FR_sep", "fireredasr2", "S-sep"),
            ("QW_raw", "qwen3asr", "S-raw"), ("QW_tse", "qwen3asr", "S-tse"), ("QW_sep", "qwen3asr", "S-sep")]
CONFIGS = {"CN-n3": ("cn", 3, 0), "CN-n5": ("cn", 5, 0), "CW-g1": ("cw", 1, 1), "CW-g2": ("cw", 1, 2),
           "CNW-n3": ("cnw", 3, 1)}
FAMILIES = {"F-CN": ["CN-n3", "CN-n5"], "F-CW": ["CW-g1", "CW-g2"], "F-CNW": ["CNW-n3"]}
FALLBACK = defaultdict(int)      # counters of the confidence-mapping fallbacks


def _bytes(model, piece):
    return bytes.fromhex(piece) if model == "qwen3asr" else piece.encode("utf-8")


def char_conf(model, h):
    """Normalised characters of hypothesis h with per-character log-prob (PREREG: token bytes -> characters)."""
    bs = [_bytes(model, p) for p, _ in h["toks"]]
    lps = [lp for _, lp in h["toks"]]
    allb = b"".join(bs)
    owner = []
    for j, b in enumerate(bs):
        owner += [j] * len(b)
    raw = allb.decode("utf-8", errors="replace")
    chars, clp = [], []
    pos = 0
    for ch in raw:
        n = len(ch.encode("utf-8")) if ch != "�" else 1
        js = sorted(set(owner[pos:pos + n]))
        pos += n
        lp = float(sum(lps[j] for j in js))
        for c in normalize(ch):
            chars.append(c)
            clp.append(lp)
    final = toks(h["text"])
    ntok = len(h["toks"])
    cbar = float(np.exp(h["sum_logp"] / (ntok + 1)))
    if chars != final:
        FALLBACK[model] += 1
        new = [None] * len(final)
        for op in Levenshtein.opcodes(chars, final):
            if op.tag in ("equal", "replace"):
                for t in range(op.dest_end - op.dest_start):
                    new[op.dest_start + t] = clp[op.src_start + t]
        m = float(np.mean(clp)) if clp else float(np.log(cbar))
        clp = [x if x is not None else m for x in new]
        chars = final
    return chars, [float(np.exp(x)) for x in clp], cbar


def nbest_list(model, recs, n):
    """Merged normalised n-best: [(chars, confs, cbar, post)] (PREREG: posterior from cumulative log-prob)."""
    if not recs:
        return [([], [], 1.0, 1.0)]
    hs = recs[NBEST[model][n]][:n]
    L = np.array([h["sum_logp"] for h in hs])
    post = np.exp(L - L.max())
    post /= post.sum()
    merged = {}
    for h, p in zip(hs, post):
        c, cf, cb = char_conf(model, h)
        key = tuple(c)
        if key in merged:
            merged[key][3] += float(p)
        else:
            merged[key] = [c, cf, cb, float(p)]
    return [tuple(v) for v in merged.values()]


def onebest(model, recs):
    if not recs:
        return [], [], 1.0
    return char_conf(model, recs[ONEBEST[model]][0])


def align_c(base, chars, conf):
    """asr_ens.align with confidences: fill[g] = (char | '', conf index or None), ins[g] = list of conf indices."""
    fill = [None] * len(base)
    ins = [[] for _ in range(len(base) + 1)]
    for op in Levenshtein.opcodes(base, chars):
        if op.tag in ("equal", "replace"):
            for t in range(op.src_end - op.src_start):
                fill[op.src_start + t] = op.dest_start + t
        elif op.tag == "insert":
            ins[op.src_start] += list(range(op.dest_start, op.dest_end))
    return fill, ins


def votes_of(base, chars, conf, cbar, w, gamma):
    """Per slot (option, weight) and per gap (option, weight) of one hypothesis."""
    fill, ins = align_c(base, chars, conf)
    ng = cbar ** gamma if gamma else 1.0
    sl = []
    for g in range(len(base)):
        j = fill[g]
        if j is None:
            sl.append(("", w * ng))
        else:
            sl.append((chars[j], w * (conf[j] ** gamma if gamma else 1.0)))
    gp = []
    for g in range(len(base) + 1):
        js = ins[g]
        if js:
            gp.append(("".join(chars[j] for j in js),
                       w * (float(np.mean([conf[j] ** gamma for j in js])) if gamma else 1.0)))
        else:
            gp.append(("", w * ng))
    return sl, gp


def vote_detail(base, hyps, w_anchor):
    """hyps: [(slot votes, gap votes)]. Weighted plurality, ties -> MOSS option (asr_ens.vote with k_min = 1).
    Returns (text, edits [(kind, pos, option, weight)])."""
    res, edits = [], []

    def pick(tw, av):
        best = max(tw.values())
        win = [o for o, v in tw.items() if abs(v - best) < 1e-9]
        return av if av in win else sorted(win)[0]
    for g in range(len(base) + 1):
        if hyps:
            tw = defaultdict(float)
            tw[""] += w_anchor
            for _, gp in hyps:
                tw[gp[g][0]] += gp[g][1]
            o = pick(tw, "")
            res.append(o)
            if o != "":
                edits.append(("ins", g, o, tw[o]))
        if g < len(base):
            a = base[g]
            tw = defaultdict(float)
            tw[a] += w_anchor
            for sl, _ in hyps:
                tw[sl[g][0]] += sl[g][1]
            o = pick(tw, a)
            res.append(o)
            if o != a:
                edits.append(("del" if o == "" else "sub", g, o, tw[o]))
    return "".join(res), edits


@functools.lru_cache(maxsize=None)
def cls_ids(key):
    from . import r17
    c = r17.classes(key)
    return {"CD": sorted(c["C"] + c["D"]), "S": sorted(c["S"])}, set(c["C"])


def seg_voters(key, cls, i):
    """[(name, model, recs | None, old 1-best text)] for one segment; VV handled separately."""
    if cls == "CD":
        sname = "clean" if i in cls_ids(key)[1] else "dom80"
        return [(v, m, nb(sname, m, key).get(i), old_text(sname, m, key).get(i, "")) for v, m in
                (("FR", "fireredasr2"), ("QW", "qwen3asr"))]
    return [(v, m, nb(s, m, key).get(i), old_text(s, m, key)[i]) for v, m, s in S_VOTERS]


@functools.lru_cache(maxsize=None)
def vv(key):
    from . import r14
    return r14.vv_info(key)[0]


def seg_fuse(key, cls, i, cfg):
    """cfg in CONFIGS or 'ADO' (adopted rule from the old caches). Returns (base, text, edits)."""
    base = toks(E.load(E.ANCHOR, key)[i].text)
    hyps = []
    for name, model, recs, old in seg_voters(key, cls, i):
        if cfg == "ADO":
            c = toks(old)
            hyps.append(votes_of(base, c, [1.0] * len(c), 1.0, 1.0, 0))
            continue
        kind, n, gamma = CONFIGS[cfg]
        if kind == "cw":
            c, cf, cb = onebest(model, recs)
            hyps.append(votes_of(base, c, cf, cb, 1.0, gamma))
        else:
            for c, cf, cb, p in nbest_list(model, recs, n):
                hyps.append(votes_of(base, c, cf, cb, p, gamma if kind == "cnw" else 0))
    if cls == "S":
        v = vv(key).get(i)
        if v is not None:
            v = list(v)
            hyps.append(votes_of(base, v, [1.0] * len(v), 1.0, 1.0, 0))
    t, ed = vote_detail(base, hyps, W_ANCHOR[cls])
    return base, t, ed


@functools.lru_cache(maxsize=None)
def class_out(key, cls, cfg):
    return {i: seg_fuse(key, cls, i, cfg) for i in cls_ids(key)[0][cls]}


def texts_for(key, cd_cfg, s_cfg):
    anc = E.load(E.ANCHOR, key)
    t = ["".join(toks(h.text)) for h in anc]
    for cls, c in (("CD", cd_cfg), ("S", s_cfg)):
        for i, (_, x, _) in class_out(key, cls, c).items():
            t[i] = x
    return t


def build(key, cd_cfg, s_cfg, name):
    from . import r17
    return r17.hyps_from_texts(key, texts_for(key, cd_cfg, s_cfg), name, r18=f"CD:{cd_cfg}|S:{s_cfg}")


def check_adopted():
    """ADO / ADO rebuilt from the R18 caches must equal the adopted system; also the old caches (asr_ens.vote)."""
    mism = {}
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        new = build(k, "ADO", "ADO", "x")
        mism[k] = sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, new))
        # same with the R18 1-best caches in place of the old ones
        for cls in CLASSES:
            for i in cls_ids(k)[0][cls]:
                vs = seg_voters(k, cls, i)
                for _, m, recs, old in vs:
                    nbt = recs[ONEBEST[m]][0]["text"] if recs else ""
                    if toks(nbt) != toks(old):
                        mism[k] += 1000
    return mism


# ============================================================================ scoring ====
def sysname(cls, cfg):
    return f"{PREFIX}__{cls}-{cfg}"


def score_systems(systems):
    """systems: {name: (cd_cfg, s_cfg) | {key: (cd_cfg, s_cfg)}} -> {name: {key: metrics}} (p2score full metrics)."""
    from . import pipeline_fusion as PF
    items = []
    for name, spec in systems.items():
        for k in RECS:
            cd, s = spec[k] if isinstance(spec, dict) else spec
            hs = build(k, cd, s, name)
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            items.append((name, k, hs))
    sc = PF.score_many(items, jobs=12)
    out = defaultdict(dict)
    for (n, k), m in sc.items():
        out[n][k] = m
    return dict(out)


def dmean(per, dev, x="cpCER"):
    return float(np.mean([per[k][x] for k in RECS if k.endswith(dev)]))


def vs_adopted_chars(key, hyps):
    ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{key}.jsonl")
    seg = ch = 0
    for a, h in zip(ad, hyps):
        if toks(a.text) != toks(h.text):
            seg += 1
            ch += Levenshtein.distance(toks(a.text), toks(h.text))
    return seg, ch


# ============================================================================ dev / ORACLE ====
def _bin(cls, w):
    edges = (1.5, 1.75, 2.0) if cls == "CD" else (3.0, 4.0, 5.0, 6.0, 7.0)
    for a, b in zip(edges, edges[1:]):
        if w <= b + 1e-9:
            return f"({a:g},{b:g}]"
    return f">{edges[-1]:g}"


def dev_prec_rows(cfgs):
    """ORACLE/dev: per segment and subset of edits, changed chars and net change of plain Levenshtein vs the own-speaker
    reference in [start, end] (F34)."""
    from . import pipeline_fusion as PF
    rows = []
    for k in RECS:
        ref = PF.oracle_own(k, 0.0)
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
                    for e in ed:
                        subsets.setdefault("w" + _bin(cls, e[3]), []).append(e)
                    for name, es in subsets.items():
                        if not es:
                            continue
                        sub = {g: o for kd, g, o, _ in es if kd != "ins"}
                        ins = {g: o for kd, g, o, _ in es if kd == "ins"}
                        new = RX.apply_edits(base, sub, ins)
                        rows.append(dict(recording=k, cls=cls, cfg=cfg, i=i, subset=name,
                                         changed=Levenshtein.distance(base, new),
                                         net=Levenshtein.distance(new, r) - e0))
    return rows


def prec_table(df):
    g = df.groupby(["cls", "cfg", "subset"]).agg(changed=("changed", "sum"), net=("net", "sum"),
                                                n_seg=("i", "size")).reset_index()
    g["prec"] = (g.changed - g.net) / (2 * g.changed)
    return g


def dev_voter_rows():
    """ORACLE/dev: segment CER of each voter's 1-best and n-best oracle; char-confidence AUC (1-best chars, char correct =
    'equal' in the Levenshtein alignment to the own-speaker reference)."""
    from sklearn.metrics import roc_auc_score
    from . import pipeline_fusion as PF
    rows, conf = [], defaultdict(lambda: ([], []))
    for k in RECS:
        ref = PF.oracle_own(k, 0.0)
        for cls in CLASSES:
            for i in cls_ids(k)[0][cls]:
                r = ref[i]
                for name, model, recs, old in seg_voters(k, cls, i):
                    vname = name if cls == "S" else f"{name}"
                    d = dict(recording=k, cls=cls, voter=vname, n_ref=len(r))
                    c, cf, _ = onebest(model, recs)
                    d["e_1best"] = Levenshtein.distance(c, r)
                    for n in (3, 5):
                        lst = nbest_list(model, recs, n)
                        d[f"e_oracle_n{n}"] = min(Levenshtein.distance(x[0], r) for x in lst)
                        d[f"e_top_n{n}"] = Levenshtein.distance(max(lst, key=lambda x: x[3])[0], r)
                        d[f"distinct_n{n}"] = len(lst)
                    rows.append(d)
                    ok = [False] * len(c)
                    for op in Levenshtein.opcodes(c, r):
                        if op.tag == "equal":
                            for t in range(op.src_start, op.src_end):
                                ok[t] = True
                    y, s = conf[(cls, model)]
                    y += ok
                    s += cf
    auc = []
    for (cls, model), (y, s) in conf.items():
        y, s = np.array(y), np.array(s)
        bins = []
        for a, b in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
            m = (s >= a) & (s < b)
            bins.append(f"{a:g}-{min(b, 1):g}: {m.mean():.2f} of chars, acc {y[m].mean() if m.any() else float('nan'):.2f}")
        auc.append(dict(cls=cls, model=model, n_chars=len(y), acc=float(y.mean()),
                        auc=float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan"),
                        mean_conf=float(s.mean()), bins="; ".join(bins)))
    return rows, auc


# ============================================================================ run ====
def cmd_run():
    import pandas as pd
    t0 = time.time()
    mism = check_adopted()
    print("adopted reproduction (ADO from old caches; +1000 per R18 1-best mismatch):", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    systems = {sysname("ADO", "ADO"): ("ADO", "ADO")}
    for cls in CLASSES:
        for c in CONFIGS:
            systems[sysname(cls, c)] = (c, "ADO") if cls == "CD" else ("ADO", c)
    sc = score_systems(systems)
    ado = sc[sysname("ADO", "ADO")]
    grid = {cls: {c: {k: sc[sysname(cls, c)][k]["cpCER"] for k in RECS} for c in CONFIGS} for cls in CLASSES}
    # family LOSO per class
    loso_sys, sel = {}, {}
    for cls in CLASSES:
        for fam, cfgs in FAMILIES.items():
            s = CS.loso_shared({c: grid[cls][c] for c in cfgs})
            sel[(cls, fam)] = s
            spec = {}
            for k in RECS:
                c = s[split_recording(k)[0]]
                spec[k] = (c, "ADO") if cls == "CD" else ("ADO", c)
            loso_sys[f"{PREFIX}__{cls}-{fam}-loso"] = spec
    # composition
    csel = {cls: CS.loso_shared(grid[cls]) for cls in CLASSES}
    comp = {k: (csel["CD"][split_recording(k)[0]], csel["S"][split_recording(k)[0]]) for k in RECS}
    ins_best = {cls: min(CONFIGS, key=lambda c: (np.mean([grid[cls][c][k] for k in RECS]), list(CONFIGS).index(c)))
                for cls in CLASSES}
    loso_sys[f"{PREFIX}__compose-loso"] = comp
    loso_sys[f"{PREFIX}__compose-insample"] = (ins_best["CD"], ins_best["S"])
    sc.update(score_systems(loso_sys))
    rows = []
    allspec = {**systems, **loso_sys}
    for name, spec in allspec.items():
        for k in RECS:
            m = sc[name][k]
            hs = read_jsonl(HYPS_ROOT / name / f"{k}.jsonl")
            seg, ch = vs_adopted_chars(k, hs)
            cd, s = spec[k] if isinstance(spec, dict) else spec
            rows.append(dict(system=name, recording=k, device=split_recording(k)[1], cd_cfg=cd, s_cfg=s,
                             kind="LOSO" if name.endswith("-loso") else "in-sample", **m,
                             d_vs_adopted=m["cpCER"] - ado[k]["cpCER"], seg_changed_vs_adopted=seg,
                             chars_changed_vs_adopted=ch))
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    print(f"[r18] scored {len(allspec)} systems in {time.time() - t0:.0f} s", flush=True)
    dv = pd.DataFrame(dev_prec_rows(["ADO", *CONFIGS]))
    pt = prec_table(dv)
    pt.to_csv(OUT / "dev_prec.csv", index=False)
    # per-recording precision of the whole change set
    pr = dv[dv.subset == "all"].groupby(["cls", "cfg", "recording"]).agg(changed=("changed", "sum"),
                                                                       net=("net", "sum")).reset_index()
    pr["prec"] = (pr.changed - pr.net) / (2 * pr.changed)
    pr.to_csv(OUT / "dev_prec_rec.csv", index=False)
    vr, auc = dev_voter_rows()
    pd.DataFrame(vr).to_csv(OUT / "dev_voters.csv", index=False)
    pd.DataFrame(auc).to_csv(OUT / "dev_conf_auc.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": {f"{c}|{f}": s for (c, f), s in sel.items()},
                                  "compose_sel": csel, "compose_insample": ins_best, "fallback": dict(FALLBACK),
                                  "grid": grid})
    print(json.dumps({"compose_sel": csel, "ins_best": ins_best}), flush=True)


# ============================================================================ report ====
def gpu_cost():
    rows = [json.loads(l) for l in open(OUT / "gpu_runs.jsonl", encoding="utf-8")]
    out = []
    for m in ("FireRedTeam/FireRedASR2-AED", "Qwen/Qwen3-ASR-1.7B"):
        rr = [r for r in rows if r["model"] == m]
        dec = defaultdict(float)
        for r in rr:
            for d, w in r["wall_s"].items():
                dec[d] += w
        out.append(dict(model=m, processes=len(rr), crops=sum(r["n"] for r in rr),
                        audio_min=round(sum(r["audio_s"] for r in rr) / 60, 1),
                        process_min=round(sum(r["process_wall_s"] for r in rr) / 60, 1),
                        decode_min=", ".join(f"{d} {w / 60:.1f}" for d, w in dec.items()),
                        peak_gb=max(r["peak_mem_gb"] for r in rr)))
    return out


def _f(x):
    return f"{x:.2f}"


def cmd_report():
    import pandas as pd
    R = json.loads((OUT / "run.json").read_text("utf-8"))
    df = pd.read_csv(OUT / "results.csv")
    ado = df[df.system == sysname("ADO", "ADO")].set_index("recording")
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

    L = ["# R18 — richer voter outputs (n-best lists, character confidences) for the text fusion", "",
         "Code `mtasr/ensemble/r18.py`; workers `mtasr/ensemble/clean_seg_workers/{fireredasr2,qwen3asr}_nbest_worker.py`; "
         "logs `logs/phase2/r18*.log`; caches `results/phase2/r18/asr/`; pre-registration copied below. Adopted best "
         f"`hyps/{ADOPTED}`: D1 31.27 / R1 31.49 in-sample, LOSO 31.29 / 31.54.", "",
         "<!-- INTERPRETATION -->", ""]
    # ---------------- feasibility
    L += ["## Step 1 — interfaces, 1-best equality, cost", ""]
    chk = pd.DataFrame(json.loads((OUT / "onebest_check.json").read_text("utf-8")))
    agg = chk.groupby(["set", "model"]).sum(numeric_only=True).reset_index()
    for c in [c for c in agg.columns if c.startswith("distinct_norm_")]:
        agg[c] = chk.groupby(["set", "model"])[c].mean().values.round(2)
    L += ["1-best equality (FireRed b3n3 top-1 / Qwen3 g1 vs the adopted caches; `onebest_mismatch` = raw string, "
          "`_norm` = after normalisation), how often the top-1 of the n-best decodes differs from the adopted text "
          "(normalised), and the mean number of distinct normalised hypotheses per list:", "",
          md_table(agg), "", "GPU cost (one recording × crop set per process, both decodes of a model in one process):",
          "", md_table(pd.DataFrame(gpu_cost())), ""]
    L += [f"Confidence-mapping fallbacks (token string ≠ final text, confidences carried by alignment): {R['fallback']}.",
          ""]
    # ---------------- voters (dev)
    vr = pd.read_csv(OUT / "dev_voters.csv")
    t = []
    for (cls, v), g in vr.groupby(["cls", "voter"], sort=False):
        n = g.n_ref.sum()
        t.append(dict(cls=cls, voter=v, n_seg=len(g), **{c: round(100 * g[c].sum() / n, 2) for c in
                 ("e_1best", "e_top_n3", "e_oracle_n3", "e_top_n5", "e_oracle_n5")},
                 distinct_n3=round(g.distinct_n3.mean(), 2), distinct_n5=round(g.distinct_n5.mean(), 2)))
    L += ["### Voter quality (ORACLE/dev)", "",
          "Segment CER (%) vs the own-speaker reference in [start, end], pooled over the 6 recordings: adopted 1-best, "
          "the highest-posterior merged hypothesis of the n-best list (`top`), and the n-best oracle (best hypothesis in "
          "the list):", "", md_table(pd.DataFrame(t)), ""]
    auc = pd.read_csv(OUT / "dev_conf_auc.csv")
    L += ["Character-confidence informativeness (1-best characters; correct = `equal` in the Levenshtein alignment to "
          "the reference):", "", md_table(auc), ""]
    # ---------------- reproduction
    L += ["## Step 2 — fusion", "",
          f"Reproduction check: adopted rules rebuilt from the old caches and from the R18 1-best caches → segments "
          f"differing from `{ADOPTED}`: {R['repro_mismatch']}. `{sysname('ADO', 'ADO')}` is that rebuilt copy "
          "(the Δ reference below).", ""]
    for cls in CLASSES:
        L += [f"### Class {cls} ({'clean + dom80, FR + QW, MOSS 1.5' if cls == 'CD' else 'S, 6 front-end voters + VV, MOSS 3'})",
              "", "In-sample (other class adopted); Δ vs the adopted system per recording:", ""]
        t = [sysrow(c, sysname(cls, c)) for c in CONFIGS]
        L += [md_table(pd.DataFrame(t)), ""]
        t, v = [], []
        for fam in FAMILIES:
            name = f"{PREFIX}__{cls}-{fam}-loso"
            d = sysrow(f"{fam} LOSO", name)
            d["folds pick"] = " / ".join(R["loso_sel"][f"{cls}|{fam}"][s] for s in SESSIONS)
            t.append(d)
            ok, m, worst = verdict(name)
            v.append(f"- **{cls} {fam}**: LOSO {m['D1']:.2f} / {m['R1']:.2f} vs 31.29 / 31.54, worst recording "
                     f"{worst:+.2f} → **{'PASS' if ok else 'FAIL'}**")
        L += ["Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6):", "", md_table(pd.DataFrame(t)), "",
              *v, ""]
    # ---------------- composition
    t = [sysrow("compose in-sample (" + " + ".join(R["compose_insample"][c] for c in CLASSES) + ")",
                f"{PREFIX}__compose-insample")]
    d = sysrow("compose LOSO", f"{PREFIX}__compose-loso")
    d["folds pick (CD | S)"] = " / ".join(f"{R['compose_sel']['CD'][s]} | {R['compose_sel']['S'][s]}" for s in SESSIONS)
    t.append(d)
    ok, m, worst = verdict(f"{PREFIX}__compose-loso")
    L += ["### Composition across classes (pre-registered: per fold each class's best of its 5 configs)", "",
          md_table(pd.DataFrame(t)), "",
          f"- **composed**: LOSO {m['D1']:.2f} / {m['R1']:.2f} vs 31.29 / 31.54, worst recording {worst:+.2f} → "
          f"**{'PASS' if ok else 'FAIL'}**", ""]
    # ---------------- precision
    pt = pd.read_csv(OUT / "dev_prec.csv")
    for cls in CLASSES:
        p = pt[pt.cls == cls]
        cols = ["all", "sub", "ins", "del"] + sorted(s for s in p.subset.unique() if s.startswith("w"))
        t = []
        for c in ["ADO", *CONFIGS]:
            d = dict(cfg="adopted" if c == "ADO" else c)
            for s in cols:
                r = p[(p.cfg == c) & (p.subset == s)]
                d[s] = f"{r.prec.iloc[0]:.3f} ({int(r.changed.iloc[0])}, {int(r.net.iloc[0]):+d})" if len(r) else "—"
            t.append(d)
        L += [f"### Precision of the changes vs MOSS, class {cls} (ORACLE/dev, plain Levenshtein, F34)", "",
              "prec = (changed − net) / (2·changed) against the own-speaker reference in [start, end]; cells "
              "`prec (changed chars, net error change)`; net < 0 = fewer errors. `w(a,b]` = edits whose winning option "
              "had total voter weight in (a, b] (support; anchor weight "
              f"{W_ANCHOR[cls]:g}).", "", md_table(pd.DataFrame(t)), ""]
    pr = pd.read_csv(OUT / "dev_prec_rec.csv")
    t = []
    for (cls, c), g in pr.groupby(["cls", "cfg"], sort=False):
        d = dict(cls=cls, cfg="adopted" if c == "ADO" else c)
        for _, r in g.iterrows():
            d[short[r.recording]] = f"{r.prec:.2f} ({int(r.changed)}, {int(r.net):+d})"
        t.append(d)
    L += ["Per recording (all edits):", "", md_table(pd.DataFrame(t)), ""]
    L += ["## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8")]
    (OUT / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L[:400]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--model")
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--keys", nargs="*", default=RECS)
    a = ap.parse_args(argv)
    if a.cmd == "gpu":
        cmd_gpu(a.model, a.sets, a.keys)
    elif a.cmd == "check":
        cmd_check()
    elif a.cmd == "run":
        cmd_run()
    elif a.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
