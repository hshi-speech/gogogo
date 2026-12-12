"""Phase 2 R19: target-speaker VAD (SOND, AliMeeting-trained, profile-based) as an alternative activity source for the
dom80 / S class definitions of the adopted system. Pre-registration: results/phase2/r19/PREREG.md.

Activity sources (boolean [T, K] at 10 ms, columns = adopted (anchor) speakers where mapped):
  nemo  : Nemotron-3 posteriors > 0.5 (adopted; all Nemotron channels)
  sond  : SOND model-card binarisation (`act_default`, mtasr/diar/tsvad_run.py); column k = adopted speaker k
  union : frame OR of the two after mapping Nemotron channels onto adopted speakers (ovl_tse.nemo_map, Hungarian on
          co-occurrence); unmapped Nemotron channels kept as extra columns
  inter : frame AND of the two (unmapped Nemotron channels dropped)
Classes (as adopted): C = anchor segments >= 1 s overlapping no other segment (unchanged); D(src) = anchor-overlapped
>= 1 s with one speaker alone on >= 80 % of frames under src; S(src) = the rest of the anchor-overlapped >= 1 s segments
whose speaker has an enrolment (enrolment = the adopted Nemotron-based one, unchanged).
Text rule per class = the adopted R18 CN-n5 rule (MOSS w 1.5 vs FR/QW 5-best CN on CD; MOSS w 3 vs 6 FR/QW x raw/tse/sep
5-best CN + VibeVoice on S).

Library reuse (nothing modified): asr_ens, asr_ens2, clean_seg_asr, ovl_tse, ovl_retx, r14, r17, r18, p2score,
pipeline_fusion, diar.nvidia_eval. References only in `dev_*` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.r19 dev        # DER / overlap table (dev, ORACLE)
    .venv/bin/python -m mtasr.ensemble.r19 sets       # class sizes / moves + GPU estimate
    .venv/bin/python -m mtasr.ensemble.r19 extract --key K   # TSE / sep crops for new S segments (GPU)
    .venv/bin/python -m mtasr.ensemble.r19 asr --model M     # 5-best decodes for new D / S crops (GPU)
    .venv/bin/python -m mtasr.ensemble.r19 run        # build, score, LOSO
    .venv/bin/python -m mtasr.ensemble.r19 report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import time
from collections import defaultdict

import numpy as np

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, split_recording, recordings, \
    load_reference
from . import asr_ens as E
from . import asr_ens2 as E2
from . import clean_seg_asr as CS
from . import ovl_retx as RX
from . import ovl_tse as OT
from . import r18 as R18

OUT = RESULTS_ROOT / "phase2" / "r19"
ASR = OUT / "asr"
AUDIO = OUT / "audio"
FR = RESULTS_ROOT / "phase2" / "diar_guided" / "frames"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
toks = E.toks
SOURCES = ["nemo", "sond", "union", "inter"]
PREFIX = "moss-r19"
ADOPTED = "moss-r18__compose-insample"
ADOPTED_IS = {"D1": 31.18, "R1": 31.41}
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
CFG = "CN-n5"
DOM, MIN_DUR = 0.8, 1.0
NEED_FREE_GB = 10.0


# ============================================================================ activity ====
@functools.lru_cache(maxsize=None)
def nemo_raw(key):
    z = np.load(FR / "nemotron3" / f"{key}.npz")
    assert float(z["t0"]) == 0.0 and abs(float(z["hop"]) - 0.01) < 1e-9
    return z["probs"] > 0.5


@functools.lru_cache(maxsize=None)
def sond_raw(key, binar="default"):
    z = np.load(FR / "sond" / f"{key}.npz")
    assert float(z["t0"]) == 0.0 and abs(float(z["hop"]) - 0.01) < 1e-9
    a = z["act_default"].astype(bool) if binar == "default" else z["probs"] > 0.5
    return a, [str(s) for s in z["speakers"]]


@functools.lru_cache(maxsize=None)
def activity(key, src, binar="default"):
    """-> (act [T, K'] bool, column labels). Labels: adopted speaker or 'nemo<k>' for unmapped Nemotron channels."""
    N = nemo_raw(key)
    if src == "nemo":
        mp = OT.nemo_map(key)
        return N, [mp.get(k, f"nemo{k}") for k in range(N.shape[1])]
    A, spk = sond_raw(key, binar)
    if src == "sond":
        return A, spk
    T = max(len(N), len(A))
    N = np.pad(N, ((0, T - len(N)), (0, 0)))
    A = np.pad(A, ((0, T - len(A)), (0, 0)))
    inv = {s: k for k, s in OT.nemo_map(key).items()}
    cols, lab = [], []
    for j, s in enumerate(spk):
        n = N[:, inv[s]] if s in inv else np.zeros(T, bool)
        cols.append(A[:, j] | n if src == "union" else A[:, j] & n)
        lab.append(s)
    if src == "union":
        for k in range(N.shape[1]):
            if OT.nemo_map(key).get(k) not in spk:
                cols.append(N[:, k])
                lab.append(f"nemo{k}")
    return np.stack(cols, 1), lab


@functools.lru_cache(maxsize=None)
def dominance(key, src, binar="default"):
    """Same formula as asr_ens2.dominance, with the activity of `src`."""
    P, _ = activity(key, src, binar)
    single = P.sum(1) == 1
    out = []
    for h in E.load(E.ANCHOR, key):
        a, b = int(round(h.start / 0.01)), int(round(h.end / 0.01))
        a, b = max(0, a), min(len(P), b)
        if b <= a:
            out.append(0.0)
            continue
        out.append(float((single[a:b, None] & P[a:b]).mean(0).max()))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def enrolled(key):
    return set(OT.enrol_segments(key))      # adopted enrolment (Nemotron-based, unchanged)


@functools.lru_cache(maxsize=None)
def classes(key, src):
    hs = list(E.load(E.ANCHOR, key))
    fl = CS.clean_flags(hs)
    dom = dominance(key, src)
    C = [i for i, h in enumerate(hs) if fl[i] and h.dur >= MIN_DUR]
    ov = [i for i, h in enumerate(hs) if not fl[i] and h.dur >= MIN_DUR]
    D = [i for i in ov if dom[i] >= DOM]
    S = [i for i in ov if dom[i] < DOM and hs[i].speaker in enrolled(key)]
    return {"C": C, "D": D, "S": S}


def check_nemo_classes():
    from . import r17
    bad = {}
    for k in RECS:
        a, b = classes(k, "nemo"), r17.classes(k)
        bad[k] = {c: (sorted(a[c]) != sorted(b[c])) for c in "CDS"}
        assert dominance(k, "nemo") == E2.dominance(k), k
    return bad


# ============================================================================ dev (ORACLE) ====
def _items(act, lab):
    out = []
    for k in range(act.shape[1]):
        d = np.diff(np.concatenate([[0], act[:, k].astype(np.int8), [0]]))
        out += [(i * 0.01, j * 0.01, lab[k]) for i, j in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    return out


def dev_rows():
    """ORACLE/dev: DER etc. per source (nvidia_eval.eval_items) + single-speaker frame diagnostics."""
    from ..diar import nvidia_eval as NE
    rows = []
    variants = [("nemo", "default"), ("sond", "default"), ("sond", "p05"), ("union", "default"), ("inter", "default")]
    for k in RECS:
        ref = [(h.start, h.end, h.speaker) for h in load_reference(k)]
        T = int(np.ceil(max(e for _, e, _ in ref) / 0.01)) + 1
        R = np.zeros((T, len({s for *_, s in ref})), bool)
        rs = sorted({s for *_, s in ref})
        for a, b, s in ref:
            R[int(round(a / 0.01)):int(round(b / 0.01)), rs.index(s)] = True
        rn = R.sum(1)
        Nn = activity(k, "nemo")[0]
        for src, bz in variants:
            A, lab = activity(k, src, bz)
            r = NE.eval_items(k, ref, _items(A, lab))
            n = A.sum(1)
            L = min(len(n), T)
            single = n[:L] == 1
            # agreement with Nemotron on single-speaker frames (same mapped speaker alone)
            NA, nl = activity(k, "nemo")
            Lm = min(L, len(NA))
            ns = NA[:Lm].sum(1) == 1
            nsp = np.array([nl[j] for j in NA[:Lm].argmax(1)])
            sp = np.array([lab[j] for j in A[:Lm].argmax(1)])
            agree = float(((n[:Lm] == 1) & ns & (sp == nsp)).sum() / max(ns.sum(), 1))
            rows.append(dict(recording=k, device=k[-2:], source=src if bz == "default" else f"{src}@p0.5",
                             **{x: round(float(r[x]), 2) for x in ("DER", "miss", "FA", "confusion", "ovl_recall",
                                                                  "ovl_precision")},
                             single_s=round(float(single.sum() * 0.01), 0),
                             single_prec=round(100 * float((single & (rn[:L] == 1)).sum() / max(single.sum(), 1)), 1),
                             single_in_refovl=round(100 * float((single & (rn[:L] >= 2)).sum() / max(single.sum(), 1)), 1),
                             agree_nemo_single=round(100 * agree, 1), n_cols=A.shape[1]))
    return rows


def cmd_dev():
    import pandas as pd
    df = pd.DataFrame(dev_rows())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dev_der.csv", index=False)
    cols = ["DER", "miss", "FA", "confusion", "ovl_recall", "ovl_precision", "single_prec", "single_in_refovl",
            "agree_nemo_single"]
    mac = df.groupby(["source", "device"])[cols].mean().round(2).reset_index()
    mac.to_csv(OUT / "dev_der_macro.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    print(mac.to_string(index=False))


# ============================================================================ sets ====
def set_rows():
    rows = []
    for k in RECS:
        base = classes(k, "nemo")
        for src in SOURCES:
            c = classes(k, src)
            rows.append(dict(recording=k, source=src, C=len(c["C"]), D=len(c["D"]), S=len(c["S"]),
                             D_new=len(set(c["D"]) - set(base["D"])), D_lost=len(set(base["D"]) - set(c["D"])),
                             S_new=len(set(c["S"]) - set(base["S"])), S_lost=len(set(base["S"]) - set(c["S"])),
                             new_D_s=round(sum(E.load(E.ANCHOR, k)[i].dur for i in set(c["D"]) - set(base["D"])), 1),
                             new_S_s=round(sum(E.load(E.ANCHOR, k)[i].dur for i in set(c["S"]) - set(base["S"])), 1)))
    return rows


def dev_class_purity():
    """ORACLE/dev: reference dominance (max over ref speakers of the share of frames where that speaker alone talks)
    of the D / S segments per source; share of D segments with reference dominance >= 0.8."""
    rows = []
    for k in RECS:
        ref = load_reference(k)
        rs = sorted({h.speaker for h in ref})
        T = int(np.ceil(max(h.end for h in ref) / 0.01)) + 1
        R = np.zeros((T, len(rs)), bool)
        for h in ref:
            R[int(round(h.start / 0.01)):int(round(h.end / 0.01)), rs.index(h.speaker)] = True
        single = R.sum(1) == 1
        hs = E.load(E.ANCHOR, k)

        def rdom(i):
            a, b = int(round(hs[i].start / 0.01)), min(T, int(round(hs[i].end / 0.01)))
            return float((single[a:b, None] & R[a:b]).mean(0).max()) if b > a else 0.0
        for src in SOURCES:
            c = classes(k, src)
            for cls in ("D", "S"):
                d = [rdom(i) for i in c[cls]]
                rows.append(dict(recording=k, source=src, cls=cls, n=len(d), ref_dom_mean=round(float(np.mean(d)), 3),
                                 ref_dom80_share=round(float(np.mean([x >= 0.8 for x in d])), 3)))
    return rows


def new_ids(key, cls):
    """Segments needing new crops / decodes for any source of the family (union over sources)."""
    base = set(classes(key, "nemo")[cls])
    return sorted(set().union(*[set(classes(key, s)[cls]) for s in SOURCES]) - base)


def cmd_sets():
    import pandas as pd
    print(check_nemo_classes())
    df = pd.DataFrame(set_rows())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "class_sets.csv", index=False)
    print(df.to_string(index=False))
    pu = pd.DataFrame(dev_class_purity())
    pu.to_csv(OUT / "dev_class_purity.csv", index=False)
    print(pu.groupby(["source", "cls"])[["n", "ref_dom_mean", "ref_dom80_share"]].agg(
        {"n": "sum", "ref_dom_mean": "mean", "ref_dom80_share": "mean"}).round(3).to_string())
    nd = sum(len(new_ids(k, "D")) for k in RECS)
    ns = sum(len(new_ids(k, "S")) for k in RECS)
    sd = sum(E.load(E.ANCHOR, k)[i].dur for k in RECS for i in new_ids(k, "D"))
    ss = sum(E.load(E.ANCHOR, k)[i].dur for k in RECS for i in new_ids(k, "S"))
    print(json.dumps(dict(new_D=nd, new_D_s=round(sd, 1), new_S=ns, new_S_s=round(ss, 1))))


# ============================================================================ fusion ====
@functools.lru_cache(maxsize=None)
def nb_new(sname, model, key):
    p = ASR / sname / f"{model}.json"
    c = json.loads(p.read_text("utf-8"))
    items = [it for k in RECS for it in asr_items_new(sname, k)]
    pad = E.PAD if sname == "dom80" else 0.0
    assert c["sig"] == [pad] + [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items], (sname, model)
    return {int(i.split("|")[1]): v for i, v in c["items"].items() if i.split("|")[0] == key}


@functools.lru_cache(maxsize=None)
def old_cls(key):
    from . import r17
    return {c: set(v) for c, v in r17.classes(key).items()}


@functools.lru_cache(maxsize=None)
def vv_new(key):
    """VibeVoice chars for new S segments: r14.vv_info's rule applied to other segment ids."""
    from . import r14
    an = E.nemo_of(RX.ANCHOR, key)
    hs = list(RX.load(r14.VV, key))
    nm = E.nemo_of(r14.VV, key)
    order = sorted(range(len(hs)), key=lambda i: hs[i].start)
    segs, nms = [hs[i] for i in order], [nm[i] for i in order]
    starts = [h.start for h in segs]
    maxdur = max((h.end - h.start for h in segs), default=0.0)
    anc = RX.load(RX.ANCHOR, key)
    out = {}
    for i in new_ids(key, "S"):
        h = anc[i]
        out[i] = None if an[i] is None else E.candidates(h.start, h.end, an[i], segs, nms, starts, maxdur)
    return out


def recs_of(key, cls, i, model, version="raw"):
    if cls == "C":
        return R18.nb("clean", model, key).get(i)
    if cls == "D":
        if i in old_cls(key)["D"]:
            return R18.nb("dom80", model, key).get(i)
        return nb_new("dom80", model, key).get(i)
    if i in old_cls(key)["S"]:
        return R18.nb(f"S-{version}", model, key).get(i)
    return nb_new(f"S-{version}", model, key).get(i)


def seg_fuse(key, cls, i):
    """Adopted R18 CN-n5 rule for one segment of class C / D / S."""
    base = toks(E.load(E.ANCHOR, key)[i].text)
    kind, n, gamma = R18.CONFIGS[CFG]
    hyps = []
    if cls in ("C", "D"):
        voters = [(m, "raw") for m in ("fireredasr2", "qwen3asr")]
    else:
        voters = [(m, v) for m in ("fireredasr2", "qwen3asr") for v in ("raw", "tse", "sep")]
    for m, v in voters:
        for c, cf, cb, p in R18.nbest_list(m, recs_of(key, cls, i, m, v), n):
            hyps.append(R18.votes_of(base, c, cf, cb, p, 0))
    if cls == "S":
        vv = R18.vv(key).get(i) if i in old_cls(key)["S"] else vv_new(key)[i]
        if vv is not None:
            vv = list(vv)
            hyps.append(R18.votes_of(base, vv, [1.0] * len(vv), 1.0, 1.0, 0))
    t, ed = R18.vote_detail(base, hyps, R18.W_ANCHOR["CD" if cls in ("C", "D") else "S"])
    return t


@functools.lru_cache(maxsize=None)
def texts_for(key, src):
    t = ["".join(toks(h.text)) for h in E.load(E.ANCHOR, key)]
    for cls, ids in classes(key, src).items():
        for i in ids:
            t[i] = seg_fuse(key, cls, i)
    return t


def sysname(src):
    return f"{PREFIX}__act-{src}"


def cmd_run():
    import pandas as pd
    from . import r17
    from . import pipeline_fusion as PF
    t0 = time.time()
    # reproduction: nemo == adopted
    mism = {}
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        nt = texts_for(k, "nemo")
        assert len(ad) == len(nt)
        mism[k] = sum("".join(toks(a.text)) != b for a, b in zip(ad, nt))
    print("reproduction mismatches vs adopted:", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    items = []
    for src in SOURCES:
        for k in RECS:
            hs = r17.hyps_from_texts(k, texts_for(k, src), sysname(src), r19=f"act:{src}")
            write_jsonl(hs, HYPS_ROOT / sysname(src) / f"{k}.jsonl")
            items.append((sysname(src), k, hs))
    sc = PF.score_many(items, jobs=12)
    grid = {src: {k: sc[(sysname(src), k)]["cpCER"] for k in RECS} for src in SOURCES}
    sel = CS.loso_shared(grid)
    loso = {k: sel[split_recording(k)[0]] for k in RECS}
    lname = f"{PREFIX}__family-loso"
    lh = []
    for k in RECS:
        hs = [h.replace(system=lname) for h in read_jsonl(HYPS_ROOT / sysname(loso[k]) / f"{k}.jsonl")]
        write_jsonl(hs, HYPS_ROOT / lname / f"{k}.jsonl")
        lh.append((lname, k, hs))
    sc.update(PF.score_many(lh, jobs=6))
    ado = {k: sc[(sysname("nemo"), k)]["cpCER"] for k in RECS}
    rows = []
    for name, spec in [*[(sysname(s), {k: s for k in RECS}) for s in SOURCES], (lname, loso)]:
        for k in RECS:
            m = sc[(name, k)]
            ref_t = texts_for(k, "nemo")
            new_t = texts_for(k, spec[k])
            rows.append(dict(system=name, recording=k, device=split_recording(k)[1], source=spec[k],
                             kind="LOSO" if name == lname else "in-sample", **m,
                             d_vs_adopted=m["cpCER"] - ado[k],
                             seg_changed_vs_adopted=sum(a != b for a, b in zip(ref_t, new_t))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": sel, "grid": grid,
                                  "wall_s": round(time.time() - t0, 1)})
    print(df[["system", "recording", "cpCER", "d_vs_adopted", "seg_changed_vs_adopted"]].to_string(index=False))
    print(json.dumps({"loso_sel": sel}))


VERDICT = """**Not adopted.** Family LOSO (activity ∈ {Nemotron, SOND, union, intersection}) = **31.22 / 31.49**
(31.215 / 31.493) vs the rule ≤ 31.21 / 31.44: fails on both tracks (worst recording +0.16, 20260909-1_R1). No single
alternative source is better in-sample on both tracks: SOND 31.17 / 31.52, union 31.18 / 31.45, intersection 31.18 /
31.44 vs adopted 31.18 / 31.41; every per-recording difference is within ±0.28 pp. The adopted system (Nemotron activity)
is unchanged. SOND's overlap recall is only modestly higher than Nemotron's (36.8 / 32.5 vs 29.8 / 27.1 %) at much
lower precision (77.5 / 73.5 vs 90.4 / 90.5 %) and with 3–5× the speaker confusion; the union reaches 55–57 % recall at
52–67 % precision. GPU 16.4 min (TS-VAD 1.3, new TSE / sep crops 1.2, new 5-best decodes 13.9) — 1.4 min above the
15-min gate; the pre-run estimate (≈ 12–13 min from the R18 / R10 per-crop costs, decodes batched across recordings)
was under the gate but was not written into PREREG.md, so this is stated here rather than hidden."""

INTERP = """1. **A Chinese-meeting TS-VAD with external profiles exists and runs (SOND), but on ear1 it is not a better
activity source than Nemotron.** Its DER is 7–12 pp worse (32.7 / 39.4 vs 25.9 / 27.5): it trades Nemotron's misses
(21–23 % → 13–14 %) for false alarms (2 → 11–12 %) and speaker confusion (2.4–2.6 → 8.8–13.3 %), the confusion
concentrated on the hard session 20260909-6 (22–25 %; DER 58 / 62) and on 20260915-6_R1 (11 %, overlap recall 6.7 %).
Likely causes: the profiles are SOND's own CN-Celeb x-vectors, which barely separate these speakers (cosine 0.93–0.99
between speakers of one recording; SOND cannot consume the ERes2Net-aug centroids), single-distant-channel 48 → 16 kHz
audio vs AliMeeting's far-field array training data, and the fallback profile of S04 in 20260915-6 (no clean audio).
2. **Higher overlap recall did not translate into a better dom80 / S split.** Counter to the hypothesis, SOND makes
*more* anchor-overlapped segments look single-speaker-dominant (D 477 → 834 segments; 514 new D segments over the family)
because it assigns one speaker more decisively than Nemotron inside MOSS's overlapped segments; ORACLE purity of D drops
(segments with reference dominance ≥ 0.8: Nemotron 0.52, union 0.47, intersection 0.44, SOND 0.39). Nemotron's
single-speaker frames are also the most reliable (single-speaker precision vs reference 79.4 / 78.8 % vs SOND 71.8 /
70.4 %). The union lowers the share of single-speaker frames that are really overlapped (18.6 → 13.0 %) — the intended
effect — but adds false-alarm frames, and its D set ends up close to Nemotron's (533 vs 477), so the text barely moves
(167 segments change, net ±0.1 pp).
3. **The text rule is robust to the class boundary.** Moving ~100–250 segments between the CD rule (MOSS w 1.5 vs two
5-best CNs) and the S rule (MOSS w 3 vs six 5-best CNs + VibeVoice) changes cpCER by ≤ 0.28 pp per recording in either
direction, which is the fold-noise level of this project (F21). The dom80 / S boundary is not where the remaining error
lives; consistent with F27, the overlapped deletions sit inside MOSS's own segments and no activity source changes
that.
4. What was *not* tested (by PREREG): re-deriving the TSE enrolment from SOND activity (would re-extract and re-decode
all ≈ 1,240 S crops, ≈ 60 GPU-min) and using SOND for the speaker count (SOND is profile-driven: it cannot add a speaker).
Given SOND's higher confusion, a better enrolment from it is unlikely. NSD-MS2S (the stronger CHiME TS-VAD) has no
released checkpoint and would need training."""


def gpu_minutes():
    tsvad = 0.0
    for m in sorted((FR / "sond").glob("*.meta.json")):
        tsvad += json.loads(m.read_text())["wall_s"]
    ext = asr = 0.0
    p = OUT / "gpu_runs.jsonl"
    if p.exists():
        for l in p.read_text().splitlines():
            d = json.loads(l)
            if d["step"] == "extract":
                ext += d["wall_s"] - d.get("gpu_wait_s", 0)
            else:
                asr += d["process_wall_s"]
    return dict(tsvad=round(tsvad / 60, 1), extract=round(ext / 60, 1), asr=round(asr / 60, 1),
                total=round((tsvad + ext + asr) / 60, 1))


def cmd_report():
    import pandas as pd
    dev = pd.read_csv(OUT / "dev_der.csv")
    mac = pd.read_csv(OUT / "dev_der_macro.csv")
    sets = pd.read_csv(OUT / "class_sets.csv")
    res = pd.read_csv(OUT / "results.csv")
    run = json.loads((OUT / "run.json").read_text())
    g = gpu_minutes()
    lname = f"{PREFIX}__family-loso"

    def dm(name, dev_):
        r = res[(res.system == name) & (res.device == dev_)]
        return float(r.cpCER.mean())
    L = []
    L += ["# R19 — target-speaker VAD (SOND) as the activity source for the dom80 / S classes", "",
          "Code: `mtasr/diar/tsvad_run.py` (SOND worker, own venv `envs/sond/venv`), `mtasr/ensemble/r19.py` (dev table,",
          "class sets, new crops / decodes, fusion, scoring, LOSO), `scripts/run_tsvad_sond.sh`. Pre-registration:",
          "`results/phase2/r19/PREREG.md`. Logs: `logs/phase2/r19_tsvad.log`, `r19_extract.log`, `r19_asr.log`.",
          "Frames / RTTM: `results/phase2/diar_guided/{frames,rttm}/sond/` (Nemotron layout + `act_default`).", ""]
    L += ["## Verdict", "", VERDICT, ""]
    L += ["## 1. Availability (2026-12-12)", "",
          "| system | what exists | licence | Chinese-meeting weights | runnable here |",
          "|---|---|---|---|---|",
          "| **NSD-MS2S** (USTC, CHiME-7/8 DASR winner; github `liyunlongaaa/NSD-MS2S`) | code (training / decoding scripts, "
          "Kaldi i-vector extractor `exp/nnet3_recipe_ivector`, decoded RTTMs of CHiME-7 eval / DiPCo dev); **no model "
          "checkpoint** in the repo, no GitHub release | none stated (no LICENSE file) | no (CHiME-6 / Mixer6 / DiPCo, English, "
          "simulated) | **no** (would need training) |",
          "| NSD-MA-MSE (predecessor, `Maokui-He/NSD-MA-MSE`) | code + AMI decode outputs (`.npy` posteriors), i-vector "
          "extractor; no checkpoint | none stated | no (AMI) | no |",
          "| **SOND** (Alibaba DAMO, EMNLP 2022; ModelScope `iic/speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch`) "
          "| `sond.pth` (170 MB) + configs; profile extractor `iic/speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch` "
          "(73 MB) | **Apache-2.0** (both) | **yes: AliMeeting** (reported DER 4.21 % on AliMeeting test with oracle "
          "profiles) | **yes** — funasr 0.8.8 pinned (`--no-deps`; its `umap` dependency does not resolve), modelscope "
          "1.9.5, datasets 2.13.0, torch 2.7.1+cu128, py3.10; model built via `funasr.bin.diar_infer.Speech2DiarizationSOND` "
          "directly (no modelscope pipeline); ≈ 25 min setup incl. download |",
          "| M2MeT / AliMeeting baselines (`yufan-aslp/AliMeeting`) | Kaldi / VBx clustering recipe, no TS-VAD weights | none "
          "stated | — | no |",
          "| other ModelScope diarization models (search \"diarization\") | SOND en-us (CallHome / SWBD, 8 kHz), EEND-OLA "
          "CallHome, CAM++ / ERes2Net clustering pipelines, pyannote mirrors, Nemotron mirrors | — | no other TS-VAD | — |",
          "", "SOND cannot take the ERes2Net-aug centroids (its speaker encoder expects its own 256-d x-vectors), so the "
          "profiles are SOND's own x-vectors of the adopted system's single-speaker segments (PREREG). Eligibility for "
          "the evaluation (AliMeeting-trained) is unverified, as for DiariZen.", ""]
    L += ["## 2. Run", "",
          f"One recording per process, 16 s windows / 8 s shift, 200 windows per recording, ≈ 9 s inference + 5 s "
          f"loading per recording, peak 2.4 GB. GPU minutes: TS-VAD {g['tsvad']}, TSE / sep crops for new S segments "
          f"{g['extract']}, 5-best decodes for new D / S crops {g['asr']}; **total {g['total']} GPU-min**.", ""]
    metas = [json.loads(p.read_text()) for p in sorted((FR / "sond").glob("*.meta.json"))]
    L += [md_table(pd.DataFrame([dict(recording=m["rec"], profiles=" ".join(f"{s}:{m['profile_s'][s]}s"
                                                                            + ("*" if m["profile_rule"][s] != "clean>=1s" else "")
                                                                            for s in m["speakers"]),
                                      active_frac=" ".join(f"{x:.2f}" for x in m["active_frac_default"]),
                                      max_profile_cos=round(max(m["profile_cos"].values()), 3)) for m in metas])),
          "", "`*` = fallback profile (all of the speaker's segments, overlapped too). SOND x-vector profiles are very "
          "similar to each other (cosine 0.93–0.99 between speakers of a recording).", ""]
    L += ["## 3. Dev analysis (ORACLE / dev: references used; collar 0.25, overlap scored; macro over sessions)", "",
          "single_prec = share of the source's single-speaker frames that are single-speaker in the reference; "
          "single_in_refovl = share of them that are reference-overlapped (the error that pushes overlapped speech into "
          "dom80); agree_nemo_single = share of Nemotron single-speaker frames where the source also has exactly one "
          "speaker and it is the same (mapped) speaker.", "",
          md_table(mac), "", "Per recording:", "", md_table(dev), ""]
    L += ["## 4. Class sets (reference-free)", "",
          "D = anchor-overlapped ≥ 1 s with one speaker alone on ≥ 80 % of frames; S = the rest (with enrolment). C "
          "unchanged. `*_new` / `*_lost` relative to Nemotron (adopted).", "", md_table(sets), ""]
    pu = pd.read_csv(OUT / "dev_class_purity.csv")
    pt = pu.groupby(["source", "cls"]).agg(n=("n", "sum"), ref_dom_mean=("ref_dom_mean", "mean"),
                                           ref_dom80_share=("ref_dom80_share", "mean")).round(3).reset_index()
    L += ["Class purity (ORACLE / dev): mean over recordings of the segments' reference dominance (share of the "
          "segment's frames where one reference speaker talks alone, max over speakers) and the share of segments "
          "with reference dominance ≥ 0.8.", "", md_table(pt), ""]
    L += ["## 5. cpCER (in-sample per config, family LOSO)", ""]
    rows = []
    for src in SOURCES + ["family-loso"]:
        name = sysname(src) if src != "family-loso" else lname
        r = res[res.system == name].set_index("recording")
        rows.append(dict(system=f"`{name}`", D1=round(dm(name, "D1"), 2), R1=round(dm(name, "R1"), 2),
                         **{k: round(float(r.loc[k, "cpCER"]), 2) for k in RECS},
                         worst_vs_adopted=round(float(r.d_vs_adopted.max()), 2),
                         seg_changed=int(r.seg_changed_vs_adopted.sum())))
    L += [md_table(pd.DataFrame(rows)), "",
          "LOSO selection per held-out session: " + ", ".join(f"{s}: {v}" for s, v in run["loso_sel"].items()), "",
          f"Reproduction: `act-nemo` = `{ADOPTED}` text-for-text on all 6 recordings (mismatches {run['repro_mismatch']}).",
          ""]
    L += ["## 6. Interpretation", "", INTERP, ""]
    (OUT / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L))


# ============================================================================ GPU: new crops ====
def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cmd_extract():
    """WeSep TSE + MossFormer2 sep crops for the new S segments of all recordings in one process (code path of
    ovl_retx.cmd_extract: same enrolment, crop bounds, long-TSE windows, stream selection and gain)."""
    import soundfile as sf
    import torch
    waited = OT._gpu_wait(8.0)
    t_start = time.time()
    from .reattr2 import ERes2NetAugEmbedder
    from ..tse.wesep import WeSepTSE
    from ..separation.mossformer2 import MossFormer2SS16K
    emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)

    def EMB(ws):
        e = np.asarray(emb.embed(list(ws)), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    jobs = {}
    for k in RECS:
        ids = new_ids(k, "S")
        if not ids:
            continue
        x = OT._read16(k)
        hs = RX.load(RX.ANCHOR, k)
        enr_segs = OT.enrol_segments(k)
        enr = {s: np.concatenate([x[int(a * RX.SR):int(b * RX.SR)] for a, b in v])[:int(OT.ENR_MAX * RX.SR)]
               for s, v in enr_segs.items()}
        enr = {s: w for s, w in enr.items() if len(w) >= RX.SR}
        assert all(hs[i].speaker in enr for i in ids)
        spk = sorted(enr)
        enr_E = dict(zip(spk, EMB([enr[s] for s in spk])))
        crops = {i: x[slice(*RX._crop_bounds(hs[i], len(x)))].copy() for i in ids}
        jobs[k] = (hs, enr, enr_E, crops)
    tse = WeSepTSE(device="cuda", max_enroll_s=OT.ENR_MAX)
    torch.cuda.reset_peak_memory_stats()
    outs = defaultdict(dict)
    for k, (hs, enr, enr_E, crops) in jobs.items():
        for i, c in crops.items():
            outs[("tse", k)][i] = RX._tse_long(tse, c, enr[hs[i].speaker]).astype(np.float32)
    peak_tse = torch.cuda.max_memory_allocated() / 1e9
    del tse
    torch.cuda.empty_cache()
    sep = MossFormer2SS16K(device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for k, (hs, enr, enr_E, crops) in jobs.items():
        for i, c in crops.items():
            st = sep.separate_array(c)
            cs = EMB([st[0], st[1]]) @ enr_E[hs[i].speaker]
            y = st[int(np.argmax(cs))]
            g = float(np.dot(y, c) / (np.dot(y, y) + 1e-9))
            outs[("sep", k)][i] = (y * g if g > 0 else y).astype(np.float32)
    peak_sep = torch.cuda.max_memory_allocated() / 1e9
    for (v, k), d in outs.items():
        o = AUDIO / v / k
        o.mkdir(parents=True, exist_ok=True)
        for i, y in d.items():
            sf.write(str(o / f"{i}.wav"), np.clip(y, -1, 1), RX.SR, subtype="PCM_16")
    meta = dict(step="extract", n={k: len(j[3]) for k, j in jobs.items()}, gpu_wait_s=round(waited, 1),
                wall_s=round(time.time() - t_start, 1), peak_gb_tse=round(peak_tse, 2), peak_gb_sep=round(peak_sep, 2))
    log_gpu(meta)
    print(json.dumps(meta))


def asr_items_new(sname, key):
    """sname in dom80 / S-raw / S-tse / S-sep; items for the new segments only (same crop definitions)."""
    hs = E.load(E.ANCHOR, key)
    sess, dev = split_recording(key)
    wav = str(WAV16_ROOT / sess / f"{dev}.wav")
    if sname == "dom80":
        return [{"id": f"{key}|{i}", "wav": wav, "start": hs[i].start, "end": hs[i].end} for i in new_ids(key, "D")]
    v = sname.split("-")[1]
    out = []
    for i in new_ids(key, "S"):
        if v == "raw":
            out.append({"id": f"{key}|{i}", "wav": wav, "start": max(0.0, hs[i].start - RX.CROP),
                        "end": hs[i].end + RX.CROP})
        else:
            import soundfile as sf
            p = AUDIO / v / key / f"{i}.wav"
            out.append({"id": f"{key}|{i}", "wav": str(p), "start": 0.0, "end": sf.info(str(p)).frames / RX.SR})
    return out


NB_DECODE = {"fireredasr2": "5:5", "qwen3asr": "b5n5"}


def cmd_asr(model, snames):
    for sname in snames:
        p = ASR / sname / f"{model}.json"
        items = [it for k in RECS for it in asr_items_new(sname, k)]
        pad = E.PAD if sname == "dom80" else 0.0
        sg = [pad] + [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
        if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sg:
            print(f"[r19] {sname} {model}: cached", flush=True)
            continue
        if not items:
            write_json(p, {"sig": sg, "items": {}, "meta": {}})
            continue
        cfg = CS.MODELS[model]
        tmp = ASR / "_io"
        tmp.mkdir(parents=True, exist_ok=True)
        inp, out = tmp / f"{sname}-{model}-in.json", tmp / f"{sname}-{model}-out.json"
        inp.write_text(json.dumps({"pad": pad, "items": items}), "utf-8")
        waited = CS.wait_gpu(NEED_FREE_GB)
        mb, ma = E.WORKER_BATCH[model]
        cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / R18.NB_WORKER[model]), "--in", str(inp), "--out", str(out),
               "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma),
               "--decodes", NB_DECODE[model]]
        print("[r19] " + " ".join(cmd), flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
        wall = time.time() - t0
        res = json.loads(out.read_text("utf-8"))
        meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"],
                    rev=cfg["rev"])
        write_json(p, {"sig": sg, "items": {x["id"]: x["decodes"] for x in res["items"]}, "meta": meta})
        log_gpu({"step": "asr", "set": sname, "model": model, "n": len(items), **meta})
        out.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "sets", "extract", "asr", "run", "report"])
    ap.add_argument("--model")
    ap.add_argument("--sets", nargs="*", default=["dom80", "S-raw", "S-tse", "S-sep"])
    a = ap.parse_args(argv)
    if a.cmd == "asr":
        cmd_asr(a.model, a.sets)
    else:
        {"dev": cmd_dev, "sets": cmd_sets, "extract": cmd_extract, "run": cmd_run, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
