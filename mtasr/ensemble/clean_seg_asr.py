"""Phase 2 R3-D: a stronger single-speaker ASR on MOSS's clean (non-overlapped, long) segments.

Segments are MOSS's (the adopted best `moss-reattr2__split_A-raw-cos-m0.05` has MOSS's segment times and
texts, only labels differ; index i of the best == index i of `moss_transcribe_diarize`). A segment is
"clean" when it does not overlap any other MOSS segment of the same recording; it is transcribed from the
16 kHz mixture with PAD s context by an ASR running in its own venv (standalone worker scripts under
clean_seg_workers/). Replacement keeps MOSS's speaker label and times.

    # GPU (waits until >= 18 GB free; polls every 60 s)
    .venv/bin/python -m mtasr.ensemble.clean_seg_asr run --model fireredasr2 qwen3asr [--keys ...] [--pad 0.2]
    # dev analysis (REFERENCE-AWARE): per-segment CER by length bin vs MOSS and the cached cascades
    .venv/bin/python -m mtasr.ensemble.clean_seg_asr feasibility --keys 20260909-1_D1 20260909-1_R1
    # systems on top of the adopted best (+ LOSO), and the cached-cascade by-product
    .venv/bin/python -m mtasr.ensemble.clean_seg_asr systems --model fireredasr2 qwen3asr
    .venv/bin/python -m mtasr.ensemble.clean_seg_asr byproduct

Only `feasibility` and the scoring/LOSO in `systems`/`byproduct` read references (via p2score / the
labelled dev-analysis helpers below). Selection is reference-free given the LOSO-chosen L.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data import PROJECT_ROOT, WAV16_ROOT
from ..textnorm import tokenize
from .common import char_similarity, md_table, spread_chars, write_json
from .schema import (HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, recordings,
                     split_recording, load_reference)

BEST = "moss-reattr2__split_A-raw-cos-m0.05"
MOSS = "moss_transcribe_diarize"
OUT = RESULTS_ROOT / "phase2" / "clean_seg_asr"
CACHE = OUT / "cache"
WORKERS = Path(__file__).parent / "clean_seg_workers"
MODELS = {
    "fireredasr2": dict(py=PROJECT_ROOT / "envs/fireredasr2/venv/bin/python", worker="fireredasr2_worker.py",
                        model_dir=PROJECT_ROOT / "envs/models/FireRedASR2-AED",
                        hf="FireRedTeam/FireRedASR2-AED", rev="2304afed56eacfee6256dee5937ed22ffa0b64ec"),
    "qwen3asr": dict(py=PROJECT_ROOT / "envs/qwen3asr/venv/bin/python", worker="qwen3asr_worker.py",
                     model_dir=PROJECT_ROOT / "envs/models/Qwen3-ASR-1.7B",
                     hf="Qwen/Qwen3-ASR-1.7B", rev="7278e1e70fe206f11671096ffdd38061171dd6e5"),
}
CASCADES = ["paraformer", "sensevoice", "whisper_large_v3"]
MIN_RUN = 1.0          # transcribe clean segments >= 1.0 s
L_GRID = [1.0, 2.0, 3.0, 5.0]
BINS = [(0.0, 1.0, "<1"), (1.0, 2.0, "1-2"), (2.0, 3.0, "2-3"), (3.0, 5.0, "3-5"), (5.0, 1e9, ">5")]
FREE_GB = 18.0


# ---------------------------------------------------------------------------- segments ----
def clean_flags(hyps):
    """True if the segment does not overlap any other segment of the recording (any speaker)."""
    order = sorted(range(len(hyps)), key=lambda i: hyps[i].start)
    flag = [True] * len(hyps)
    for p, i in enumerate(order):
        for j in order[p + 1:]:
            if hyps[j].start >= hyps[i].end:
                break
            if hyps[j].end > hyps[i].start:
                flag[i] = flag[j] = False
    return flag


def load_best(key):
    best = read_jsonl(HYPS_ROOT / BEST / f"{key}.jsonl")
    moss = read_jsonl(HYPS_ROOT / MOSS / f"{key}.jsonl")
    assert len(best) == len(moss) and all(abs(a.start - b.start) < 1e-6 and abs(a.end - b.end) < 1e-6
                                          and (a.text or "") == (b.text or "") for a, b in zip(best, moss)), key
    return best


def targets(key, min_len=MIN_RUN):
    hs = load_best(key)
    fl = clean_flags(hs)
    return [i for i, h in enumerate(hs) if fl[i] and h.dur >= min_len]


# ------------------------------------------------------------------------------ GPU run ----
def gpu_free_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split("\n")[0]
    tot, used = (float(x) for x in out.split(","))
    return (tot - used) / 1024


def wait_gpu(need=FREE_GB):
    t0 = time.time()
    while True:
        f = gpu_free_gb()
        if f >= need:
            return time.time() - t0
        print(f"[clean_seg_asr] GPU free {f:.1f} GB < {need}; waiting 60 s", flush=True)
        time.sleep(60)


def cache_path(model, key, pad):
    return CACHE / f"{model}-pad{pad:g}" / f"{key}.json"


def run_model(model, keys, pad):
    cfg = MODELS[model]
    todo, specs = [], []
    for key in keys:
        hs = load_best(key)
        idx = targets(key)
        sig = [[i, hs[i].start, hs[i].end] for i in idx]
        cp = cache_path(model, key, pad)
        if cp.exists() and json.loads(cp.read_text("utf-8")).get("sig") == sig:
            print(f"[clean_seg_asr] {model} {key}: cached", flush=True)
            continue
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        todo.append((key, idx, sig))
        specs += [{"id": f"{key}|{i}", "wav": wav, "start": hs[i].start, "end": hs[i].end} for i in idx]
    if not todo:
        return None
    tmp = CACHE / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{model}-in.json", tmp / f"{model}-out.json"
    inp.write_text(json.dumps({"pad": pad, "items": specs}, ensure_ascii=False), "utf-8")
    waited = wait_gpu()
    t0 = time.time()
    cmd = [str(cfg["py"]), "-I", str(WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"])]
    print("[clean_seg_asr] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    by = {it["id"]: it for it in res["items"]}
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    for key, idx, sig in todo:
        items = {str(i): {"text": by[f"{key}|{i}"]["text"], "confidence": by[f"{key}|{i}"]["confidence"]} for i in idx}
        write_json(cache_path(model, key, pad), {"sig": sig, "items": items, "meta": meta, "pad": pad})
    log = OUT / "gpu_runs.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"model": model, "keys": [k for k, _, _ in todo], "n_segs": len(specs), **meta}) + "\n")
    print(f"[clean_seg_asr] {model}: {len(specs)} segs, {meta}", flush=True)
    return meta


def cand_texts(model, key, pad):
    """{seg index: text} for the clean >= 1 s segments of the recording."""
    c = json.loads(cache_path(model, key, pad).read_text("utf-8"))
    return {int(i): v["text"] or "" for i, v in c["items"].items()}


def cascade_texts(name, key):
    return [h.text or "" for h in read_jsonl(HYPS_ROOT / f"moss-seg__{name}" / f"{key}.jsonl")]


# ----------------------------------------------------- dev analysis (REFERENCE-AWARE) ----
def ref_char_stream(key):
    """[(time, char, speaker)] of all reference utterances, chars spread uniformly over each utterance."""
    out = []
    for u in load_reference(key):
        out += [(t, c, u.speaker) for t, c in spread_chars(u.start, u.end, u.text)]
    out.sort(key=lambda x: x[0])
    return out


def semiglobal(hyp, ref):
    """Edit distance of hyp against the best-matching contiguous substring of ref (free ref prefix/suffix)."""
    n = len(ref)
    prev = [0] * (n + 1)                      # row 0: aligning empty hyp costs 0 anywhere
    for i in range(1, len(hyp) + 1):
        cur = [i] + [0] * n
        hc = hyp[i - 1]
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (hc != ref[j - 1]))
        prev = cur
    return min(prev)


def seg_targets(key, segs, ctx=1.0):
    """ORACLE/dev: per segment (start, end) -> dict(target chars in [start, end], window chars in
    [start-ctx, end+ctx], n_ref_speakers in span)."""
    import bisect
    st = ref_char_stream(key)
    ts = [x[0] for x in st]
    ref = load_reference(key)
    out = []
    for (a, b) in segs:
        lo, hi = bisect.bisect_left(ts, a), bisect.bisect_right(ts, b)
        wlo, whi = bisect.bisect_left(ts, a - ctx), bisect.bisect_right(ts, b + ctx)
        spk = {u.speaker for u in ref if u.end > a and u.start < b}
        out.append(dict(target=[x[1] for x in st[lo:hi]], window=[x[1] for x in st[wlo:whi]], n_spk=len(spk)))
    return out


def feasibility(keys, models, pad, out=OUT):
    """Per-segment CER (time-window target and semi-global window target) by length bin."""
    import pandas as pd
    from rapidfuzz.distance import Levenshtein
    rows = []
    for key in keys:
        hs = load_best(key)
        fl = clean_flags(hs)
        idx = [i for i, h in enumerate(hs) if fl[i]]       # all clean segments (incl. < 1 s for the table)
        tg = seg_targets(key, [(hs[i].start, hs[i].end) for i in idx])
        systems = {"moss": {i: hs[i].text or "" for i in idx}}
        for m in models:
            systems[m] = cand_texts(m, key, pad)
        for c in CASCADES:
            t = cascade_texts(c, key)
            systems[c] = {i: t[i] for i in idx}
        for i, t in zip(idx, tg):
            d = hs[i].dur
            row = dict(recording=key, device=split_recording(key)[1], seg=i, dur=d, n_ref_chars=len(t["target"]),
                       n_ref_spk=t["n_spk"], bin=next(lab for lo, hi, lab in BINS if lo <= d < hi))
            for s, tx in systems.items():
                if i not in tx:
                    continue
                h = tokenize(tx[i])
                row[f"{s}__err"] = Levenshtein.distance(h, t["target"])
                row[f"{s}__err_sg"] = semiglobal(h, t["window"])
                row[f"{s}__nchar"] = len(h)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "feasibility_segments.csv", index=False)
    sysn = ["moss"] + list(models) + CASCADES

    def agg(g, refclean=False):
        g = g[g.n_ref_spk <= 1] if refclean else g
        r = {"n_seg": len(g), "ref_chars": int(g.n_ref_chars.sum())}
        for s in sysn:
            if f"{s}__err" not in g or g[f"{s}__err"].isna().any() or not len(g):
                r[s] = np.nan
                r[f"{s}_sg"] = np.nan
                continue
            r[s] = 100 * g[f"{s}__err"].sum() / max(1, g.n_ref_chars.sum())
            r[f"{s}_sg"] = 100 * g[f"{s}__err_sg"].sum() / max(1, g.n_ref_chars.sum())
        return r
    tab = []
    for scope, sub in [("pooled", df)] + [(d, df[df.device == d]) for d in sorted(df.device.unique())]:
        for refclean in (False, True):
            for lo, hi, lab in BINS:
                g = sub[(sub.dur >= lo) & (sub.dur < hi)]
                tab.append(dict(scope=scope, ref_single_spk=refclean, bin=lab, **agg(g, refclean)))
            for L in L_GRID:
                g = sub[sub.dur >= L]
                tab.append(dict(scope=scope, ref_single_spk=refclean, bin=f">={L:g}", **agg(g, refclean)))
    t = pd.DataFrame(tab)
    return df, t


# ----------------------------------------------------------------- system construction ----
def replace_texts(best, new_texts, rule, prov):
    """new_texts: {i: text}; rule(i, h, text) -> bool. Returns (hyps, n_seg, n_chars_new, n_chars_old)."""
    out, n, cn, co = [], 0, 0, 0
    for i, h in enumerate(best):
        t = new_texts.get(i)
        if t is not None and rule(i, h, t):
            n += 1
            cn += len(tokenize(t))
            co += len(tokenize(h.text or ""))
            out.append(h.replace(text=t, provenance={**(h.provenance or {}), **prov, "replaced": True,
                                                     "orig_text": h.text}))
        else:
            out.append(h)
    return out, n, cn, co


def rover_chars(base, others, w_base):
    from .seg_fusion import rover
    return rover(base, others, w_base, [1.0] * len(others))


def loso_shared(grid):
    """grid: {param: {key: cpCER}} over all 6 recordings. Hold out a session (both devices); pick the param
    with the lowest mean over the 4 training recordings (ties -> grid order); shared across devices."""
    params = list(grid)
    sel = {}
    for s in SESSIONS:
        tr = [k for k in recordings() if split_recording(k)[0] != s]
        sel[s] = min(params, key=lambda p: (np.mean([grid[p][k] for k in tr]), params.index(p)))
    return sel


def score_full(system, key, hyps):
    from . import p2score as P
    return P.score(system, key, hyps)


def build_family(fam, variants, out_rows, counts, write=True):
    """variants: {param: {key: (hyps, n_seg, n_chars_new, n_chars_old)}} -> writes hyps, scores, LOSO composite."""
    from . import p2score as P
    grid = {}
    for p, per in variants.items():
        name = f"{fam}-{p}"
        grid[p] = {}
        for k, (hs, n, cn, co) in per.items():
            hs = [h.replace(system=name) for h in hs]
            if write:
                write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            m = score_full(name, k, hs)
            grid[p][k] = m["cpCER"]
            out_rows.append(_row(name, k, m, n, cn, co, "in-sample"))
    sel = loso_shared(grid)
    name = f"{fam}-loso"
    for k in recordings():
        s = split_recording(k)[0]
        p = sel[s]
        hs, n, cn, co = variants[p][k]
        hs = [h.replace(system=name, provenance={**(h.provenance or {}), "loso_selected": str(p)}) for h in hs]
        if write:
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
        m = score_full(name, k, hs)
        out_rows.append(_row(name, k, m, n, cn, co, f"LOSO (sel {p})"))
    counts[fam] = sel
    return grid, sel


def _row(name, k, m, n, cn, co, kind):
    s, d = split_recording(k)
    return dict(system=name, kind=kind, recording=k, session=s, device=d, cpCER=100 * m["cpCER"],
                S=100 * m["cpCER_sub_rate"], I=100 * m["cpCER_ins_rate"], D=100 * m["cpCER_del_rate"],
                CER=100 * m["CER"], CER_nonovl=100 * m["CER_nonovl"], CER_ovl=100 * m["CER_ovl"],
                n_replaced=n, chars_new=cn, chars_old=co)


def baseline_rows():
    rows = []
    for k in recordings():
        hs = load_best(k)
        rows.append(_row(BEST, k, score_full(BEST, k, hs), 0, 0, 0, "adopted best"))
    return rows


def candidate_variants(model, pad, keys):
    """L-only and agreement (char-sim(candidate, MOSS) >= 0.5) variants."""
    v_plain, v_agree = {}, {}
    for L in L_GRID:
        v_plain[f"L{L:g}"], v_agree[f"L{L:g}"] = {}, {}
        for k in keys:
            best = load_best(k)
            ct = cand_texts(model, k, pad)
            ok = set(targets(k, L))
            prov = {"clean_seg_asr": model, "L": L, "pad": pad}
            v_plain[f"L{L:g}"][k] = replace_texts(best, ct, lambda i, h, t: i in ok, prov)
            v_agree[f"L{L:g}"][k] = replace_texts(
                best, ct, lambda i, h, t: i in ok and char_similarity(tokenize(t), tokenize(h.text or "")) >= 0.5,
                {**prov, "agree_min_sim": 0.5})
    return v_plain, v_agree


def cascade_variants(keys):
    """By-product on cached cascades (pad 0.15, MOSS segments): restricted to clean segments >= L.
    rover3: char-ROVER {MOSS w, Paraformer, SenseVoice}; w=2 is a provable no-op (ties -> MOSS), so w=1.5
    (= replace a MOSS char where Paraformer and SenseVoice agree on another char). rover4 adds Whisper, w=2.
    agree: replace MOSS text by Paraformer's when sim(Paraformer, SenseVoice) >= 0.8 and both sim to MOSS < d."""
    fams = defaultdict(dict)
    for k in keys:
        best = load_best(k)
        cas = {c: cascade_texts(c, k) for c in CASCADES}
        fl = clean_flags(best)
        for L in L_GRID:
            ok = {i for i, h in enumerate(best) if fl[i] and h.dur >= L}
            pl = f"L{L:g}"
            r3 = {i: "".join(rover_chars(tokenize(best[i].text or ""), [tokenize(cas["paraformer"][i]),
                                                                          tokenize(cas["sensevoice"][i])], 1.5))
                  for i in ok}
            fams["moss-best-asr__cas-rover3w1.5"].setdefault(pl, {})[k] = replace_texts(
                best, r3, lambda i, h, t: (tokenize(t) != tokenize(h.text or "")), {"byproduct": "rover3", "L": L, "w": 1.5})
            r4 = {i: "".join(rover_chars(tokenize(best[i].text or ""), [tokenize(cas[c][i]) for c in CASCADES], 2.0))
                  for i in ok}
            fams["moss-best-asr__cas-rover4w2"].setdefault(pl, {})[k] = replace_texts(
                best, r4, lambda i, h, t: (tokenize(t) != tokenize(h.text or "")), {"byproduct": "rover4", "L": L, "w": 2.0})
            for d in (0.6, 0.8):
                def rule(i, h, t, d=d):
                    p, s, m = tokenize(cas["paraformer"][i]), tokenize(cas["sensevoice"][i]), tokenize(h.text or "")
                    return (bool(p) and bool(s) and char_similarity(p, s) >= 0.8
                            and char_similarity(p, m) < d and char_similarity(s, m) < d)
                fams["moss-best-asr__cas-agree"].setdefault(f"{pl}-d{d:g}", {})[k] = replace_texts(
                    best, {i: cas["paraformer"][i] for i in ok}, rule,
                    {"byproduct": "agree_pf_sv", "L": L, "agree": 0.8, "disagree": d})
    return fams


def summarise(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["kind0"] = df.kind.str.split(" \\(").str[0]
    means = []
    for (sysn, kind, dev), g in df.groupby(["system", "kind0", "device"], sort=False):
        m = {c: g[c].mean() for c in ["cpCER", "S", "I", "D", "CER", "CER_nonovl", "CER_ovl"]}
        m.update({c: int(g[c].sum()) for c in ["n_replaced", "chars_new", "chars_old"]})
        means.append(dict(system=sysn, kind=kind, device=dev, **m))
    return df, pd.DataFrame(means)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", nargs="+", default=list(MODELS))
    r.add_argument("--keys", nargs="*", default=None)
    r.add_argument("--pad", type=float, default=0.2)
    f = sub.add_parser("feasibility")
    f.add_argument("--keys", nargs="*", default=["20260909-1_D1", "20260909-1_R1"])
    f.add_argument("--model", nargs="+", default=list(MODELS))
    f.add_argument("--pad", type=float, default=0.2)
    s = sub.add_parser("systems")
    s.add_argument("--model", nargs="+", default=list(MODELS))
    s.add_argument("--pad", type=float, default=0.2)
    b = sub.add_parser("byproduct")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        for m in a.model:
            run_model(m, a.keys or recordings(), a.pad)
    elif a.cmd == "feasibility":
        df, t = feasibility(a.keys, a.model, a.pad)
        t.to_csv(OUT / f"cer_by_length{'' if a.pad == 0.2 else f'_pad{a.pad:g}'}.csv", index=False)
        print(md_table(t[(t.scope == "pooled")], 1))
    elif a.cmd in ("systems", "byproduct"):
        rows, sels = baseline_rows(), {}
        if a.cmd == "systems":
            for m in a.model:
                vp, va = candidate_variants(m, a.pad, recordings())
                build_family(f"moss-best-asr__{m}", vp, rows, sels)
                build_family(f"moss-best-asr__{m}-agree", va, rows, sels)
        else:
            for fam, v in cascade_variants(recordings()).items():
                build_family(fam, v, rows, sels)
        df, means = summarise(rows)
        tag = "systems" if a.cmd == "systems" else "byproduct"
        df.to_csv(OUT / f"{tag}_per_recording.csv", index=False)
        means.to_csv(OUT / f"{tag}_means.csv", index=False)
        write_json(OUT / f"{tag}_loso_selection.json", {k: {s: str(p) for s, p in v.items()} for k, v in sels.items()})
        print(md_table(means, 2))


if __name__ == "__main__":
    main()


# ------------------------------------------------- extra dev diagnostics (REFERENCE-AWARE) ----
FILLERS = set("儿哈嗯啊呃哦呀吧嘛呢诶唉欸噢喔哎")


def diagnostics(models, pad, keys=("20260909-1_D1", "20260909-1_R1"), min_len=2.0):
    """On the feasibility session's clean segments >= min_len: (1) S/I/D split; (2) CER with filler/儿/哈
    characters dropped from both sides (convention-insensitive view; NOT a post-edit); (3) per-segment
    ORACLE best-of; (4) subsets where the two candidates agree with each other (sim >= 0.8) but not with
    MOSS (sim < 0.6): who is right; (5) cpCER of the adopted best with replacement on this session."""
    import pandas as pd
    from rapidfuzz.distance import Levenshtein
    from . import p2score as P
    rows, cp = [], []
    for key in keys:
        hs = load_best(key)
        idx = targets(key, min_len)
        tg = seg_targets(key, [(hs[i].start, hs[i].end) for i in idx])
        texts = {"moss": {i: hs[i].text or "" for i in idx}}
        for m in models:
            texts[m] = cand_texts(m, key, pad)
        for c in CASCADES:
            t = cascade_texts(c, key)
            texts[c] = {i: t[i] for i in idx}
        for i, t in zip(idx, tg):
            r = dict(recording=key, seg=i, n=len(t["target"]))
            ref_nf = [c for c in t["target"] if c not in FILLERS]
            r["n_nf"] = len(ref_nf)
            for s, tx in texts.items():
                h = tokenize(tx[i])
                ops = Levenshtein.editops(t["target"], h)
                r[f"{s}_S"] = sum(o[0] == "replace" for o in ops)
                r[f"{s}_D"] = sum(o[0] == "delete" for o in ops)
                r[f"{s}_I"] = sum(o[0] == "insert" for o in ops)
                r[f"{s}_E"] = r[f"{s}_S"] + r[f"{s}_D"] + r[f"{s}_I"]
                r[f"{s}_Enf"] = Levenshtein.distance(ref_nf, [c for c in h if c not in FILLERS])
            sim = lambda a, b: char_similarity(tokenize(texts[a][i]), tokenize(texts[b][i]))
            if len(models) >= 2:
                r["cand_agree"] = sim(models[0], models[1]) >= 0.8 and all(sim(m, "moss") < 0.6 for m in models[:2])
            rows.append(r)
        for m in models:
            ct = cand_texts(m, key, pad)
            ok = set(idx)
            new, n, _, _ = replace_texts(hs, ct, lambda i, h, t: i in ok, {})
            cp.append(dict(recording=key, model=m, L=min_len, n_replaced=n,
                           best=100 * P.score(BEST, key, hs, fast=True)["cpCER"],
                           replaced=100 * P.score("diag", key, new, fast=True)["cpCER"]))
    df = pd.DataFrame(rows)
    sysn = ["moss"] + list(models) + CASCADES
    tab = []
    for s in sysn:
        n, nnf = df.n.sum(), df.n_nf.sum()
        tab.append(dict(system=s, CER=100 * df[f"{s}_E"].sum() / n, S=100 * df[f"{s}_S"].sum() / n,
                        D=100 * df[f"{s}_D"].sum() / n, I=100 * df[f"{s}_I"].sum() / n,
                        CER_no_fillers=100 * df[f"{s}_Enf"].sum() / nnf))
    ob = df[[f"{s}_E" for s in ["moss"] + list(models)]].min(axis=1).sum() / df.n.sum() * 100
    tab.append(dict(system="ORACLE best-of {moss}+candidates", CER=ob))
    for m in models:
        tab.append(dict(system=f"ORACLE best-of {{moss,{m}}}",
                        CER=df[["moss_E", f"{m}_E"]].min(axis=1).sum() / df.n.sum() * 100))
    agree = None
    if "cand_agree" in df:
        g = df[df.cand_agree]
        agree = dict(n_seg=len(g), ref_chars=int(g.n.sum()),
                     **{f"CER_{s}": (100 * g[f"{s}_E"].sum() / max(1, g.n.sum())) for s in ["moss"] + list(models)})
    return df, pd.DataFrame(tab), agree, pd.DataFrame(cp)
