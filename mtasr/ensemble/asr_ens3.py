"""Phase 2 R8-A: FireRedASR2-LLM as a stronger voter in the adopted clean + ovl80 char-ROVER.
Pre-registration: results/phase2/asr_ens3/PREREG.md.  Also hosts the shared crop-ASR runner / voting / reporting
helpers used by aux_frontend.py (R8-B).

Library reuse (behaviour unchanged): asr_ens (anchor, caches, vote/align, evaluate_family, ORACLE), asr_ens2 (segment
sets, dominance, fuse, cand), clean_seg_asr (workers registry, GPU wait, reference windows), clean_seg_workers/*.
Decision code is reference-free and per recording; references are read only by the scorer and the ORACLE / dev rows.

    .venv/bin/python -m mtasr.ensemble.asr_ens3 gpu --model fireredasr2llm --set clean ovl80
    .venv/bin/python -m mtasr.ensemble.asr_ens3 segcer
    .venv/bin/python -m mtasr.ensemble.asr_ens3 r8a
    .venv/bin/python -m mtasr.ensemble.asr_ens3 report        # writes results.md / results.csv (incl. R8-B)
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, split_recording, write_jsonl
from . import asr_ens as E
from . import asr_ens2 as A
from . import clean_seg_asr as CS

ANCHOR = E.ANCHOR
ADOPTED = "moss-asrens2__ovldom__B-dom80"
OUT = RESULTS_ROOT / "phase2" / "asr_ens3"
BCACHE = E.BCACHE
PAD = E.PAD
PREFIX = "moss-asrens3"
RECS = E.RECS
THR = (31.81, 31.99)
VIEW_ROOT = PROJECT_ROOT / "data" / "frontend"

MODELS = {
    **A.OLD_MODELS,
    "fireredasr2llm": dict(py=PROJECT_ROOT / "envs/fireredasr2/venv/bin/python", worker="fireredasr2llm_worker.py",
                           model_dir=PROJECT_ROOT / "envs/models/FireRedASR2-LLM", hf="FireRedTeam/FireRedASR2-LLM",
                           rev="2c5e0f415b9afb8f67cb8b00ea4c54959f70e824", batch=(1, 60), need=22.0),
}
VOTER_MODEL = {"FR": "fireredasr2", "QW": "qwen3asr", "FL": "fireredasr2llm"}


# ===================================================================== crops / caches ====
def wav_of(key, view=None):
    sess, dev = split_recording(key)
    return str((VIEW_ROOT / view if view else WAV16_ROOT) / sess / f"{dev}.wav")


def cdir(model, sset, view=None):
    """sset: 'clean' | 'ovl80' | any other tag (e.g. 'ovl80x-nemotron3_wpe10'); view: None = raw audio."""
    return BCACHE / (f"{model}-pad{PAD:g}" + ("" if sset == "clean" else f"-{sset}") + (f"-{view}" if view else ""))


def default_idx(key, sset):
    return A.targets(key, sset)


def sig_of(key, idx):
    hs = E.load(ANCHOR, key)
    return [[i, hs[i].start, hs[i].end] for i in idx]


def is_cached(model, key, sset, view, idx):
    p = cdir(model, sset, view) / f"{key}.json"
    return p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig_of(key, idx)


def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_worker(model, key, sset="clean", view=None, idx=None, limit=0):
    """One recording per process, worker in its own venv; cache format identical to asr_ens2.run_worker."""
    idx = default_idx(key, sset) if idx is None else list(idx)
    if not limit and is_cached(model, key, sset, view, idx):
        print(f"[asr_ens3] {model} {key} {sset} {view}: cached", flush=True)
        return
    if not idx:
        write_json(cdir(model, sset, view) / f"{key}.json", {"sig": [], "items": {}, "meta": {}, "pad": PAD})
        return
    cfg = MODELS[model]
    hs = E.load(ANCHOR, key)
    wav = wav_of(key, view)
    tmp = BCACHE / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    tag = f"{model}-{sset}-{view or 'raw'}-{key}" + (f"-lim{limit}" if limit else "")
    inp, out = tmp / f"{tag}-in.json", tmp / f"{tag}-out.json"
    inp.write_text(json.dumps({"pad": PAD, "items": [{"id": str(i), "wav": wav, "start": hs[i].start,
                                                      "end": hs[i].end} for i in idx]}), "utf-8")
    waited = CS.wait_gpu(cfg["need"])
    mb, ma = cfg["batch"]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    if limit:
        cmd += ["--limit", str(limit)]
    print("[asr_ens3] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"],
                view=view)
    log_gpu({"model": model, "key": key, "set": sset, "view": view, "n_segs": len(res["items"]), "limit": limit, **meta})
    if limit:
        return
    items = {it["id"]: {"text": it["text"], "confidence": it["confidence"]} for it in res["items"]}
    write_json(cdir(model, sset, view) / f"{key}.json", {"sig": sig_of(key, idx), "items": items, "meta": meta, "pad": PAD})


def cand(model, key, sset="clean", view=None, idx=None):
    idx = default_idx(key, sset) if idx is None else list(idx)
    c = json.loads((cdir(model, sset, view) / f"{key}.json").read_text("utf-8"))
    assert c["sig"] == sig_of(key, idx), (model, key, sset, view)
    return {int(i): v["text"] or "" for i, v in c["items"].items()}


def cand_items(model, key, sset="clean", view=None):
    c = json.loads((cdir(model, sset, view) / f"{key}.json").read_text("utf-8"))
    return {int(i): v for i, v in c["items"].items()}


def set_texts(voters, key, view=None):
    """Voter texts on the adopted clean + ovl80 set: {voter: {i: text}}."""
    return {v: {**cand(VOTER_MODEL[v], key, "clean", view), **cand(VOTER_MODEL[v], key, "ovl80", view)} for v in voters}


def set_idx(key):
    return A.targets(key, "clean") + A.targets(key, "ovl80")


# ===================================================================== variants ====
def relabel(anc, labels):
    return [h.replace(speaker=l) for h, l in zip(anc, labels)]


def build(key, texts, idx, spec, system, labels=None, **prov):
    """spec = (w_anchor, weights, k_min); labels None = the label anchor's labels."""
    wa, w, km = spec
    anc = list(E.load(ANCHOR, key))
    if labels is not None:
        anc = relabel(anc, labels)
    new = A.fuse(key, idx, texts, wa, w, km)
    return E.with_texts(anc, new, system, w_anchor=wa, weights=w, k_min=km, **prov)


ADOPTED_SPEC = (1.5, {"FR": 1.0, "QW": 1.0}, 1)


def check_adopted():
    """The adopted system rebuilt from the caches must match hyps/moss-asrens2__ovldom__B-dom80 exactly."""
    out = {}
    for k in RECS:
        hs = build(k, set_texts(["FR", "QW"], k), set_idx(k), ADOPTED_SPEC, "x")
        ad = E.load(ADOPTED, k)
        out[k] = sum(a.text != b.text or a.speaker != b.speaker for a, b in zip(ad, hs)) + abs(len(ad) - len(hs))
    return out


def r8a_specs():
    return {
        "f1": {"F1-fl+qw": (1.5, {"FL": 1.0, "QW": 1.0}, 1)},
        "f2": {"F2-2of3": (1.5, dict.fromkeys(["FR", "FL", "QW"], 1.0), 2),
               "F2-3of3": (2.5, dict.fromkeys(["FR", "FL", "QW"], 1.0), 3)},
        "f3": {"F3-fl+fr": (1.5, {"FL": 1.0, "FR": 1.0}, 1)},
    }


def adopted_scores():
    sc = E.score_many([(ADOPTED, k, list(E.load(ADOPTED, k))) for k in RECS])
    return {k: (100 * sc[(ADOPTED, k)][0], 100 * sc[(ADOPTED, k)][1]) for k in RECS}


def run_family(fam, variants):
    rows, grid, sel = E.evaluate_family(fam, variants)
    ora = []
    for c, per in variants.items():
        for k in RECS:
            ora.append(dict(cfg=c, recording=k, vs="anchor", **E.oracle_changes(k, list(E.load(ANCHOR, k)), per[k])))
            ora.append(dict(cfg=c, recording=k, vs="adopted", **E.oracle_changes(k, list(E.load(ADOPTED, k)), per[k])))
    return {"rows": rows, "grid": grid, "sel": sel, "oracle": ora}


def r8a():
    chk = check_adopted()
    print("adopted reproduction mismatches:", chk, flush=True)
    assert all(v == 0 for v in chk.values()), chk
    res = {"adopted_check": chk}
    for f, specs in r8a_specs().items():
        fam = f"{PREFIX}__{f}"
        variants = defaultdict(dict)
        for k in RECS:
            tx = set_texts(["FR", "QW", "FL"], k)
            idx = set_idx(k)
            for c, sp in specs.items():
                variants[c][k] = build(k, tx, idx, sp, f"{fam}__{c}", r8a=c)
        res[fam] = run_family(fam, dict(variants))
        res[fam]["specs"] = {c: list(v) for c, v in specs.items()}
        print(fam, res[fam]["sel"], flush=True)
    write_json(OUT / "r8a.json", res)


# ===================================================================== dev: per-model CER ====
def seg_errors(models=("MOSS", "FR", "QW", "FL"), view=None):
    """ORACLE/dev: per segment of the clean + ovl80 set, edit distance of each system to the reference chars in the
    segment's time span (asr_ens2.seg_errors definition)."""
    out = []
    for k in RECS:
        anc = E.load(ANCHOR, k)
        for sset in ("clean", "ovl80"):
            idx = A.targets(k, sset)
            tg = CS.seg_targets(k, [(anc[i].start, anc[i].end) for i in idx])
            sysx = {"MOSS": {i: anc[i].text or "" for i in idx}}
            for v in models:
                if v != "MOSS":
                    sysx[v] = cand(VOTER_MODEL[v], k, sset, view)
            for i, t in zip(idx, tg):
                row = dict(recording=k, session=split_recording(k)[0], device=split_recording(k)[1], set=sset, i=i,
                           dur=anc[i].dur, n_ref=len(t["target"]))
                for v, tx in sysx.items():
                    row[v] = Levenshtein.distance(E.toks(tx[i]), t["target"])
                out.append(row)
    return out


def cer_table(rows, vs):
    import pandas as pd
    df = pd.DataFrame(rows)
    t = []
    groups = []
    for st in ("clean", "ovl80", "both"):
        d0 = df if st == "both" else df[df.set == st]
        groups += [(st, f"{s} {d}", d0[(d0.session == s) & (d0.device == d)]) for s in SESSIONS for d in ("D1", "R1")]
        groups += [(st, f"{s} pooled", d0[d0.session == s]) for s in SESSIONS]
        groups += [(st, f"all {d}", d0[d0.device == d]) for d in ("D1", "R1")] + [(st, "all pooled", d0)]
    for st, grp, g in groups:
        d = dict(set=st, group=grp, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
        for v in vs:
            d[v] = 100 * g[v].sum() / max(1, g.n_ref.sum())
        t.append(d)
    return t


def loop_stats():
    """FL length-guard hits (worker) and the reference-free R7-A loop flag (chars > 2 x MOSS + 10)."""
    rows = []
    for k in RECS:
        anc = E.load(ANCHOR, k)
        for sset in ("clean", "ovl80"):
            it = cand_items("fireredasr2llm", k, sset)
            hit = sum(1 for v in it.values() if (v.get("confidence") or {}).get("hit_cap"))
            flag = sum(1 for i, v in it.items() if len(E.toks(v["text"])) > 2 * len(E.toks(anc[i].text)) + 10)
            empty = sum(1 for v in it.values() if not E.toks(v["text"]))
            rows.append(dict(recording=k, set=sset, n_seg=len(it), hit_cap=hit, long_flag=flag, empty=empty))
    return rows


def segcer():
    rows = seg_errors()
    t = cer_table(rows, ["MOSS", "FR", "QW", "FL"])
    write_json(OUT / "segcer.json", {"table": t, "loops": loop_stats()})
    import pandas as pd
    print(md_table(pd.DataFrame(t)))
    print(md_table(pd.DataFrame(loop_stats())))


# ===================================================================== report helpers ====
def verdict(loso_rows, base):
    d1, r1 = E._mean(loso_rows, "D1"), E._mean(loso_rows, "R1")
    worst = max(r["cpCER"] - base[r["recording"]][0] for r in loso_rows)
    ok = d1 <= THR[0] + 1e-9 and r1 <= THR[1] + 1e-9 and worst <= 0.3 + 1e-9
    return ok, d1, r1, worst


def _acc(o):
    ch = int(o.o_changed.sum())
    return (ch - int(o.o_net.sum())) / (2 * ch) if ch else float("nan")


def family_tables(fam, data, base, lines, csv_rows, title):
    import pandas as pd
    rows = data["rows"]
    ins = [r for r in rows if r["kind"] == "in-sample"]
    loso = [r for r in rows if r["kind"] == "LOSO"]
    orc = pd.DataFrame(data.get("oracle", []))
    t = []
    for c in dict.fromkeys(r["cfg"] for r in ins):
        rr = [r for r in ins if r["cfg"] == c]
        d = dict(cfg=c, D1=E._mean(rr, "D1"), R1=E._mean(rr, "R1"), CER_D1=E._mean(rr, "D1", "CER"),
                 CER_R1=E._mean(rr, "R1", "CER"))
        for r in rr:
            d[r["recording"].replace("2026", "")] = r["cpCER"]
        d["worst_vs_adopted"] = max(r["cpCER"] - base[r["recording"]][0] for r in rr)
        d["seg_changed"] = sum(r["n_seg_changed"] for r in rr)
        d["chars_changed"] = sum(r["chars_changed"] for r in rr)
        if len(orc):
            for vs, tag in (("anchor", "O"), ("adopted", "Oad")):
                o = orc[(orc.cfg == c) & (orc.vs == vs)]
                d[f"{tag}_impr/worse"] = f"{int(o.o_improved.sum())}/{int(o.o_worse.sum())}"
                d[f"{tag}_net_err"] = int(o.o_net.sum())
                d[f"{tag}_acc"] = _acc(o)
        t.append(d)
    lines += [f"#### {title}: in-sample (cpCER %, per recording; seg/chars changed vs the label anchor's MOSS text; "
              "O_* = ORACLE vs the label anchor, Oad_* = ORACLE vs the adopted best; acc = share of changed chars that "
              "are right)", "", md_table(pd.DataFrame(t)), ""]
    if "specs" in data:
        lines += ["Config specs (MOSS weight, voter weights, k_min): " + "; ".join(
            f"`{c}` = {v[0]:g}, {{{', '.join(f'{a}: {b:g}' for a, b in v[1].items())}}}, {v[2]}"
            for c, v in data["specs"].items()), ""]
    ok, d1, r1, worst = verdict(loso, base)
    raw_only = bool(data["sel"]) and all(c == "raw" for c in data["sel"].values())
    ok = ok and not raw_only
    label = "NO CHANGE (LOSO keeps the raw baseline in every fold)" if raw_only else ("ADOPT" if ok else "NOT ADOPTED")
    lt = [dict(recording=r["recording"], selected=r["cfg"], cpCER=r["cpCER"], adopted=base[r["recording"]][0],
               delta=r["cpCER"] - base[r["recording"]][0], CER=r["CER"], adopted_CER=base[r["recording"]][1],
               seg_changed=r["n_seg_changed"], chars_changed=r["chars_changed"]) for r in loso]
    lines += [f"#### {title}: LOSO composite (`hyps/{fam}__loso`; folds select {data['sel']})", "",
              md_table(pd.DataFrame(lt)), "",
              f"LOSO mean: **D1 {d1:.2f} / R1 {r1:.2f}** (adopted {THR[0]} / {THR[1]}); worst recording vs adopted "
              f"{worst:+.2f} pp → **{label}**.", ""]
    for r in rows:
        csv_rows.append(dict(r, family=fam))
    return ok, d1, r1, worst, label


def gpu_summary():
    p = OUT / "gpu_runs.jsonl"
    if not p.exists():
        return []
    g = [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]
    agg = defaultdict(lambda: dict(runs=0, segs=0, audio_s=0.0, wall_s=0.0, proc_s=0.0, peak=0.0, cap=0))
    for x in g:
        a = agg[(x["model"], x["set"], x.get("view") or "raw", "smoke" if x.get("limit") else "full")]
        a["runs"] += 1; a["segs"] += x["n_segs"]; a["audio_s"] += x.get("audio_s", 0); a["wall_s"] += x.get("wall_s", 0)
        a["proc_s"] += x.get("process_wall_s", 0); a["peak"] = max(a["peak"], x.get("peak_mem_gb", 0))
        a["cap"] += x.get("n_hit_cap", 0) or 0
    return [dict(model=m, set=s, view=v, kind=kd, runs=a["runs"], segs=a["segs"], audio_min=a["audio_s"] / 60,
                 decode_min=a["wall_s"] / 60, process_min=a["proc_s"] / 60, RTF=a["wall_s"] / max(1, a["audio_s"]),
                 peak_alloc_gb=a["peak"], hit_len_cap=a["cap"]) for (m, s, v, kd), a in agg.items()]


def report():
    import pandas as pd
    from . import aux_frontend as AF
    base = adopted_scores()
    lines = ["# R8 — FireRedASR2-LLM as a stronger voter (R8-A) and front-ends for the auxiliary components (R8-B)", ""]
    interp = OUT / "interpretation.md"
    lines += [interp.read_text("utf-8") if interp.exists() else "", ""]
    lines += ["## Adopted best (comparison point, `hyps/moss-asrens2__ovldom__B-dom80`)", "", md_table(pd.DataFrame(
        [dict(recording=k, cpCER=base[k][0], CER=base[k][1]) for k in RECS])), ""]
    lines += ["## Install facts and GPU", "", (OUT / "install.md").read_text("utf-8") if (OUT / "install.md").exists() else "",
              "", md_table(pd.DataFrame(gpu_summary())), ""]
    sc = json.loads((OUT / "segcer.json").read_text("utf-8"))
    lines += ["## R8-A: speaker-agnostic CER on the adopted segment set (ORACLE/dev; reference chars in the segment's "
              "time span; MOSS = anchor beam2 text; FR = FireRedASR2-AED, QW = Qwen3-ASR-1.7B, FL = FireRedASR2-LLM)", "",
              md_table(pd.DataFrame(sc["table"])), "",
              "FireRedASR2-LLM length guard / loop check per recording (hit_cap = generation reached the package's "
              "max_new_tokens = adapter frames; long_flag = > 2 × MOSS chars + 10; empty = no output):", "",
              md_table(pd.DataFrame(sc["loops"])), ""]
    csv_rows, verdicts = [], {}
    a = json.loads((OUT / "r8a.json").read_text("utf-8"))
    lines += ["## R8-A families (segment set = clean + ovl80 for every config)", "",
              f"Adopted system rebuilt from the caches before voting: mismatching segments per recording {a['adopted_check']}.", ""]
    for f, title in (("f1", "F1 rover3w1.5 {FL, QW}"), ("f2", "F2 k-of-3 {FR, FL, QW} against MOSS"),
                     ("f3", "F3 rover3w1.5 {FL, FR}")):
        fam = f"{PREFIX}__{f}"
        verdicts["R8-A " + title] = family_tables(fam, a[fam], base, lines, csv_rows, "R8-A " + title)
    lines += AF.report_lines(base, csv_rows, verdicts)
    lines += ["## Verdicts (rule: family LOSO ≤ 31.81 / 31.99 and no recording worse than the adopted best by > 0.3 pp)", "",
              md_table(pd.DataFrame([dict(experiment=k, LOSO_D1=v[1], LOSO_R1=v[2], worst_rec_delta=v[3],
                                          verdict=v[4]) for k, v in verdicts.items()])), ""]
    sc_off = OUT / "scored" / "summary.md"
    if sc_off.exists():
        lines += ["## Official scorer re-check (`scripts/score_systems.py`)", "", sc_off.read_text("utf-8"), ""]
    pre = (OUT / "PREREG.md").read_text("utf-8")
    lines += ["## Pre-registration (verbatim, written before scoring)", "", pre.split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "verdicts.json", {k: [bool(v[0]), float(v[1]), float(v[2]), float(v[3])] for k, v in verdicts.items()})
    print(md_table(pd.DataFrame([dict(experiment=k, LOSO_D1=v[1], LOSO_R1=v[2], worst=v[3], ok=v[0])
                                 for k, v in verdicts.items()])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu", "segcer", "r8a", "report", "check"])
    ap.add_argument("--model", nargs="+", default=[])
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--set", nargs="+", default=["clean"])
    ap.add_argument("--view", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gpu":
        for m in a.model:
            for s in a.set:
                for k in a.keys or RECS:
                    run_worker(m, k, s, a.view, limit=a.limit)
    elif a.cmd == "check":
        print(check_adopted())
    else:
        globals()[a.cmd]()


if __name__ == "__main__":
    main()
