"""Phase 2 R20-C: text-LLM tie-breaker on the adopted confusion-network fusion (selection only, no generation).
Pre-registration: results/phase2/r20c/PREREG.md.

Library reuse (nothing modified): r18 (seg_voters / nbest_list / votes_of / vv / cls_ids / class_out / texts_for /
W_ANCHOR / ONEBEST), r17 (hyps_from_texts), asr_ens (load / toks / ANCHOR), clean_seg_asr (loso_shared),
pipeline_fusion (score_many / oracle_own), ovl_retx (apply_edits not needed).  References only in `dev_*` and scorer.

    .venv/bin/python -m mtasr.ensemble.r20c prep      # positions, zones, LLM requests (reference-free)
    .venv/bin/python -m mtasr.ensemble.r20c llm       # GPU: score requests with Qwen3-8B-Base (waits for >= 18 GB)
    .venv/bin/python -m mtasr.ensemble.r20c run       # decisions, systems, scoring, LOSO, dev
    .venv/bin/python -m mtasr.ensemble.r20c report
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import random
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
from . import r18 as R18

OUT = RESULTS_ROOT / "phase2" / "r20c"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
toks = E.toks
PREFIX = "moss-r20c"
ADOPTED = "moss-r18__compose-insample"
ADO_CFG = "CN-n5"
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
CLASSES = ("CD", "S")
CONFIGS = {"T05": (0.5, False), "T10": (1.0, False), "TV05": (0.5, True), "TV10": (1.0, True)}
VETO_NATS = 2.0
HEADER = "以下是中文口语对话中同一位说话人的连续发言转写（无标点）。\n"
LLM_PY = PROJECT_ROOT / "envs" / "textllm" / "venv" / "bin" / "python"
LLM_DIR = PROJECT_ROOT / "envs" / "models" / "Qwen3-8B-Base"
WORKER = CS.WORKERS / "textllm_score_worker.py"
NEED_FREE_GB = 18.0


# ============================================================================ tallies ====
def seg_hyps(key, cls, i):
    """The adopted CN-n5 votes (as r18.seg_fuse) and, for S, the 1-best votes of the 7 voters."""
    base = toks(E.load(E.ANCHOR, key)[i].text)
    kind, n, gamma = R18.CONFIGS[ADO_CFG]
    hyps, ob = [], []
    for name, model, recs, old in R18.seg_voters(key, cls, i):
        for c, cf, cb, p in R18.nbest_list(model, recs, n):
            hyps.append(R18.votes_of(base, c, cf, cb, p, 0))
        c = toks(old)
        ob.append(R18.votes_of(base, c, [1.0] * len(c), 1.0, 1.0, 0))
    if cls == "S":
        v = R18.vv(key).get(i)
        if v is not None:
            v = list(v)
            vt = R18.votes_of(base, v, [1.0] * len(v), 1.0, 1.0, 0)
            hyps.append(vt)
            ob.append(vt)
    return base, hyps, ob


def tally(base, hyps, ob, w_anchor):
    """Positions in output order (gap g, slot g, ...): dict(kind, g, m, tw, ado, ob_opt, ob_n)."""
    def pick(tw, av):
        best = max(tw.values())
        win = [o for o, v in tw.items() if abs(v - best) < 1e-9]
        return av if av in win else sorted(win)[0]
    pos = []
    for g in range(len(base) + 1):
        for kind in ("gap", "slot"):
            if kind == "slot" and g == len(base):
                continue
            if kind == "gap" and not hyps:
                continue
            m = "" if kind == "gap" else base[g]
            tw = defaultdict(float)
            tw[m] += w_anchor
            for sl, gp in hyps:
                o, w = (gp if kind == "gap" else sl)[g]
                tw[o] += w
            cnt = defaultdict(int)
            for sl, gp in ob:
                o = (gp if kind == "gap" else sl)[g][0]
                if o != m:
                    cnt[o] += 1
            obo = max(sorted(cnt), key=lambda o: cnt[o]) if cnt else None
            pos.append(dict(kind=kind, g=g, m=m, tw=dict(tw), ado=pick(tw, m), ob_opt=obo,
                            ob_n=cnt[obo] if obo is not None else 0))
    return pos


@functools.lru_cache(maxsize=None)
def seg_positions(key, cls, i):
    base, hyps, ob = seg_hyps(key, cls, i)
    pos = tally(base, hyps, ob, R18.W_ANCHOR[cls])
    return base, pos


def text_with(pos, j, o):
    return "".join(o if t == j else p["ado"] for t, p in enumerate(pos))


def zone(p, cls, delta):
    """Candidate options (MOSS first) if the position is in the tie zone, else None (PREREG)."""
    m, tw = p["m"], p["tw"]
    alts = sorted((o for o in tw if o != m and tw[o] > 0), key=lambda o: (-tw[o], o))
    cands = None
    if alts and abs(tw[m] - tw[alts[0]]) < delta - 1e-12:
        cands = [m, alts[0]]
        if len(alts) > 1 and tw[alts[1]] > tw[m] - delta + 1e-12:
            cands.append(alts[1])
    if cls == "S" and p["ob_n"] in (3, 4):
        c = [m] + ([alts[0]] if alts else []) + [p["ob_opt"]]
        cands = list(dict.fromkeys((cands or []) + c))[:3]
    return cands


# ============================================================================ context / requests ====
@functools.lru_cache(maxsize=None)
def ado_texts(key):
    return R18.texts_for(key, ADO_CFG, ADO_CFG)


@functools.lru_cache(maxsize=None)
def prompt_for(key, i):
    anc = E.load(E.ANCHOR, key)
    t = ado_texts(key)
    order = sorted(range(len(anc)), key=lambda j: (anc[j].start, j))
    prev = []
    for j in order[:order.index(i)][::-1]:
        if anc[j].speaker == anc[i].speaker and t[j]:
            prev.append(t[j])
            if len(prev) == 2:
                break
    return HEADER + "".join(x + "\n" for x in prev[::-1])


def rid(prompt, cont):
    return hashlib.sha1((prompt + "\x00" + cont).encode("utf-8")).hexdigest()


def all_decisions():
    """Every position that any config may score: list of dict(key, cls, i, j, cands, zone05, zone10, veto)."""
    out = []
    for k in RECS:
        for cls in CLASSES:
            for i in R18.cls_ids(k)[0][cls]:
                base, pos = seg_positions(k, cls, i)
                for j, p in enumerate(pos):
                    z05, z10 = zone(p, cls, 0.5), zone(p, cls, 1.0)
                    veto = p["ado"] != p["m"]
                    if z05 is None and z10 is None and not veto:
                        continue
                    out.append(dict(key=k, cls=cls, i=i, j=j, z05=z05, z10=z10, veto=veto))
    return out


def cand_texts(d):
    base, pos = seg_positions(d["key"], d["cls"], d["i"])
    p = pos[d["j"]]
    opts = set()
    for z in (d["z05"], d["z10"]):
        if z:
            opts |= set(z)
    if d["veto"]:
        opts |= {p["m"], p["ado"]}
    return {o: text_with(pos, d["j"], o) for o in opts}


def cmd_prep():
    t0 = time.time()
    # reproduction: tallies must give the adopted texts
    mism = 0
    for k in RECS:
        for cls in CLASSES:
            for i, (_, x, _) in R18.class_out(k, cls, ADO_CFG).items():
                _, pos = seg_positions(k, cls, i)
                mism += "".join(p["ado"] for p in pos) != x
    print(f"[r20c] tally reproduction mismatches: {mism}", flush=True)
    assert mism == 0
    ds = all_decisions()
    req = {}
    for d in ds:
        pr = prompt_for(d["key"], d["i"])
        for o, t in cand_texts(d).items():
            req[rid(pr, t + "\n")] = dict(prompt=pr, cont=t + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "requests.json", {"items": [dict(id=r, **v) for r, v in req.items()]})
    print(f"[r20c] {len(ds)} positions, {len(req)} unique requests ({time.time() - t0:.0f} s)", flush=True)


# ============================================================================ GPU ====
def free_gb():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return (float(o[0]) - float(o[1])) / 1024


def cmd_llm():
    t0 = time.time()
    while free_gb() < NEED_FREE_GB:
        print(f"[r20c] waiting for GPU: {free_gb():.1f} GB free", flush=True)
        time.sleep(60)
    waited = time.time() - t0
    out = OUT / "llm_scores.json"
    cmd = [str(LLM_PY), "-I", str(WORKER), "--in", str(OUT / "requests.json"), "--out", str(out),
           "--model_dir", str(LLM_DIR), "--max_gb", str(NEED_FREE_GB)]
    print("[r20c] " + " ".join(cmd), flush=True)
    t1 = time.time()
    subprocess.run(cmd, check=True)
    wall = time.time() - t1
    r = json.loads(out.read_text("utf-8"))
    r["meta"].update(process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1))
    write_json(out, r)
    print(json.dumps(r["meta"]), flush=True)


@functools.lru_cache(maxsize=None)
def llm():
    r = json.loads((OUT / "llm_scores.json").read_text("utf-8"))
    return {x["id"]: (x["ll"], x["n_tok"]) for x in r["items"]}


def score_of(d, o):
    base, pos = seg_positions(d["key"], d["cls"], d["i"])
    ll, n = llm()[rid(prompt_for(d["key"], d["i"]), text_with(pos, d["j"], o) + "\n")]
    return ll, ll / n


# ============================================================================ decisions ====
def decide(d, delta, veto):
    """Returns (option chosen, reason) or None (keep adopted)."""
    _, pos = seg_positions(d["key"], d["cls"], d["i"])
    p = pos[d["j"]]
    z = d["z05"] if delta == 0.5 else d["z10"]
    if z:
        sc = {o: score_of(d, o)[1] for o in z}
        best = max(sc.values())
        win = [o for o in z if abs(sc[o] - best) < 1e-12]
        return (p["ado"] if p["ado"] in win else win[0]), "tie"
    if veto and d["veto"]:
        if score_of(d, p["m"])[0] - score_of(d, p["ado"])[0] > VETO_NATS:
            return p["m"], "veto"
        return p["ado"], "veto"
    return None


def config_texts(cfg, ds):
    delta, veto = CONFIGS[cfg]
    by = defaultdict(dict)
    for d in ds:
        r = decide(d, delta, veto)
        if r is not None:
            by[(d["key"], d["cls"], d["i"])][d["j"]] = r[0]
    texts = {k: list(ado_texts(k)) for k in RECS}
    for (k, cls, i), ch in by.items():
        _, pos = seg_positions(k, cls, i)
        texts[k][i] = "".join(ch.get(j, p["ado"]) for j, p in enumerate(pos))
    return texts


def score_systems(systems):
    """systems: {name: {key: texts}} -> {name: {key: metrics}}."""
    from . import pipeline_fusion as PF
    from . import r17
    items = []
    for name, per in systems.items():
        for k in RECS:
            hs = r17.hyps_from_texts(k, per[k], name, r20c=name)
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            items.append((name, k, hs))
    sc = PF.score_many(items, jobs=12)
    out = defaultdict(dict)
    for (n, k), m in sc.items():
        out[n][k] = m
    return dict(out)


def chars_vs_adopted(k, texts):
    ad = ado_texts(k)
    return (sum(a != b for a, b in zip(ad, texts)),
            sum(Levenshtein.distance(a, b) for a, b in zip(ad, texts)))


# ============================================================================ dev / ORACLE ====
def dev_rows(ds):
    from . import pipeline_fusion as PF
    refs = {k: PF.oracle_own(k, 0.0) for k in RECS}
    rows = []
    for d in ds:
        _, pos = seg_positions(d["key"], d["cls"], d["i"])
        p = pos[d["j"]]
        r = refs[d["key"]][d["i"]]
        ct = cand_texts(d)
        dist = {o: Levenshtein.distance(list(t), r) for o, t in ct.items()}
        for zname, delta, veto in (("T05", 0.5, False), ("T10", 1.0, False), ("V05", 0.5, True), ("V10", 1.0, True)):
            z = d["z05"] if delta == 0.5 else d["z10"]
            if veto:
                if z or not d["veto"]:
                    continue
                cands = [p["m"], p["ado"]]
            else:
                if not z:
                    continue
                cands = z
            ch = decide(d, delta, veto)[0]
            sc = {o: score_of(d, o) for o in cands}
            ds_ = [dist[o] for o in cands]
            alts = sorted((o for o in p["tw"] if o != p["m"] and p["tw"][o] > 0), key=lambda o: (-p["tw"][o], o))
            a1 = alts[0] if alts else p["ado"]
            sub = "veto" if veto else ("delta" if zone(p, "CD", delta) else "1best")   # CD = margin rule only
            rows.append(dict(zone=zname, key=d["key"], cls=d["cls"], i=d["i"], j=d["j"], kind=p["kind"],
                             sub=sub, n_cand=len(cands), m=p["m"], ado=p["ado"], a1=a1, llm=ch,
                             margin=p["tw"][p["m"]] - p["tw"].get(a1, 0), ob_n=p["ob_n"],
                             d_best=min(ds_), decidable=len(set(ds_)) > 1,
                             d_llm=dist[ch], d_ado=dist[p["ado"]], d_m=dist[p["m"]], d_a1=dist.get(a1, dist[p["ado"]]),
                             nll_llm=sc[ch][1], gap_m_ado=sc[p["m"]][0] - sc[p["ado"]][0],
                             cands=json.dumps({o: [round(sc[o][0], 2), round(sc[o][1], 3), dist[o]] for o in cands},
                                              ensure_ascii=False),
                             ado_text=text_with(pos, d["j"], p["ado"]), llm_text=text_with(pos, d["j"], ch),
                             ref="".join(r), prompt=prompt_for(d["key"], d["i"])))
    return rows


# ============================================================================ run ====
def cmd_run():
    import pandas as pd
    t0 = time.time()
    ds = all_decisions()
    systems = {f"{PREFIX}__{c}": config_texts(c, ds) for c in CONFIGS}
    systems[f"{PREFIX}__ADO"] = {k: list(ado_texts(k)) for k in RECS}
    sc = score_systems(systems)
    grid = {c: {k: sc[f"{PREFIX}__{c}"][k]["cpCER"] for k in RECS} for c in CONFIGS}
    sel = CS.loso_shared(grid)
    loso = {k: systems[f"{PREFIX}__{sel[split_recording(k)[0]]}"][k] for k in RECS}
    sc.update(score_systems({f"{PREFIX}__loso": loso}))
    systems[f"{PREFIX}__loso"] = loso
    ad = {k: read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl") for k in RECS}
    # the rebuilt adopted copy must equal the adopted hyps
    mism = {k: sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker
                   for a, b in zip(ad[k], read_jsonl(HYPS_ROOT / f"{PREFIX}__ADO" / f"{k}.jsonl"))) for k in RECS}
    print("[r20c] adopted reproduction:", mism, flush=True)
    rows = []
    ado = sc[f"{PREFIX}__ADO"]
    for name, per in systems.items():
        for k in RECS:
            m = sc[name][k]
            seg, ch = chars_vs_adopted(k, per[k])
            rows.append(dict(system=name, recording=k, device=split_recording(k)[1],
                             cfg=sel[split_recording(k)[0]] if name.endswith("loso") else name.split("__")[1],
                             kind="LOSO" if name.endswith("loso") else "in-sample", **m,
                             d_vs_adopted=m["cpCER"] - ado[k]["cpCER"], seg_changed_vs_adopted=seg,
                             chars_changed_vs_adopted=ch))
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    dv = pd.DataFrame(dev_rows(ds))
    dv.to_csv(OUT / "dev_decisions.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": sel, "grid": grid,
                                  "n_positions": len(ds)})
    print(f"[r20c] run done in {time.time() - t0:.0f} s; sel {sel}", flush=True)


# ============================================================================ report ====
def _f(x):
    return f"{x:.2f}"


def prec(changed, net):
    return (changed - net) / (2 * changed) if changed else float("nan")


def dev_tables(dv):
    import pandas as pd
    # zone size
    zs = []
    for (z, cls), g in dv.groupby(["zone", "cls"]):
        zs.append(dict(zone=z, cls=cls, positions=len(g), segments=g[["key", "i"]].drop_duplicates().shape[0],
                       slot=int((g.kind == "slot").sum()), gap=int((g.kind == "gap").sum()),
                       sub_delta=int((g["sub"] == "delta").sum()), sub_1best=int((g["sub"] == "1best").sum()),
                       ado_is_moss=int((g.ado == g.m).sum()), cand3=int((g.n_cand == 3).sum()),
                       decidable=int(g.decidable.sum())))
    # precision table
    pt = []
    for (z, cls), g in list(dv.groupby(["zone", "cls"])) + [((z, "all"), g) for z, g in dv.groupby("zone")]:
        dd = g[g.decidable]
        d = dict(zone=z, cls=cls, n_dec=len(dd))
        for who in ("llm", "ado", "m", "a1"):
            d[f"acc_{who}"] = round(float((dd[f"d_{who}"] == dd.d_best).mean()), 3) if len(dd) else float("nan")
        # LLM changes vs adopted (chars, net) ; adopted changes vs MOSS
        chg = g[g.llm != g.ado]
        c_ch = int(sum(Levenshtein.distance(a, b) for a, b in zip(chg.ado_text, chg.llm_text)))
        net = int((chg.d_llm - chg.d_ado).sum())
        d["llm_flips"] = len(chg)
        d["llm_flip_prec"] = round(prec(c_ch, net), 3) if c_ch else float("nan")
        d["llm_net_vs_ado"] = net
        d["llm_net_vs_moss"] = int((g.d_llm - g.d_m).sum())
        d["ado_net_vs_moss"] = int((g.d_ado - g.d_m).sum())
        d["oracle_net_vs_moss"] = int((g.d_best - g.d_m).sum())
        pt.append(d)
    # by class split delta/1best for T10
    sp = []
    for (z, cls, s), g in dv[dv.zone.isin(["T05", "T10"])].groupby(["zone", "cls", "sub"]):
        dd = g[g.decidable]
        sp.append(dict(zone=z, cls=cls, sub=s, positions=len(g), n_dec=len(dd),
                       acc_llm=round(float((dd.d_llm == dd.d_best).mean()), 3) if len(dd) else float("nan"),
                       acc_ado=round(float((dd.d_ado == dd.d_best).mean()), 3) if len(dd) else float("nan"),
                       llm_net_vs_ado=int((g.d_llm - g.d_ado).sum())))
    return pd.DataFrame(zs), pd.DataFrame(pt), pd.DataFrame(sp)


def cmd_report():
    import pandas as pd
    R = json.loads((OUT / "run.json").read_text("utf-8"))
    df = pd.read_csv(OUT / "results.csv")
    dv = pd.read_csv(OUT / "dev_decisions.csv", keep_default_na=False)
    for c in ("d_best", "d_llm", "d_ado", "d_m", "d_a1", "i", "j", "n_cand", "ob_n"):
        dv[c] = dv[c].astype(int)
    for c in ("margin", "nll_llm", "gap_m_ado"):
        dv[c] = dv[c].astype(float)
    dv["decidable"] = dv.decidable.astype(str) == "True"
    ado = df[df.system == f"{PREFIX}__ADO"].set_index("recording")
    short = {k: k.replace("2026", "") for k in RECS}

    def sysrow(label, name):
        g = df[df.system == name].set_index("recording")
        d = dict(system=label)
        for dvc in ("D1", "R1"):
            d[dvc] = _f(g.loc[[k for k in RECS if k.endswith(dvc)], "cpCER"].mean())
        for k in RECS:
            d[short[k]] = f"{g.loc[k, 'cpCER']:.2f} ({g.loc[k, 'cpCER'] - ado.loc[k, 'cpCER']:+.2f})"
        d["worst Δ"] = _f(max(g.loc[k, "cpCER"] - ado.loc[k, "cpCER"] for k in RECS))
        for dvc in ("D1", "R1"):
            kk = [k for k in RECS if k.endswith(dvc)]
            d[f"S/I/D {dvc}"] = "/".join(f"{g.loc[kk, x].mean():.2f}" for x in
                                         ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["segs / chars Δ vs adopted"] = f"{int(g.seg_changed_vs_adopted.sum())} / {int(g.chars_changed_vs_adopted.sum())}"
        return d
    t = [sysrow("adopted (rebuilt)", f"{PREFIX}__ADO")] + [sysrow(c, f"{PREFIX}__{c}") for c in CONFIGS]
    t.append(sysrow("family LOSO", f"{PREFIX}__loso"))
    g = df[df.system == f"{PREFIX}__loso"].set_index("recording")
    m = {dvc: g.loc[[k for k in RECS if k.endswith(dvc)], "cpCER"].mean() for dvc in ("D1", "R1")}
    worst = max(g.loc[k, "cpCER"] - ado.loc[k, "cpCER"] for k in RECS)
    ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
    zs, pt, sp = dev_tables(dv)
    zs.to_csv(OUT / "tie_zone_stats.csv", index=False)
    pt.to_csv(OUT / "dev_precision.csv", index=False)
    sp.to_csv(OUT / "dev_precision_sub.csv", index=False)
    gm = json.loads((OUT / "llm_scores.json").read_text("utf-8"))["meta"]
    # qualitative dump
    rng = random.Random(0)
    q = dv[dv.decidable & dv.zone.isin(["T10", "V10"])]
    good = q[q.d_llm == q.d_best].index.tolist()
    bad = q[q.d_llm != q.d_best].index.tolist()
    pick = rng.sample(good, min(15, len(good))) + rng.sample(bad, min(15, len(bad)))
    ex = []
    for ix in pick:
        r = dv.loc[ix]
        ex.append(dict(zone=r.zone, rec=short[r.key], cls=r.cls, seg=r.i, kind=r.kind, MOSS=repr(r.m), adopted=repr(r.ado),
                       LLM=repr(r.llm), correct="yes" if r.d_llm == r.d_best else "no",
                       cands_ll_nll_dist=r.cands, adopted_text=r.ado_text, llm_text=r.llm_text, ref=r.ref,
                       context=r.prompt.replace(HEADER, "").replace("\n", " / ").strip(" /")))
    pd.DataFrame(ex).to_csv(OUT / "examples.csv", index=False)
    L = ["# R20-C — text-LLM tie-breaker on the adopted confusion-network fusion (selection only)", "",
         "Code `mtasr/ensemble/r20c.py`; LLM worker `mtasr/ensemble/clean_seg_workers/textllm_score_worker.py` "
         "(venv `envs/textllm/venv`); logs `logs/phase2/r20c*.log`; pre-registration copied below. Adopted best "
         f"`hyps/{ADOPTED}`: D1 31.18 / R1 31.41 in-sample, LOSO 31.21 / 31.44.", "", "<!-- INTERPRETATION -->", "",
         "## Install / licence / cost", "",
         "- Model `Qwen/Qwen3-8B-Base` (Apache-2.0 per model card), bf16, local copy `envs/models/Qwen3-8B-Base`.",
         "- Venv `envs/textllm/venv`: Python 3.11, torch 2.9.1+cu128, transformers 4.57.6, accelerate; installed with "
         "`uv pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 "
         "--index-strategy unsafe-best-match`.",
         f"- LLM run: {gm['n']} unique (prompt, candidate) sequences; load {gm['load_s']} s, scoring {gm['score_s']} s, "
         f"process wall {gm['process_wall_s']} s (≈ {gm['process_wall_s'] / 60:.1f} GPU-min), GPU wait "
         f"{gm['gpu_wait_s'] / 60:.1f} min, peak allocated {gm['peak_mem_gb']} GB (cap 18 GB).",
         f"- Tally reproduction: the recomputed CN-n5 tallies reproduce the adopted texts on every segment; rebuilt "
         f"adopted system vs `{ADOPTED}`: {R['repro_mismatch']} differing segments.", "",
         "## Tie-zone statistics (reference-free)", "",
         "`T05` / `T10` = tie zone at δ = 0.5 / 1.0 (incl. the S 1-best 3–4-agreement positions, `sub_1best` = positions "
         "only in the zone by that rule); `V05` / `V10` = veto positions (adopted ≠ MOSS, outside the respective zone). "
         "`ado_is_moss` = positions where the adopted rule kept MOSS; `decidable` = candidates differ in plain "
         "Levenshtein distance to the reference (ORACLE).", "", md_table(zs), "",
         "## Dev: LLM pick vs the adopted rule (ORACLE, plain Levenshtein, F34)", "",
         "On decidable positions, `acc_*` = how often the candidate chosen by the LLM / the adopted rule / always-MOSS / "
         "always-top-alternative has the minimal segment distance to the own-speaker reference. `llm_flips` = positions "
         "where the LLM's pick ≠ the adopted option; `llm_flip_prec` = (changed − net)/(2·changed) of those flips vs "
         "the adopted output; `*_net_vs_*` = summed change in segment edit distance (negative = fewer errors; positions "
         "scored independently, so sums are approximate when several positions share a segment); `oracle_net_vs_moss` "
         "= best candidate everywhere.", "", md_table(pt), "",
         "By sub-zone (δ-margin vs S 1-best 3–4 agreement):", "", md_table(sp), "",
         "## Systems (in-sample per recording, Δ vs the adopted system; family LOSO)", "", md_table(pd.DataFrame(t)), "",
         f"Folds pick (held-out 20260909-1 / 20260909-6 / 20260915-6): "
         f"{' / '.join(R['loso_sel'][s] for s in SESSIONS)}.", "",
         f"- **family LOSO**: {m['D1']:.2f} / {m['R1']:.2f} vs 31.21 / 31.44, worst recording {worst:+.2f} → "
         f"**{'PASS' if ok else 'FAIL'}**", "",
         "## 30 decisions (seed 0; 15 where the LLM picked the reference-best candidate, 15 where it did not)", "",
         "`cands_ll_nll_dist` = per candidate option [total LL, length-normalised LL, edit distance to reference].", "",
         md_table(pd.DataFrame(ex)), "", "## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8")]
    (OUT / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L[:80]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "llm": cmd_llm, "run": cmd_run, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
