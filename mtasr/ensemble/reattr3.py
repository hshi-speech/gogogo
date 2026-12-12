"""Phase 2 round 3 R3-A: embedder bake-off (3D-Speaker zh checkpoints) + re-tests with the adopted embedder.

Adopted baseline (R2-F): `split+A-raw-cos-m0.05` = vestigial split on ERes2NetV2, then centroid moves of
non-overlapped segments (>= 0.6 s non-overlapped speech) with ERes2Net-aug embeddings, margin 0.05.

  1. bake-off: ORACLE EER on clean-labelled non-overlapped segments, ORACLE accuracy/count of centroid moves at
     m 0.025/0.05/0.075 (exactly as R2-F), in-sample cpCER at m0.05 and LOSO over the margin grid.
     Pre-stated adoption rule: replace ERes2Net-aug only if mean EER lower AND move accuracy at m0.05 higher
     AND cpCER (fixed m0.05) <= current on both devices.
  2. re-tests with ERes2Net-aug (+ the best new model by EER if different): (a) moves on all segments incl.
     overlapped ones (full-segment embedding when < 0.6 s non-overlapped speech), uniform margin or overlapped
     margin + 0.05; (b) vestigial threshold 0.5/1/2 % (split on ERes2NetV2 or on the new embedder);
     (c) silhouette-gated merge of R1b-T2 on the new embeddings (separability per recording / speaker pair).

Decision code never reads references; `oracle_*` = reference-aware dev analysis. D1/R1 independent; LOSO shares
parameters across D1/R1 (reattr_sens.loso_shared, ties -> grid order).

    .venv/bin/python -m mtasr.ensemble.reattr3 embed [model,...]   # GPU (<= 3 GB), cached
    .venv/bin/python -m mtasr.ensemble.reattr3 run
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl
from . import p2score as P
from .reattribute import ANCHOR, MIN_S, anchor, nonovl_pieces, _norm, centroids
from .reattr_sens import (step_split, step_merge, separability, loso_shared, oracle_move_correct,
                          oracle_seg_labels, S_GRID, T_GRID)
from . import reattr2 as R2

OUT = P.P2 / "reattr3"
EMB3 = OUT / "emb"
ADOPTED = "moss-reattr2__split_A-raw-cos-m0.05"
# local name -> ModelScope id (new 3D-Speaker zh checkpoints for the bake-off)
NEW_MODELS = {
    "campplus_3dspk": "iic/speech_campplus_sv_zh-cn_3dspeaker_16k",
    "eres2net_base_3dspk": "iic/speech_eres2net_base_sv_zh-cn_3dspeaker_16k",
    "eres2net_base_200k": "iic/speech_eres2net_base_200k_sv_zh-cn_16k-common",
    "campplus_zh_en_adv": "iic/speech_campplus_sv_zh_en_16k-common_advanced",
    "eres2net_large_3dspk": "iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k",
    "eres2netv2_w24s4ep4": "iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common",
}
OLD_IDS = {"eres2netv2_zh": "iic/speech_eres2netv2_sv_zh-cn_16k-common",
           "campplus_zh": "iic/speech_campplus_sv_zh-cn_16k-common",
           "eres2net_aug_zh": "iic/speech_eres2net_sv_zh-cn_16k-common",
           "wespeaker_resnet34lm": "pyannote/wespeaker-voxceleb-resnet34-LM (HF, VoxCeleb)",
           "ecapa_voxceleb": "speechbrain/spkrec-ecapa-voxceleb (HF, VoxCeleb)"}
M3 = [0.025, 0.05, 0.075]
M_GRID = [0.0, 0.025, 0.05, 0.075, 0.10]


# ===================================================================================== GPU ====
def _ms_local(mid):
    from modelscope.hub.snapshot_download import snapshot_download
    return snapshot_download(mid, ignore_file_pattern=[r".*\.png", r".*\.jpg", r"examples/.*", r".*\.onnx", r".*\.wav"])


def build_3dspeaker(mid):
    """Generic 3D-Speaker checkpoint loader from configuration.json (strict state-dict load)."""
    import torch
    local = _ms_local(mid)
    cfg = json.load(open(os.path.join(local, "configuration.json")))["model"]
    typ, mc = cfg["type"], cfg.get("model_config", {})
    ck = os.path.join(local, cfg["pretrained_model"])
    if typ == "eres2net-sv":
        from modelscope.models.audio.sv.ERes2Net import ERes2Net
        net = ERes2Net(embed_dim=mc["embed_dim"], m_channels=mc["channels"])
    elif typ == "eres2net-aug-sv":
        from modelscope.models.audio.sv.ERes2Net_aug import ERes2Net_aug
        net = ERes2Net_aug()
    elif typ == "eres2netv2-sv":
        from modelscope.models.audio.sv.ERes2NetV2 import ERes2NetV2
        net = ERes2NetV2(embed_dim=mc["embed_dim"], baseWidth=mc["baseWidth"], scale=mc["scale"], expansion=mc["expansion"])
    elif typ in ("cam++-sv", "campplus-sv"):
        from modelscope.models.audio.sv.DTDNN import CAMPPlus
        net = CAMPPlus(mc.get("fbank_dim", 80), mc.get("emb_size", 192))
    else:
        raise ValueError(f"unsupported 3D-Speaker type {typ} for {mid}")
    sd = torch.load(ck, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd and not any(k.startswith("conv") for k in sd):
        sd = sd["state_dict"]
    net.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in net.parameters())
    return net, {"type": typ, "model_config": mc, "ckpt": ck, "ckpt_bytes": os.path.getsize(ck), "n_params": n_params}


class Gen3DEmbedder:
    def __init__(self, mid, max_batch=8):
        import torch
        from ..speaker.embedding import _BatchedEmbedder, _kaldi_fbank_cmn
        net, self.info = build_3dspeaker(mid)
        self._b = _BatchedEmbedder("cuda", max_batch)
        net = net.to(self._b.device).eval()
        self._b.dim, self._b.name = 0, mid
        self._b._forward = lambda x: net(_kaldi_fbank_cmn(torch, x))

    def embed(self, wavs, sr=SR):
        # _BatchedEmbedder allocates out with self.dim: infer dim lazily
        if self._b.dim == 0:
            with self._b.torch.inference_mode():
                self._b.dim = int(self._b._forward(self._b.torch.zeros(1, SR, device=self._b.device)).shape[-1])
        return self._b.embed(wavs, sr)


def embed_model(name, keys=None):
    import torch, gc
    keys = keys or recordings()
    emb, times = None, {}
    for key in keys:
        p = EMB3 / name / f"{key}.npz"
        hyps = anchor(key)
        sig = [[h.start, h.end, h.speaker] for h in hyps]
        if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
            continue
        if emb is None:
            emb = Gen3DEmbedder(NEW_MODELS[name])
            write_json(EMB3 / name / "model_info.json", {**emb.info, "model_id": NEW_MODELS[name]})
        sess, dev = split_recording(key)
        wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
        full_idx, full_w, no_idx, no_w = [], [], [], []
        for i, h in enumerate(hyps):
            if h.end - h.start >= MIN_S:
                full_idx.append(i)
                full_w.append(wav[int(h.start * SR):int(h.end * SR)])
            pcs = nonovl_pieces(hyps, i)
            if sum(b - a for a, b in pcs) >= MIN_S:
                no_idx.append(i)
                no_w.append(np.concatenate([wav[int(a * SR):int(b * SR)] for a, b in pcs]))
        t0 = time.time()
        with torch.inference_mode():
            ef = emb.embed(full_w)
            en = emb.embed(no_w)
        dt = time.time() - t0
        dim = ef.shape[1]
        F = np.full((len(hyps), dim), np.nan, np.float32)
        N = np.full((len(hyps), dim), np.nan, np.float32)
        F[full_idx] = ef
        N[no_idx] = en
        ns = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, full=F, nonovl=N, nonovl_s=ns, sig=json.dumps(sig))
        times[key] = round(dt, 1)
        print(f"[reattr3] {name} {key}: {len(full_idx)}/{len(no_idx)} in {dt:.1f}s peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30 if emb is not None else 0.0
    del emb
    gc.collect(); torch.cuda.empty_cache()
    return times, peak


def embed_main(names=None):
    import torch
    t0 = time.time()
    R2._wait_gpu(6.0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
    log = {}
    for n in names or list(NEW_MODELS):
        t = time.time()
        try:
            times, peak = embed_model(n)
            log[n] = {"per_recording_s": times, "wall_s_incl_load": round(time.time() - t, 1), "peak_GB": round(peak, 2)}
        except Exception as e:  # noqa: BLE001
            log[n] = {"error": repr(e)[:300]}
            print(f"[reattr3] {n} failed: {e!r}", flush=True)
            torch.cuda.empty_cache()
    log["_total_wall_s"] = round(time.time() - t0, 1)
    wp = EMB3 / "walltime.json"
    old = json.loads(wp.read_text()) if wp.exists() else {}
    old.update(log)
    write_json(wp, old)
    print(json.dumps(log, indent=1))


# ============================================================================ embeddings ====
_C = {}


def load(model, key):
    """(full, nonovl, nonovl_s) for any model (R1 caches, R2-F caches, R3 caches)."""
    if (model, key) not in _C:
        for root in (R2.EMB_OLD, R2.EMB_NEW, EMB3):
            p = root / model / f"{key}.npz"
            if p.exists() and model in os.listdir(root):
                z = np.load(p, allow_pickle=False)
                _C[(model, key)] = (z["full"].astype(np.float32), z["nonovl"].astype(np.float32), z["nonovl_s"])
                break
        else:
            raise FileNotFoundError(f"{model}/{key}")
    return _C[(model, key)]


def all_models():
    out = list(OLD_IDS)
    out += [m for m in NEW_MODELS if all((EMB3 / m / f"{k}.npz").exists() for k in recordings())]
    return out


def unit(E):
    ok = ~np.isnan(E).any(1)
    X = np.full_like(E, np.nan)
    X[ok] = _norm(E[ok])
    return X


# ============================================================================= pipeline ====
_SPLIT = {}


def split_lab(key, split_model="eres2netv2_zh", vest=("frac", 0.01)):
    k = (key, split_model, vest)
    if k not in _SPLIT:
        hyps = anchor(key)
        _, N, ns = load(split_model, key)
        _SPLIT[k] = step_split(hyps, unit(N), ns, [h.speaker for h in hyps], vest)
    return _SPLIT[k]


def centroid_step(key, model, labels, margin, allseg=False, ovl_margin=None):
    """Centroids from non-overlapped embeddings (LONG_S rule). Clean segments (>= 0.6 s non-overlapped speech)
    use their non-overlapped embedding and `margin`; with allseg=True the other segments (>= 0.6 s long) use the
    full-segment embedding and `ovl_margin` (default = margin)."""
    F, N, ns = load(model, key)
    EN, EF = unit(N), unit(F)
    C = centroids(None, EN, ns, labels)
    spks = sorted(C)
    M = np.stack([C[s] for s in spks])
    new = list(labels)
    om = margin if ovl_margin is None else ovl_margin
    for i in range(len(labels)):
        if labels[i] not in C:
            continue
        if not np.isnan(EN[i]).any() and ns[i] >= MIN_S:
            e, m = EN[i], margin
        elif allseg and not np.isnan(EF[i]).any():
            e, m = EF[i], om
        else:
            continue
        cs = e @ M.T
        own = cs[spks.index(labels[i])]
        j = int(np.argmax(cs))
        if spks[j] != labels[i] and cs[j] - own > m:
            new[i] = spks[j]
    return new


DEFAULT = dict(model="eres2net_aug_zh", split_model="eres2netv2_zh", vest=("frac", 0.01), margin=0.05,
               allseg=False, ovl_margin=None, merge=None, merge_model=None)
SHORT = {"eres2netv2_zh": "E", "campplus_zh": "C", "eres2net_aug_zh": "A", "wespeaker_resnet34lm": "W",
         "ecapa_voxceleb": "V", "campplus_3dspk": "C3D", "eres2net_base_3dspk": "B3D", "eres2net_base_200k": "B200k",
         "campplus_zh_en_adv": "Czhen", "eres2net_large_3dspk": "L3D", "eres2netv2_w24s4ep4": "E2w24"}


def cfg_name(c):
    c = {**DEFAULT, **c}
    sp = "split"
    if c["vest"] is None:
        sp = "nosplit"
    elif c["split_model"] != "eres2netv2_zh" or c["vest"] != ("frac", 0.01):
        sp = f"split[{SHORT[c['split_model']]},v{c['vest'][1] * 100:g}%]"
    parts = [sp]
    if c["merge"] is not None:
        mg = c["merge"]
        parts.append(f"merge[{SHORT[c['merge_model'] or c['model']]},sil>={mg['s']},t{mg['t']}]" if mg.get("s") is not None
                     else f"merge[{SHORT[c['merge_model'] or c['model']]},t{mg['t']}]")
    if c["margin"] is not None:
        st = f"{SHORT[c['model']]}-m{c['margin']:g}"
        if c["allseg"]:
            st += f"-allseg(ovl m{(c['ovl_margin'] if c['ovl_margin'] is not None else c['margin']):g})"
        parts.append(st)
    return "+".join(parts)


def pipeline(key, cfg):
    c = {**DEFAULT, **cfg}
    hyps = anchor(key)
    info = {}
    if c["vest"] is not None:
        lab, info["split"] = split_lab(key, c["split_model"], c["vest"])
        lab = list(lab)
    else:
        lab = [h.speaker for h in hyps]
    info["after_split"] = list(lab)
    if c["merge"] is not None:
        mm = c["merge_model"] or c["model"]
        _, N, ns = load(mm, key)
        lab, info["merge"] = step_merge(hyps, unit(N), ns, lab, **c["merge"])
    info["before_centroid"] = list(lab)
    if c["margin"] is not None:
        lab = centroid_step(key, c["model"], lab, c["margin"], c["allseg"], c["ovl_margin"])
    return hyps, lab, info


def run_grid(cfgs):
    scores, labs, infos = {}, {}, {}
    for n, c in cfgs.items():
        scores[n] = {}
        for key in recordings():
            hyps, lab, info = pipeline(key, c)
            labs[(n, key)], infos[(n, key)] = lab, info
            scores[n][key] = P.score("reattr3", key, [h.replace(speaker=l) for h, l in zip(hyps, lab)], fast=True)["cpCER"]
    return scores, labs, infos


def move_stats(labs, infos, names, ref="before_centroid"):
    """ORACLE move accuracy (R2-F definition) of the centroid step; also split by clean/overlapped segments."""
    out = {}
    for n in names:
        tot = dict(n=0, clean=0, ok=0, n_ovl=0, clean_ovl=0, ok_ovl=0, n66=0, clean66=0, ok66=0)
        for key in recordings():
            lab = labs[(n, key)]
            before = infos[(n, key)][ref]
            corr, clean, _ = oracle_move_correct(key, lab)
            _, N, ns = load("eres2net_aug_zh", key)
            for i in range(len(lab)):
                if lab[i] == before[i]:
                    continue
                ovl = not (ns[i] >= MIN_S)
                tot["n"] += 1
                tot["n_ovl"] += ovl
                if key.startswith("20260909-6"):
                    tot["n66"] += 1
                if clean[i] is not None:
                    tot["clean"] += 1
                    tot["ok"] += bool(corr[i])
                    tot["clean_ovl"] += ovl
                    tot["ok_ovl"] += bool(corr[i]) and ovl
                    if key.startswith("20260909-6"):
                        tot["clean66"] += 1
                        tot["ok66"] += bool(corr[i])
        tot["acc"] = 100 * tot["ok"] / max(1, tot["clean"])
        tot["acc_ovl"] = 100 * tot["ok_ovl"] / max(1, tot["clean_ovl"]) if tot["clean_ovl"] else np.nan
        tot["acc66"] = 100 * tot["ok66"] / max(1, tot["clean66"])
        out[n] = tot
    return out


# ============================================================================== ORACLE ====
def oracle_eer(models):
    rows = []
    for key in recordings():
        hyps = anchor(key)
        lab, _ = oracle_seg_labels(key)
        ok = [i for i in range(len(hyps)) if lab[i] and all(not np.isnan(load(m, key)[1][i]).any() for m in models)]
        y = np.array([lab[i] for i in ok])
        iu = np.triu_indices(len(ok), 1)
        same = (y[:, None] == y[None, :])[iu]
        for m in models:
            X = unit(load(m, key)[1])[ok]
            e, a = R2._eer(same, (X @ X.T)[iu])
            rows.append({"recording": key, "model": m, "n": len(ok), "EER_%": e, "AUC": a})
    return rows


def oracle_pairs(key, labels):
    """ORACLE: dominant reference speaker per hypothesis label (time overlap) and its share."""
    lab, ovs = oracle_seg_labels(key)
    dom = defaultdict(lambda: defaultdict(float))
    for l, ov in zip(labels, ovs):
        for r, o in ov.items():
            dom[l][r] += o
    return {l: (max(v, key=v.get), v[max(v, key=v.get)] / sum(v.values())) for l, v in dom.items() if v}


def sep_report(models):
    """Separability (reattr_sens.separability) of the post-split labels per recording and model, plus every
    speaker pair's centroid cosine (LONG_S centroids) with the ORACLE same-reference-speaker flag."""
    rec_rows, pair_rows = [], []
    for key in recordings():
        hyps = anchor(key)
        lab, _ = split_lab(key)
        dom = oracle_pairs(key, lab)
        for m in models:
            _, N, ns = load(m, key)
            E = unit(N)
            sp = separability(hyps, E, ns, lab)
            C = centroids(None, E, ns, lab)
            spks = sorted(C)
            pairs = sorted(((float(C[a] @ C[b]), a, b) for k, a in enumerate(spks) for b in spks[k + 1:]), reverse=True)
            rec_rows.append({"recording": key, "model": m, "sil": sp["sil"], "ratio": sp["ratio"], "maxcos": sp["maxcos"],
                             "closest": f"{pairs[0][1]}-{pairs[0][2]}", "closest_cos": pairs[0][0],
                             "2nd_cos": pairs[1][0] if len(pairs) > 1 else np.nan,
                             "gap_1st_2nd": pairs[0][0] - pairs[1][0] if len(pairs) > 1 else np.nan,
                             "ORACLE_closest_same_ref": dom.get(pairs[0][1], ("?",))[0] == dom.get(pairs[0][2], ("!",))[0]})
            for c, a, b in pairs:
                pair_rows.append({"recording": key, "model": m, "pair": f"{a}-{b}", "centroid_cos": c,
                                  "ORACLE_dom_ref_a": f"{dom[a][0]} {dom[a][1] * 100:.0f}%" if a in dom else "-",
                                  "ORACLE_dom_ref_b": f"{dom[b][0]} {dom[b][1] * 100:.0f}%" if b in dom else "-",
                                  "ORACLE_same_ref": (a in dom and b in dom and dom[a][0] == dom[b][0])})
    return rec_rows, pair_rows


# ================================================================================= run ====
def mean_dev(sc, d):
    return float(np.mean([sc[f"{s}_{d}"] for s in SESSIONS])) * 100


def safe(n):
    return (n.replace("+", "_").replace("[", "(").replace("]", ")").replace(",", "_").replace(">=", "ge")
            .replace("%", "pct").replace(" ", ""))


def write_hyps(name, n, labs, cfg, extra=None):
    for key in recordings():
        hyps = anchor(key)
        out = [h.replace(speaker=l, system=name, provenance={"anchor": ANCHOR, "method": "reattr3", "cfg_name": n,
                                                               "cfg": json.dumps({**DEFAULT, **cfg}, default=str),
                                                               "orig_speaker": h.speaker, **(extra or {})})
               for h, l in zip(hyps, labs[(n, key)])]
        write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def write_loso(name, sel, labs, cfgs):
    for s, n in sel.items():
        for d in DEVICES:
            key = f"{s}_{d}"
            hyps = anchor(key)
            out = [h.replace(speaker=l, system=name, provenance={
                "anchor": ANCHOR, "method": "reattr3", "selected": n, "cfg": json.dumps({**DEFAULT, **cfgs[n]}, default=str),
                "selection": "LOSO, params shared across D1/R1, chosen on the other 2 sessions (4 recordings), ties -> grid order",
                "orig_speaker": h.speaker}) for h, l in zip(hyps, labs[(n, key)])]
            write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def run():
    import pandas as pd
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    models = all_models()
    zh = [m for m in models if m not in ("wespeaker_resnet34lm", "ecapa_voxceleb")]

    # ---------------- 1. bake-off
    eer = pd.DataFrame(oracle_eer(models))
    cfgs = {}
    for m in models:
        for mg in M_GRID:
            cfgs[cfg_name(dict(model=m, margin=mg))] = dict(model=m, margin=mg)
    sc, labs, infos = run_grid(cfgs)
    ms = move_stats(labs, infos, list(cfgs))
    winfo = {}
    for m in models:
        p = EMB3 / m / "model_info.json"
        if p.exists():
            winfo[m] = json.loads(p.read_text())
    bake = []
    for m in models:
        e = eer[eer.model == m]
        names = [cfg_name(dict(model=m, margin=mg)) for mg in M_GRID]
        sel, cv = loso_shared({n: sc[n] for n in names}, names)
        n05 = cfg_name(dict(model=m, margin=0.05))
        r = {"model": m, "model_id": NEW_MODELS.get(m, OLD_IDS.get(m)),
             "params_M": round(winfo[m]["n_params"] / 1e6, 2) if m in winfo else np.nan,
             "ckpt_MB": round(winfo[m]["ckpt_bytes"] / 1e6, 1) if m in winfo else np.nan,
             "dim": int(load(m, recordings()[0])[1].shape[1]),
             "EER_mean": e["EER_%"].mean(), "EER_09-6_D1": float(e[e.recording == "20260909-6_D1"]["EER_%"].iloc[0]),
             "EER_09-6_R1": float(e[e.recording == "20260909-6_R1"]["EER_%"].iloc[0])}
        for mg in M3:
            s = ms[cfg_name(dict(model=m, margin=mg))]
            r[f"moves_m{mg:g}"] = s["n"]
            r[f"acc_m{mg:g}"] = s["acc"]
        r.update({"IS_m0.05_D1": mean_dev(sc[n05], "D1"), "IS_m0.05_R1": mean_dev(sc[n05], "R1"),
                  "LOSO_margins_D1": cv["D1"] * 100, "LOSO_margins_R1": cv["R1"] * 100,
                  "LOSO_sel": "; ".join(f"{s}:{sel[s].split('-m')[-1]}" for s in SESSIONS)})
        for k in recordings():
            r[f"m0.05_{k}"] = sc[n05][k] * 100
        bake.append(r)
    bake = pd.DataFrame(bake)
    cur = bake[bake.model == "eres2net_aug_zh"].iloc[0]
    bake["rule_lower_EER"] = bake.EER_mean < cur.EER_mean
    bake["rule_higher_acc_m0.05"] = bake["acc_m0.05"] > cur["acc_m0.05"]
    bake["rule_cpCER_le_both"] = (bake["IS_m0.05_D1"] <= cur["IS_m0.05_D1"] + 1e-9) & (bake["IS_m0.05_R1"] <= cur["IS_m0.05_R1"] + 1e-9)
    bake["ADOPT"] = bake.rule_lower_EER & bake["rule_higher_acc_m0.05"] & bake.rule_cpCER_le_both & (bake.model != "eres2net_aug_zh")
    new_only = bake[bake.model.isin(NEW_MODELS)]
    best_new = new_only.sort_values("EER_mean").model.iloc[0] if len(new_only) else None
    top2 = bake[bake.model.isin(zh)].sort_values("EER_mean").model.head(2).tolist()
    winner = bake[bake.ADOPT].sort_values("EER_mean").model.iloc[0] if bake.ADOPT.any() else "eres2net_aug_zh"
    retest_models = ["eres2net_aug_zh"] + ([best_new] if best_new and best_new != "eres2net_aug_zh" else [])

    # ---------------- 2. re-tests
    cfg2, fam = {}, {}

    def add(f, **c):
        n = cfg_name(c)
        if n not in cfg2:
            cfg2[n] = c
            fam[n] = f
    for rm in retest_models:
        T = SHORT[rm]
        for mg in M_GRID:
            add(f"{T}:base", model=rm, margin=mg)
        # (a) all segments
        for mg in (0.05, 0.10, 0.15):
            add(f"{T}:a-allseg", model=rm, margin=mg, allseg=True)
            add(f"{T}:a-allseg", model=rm, margin=mg, allseg=True, ovl_margin=round(mg + 0.05, 3))
        for om in (0.10, 0.15, 0.20):
            add(f"{T}:a-allseg", model=rm, margin=0.05, allseg=True, ovl_margin=om)
        # (b) vestigial threshold x split embedder x margin
        for v in (0.005, 0.01, 0.02):
            for spm in ("eres2netv2_zh", rm):
                for mg in M3:
                    add(f"{T}:b-vest", model=rm, split_model=spm, vest=("frac", v), margin=mg)
        # (c) silhouette-gated merge (R1b-T2 grid, pre-registered order) on rm embeddings
        add(f"{T}:c-merge-only", model=rm, margin=None, vest=None)
        for t in T_GRID:
            add(f"{T}:c-merge-only", model=rm, margin=None, vest=None, merge=dict(score="sil", s=None, t=t))
        for s in S_GRID["sil"]:
            for t in T_GRID:
                add(f"{T}:c-merge-only", model=rm, margin=None, vest=None, merge=dict(score="sil", s=s, t=t))
                for mg in M_GRID:
                    add(f"{T}:c-hybrid", model=rm, margin=mg, merge=dict(score="sil", s=s, t=t))
        for mg in M_GRID:
            add(f"{T}:c-hybrid", model=rm, margin=mg)   # no-merge members (= base)
    sc2, labs2, infos2 = run_grid(cfg2)
    ms2 = move_stats(labs2, infos2, list(cfg2))
    rows = []
    for n in cfg2:
        r = {"family": fam[n], "config": n}
        for k in recordings():
            r[k] = sc2[n][k] * 100
        r["D1"], r["R1"] = mean_dev(sc2[n], "D1"), mean_dev(sc2[n], "R1")
        s = ms2[n]
        r.update(moves=s["n"], moves_ovl=s["n_ovl"], acc=s["acc"], acc_ovl=s["acc_ovl"], moves_clean=s["clean"])
        if n in infos2[(n, recordings()[0])] or True:
            r["merged"] = "; ".join(f"{k.split('_')[0][-3:]}_{k.split('_')[1]}:{infos2[(n, k)]['merge']['merged']}"
                                    for k in recordings() if infos2[(n, k)].get("merge", {}).get("merged"))
        rows.append(r)
    g2 = pd.DataFrame(rows)
    fams = {}
    for rm in retest_models:
        T = SHORT[rm]
        base = [n for n in cfg2 if fam[n] == f"{T}:base"]
        fams[f"{T}:a-allseg"] = [n for n in cfg2 if fam[n] == f"{T}:a-allseg"]
        fams[f"{T}:a-allseg+base"] = base + fams[f"{T}:a-allseg"]
        fams[f"{T}:b-vest"] = [n for n in cfg2 if fam[n] == f"{T}:b-vest"]
        fams[f"{T}:c-merge-only"] = [n for n in cfg2 if fam[n] == f"{T}:c-merge-only"]
        fams[f"{T}:c-hybrid"] = [n for n in cfg2 if fam[n] == f"{T}:c-hybrid"]
        fams[f"{T}:base-margins"] = base
    loso_rows, sel_rows, written = [], [], []
    for f, mem in fams.items():
        sel, cv = loso_shared({n: sc2[n] for n in mem}, mem)
        ins = min(mem, key=lambda n: np.mean(list(sc2[n].values())))
        tag = safe(f.replace(":", "-"))
        name = f"moss-reattr3__loso-{tag}"
        write_loso(name, sel, labs2, cfg2)
        written.append(name)
        nm_ins = f"moss-reattr3__{safe(ins)}"
        if not nm_ins.endswith("_A-m0.05") or True:
            write_hyps(nm_ins, ins, labs2, cfg2[ins], {"why_written": f"in-sample best of {f}"})
            if nm_ins not in written:
                written.append(nm_ins)
        loso_rows.append({"family": f, "n_configs": len(mem), "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                          "insample_best": ins, "IS_D1": mean_dev(sc2[ins], "D1"), "IS_R1": mean_dev(sc2[ins], "R1"),
                          "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
        for s in SESSIONS:
            sel_rows.append({"family": f, "heldout": s, "selected": sel[s],
                             "cpCER_D1": sc2[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": sc2[sel[s]][f"{s}_R1"] * 100})
    ldf = pd.DataFrame(loso_rows)
    sep_rec, sep_pair = sep_report(["eres2netv2_zh", "eres2net_aug_zh"] + ([best_new] if best_new else []))

    # ---------------- results.csv (written systems, full metrics)
    df = P.score_systems([ANCHOR, ADOPTED] + written)
    res = []
    for sysn, g in df.groupby("system", sort=False):
        r = {"type": "LOSO" if "__loso-" in sysn else "system", "system": sysn}
        for k in recordings():
            v = g[g.recording == k].cpCER
            r[k] = float(v.iloc[0]) * 100 if len(v) else np.nan
        for d in DEVICES:
            r[f"MEAN_{d}"] = np.mean([r[f"{s}_{d}"] for s in SESSIONS])
        res.append(r)
    for m in models:   # bake-off rows at fixed m0.05 (systems, not written as hyps)
        n05 = cfg_name(dict(model=m, margin=0.05))
        r = {"type": "system(bake-off, not written)", "system": f"split+{SHORT[m]}-m0.05"}
        for k in recordings():
            r[k] = sc[n05][k] * 100
        for d in DEVICES:
            r[f"MEAN_{d}"] = mean_dev(sc[n05], d)
        res.append(r)
    orow = {"type": "ORACLE", "system": "best re-test config per recording"}
    for k in recordings():
        orow[k] = min(sc2[n][k] for n in cfg2) * 100
    for d in DEVICES:
        orow[f"MEAN_{d}"] = np.mean([orow[f"{s}_{d}"] for s in SESSIONS])
    res.append(orow)
    rdf = pd.DataFrame(res)

    eer.to_csv(OUT / "ORACLE_eer.csv", index=False)
    bake.to_csv(OUT / "bakeoff.csv", index=False)
    g2.to_csv(OUT / "retest_grid.csv", index=False)
    ldf.to_csv(OUT / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "loso_selection.csv", index=False)
    pd.DataFrame(sep_rec).to_csv(OUT / "separability.csv", index=False)
    pd.DataFrame(sep_pair).to_csv(OUT / "separability_pairs_ORACLE.csv", index=False)
    rdf.to_csv(OUT / "results.csv", index=False)
    meta = {"cpu_s": round(time.time() - t0, 1), "models": models, "best_new_by_EER": best_new, "top2_zh_by_EER": top2,
            "winner_under_rule": winner, "retest_models": retest_models, "n_retest_configs": len(cfg2), "written": written}
    write_json(OUT / "meta.json", meta)
    return dict(bake=bake, ldf=ldf, meta=meta)


# ======================================================================== R3-C: no self-overlap ====
def self_overlap_s(hyps, labels):
    """Total same-speaker self-overlap (sum over same-label segment pairs of their time overlap), seconds."""
    by = defaultdict(list)
    for h, l in zip(hyps, labels):
        by[l].append((h.start, h.end))
    tot = 0.0
    for iv in by.values():
        iv.sort()
        for a in range(len(iv)):
            for b in range(a + 1, len(iv)):
                if iv[b][0] >= iv[a][1]:
                    break
                tot += max(0.0, min(iv[a][1], iv[b][1]) - iv[b][0])
    return tot


def _ovl(h1, h2):
    return min(h1.end, h2.end) - max(h1.start, h2.start)


def blocked(hyps, labels, i, y, tol):
    """True if speaker y already has a segment (other than i) overlapping segment i by more than tol s."""
    h = hyps[i]
    return any(k != i and labels[k] == y and _ovl(hyps[k], h) > tol for k in range(len(hyps)))


def centroid_step_noselfovl(key, model, labels, margin, tol):
    """Adopted centroid step (non-overlapped segments, LONG_S centroids from the input labels) with the
    no-self-overlap constraint: candidates in decreasing cosine order; a candidate must beat the own
    centroid by the margin and must not be blocked (destination speaker already overlaps the segment by
    > tol s, checked against the labels as updated so far in segment order); otherwise keep."""
    hyps = anchor(key)
    _, N, ns = load(model, key)
    EN = unit(N)
    C = centroids(None, EN, ns, labels)
    spks = sorted(C)
    M = np.stack([C[s] for s in spks])
    new = list(labels)
    n_blocked = 0
    for i in range(len(labels)):
        if labels[i] not in C or np.isnan(EN[i]).any() or ns[i] < MIN_S:
            continue
        cs = EN[i] @ M.T
        own = cs[spks.index(labels[i])]
        first = True
        for j in np.argsort(-cs):
            if spks[j] == labels[i] or cs[j] - own <= margin:
                break
            if blocked(hyps, new, i, spks[j], tol):
                n_blocked += first
                first = False
                continue
            new[i] = spks[j]
            break
    return new, n_blocked


def split_noselfovl(key, tol, split_model="eres2netv2_zh"):
    """Default split, then the constraint inside the split: segments of the new sub-speaker (vest[0]) that
    overlap a segment of the parent (target) speaker by > tol are resolved pairwise: the segment with the
    smaller sub-centroid margin joins its partner's half (non-embedded parent segments have infinite margin);
    repeat until no cross-overlap. Returns labels, info (n_cross_pairs_before, n_reassigned)."""
    hyps = anchor(key)
    lab, info = split_lab(key, split_model)
    lab = list(lab)
    if not info.get("split"):
        return lab, {"split": None, "cross_pairs": 0, "reassigned": 0}
    tgt, sub = info["split"], info["vestigial"][0]
    _, N, ns = load(split_model, key)
    E = unit(N)
    ok = lambda i: not np.isnan(E[i]).any()

    def cents():
        return {s: _norm(E[[i for i in range(len(lab)) if lab[i] == s and ok(i)]].mean(0)) for s in (tgt, sub)}

    def marg(i, c):
        if not ok(i):
            return np.inf
        own, oth = (tgt, sub) if lab[i] == tgt else (sub, tgt)
        return float(E[i] @ c[own] - E[i] @ c[oth])
    pairs0 = [(a, b) for a in range(len(lab)) if lab[a] == sub for b in range(len(lab))
              if lab[b] == tgt and _ovl(hyps[a], hyps[b]) > tol]
    moved, frozen = 0, set()
    while True:
        pairs = [(a, b) for a in range(len(lab)) if lab[a] == sub for b in range(len(lab))
                 if lab[b] == tgt and _ovl(hyps[a], hyps[b]) > tol and not (a in frozen and b in frozen)]
        if not pairs:
            break
        c = cents()
        a, b = pairs[0]
        # a reassigned segment is left where it is ("frozen"); otherwise the weaker-margin one moves
        if b in frozen or (a not in frozen and marg(a, c) <= marg(b, c)):
            lab[a] = tgt
            frozen.add(a)
        else:
            lab[b] = sub
            frozen.add(b)
        moved += 1
    left = sum(1 for a in range(len(lab)) if lab[a] == sub for b in range(len(lab)) if lab[b] == tgt and _ovl(hyps[a], hyps[b]) > tol)
    return lab, {"split": tgt, "sub": sub, "cross_pairs": len(pairs0), "reassigned": moved, "cross_pairs_left": left}


def r3c():
    import pandas as pd
    t0 = time.time()
    keys = recordings()
    MG = [0.0, 0.025, 0.05, 0.075, 0.10]
    cfgs = {}
    for mg in MG:
        cfgs[f"split+A-m{mg:g}"] = (None, None, mg)
        for tol in (0.2, 0.0):
            cfgs[f"split+A-m{mg:g}-noselfovl{tol:g}"] = (None, tol, mg)
            cfgs[f"split(noselfovl{tol:g})+A-m{mg:g}-noselfovl{tol:g}"] = (tol, tol, mg)
    scores, labs, rows_info, so = {}, {}, {}, {}
    split_rows = []
    for key in keys:
        hyps = anchor(key)
        for tol in (0.2, 0.0):
            l2, inf = split_noselfovl(key, tol)
            l1, _ = split_lab(key)
            split_rows.append({"recording": key, "tol": tol, "split_target": inf.get("split") or "-",
                               "cross_overlap_pairs": inf["cross_pairs"], "reassigned": inf["reassigned"],
                               "cross_pairs_left": inf.get("cross_pairs_left", 0),
                               "labels_changed_vs_default_split": sum(a != b for a, b in zip(l1, l2))})
    for n, (stol, ctol, mg) in cfgs.items():
        scores[n] = {}
        for key in keys:
            hyps = anchor(key)
            if stol is None:
                before = list(split_lab(key)[0])
            else:
                before = split_noselfovl(key, stol)[0]
            if ctol is None:
                lab = centroid_step(key, "eres2net_aug_zh", before, mg)
                nb = 0
            else:
                lab, nb = centroid_step_noselfovl(key, "eres2net_aug_zh", before, mg, ctol)
            labs[(n, key)] = lab
            rows_info[(n, key)] = {"before_centroid": before, "n_blocked": nb}
            so[(n, key)] = self_overlap_s(hyps, lab)
            scores[n][key] = P.score("reattr3c", key, [h.replace(speaker=l) for h, l in zip(hyps, lab)], fast=True)["cpCER"]
    ms = move_stats(labs, rows_info, list(cfgs))
    so_moss = {k: self_overlap_s(anchor(k), [h.speaker for h in anchor(k)]) for k in keys}
    grid = []
    for n in cfgs:
        r = {"config": n}
        for k in keys:
            r[k] = scores[n][k] * 100
        r["D1"], r["R1"] = mean_dev(scores[n], "D1"), mean_dev(scores[n], "R1")
        r.update(moves=ms[n]["n"], moves_clean=ms[n]["clean"], ORACLE_acc=ms[n]["acc"],
                 blocked=sum(rows_info[(n, k)]["n_blocked"] for k in keys),
                 selfovl_s=sum(so[(n, k)] for k in keys), selfovl_s_09_6_R1=so[(n, "20260909-6_R1")])
        grid.append(r)
    g = pd.DataFrame(grid)
    # (c) diagnostic on the current best's moves
    diag = []
    for mg in (0.025, 0.05, 0.075):
        n = f"split+A-m{mg:g}"
        for tol in (0.2, 0.0):
            tot = {"creates": [0, 0, 0], "clean": [0, 0, 0]}
            for key in keys:
                hyps = anchor(key)
                lab = labs[(n, key)]
                before = rows_info[(n, key)]["before_centroid"]
                corr, clean, _ = oracle_move_correct(key, lab)
                for i in range(len(lab)):
                    if lab[i] == before[i]:
                        continue
                    cr = blocked(hyps, lab, i, lab[i], tol)
                    grp = "creates" if cr else "clean"
                    tot[grp][0] += 1
                    if clean[i] is not None:
                        tot[grp][1] += 1
                        tot[grp][2] += bool(corr[i])
            for grp, (nn, nc, ok_) in tot.items():
                diag.append({"margin": mg, "tol": tol, "moves": "create self-overlap" if grp == "creates" else "no self-overlap",
                             "n": nn, "n_clean_label": nc, "ORACLE_acc_%": 100 * ok_ / nc if nc else np.nan})
    ddf = pd.DataFrame(diag)
    # LOSO over margins
    fams = {"base (no constraint)": [f"split+A-m{m:g}" for m in MG],
            "noselfovl0.2": [f"split+A-m{m:g}-noselfovl0.2" for m in MG],
            "noselfovl0": [f"split+A-m{m:g}-noselfovl0" for m in MG],
            "split+centroid noselfovl0.2": [f"split(noselfovl0.2)+A-m{m:g}-noselfovl0.2" for m in MG],
            "split+centroid noselfovl0": [f"split(noselfovl0)+A-m{m:g}-noselfovl0" for m in MG]}
    lrows = []
    cfgd = {n: {"r3c": n} for n in cfgs}
    for f, mem in fams.items():
        sel, cv = loso_shared({n: scores[n] for n in mem}, mem)
        lrows.append({"family": f, "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                      "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS),
                      "LOSO_selfovl_s": sum(so[(sel[k.split('_')[0]], k)] for k in keys)})
        if f == "noselfovl0.2":
            name = "moss-reattr3__loso-A-noselfovl"
            for s_, n in sel.items():
                for d in DEVICES:
                    k = f"{s_}_{d}"
                    out = [h.replace(speaker=l, system=name, provenance={
                        "anchor": ANCHOR, "method": "reattr3-noselfovl", "selected": n,
                        "selection": "LOSO over margins, shared D1/R1, ties -> grid order", "orig_speaker": h.speaker})
                        for h, l in zip(anchor(k), labs[(n, k)])]
                    write_jsonl(out, HYPS_ROOT / name / f"{k}.jsonl")
    ldf = pd.DataFrame(lrows)
    n = "split+A-m0.05-noselfovl0.2"
    for k in keys:
        out = [h.replace(speaker=l, system="moss-reattr3__split_A-m0.05-noselfovl", provenance={
            "anchor": ANCHOR, "method": "reattr3-noselfovl", "cfg_name": n,
            "cfg": json.dumps({**DEFAULT, "margin": 0.05, "noselfovl_tol_s": 0.2}), "orig_speaker": h.speaker})
            for h, l in zip(anchor(k), labs[(n, k)])]
        write_jsonl(out, HYPS_ROOT / "moss-reattr3__split_A-m0.05-noselfovl" / f"{k}.jsonl")
    df = P.score_systems(["moss_transcribe_diarize", ADOPTED, "moss-reattr3__split_A-m0.05-noselfovl", "moss-reattr3__loso-A-noselfovl"])
    sdf = pd.DataFrame(split_rows)
    g.to_csv(OUT / "noselfovl_grid.csv", index=False)
    ldf.to_csv(OUT / "noselfovl_loso.csv", index=False)
    ddf.to_csv(OUT / "noselfovl_diag_ORACLE.csv", index=False)
    sdf.to_csv(OUT / "noselfovl_split.csv", index=False)
    # append rows to results.csv
    rp = OUT / "results.csv"
    old = pd.read_csv(rp)
    add = []
    for sysn, gg in df[df.system.str.contains("noselfovl")].groupby("system", sort=False):
        r = {"type": "LOSO" if "loso" in sysn else "system", "system": sysn}
        for k in keys:
            r[k] = float(gg[gg.recording == k].cpCER.iloc[0]) * 100
        for d in DEVICES:
            r[f"MEAN_{d}"] = np.mean([r[f"{s_}_{d}"] for s_ in SESSIONS])
        add.append(r)
    old = old[~old.system.str.contains("noselfovl", na=False)]
    pd.concat([old, pd.DataFrame(add)]).to_csv(rp, index=False)
    print("MOSS self-overlap s:", {k: round(v, 1) for k, v in so_moss.items()}, round(sum(so_moss.values()), 1))
    print("cpu_s", round(time.time() - t0, 1))
    return g, ldf, ddf, sdf, df


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "embed":
        embed_main(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "r3c":
        import pandas as pd
        pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 80)
        for x in r3c():
            print(x.round(2).to_string())
    else:
        r = run()
        print(r["meta"])
        print(r["bake"].to_string())
        print(r["ldf"].to_string())
