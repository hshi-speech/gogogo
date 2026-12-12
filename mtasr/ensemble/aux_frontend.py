"""Phase 2 R8-B: front-end views for the *auxiliary* components of the adopted pipeline (MOSS keeps the raw audio and
its fixed `moss__beam2` decode).  Pre-registration: results/phase2/asr_ens3/PREREG.md.

  B1  Nemotron-3 offline on a view (wpe10 / peaknorm) -> M3 + centroid labels, ovl80 dominance set, ROVER re-run
  B2  ERes2Net-aug segment embeddings from wpe10 crops in the centroid step only
  B3  FireRedASR2-AED + Qwen3-ASR voter crops from a view (wpe10 / peaknorm)

Each swap is a 2-config family {raw (= adopted best), swap}; rule as in PREREG.md.  Library code is used unchanged:
nemotron_run (only its wav loader is swapped, inside this process), diar_guided (M3 / chain / centroid), reattr2
(embedder, centroid step), asr_ens / asr_ens2 / asr_ens3 (sets, workers, voting, scoring).

    envs/nemotron_diar/venv/bin/python -m mtasr.ensemble.aux_frontend nemo-worker --view wpe10 --rec 20260909-1_D1
    .venv/bin/python -m mtasr.ensemble.aux_frontend nemo --view wpe10 peaknorm     # GPU, one recording / process
    .venv/bin/python -m mtasr.ensemble.aux_frontend embed --view wpe10             # GPU <= 2.5 GB
    .venv/bin/python -m mtasr.ensemble.aux_frontend voters --view wpe10 peaknorm   # B3 crops (GPU ~3 min / view)
    .venv/bin/python -m mtasr.ensemble.aux_frontend b1-extra --view wpe10 peaknorm # FR/QW on new ovl80 segments
    .venv/bin/python -m mtasr.ensemble.aux_frontend run                            # all families -> r8b.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
B1_VIEWS = ("wpe10", "peaknorm")
B2_VIEW = "wpe10"
B3_VIEWS = ("wpe10", "peaknorm")
PREFIX = "moss-auxfe"
M3C, M3 = "M3-diar+c0.05", "M3-diar"


# ===================================================================== B1: Nemotron on a view ====
def nemo_worker(view, rec):
    """Runs inside envs/nemotron_diar/venv: mtasr.diar.nemotron_run.main() with only its wav loader swapped."""
    import numpy as np
    import soundfile as sf
    from mtasr.diar import nemotron_run as N

    def load_view(r):
        sess, mic = r.rsplit("_", 1)
        wav, sr = sf.read(str(PROJ / "data" / "frontend" / view / sess / f"{mic}.wav"), dtype="float32", always_2d=False)
        assert sr == 16000, sr
        return wav.mean(1) if wav.ndim == 2 else wav

    N.load_wav16 = load_view
    sys.argv = ["nemotron_run", "--rec", rec, "--mode", "offline", "--model-name", f"nemotron3_{view}"]
    N.main()


def nemo(views):
    from .schema import recordings
    from . import clean_seg_asr as CS
    py = PROJ / "envs/nemotron_diar/venv/bin/python"
    for v in views:
        for r in recordings():
            if (PROJ / f"results/phase2/diar_guided/frames/nemotron3_{v}/{r}.npz").exists():
                continue
            CS.wait_gpu(4.0)
            subprocess.run([str(py), "-m", "mtasr.ensemble.aux_frontend", "nemo-worker", "--view", v, "--rec", r],
                           check=True, cwd=str(PROJ))


def _dg():
    from . import diar_guided as DG
    if DG.SEG != "moss__beam2":
        DG.set_segments("moss__beam2", {"beam2": "moss__beam2"})
    return DG


def b1_labels(view, key):
    DG = _dg()
    return DG.chain(f"nemotron3_{view}" if view else "nemotron3", "beam2", (M3C,), key)


def dominance(key, frames_dir):
    """asr_ens2.dominance with another Nemotron frame directory (same rule)."""
    import numpy as np
    from . import asr_ens as E
    z = np.load(frames_dir / f"{key}.npz")
    P, t0, hop = z["probs"] > 0.5, float(z["t0"]), float(z["hop"])
    single = P.sum(1) == 1
    out = []
    for h in E.load(E.ANCHOR, key):
        a, b = max(0, int(round((h.start - t0) / hop))), min(len(P), int(round((h.end - t0) / hop)))
        out.append(0.0 if b <= a else float((single[a:b, None] & P[a:b]).mean(0).max()))
    return out


def ovl_targets_view(key, view, thr=0.8, L=1.0):
    from . import asr_ens as E
    from . import clean_seg_asr as CS
    hs = E.load(E.ANCHOR, key)
    fl = CS.clean_flags(list(hs))
    dom = dominance(key, PROJ / f"results/phase2/diar_guided/frames/nemotron3_{view}")
    return [i for i, h in enumerate(hs) if not fl[i] and h.dur >= L and dom[i] >= thr]


def b1_extra_idx(key, view):
    from . import asr_ens2 as A
    raw = set(A.targets(key, "ovl80"))
    return [i for i in ovl_targets_view(key, view) if i not in raw]


def b1_extra(views):
    from . import asr_ens3 as X
    for v in views:
        for m in ("fireredasr2", "qwen3asr"):
            for k in X.RECS:
                X.run_worker(m, k, f"ovl80x-nemotron3_{v}", None, idx=b1_extra_idx(k, v))


def b1_texts(key, view):
    from . import asr_ens3 as X
    tx = X.set_texts(["FR", "QW"], key)
    ex = b1_extra_idx(key, view)
    for v, m in (("FR", "fireredasr2"), ("QW", "qwen3asr")):
        tx[v].update(X.cand(m, key, f"ovl80x-nemotron3_{view}", None, idx=ex))
    idx = X.A.targets(key, "clean") + ovl_targets_view(key, view)
    return tx, idx


# ===================================================================== B2: embeddings from a view ====
def emb_file(view, key):
    return PROJ / "results/phase2/aux_frontend/emb" / f"eres2net_aug_zh_{view}" / f"moss__beam2__{key}.npz"


def embed(view):
    """ERes2Net-aug per-segment embeddings of the moss__beam2 segments from view crops; same code path as
    reattr2_anchor.embed_aug (full + non-overlapped pieces, >= MIN_S), GPU capped at 2.5 GB."""
    import gc
    import numpy as np
    import torch
    from ..asr.base import load_audio, SR
    from . import reattr2 as R
    from . import reattr2_anchor as RA2
    from .reattribute import MIN_S, nonovl_pieces
    from .schema import HYPS_ROOT, read_jsonl, recordings, split_recording
    emb, times = None, {}
    for key in recordings():
        hyps = read_jsonl(HYPS_ROOT / "moss__beam2" / f"{key}.jsonl")
        sig = RA2._sig(hyps)
        p = emb_file(view, key)
        if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
            continue
        if emb is None:
            RA2._cap_gpu()
            emb = R.ERes2NetAugEmbedder(device="cuda", max_batch=4)
        sess, dev = split_recording(key)
        wav = load_audio(str(PROJ / "data/frontend" / view / sess / f"{dev}.wav"))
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
        ef, en = emb.embed(full_w), emb.embed(no_w)
        dt = time.time() - t0
        F = np.full((len(hyps), 192), np.nan, np.float32)
        Nn = np.full((len(hyps), 192), np.nan, np.float32)
        F[full_idx] = ef
        Nn[no_idx] = en
        ns = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, full=F, nonovl=Nn, nonovl_s=ns, sig=json.dumps(sig))
        times[key] = round(dt, 1)
        print(f"[auxfe-emb] {view} {key}: {len(full_idx)}/{len(no_idx)} in {dt:.1f}s", flush=True)
    if emb is not None:
        times["_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        del emb
        gc.collect(); torch.cuda.empty_cache()
    p = PROJ / "results/phase2/aux_frontend/emb" / f"eres2net_aug_zh_{view}" / "walltime.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(times)
    p.write_text(json.dumps(old, indent=1))


def b2_labels(view, key):
    """M3 (raw Nemotron, raw-embedding vestigial dissolve) then the adopted centroid step with view embeddings."""
    import numpy as np
    from . import reattr2 as R
    DG = _dg()
    lab = DG.chain("nemotron3", "beam2", (M3,), key)
    if view is None:
        E0, ns = R.seg_E("eres2net_aug_zh", key)
    else:
        z = np.load(emb_file(view, key), allow_pickle=False)
        E0, ns = z["nonovl"].astype(np.float32), z["nonovl_s"]
        assert np.allclose(ns, DG.nonovl_s(key))
    return R.step_centroid_fused([R.transform(E0, "raw")], ns, list(lab), "mean", 0.05)


# ===================================================================== B3: voter crops from a view ====
def voters(views):
    from . import asr_ens3 as X
    for v in views:
        for m in ("fireredasr2", "qwen3asr"):
            for s in ("clean", "ovl80"):
                for k in X.RECS:
                    X.run_worker(m, k, s, v)


# ===================================================================== families ====
def run():
    from collections import defaultdict
    from .common import write_json
    from . import asr_ens as E
    from . import asr_ens3 as X
    res, checks = {}, {}
    anchor_lab = {k: [h.speaker for h in E.load(E.ANCHOR, k)] for k in X.RECS}
    # reproduction checks with raw inputs
    checks["B1 raw M3+c labels == anchor"] = {k: sum(a != b for a, b in zip(b1_labels(None, k), anchor_lab[k])) for k in X.RECS}
    checks["B2 raw M3 + centroid == anchor"] = {k: sum(a != b for a, b in zip(b2_labels(None, k), anchor_lab[k])) for k in X.RECS}
    print(checks, flush=True)
    assert all(v == 0 for c in checks.values() for v in c.values()), checks
    raw = {k: list(E.load(X.ADOPTED, k)) for k in X.RECS}
    fams = {}
    for v in B1_VIEWS:
        per, info = {}, {}
        for k in X.RECS:
            lab = b1_labels(v, k)
            tx, idx = b1_texts(k, v)
            per[k] = X.build(k, tx, idx, X.ADOPTED_SPEC, "x", labels=lab, auxfe=f"b1-{v}")
            info[k] = dict(label_changes=sum(a != b for a, b in zip(lab, anchor_lab[k])),
                           n_ovl80=len(ovl_targets_view(k, v)), n_ovl80_raw=len(X.A.targets(k, "ovl80")),
                           n_extra=len(b1_extra_idx(k, v)))
        fams[f"{PREFIX}__b1-nemo-{v}"] = ({"raw": raw, f"nemo-{v}": per}, info)
    per, info = {}, {}
    for k in X.RECS:
        lab = b2_labels(B2_VIEW, k)
        per[k] = X.build(k, X.set_texts(["FR", "QW"], k), X.set_idx(k), X.ADOPTED_SPEC, "x", labels=lab, auxfe="b2")
        info[k] = dict(label_changes=sum(a != b for a, b in zip(lab, anchor_lab[k])))
    fams[f"{PREFIX}__b2-emb-{B2_VIEW}"] = ({"raw": raw, f"emb-{B2_VIEW}": per}, info)
    for v in B3_VIEWS:
        per, info = {}, {}
        for k in X.RECS:
            per[k] = X.build(k, X.set_texts(["FR", "QW"], k, v), X.set_idx(k), X.ADOPTED_SPEC, "x", auxfe=f"b3-{v}")
        fams[f"{PREFIX}__b3-voters-{v}"] = ({"raw": raw, f"voters-{v}": per}, info)
    for fam, (variants, info) in fams.items():
        res[fam] = X.run_family(fam, variants)
        res[fam]["info"] = info
        print(fam, res[fam]["sel"], flush=True)
    res["_checks"] = checks
    write_json(X.OUT / "r8b.json", res)
    # dev: B3 voter CER on the set per view; B1 Nemotron DER per view
    import pandas as pd
    dev = {}
    for v in B3_VIEWS:
        dev[f"voters-{v}"] = X.cer_table(X.seg_errors(("MOSS", "FR", "QW"), view=v), ["MOSS", "FR", "QW"])
    DG = _dg()
    der = DG.der_table(["nemotron3"] + [f"nemotron3_{v}" for v in B1_VIEWS])
    dev["der"] = der.to_dict("records")
    write_json(X.OUT / "r8b_dev.json", dev)


def report_lines(base, csv_rows, verdicts):
    import pandas as pd
    from .common import md_table
    from . import asr_ens3 as X
    p = X.OUT / "r8b.json"
    if not p.exists():
        return ["## R8-B — not run", ""]
    r = json.loads(p.read_text("utf-8"))
    dev = json.loads((X.OUT / "r8b_dev.json").read_text("utf-8"))
    L = ["## R8-B — front-ends for the auxiliary components only (MOSS keeps raw audio and the `moss__beam2` decode)", "",
         f"Reproduction checks with raw inputs (label mismatches per recording, must be 0): {r['_checks']}", ""]
    der = pd.DataFrame(dev["der"])
    der = der[der.system.str.startswith("nemotron3")]
    L += ["#### B1 dev: Nemotron-3 offline DER (collar 0.25, overlap scored) and speaker count per view (ORACLE/dev)", "",
          md_table(der[["recording", "system", "DER", "miss", "FA", "confusion", "n_spk", "n_spk_ge3pct", "n_ref_spk",
                        "ovl_recall", "ovl_precision"]]), ""]
    agg = der.groupby("system")[["DER", "miss", "FA", "confusion", "n_spk"]].mean().reset_index()
    L += ["Mean over the 6 recordings:", "", md_table(agg), ""]
    titles = {f"{PREFIX}__b1-nemo-wpe10": "B1a Nemotron-3 on wpe10", f"{PREFIX}__b1-nemo-peaknorm": "B1b Nemotron-3 on peaknorm",
              f"{PREFIX}__b2-emb-wpe10": "B2 ERes2Net-aug centroid embeddings from wpe10",
              f"{PREFIX}__b3-voters-wpe10": "B3a FireRed-AED + Qwen3 crops from wpe10",
              f"{PREFIX}__b3-voters-peaknorm": "B3b FireRed-AED + Qwen3 crops from peaknorm"}
    for fam, title in titles.items():
        if fam not in r:
            continue
        if r[fam].get("info") and any(r[fam]["info"].values()):
            L += [f"{title}: per-recording facts {json.dumps(r[fam]['info'])}", ""]
        verdicts["R8-B " + title] = X.family_tables(fam, r[fam], base, L, csv_rows, "R8-B " + title)
    for v in B3_VIEWS:
        t = pd.DataFrame(dev[f"voters-{v}"])
        L += [f"#### B3 dev: voter speaker-agnostic CER on the adopted set with {v} crops (ORACLE/dev; compare with the "
              "raw-crop R8-A table)", "", md_table(t[t.group.str.startswith("all") | t.group.str.contains("pooled")]), ""]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nemo-worker", "nemo", "embed", "voters", "b1-extra", "run"])
    ap.add_argument("--view", nargs="+", default=None)
    ap.add_argument("--rec", default=None)
    a = ap.parse_args()
    if a.cmd == "nemo-worker":
        nemo_worker(a.view[0], a.rec)
    elif a.cmd == "nemo":
        nemo(a.view or B1_VIEWS)
    elif a.cmd == "embed":
        embed((a.view or [B2_VIEW])[0])
    elif a.cmd == "voters":
        voters(a.view or B3_VIEWS)
    elif a.cmd == "b1-extra":
        b1_extra(a.view or B1_VIEWS)
    else:
        run()


if __name__ == "__main__":
    main()
