"""Dev analysis (reference-aware, ORACLE) of diar_guided RTTMs: DER (mtasr.evaluate.compute_der =
pyannote.metrics, collar 0.25, overlap scored), miss / FA / confusion, hyp vs ref speaker count and
overlap recall = share of reference overlapped time (>= 2 ref speakers, 10 ms grid, no collar) where the
system has >= 2 speakers active. Also overlap precision (share of hyp >= 2-speaker time that is ref
overlap). MOSS-Transcribe-Diarize (hyps/moss_transcribe_diarize) is scored identically for comparison.

    .venv/bin/python -m mtasr.diar.nvidia_eval [--models nemotron3 nemotron3_stream diarizen_v2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import evaluate as EV
from ..segments import Segment
from ..ensemble.schema import load_reference, load_system, recordings

ROOT = Path(__file__).resolve().parents[2] / "results" / "phase2" / "diar_guided"
HOP = 0.01


def read_rttm(p: Path):
    out = []
    for line in p.read_text().splitlines():
        f = line.split()
        if f and f[0] == "SPEAKER":
            st, du = float(f[3]), float(f[4])
            out.append((st, st + du, f[7]))
    return out


def count_grid(items, T):
    """items (st, en, spk) -> [T] number of distinct active speakers per 10 ms frame."""
    spk = sorted({s for _, _, s in items})
    act = np.zeros((T, len(spk)), dtype=bool)
    idx = {s: i for i, s in enumerate(spk)}
    for st, en, s in items:
        a, b = int(round(st / HOP)), int(round(en / HOP))
        act[max(a, 0):min(b, T), idx[s]] = True
    return act.sum(1)


def eval_items(rec, ref_items, hyp_items):
    ref_utts = [h.to_utterance() for h in load_reference(rec)]
    segs = [Segment(st, en, spk) for st, en, spk in hyp_items]
    d = EV.compute_der(ref_utts, segs)
    T = int(np.ceil(max([e for _, e, _ in ref_items] + [e for _, e, _ in hyp_items]) / HOP)) + 1
    rc, hc = count_grid(ref_items, T), count_grid(hyp_items, T)
    ovl = rc >= 2
    hovl = hc >= 2
    return {"DER": 100 * d["DER"], "miss": 100 * d["miss"], "FA": 100 * d["FA"],
            "confusion": 100 * d["confusion"],
            "n_ref_spk": len({s for _, _, s in ref_items}), "n_hyp_spk": len({s for _, _, s in hyp_items}),
            "ref_ovl_s": ovl.sum() * HOP, "hyp_ovl_s": hovl.sum() * HOP,
            "ovl_recall": 100 * (ovl & hovl).sum() / max(ovl.sum(), 1),
            "ovl_precision": 100 * (ovl & hovl).sum() / max(hovl.sum(), 1),
            "ref_speech_s": d["ref_speech_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "nvidia_results.csv"))
    ap.add_argument("--sweep", nargs="*", default=[], help="models whose frames/*.npz are re-binarised at "
                    "--thresholds (dev/ORACLE sensitivity only; outputs are NOT tuned)")
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6])
    a = ap.parse_args()
    models = a.models or sorted(p.name for p in (ROOT / "rttm").iterdir() if p.is_dir())
    moss = load_system("moss_transcribe_diarize")
    rows = []
    for rec in recordings():
        ref_items = [(h.start, h.end, h.speaker) for h in load_reference(rec)]
        systems = {"moss_transcribe_diarize": [(h.start, h.end, h.speaker) for h in moss[rec]]}
        for m in models:
            p = ROOT / "rttm" / m / f"{rec}.rttm"
            if p.exists():
                systems[m] = read_rttm(p)
        for name, items in systems.items():
            r = eval_items(rec, ref_items, items)
            sess, dev = rec.rsplit("_", 1)
            rows.append({"system": name, "recording": rec, "session": sess, "device": dev,
                         "analysis": "dev/ORACLE", **r})
        for m in a.sweep:
            z = np.load(ROOT / "frames" / m / f"{rec}.npz")
            for th in a.thresholds:
                act = z["probs"] > th
                items = []
                for k, spk in enumerate(z["speakers"]):
                    d = np.diff(np.concatenate([[0], act[:, k].astype(np.int8), [0]]))
                    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
                    items += [(float(z["t0"]) + i * float(z["hop"]), float(z["t0"]) + j * float(z["hop"]), str(spk))
                              for i, j in zip(st, en)]
                r = eval_items(rec, ref_items, items)
                sess, dev = rec.rsplit("_", 1)
                rows.append({"system": f"{m}@thr{th:g}", "recording": rec, "session": sess, "device": dev,
                             "analysis": "dev/ORACLE threshold sensitivity", **r})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, float_format="%.3f")
    # device macro (unweighted mean over the 3 sessions, as in results/phase2/final)
    mac = df.groupby(["system", "device"])[["DER", "miss", "FA", "confusion", "ovl_recall", "ovl_precision"]] \
        .mean().reset_index()
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    print(mac.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
