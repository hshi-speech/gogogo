"""Phase 2 scoring helpers (the only Phase-2 module that reads references).

score(name, key, hyps)  -> metrics dict (cached by content hash under results/phase2/cache/scores)
score_systems(systems)  -> DataFrame over hyps/<system>/<rec>.jsonl
loso_select(...)        -> leave-one-session-out parameter selection
write_results(df, out, baseline, title, notes) -> results.{csv,md}
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .common import md_table, write_json
from .schema import (HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, load_reference,
                     recordings, split_recording)
from .score import score_hyps

P2 = RESULTS_ROOT / "phase2"
CACHE = P2 / "cache" / "scores"
ANCHOR = "moss_transcribe_diarize"
KEEP = ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "n_hyp_spk", "n_ref_spk",
        "CER", "CER_ovl", "CER_nonovl", "missed_ref_speakers", "speaker_assignment"]
PCT = ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "CER", "CER_ovl", "CER_nonovl"]


def _sig(hyps):
    h = hashlib.sha1()
    for x in hyps:
        h.update(f"{x.speaker}|{x.start:.3f}|{x.end:.3f}|{x.text or ''}\n".encode())
    return h.hexdigest()


def score(name, key, hyps, fast=False):
    """fast=True: cpCER only (for grids); else the full metric set (cached)."""
    sig = _sig(hyps)
    p = CACHE / ("fast" if fast else "full") / f"{key}__{sig}.json"
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            pass
    if fast:
        from .. import evaluate as EV
        ref = [h.to_utterance() for h in load_reference(key)]
        segs = [h.to_segment() for h in hyps]
        cp = EV.compute_cpcer(ref, segs)
        m = {"cpCER": cp["cpCER"], "speaker_assignment": cp["speaker_assignment"]}
    elif len({h.speaker for h in hyps}) > 20:
        m = _score_many(key, hyps)
    else:
        full = score_hyps(load_reference(key), hyps)
        m = {k: full.get(k) for k in KEEP}
    write_json(p, m)
    return m


def _score_many(key, hyps):
    """> 20 hypothesis speakers (meeteval refuses): exact Hungarian cpCER (fusion.cpcer_hungarian);
    the speaker-independent metrics from mtasr.evaluate as usual."""
    from .. import evaluate as EV
    from .fusion import cpcer_hungarian
    ref = [h.to_utterance() for h in load_reference(key)]
    segs = [h.to_segment() for h in hyps]
    cp = cpcer_hungarian(ref, segs)
    n = EV.compute_cer(ref, [])["ref_chars"]
    m = {"cpCER": cp["cpCER"], "speaker_assignment": cp["speaker_assignment"],
         "n_hyp_spk": len({s.speaker for s in segs}), "n_ref_spk": len({u.speaker for u in ref}),
         "missed_ref_speakers": sorted(r for r, h in cp["speaker_assignment"].items() if h is None),
         "cpcer_backend": "hungarian(>20 spk)"}
    for k in ("sub", "ins", "del"):
        m[f"cpCER_{k}_rate"] = cp[f"cpCER_{k}"] / n
    m.update(EV.compute_der(ref, segs))
    m.update({k: v for k, v in EV.compute_cer(ref, segs).items() if k != "ref_chars"})
    m.update(EV.compute_cer_overlap(ref, segs))
    return {k: m.get(k) for k in KEEP + ["cpcer_backend"]}


def score_system(system, fast=False, root=HYPS_ROOT):
    rows = []
    for key in recordings():
        p = Path(root) / system / f"{key}.jsonl"
        if not p.exists():
            continue
        m = dict(score(system, key, read_jsonl(p), fast=fast))
        s, d = split_recording(key)
        m.update(system=system, session=s, device=d, recording=key)
        rows.append(m)
    return rows


def score_systems(systems, fast=False):
    import pandas as pd
    rows = []
    for s in systems:
        rows += score_system(s, fast=fast)
    return pd.DataFrame(rows)


def loso_select(grid_scores, sessions=SESSIONS):
    """grid_scores: {param: {session: cpCER}} for ONE device. For each held-out session pick the
    param with the lowest mean cpCER on the other sessions (ties -> first in grid order).
    Returns {session: (param, cpCER_on_heldout)} and the CV mean."""
    params = list(grid_scores)
    sel = {}
    for s in sessions:
        train = [t for t in sessions if t != s]
        best = min(params, key=lambda p: (sum(grid_scores[p][t] for t in train) / len(train), params.index(p)))
        sel[s] = (best, grid_scores[best][s])
    cv = sum(v[1] for v in sel.values()) / len(sel)
    return sel, cv


COLS = ["system", "session", "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER",
        "n_hyp_spk", "n_ref_spk", "CER_ovl", "CER_nonovl", "d_cpCER_vs_moss"]


def device_table(df, device, baseline=ANCHOR):
    import pandas as pd
    d = df[df.device == device].copy()
    base = {r.session: r.cpCER for r in d[d.system == baseline].itertuples()}
    d["d_cpCER_vs_moss"] = [r.cpCER - base.get(r.session, math.nan) for r in d.itertuples()]
    out = []
    order = [baseline] + sorted(s for s in d.system.unique() if s != baseline)
    for sysname in order:
        g = d[d.system == sysname].sort_values("session")
        if not len(g):
            continue
        for _, r in g.iterrows():
            out.append({c: r.get(c) for c in COLS})
        mean = {c: g[c].mean() for c in COLS if c not in ("system", "session")}
        mean.update(system=sysname, session="MEAN" if len(g) == len(SESSIONS) else f"MEAN ({len(g)}/3)")
        out.append(mean)
    t = pd.DataFrame(out, columns=COLS)
    for c in PCT + ["d_cpCER_vs_moss"]:
        if c in t:
            t[c] = t[c].astype(float) * 100
    return t


def write_results(df, out_dir, title, notes=(), baseline=ANCHOR, extra_md=()):
    import pandas as pd
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tabs = [device_table(df, dev, baseline).assign(device=dev) for dev in DEVICES]
    allt = pd.concat(tabs)
    allt.to_csv(out_dir / "results.csv", index=False)
    lines = [f"# {title}", ""] + list(notes) + [""]
    lines += ["All rates in %. d_cpCER_vs_moss = system cpCER - MOSS cpCER (pp; negative = better). "
              "MEAN = unweighted mean over the 3 sessions.", ""]
    for dev, t in zip(DEVICES, tabs):
        lines += [f"## {dev} — MEAN rows", "", md_table(t[t.session.astype(str).str.startswith("MEAN")]), ""]
    for dev, t in zip(DEVICES, tabs):
        lines += [f"## {dev} — all rows", "", md_table(t), ""]
    lines += list(extra_md)
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    return allt
