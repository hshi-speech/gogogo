"""Score an explicit list of systems (hyps/<system>/<recording>.jsonl) against hyps/reference.

Only this module (and the scorer it calls, mtasr.ensemble.score.score_hyps) reads the references.

    .venv/bin/python -m mtasr.ensemble.score_systems SYS1 SYS2 ... --out results/phase2/moss_decoding

Writes <out>/results.csv (per-recording rows + per-device MEAN rows) and <out>/results.md
(per-device tables + cost table from results/<system>/run_meta.json when present).
Scores are cached in <out>/cache/scores/<system>/<recording>.json keyed on file size/mtime.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, DEVICES, SESSIONS, read_jsonl, load_reference, split_recording

OUT_DEFAULT = RESULTS_ROOT / "phase2" / "moss_decoding"
RECORDINGS = [f"{s}_{d}" for s in SESSIONS for d in DEVICES]
COLS = ["system", "device", "session", "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate",
        "DER", "n_hyp_spk", "n_ref_spk", "CER", "CER_ovl", "CER_nonovl", "tcpCER", "n_hyp_seg"]
PCT = ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "CER", "CER_ovl",
       "CER_nonovl", "tcpCER"]


def _fp(p: Path):
    st = p.stat()
    return [st.st_size, int(st.st_mtime_ns)]


def _task(args):
    system, key, cache_root = args
    from .score import score_hyps
    p = HYPS_ROOT / system / f"{key}.jsonl"
    cache = Path(cache_root) / system / f"{key}.json"
    fp = _fp(p) + _fp(HYPS_ROOT / "reference" / f"{key}.jsonl")
    if cache.exists():
        try:
            c = json.loads(cache.read_text("utf-8"))
            if c.get("_fp") == fp:
                return c
        except Exception:
            pass
    m = score_hyps(load_reference(key), read_jsonl(p))
    sess, dev = split_recording(key)
    m.update(system=system, session=sess, device=dev, recording=key, _fp=fp)
    write_json(cache, m)
    return m


def score_systems(systems, out=OUT_DEFAULT, jobs=12):
    import pandas as pd
    tasks = [(s, k, str(Path(out) / "cache" / "scores")) for s in systems for k in RECORDINGS
             if (HYPS_ROOT / s / f"{k}.jsonl").exists()]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_task, tasks))
    return pd.DataFrame(rows)


def table(df, systems):
    """Per-recording rows + per-device MEAN rows (rates in %)."""
    import pandas as pd
    out = []
    for dev in DEVICES:
        for s in systems:
            g = df[(df.system == s) & (df.device == dev)].sort_values("session")
            if not len(g):
                continue
            for _, r in g.iterrows():
                out.append({c: r.get(c) for c in COLS})
            mean = {c: g[c].mean() for c in COLS if c not in ("system", "device", "session")}
            n = len(g)
            mean.update(system=s, device=dev, session="MEAN" if n == len(SESSIONS) else f"MEAN ({n}/{len(SESSIONS)})")
            out.append(mean)
    t = pd.DataFrame(out, columns=COLS)
    for c in PCT:
        t[c] = t[c] * 100
    return t


def cost_table(systems):
    """wall s / peak VRAM / generated tokens per run from results/<system>/run_meta.json."""
    import pandas as pd
    rows = []
    for s in systems:
        p = RESULTS_ROOT / s / "run_meta.json"
        if not p.exists():
            continue
        try:
            files = json.loads(p.read_text("utf-8")).get("files", {})
        except Exception:
            continue
        if not files:
            continue
        rows.append({"system": s, "n_files": len(files),
                     "wall_s_total": sum(f.get("wall_time_s", 0) for f in files.values()),
                     "wall_gen_s": sum(f.get("wall_gen_s", 0) for f in files.values()),
                     "wall_conf_s": sum(f.get("wall_conf_s", 0) for f in files.values()),
                     "peak_vram_gb_max": max(f.get("peak_vram_gb", 0) for f in files.values()),
                     "peak_vram_gen_gb_max": max(f.get("peak_vram_gen_gb", 0) for f in files.values()),
                     "gen_tokens_total": sum(f.get("generated_tokens", 0) for f in files.values()),
                     "hit_max_new_tokens": sum(bool(f.get("hit_max_new_tokens")) for f in files.values()),
                     "mean_seg_conf": float(sum((f.get("mean_seg_conf") or 0) for f in files.values()) / len(files))})
    return pd.DataFrame(rows)


def write(df, systems, out=OUT_DEFAULT, extra_md=""):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = table(df, systems)
    t.to_csv(out / "results.csv", index=False)
    c = cost_table(systems)
    if len(c):
        c.to_csv(out / "cost.csv", index=False)
    lines = ["# MOSS decoding diversity / confidence / chunking / MOSS-family fusion", "",
             "All rates in % (cpCER S/I/D rates = count / reference chars). DER: collar 0.25 from the "
             "JSONL segments. Scores computed by mtasr.ensemble.score.score_hyps vs hyps/reference.", ""]
    for dev in DEVICES:
        m = t[(t.device == dev) & t.session.str.startswith("MEAN")]
        lines += [f"## {dev} — MEAN rows", "", md_table(m.drop(columns=["device"])), ""]
    lines += ["## Cost (GPU runs)", "", md_table(c) if len(c) else "(none)", ""]
    lines += [extra_md, "", "## All per-recording rows", "", md_table(t)]
    (out / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    return t, c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(argv)
    df = score_systems(a.systems, a.out, a.jobs)
    write(df, a.systems, a.out)
    print(f"[score_systems] {len(df)} rows -> {a.out}/results.md")


if __name__ == "__main__":
    main()
