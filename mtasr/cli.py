"""Command line entry point: python -m mtasr.cli {prepare,run,eval} ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import mtasr  # noqa: F401  (sets up CUDA libs for ctranslate2 before anything else)
from . import data
from .data import PROJECT_ROOT

log = logging.getLogger("mtasr")

DEFAULT_CFG = {
    "diarizer": {"name": "funasr_campplus", "kwargs": {}},
    "asr": {"name": "paraformer", "kwargs": {}},
    "separator": {"name": "none", "kwargs": {}},
    "num_speakers": "auto",
    "segments": {"max_gap": 0.5, "max_len": 30.0, "min_len": 0.2},
    # post-diarization enhancement (mtasr/enhance.py); name: none | overlap_ss | tse
    "enhance": {"name": "none", "separator": "mossformer2_ss16k", "tse": "ss_select",
                "primary_source": "mixture", "new_speakers": True, "tau_known": 0.35,
                "tau_new": 0.25, "min_active_s": 0.5, "min_rms_ratio": 0.1, "new_min_dur": 10.0,
                "margin": 0.25, "beat_owner": False,
                "embedder": "campplus_zh", "tse_primary": "mixture", "tse_discriminative": False},  # tse_overlap: see enhance.py
    "out": "results",
}


def load_cfg(path):
    import copy
    cfg = copy.deepcopy(DEFAULT_CFG)
    if path:
        import yaml
        user = yaml.safe_load(Path(path).read_text("utf-8")) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


# ------------------------------------------------------------------ prepare
def cmd_prepare(args):
    recs = data.discover()
    print(f"{'recording':<16}{'raw':<8}{'dur(s)':>8}  {'#spk':>4} {'#utt':>5}  per-speaker utterances")
    for r in recs:
        t0 = time.time()
        data.resample_16k(r.raw_wav, r.wav16, force=args.force)
        import soundfile as sf
        info = sf.info(str(r.wav16))
        if r.textgrid is None:
            print(f"{r.key:<16}{r.raw_wav.name:<8}{info.duration:8.1f}  (no TextGrid)")
            continue
        d = data.save_reference(r)
        per = ", ".join(f"{k} {v}" for k, v in d["speakers"].items())
        print(f"{r.key:<16}{r.raw_wav.name:<8}{info.duration:8.1f}  {len(d['speakers']):>4} "
              f"{len(d['utterances']):>5}  {per}")
    print(f"16 kHz wavs: {data.WAV16_ROOT}\nreferences:  {data.REF_ROOT}")


# ------------------------------------------------------------------ run
def run_name(cfg, nspk_mode):
    e = cfg.get("enhance", {})
    if e.get("name", "none") == "none":
        n = f"{cfg['diarizer']['name']}__{cfg['asr']['name']}__{cfg['separator']['name']}"
        if cfg["diarizer"].get("kwargs", {}).get("separated_asr"):  # PixIT: ASR on separated sources
            n = f"{cfg['diarizer']['name']}__{cfg['asr']['name']}__{cfg['diarizer']['name']}-primary-separated"
    else:
        tag = e["name"]
        if e["name"] == "overlap_ss":
            tag += f"-{e['separator']}"
        else:
            tag += f"-{e['tse']}" + (f"-{e['separator']}" if e["tse"] == "ss_select" else "")
        if e.get("primary_source") == "separated":
            tag += "-primary-separated"
        if e["name"] == "overlap_ss" and not e.get("new_speakers", True):
            tag += "-nonew"
        if e.get("beat_owner"):
            tag += "-beatowner"
        if e.get("embedder", "campplus_zh") != "campplus_zh":
            tag += f"-{e['embedder']}"
        if e.get("tse_primary", "mixture") == "extracted":
            tag += "-primary-extracted"
        if e.get("tse_discriminative"):
            tag += "-disc"
        for k, short, dflt in (("tau_known", "tk", 0.35), ("tau_new", "tn", 0.25)):
            if float(e.get(k, dflt)) != dflt:
                tag += f"-{short}{e[k]:g}"
        n = f"{cfg['diarizer']['name']}__{cfg['asr']['name']}__{tag}"
    if str(nspk_mode) != "auto":
        n += f"__nspk-{nspk_mode}"
    return n


def cmd_run(args):
    from . import registry
    from .pipeline import run
    cfg = load_cfg(args.config)
    enh = cfg["enhance"]
    if args.enhance:
        enh["name"] = args.enhance
    for flag in ("tse", "embedder", "tse_primary", "primary_source", "tau_known", "tau_new", "min_active_s",
                 "min_rms_ratio", "new_min_dur", "margin"):
        v = getattr(args, flag)
        if v is not None:
            enh[flag] = v
    if args.new_speakers is not None:
        enh["new_speakers"] = args.new_speakers == "on"
    if args.tse_discriminative is not None:
        enh["tse_discriminative"] = args.tse_discriminative == "on"
    if args.beat_owner is not None:
        enh["beat_owner"] = args.beat_owner == "on"
    if enh["name"] != "none" and args.separator:
        # with enhancement, --separator names the SS backend used on each segment;
        # the file-level separator stays "none"
        enh["separator"] = args.separator
        args.separator = None
    for k in ("diarizer", "asr", "separator"):
        v = getattr(args, k)
        if v and v != cfg[k]["name"]:
            cfg[k] = {"name": v, "kwargs": {}}
    if enh["name"] == "none" and enh.get("primary_source") == "separated" and cfg["diarizer"]["name"] == "pixit":
        # joint diarization + separation: --primary-source separated = ASR on the separated sources
        cfg["diarizer"].setdefault("kwargs", {})["separated_asr"] = True
    nspk_mode = args.num_speakers or str(cfg.get("num_speakers", "auto"))
    out_root = Path(args.out or cfg.get("out", "results"))
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    rname = args.run_name or run_name(cfg, nspk_mode)
    run_dir = out_root / rname

    # inputs: list of (file_id, wav16, recording-or-None)
    jobs = []
    if args.all:
        for r in data.discover():
            if not r.wav16.exists():
                data.resample_16k(r.raw_wav, r.wav16)
            jobs.append((r.key, r.wav16, r))
    else:
        for a in args.inputs:
            r = data.find_recording(a)
            if r is not None:
                if not r.wav16.exists():
                    data.resample_16k(r.raw_wav, r.wav16)
                jobs.append((r.key, r.wav16, r))
            else:
                p = Path(a)
                jobs.append((p.stem, p, None))
    if not jobs:
        sys.exit("nothing to run: pass recording keys (e.g. 20260909-1_D1), wav paths, or --all")

    log.info("run %s on %d file(s); cfg=%s", rname, len(jobs), json.dumps(cfg, ensure_ascii=False))
    t0 = time.time()
    diarizer = registry.build("diarizer", cfg["diarizer"]["name"], **cfg["diarizer"].get("kwargs", {}))
    asr = registry.build("asr", cfg["asr"]["name"], **cfg["asr"].get("kwargs", {}))
    sep = registry.build("separator", cfg["separator"]["name"], **cfg["separator"].get("kwargs", {}))
    enhancer = None
    if enh["name"] != "none":
        from .enhance import Enhancer
        from .speaker.embedding import SpeakerEmbedder, get_embedder
        ename = enh.get("embedder", "campplus_zh")
        embedder = SpeakerEmbedder() if ename == "campplus_zh" else get_embedder(ename)
        if enh["name"] == "overlap_ss":
            backend = registry.build("separator", enh["separator"])
        elif enh["tse"] == "ss_select":
            backend = registry.build("tse", "ss_select", separator=enh["separator"], embedder=embedder)
        else:
            backend = registry.build("tse", enh["tse"])
        ekw = {k: v for k, v in enh.items() if k not in ("name", "separator", "tse", "embedder")}
        enhancer = Enhancer(enh["name"], backend, embedder=embedder, **ekw)
    log.info("models loaded in %.1fs", time.time() - t0)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(cfg, num_speakers=nspk_mode)
    if enh["name"] == "none":
        cfg_out.pop("enhance")  # baseline config.json unchanged
    (run_dir / "config.json").write_text(json.dumps(cfg_out, ensure_ascii=False, indent=1))

    for fid, wav, rec in jobs:
        if nspk_mode == "auto":
            nspk = None
        elif nspk_mode == "oracle":
            ref_path = rec.textgrid if rec else (Path(args.ref) if args.ref else None)
            if ref_path is None:
                sys.exit(f"--num-speakers oracle needs a reference for {fid}")
            nspk = len(data.parse_textgrid(ref_path))
        else:
            nspk = int(nspk_mode)
        meta = {"diarizer": cfg["diarizer"]["name"], "asr": cfg["asr"]["name"],
                "separator": cfg["separator"]["name"], "num_speakers_mode": nspk_mode,
                "ref": str(rec.ref_json) if rec else None}
        if enhancer is not None:
            meta["enhance"] = dict(enh)
            meta["run_name"] = rname
        run(str(wav), diarizer, asr, sep, run_dir / fid, num_speakers=nspk, file_id=fid,
            seg_cfg=cfg.get("segments"), meta=meta, enhancer=enhancer)
    log.info("run %s done in %.1fs -> %s", rname, time.time() - t0, run_dir)


# ------------------------------------------------------------------ eval
COLS = ["DER", "miss", "FA", "confusion", "n_ref_spk", "n_hyp_spk", "CER", "cpCER", "tcpCER",
        "CER_ovl", "CER_nonovl", "time_asr_s", "time_diarization_s", "time_enhance_s"]


def _ref_for(file_dir: Path):
    meta_p = file_dir / "run_meta.json"
    if meta_p.exists():
        m = json.loads(meta_p.read_text("utf-8"))
        if m.get("ref") and Path(m["ref"]).exists():
            d = json.loads(Path(m["ref"]).read_text("utf-8"))
            return [data.Utterance(**u) for u in d["utterances"]]
    r = data.find_recording(file_dir.name)
    return data.load_reference(r) if r else None


def cmd_eval(args):
    import pandas as pd
    from .evaluate import evaluate_dir
    out_root = Path(args.out or "results")
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    run_dirs = sorted(p for p in out_root.iterdir() if p.is_dir()) if args.all else [Path(p) for p in args.run_dirs]
    rows, ostats = [], {}
    for rd in run_dirs:
        for fd in sorted(p for p in rd.iterdir() if (p / "segments.json").exists()):
            ref = _ref_for(fd)
            if ref is None:
                log.warning("no reference for %s, skipped", fd)
                continue
            m = evaluate_dir(fd, ref)
            rows.append(dict(run=rd.name, file=fd.name, **{c: m.get(c) for c in COLS}))
            ostats[fd.name] = (m["ref_speech_s"], m["ref_overlap_s"], m["ref_overlap_pct"])
            log.info("%s/%s DER %.3f CER %.3f cpCER %.3f", rd.name, fd.name, m["DER"], m["CER"], m["cpCER"])
    if not rows:
        sys.exit("no run outputs found")
    df = pd.DataFrame(rows)
    out = []
    for run, g in df.groupby("run", sort=True):
        out.append(g)
        mean = g[COLS].mean(numeric_only=True).to_dict()
        out.append(pd.DataFrame([dict(run=run, file="MEAN", **mean)]))
    df = pd.concat(out, ignore_index=True)
    if args.all or not args.summary_name:
        csv_p, md_p = out_root / "summary.csv", out_root / "summary.md"
    else:
        csv_p, md_p = out_root / f"{args.summary_name}.csv", out_root / f"{args.summary_name}.md"
    df.to_csv(csv_p, index=False, float_format="%.4f")
    head = ["## Reference overlap statistics\n", "| file | speech (s) | overlapped (s) | overlap (%) |",
            "|---|---|---|---|"]
    head += [f"| {f} | {a:.1f} | {b:.1f} | {c:.1f} |" for f, (a, b, c) in sorted(ostats.items())]
    md = "\n".join(head) + "\n\n## Results\n\n" + to_markdown(df)
    md_p.write_text(md, "utf-8")
    print(md)
    print(f"\nwrote {csv_p} and {md_p}")


def to_markdown(df) -> str:
    pct = {"DER", "miss", "FA", "confusion", "CER", "cpCER", "tcpCER", "CER_ovl", "CER_nonovl"}
    head = ["run", "file"] + [c + (" (%)" if c in pct else "") for c in COLS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = [str(r["run"]), ("**MEAN**" if r["file"] == "MEAN" else str(r["file"]))]
        for c in COLS:
            v = r[c]
            if v is None or (isinstance(v, float) and v != v):
                cells.append("-")
            elif c in pct:
                cells.append(f"{100 * v:.2f}")
            elif c.startswith("n_"):
                cells.append(f"{v:.1f}" if r["file"] == "MEAN" else f"{int(v)}")
            else:
                cells.append(f"{v:.1f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    warnings.filterwarnings("ignore")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.handlers[:] = [h]
    log.setLevel(logging.INFO)
    log.propagate = False
    for noisy in ("modelscope", "funasr", "root", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(prog="python -m mtasr.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="resample to 16 kHz + parse TextGrids to data/refs/*.json")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="diarization + ASR")
    p.add_argument("inputs", nargs="*", help="recording keys like 20260909-1_D1 or 16 kHz wav paths")
    p.add_argument("--all", action="store_true", help="all recordings under ear1/")
    p.add_argument("--config", default=None, help="yaml config (e.g. configs/baseline.yaml)")
    p.add_argument("--diarizer"); p.add_argument("--asr"); p.add_argument("--separator")
    p.add_argument("--num-speakers", default=None, help="auto | oracle | N")
    p.add_argument("--ref", default=None, help="TextGrid for oracle speaker count of a raw wav input")
    p.add_argument("--out", default=None, help="results root (default results/)")
    p.add_argument("--run-name", default=None)
    g = p.add_argument_group("enhancement (SS / TSE after diarization, before ASR)")
    g.add_argument("--enhance", choices=["none", "overlap_ss", "tse", "tse_overlap"], default=None)
    g.add_argument("--embedder", default=None,
                   help="enrollment/attribution embedder (get_embedder name), default campplus_zh")
    g.add_argument("--tse-primary", choices=["mixture", "extracted"], default=None,
                   help="tse_overlap: owner of the exclusive segment keeps the mixture (default) "
                        "or uses its extracted stream inside overlap regions")
    g.add_argument("--tse-discriminative", choices=["on", "off"], default=None,
                   help="tse_overlap: also require cos(extracted, own enrollment) > cos to every "
                        "other active speaker's enrollment (default off)")
    g.add_argument("--tse", default=None, help="TSE backend for --enhance tse (ss_select | wesep)")
    g.add_argument("--primary-source", choices=["mixture", "separated"], default=None,
                   help="owner text from the original mixture (default) or the separated stream; "
                        "with --diarizer pixit and no --enhance: ASR on PixIT's separated sources")
    g.add_argument("--new-speakers", choices=["on", "off"], default=None,
                   help="overlap_ss: cluster unattributed streams into new speakers (default on)")
    g.add_argument("--beat-owner", choices=["on", "off"], default=None,
                   help="overlap_ss: attribute a secondary stream to a known speaker only if its "
                        "cosine to that speaker also exceeds its cosine to the owner (default off)")
    g.add_argument("--tau-known", type=float, default=None, help="default 0.35")
    g.add_argument("--tau-new", type=float, default=None, help="default 0.25")
    g.add_argument("--min-active-s", type=float, default=None, help="default 0.5")
    g.add_argument("--min-rms-ratio", type=float, default=None, help="default 0.1")
    g.add_argument("--new-min-dur", type=float, default=None, help="default 10 s")
    g.add_argument("--margin", type=float, default=None, help="segment cut margin, default 0.25 s")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("eval", help="compute metrics + summary")
    p.add_argument("run_dirs", nargs="*")
    p.add_argument("--all", action="store_true", help="every run under --out")
    p.add_argument("--out", default=None)
    p.add_argument("--summary-name", default=None)
    p.set_defaults(func=cmd_eval)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
