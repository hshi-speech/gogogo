"""Frozen MOSS-Transcribe-Diarize on an arbitrary 16 kHz wav (front-end views, separated streams).

Runs in envs/moss/venv. Thin wrapper around mtasr.e2e.moss_transcribe (load_model, transcribe,
parse); greedy decoding with the official default prompt, whole file in one pass.

single:   envs/moss/venv/bin/python -m mtasr.e2e.moss_on_wav --wav W --session S --device D \
              --system-name NAME [--speaker-prefix s1_] [--frontend VIEW]
manifest: envs/moss/venv/bin/python -m mtasr.e2e.moss_on_wav --manifest M.jsonl
          (one JSON per line with keys wav, session, device, system_name[, speaker_prefix, frontend,
           out_name])
Outputs: hyps/<system_name>/<out_name or session_device>.jsonl (unified schema) and
         results/<system_name>/<out_name or session_device>/{raw_output.json,run_meta.json}.
Existing outputs are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.e2e.moss_transcribe import MODEL_ID, load_model, transcribe, parse  # noqa: E402

log = logging.getLogger("moss_on_wav")


def frontend_meta(wav: Path):
    """data/frontend/<view>/<session>/<device>[.sK].wav -> its <device>.meta.json (if any)."""
    dev = wav.name.split(".")[0]
    mp = wav.parent / f"{dev}.meta.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text())
            return {k: m.get(k) for k in ("view", "params", "source_audio", "proc_time_s", "xcorr_lag")}
        except Exception:
            return None
    return None


def gpu_free_gb():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return 1e9


def wait_for_gpu(need_gb, max_wait_s=6 * 3600):
    """Shared GPU: block until at least need_gb is free (other agents' jobs come and go)."""
    t0 = time.time()
    warned = False
    while need_gb > 0 and gpu_free_gb() < need_gb and time.time() - t0 < max_wait_s:
        if not warned:
            log.info("waiting for %.1f GB free GPU memory (now %.1f GB)", need_gb, gpu_free_gb())
            warned = True
        time.sleep(30)
    if warned:
        log.info("GPU wait %.0fs", time.time() - t0)


def run_job(model, processor, dtype, job, args, revision):
    import soundfile as sf
    import torch
    import transformers
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
    wav = Path(job["wav"]).resolve()
    session, dev, sysname = job["session"], job["device"], job["system_name"]
    prefix = job.get("speaker_prefix") or ""
    out_name = job.get("out_name") or f"{session}_{dev}"
    hpath = PROJECT_ROOT / "hyps" / sysname / f"{out_name}.jsonl"
    rdir = PROJECT_ROOT / "results" / sysname / out_name
    if hpath.exists() and (rdir / "run_meta.json").exists() and not args.force:
        log.info("skip (exists) %s", hpath)
        return
    info = sf.info(str(wav))
    assert info.samplerate == 16000 and info.channels == 1, (wav, info.samplerate, info.channels)
    dur = info.frames / info.samplerate
    prompt = args.prompt or DEFAULT_PROMPT
    # model weights are resident (~5 GB); the generate pass needs ~2-4 GB more on a 26 min file
    wait_for_gpu(args.need_gb_job)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = transcribe(model, processor, dtype, wav, prompt, args.max_new_tokens)
    wall = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 1e9
    segs = parse(res["text"], 0.0)
    hit = res["generated_tokens"] >= args.max_new_tokens
    log.info("%s/%s: %.1fs audio -> %d tokens, %d segs, %d spk, %.1fs wall, peak %.2f GB%s", sysname, out_name,
             dur, res["generated_tokens"], len(segs), len({s.speaker for s in segs}), wall, peak,
             " [HIT max_new_tokens]" if hit else "")
    fe = job.get("frontend") or frontend_meta(wav)
    decoding = {"do_sample": False, "num_beams": 1, "max_new_tokens": args.max_new_tokens,
                "attn_implementation": args.attn, "prompt": "default (official DEFAULT_PROMPT)"
                if args.prompt is None else prompt}
    rdir.mkdir(parents=True, exist_ok=True)
    raw = {"file_id": out_name, "audio": str(wav), "audio_dur_s": dur, "prompt_len": res["prompt_len"],
           "generated_tokens": res["generated_tokens"], "hit_max_new_tokens": hit, "wall_s": wall,
           "peak_vram_gb": peak, "raw_text": res["text"]}
    (rdir / "raw_output.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
    meta = {"system": sysname, "session": session, "device": dev, "audio": str(wav), "frontend": fe,
            "speaker_prefix": prefix, "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
            "chunking": "none (whole recording in one pass)", "decoding": decoding,
            "n_segments": len(segs), "n_hyp_speakers": len({s.speaker for s in segs}),
            "generated_tokens": res["generated_tokens"], "hit_max_new_tokens": hit,
            "audio_dur_s": round(dur, 2), "wall_time_s": round(wall, 2), "rtf": round(wall / dur, 4),
            "peak_vram_gb": round(peak, 2), "transformers": transformers.__version__, "torch": torch.__version__}
    (rdir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    prov = {"run_name": sysname, "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
            "chunk_s": 0, "decoding": decoding, "timestamp_source": "model", "audio": str(wav),
            "frontend": fe, "speaker_prefix": prefix}
    hpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = hpath.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for s in sorted(segs, key=lambda s: (s.start, s.end, s.speaker)):
            f.write(json.dumps({"session": session, "device": dev, "speaker": prefix + s.speaker,
                                "start": s.start, "end": s.end, "text": s.text, "confidence": None,
                                "system": sysname, "provenance": prov}, ensure_ascii=False) + "\n")
    tmp.replace(hpath)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav")
    ap.add_argument("--session")
    ap.add_argument("--device")
    ap.add_argument("--system-name")
    ap.add_argument("--speaker-prefix", default="")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-new-tokens", type=int, default=65536)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--revision", default="10304d926740cf5a5cee05a268086e3265197910",
                    help="pinned to the revision used by the hyps/moss_transcribe_diarize baseline")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--need-gb-load", type=float, default=9.0, help="free GPU GB required before loading")
    ap.add_argument("--need-gb-job", type=float, default=4.0, help="free GPU GB required before each file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.manifest:
        jobs = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    else:
        assert args.wav and args.session and args.device and args.system_name
        jobs = [{"wav": args.wav, "session": args.session, "device": args.device,
                 "system_name": args.system_name, "speaker_prefix": args.speaker_prefix,
                 "out_name": args.out_name}]
    todo = []
    for j in jobs:
        on = j.get("out_name") or f"{j['session']}_{j['device']}"
        if args.force or not ((PROJECT_ROOT / "hyps" / j["system_name"] / f"{on}.jsonl").exists()
                              and (PROJECT_ROOT / "results" / j["system_name"] / on / "run_meta.json").exists()):
            todo.append(j)
    log.info("%d jobs, %d to run", len(jobs), len(todo))
    if not todo:
        return
    revision = args.revision
    if revision is None:
        from mtasr.e2e.moss_transcribe import hf_revision
        revision = hf_revision(MODEL_ID)
    wait_for_gpu(args.need_gb_load)
    t0 = time.time()
    model, processor, dtype = load_model(args.dtype, args.attn, revision)
    log.info("model loaded in %.1fs (revision %s)", time.time() - t0, revision)
    for j in todo:
        try:
            run_job(model, processor, dtype, j, args, revision)
        except Exception:
            import traceback
            log.error("FAILED %s\n%s", j, traceback.format_exc())
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
