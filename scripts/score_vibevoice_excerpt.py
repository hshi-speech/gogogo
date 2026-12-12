"""DEV-ONLY excerpt scorer for VibeVoice-ASR A/B tests (reference-aware; never used inside inference).

Scores excerpt outputs written by `mtasr.e2e.vibevoice_asr --excerpt START DUR` (results/<run>_smoke/
<file>_<start>_<dur>s.json) against the reference restricted to the same window: reference utterances
and hyp segments are kept if their midpoint lies inside [start, start+dur). Metrics via
mtasr.ensemble.score.score_hyps. Numbers are dev-only diagnostics for choosing decoding settings.

    .venv/bin/python scripts/score_vibevoice_excerpt.py [--csv out.csv] LABEL=path.json ...
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtasr.ensemble.schema import Hyp, load_reference, split_recording  # noqa: E402
from mtasr.ensemble.score import score_hyps  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=None)
ap.add_argument("items", nargs="+", help="LABEL=path/to/excerpt.json")
a = ap.parse_args()
rows = []
for it in a.items:
    label, path = it.split("=", 1)
    r = json.loads(Path(path).read_text("utf-8"))
    fid, t0 = r["file_id"], float(r["offset_s"])
    t1 = t0 + float(r["audio_dur_s"])
    sess, dev = split_recording(fid)
    inwin = lambda s, e: t0 <= (s + e) / 2 < t1
    ref = [h for h in load_reference(fid) if inwin(h.start, h.end)]
    hyps = [Hyp(sess, dev, str(s["speaker"]), float(s["start"]), float(s["end"]), s["text"], s.get("confidence"),
                "excerpt", None) for s in r["segments"] if inwin(float(s["start"]), float(s["end"]))]
    m = score_hyps(ref, hyps) if hyps else {"cpCER": 1.0, "CER": 1.0, "DER": 1.0, "n_hyp_spk": 0,
                                             "n_ref_spk": len({h.speaker for h in ref})}
    wins = r.get("windows", [])
    loops = sum(1 for w in wins if w.get("repetition_stop"))
    last_end = max((float(s["end"]) for s in r["segments"]), default=t0)
    rows.append({"label": label, "file": fid, "window": f"{t0:.0f}-{t1:.0f}", "tokens": r["generated_tokens"],
                 "passes": r.get("n_passes", len(wins)), "resumes": r.get("n_resumes", 0), "loop_events": loops,
                 "lost_audio_s": r.get("lost_audio_s", 0.0), "last_end_s": round(last_end, 1),
                 "n_seg": len(hyps), "n_hyp_spk": m.get("n_hyp_spk"), "n_ref_spk": m.get("n_ref_spk"),
                 "cpCER": round(100 * m["cpCER"], 2), "CER": round(100 * m["CER"], 2),
                 "DER": round(100 * m["DER"], 2) if "DER" in m else None,
                 "wall_s": round(r["wall_s"], 1), "peak_gb": round(r["peak_vram_gb"], 2)})
cols = list(rows[0])
print("DEV-ONLY (reference-aware excerpt scores)")
print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for row in rows:
    print("| " + " | ".join(str(row[c]) for c in cols) + " |")
if a.csv:
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
