"""DEV-ONLY excerpt comparison: TagSpeech (linked excerpt JSON) vs hyps systems on the same window.

Reference utterances and hyp segments are kept if their midpoint lies in [start, start+dur) (same rule as
scripts/score_vibevoice_excerpt.py). Metrics via mtasr.ensemble.score.score_hyps. Reference-aware.

    .venv/bin/python scripts/score_tagspeech_excerpt.py --csv out.csv \
        results/tagspeech_asr__e2e_smoke/*_300_300s.linked.json --systems moss_transcribe_diarize ...
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtasr.ensemble.schema import HYPS_ROOT, Hyp, load_reference, read_jsonl, split_recording  # noqa: E402
from mtasr.ensemble.score import score_hyps  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=None)
ap.add_argument("--systems", nargs="*", default=["moss_transcribe_diarize"])
ap.add_argument("items", nargs="+", help="linked excerpt JSONs (or LABEL=path)")
a = ap.parse_args()
rows = []
for it in a.items:
    label, path = it.split("=", 1) if "=" in it else ("tagspeech", it)
    r = json.loads(Path(path).read_text("utf-8"))
    fid, t0 = r["file_id"], float(r["offset_s"])
    t1 = t0 + float(r["audio_dur_s"])
    sess, dev = split_recording(fid)
    inwin = lambda s, e: t0 <= (s + e) / 2 < t1
    ref = [h for h in load_reference(fid) if inwin(h.start, h.end)]
    cands = {label: [Hyp(sess, dev, str(s["speaker"]), float(s["start"]), float(s["end"]), s["text"],
                         s.get("confidence"), label, None) for s in r["segments"] if inwin(s["start"], s["end"])]}
    if "local_speaker" in (r["segments"][0] if r["segments"] else {}):
        cands[label + "(chunk-local spk)"] = [Hyp(sess, dev, s["local_speaker"], s["start"], s["end"], s["text"],
                                                  None, label, None) for s in r["segments"] if inwin(s["start"], s["end"])]
    for sysname in a.systems:
        cands[sysname] = [h for h in read_jsonl(HYPS_ROOT / sysname / f"{fid}.jsonl") if inwin(h.start, h.end)]
    for name, hyps in cands.items():
        try:
            m = score_hyps(ref, hyps)
        except RuntimeError as ex:  # meeteval refuses > ~20 hyp speakers (chunk-local labels)
            print(f"skip {name} {fid}: {str(ex).splitlines()[0]}")
            continue
        rows.append({"system": name, "file": fid, "window": f"{t0:.0f}-{t1:.0f}", "n_seg": len(hyps),
                     "n_chars": sum(len((h.text or "").replace(" ", "")) for h in hyps),
                     "n_ref_chars": sum(len((h.text or "").replace(" ", "")) for h in ref),
                     "n_hyp_spk": m.get("n_hyp_spk"), "n_ref_spk": m.get("n_ref_spk"),
                     "cpCER": round(100 * m["cpCER"], 2), "CER": round(100 * m["CER"], 2),
                     "CER_ovl": round(100 * m["CER_ovl"], 2) if m.get("CER_ovl") is not None else None,
                     "CER_nonovl": round(100 * m["CER_nonovl"], 2) if m.get("CER_nonovl") is not None else None,
                     "DER": round(100 * m["DER"], 2) if m.get("DER") is not None else None})
cols = list(rows[0])
print("DEV-ONLY (reference-aware excerpt scores)")
print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for row in rows:
    print("| " + " | ".join(str(row[c]) for c in cols) + " |")
if a.csv:
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
