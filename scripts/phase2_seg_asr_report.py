"""B2 driver: segment fusion + scoring -> results/phase2/seg_asr/results.{csv,md}"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from mtasr.ensemble import seg_fusion as F, p2score as P
from mtasr.ensemble.common import md_table
from mtasr.ensemble.schema import HYPS_ROOT, read_jsonl, recordings

written, grid, cv, oracle_picks, cpu = F.main()
singles = [f"moss-seg__{a}" for a in F.ASRS]
main_sys = ["moss_transcribe_diarize"] + singles + ["moss-seg__rover4", "moss-seg__rover3", "moss-seg__agree_replace",
            "moss-seg__rover4-loso", "moss-seg__rover3-loso", "moss-seg__agree_replace-loso", "oracle__moss-seg__bestof4"]
df = P.score_systems(main_sys)

# similarity to MOSS / wall time
sims = []
for a in F.ASRS:
    for k in recordings():
        hs = read_jsonl(HYPS_ROOT / f"moss-seg__{a}" / f"{k}.jsonl")
        v = [h.provenance["sim_to_anchor"] for h in hs]
        sims.append({"asr": a, "recording": k, "mean_sim_to_moss": sum(v) / len(v),
                     "frac_sim<0.6": sum(x < 0.6 for x in v) / len(v),
                     "frac_empty": sum(not (h.text or "").strip() for h in hs) / len(hs)})
sims = pd.DataFrame(sims)
wt = json.loads((P.P2 / "seg_asr" / "walltime.json").read_text())
wt_rows = [{"asr": a, "load_s": v.get("_load_s"), "decode_s_total(6 rec)": round(sum(x for k, x in v.items() if not k.startswith("_")), 1)}
           for a, v in wt.items()]

cvt = cv.copy()
mm = {dev: df[(df.system == "moss_transcribe_diarize") & (df.device == dev)].cpCER.mean() * 100 for dev in ("D1", "R1")}
cvt["MOSS"] = cvt.device.map(mm)
cvt["delta"] = cvt["CV_mean_cpCER"] - cvt["MOSS"]
gm = grid.copy()
extra = ["## Leave-one-session-out selection (HONEST numbers; param chosen on the other 2 sessions, same device)", "",
         md_table(cvt), "",
         "## Full grid (in-sample; cpCER %, per session and mean)", "", md_table(gm), "",
         "## Cascade ASR vs MOSS text agreement (char similarity on normalised chars)", "",
         md_table(sims.groupby("asr")[["mean_sim_to_moss", "frac_sim<0.6", "frac_empty"]].mean().reset_index(), 3), "",
         "## Wall time (GPU, segment ASR over all anchor segments; crops batched for funasr models, sequential for Whisper)", "",
         md_table(pd.DataFrame(wt_rows), 1), "",
         f"Fusion + grid CPU time: {cpu:.0f} s.", "",
         "## ORACLE per-segment picks (reference-aware; analysis only)", "", md_table(oracle_picks), ""]
notes = ["All `moss-seg__*` systems reuse MOSS-Transcribe-Diarize segment boundaries and speaker labels; "
         "only the text differs, so DER / n_hyp_spk equal the MOSS row. Crops = mixture audio, 0.15 s padding.",
         "",
         "`moss-seg__rover4` / `rover3` / `agree_replace` are the task's DEFAULT parameters (MOSS weight 2.0; "
         "agree>0.8, disagree<0.6); `*-loso` are the leave-one-session-out composites (honest CV numbers). "
         "`oracle__moss-seg__bestof4` (ORACLE; prefixed `oracle__` so Phase-1 tooling flags and excludes it) uses the reference and are NOT deployable.",
         "",
         "ROVER output is normalised characters (punctuation dropped); this does not affect CER."]
P.write_results(df, P.P2 / "seg_asr", "Phase 2 B1/B2 — MOSS-guided segment ASR + per-segment fusion", notes, extra_md=extra)
print((P.P2 / "seg_asr" / "results.md").read_text()[:6000])
