"""Complementarity analysis (reference-aware ORACLES; device-separate, never pooled).

Windowing (shared by all oracles here):
  * Each system keeps its own global cpCER speaker mapping (ref speaker -> hyp speaker).
  * Each reference utterance is one window. To make every hypothesis character land in exactly
    one window, the windows of one reference speaker tile the time axis: a window extends to the
    midpoints of the gaps to that speaker's previous / next utterance (first/last extend to -inf/inf).
  * Hypothesis characters are spread uniformly over their segment span; characters of the hyp
    speaker mapped to ref speaker r are assigned to r's window containing their time.
  * Characters of hyp speakers not mapped to any ref speaker form one extra 'unassigned' bucket
    per system (counted as insertions in that system's cpCER).
  * Window errors = Levenshtein(ref window chars, hyp window chars).
Candidate selection: per window, pick the system with fewest errors (ties -> system with lower
recording cpCER); for the unassigned bucket pick the system with fewest unassigned characters.
The composite is re-scored with cpCER (mtasr.evaluate.compute_cpcer).

    python -m mtasr.ensemble.complementarity [--jobs 16]
"""
from __future__ import annotations

import argparse
import bisect
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import evaluate as EV
from ..segments import Segment
from ..textnorm import tokenize
from .common import (excluded_note, edit_distance, spread_chars, write_json, md_table, presence_note,
                     analysis_systems, short)
from .schema import (HYPS_ROOT, PHASE1_ROOT, DEVICES, SESSIONS, list_systems, read_jsonl,
                     load_reference, uses_reference)
from .score import SCORE_CACHE

CORRECT_THR = 0.2
LOOSE_THR = 0.5  # sensitivity check for the complementary-error Jaccard (0.2 saturates on this data)
CACHE = PHASE1_ROOT / "cache" / "complementarity"


# ------------------------------------------------------------------ windows
def build_windows(ref_hyps):
    """Return dict with per-utterance info and per-speaker tiling boundaries."""
    ref = sorted(ref_hyps, key=lambda h: (h.start, h.end))
    utts = []
    flags = EV.overlap_flags([h.to_utterance() for h in ref])
    for i, (h, f) in enumerate(zip(ref, flags)):
        utts.append({"i": i, "speaker": h.speaker, "start": h.start, "end": h.end,
                     "chars": tokenize(h.text), "ovl": bool(f)})
    by_spk = {}
    for u in utts:
        by_spk.setdefault(u["speaker"], []).append(u["i"])
    tiles = {}
    for spk, idx in by_spk.items():
        idx = sorted(idx, key=lambda i: (utts[i]["start"], utts[i]["end"]))
        lows = [-math.inf]
        for a, b in zip(idx[:-1], idx[1:]):
            lows.append(max((utts[a]["end"] + utts[b]["start"]) / 2, utts[a]["start"]))
        tiles[spk] = (lows, idx)
    return {"utts": utts, "tiles": tiles}


def system_windows(win, hyps, assign):
    """Assign a system's characters to windows. Returns (list of char-lists per window,
    {hyp_spk: [(t, c)]} unassigned)."""
    inv = {h: r for r, h in assign.items() if h is not None}
    per = [[] for _ in win["utts"]]
    unassigned = {}
    for h in sorted(hyps, key=lambda x: (x.start, x.end)):
        tc = spread_chars(h.start, h.end, h.text)
        r = inv.get(h.speaker)
        if r is None or r not in win["tiles"]:
            if tc:
                unassigned.setdefault(h.speaker, []).extend(tc)
            continue
        lows, idx = win["tiles"][r]
        for t, c in tc:
            k = bisect.bisect_right(lows, t) - 1
            per[idx[k]].append((t, c))
    chars = [[c for _, c in sorted(lst)] for lst in per]
    return chars, unassigned


def load_recording(key, systems):
    """Window data for one recording over the given systems (those with a hyps file)."""
    ref_hyps = load_reference(key)
    win = build_windows(ref_hyps)
    data = {}
    for s in systems:
        p = HYPS_ROOT / s / f"{key}.jsonl"
        c = SCORE_CACHE / s / f"{key}.json"
        if not p.exists() or not c.exists():
            continue
        sc = json.loads(c.read_text("utf-8"))
        hyps = read_jsonl(p)
        chars, unas = system_windows(win, hyps, sc["speaker_assignment"])
        errs = [edit_distance(u["chars"], ch) for u, ch in zip(win["utts"], chars)]
        data[s] = {"chars": chars, "errs": errs, "unassigned": unas, "cpCER": sc["cpCER"],
                   "assign": sc["speaker_assignment"], "fp": sc["_fp"],
                   "missed": sc["missed_ref_speakers"]}
    return {"key": key, "ref_hyps": ref_hyps, "win": win, "sys": data}


def select(rec, systems):
    """Per-window selection among `systems`. Returns (choice per window, unassigned-bucket system)."""
    order = sorted(systems, key=lambda s: rec["sys"][s]["cpCER"])
    E = np.array([rec["sys"][s]["errs"] for s in order])  # [S, W]
    choice = [order[j] for j in E.argmin(axis=0)]  # argmin returns first minimum -> tie-break by cpCER
    n_un = [sum(len(v) for v in rec["sys"][s]["unassigned"].values()) for s in order]
    return choice, order[int(np.argmin(n_un))]


def composite(rec, choice, un_sys):
    utts = rec["win"]["utts"]
    segs = []
    for u, s in zip(utts, choice):
        ch = rec["sys"][s]["chars"][u["i"]]
        if ch:
            segs.append(Segment(u["start"], u["end"], u["speaker"], "".join(ch)))
    for spk, tc in rec["sys"][un_sys]["unassigned"].items():
        segs.append(Segment(tc[0][0], tc[-1][0], f"UNASSIGNED_{spk}", "".join(c for _, c in tc)))
    return segs


def score_composite(rec, systems):
    choice, un_sys = select(rec, systems)
    ref = [h.to_utterance() for h in rec["ref_hyps"]]
    m = EV.compute_cpcer(ref, composite(rec, choice, un_sys))
    return {"cpCER": m["cpCER"], "sub": m["cpCER_sub"], "ins": m["cpCER_ins"], "del": m["cpCER_del"],
            "choice": choice, "unassigned_from": un_sys}


_RECS = {}


def _pair_task(args):
    key, a, b = args
    r = score_composite(_RECS[key], [a] if a == b else [a, b])
    return key, a, b, r["cpCER"]


# ------------------------------------------------------------------ analyses
def run_device(device, systems, jobs=16, out=PHASE1_ROOT):
    import pandas as pd
    keys = [f"{s}_{device}" for s in SESSIONS]
    recs = {k: load_recording(k, systems) for k in keys}
    present = {k: sorted(r["sys"]) for k, r in recs.items()}
    # systems present in all sessions of this device (pairwise needs complete coverage for a mean)
    full = [s for s in systems if all(s in present[k] for k in keys)]
    res = {"device": device, "systems": full,
           "partial_systems": sorted(set(systems) - set(full))}

    # --- best system per session oracle
    best = []
    for k in keys:
        cps = {s: recs[k]["sys"][s]["cpCER"] for s in full}
        w = min(cps, key=cps.get)
        best.append({"recording": k, "winner": w, "cpCER": cps[w] * 100})
    res["best_per_session"] = best
    res["best_per_session_mean"] = float(np.mean([b["cpCER"] for b in best]))
    mean_cp = {s: float(np.mean([recs[k]["sys"][s]["cpCER"] for k in keys])) * 100 for s in full}
    res["single_mean_cpCER"] = mean_cp

    # --- pairwise matrix (cached by fingerprints)
    cache_p = CACHE / f"pairwise_{device}.json"
    cache = json.loads(cache_p.read_text("utf-8")) if cache_p.exists() else {}
    todo, vals = [], {}
    for k in keys:
        for a, b in itertools.combinations_with_replacement(full, 2):
            ck = f"{k}|{a}|{b}"
            fp = [recs[k]["sys"][a]["fp"], recs[k]["sys"][b]["fp"]]
            if ck in cache and cache[ck]["fp"] == fp:
                vals[(k, a, b)] = cache[ck]["cpCER"]
            else:
                todo.append((k, a, b))
    if todo:
        global _RECS
        _RECS = recs
        with ProcessPoolExecutor(jobs) as ex:
            for k, a, b, v in ex.map(_pair_task, todo, chunksize=4):
                vals[(k, a, b)] = v
                cache[f"{k}|{a}|{b}"] = {"cpCER": v, "fp": [recs[k]["sys"][a]["fp"], recs[k]["sys"][b]["fp"]]}
        write_json(cache_p, cache)
    M = pd.DataFrame(index=full, columns=full, dtype=float)
    for a, b in itertools.combinations_with_replacement(full, 2):
        v = float(np.mean([vals[(k, a, b)] for k in keys])) * 100
        M.loc[a, b] = M.loc[b, a] = v
    res["pairwise"] = M
    diag_check = {s: (M.loc[s, s], mean_cp[s]) for s in full}
    res["diag_check"] = diag_check

    # --- all-system oracle
    allres = {k: score_composite(recs[k], full) for k in keys}
    res["all_oracle"] = {k: {kk: vv for kk, vv in v.items() if kk != "choice"} for k, v in allres.items()}
    res["all_oracle_mean"] = float(np.mean([v["cpCER"] for v in allres.values()])) * 100
    won, uniq, nwin = {s: 0 for s in full}, {s: 0 for s in full}, 0
    for k in keys:
        E = np.array([recs[k]["sys"][s]["errs"] for s in full])
        for j, s in enumerate(allres[k]["choice"]):
            won[s] += 1
            col = E[:, j]
            mins = np.flatnonzero(col == col.min())
            if len(mins) == 1:
                uniq[full[mins[0]]] += 1
        nwin += E.shape[1]
    res["windows_won"] = {s: won[s] / nwin for s in full}
    res["windows_won_strict"] = {s: uniq[s] / nwin for s in full}
    res["n_windows"] = nwin

    # --- uniquely correct / complementary errors / missing speakers
    uc_rows, wrong_sets = [], {s: set() for s in full}
    fam = {s: "__".join(s.split("__")[:2]) for s in full}
    by_one = {s: [0, 0] for s in full}
    by_one_fam = {}
    none_ct = [0, 0]
    none_ovl = [0, 0]
    n_utt_tot = [0, 0]
    for k in keys:
        utts = recs[k]["win"]["utts"]
        for u in utts:
            L = len(u["chars"])
            if L == 0:
                continue
            n_utt_tot[0] += 1
            n_utt_tot[1] += L
            ok = [s for s in full if recs[k]["sys"][s]["errs"][u["i"]] / L <= CORRECT_THR]
            for s in full:
                if s not in ok:
                    wrong_sets[s].add((k, u["i"], u["ovl"]))
            if len(ok) == 1:
                by_one[ok[0]][0] += 1
                by_one[ok[0]][1] += L
            fams = {fam[s] for s in ok}
            if len(fams) == 1:
                f = next(iter(fams))
                by_one_fam.setdefault(f, [0, 0])
                by_one_fam[f][0] += 1
                by_one_fam[f][1] += L
            if not ok:
                none_ct[0] += 1
                none_ct[1] += L
                if u["ovl"]:
                    none_ovl[0] += 1
                    none_ovl[1] += L
    res["wrong_sets"] = wrong_sets
    loose = {s: set() for s in full}
    for k in keys:
        for u in recs[k]["win"]["utts"]:
            L = len(u["chars"])
            for s in full:
                if L and recs[k]["sys"][s]["errs"][u["i"]] / L > LOOSE_THR:
                    loose[s].add((k, u["i"], u["ovl"]))
    res["wrong_sets_loose"] = loose
    ovh = {}
    for s in full:
        w = sum(sum(recs[k]["sys"][s]["errs"]) + sum(len(v) for v in recs[k]["sys"][s]["unassigned"].values())
                for k in keys)
        c = sum(json.loads((SCORE_CACHE / s / f"{k}.json").read_text("utf-8"))["cpCER_errors"] for k in keys)
        ovh[s] = w / c if c else math.nan
    res["window_overhead"] = ovh
    res["utt_index"] = [(k, u["i"], u["ovl"], len(u["chars"])) for k in keys
                        for u in recs[k]["win"]["utts"] if u["chars"]]
    res["uniquely_correct"] = by_one
    res["uniquely_correct_family"] = by_one_fam
    res["correct_by_none"] = none_ct
    res["correct_by_none_ovl"] = none_ovl
    res["n_utt_scored"] = n_utt_tot
    n_ovl = sum(1 for k in keys for u in recs[k]["win"]["utts"] if u["ovl"] and u["chars"])
    res["n_utt_ovl"] = n_ovl
    res["wrong_rate"] = {s: {"all": len(wrong_sets[s]) / n_utt_tot[0],
                             "ovl": sum(1 for w in wrong_sets[s] if w[2]) / max(n_ovl, 1),
                             "nonovl": sum(1 for w in wrong_sets[s] if not w[2]) / max(n_utt_tot[0] - n_ovl, 1)}
                         for s in full}
    def jacc(ws):
        J = {sub: pd.DataFrame(index=full, columns=full, dtype=float) for sub in ("all", "ovl", "nonovl")}
        for a, b in itertools.product(full, full):
            for sub in J:
                A = {w for w in ws[a] if sub == "all" or w[2] == (sub == "ovl")}
                B = {w for w in ws[b] if sub == "all" or w[2] == (sub == "ovl")}
                J[sub].loc[a, b] = len(A & B) / len(A | B) if (A | B) else math.nan
        return J
    res["jaccard"] = jacc(wrong_sets)
    res["jaccard_loose"] = jacc(loose)
    miss = []
    for k in keys:
        refc = {}
        for u in recs[k]["win"]["utts"]:
            refc[u["speaker"]] = refc.get(u["speaker"], 0) + len(u["chars"])
        for s in present[k]:
            ms = recs[k]["sys"][s]["missed"]
            miss.append({"system": s, "recording": k, "n_missed": len(ms), "missed": " ".join(ms),
                         "missed_ref_chars": sum(refc[m] for m in ms),
                         "missed_ref_chars_pct": 100 * sum(refc[m] for m in ms) / sum(refc.values())})
    res["missing"] = pd.DataFrame(miss)
    return res


def heatmap(M, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(M)
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * n + 4), max(7, 0.5 * n + 3)))
    vals = M.values.astype(float)
    im = ax.imshow(vals, cmap="Blues_r", vmin=np.nanmin(vals), vmax=np.nanmax(vals))
    ax.set_xticks(range(n), [short(s) for s in M.columns], rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(n), [short(s) for s in M.index], fontsize=7)
    mid = (np.nanmin(vals) + np.nanmax(vals)) / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{vals[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white" if vals[i, j] < mid else "#1a1a1a")
    ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="mean cpCER (%)  [ORACLE]")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(res, all_systems, out=PHASE1_ROOT):
    import pandas as pd
    dev = res["device"]
    full = res["systems"]
    M = res["pairwise"]
    M.to_csv(out / f"pairwise_oracle_{dev}.csv")
    heatmap(M, f"Pairwise candidate-selection ORACLE, device {dev}: mean cpCER over "
               f"{len(SESSIONS)} sessions (diagonal = single system)", out / f"pairwise_oracle_{dev}.png")
    Ms = M.copy()
    Ms.index = [short(s) for s in M.index]
    Ms.columns = [short(s) for s in M.columns]
    excl = [s for s in all_systems if uses_reference(s)]
    best_pair = min(((M.loc[a, b], a, b) for a, b in itertools.combinations(full, 2)), default=None)
    lines = [f"# Pairwise reference-aware candidate-selection ORACLE — device {dev}", "",
             "**ORACLE**: uses the reference to pick, per reference-utterance window, the system "
             "with fewer character errors. Not achievable without the reference.", "",
             presence_note(all_systems), "",
             excluded_note(all_systems) + " "
             f"Systems lacking some session of {dev} (excluded): {res['partial_systems'] or 'none'}.", "",
             "Diagonal = single system re-composed from its own windows (sanity check vs independent "
             "cpCER: max |diff| = "
             f"{max(abs(a - b) for a, b in res['diag_check'].values()):.3f} pp).", ""]
    if best_pair:
        lines += [f"Best pair: `{best_pair[1]}` + `{best_pair[2]}` = {best_pair[0]:.2f} % (ORACLE).", ""]
    lines += ["Mean cpCER (%), rows/cols in the order below:", "",
              md_table(Ms.reset_index().rename(columns={"index": "system"}), 1)]
    (out / f"pairwise_oracle_{dev}.md").write_text("\n".join(lines) + "\n", "utf-8")
    pd.DataFrame(res["jaccard"]["all"]).to_csv(out / f"error_jaccard_all_{dev}.csv")
    pd.DataFrame(res["jaccard"]["ovl"]).to_csv(out / f"error_jaccard_ovl_{dev}.csv")
    pd.DataFrame(res["jaccard"]["nonovl"]).to_csv(out / f"error_jaccard_nonovl_{dev}.csv")
    res["missing"].to_csv(out / f"missing_speakers_{dev}.csv", index=False)
    summ = {k: v for k, v in res.items() if k not in ("pairwise", "jaccard", "missing", "wrong_sets", "utt_index", "wrong_sets_loose", "jaccard_loose")}
    write_json(out / f"complementarity_{dev}.json", summ)


def report(results, all_systems, out=PHASE1_ROOT):
    """results/phase1/complementarity.md (numbers only; the interpretation lives in docs/)."""
    import pandas as pd
    L = ["# Complementarity analysis (all ORACLE numbers use the reference)", "",
         presence_note(all_systems), "", excluded_note(all_systems), "",
         f"Window-level 'correct' = window CER <= {CORRECT_THR}. Devices are analysed separately.", ""]
    for res in results:
        dev, full = res["device"], res["systems"]
        L += [f"## Device {dev}", ""]
        L += ["### Best-system-per-session ORACLE", "",
              md_table(pd.DataFrame(res["best_per_session"])), "",
              f"Mean: **{res['best_per_session_mean']:.2f} %** (ORACLE). Best single system by mean: "
              f"`{min(res['single_mean_cpCER'], key=res['single_mean_cpCER'].get)}` = "
              f"{min(res['single_mean_cpCER'].values()):.2f} %.", ""]
        L += ["### All-system candidate-selection ORACLE", "",
              md_table(pd.DataFrame([{"recording": k, "cpCER": v["cpCER"] * 100, "S": v["sub"], "I": v["ins"],
                                      "D": v["del"], "unassigned bucket from": v["unassigned_from"]}
                                     for k, v in res["all_oracle"].items()])), "",
              f"Mean: **{res['all_oracle_mean']:.2f} %** (ORACLE over {len(full)} systems, {res['n_windows']} windows).", "",
              "Windows won (after tie-break by recording cpCER) and won strictly (fewer errors than every other system):", "",
              md_table(pd.DataFrame([{"system": s, "won_%": 100 * res["windows_won"][s],
                                      "won_strictly_%": 100 * res["windows_won_strict"][s],
                                      "single_mean_cpCER": res["single_mean_cpCER"][s]} for s in full])
                       .sort_values("won_%", ascending=False)), ""]
        n, c = res["n_utt_scored"]
        L += ["### Uniquely-correct speech", "",
              f"{n} reference utterances ({c} chars) with >=1 char. Correct by none: "
              f"**{res['correct_by_none'][0]} utt ({100*res['correct_by_none'][0]/n:.1f} %), "
              f"{res['correct_by_none'][1]} chars ({100*res['correct_by_none'][1]/c:.1f} %)**; of these overlapped: "
              f"{res['correct_by_none_ovl'][0]} utt / {res['correct_by_none_ovl'][1]} chars "
              f"(overlapped utterances total: {res['n_utt_ovl']}).", "",
              "Correct by exactly one system:", "",
              md_table(pd.DataFrame([{"system": s, "utts": v[0], "chars": v[1]} for s, v in res["uniquely_correct"].items()
                                     if v[0]]).sort_values("utts", ascending=False)) if any(v[0] for v in res["uniquely_correct"].values()) else "(none)", "",
              f"Total correct by exactly one system: {sum(v[0] for v in res['uniquely_correct'].values())} utt / "
              f"{sum(v[1] for v in res['uniquely_correct'].values())} chars.", "",
              "Correct by exactly one *family* (family = diarizer__asr prefix of the run name; variants of the "
              "same family are near-duplicates):", "",
              md_table(pd.DataFrame([{"family": f, "utts": v[0], "chars": v[1]} for f, v in res["uniquely_correct_family"].items()])
                       .sort_values("utts", ascending=False)) if res["uniquely_correct_family"] else "(none)", ""]
        mi = res["missing"]
        piv = mi.pivot(index="system", columns="recording", values="n_missed")
        pivc = mi.pivot(index="system", columns="recording", values="missed_ref_chars_pct")
        L += ["### Missing speakers (reference speakers with no cp-matched hypothesis speaker)", "",
              "Count of missed reference speakers:", "", md_table(piv.reset_index(), 0), "",
              "% of reference chars carried by missed speakers:", "", md_table(pivc.reset_index(), 1), ""]
        wr = pd.DataFrame([{"system": s, "wrong_all_%": 100 * v["all"], "wrong_ovl_%": 100 * v["ovl"],
                            "wrong_nonovl_%": 100 * v["nonovl"]} for s, v in res["wrong_rate"].items()])
        J = res["jaccard"]
        pairs = []
        for a, b in itertools.combinations(full, 2):
            pairs.append({"A": a, "B": b, "J_all": J["all"].loc[a, b], "J_ovl": J["ovl"].loc[a, b],
                          "J_nonovl": J["nonovl"].loc[a, b], "pair_oracle": res["pairwise"].loc[a, b]})
        P = pd.DataFrame(pairs)
        JL = res["jaccard_loose"]
        P["J_all@0.5"] = [JL["all"].loc[a, b] for a, b in zip(P.A, P.B)]
        P["J_ovl@0.5"] = [JL["ovl"].loc[a, b] for a, b in zip(P.A, P.B)]
        P["J_nonovl@0.5"] = [JL["nonovl"].loc[a, b] for a, b in zip(P.A, P.B)]
        ov = res["window_overhead"]
        L += ["### Windowing overhead (implementation limitation)", "",
              "Sum of window-level errors (+ unassigned chars) divided by the system's global cpCER errors. "
              "Values > 1 come from characters spread across window boundaries (one misplaced char = 1 deletion + "
              "1 insertion). Window-level counts — and hence 'correct'/'wrong' labels — are pessimistic by this "
              f"factor; composite cpCERs are re-scored globally and are not affected. Mean {np.mean(list(ov.values())):.3f}, "
              f"range {min(ov.values()):.3f}–{max(ov.values()):.3f}.", ""]
        L += ["### Complementary errors", "",
              "Share of reference utterances each system gets wrong (window CER > 0.2):", "", md_table(wr), "",
              f"Jaccard overlap of wrong-utterance sets over all {len(P)} pairs: mean all={P.J_all.mean():.3f}, "
              f"ovl={P.J_ovl.mean():.3f}, nonovl={P.J_nonovl.mean():.3f}. Sensitivity with wrong = window CER > {LOOSE_THR}: "
              f"all={P['J_all@0.5'].mean():.3f}, ovl={P['J_ovl@0.5'].mean():.3f}, nonovl={P['J_nonovl@0.5'].mean():.3f}. Full matrices (0.2): "
              f"`error_jaccard_{{all,ovl,nonovl}}_{dev}.csv`.", "",
              "10 most complementary pairs (lowest J_all):", "",
              md_table(P.sort_values("J_all").head(10), 3), ""]
    (out / "complementarity.md").write_text("\n".join(L) + "\n", "utf-8")


# ------------------------------------------------------------------ docs
MANUAL_MARK = "<!-- MANUAL NOTES BELOW (preserved on regeneration) -->"
DOC = Path(__file__).resolve().parents[2] / "docs" / "phase1_complementarity.md"


def is_e2e(system: str) -> bool:
    return "moss_transcribe_diarize" in system or "__e2e" in system or system.endswith("e2e")


def diarizer_family(system: str) -> str:
    if is_e2e(system):
        return "end-to-end"
    return system.split("__")[0]


def asr_family(system: str) -> str:
    if is_e2e(system):
        return "end-to-end"
    parts = system.split("__")
    return parts[1].split("-")[0] if len(parts) > 1 else "?"


def group_compare(res, groups: dict) -> list:
    """groups: {name: [systems]} (2 groups). Returns markdown lines with numbers only."""
    import pandas as pd
    (na, A), (nb, B) = list(groups.items())
    if not A or not B:
        return [f"Not computable: group `{na if not A else nb}` has no systems.", ""]
    J, wr, P = res["jaccard"], res["wrong_rate"], res["pairwise"]
    mi = res["missing"]

    def mean_j(X, Y, sub):
        v = [J[sub].loc[a, b] for a in X for b in Y if a != b]
        return float(np.nanmean(v)) if v else math.nan
    utt = res["utt_index"]
    allu = {(k, i): (o, L) for k, i, o, L in utt}
    correct = {s: set(allu) - {(k, i) for k, i, _ in res["wrong_sets"][s]} for s in A + B}
    cA = set().union(*[correct[s] for s in A])
    cB = set().union(*[correct[s] for s in B])

    def split(S):
        o = [x for x in S if allu[x][0]]
        return len(S), len(o), len(S) - len(o), sum(allu[x][1] for x in S)
    rows = []
    for name, G in ((na, A), (nb, B)):
        m = mi[mi.system.isin(G)]
        best = min(G, key=lambda s: res["single_mean_cpCER"][s])
        rows.append({"group": name, "n_systems": len(G), "best_system": best,
                     "best_cpCER": res["single_mean_cpCER"][best],
                     "wrong_ovl_% (mean)": 100 * np.mean([wr[s]["ovl"] for s in G]),
                     "wrong_nonovl_% (mean)": 100 * np.mean([wr[s]["nonovl"] for s in G]),
                     "missed_spk/rec (mean)": m.n_missed.mean(),
                     "missed_spk_chars_% (mean)": m.missed_ref_chars_pct.mean()})
    best_cross = min(((P.loc[a, b], a, b) for a in A for b in B), default=(math.nan, None, None))
    within = [(P.loc[a, b], a, b) for G in (A, B) for a, b in itertools.combinations(G, 2)]
    best_within = min(within, default=(math.nan, None, None))
    out = [md_table(pd.DataFrame(rows)), "",
           "| measure | all | overlapped utts | non-overlapped utts |", "|---|---|---|---|"]
    for lab, X, Y in ((f"Jaccard within `{na}`", A, A), (f"Jaccard within `{nb}`", B, B),
                      (f"Jaccard `{na}` x `{nb}`", A, B)):
        out.append(f"| {lab} (wrong = CER>{CORRECT_THR}) | {mean_j(X, Y, 'all'):.3f} | {mean_j(X, Y, 'ovl'):.3f} | {mean_j(X, Y, 'nonovl'):.3f} |")
    J = res["jaccard_loose"]
    for lab, X, Y in ((f"Jaccard within `{na}`", A, A), (f"Jaccard within `{nb}`", B, B),
                      (f"Jaccard `{na}` x `{nb}`", A, B)):
        out.append(f"| {lab} (wrong = CER>{LOOSE_THR}) | {mean_j(X, Y, 'all'):.3f} | {mean_j(X, Y, 'ovl'):.3f} | {mean_j(X, Y, 'nonovl'):.3f} |")
    J = res["jaccard"]
    oa, ob = split(cA - cB), split(cB - cA)
    out += ["", f"Utterances correct (window CER <= {CORRECT_THR}) by some `{na}` system and no `{nb}` system: "
            f"{oa[0]} ({oa[1]} overlapped / {oa[2]} non-overlapped, {oa[3]} chars); the reverse: {ob[0]} "
            f"({ob[1]} / {ob[2]}, {ob[3]} chars).", "",
            f"Best cross-group pair ORACLE: {best_cross[0]:.2f} % (`{best_cross[1]}` + `{best_cross[2]}`); "
            f"best within-group pair ORACLE: {best_within[0]:.2f} % (`{best_within[1]}` + `{best_within[2]}`).", ""]
    return out


def write_doc(results, all_systems):
    old = DOC.read_text("utf-8") if DOC.exists() else ""
    manual = old.split(MANUAL_MARK, 1)[1] if MANUAL_MARK in old else "\n"
    systems = results[0]["systems"]
    e2e = [s for s in systems if is_e2e(s)]
    L = ["# Phase 1 — complementarity of the systems", "",
         "*This file is regenerated by `python -m mtasr.ensemble.complementarity`; everything above the "
         "manual-notes marker is computed from the current hyps/. Every 'ORACLE' uses the reference.*", "",
         presence_note(all_systems), "", excluded_note(all_systems), "",
         "Detailed tables: `results/phase1/complementarity.md`, `pairwise_oracle_{D1,R1}.{md,csv,png}`, "
         "`error_jaccard_*`, `missing_speakers_*`.", "",
         "## Headline numbers (mean cpCER over the 3 sessions, %)", "",
         "| device | best single system | best-system-per-session ORACLE | best pair ORACLE | all-system ORACLE | correct by no system (utt / chars) |",
         "|---|---|---|---|---|---|"]
    for res in results:
        P = res["pairwise"]
        bp = min(((P.loc[a, b], a, b) for a, b in itertools.combinations(res["systems"], 2)))
        bs = min(res["single_mean_cpCER"], key=res["single_mean_cpCER"].get)
        n, c = res["n_utt_scored"]
        L.append(f"| {res['device']} | {res['single_mean_cpCER'][bs]:.2f} (`{bs}`) | {res['best_per_session_mean']:.2f} | "
                 f"{bp[0]:.2f} (`{short(bp[1])}` + `{short(bp[2])}`) | {res['all_oracle_mean']:.2f} | "
                 f"{100 * res['correct_by_none'][0] / n:.1f} % / {100 * res['correct_by_none'][1] / c:.1f} % |")
    L += ["", "## Do modular (diarize-then-ASR) and end-to-end systems make different errors?", ""]
    if not e2e:
        L += ["**Unavailable**: no end-to-end system (`moss_transcribe_diarize`) hypotheses were present when "
              "this file was generated, so this question cannot be answered yet. Re-run "
              "`bash scripts/phase1_run_all.sh` once `hyps/moss_transcribe_diarize/` exists; the comparison "
              "below is then filled in automatically. As a stand-in, the same comparison is shown between "
              "modular families (diarizer families and ASR families).", ""]
    for res in results:
        dev, systems = res["device"], res["systems"]
        L += [f"### Device {dev}", ""]
        if e2e:
            L += ["#### end-to-end vs modular", ""] + group_compare(
                res, {"end-to-end": e2e, "modular": [s for s in systems if not is_e2e(s)]})
        fams = sorted({diarizer_family(s) for s in systems})
        for f in fams:
            if f == "end-to-end":
                continue
            G = [s for s in systems if diarizer_family(s) == f]
            R = [s for s in systems if diarizer_family(s) != f and not is_e2e(s)]
            L += [f"#### diarizer family `{f}` vs other modular diarizers", ""] + group_compare(res, {f: G, "other": R})
        for f in sorted({asr_family(s) for s in systems} - {"end-to-end", "paraformer"}):
            G = [s for s in systems if asr_family(s) == f]
            R = [s for s in systems if asr_family(s) == "paraformer"]
            L += [f"#### ASR `{f}` vs ASR `paraformer`", ""] + group_compare(res, {f: G, "paraformer": R})
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L) + "\n" + MANUAL_MARK + manual, "utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)
    all_systems = list_systems()
    systems = analysis_systems(all_systems)
    results = []
    for dev in DEVICES:
        res = run_device(dev, systems, a.jobs)
        write_outputs(res, all_systems)
        results.append(res)
        print(f"[complementarity] {dev}: best single {min(res['single_mean_cpCER'].values()):.2f} | "
              f"best-per-session ORACLE {res['best_per_session_mean']:.2f} | all-system ORACLE "
              f"{res['all_oracle_mean']:.2f}")
    report(results, all_systems)
    write_doc(results, all_systems)


if __name__ == "__main__":
    main()
