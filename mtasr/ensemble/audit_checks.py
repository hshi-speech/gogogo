"""Phase 2 audit checks A / B / C (pre-registration: results/phase2/audit/PREREG.md).

  A  M3 small-speaker threshold sensitivity: diar_guided.m3 (config M3-diar+c0.05 on the beam2 anchor) with
     min_share in {1, 1.5, 2, 3, 5} %; module defaults untouched (min_share passed explicitly).          CPU
  B  Qwen3-ASR-1.7B with a reference-free per-recording term list as `context` on the clean + ovl80 sets,
     then a 2-config rover3w1.5-L1 family (clean / clean+dom80) in-sample + LOSO vs round-7.              GPU <= 8 GB
  C  MOSS-Transcribe-Diarize with "热词提示：<terms>" on one recording (beam 2), vs hyps/moss__beam2.      GPU ~ 10 GB

Decision code is reference-free and per recording; references are read only by p2score / mtasr.evaluate and by the
functions marked ORACLE/dev.

    .venv/bin/python -m mtasr.ensemble.audit_checks a
    .venv/bin/python -m mtasr.ensemble.audit_checks terms
    .venv/bin/python -m mtasr.ensemble.audit_checks b-gpu          # one recording per worker process
    .venv/bin/python -m mtasr.ensemble.audit_checks b
    .venv/bin/python -m mtasr.ensemble.audit_checks c-gpu          # waits for >= 12 GB free
    .venv/bin/python -m mtasr.ensemble.audit_checks c
    .venv/bin/python -m mtasr.ensemble.audit_checks report
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from ..textnorm import tokenize
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, recordings, split_recording

OUT = RESULTS_ROOT / "phase2" / "audit"
RECS = recordings()
SEGSYS = "moss__beam2"
STAGE3 = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
ROUND7 = "moss-asrens2__ovldom__B-dom80"
THRS = [0.01, 0.015, 0.02, 0.03, 0.05]
QCTX = "qwen3asr_ctx"
C_REC = "20260909-6_R1"
C_SYS = "moss__beam2-hw-audit"
C_RUN = "audit_moss_hotwords"


def mean_dev(d, dev):
    return float(np.mean([d[f"{s}_{dev}"] for s in SESSIONS]))


# ====================================================================================== A ====
def _ref_raster(key, T, t0, hop):
    from .schema import load_reference
    ref = load_reference(key)
    rspk = sorted({u.speaker for u in ref})
    R = np.zeros((T, len(rspk)), bool)
    chars = Counter()
    for u in ref:
        i0 = max(0, int(np.ceil((u.start - t0) / hop)))
        i1 = min(T, int(np.ceil((u.end - t0) / hop)))
        R[i0:i1, rspk.index(u.speaker)] = True
        chars[u.speaker] += len(tokenize(u.text or ""))
    return R, rspk, chars


def check_a():
    import pandas as pd
    from . import diar_guided as DG
    from . import p2score as P
    DG.set_segments(SEGSYS, {"beam2": SEGSYS})
    rows, spk_rows, ref_rows = [], [], []
    for key in RECS:
        segs = DG.anchor(key)
        base = list(DG.anchor_labels("beam2", key))
        adopted = [h.speaker for h in read_jsonl(HYPS_ROOT / STAGE3 / f"{key}.jsonl")]
        D = DG.diar("nemotron3", key)
        share = D.speech_share()
        labs = {}
        for thr in THRS:
            info = {}
            lab = DG.m3(key, "nemotron3", list(base), "diar", min_share=thr, post="c", info=info)
            labs[thr] = lab
            hyps = [h.replace(speaker=l, system=f"audit-m3thr{thr:g}") for h, l in zip(segs, lab)]
            write_jsonl(hyps, OUT / "m3thr" / f"t{thr:g}" / f"{key}.jsonl")
            m = P.score(f"audit-m3thr{thr:g}", key, hyps)
            kept = [D.speakers[k] for k, v in enumerate(share) if v >= thr]
            dropped = [D.speakers[k] for k, v in enumerate(share) if v < thr]
            rows.append(dict(recording=key, thr_pct=100 * thr, nemo_kept=len(kept), nemo_dropped=len(dropped),
                             dropped=",".join(dropped), action=info.get("action"), vestigial=",".join(info.get("vestigial", [])),
                             final_spk=len(set(lab)), cpCER=100 * m["cpCER"], DER=100 * m["DER"], CER=100 * m["CER"],
                             n_ref_spk=m["n_ref_spk"],
                             labels_diff_vs_thr3=None, identical_to_adopted=(lab == adopted) if thr == 0.03 else None))
        for r in rows[-len(THRS):]:
            r["labels_diff_vs_thr3"] = int(sum(a != b for a, b in zip(labs[r["thr_pct"] / 100], labs[0.03])))
        # dev / ORACLE: reference speakers and Nemotron speakers
        T = len(D.act)
        R, rspk, chars = _ref_raster(key, T, D.t0, D.hop)
        rt = R.sum(0) * D.hop
        tc = sum(chars.values()) or 1
        for j, r in enumerate(rspk):
            ref_rows.append(dict(recording=key, ref_spk=r, chars=chars[r], char_share_pct=100 * chars[r] / tc,
                                 speech_s=round(float(rt[j]), 1), time_share_pct=100 * rt[j] / max(rt.sum(), 1e-9)))
        W = D.act.T.astype(float) @ R.astype(float) * D.hop          # [K, nref] seconds
        for k, sp in enumerate(D.speakers):
            act = D.act[:, k].sum() * D.hop
            j = int(np.argmax(W[k])) if W.shape[1] else 0
            spk_rows.append(dict(recording=key, nemo_spk=sp, speech_share_pct=100 * share[k], active_s=round(float(act), 1),
                                 dom_ref=rspk[j] if len(rspk) else None,
                                 purity_pct=100 * W[k, j] / max(act, 1e-9),
                                 covers_ref_pct=100 * W[k, j] / max(rt[j], 1e-9),
                                 kept_at=",".join(f"{100 * t:g}" for t in THRS if share[k] >= t)))
    pd.DataFrame(rows).to_csv(OUT / "a_thresholds.csv", index=False)
    pd.DataFrame(spk_rows).to_csv(OUT / "a_nemotron_speakers.csv", index=False)
    pd.DataFrame(ref_rows).to_csv(OUT / "a_ref_speakers.csv", index=False)
    df = pd.DataFrame(rows)
    means = []
    for thr in THRS:
        g = df[df.thr_pct == 100 * thr]
        d = dict(zip(g.recording, g.cpCER))
        means.append(dict(thr_pct=100 * thr, D1=mean_dev(d, "D1"), R1=mean_dev(d, "R1"),
                          labels_diff_vs_thr3=int(g.labels_diff_vs_thr3.sum())))
    pd.DataFrame(means).to_csv(OUT / "a_means.csv", index=False)
    print(df.to_string()); print(pd.DataFrame(means).to_string())


# ================================================================================ terms ====
def common_words(n=20000):
    import jieba
    p = Path(jieba.__file__).parent / "dict.txt"
    ent = []
    for line in p.read_text("utf-8").splitlines():
        f = line.split()
        if len(f) >= 2:
            ent.append((f[0], int(f[1])))
    ent.sort(key=lambda x: -x[1])
    return {w for w, _ in ent[:n]}


def _cjk(s):
    return all("一" <= c <= "鿿" for c in s)


def term_list(key, n=30, common=None):
    """Reference-free: top-n frequent 2-4-char CJK jieba tokens of MOSS beam2's own text not in the common list."""
    import jieba
    common = common if common is not None else common_words()
    text = "".join(unicodedata.normalize("NFKC", h.text or "") for h in read_jsonl(HYPS_ROOT / SEGSYS / f"{key}.jsonl"))
    cnt, first = Counter(), {}
    for i, w in enumerate(jieba.lcut(text, HMM=True)):
        if 2 <= len(w) <= 4 and _cjk(w) and w not in common:
            cnt[w] += 1
            first.setdefault(w, i)
    cand = sorted([w for w, c in cnt.items() if c >= 2], key=lambda w: (-cnt[w], first[w]))
    return [(w, cnt[w]) for w in cand[:n]]


def terms():
    common = common_words()
    out = {k: term_list(k, common=common) for k in RECS}
    write_json(OUT / "terms.json", out)
    for k, v in out.items():
        print(k, "，".join(w for w, _ in v))
    return out


def load_terms(key):
    return [w for w, _ in json.loads((OUT / "terms.json").read_text("utf-8"))[key]]


# ================================================================================== B GPU ====
def run_qwen_ctx(key, sset):
    from . import asr_ens2 as A2
    from . import asr_ens as E
    from . import clean_seg_asr as CS
    if A2.cached(QCTX, key, sset):
        print(f"[audit] {QCTX} {key} {sset}: cached", flush=True)
        return
    cfg = CS.MODELS["qwen3asr"]
    hs = E.load(A2.ANCHOR, key)
    sess, dev = split_recording(key)
    wav = str(WAV16_ROOT / sess / f"{dev}.wav")
    idx = A2.targets(key, sset)
    tmp = A2.BCACHE / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{QCTX}-{sset}-{key}-in.json", tmp / f"{QCTX}-{sset}-{key}-out.json"
    inp.write_text(json.dumps({"pad": A2.PAD, "items": [{"id": str(i), "wav": wav, "start": hs[i].start,
                                                          "end": hs[i].end} for i in idx]}), "utf-8")
    ctx = "，".join(load_terms(key))
    waited = CS.wait_gpu(9.0)
    mb, ma = E.WORKER_BATCH["qwen3asr"]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma), "--context", ctx]
    print("[audit] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(time.time() - t0, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"],
                rev=cfg["rev"], context=ctx)
    items = {it["id"]: {"text": it["text"], "confidence": it["confidence"]} for it in res["items"]}
    write_json(A2.cdir(QCTX, sset) / f"{key}.json", {"sig": A2.sig(key, sset), "items": items, "meta": meta, "pad": A2.PAD})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"model": QCTX, "key": key, "set": sset, "n_segs": len(items), **meta}, ensure_ascii=False) + "\n")


def b_gpu():
    for sset in ("clean", "ovl80"):
        for key in RECS:
            subprocess.run([sys.executable, "-m", "mtasr.ensemble.audit_checks", "b-one", key, sset], check=True,
                           cwd=str(PROJECT_ROOT))


# ============================================================================ B: scoring ====
def seg_cer_rows(sset):
    """ORACLE/dev: per segment edit distance to the reference chars in the segment's time window (R6-B def)."""
    from . import asr_ens2 as A2
    from . import asr_ens as E
    from . import clean_seg_asr as CS
    out = []
    for k in RECS:
        anc = E.load(A2.ANCHOR, k)
        idx = A2.targets(k, sset)
        tg = CS.seg_targets(k, [(anc[i].start, anc[i].end) for i in idx])
        sysx = {"MOSS": {i: anc[i].text or "" for i in idx}, "FR": A2.cand("fireredasr2", k, sset),
                "QW": A2.cand("qwen3asr", k, sset), "QWctx": A2.cand(QCTX, k, sset)}
        for i, t in zip(idx, tg):
            row = dict(set=sset, recording=k, session=split_recording(k)[0], device=split_recording(k)[1], i=i,
                       n_ref=len(t["target"]))
            for v, tx in sysx.items():
                row[v] = Levenshtein.distance(E.toks(tx[i]), t["target"])
            out.append(row)
    return out


def o_acc(rows):
    ch = sum(r["o_changed"] for r in rows)
    net = sum(r["o_net"] for r in rows)
    return dict(chars_changed=ch, o_net=net, o_improved=sum(r["o_improved"] for r in rows),
                o_worse=sum(r["o_worse"] for r in rows), O_acc=(ch - net) / (2 * ch) if ch else float("nan"))


def check_b():
    import pandas as pd
    from . import asr_ens2 as A2
    from . import asr_ens as E
    from . import clean_seg_asr as CS
    # dev: speaker-agnostic segment CER
    sc_rows = seg_cer_rows("clean") + seg_cer_rows("ovl80")
    df = pd.DataFrame(sc_rows)
    df.to_csv(OUT / "b_segcer_rows.csv", index=False)
    t = []
    for sset in ("clean", "ovl80"):
        d0 = df[df.set == sset]
        for grp, g in [*((f"{s}", d0[d0.session == s]) for s in SESSIONS), *((f"all {d}", d0[d0.device == d]) for d in DEVICES),
                       ("all pooled", d0)]:
            r = dict(set=sset, group=grp, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
            for v in ("MOSS", "FR", "QW", "QWctx"):
                r[v] = 100 * g[v].sum() / max(1, g.n_ref.sum())
            t.append(r)
    pd.DataFrame(t).to_csv(OUT / "b_segcer.csv", index=False)
    # family
    fam = "moss-audit__qwctx"
    variants = defaultdict(dict)
    var_noctx_clean = {}
    for k in RECS:
        anc = list(E.load(A2.ANCHOR, k))
        clean = E.b_targets(k)
        fr = {**A2.cand("fireredasr2", k, "clean"), **A2.cand("fireredasr2", k, "ovl80")}
        qc = {**A2.cand(QCTX, k, "clean"), **A2.cand(QCTX, k, "ovl80")}
        qw = {**A2.cand("qwen3asr", k, "clean"), **A2.cand("qwen3asr", k, "ovl80")}
        W = {"FR": 1.0, "QW": 1.0}
        new_c = A2.fuse(k, clean, {"FR": fr, "QW": qc}, 1.5, W, 1)
        variants["C1-ctx-clean"][k] = E.with_texts(anc, new_c, f"{fam}__C1-ctx-clean", audit="B-C1", qwen_context=True)
        ov = A2.ovl_targets(k, 0.8)
        new_o = {**new_c, **A2.fuse(k, ov, {"FR": fr, "QW": qc}, 1.5, W, 1)}
        variants["C2-ctx-clean+dom80"][k] = E.with_texts(anc, new_o, f"{fam}__C2-ctx-clean+dom80", audit="B-C2", qwen_context=True)
        # sanity: the no-context rebuild reproduces the adopted rover3w1.5-L1 and round-7 systems
        r6 = E.with_texts(anc, A2.fuse(k, clean, {"FR": fr, "QW": qw}, 1.5, W, 1), "x")
        r7 = E.with_texts(anc, {**A2.fuse(k, clean, {"FR": fr, "QW": qw}, 1.5, W, 1),
                                **A2.fuse(k, ov, {"FR": fr, "QW": qw}, 1.5, W, 1)}, "x")
        var_noctx_clean[k] = (sum(a.text != b.text for a, b in zip(E.load(A2.ADOPTED, k), r6)),
                              sum(a.text != b.text for a, b in zip(E.load(ROUND7, k), r7)))
    print("no-context rebuild mismatches (round-6, round-7):", var_noctx_clean, flush=True)
    assert all(v == (0, 0) for v in var_noctx_clean.values()), var_noctx_clean
    rows, grid, sel = E.evaluate_family(fam, dict(variants))
    # reference systems
    ref_sc = E.score_many([(s, k, list(E.load(s, k))) for s in (ROUND7, A2.ADOPTED, A2.ANCHOR) for k in RECS])
    base = {s: {k: 100 * ref_sc[(s, k)][0] for k in RECS} for s in (ROUND7, A2.ADOPTED, A2.ANCHOR)}
    # ORACLE precision (dev): changes vs the round-4 anchor, clean set only (C1 vs adopted round-6)
    orc = {}
    for name, per in (("FR+QW (round-6 rover3w1.5-L1)", {k: list(E.load(A2.ADOPTED, k)) for k in RECS}),
                      ("FR+QWctx (C1)", variants["C1-ctx-clean"])):
        orc[name] = o_acc([E.oracle_changes(k, list(E.load(A2.ANCHOR, k)), per[k]) for k in RECS])
    for name, per, b in (("FR+QW dom80 added (round-7 vs round-6)", {k: list(E.load(ROUND7, k)) for k in RECS}, A2.ADOPTED),
                         ("FR+QWctx dom80 added (C2 vs C1)", variants["C2-ctx-clean+dom80"], None)):
        orc[name] = o_acc([E.oracle_changes(k, list(E.load(b, k)) if b else variants["C1-ctx-clean"][k], per[k]) for k in RECS])
    write_json(OUT / "b.json", {"rows": rows, "grid": grid, "sel": sel, "base": base, "oracle": orc,
                                "rebuild_check": var_noctx_clean, "segcer": t})
    print(pd.DataFrame(t).round(2).to_string()); print(json.dumps(sel)); print(json.dumps(orc, indent=1))


# ======================================================================================= C ====
def c_gpu():
    from . import clean_seg_asr as CS
    tl = load_terms(C_REC) if (OUT / "terms.json").exists() else []
    hw = ", ".join(tl) if tl else "游戏语音聊天"
    waited = CS.wait_gpu(12.0)
    sess, dev = split_recording(C_REC)
    cmd = [str(PROJECT_ROOT / "envs/moss/venv/bin/python"), "-m", "mtasr.e2e.moss_transcribe", C_REC,
           "--run-name", C_RUN, "--out", str(OUT / "moss_hw"), "--hyps", str(OUT / "moss_hw" / "hyps"),
           "--system-name", C_SYS, "--num-beams", "2", "--max-new-tokens", "40000", "--dtype", "bf16",
           "--hotwords", hw]
    print(f"[audit] gpu wait {waited:.0f}s; " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def _overlap_matrix(a, b):
    """a, b: hyps lists -> (W[a_spk, b_spk] overlap seconds, a_spk, b_spk)."""
    sa, sb = sorted({h.speaker for h in a}), sorted({h.speaker for h in b})
    W = np.zeros((len(sa), len(sb)))
    bs = sorted(b, key=lambda h: h.start)
    for h in a:
        for g in bs:
            if g.start >= h.end:
                break
            o = min(h.end, g.end) - max(h.start, g.start)
            if o > 0:
                W[sa.index(h.speaker), sb.index(g.speaker)] += o
    return W, sa, sb


def check_c():
    from . import p2score as P
    from .diar_guided import hungarian
    new = read_jsonl(OUT / "moss_hw" / "hyps" / f"{C_REC}.jsonl")
    old = read_jsonl(HYPS_ROOT / SEGSYS / f"{C_REC}.jsonl")
    mn, mo = P.score(C_SYS, C_REC, new), P.score(SEGSYS, C_REC, old)
    W, sa, sb = _overlap_matrix(new, old)
    mp = hungarian(W, sa, sb)
    agree = sum(W[sa.index(x), sb.index(y)] for x, y in mp.items()) / max(W.sum(), 1e-9)
    an, ao = mn["speaker_assignment"], mo["speaker_assignment"]
    cp_cons = {r: (an.get(r), ao.get(r), mp.get(an.get(r)) == ao.get(r) if an.get(r) else None) for r in sorted(set(an) | set(ao))}
    res = dict(recording=C_REC, hotwords=", ".join(load_terms(C_REC)),
               new=dict(n_seg=len(new), n_spk=len({h.speaker for h in new}), **{k: mn.get(k) for k in ("cpCER", "CER", "DER", "n_hyp_spk", "n_ref_spk")}),
               beam2=dict(n_seg=len(old), n_spk=len({h.speaker for h in old}), **{k: mo.get(k) for k in ("cpCER", "CER", "DER", "n_hyp_spk", "n_ref_spk")}),
               label_map_new_to_beam2=mp, time_label_agreement=agree, cp_assignment=cp_cons,
               new_text_chars=sum(len(tokenize(h.text or "")) for h in new), beam2_text_chars=sum(len(tokenize(h.text or "")) for h in old),
               text_edit_vs_beam2=Levenshtein.distance("".join("".join(tokenize(h.text or "")) for h in sorted(new, key=lambda h: h.start)),
                                                       "".join("".join(tokenize(h.text or "")) for h in sorted(old, key=lambda h: h.start))))
    # how often do the hotwords occur in each decode (reference-free) and in the reference (dev)
    from .schema import load_reference
    rt = "".join(unicodedata.normalize("NFKC", u.text or "") for u in load_reference(C_REC))
    nt = "".join(unicodedata.normalize("NFKC", h.text or "") for h in new)
    ot = "".join(unicodedata.normalize("NFKC", h.text or "") for h in old)
    res["term_counts"] = {w: (ot.count(w), nt.count(w), rt.count(w)) for w in load_terms(C_REC)}
    write_json(OUT / "c.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "a":
        check_a()
    elif cmd == "terms":
        terms()
    elif cmd == "b-one":
        run_qwen_ctx(sys.argv[2], sys.argv[3])
    elif cmd == "b-gpu":
        b_gpu()
    elif cmd == "b":
        check_b()
    elif cmd == "c-gpu":
        c_gpu()
    elif cmd == "c":
        check_c()
    else:
        raise SystemExit(__doc__)
