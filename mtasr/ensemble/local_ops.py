"""Phase 2 round 1c: local speaker-aware operations (anchor A + candidate B, same device only).

Operations (reference-free; never read hyps/reference):
  INSERT    B segment parts not covered by A (same aligned speaker / any speaker), >= L s and >= k est.
            chars -> new A segment with B's proportionally cut text and the aligned A speaker.
            Variant "-new": unaligned B speakers are inserted as new A speakers (E2E / separated
            candidates only). Variant "-amax": many-to-one speaker alignment (argmax overlap).
  REASSIGN  A segment >= 1 s whose covering candidate(s) (>= 70% of its span) unanimously give another
            aligned speaker -> relabel; optional ERes2NetV2 centroid veto (reattribute.py embeddings).
  DEDUPE    cross-speaker echo: two A segments of different speakers overlapping >= 50% of the shorter
            one with identical (>= 2 chars) or contained (>= 6 chars) normalised text -> drop one.
Functions prefixed `oracle_` are reference-aware dev analysis (labelled ORACLE everywhere).
Scoring goes through p2score; LOSO with parameters shared across D1/R1 (reattr_sens.loso_shared).

    .venv/bin/python -m mtasr.ensemble.local_ops run       # build + score everything available
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..textnorm import tokenize
from .common import md_table, union, intersect_len, write_json
from .fusion import speaker_alignment
from .schema import HYPS_ROOT, SESSIONS, DEVICES, Hyp, read_jsonl, write_jsonl, recordings, load_reference
from . import p2score as P
from .reattribute import ANCHOR as MOSS, LONG_S, _norm
from .reattr_sens import BEST_NAME, get_E, loso_shared

OUT = P.P2 / "local_ops"
GRID_ROOT = OUT / "hyps_grid"   # per-config grid hyps (kept out of hyps/ to not bloat list_systems)
ANCHORS = {"best": BEST_NAME, "moss": MOSS}
CANDS = {  # system -> (abbr, kind)
    "doverlap-S1-exclusive__sensevoice__none": ("dovsv", "cascade"),
    "doverlap-S1-exclusive__paraformer__none": ("dovpf", "cascade"),
    "pyannote_community1_exclusive__paraformer__none": ("pyc1expf", "cascade"),
    "pyannote31__paraformer__none": ("py31pf", "cascade"),
    "vibevoice_asr": ("vv1trunc", "e2e"),          # v1: truncated by repetition loops on 4/6 recs
    "vibevoice_asr-v2": ("vv2", "e2e"),
    "vibevoice_asr-v2chunk600": ("vv2c600", "e2e"),
    "moss__fe-ss2-s1": ("ss2s1", "sep"),
    "moss__fe-ss2-s2": ("ss2s2", "sep"),
    "moss__fe-ss2-union": ("ss2u", "sep"),
    "moss__fe-ss2-linked": ("ss2l", "sep"),
    "moss__fe-ss2-mixlinked": ("ss2ml", "sep"),
}
CASC = [s for s, (_, k) in CANDS.items() if k == "cascade"]
INS_L = [0.5, 1.0, 2.0]
INS_K = [2, 4]
INS_RULE = ["same", "any", "same-nd0.3", "same-nd0.5"]   # same-nd*: added post hoc (round 1c)
REASG_GATES = ["none", "emb0", "emb05"]   # emb0: veto if cos(own) > cos(target); emb05: veto if > by 0.05
DEDUPE_DROP = ["short", "minor"]
_HC = {}


# --------------------------------------------------------------------------- helpers ----
def load(system, key):
    if (system, key) not in _HC:
        p = HYPS_ROOT / system / f"{key}.jsonl"
        _HC[(system, key)] = read_jsonl(p) if p.exists() else None
    return _HC[(system, key)]


def available(system):
    return all((HYPS_ROOT / system / f"{k}.jsonl").exists() for k in recordings())


def ntok(text):
    return len(tokenize(text or ""))


def ntxt(text):
    return "".join(tokenize(text or ""))


def diff(span, ivs):
    """[a, b] minus a sorted disjoint interval list -> pieces."""
    a, b = span
    out, cur = [], a
    for x, y in ivs:
        if y <= cur:
            continue
        if x >= b:
            break
        if x > cur:
            out.append((cur, min(x, b)))
        cur = max(cur, y)
        if cur >= b:
            break
    if cur < b:
        out.append((cur, b))
    return [(x, y) for x, y in out if y > x]


def ivs_diff(A, B):
    out = []
    for iv in A:
        out += diff(iv, B)
    return out


def ivs_len(A):
    return sum(b - a for a, b in A)


def cut_text(text, s, e, a, b):
    """Proportional character cut of raw text for the sub-span [a, b] of [s, e]."""
    n = len(text)
    d = e - s
    i0 = int(round(n * (a - s) / d))
    i1 = int(round(n * (b - s) / d))
    return text[max(0, i0):min(n, i1)]


def align(A, B, mode="hung"):
    """B speaker -> A speaker. hung = Hungarian one-to-one (fusion.speaker_alignment);
    amax = many-to-one argmax overlap, kept when >= 20% of the B speaker's speech time."""
    mp, tab = speaker_alignment(A, B)
    if mode == "amax":
        Bu = defaultdict(list)
        for h in B:
            Bu[h.speaker].append((h.start, h.end))
        mp = {}
        for o, row in tab.items():
            best = max(row, key=row.get) if row else None
            spk_t = ivs_len(union(Bu[o]))
            mp[o] = best if best is not None and row[best] > 0 and row[best] >= 0.2 * spk_t else None
    return mp, tab


def _mk(h, **kw):
    return h.replace(**kw)


# --------------------------------------------------------------------------- operations ----
def op_insert(A, B, L, k, rule, new_spk=False, amode="hung", gate=None, system="lo-ins", src=""):
    mp, _ = align(A, B, amode)
    by = defaultdict(list)
    for h in A:
        by[h.speaker].append((h.start, h.end))
    cov_spk = {s: union(v) for s, v in by.items()}
    cov_any = union([(h.start, h.end) for h in A])
    out = [h.replace(system=system) for h in A]
    log = []
    for b in sorted(B, key=lambda h: (h.start, h.end)):
        s = mp.get(b.speaker)
        if s is None:
            if not new_spk:
                continue
            s = f"N_{b.speaker}"
        n = ntok(b.text)
        d = b.end - b.start
        if n == 0 or d <= 0:
            continue
        cov = cov_any if rule == "any" else cov_spk.get(s, [])
        for a0, a1 in diff((b.start, b.end), cov):
            if a1 - a0 < L or n * (a1 - a0) / d < k:
                continue
            txt = cut_text(b.text or "", b.start, b.end, a0, a1)
            if ntok(txt) == 0:
                continue
            if rule.startswith("same-nd"):   # duplicate check vs A's text of other speakers nearby
                th = float(rule[7:])
                if dup_frac(txt, A, s, a0, a1) >= th:
                    continue
            if gate is not None and not gate(s, a0, a1):
                continue
            out.append(Hyp(b.session, b.device, s, round(a0, 3), round(a1, 3), txt, None, system,
                           {"op": "insert", "src_system": src, "src_speaker": b.speaker,
                            "src_span": [b.start, b.end]}))
            log.append({"op": "insert", "speaker": s, "from_speaker": b.speaker, "start": round(a0, 3),
                        "end": round(a1, 3), "chars": ntok(txt), "text": txt})
    out.sort(key=lambda h: (h.start, h.end))
    return out, log


def dup_frac(txt, A, s, a0, a1, pad=1.0):
    """Fraction of the piece's normalised chars found (multiset) in the text that A gives to OTHER
    speakers over [a0 - pad, a1 + pad] (A's segment text cut proportionally to that window)."""
    from collections import Counter
    loc = []
    for h in A:
        if h.speaker == s or h.end <= a0 - pad or h.start >= a1 + pad or h.end <= h.start:
            continue
        loc.append(cut_text(h.text or "", h.start, h.end, max(h.start, a0 - pad), min(h.end, a1 + pad)))
    p = Counter(tokenize(txt))
    q = Counter(tokenize("".join(loc)))
    n = sum(p.values())
    return sum((p & q).values()) / n if n else 0.0


def _moss_index(key):
    return {(round(h.start, 3), round(h.end, 3), h.text): i for i, h in enumerate(load(MOSS, key))}


def emb_scorer(key, A):
    """ERes2NetV2 non-overlapped embeddings of the MOSS segments (A's segments matched by span+text);
    centroids from A's labels. Returns f(i, target) -> (cos_own, cos_target) or None."""
    E, ns = get_E("eres", key)
    idx = _moss_index(key)
    mi = [idx.get((round(h.start, 3), round(h.end, 3), h.text)) for h in A]
    C = {}
    for spk in sorted({h.speaker for h in A}):
        use = [j for h, j in zip(A, mi) if h.speaker == spk and j is not None and not np.isnan(E[j]).any()]
        good = [j for j in use if ns[j] >= LONG_S]
        use = good or use
        if use:
            C[spk] = _norm(_norm(E[use]).mean(0))

    def f(i, tgt):
        j = mi[i]
        if j is None or np.isnan(E[j]).any() or A[i].speaker not in C or tgt not in C:
            return None
        e = _norm(E[j])
        return float(e @ C[A[i].speaker]), float(e @ C[tgt])
    return f


def op_reassign(A, cands, key, gate="none", min_dur=1.0, cover=0.7, min_cov=1, system="lo-reasg"):
    """cands: list of candidate hyps lists (same recording). Moves decided on A's original labels."""
    prepared = []
    for B in cands:
        mp, _ = align(A, B)
        bys = defaultdict(list)
        for h in B:
            bys[mp.get(h.speaker)].append((h.start, h.end))
        prepared.append(({s: union(v) for s, v in bys.items()}, union([(h.start, h.end) for h in B])))
    Aby = defaultdict(list)
    for h in A:
        Aby[h.speaker].append((h.start, h.end))
    Au = {s: union(v) for s, v in Aby.items()}
    ef = emb_scorer(key, A) if gate != "none" else None
    out, log = [], []
    for i, h in enumerate(A):
        d = h.end - h.start
        new = h.speaker
        if d >= min_dur:
            ops = []
            for per, anyu in prepared:
                if intersect_len([[h.start, h.end]], anyu) < cover * d:
                    continue
                sc = {s: intersect_len([[h.start, h.end]], u) for s, u in per.items()}
                ops.append(max(sc, key=sc.get))
            if len(ops) >= min_cov and len(set(ops)) == 1 and ops[0] is not None and ops[0] != h.speaker:
                t = ops[0]
                reason = "moved"
                if intersect_len([[h.start, h.end]], Au.get(t, [])) > 0.5 * d:
                    reason = "skip:target_already_speaking"
                elif ef is not None:
                    r = ef(i, t)
                    if r is not None and r[0] - r[1] > (0.0 if gate == "emb0" else 0.05):
                        reason = "skip:emb_veto"
                if reason == "moved":
                    new = t
                log.append({"op": "reassign" if reason == "moved" else reason, "speaker": t,
                            "from_speaker": h.speaker, "start": h.start, "end": h.end,
                            "chars": ntok(h.text), "text": h.text})
        prov = dict(h.provenance or {})
        if new != h.speaker:
            prov.update(op="reassign", orig_speaker_lo=h.speaker)
        out.append(h.replace(speaker=new, system=system, provenance=prov))
    return out, log


def op_dedupe(A, drop="short", system="lo-dedupe"):
    chars = defaultdict(int)
    for h in A:
        chars[h.speaker] += ntok(h.text)
    T = [ntxt(h.text) for h in A]
    order = sorted(range(len(A)), key=lambda i: A[i].start)
    removed = set()
    log = []
    for x, i in enumerate(order):
        for j in order[x + 1:]:
            if A[j].start >= A[i].end:
                break
            if i in removed or j in removed or A[i].speaker == A[j].speaker:
                continue
            ov = min(A[i].end, A[j].end) - max(A[i].start, A[j].start)
            if ov < 0.5 * min(A[i].end - A[i].start, A[j].end - A[j].start):
                continue
            ti, tj = T[i], T[j]
            short = min(len(ti), len(tj))
            echo = (ti == tj and short >= 2) or (short >= 6 and (ti in tj or tj in ti))
            if not echo:
                continue
            if drop == "short":
                v = i if (len(ti), A[i].end - A[i].start) < (len(tj), A[j].end - A[j].start) else j
            else:
                v = i if chars[A[i].speaker] < chars[A[j].speaker] else j
            keep = j if v == i else i
            removed.add(v)
            log.append({"op": "dedupe_remove", "speaker": A[v].speaker, "from_speaker": A[keep].speaker,
                        "start": A[v].start, "end": A[v].end, "chars": len(T[v]), "text": A[v].text})
    return [h.replace(system=system) for i, h in enumerate(A) if i not in removed], log


# --------------------------------------------------------------------------- ORACLE ----
def _ref_by_spk(key):
    R = defaultdict(list)
    for u in load_reference(key):
        R[u.speaker].append(u)
    return R


def oracle_assignment(key, A):
    """ORACLE: cpCER speaker mapping ref -> A speaker."""
    return P.score("lo-oracle", key, A, fast=True)["speaker_assignment"]


def oracle_gate(key, A):
    """ORACLE gate for INSERT: keep a piece of aligned speaker s only if >= 50% of it is reference
    speech of the reference speaker that the cpCER mapping assigns to s."""
    asg = oracle_assignment(key, A)
    inv = {h: r for r, h in asg.items() if h is not None}
    R = {r: union([(u.start, u.end) for u in us]) for r, us in _ref_by_spk(key).items()}

    def g(s, a0, a1):
        r = inv.get(s)
        return r is not None and intersect_len([[a0, a1]], R[r]) >= 0.5 * (a1 - a0)
    return g


def _chars_in(us, ivs):
    """Number of reference chars (spread uniformly over each utterance) whose time falls in ivs."""
    from .common import spread_chars
    import bisect
    st = [a for a, _ in ivs]
    n = 0
    for u in us:
        for t, _ in spread_chars(u.start, u.end, u.text):
            p = bisect.bisect_right(st, t) - 1
            if p >= 0 and ivs[p][0] <= t < ivs[p][1]:
                n += 1
    return n


def oracle_recoverable(key, A, B, amode="hung"):
    """ORACLE: reference speech (per ref speaker, cpCER mapping of A) missing from A and the part of it
    that B covers (aligned to the same A speaker / any B segment)."""
    asg = oracle_assignment(key, A)
    mp, _ = align(A, B, amode)
    Aby, Bby = defaultdict(list), defaultdict(list)
    for h in A:
        Aby[h.speaker].append((h.start, h.end))
    for h in B:
        Bby[mp.get(h.speaker)].append((h.start, h.end))
    Aany = union([(h.start, h.end) for h in A])
    Bany = union([(h.start, h.end) for h in B])
    r = defaultdict(float)
    for spk, us in _ref_by_spk(key).items():
        Rr = union([(u.start, u.end) for u in us])
        a = asg.get(spk)
        miss_same = ivs_diff(Rr, union(Aby[a]) if a else [])
        miss_any = ivs_diff(Rr, Aany)
        bs = union(Bby[a]) if a else []
        rec_same = ivs_diff(miss_same, ivs_diff(miss_same, bs))          # miss_same ∩ B_same
        rec_same_any = ivs_diff(miss_same, ivs_diff(miss_same, Bany))     # miss_same ∩ B_any
        rec_any = ivs_diff(miss_any, ivs_diff(miss_any, Bany))            # miss_any ∩ B_any
        rec_any_same = ivs_diff(miss_any, ivs_diff(miss_any, bs))         # miss_any ∩ B_same
        r["ref_s"] += ivs_len(Rr)
        r["ref_chars"] += sum(ntok(u.text) for u in us)
        for name, iv in [("miss_same", miss_same), ("miss_any", miss_any), ("rec_same_by_Bsame", rec_same),
                         ("rec_same_by_Bany", rec_same_any), ("rec_any_by_Bany", rec_any),
                         ("rec_any_by_Bsame", rec_any_same)]:
            r[f"{name}_s"] += ivs_len(iv)
            r[f"{name}_chars"] += _chars_in(us, iv)
    return dict(r)


# --------------------------------------------------------------------------- grid driver ----
def ins_cfgs(kind):
    cfgs = []
    for L in INS_L:
        for k in INS_K:
            for rule in INS_RULE:
                cfgs.append(dict(L=L, k=k, rule=rule, new=False, amode="hung"))
    if kind in ("e2e", "sep"):
        for L in INS_L:
            for k in INS_K:
                for rule in INS_RULE:
                    cfgs.append(dict(L=L, k=k, rule=rule, new=True, amode="hung"))
                    cfgs.append(dict(L=L, k=k, rule=rule, new=False, amode="amax"))
    return cfgs


def ins_label(c):
    return f"L{c['L']:g}k{c['k']}-{c['rule']}" + ("-new" if c["new"] else "") + ("-amax" if c["amode"] == "amax" else "")


def _job(args):
    """One (op, anchor, cand, cfg, key) -> (cpCER, n_ops, op_chars, log)."""
    op, anc, cand, cfg, key, name, write, oracle = args
    A = load(ANCHORS[anc], key)
    if op == "ins":
        B = load(cand, key)
        gate = oracle_gate(key, A) if oracle else None
        H, log = op_insert(A, B, cfg["L"], cfg["k"], cfg["rule"], cfg["new"], cfg["amode"], gate, name, cand)
    elif op == "reasg":
        cs = CASC if cand == "casc4" else [cand]
        Bs = [load(c, key) for c in cs]
        H, log = op_reassign(A, Bs, key, cfg["gate"], min_cov=2 if cand == "casc4" else 1, system=name)
    elif op == "dedupe":
        H, log = op_dedupe(A, cfg["drop"], name)
    if write:
        write_jsonl(H, GRID_ROOT / name / f"{key}.jsonl")
    cp = P.score(name, key, H, fast=True)["cpCER"]
    done = [l for l in log if not l["op"].startswith("skip")]
    return cp, len(done), sum(l["chars"] for l in done), log


def run_grid(jobs, workers=24):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs, chunksize=4))


def chain(anc, key, sel, cand, name):
    """lo-all: dedupe -> reassign -> insert with the given configs (None = skip op)."""
    A = load(ANCHORS[anc], key)
    log = []
    if sel.get("dedupe"):
        A, l = op_dedupe(A, sel["dedupe"]["drop"], name)
        log += l
    if sel.get("reasg"):
        rc = sel["reasg_cand"]
        cs = CASC if rc == "casc4" else [rc]
        A, l = op_reassign(A, [load(c, key) for c in cs], key, sel["reasg"]["gate"],
                           min_cov=2 if rc == "casc4" else 1, system=name)
        log += l
    if sel.get("ins"):
        c = sel["ins"]
        A, l = op_insert(A, load(cand, key), c["L"], c["k"], c["rule"], c["new"], c["amode"], None, name, cand)
        log += l
    return [h.replace(system=name) for h in A], log


def main(argv=None):
    argv = argv or sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    cands = [c for c in CANDS if available(c)]
    missing = [c for c in CANDS if c not in cands]
    print("[lo] candidates:", cands, "missing:", missing, flush=True)
    keys = recordings()
    base = {anc: {k: P.score(a, k, load(a, k), fast=True)["cpCER"] for k in keys} for anc, a in ANCHORS.items()}

    # ---- grids
    grids = {}   # (op, anc, cand) -> {label: cfg}
    for anc in ANCHORS:
        grids[("dedupe", anc, "-")] = {d: {"drop": d} for d in DEDUPE_DROP}
        for c in cands:
            ab, kind = CANDS[c]
            grids[("ins", anc, c)] = {ins_label(x): x for x in ins_cfgs(kind)}
            if kind != "cascade":
                grids[("reasg", anc, c)] = {g: {"gate": g} for g in REASG_GATES}
        grids[("reasg", anc, "casc4")] = {g: {"gate": g} for g in REASG_GATES}

    def sysname(op, anc, cand, lab):
        if op == "dedupe":
            return f"lo-dedupe__{anc}__{lab}"
        ab = "casc4" if cand == "casc4" else CANDS[cand][0]
        return f"lo-{op}__{anc}__{ab}__{lab}"

    jobs, meta = [], []
    for (op, anc, cand), g in grids.items():
        for lab, cfg in g.items():
            for k in keys:
                jobs.append((op, anc, cand, cfg, k, sysname(op, anc, cand, lab), True, False))
                meta.append((op, anc, cand, lab, k, False))
                if op == "ins" and not cfg["new"]:
                    jobs.append((op, anc, cand, cfg, k, "oracle__" + sysname(op, anc, cand, lab), False, True))
                    meta.append((op, anc, cand, lab, k, True))
    print(f"[lo] {len(jobs)} jobs", flush=True)
    res = run_grid(jobs)
    scores = defaultdict(lambda: defaultdict(dict))   # (op,anc,cand,oracle) -> lab -> key -> cp
    counts = defaultdict(lambda: defaultdict(dict))
    logs = {}
    for m, r in zip(meta, res):
        op, anc, cand, lab, k, orc = m
        scores[(op, anc, cand, orc)][lab][k] = r[0]
        counts[(op, anc, cand, orc)][lab][k] = (r[1], r[2])
        logs[(op, anc, cand, lab, k, orc)] = r[3]

    # ---- grid table + LOSO
    grid_rows, sum_rows, sel_all = [], [], {}
    for (op, anc, cand, orc), sc in scores.items():
        labs = list(sc)
        for lab in labs:
            row = {"op": op, "anchor": anc, "cand": cand, "config": lab, "oracle": orc}
            for k in keys:
                row[k] = sc[lab][k] * 100
                row[f"n_{k}"] = counts[(op, anc, cand, orc)][lab][k][0]
                row[f"chars_{k}"] = counts[(op, anc, cand, orc)][lab][k][1]
            for d in DEVICES:
                row[f"{d}_mean"] = np.mean([sc[lab][f"{s}_{d}"] for s in SESSIONS]) * 100
                row[f"{d}_delta"] = row[f"{d}_mean"] - np.mean([base[anc][f"{s}_{d}"] for s in SESSIONS]) * 100
            grid_rows.append(row)
        ib = {d: min(labs, key=lambda l: np.mean([sc[l][f"{s}_{d}"] for s in SESSIONS])) for d in DEVICES}
        sel, cv = loso_shared(sc, labs)
        sc_n = dict(sc)
        sc_n["noop"] = base[anc]
        sel_n, cv_n = loso_shared(sc_n, ["noop"] + labs)
        sel_all[(op, anc, cand, orc)] = (sel, sel_n)
        r = {"op": op, "anchor": anc, "cand": cand, "oracle": orc}
        for d in DEVICES:
            r[f"{d}_anchor"] = np.mean([base[anc][f"{s}_{d}"] for s in SESSIONS]) * 100
            r[f"{d}_insample_best"] = np.mean([sc[ib[d]][f"{s}_{d}"] for s in SESSIONS]) * 100
            r[f"{d}_insample_cfg"] = ib[d]
            r[f"{d}_loso"] = cv[d] * 100
            r[f"{d}_loso+noop"] = cv_n[d] * 100
        r["loso_sel"] = ";".join(f"{s}:{sel[s]}" for s in SESSIONS)
        r["loso+noop_sel"] = ";".join(f"{s}:{sel_n[s]}" for s in SESSIONS)
        sum_rows.append(r)

    # ---- LOSO composites as hyps systems (grid config chosen on the other sessions)
    for (op, anc, cand, orc), (sel, sel_n) in sel_all.items():
        if orc:
            continue
        for tag, sl in (("loso", sel), ("loso+noop", sel_n)):
            name = sysname(op, anc, cand, tag)
            for s in SESSIONS:
                src = ANCHORS[anc] if sl[s] == "noop" else sysname(op, anc, cand, sl[s])
                for d in DEVICES:
                    k = f"{s}_{d}"
                    write_jsonl([h.replace(system=name) for h in read_jsonl((HYPS_ROOT if sl[s] == "noop" else GRID_ROOT) / src / f"{k}.jsonl")],
                                HYPS_ROOT / name / f"{k}.jsonl")

    # ---- lo-all: per candidate, chain the LOSO(+noop) selections of each op, applied per held-out session
    all_rows, oplog_rows = [], []
    for anc in ANCHORS:
        dsel = sel_all[("dedupe", anc, "-", False)][1]
        for c in cands:
            name = f"lo-all__{anc}__{CANDS[c][0]}__loso"
            rc = c if ("reasg", anc, c, False) in sel_all else "casc4"
            rsel = sel_all[("reasg", anc, rc, False)][1]
            isel = sel_all[("ins", anc, c, False)][1]
            row = {"system": name, "anchor": anc, "cand": c, "reasg_cand": rc}
            for s in SESSIONS:
                cfg = {"dedupe": None if dsel[s] == "noop" else {"drop": dsel[s]},
                       "reasg": None if rsel[s] == "noop" else grids[("reasg", anc, rc)][rsel[s]],
                       "reasg_cand": rc,
                       "ins": None if isel[s] == "noop" else grids[("ins", anc, c)][isel[s]]}
                row[f"cfg_{s}"] = f"dedupe={dsel[s]}|reasg={rsel[s]}|ins={isel[s]}"
                for d in DEVICES:
                    k = f"{s}_{d}"
                    H, log = chain(anc, k, cfg, c, name)
                    write_jsonl(H, HYPS_ROOT / name / f"{k}.jsonl")
                    row[k] = P.score(name, k, H, fast=True)["cpCER"] * 100
                    for l in log:
                        oplog_rows.append({"system": name, "recording": k, **l})
            for d in DEVICES:
                row[f"{d}_mean"] = np.mean([row[f"{s}_{d}"] for s in SESSIONS])
                row[f"{d}_anchor"] = np.mean([base[anc][f"{s}_{d}"] for s in SESSIONS]) * 100
            all_rows.append(row)

    # ---- ORACLE recoverable
    orc_rows = []
    for anc in ANCHORS:
        for c in cands:
            modes = ["hung"] + (["amax"] if CANDS[c][1] != "cascade" else [])
            for mode in modes:
                for k in keys:
                    r = oracle_recoverable(k, load(ANCHORS[anc], k), load(c, k), mode)
                    orc_rows.append({"anchor": anc, "cand": c, "align": mode, "recording": k, **r})

    # ---- operations log for the LOSO systems of single ops
    for (op, anc, cand, orc), (sel, sel_n) in sel_all.items():
        if orc:
            continue
        for s in SESSIONS:
            if sel_n[s] == "noop":
                continue
            for d in DEVICES:
                k = f"{s}_{d}"
                for l in logs[(op, anc, cand, sel_n[s], k, False)]:
                    oplog_rows.append({"system": sysname(op, anc, cand, "loso+noop"), "recording": k, **l})

    pd_dump = dict(base=base, grid=grid_rows, summary=sum_rows, all=all_rows, oracle=orc_rows,
                   cands=cands, missing=missing)
    write_json(OUT / "raw.json", pd_dump)
    _write_csv(OUT / "grid.csv", grid_rows)
    _write_csv(OUT / "summary.csv", sum_rows)
    _write_csv(OUT / "lo_all.csv", all_rows)
    _write_csv(OUT / "oracle_recoverable.csv", orc_rows)
    _write_csv(OUT / "operations_log.csv", oplog_rows)
    print("[lo] done", flush=True)


def _write_csv(p, rows):
    if not rows:
        Path(p).write_text("")
        return
    cols = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})



# --------------------------------------------------------------------------- report ----
def report():
    import pandas as pd
    raw = json.loads((OUT / "raw.json").read_text("utf-8"))
    base, cands, missing = raw["base"], raw["cands"], raw["missing"]
    S = pd.DataFrame(raw["summary"])
    G = pd.DataFrame(raw["grid"])
    AL = pd.DataFrame(raw["all"])
    O = pd.DataFrame(raw["oracle"])
    keys = recordings()
    ab = lambda c: "casc4" if c == "casc4" else ("-" if c == "-" else CANDS[c][0])
    L = ["# Phase 2 round 1c — local speaker-aware operations (INSERT / REASSIGN / DEDUPE)", "",
         "Anchor `best` = `%s`, `moss` = `%s`. Candidates are aligned to the anchor per recording "
         "(same device only). cpCER in %%, mean over 3 sessions per device. LOSO = parameters shared "
         "across D1/R1, chosen on the other two sessions' 4 recordings; `LOSO+noop` additionally lets "
         "LOSO choose 'do nothing'. **ORACLE** rows use the reference (gate or mapping) and are ceilings, "
         "not achievable results." % (BEST_NAME, MOSS), "",
         "Candidates scored: " + ", ".join(f"`{c}` ({CANDS[c][0]})" for c in cands) + ".",
         "Unavailable at run time: " + (", ".join(f"`{c}`" for c in missing) or "none") + ".", "",
         "`vv1trunc` = `vibevoice_asr` v1, **truncated** by repetition loops on 4/6 recordings (20260909-1_D1 "
         "stops at ~200 s, 20260909-6_D1 is 1 segment, 20260915-6_D1 ~540 s, 20260909-6_R1 partial / 1 speaker); "
         "only 20260909-1_R1 and 20260915-6_R1 are complete. It is a null control; read its ORACLE "
         "recoverable rows on those two recordings only (oracle_recoverable_by_recording.csv).", ""]
    # ---- main table
    rows = []
    for anc in ANCHORS:
        r0 = {"anchor": anc, "cand": "-", "operation": "anchor"}
        for d in DEVICES:
            v = np.mean([base[anc][f"{s}_{d}"] for s in SESSIONS]) * 100
            r0.update({f"{d} in-sample": v, f"{d} LOSO": v, f"{d} LOSO+noop": v})
        rows.append(r0)
        for _, r in S[(S.anchor == anc)].iterrows():
            name = {"ins": "+INSERT", "reasg": "+REASSIGN", "dedupe": "+DEDUPE"}[r.op]
            if r.oracle:
                name = "ORACLE +INSERT (perfect gate)"
            x = {"anchor": anc, "cand": ab(r.cand), "operation": name}
            for d in DEVICES:
                x[f"{d} in-sample"] = r[f"{d}_insample_best"]
                x[f"{d} cfg"] = r[f"{d}_insample_cfg"]
                x[f"{d} LOSO"] = r[f"{d}_loso"] if not r.oracle else float("nan")
                x[f"{d} LOSO+noop"] = r[f"{d}_loso+noop"] if not r.oracle else float("nan")
            rows.append(x)
        for _, r in AL[AL.anchor == anc].iterrows():
            x = {"anchor": anc, "cand": ab(r.cand), "operation": f"+all (dedupe→reasg[{ab(r.reasg_cand)}]→ins), LOSO+noop per op"}
            for d in DEVICES:
                x[f"{d} LOSO+noop"] = r[f"{d}_mean"]
            rows.append(x)
    M = pd.DataFrame(rows)
    M = M[["anchor", "cand", "operation"] + [f"{d} {t}" for d in DEVICES for t in ("in-sample", "cfg", "LOSO", "LOSO+noop")]]
    M.to_csv(OUT / "results.csv", index=False)
    L += ["## Main table (MEAN over sessions)", "", md_table(M), ""]
    # ---- per recording for LOSO systems
    pr = []
    for anc in ANCHORS:
        pr.append({"system": f"anchor `{anc}`", **{k: base[anc][k] * 100 for k in keys}})
        for _, r in AL[AL.anchor == anc].iterrows():
            pr.append({"system": r.system, **{k: r[k] for k in keys}})
        for _, r in S[(S.anchor == anc) & (~S.oracle)].iterrows():
            nm = f"lo-{r.op}__{anc}__{ab(r.cand)}__loso+noop" if r.op != "dedupe" else f"lo-dedupe__{anc}__loso+noop"
            sel = dict(x.split(":") for x in r["loso+noop_sel"].split(";"))
            g = G[(G.op == r.op) & (G.anchor == anc) & (G.cand == r.cand) & (~G.oracle)].set_index("config")
            pr.append({"system": nm, **{k: (base[anc][k] * 100 if sel[k.rsplit('_', 1)[0]] == "noop"
                                            else g.loc[sel[k.rsplit('_', 1)[0]], k]) for k in keys},
                       "selection": r["loso+noop_sel"]})
    PR = pd.DataFrame(pr)
    L += ["## Per recording (LOSO+noop systems; cpCER %)", "", md_table(PR), ""]
    # ---- ORACLE recoverable
    if len(O):
        agg = O.groupby(["anchor", "cand", "align", "recording"]).sum(numeric_only=True).reset_index()
        agg["miss_same_%t"] = agg.miss_same_s / agg.ref_s * 100
        agg["miss_any_%t"] = agg.miss_any_s / agg.ref_s * 100
        agg["Bsame_recov_of_miss_same_%t"] = agg.rec_same_by_Bsame_s / agg.miss_same_s * 100
        agg["Bany_recov_of_miss_any_%t"] = agg.rec_any_by_Bany_s / agg.miss_any_s * 100
        agg["miss_same_%c"] = agg.miss_same_chars / agg.ref_chars * 100
        agg["Bsame_recov_%c_of_ref"] = agg.rec_same_by_Bsame_chars / agg.ref_chars * 100
        agg["miss_any_%c"] = agg.miss_any_chars / agg.ref_chars * 100
        agg["Bany_recov_%c_of_ref"] = agg.rec_any_by_Bany_chars / agg.ref_chars * 100
        cols = ["miss_same_%t", "Bsame_recov_of_miss_same_%t", "miss_any_%t", "Bany_recov_of_miss_any_%t",
                "miss_same_%c", "Bsame_recov_%c_of_ref", "miss_any_%c", "Bany_recov_%c_of_ref"]
        agg["device"] = agg.recording.str[-2:]
        mean = agg.groupby(["anchor", "cand", "align", "device"])[cols].mean().reset_index()
        mean["cand"] = mean.cand.map(ab)
        L += ["## ORACLE recoverable missing speech (mean over sessions)", "",
              "miss_same = reference speech time of ref speaker r not covered by A's segments of the A speaker "
              "that the cpCER mapping assigns to r; miss_any = not covered by any A segment. "
              "Bsame_recov = part of miss_same covered by B segments aligned to that A speaker; Bany_recov = "
              "part of miss_any covered by any B segment. %t = % of time, %c = % of reference characters "
              "(chars spread uniformly over each utterance). All ORACLE.", "", md_table(mean), ""]
        agg.to_csv(OUT / "oracle_recoverable_by_recording.csv", index=False)
    # ---- full grid (MEAN)
    gm = G[["op", "anchor", "cand", "config", "oracle", "D1_mean", "D1_delta", "R1_mean", "R1_delta"]].copy()
    gm["cand"] = gm.cand.map(ab)
    L += ["## Full grid (MEAN; delta vs anchor in pp; per-recording numbers and op counts in grid.csv)", "",
          md_table(gm), ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    print("\n".join(L[:12]))
    print(md_table(M))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report()
    else:
        main(sys.argv[2:] or ["run"])
