"""Installation manifest of the packaged best system (venv freezes + models with sha256), and its check.

    .venv/bin/python -m mtasr.pipeline.manifest write            # envs/manifest/<venv>.freeze.txt + models.json
    .venv/bin/python -m mtasr.pipeline.manifest check [--quick]  # verify the current installation (exit 1 on mismatch)

`--quick` checks file sizes only (no sha256). Model files are hashed through symlinks (HF cache blobs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "envs" / "manifest"
UV = Path.home() / ".local" / "bin" / "uv"
VENVS = {"main": ".venv", "moss": "envs/moss/venv", "nemotron_diar": "envs/nemotron_diar/venv",
         "fireredasr2": "envs/fireredasr2/venv", "qwen3asr": "envs/qwen3asr/venv", "vibevoice": "envs/vibevoice/venv"}
HF = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
MS = Path(os.environ.get("MODELSCOPE_CACHE", Path.home() / ".cache/modelscope/hub")) / "models"


HOME = str(Path.home())


def tilde(s):
    """Store paths under $HOME as ~/... so the committed manifest carries no user-specific absolute path."""
    s = str(s)
    return s.replace(HOME + "/", "~/") if HOME != "/" else s


def hf(repo, rev):
    return HF / f"models--{repo.replace('/', '--')}" / "snapshots" / rev


MODELS = [  # name, kind, repo / url, revision, local path
    ("moss", "hf", "OpenMOSS-Team/MOSS-Transcribe-Diarize", "10304d926740cf5a5cee05a268086e3265197910",
     hf("OpenMOSS-Team/MOSS-Transcribe-Diarize", "10304d926740cf5a5cee05a268086e3265197910")),
    ("nemotron", "hf", "nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba",
     hf("nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba")),
    ("vibevoice", "hf", "microsoft/VibeVoice-ASR-HF", "f22241c2062b3b25272bf117397e03d73381037a",
     hf("microsoft/VibeVoice-ASR-HF", "f22241c2062b3b25272bf117397e03d73381037a")),
    ("mossformer2_ss16k", "hf", "alibabasglab/MossFormer2_SS_16K", "407cb030cd66340918ebb6c8cc63b18f8592cdbe",
     hf("alibabasglab/MossFormer2_SS_16K", "407cb030cd66340918ebb6c8cc63b18f8592cdbe")),
    ("fireredasr2_aed", "hf-local", "FireRedTeam/FireRedASR2-AED", "2304afed56eacfee6256dee5937ed22ffa0b64ec",
     ROOT / "envs/models/FireRedASR2-AED"),
    ("qwen3_asr_1.7b", "hf-local", "Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5",
     ROOT / "envs/models/Qwen3-ASR-1.7B"),
    ("eres2net_aug", "modelscope", "iic/speech_eres2net_sv_zh-cn_16k-common", "master",
     MS / "iic/speech_eres2net_sv_zh-cn_16k-common"),
    ("eres2netv2 (degraded speaker path only)", "modelscope", "iic/speech_eres2netv2_sv_zh-cn_16k-common", "master",
     MS / "iic/speech_eres2netv2_sv_zh-cn_16k-common"),
    ("wesep_bsrnn_ecapa_vox1", "url", "https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/master/"
     "bsrnn_ecapa_vox1.tar.gz", "-", ROOT / "envs/wesep_model"),
]
GIT = [("moss_src", "https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git", ROOT / "envs/moss/src"),
       ("fireredasr2_src", "https://github.com/FireRedTeam/FireRedASR2S.git", ROOT / "envs/fireredasr2/src"),
       ("wesep", "https://github.com/wenet-e2e/wesep.git", ROOT / "envs/wesep_src/repo"),
       ("wespeaker", "https://github.com/wenet-e2e/wespeaker.git", ROOT / "envs/wesep_src/wespeaker")]


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def freeze(py):
    r = subprocess.run([str(UV), "pip", "freeze", "--python", str(py)], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def files_of(d, quick):
    out = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_dir() or "/.git/" in str(p) or p.name.endswith((".lock", ".tmp")):
            continue
        if not p.exists():                      # dangling symlink
            continue
        rel = str(p.relative_to(d))
        out[rel] = {"size": p.stat().st_size} if quick else {"size": p.stat().st_size, "sha256": sha256(p)}
    return out


def git_head(d):
    r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def write():
    MAN.mkdir(parents=True, exist_ok=True)
    for name, rel in VENVS.items():
        py = ROOT / rel / "bin" / "python"
        fz = freeze(py)
        if fz is None:
            print(f"[manifest] {name}: cannot freeze {py}")
            continue
        ver = subprocess.run([str(py), "-c", "import sys; print(sys.version.split()[0])"], capture_output=True,
                             text=True).stdout.strip()
        (MAN / f"{name}.freeze.txt").write_text(f"# python {ver}\n# venv {rel}\n" + tilde(fz), "utf-8")
        print(f"[manifest] {name}: {len(fz.splitlines())} packages, python {ver}")
    models = []
    for name, kind, repo, rev, path in MODELS:
        e = {"name": name, "kind": kind, "repo": repo, "revision": rev, "path": tilde(path), "present": Path(path).exists()}
        if e["present"]:
            e["files"] = files_of(path, quick=False)
            print(f"[manifest] {name}: {len(e['files'])} files, {sum(f['size'] for f in e['files'].values()) / 1e9:.2f} GB")
        models.append(e)
    git = [{"name": n, "url": u, "path": tilde(p), "commit": git_head(p)} for n, u, p in GIT]
    (MAN / "models.json").write_text(json.dumps({"models": models, "git": git}, indent=1), "utf-8")


def check(quick):
    ok = True
    for name, rel in VENVS.items():
        f = MAN / f"{name}.freeze.txt"
        if not f.exists():
            print(f"MISSING manifest {f}"); ok = False; continue
        want = [l for l in f.read_text("utf-8").splitlines() if l and not l.startswith("#")]
        have = tilde(freeze(ROOT / rel / "bin" / "python") or "").splitlines()
        d1, d2 = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        print(f"venv {name}: {'OK' if not d1 and not d2 else 'MISMATCH'} ({len(want)} pinned)"
              + (f" missing/different: {d1[:5]} extra: {d2[:5]}" if d1 or d2 else ""))
        ok &= not d1 and not d2
    m = json.loads((MAN / "models.json").read_text("utf-8"))
    for e in m["models"]:
        if not e.get("present"):
            print(f"model {e['name']}: not in manifest (absent when written)"); continue
        p = Path(e["path"]).expanduser()
        if not p.exists():
            print(f"model {e['name']}: MISSING {p}"); ok = False; continue
        bad = []
        for rel, w in e["files"].items():
            q = p / rel
            if not q.exists() or q.stat().st_size != w["size"] or (not quick and sha256(q) != w["sha256"]):
                bad.append(rel)
        print(f"model {e['name']}: {'OK' if not bad else 'MISMATCH ' + str(bad[:5])} ({len(e['files'])} files, "
              f"{'size' if quick else 'sha256'})")
        ok &= not bad
    for g in m["git"]:
        h = git_head(Path(g["path"]).expanduser())
        print(f"git {g['name']}: " + ("OK" if h == g["commit"] else f"MISMATCH {h} != {g['commit']}"))
        ok &= h == g["commit"]
    print("INSTALLATION OK" if ok else "INSTALLATION DIFFERS FROM THE MANIFEST")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sys.exit(write() or 0 if a.cmd == "write" else check(a.quick))
