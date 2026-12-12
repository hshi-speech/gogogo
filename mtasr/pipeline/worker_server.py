"""Persistent ASR worker server for `--schedule stage-major` (runs in the worker's own venv, stdlib only here).

    <venv python> -I mtasr/pipeline/worker_server.py --worker <clean_seg_workers/X_worker.py> --queue <dir>

Loads the unchanged research worker module once and runs its `main()` for every job dropped into <dir> as
`<id>.job.json` ({"argv": [...worker arguments...]}), writing `<id>.done.json` ({"rc": 0|1, "error": ...}).
The model loaders (`FireRedAsr2.from_pretrained`, `Qwen3ASRModel.from_pretrained`) are memoised by their arguments,
so each model is loaded once per server; on every reuse the mutable attributes the workers touch
(Qwen3: `max_inference_batch_size`, `model.generate`, which the n-best worker wraps) are restored to their
freshly-loaded values, so each job runs exactly as in a fresh worker process (same batches, same decoding).
Stops when <dir>/STOP exists. <dir>/READY (with the pid) is written once the server accepts jobs.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback


def patch_loaders():
    try:
        from fireredasr2s import fireredasr2 as F
        orig_f = F.FireRedAsr2.from_pretrained
        cache_f = {}

        def fr_from_pretrained(*args, **kw):
            k = repr((args, sorted(kw.items())))
            if k not in cache_f:
                cache_f[k] = orig_f(*args, **kw)
            return cache_f[k]
        F.FireRedAsr2.from_pretrained = fr_from_pretrained
    except ImportError:
        pass
    try:
        import qwen_asr
        cls = qwen_asr.Qwen3ASRModel
        orig_q = cls.from_pretrained
        cache_q = {}

        def qw_from_pretrained(*args, **kw):
            k = repr((args, sorted((a, repr(b)) for a, b in kw.items())))
            if k not in cache_q:
                m = orig_q(*args, **kw)
                cache_q[k] = (m, m.max_inference_batch_size, m.model.generate)
            m, mb, gen = cache_q[k]
            m.max_inference_batch_size = mb
            m.model.generate = gen
            return m
        cls.from_pretrained = qw_from_pretrained
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--queue", required=True)
    a = ap.parse_args()
    q = a.queue
    os.makedirs(q, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.worker)))
    os.chdir(os.path.dirname(os.path.abspath(a.worker)))
    spec = importlib.util.spec_from_file_location("worker_module", a.worker)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    patch_loaders()
    with open(os.path.join(q, "READY"), "w") as f:
        f.write(str(os.getpid()))
    print(f"[worker_server] {a.worker} ready (pid {os.getpid()})", flush=True)
    n = 0
    while not os.path.exists(os.path.join(q, "STOP")):
        jobs = sorted(f for f in os.listdir(q) if f.endswith(".job.json"))
        if not jobs:
            time.sleep(0.2)
            continue
        for j in jobs:
            p = os.path.join(q, j)
            spec_ = json.load(open(p, encoding="utf-8"))
            os.unlink(p)
            t0 = time.time()
            sys.argv = [a.worker] + list(spec_["argv"])
            res = {"rc": 0}
            try:
                mod.main()
            except SystemExit as ex:
                res = {"rc": int(ex.code or 0)}
            except BaseException:
                res = {"rc": 1, "error": traceback.format_exc()}
                print(res["error"], flush=True)
            res["wall_s"] = round(time.time() - t0, 1)
            n += 1
            tmp = os.path.join(q, j.replace(".job.json", ".done.tmp"))
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(res, f)
            os.replace(tmp, os.path.join(q, j.replace(".job.json", ".done.json")))
            print(f"[worker_server] job {j}: rc {res['rc']} in {res['wall_s']} s", flush=True)
    print(f"[worker_server] stop after {n} jobs", flush=True)


if __name__ == "__main__":
    main()
