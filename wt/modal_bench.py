"""Run one SGLang configuration on one H100 against the PDF workload.

The server and the client run in the same container (no network noise); the container exits
when the run is done, so no GPU is left idle.

    cd wt
    modal run modal_bench.py::prepare                       # once: build the workload (CPU only)
    modal run modal_bench.py::bench --label baseline-main   # default server args
    modal run modal_bench.py::bench --label X --server-args "--foo 1" --env "SGLANG_X=1"
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time

import modal

WT_NAME = os.environ.get("WT_NAME", "wt-yangmin")
MODEL = "/models/Qwen/Qwen3.8-27B"
WORKLOAD = "/results/workloads/w256_f4_s0.json"
LEVELS = {1: 8, 4: 16, 8: 32, 16: 64}  # concurrency -> number of requests measured

IMAGES = {
    "main": "lmsysorg/sglang:nightly-dev-20261204-9c511c63",  # sglang main @ 9c511c63, built 2026-12-04
}

models = modal.Volume.from_name(f"{WT_NAME}-models", create_if_missing=True)
results = modal.Volume.from_name(f"{WT_NAME}-results", create_if_missing=True)
app = modal.App(WT_NAME)


def sglang_image(tag: str) -> modal.Image:
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
        .add_local_python_source("workload", "bench_client")
    )


prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("transformers>=4.57", "tokenizers", "pyarrow", "huggingface_hub[hf_xet]")
    .add_local_python_source("workload")
)


@app.function(image=prep_image, volumes={"/models": models, "/results": results}, cpu=8, memory=32768, timeout=3600)
def prepare_workload(n: int = 256, families: int = 4, seed: int = 0) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    import workload

    f = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", repo_type="dataset")
    texts = pq.read_table(f).column("text").to_pylist()
    # wikitext stores one paragraph per row; glue rows back into article-sized chunks
    chunks, cur = [], []
    for t in texts:
        cur.append(t)
        if len(cur) >= 40:
            chunks.append("".join(cur))
            cur = []
    w = workload.build(MODEL, chunks, n=n, num_families=families, seed=seed)
    os.makedirs(os.path.dirname(WORKLOAD), exist_ok=True)
    with open(WORKLOAD, "w") as fh:
        json.dump(w, fh)
    results.commit()
    return workload.summarize(w)


def wait_ready(proc: subprocess.Popen, url: str, timeout: float = 1800) -> float:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health_generate", timeout=30) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("server not ready")


def get_json(url: str):
    import urllib.request

    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _bench(label: str, server_args: str, env: str, levels: str, correctness: bool) -> dict:
    import asyncio

    import bench_client

    port, url = 30000, "http://127.0.0.1:30000"
    cmd = ["python3", "-m", "sglang.launch_server", "--model-path", MODEL, "--served-model-name", "m",
           "--host", "127.0.0.1", "--port", str(port), *shlex.split(server_args)]
    penv = dict(os.environ)
    for kv in filter(None, env.split(",")):
        k, v = kv.split("=", 1)
        penv[k.strip()] = v.strip()
    log_path = f"/tmp/{label}.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=penv)
    out: dict = {"label": label, "cmd": " ".join(cmd), "env": env, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        out["startup_s"] = wait_ready(proc, url)
        out["server_info"] = get_json(f"{url}/get_server_info")
        with open(WORKLOAD) as fh:
            w = json.load(fh)
        if correctness:
            out["correctness"] = asyncio.run(bench_client.correctness(url))
        out["warmup"] = asyncio.run(bench_client.warmup(url, w))
        reqs, off, out["levels"] = w["requests"], 0, []
        for c in [int(x) for x in levels.split(",")]:
            n = LEVELS.get(c, 4 * c)
            lvl = asyncio.run(bench_client.run_level(url, w, reqs[off : off + n], c))
            off += n
            out["levels"].append(lvl)
            s = lvl["summary"]
            print(f"[{label}] c={c:>3} n={n:>3} req/s={s['req_per_s']:.3f} out_tok/s={s['output_tok_per_s']:.1f} "
                  f"ttft_p50={s['ttft_p50']:.2f}s ttft_p90={s['ttft_p90']:.2f}s tpot_p50={s['tpot_p50'] * 1e3:.1f}ms "
                  f"hit={s['cache_hit_rate']:.3f}/{s['ideal_cache_hit_rate']:.3f}", flush=True)
    except Exception as e:  # keep the log for debugging
        out["error"] = repr(e)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        os.makedirs("/results/logs", exist_ok=True)
        os.makedirs("/results/runs", exist_ok=True)
        subprocess.run(["cp", log_path, f"/results/logs/{label}.log"])
        with open(f"/results/runs/{label}.json", "w") as fh:
            json.dump(out, fh)
        results.commit()
        out["log_tail"] = open(log_path).read()[-6000:]
    return out


GPU_KW = dict(gpu="H100", volumes={"/models": models, "/results": results}, timeout=3 * 3600, memory=65536, cpu=8)


@app.function(image=sglang_image(IMAGES["main"]), **GPU_KW)
def bench_main(label: str, server_args: str = "", env: str = "", levels: str = "1,4,8,16", correctness: bool = True) -> dict:
    return _bench(label, server_args, env, levels, correctness)


@app.local_entrypoint()
def prepare(n: int = 256, families: int = 4, seed: int = 0):
    print(json.dumps(prepare_workload.remote(n, families, seed), indent=1))


@app.local_entrypoint()
def bench(label: str, server_args: str = "", env: str = "", levels: str = "1,4,8,16", image: str = "main",
          correctness: bool = True):
    fn = {"main": bench_main}[image]
    out = fn.remote(label, server_args, env, levels, correctness)
    os.makedirs("../results/raw", exist_ok=True)
    tail = out.pop("log_tail", "")
    with open(f"../results/raw/{label}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    with open(f"../results/raw/{label}.log.tail", "w") as fh:
        fh.write(tail)
    if "error" in out:
        print("ERROR:", out["error"])
        print(tail[-3000:])
    for lvl in out.get("levels", []):
        s = lvl["summary"]
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
