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
R_WORKLOAD = "/results/workloads/wR_cc256k_s0.json"          # token pool of the trace replay
R_TREES = "/results/workloads/wR_cc256k_s0.trees.json.gz"    # replay trees (replay.r_tree_file, uploaded)
LEVELS = {1: 8, 4: 16, 8: 32, 16: 64}  # concurrency -> number of requests measured

IMAGES = {
    "main": "lmsysorg/sglang:nightly-dev-20261204-9c511c63",  # sglang main @ 9c511c63, built 2026-12-04
}
PATCH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "patches")
# Ports of side-branch changes onto main; each is `git diff 9c511c6361 --relative=python` output.
PATCHES = {
    "skipins": "h100-skip-decode-insert.patch",  # qwen38-fn-rubin e6e8993eac (upstream PR 42660)
    # Branch h100/qwen38-27b-integrated (ext/sglang): skipins + ports from qwen38-fn-rubin and qwen35-gb300-sub.
    "integrated": os.environ.get("WT_INTEGRATED_PATCH", "h100-integrated-v1.patch"),
}

models = modal.Volume.from_name(f"{WT_NAME}-models", create_if_missing=True)
results = modal.Volume.from_name(f"{WT_NAME}-results", create_if_missing=True)
app = modal.App(WT_NAME)

# The directory that contains the installed `sglang` package (patch paths start at sglang/).
_SGLANG_PARENT = "$(python3 -c 'import os, sglang; print(os.path.dirname(os.path.dirname(sglang.__file__)))')"


_HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_SOURCES = ["workload", "bench_client", "profile_client", "bench_agentic", "micro_client", "accuracy_client",
                 "replay", "session_runner"] + (["kbench_inner"] if os.path.exists(os.path.join(_HERE, "kbench_inner.py")) else [])


def sglang_image(tag: str, patch: str | None = None) -> modal.Image:
    img = modal.Image.from_registry(tag).entrypoint([]).env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    if patch:
        img = img.add_local_file(os.path.join(PATCH_DIR, patch), f"/opt/{patch}", copy=True).run_commands(
            # The image's sglang checkout is itself a git repo; inside a repo subdirectory `git apply`
            # silently skips every path (exit 0). The ceiling stops git from finding that repo, so the
            # patch applies relative to the current directory and fails loudly if a hunk does not fit.
            f'cd "{_SGLANG_PARENT}" && GIT_CEILING_DIRECTORIES="$(dirname "$PWD")" git apply -p1 --verbose /opt/{patch}',
            f'cd "{_SGLANG_PARENT}" && grep -q radix_cache_skip_decode_insert sglang/srt/arg_groups/fields/memory.py',
        )
    return img.add_local_python_source(*LOCAL_SOURCES)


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


def _bench(label: str, server_args: str, env: str, levels: str, correctness: bool, probe: bool,
           prefill_profile: bool = False, workload: str = WORKLOAD, feed: str = "live", micro: bool = False,
           model: str = MODEL, accuracy: bool = False, e2e: bool = False, warm_s: float = 300.0,
           dur_s: float = 1200.0, e2e_kw: str = "", micro_parts: str = "") -> dict:
    """micro: run micro_client's prefill/decode sweeps on the fresh server first. model: checkpoint path.
    workload: A (default, PDF shape, one shared prefix per family), B (fixed-boundary prefixes) or
    C (multi-turn agentic sessions, replayed by bench_agentic; feed=live|stub), D/D2 (sessions with shared
    agent prefixes) or R (replay of real Claude Code traces; always stub).
    e2e: end-to-end trace replay (replay.run_e2e: session trees, recorded waits, warm-up set, primers,
    dur_s measured per level); the server is restarted before every level after the first. e2e_kw: JSON
    of extra replay.Replay arguments (idle_global, idle_tree, seed)."""
    import asyncio

    import bench_agentic
    import bench_client

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print(f"[{label}] gpu={gpu}", flush=True)
    if "H100" not in gpu:  # never benchmark on a substituted GPU
        raise RuntimeError(f"expected an H100, got {gpu!r}")
    port, url = 30000, "http://127.0.0.1:30000"
    if e2e:  # trace replay: the R token pool plus the uploaded tree file
        workload = R_WORKLOAD
    cmd = ["python3", "-m", "sglang.launch_server", "--model-path", model, "--served-model-name", "m",
           "--host", "127.0.0.1", "--port", str(port), *shlex.split(server_args)]
    if prefill_profile:  # the profiler endpoints need an admin key; a throwaway one for this container
        import secrets

        os.environ["SGLANG_PROFILE_ADMIN_KEY"] = secrets.token_hex(16)
        cmd += ["--admin-api-key", os.environ["SGLANG_PROFILE_ADMIN_KEY"]]
    penv = dict(os.environ)
    for kv in filter(None, env.split(",")):
        k, v = kv.split("=", 1)
        penv[k.strip()] = v.strip()
    log_path = f"/tmp/{label}.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=penv)

    def restart():
        nonlocal proc
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.write("\n===== restart =====\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=penv)
        return wait_ready(proc, url)

    out: dict = {"label": label, "cmd": " ".join(cmd).replace(os.environ.get("SGLANG_PROFILE_ADMIN_KEY") or "\0", "<admin-key>"), "env": env, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": gpu}
    try:
        out["startup_s"] = wait_ready(proc, url)
        out["server_info"] = get_json(f"{url}/get_server_info")
        with open(workload) as fh:
            w = json.load(fh)
        variant = w.get("spec", {}).get("variant", "A")
        agentic = variant in ("C", "D", "D2", "R")  # session-chained multi-turn workloads / trace replay
        out.update(workload=workload, variant=variant,
                   feed=("stub" if variant == "R" else feed) if agentic else None)
        if prefill_profile:  # first, on a fresh server; it flushes the cache itself
            import profile_client

            out["prefill_profile"] = profile_client.profile_prefill(url, w, f"/results/profiles/{label}")
            for p in out["prefill_profile"]:
                print(f"[{label}] {p['tag']}: prompt={p['prompt_tokens']} cached={p['cached_tokens']} "
                      f"wall={p['request_wall_s']:.2f}s gpu_busy={p['gpu_busy_ms']:.0f}ms {p['by_class_share']}", flush=True)
        if correctness:
            out["correctness"] = asyncio.run(bench_client.correctness(url))
        if accuracy:  # stage-level check (long-context NLL + GSM8K); fresh server, flushes as it goes
            import accuracy_client

            out["accuracy"] = accuracy_client.run(url, w)
        if micro:  # on the fresh server, before the warmup fills the cache; it flushes as it goes
            import micro_client

            out["micro"] = micro_client.run(url, w, out["server_info"], micro_parts or micro_client.DEFAULT_PARTS)
        if e2e:  # end-to-end trace replay: a fresh server per level, warm-up and primers inside run_e2e
            import gzip

            import replay

            with gzip.open(R_TREES, "rt") as fh:
                tf = json.load(fh)
            kw = json.loads(e2e_kw) if e2e_kw else {}
            out["levels"] = []
            for i, c in enumerate(int(x) for x in levels.split(",") if x):
                if i:
                    out.setdefault("restart_s", []).append(restart())
                lvl = asyncio.run(replay.run_e2e(url, w, tf, c, warm_s=warm_s, dur_s=dur_s,
                                                 log=lambda m: print(f"[{label}] {m}", flush=True), **kw))
                out["levels"].append(lvl)
                s = lvl["summary"]
                print(f"[{label}] e2e c={c:>3} n={s['requests']} req/s={s['req_per_s']:.3f} "
                      f"tok/s={s['total_tok_per_s']:.0f} ttft_p50={s['ttft_p50']:.2f}s ttft_p90={s['ttft_p90']:.2f}s "
                      f"itl_p50={(s['itl_p50'] or 0) * 1e3:.1f}ms hit={s['cache_hit_rate']:.3f}/{s['ideal_cache_hit_rate']:.3f} "
                      f"inflight={s['inflight_mean']:.1f} fails={s['failed']}", flush=True)
            levels = ""
        if any(x for x in levels.split(",")):  # the throughput sweep assumes a warm server
            out["warmup"] = asyncio.run((bench_agentic if agentic else bench_client).warmup(url, w))
        reqs, off, out["levels"] = w.get("requests", []), 0, []
        for c in [int(x) for x in levels.split(",") if x]:
            if variant == "R":  # one trace window per lane, planned per level in w["plan"][str(c)]
                n = len(bench_agentic.level_requests_r(w, c))
                lvl = asyncio.run(bench_agentic.run_level_r(url, w, c))
            elif agentic:  # one session window per lane, planned per level in w["plan"][str(c)]
                lv_reqs = bench_agentic.level_requests(w, c)
                n = len(lv_reqs)
                lvl = asyncio.run(bench_agentic.run_level(url, w, lv_reqs, c, feed=feed))
            else:
                n = LEVELS.get(c, 4 * c)
                lvl = asyncio.run(bench_client.run_level(url, w, reqs[off : off + n], c))
                off += n
            out["levels"].append(lvl)
            s = lvl["summary"]
            print(f"[{label}] c={c:>3} n={n:>3} req/s={s['req_per_s']:.3f} out_tok/s={s['output_tok_per_s']:.1f} "
                  f"ttft_p50={s['ttft_p50']:.2f}s ttft_p90={s['ttft_p90']:.2f}s tpot_p50={s['tpot_p50'] * 1e3:.1f}ms "
                  f"hit={s['cache_hit_rate']:.3f}/{s['ideal_cache_hit_rate']:.3f}", flush=True)
        if probe and not agentic:  # the probe needs flat prompts; C's are built turn by turn
            out["prefix_probe"] = asyncio.run(bench_client.prefix_probe(url, w))
            print(f"[{label}] probe cached_tokens={[p['cached_tokens'] for p in out['prefix_probe']]}", flush=True)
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


# "H100!" pins the GPU type: plain "H100" lets Modal upgrade the request to an H200 (141 GB, 4.8 TB/s),
# which happened once (the first E5a run) and silently inflated its KV pool and decode speed.
GPU_KW = dict(gpu="H100!", volumes={"/models": models, "/results": results}, timeout=3 * 3600, memory=65536, cpu=8)


@app.function(image=sglang_image(IMAGES["main"]), **GPU_KW)
def bench_main(label: str, **kw) -> dict:
    return _bench(label, **kw)


# HiCache keeps KV/state copies in host memory, so its container needs more RAM than the default 64 GiB.
@app.function(image=sglang_image(IMAGES["main"]), **{**GPU_KW, "memory": 131072})
def bench_main_bigmem(label: str, **kw) -> dict:
    return _bench(label, **kw)


# The integrated branch, with the big-memory container so HiCache presets fit.
@app.function(image=sglang_image(IMAGES["main"], PATCHES["integrated"]), **{**GPU_KW, "memory": 131072})
def bench_integrated(label: str, **kw) -> dict:
    return _bench(label, **kw)


@app.function(image=sglang_image(IMAGES["main"], PATCHES["skipins"]), **GPU_KW)
def bench_skipins(label: str, **kw) -> dict:
    return _bench(label, **kw)


@app.function(image=sglang_image(IMAGES["main"], PATCHES["skipins"]), cpu=2, memory=8192, timeout=900)
def check_skipins() -> str:
    """CPU-only: the patched modules import and the new flag reaches the CLI."""
    out = subprocess.run(
        ["python3", "-c",
         "import sglang.srt.mem_cache.common, sglang.srt.mem_cache.kv.state_storage, "
         "sglang.srt.mem_cache.kv_cache_configurator, sglang.srt.arg_groups.fields.memory; print('imports ok')"],
        capture_output=True, text=True)
    helped = subprocess.run(["python3", "-m", "sglang.launch_server", "--help"], capture_output=True, text=True)
    flag = [l.strip() for l in helped.stdout.splitlines() if "skip-decode-insert" in l]
    return f"{out.stdout}{out.stderr[-2000:]}\n--help rc={helped.returncode} flag={flag}\n{helped.stderr[-1500:]}"


# ------------------------------------------------------------------------------------------ one-GPU session
# Server configurations one after another in one container (session_runner.Session): no per-cell container
# start, no idle GPU. The decorator timeouts are the hard cost cap; set them when launching, e.g.
#   WT_SESSION_MAIN_MIN=125 modal run modal_bench.py::session --spec exp/session2_base.json
#   WT_SESSION_INT_MIN=95 WT_INTEGRATED_PATCH=h100-integrated-v3.patch \
#     modal run modal_bench.py::session --spec exp/session1.json
SESSION_DIR = "/results/session"


def _session(spec: dict) -> dict:
    import session_runner

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    if "H100" not in gpu:  # never measure on a substituted GPU
        raise RuntimeError(f"expected an H100, got {gpu!r}")
    out = session_runner.Session(spec, model=MODEL, a_workload=WORKLOAD, r_workload=R_WORKLOAD, r_trees=R_TREES,
                                 out_dir=SESSION_DIR, commit=results.commit).run()
    out["gpu"] = gpu
    return out


_SESSION_KW = dict(gpu="H100!", volumes={"/models": models, "/results": results}, cpu=8)


@app.function(image=sglang_image(IMAGES["main"]), memory=65536,
              timeout=int(os.environ.get("WT_SESSION_MAIN_MIN", "75")) * 60, **_SESSION_KW)
def session_main(spec: dict) -> dict:
    return _session(spec)


@app.function(image=sglang_image(IMAGES["main"], PATCHES["integrated"]), memory=131072,
              timeout=int(os.environ.get("WT_SESSION_INT_MIN", "100")) * 60, **_SESSION_KW)
def session_integrated(spec: dict) -> dict:
    return _session(spec)


def _session_summary(out: dict) -> list[str]:
    from session_runner import e2e_line  # stdlib-only module: importable on the local side too

    lines = []
    for stg in out.get("stages", []):
        if stg.get("stage") == "kbench":
            lines.append(f"  kbench rc={stg.get('rc')} {stg.get('seconds')}s {stg.get('error', stg.get('skipped', ''))}")
            continue
        lines.append(f"  [{stg['stage']}] startup={stg.get('startup_s')} {stg.get('skipped', '')} "
                     f"{stg.get('start_errors', '')}")
        for fb in stg.get("fallbacks_used", []):
            lines.append(f"    fallback after {fb['reason']}: {fb['args']}")
        for st in stg.get("steps", []):
            o = st.get("out") or {}
            extra = ""
            if "summary" in o:
                extra = e2e_line(o["summary"] or {})
            elif "gsm8k" in o:
                g = o.get("gsm8k") or {}
                extra = f"gsm8k={g.get('accuracy')} nll={[round(x['mean_nll'], 4) for x in o.get('long_nll', [])]}"
            elif "latency_s" in o:
                extra = f"probe {o.get('input_tokens')} tokens in {o.get('latency_s')}s"
            lines.append(f"    {st['step']:<14} {st.get('skipped', '')}{(st.get('error') or '')[:200]} "
                         f"{st.get('seconds', '')}s {extra}")
    return lines


@app.local_entrypoint()
def session(spec: str, only: str = ""):
    """spec: JSON list of session specs, each {"name", "image": main|integrated, "budget_min", "stages"};
    they run one after another (one GPU at a time). only: run just the spec with this name."""
    specs = json.load(open(spec))
    os.makedirs("../results/raw", exist_ok=True)
    for s in specs:
        if only and s["name"] != only:
            continue
        fn = {"main": session_main, "integrated": session_integrated}[s["image"]]
        print(f"=== {time.strftime('%H:%M:%S')} {s['name']} on {s['image']} (budget {s['budget_min']} min)", flush=True)
        try:
            out = fn.remote(s)
        except Exception as e:  # timeout or container failure: partial results are on the volume
            print(f"=== {s['name']} REMOTE ERROR {e!r} (partial results: {SESSION_DIR}/{s['name']}/session.json)")
            continue
        with open(f"../results/raw/session-{s['name']}.json", "w") as fh:
            json.dump(out, fh)
        print(f"=== {time.strftime('%H:%M:%S')} {s['name']} done in {out.get('elapsed_min')} min", flush=True)
        print("\n".join(_session_summary(out)), flush=True)


@app.local_entrypoint()
def check(target: str = "skipins"):
    print({"skipins": check_skipins}[target].remote())


@app.local_entrypoint()
def prepare(n: int = 256, families: int = 4, seed: int = 0):
    print(json.dumps(prepare_workload.remote(n, families, seed), indent=1))


@app.local_entrypoint()
def e2e(label: str, server_args: str = "", env: str = "", levels: str = "1,4,8,16", image: str = "main",
        model: str = MODEL, warm_s: float = 300.0, dur_s: float = 1200.0, e2e_kw: str = "", parallel: bool = True):
    """End-to-end trace replay. parallel: one container (fresh server) per level, all at once; same GPU
    time as one container restarting between levels, a quarter of the wall clock."""
    fn = {"main": bench_main, "skipins": bench_skipins, "main-bigmem": bench_main_bigmem, "integrated": bench_integrated}[image]
    cs = [x for x in levels.split(",") if x]
    groups = [[c] for c in cs] if parallel else [cs]
    calls = []
    for g in groups:
        lab = f"{label}-c{g[0]}" if parallel else label
        calls.append((lab, fn.spawn(lab, server_args=server_args, env=env, levels=",".join(g), correctness=False,
                                    probe=False, model=model, e2e=True, warm_s=warm_s, dur_s=dur_s, e2e_kw=e2e_kw)))
    os.makedirs("../results/raw", exist_ok=True)
    for lab, call in calls:
        out = call.get()
        tail = out.pop("log_tail", "")
        with open(f"../results/raw/{lab}.json", "w") as fh:
            json.dump(out, fh)
        with open(f"../results/raw/{lab}.log.tail", "w") as fh:
            fh.write(tail)
        if "error" in out:
            print(f"[{lab}] ERROR:", out["error"])
            print(tail[-3000:])
        for lvl in out.get("levels", []):
            s = lvl["summary"]
            print(lab, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()
                        if k not in ("timeseries_1s", "inflight_dist", "shape")})
            print(lab, "shape", s["shape"])


@app.local_entrypoint()
def bench(label: str, server_args: str = "", env: str = "", levels: str = "1,4,8,16", image: str = "main",
          correctness: bool = True, probe: bool = True, prefill_profile: bool = False, workload: str = WORKLOAD,
          feed: str = "live", micro: bool = False, model: str = MODEL, accuracy: bool = False,
          micro_parts: str = ""):
    """micro_parts: comma list of micro_client parts (default prefill_cold,prefill_cached,decode; also
    residency, fanout); implies --micro."""
    fn = {"main": bench_main, "skipins": bench_skipins, "main-bigmem": bench_main_bigmem, "integrated": bench_integrated}[image]
    out = fn.remote(label, server_args=server_args, env=env, levels=levels, correctness=correctness, probe=probe,
                    prefill_profile=prefill_profile, workload=workload, feed=feed, micro=micro or bool(micro_parts),
                    model=model, accuracy=accuracy, micro_parts=micro_parts)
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
