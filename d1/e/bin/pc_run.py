#!/usr/bin/env python3
"""D1E 2N pipeclean driver (runs inside the container on one node; PIPECLEAN, switch-off, real verify).

Starts one sglang server process group (mode d1: tp 8 over 2 nodes with SGLANG_Q38_D1_HELPER=1; mode tep4: the served
TEP4 on this node), then either
  --client: waits for /health, sends the G1c-style probes (greedy and seeded T>0), writes RD/TAG-probes.json, stops;
  --follow: (node 1 of the d1 boot) keeps its server until SD/END exists or the server exits.
RD = node-local dir (full server log), SD = shared small-file dir (probes, key log lines, END flag).
Kills only its own process group. usage: pc_run.py --rd RD --sd SD --tag TAG --mode d1|tep4 [--node-rank R --n0 HOST]
  (--client | --follow) [--timeout-min M] [--port P]
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

COMMON = [
    "--model-path", "/model", "--served-model-name", "nvidia/Qwen3.8-Flash-Next-NVFP4", "--trust-remote-code",
    "--quantization", "modelopt_mixed", "--context-length", "262144", "--attn-dp-size", "1",
    "--attention-backend", "trtllm_mha", "--linear-attn-prefill-backend", "flashinfer",
    "--linear-attn-decode-backend", "flashinfer", "--linear-attn-verify-backend", "triton",
    "--mamba-ssm-dtype", "bfloat16", "--qsa-indexer-dtype", "fp8_e4m3", "--mem-fraction-static", "0.88",
    "--max-running-requests", "1", "--page-size", "64", "--moe-runner-backend", "flashinfer_trtllm",
    "--disable-shared-experts-fusion", "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
    "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
    "--speculative-moe-runner-backend", "flashinfer_trtllm", "--cuda-graph-backend-decode", "full",
    "--cuda-graph-max-bs-decode", "2", "--cuda-graph-bs-decode", "1", "2", "--kv-cache-dtype", "fp8_e4m3",
    "--speculative-draft-kv-cache-dtype", "fp8_e4m3", "--ple-offload-embedding", "--ple-offload-backend", "pinned",
    "--watchdog-timeout", "1800", "--max-mamba-cache-size", "480", "--enable-decode-warmup",
    "--decode-warmup-batch-sizes", "2", "1", "--enable-linear-replayssm-spec",
    "--model-loader-extra-config", '{"enable_multithread_load":true}', "--decode-warmup-prompt-len", "8192",
    "--chunked-prefill-size", "16384", "--max-prefill-tokens", "16384",
    "--mamba-radix-cache-strategy", "extra_buffer_lazy", "--mamba-track-interval", "256",
    "--cuda-graph-backend-prefill", "disabled", "--tokenizer-worker-num", "1", "--scheduler-recv-interval", "1",
    "--random-seed", "35", "--freeze-gc-after-startup", "--host", "127.0.0.1",
]
MODE_ARGS = {
    "tep4": ["--tensor-parallel-size", "4", "--ep-size", "4"],
    "d1": ["--tensor-parallel-size", "8", "--ep-size", "4", "--attn-cp-size", "2", "--moe-dp-size", "2",
           "--nnodes", "2"],
    # one-node smoke form of D1 (W 2: mains 0-1 run the layers as TP2 EP2, helpers 2-3 hold lm_head vocab/4)
    "d1mini": ["--tensor-parallel-size", "4", "--ep-size", "2", "--attn-cp-size", "2", "--moe-dp-size", "2"],
    "tp2": ["--tensor-parallel-size", "2", "--ep-size", "2"],  # the smoke form's greedy reference (same layer math)
}
JIT_ENV = {  # bin/q38jit.py env: node-local caches under /q38jit (warm across the boots of one job)
    "XDG_CACHE_HOME": "/q38jit/xdg", "TORCH_HOME": "/q38jit/torch-home", "TRITON_CACHE_DIR": "/q38jit/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/q38jit/inductor", "TORCH_EXTENSIONS_DIR": "/q38jit/torch-ext",
    "CUDA_CACHE_PATH": "/q38jit/nv", "TILELANG_CACHE_DIR": "/q38jit/tilelang", "FLASHINFER_WORKSPACE_BASE": "/q38jit/fi",
    "FLASHINFER_CACHE_DIR": "/q38jit/fi-cache", "TVM_FFI_CACHE_DIR": "/q38jit/tvm-ffi",
    "SGLANG_CACHE_DIR": "/q38jit/sglang", "SGLANG_JIT_CACHE_DIR": "/q38jit/sglang-jit",
}
SERVE_ENV = {"SGLANG_NUMA_BIND_V2": "0", "SGLANG_TIMEOUT_KEEP_ALIVE": "1800", "HF_HUB_OFFLINE": "1",
             "HF_DATASETS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
D1_ENV = {"SGLANG_Q38_D1_HELPER": "1",  # the D1 mode; EDGE keys = recv_reqs over shm/TCP (tep8c a2 form)
          "SGLANG_Q35MF_EDGE_SHM_SYNC": "1", "SGLANG_Q35MF_EDGE_SHM_SYNC_MULTIHOST": "1",
          "SGLANG_Q35MF_EDGE_MULTIHOST_TCP": "1", "SGLANG_Q35MF_EDGE_RECV_MULTIHOST": "1"}

PROMPTS = [
    "Explain, step by step, how a binary search tree keeps its keys ordered, and give an insertion example.",
    "Write a Python function that merges two sorted lists without using sorted(), then explain its complexity.",
    "The quick brown fox jumps over the lazy dog. Continue this story for a few paragraphs.",
    "List the planets of the solar system in order from the sun and give one fact about each.",
    "Translate into French and then back into English: 'The meeting was moved to Thursday afternoon.'",
    "A train leaves at 3:40 pm and travels 210 km at 84 km/h. When does it arrive? Show the work.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "def fib(n):\n    # return the n-th Fibonacci number iteratively\n",
]


def pt():
    return time.strftime("%H:%M:%S", time.localtime())


def post(port, payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def probes(port, dump=None):
    out = []
    for kind, sp in (("greedy", {"temperature": 0.0, "max_new_tokens": 64}),
                     ("t07", {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_new_tokens": 256})):
        for i, p in enumerate(PROMPTS):
            s = dict(sp, ignore_eos=True)
            if kind != "greedy":
                s["sampling_seed"] = 1000 + i
            t0 = time.time()
            r = post(port, {"text": p, "sampling_params": s, "return_logprob": True})
            mi = r.get("meta_info", {})
            lp = mi.get("output_token_logprobs") or []
            out.append({"kind": kind, "i": i, "ids": [x[1] for x in lp], "lps": [x[0] for x in lp],
                        "completion_tokens": mi.get("completion_tokens"), "spec_verify_ct": mi.get("spec_verify_ct"),
                        "sec": round(time.time() - t0, 3)})
            print(f"PROBE {kind} {i} toks={mi.get('completion_tokens')} verify_ct={mi.get('spec_verify_ct')} "
                  f"{time.time() - t0:.2f}s", flush=True)
            if dump:  # incremental: a killed job keeps every probe already measured
                dump(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rd", required=True)
    ap.add_argument("--sd", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=list(MODE_ARGS), required=True)
    ap.add_argument("--node-rank", type=int, default=0)
    ap.add_argument("--n0", default="")
    ap.add_argument("--dist-port", type=int, default=29651)
    ap.add_argument("--port", type=int, default=30011)
    ap.add_argument("--timeout-min", type=float, default=35)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--client", action="store_true")
    g.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.rd, exist_ok=True)
    os.makedirs(a.sd, exist_ok=True)
    for d in JIT_ENV.values():
        os.makedirs(d, exist_ok=True)
    env = dict(os.environ, **JIT_ENV, **SERVE_ENV)
    if a.mode == "d1":
        env.update(D1_ENV)
    elif a.mode == "d1mini":  # one host: no EDGE
        env["SGLANG_Q38_D1_HELPER"] = "1"
    for k in [k for k in env if k.startswith("SGLANG_SIMULATE_ACC")]:  # real verify: G1c and AL need it
        del env[k]
    cmd = [sys.executable, "-m", "sglang.launch_server"] + COMMON + MODE_ARGS[a.mode] + ["--port", str(a.port)]
    if a.mode == "d1":
        cmd += ["--node-rank", str(a.node_rank), "--dist-init-addr", f"{a.n0}:{a.dist_port}"]
    logp = os.path.join(a.rd, f"{a.tag}-server.log")
    log = open(logp, "w")
    print(f"{pt()} PC_START tag={a.tag} mode={a.mode} node_rank={a.node_rank} cmd={' '.join(cmd)}", flush=True)
    srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + a.timeout_min * 60
    rc = 0
    try:
        if a.follow:
            end = os.path.join(a.sd, "END")
            while srv.poll() is None and not os.path.exists(end) and time.time() < deadline:
                time.sleep(5)
            print(f"{pt()} PC_FOLLOW_DONE server_rc={srv.poll()} end={os.path.exists(end)}", flush=True)
            rc = 0 if os.path.exists(end) else 3
            if rc:  # node 0 waits on this rank's peers: tell its client to stop waiting
                open(os.path.join(a.sd, "PEER_DEAD"), "w").close()
        else:
            t0 = time.time()
            peer_dead = os.path.join(a.sd, "PEER_DEAD")
            while (srv.poll() is None and time.time() < deadline and not healthy(a.port)
                   and not os.path.exists(peer_dead)):
                time.sleep(10)
            if srv.poll() is not None or not healthy(a.port):
                print(f"{pt()} PC_BOOT_FAIL server_rc={srv.poll()} after {time.time() - t0:.0f}s", flush=True)
                return 2
            boot = time.time() - t0
            print(f"{pt()} PC_READY boot_s={boot:.0f}", flush=True)
            def dump(res):
                with open(os.path.join(a.sd, f"{a.tag}-probes.json"), "w") as f:
                    json.dump({"tag": a.tag, "mode": a.mode, "boot_s": round(boot), "probes": res}, f)

            res = probes(a.port, dump)
            print(f"{pt()} PC_DONE probes={len(res)}", flush=True)
    except Exception as e:  # report and stop the server; the readout shows which probe failed
        print(f"{pt()} PC_ERROR {type(e).__name__}: {e}", flush=True)
        rc = 4
    finally:
        pgid = srv.pid
        if srv.poll() is None and pgid > 0:
            os.killpg(pgid, signal.SIGTERM)
            for _ in range(30):
                if srv.poll() is not None:
                    break
                time.sleep(1)
            if srv.poll() is None:
                os.killpg(pgid, signal.SIGKILL)
        log.close()
        keep = re.compile(r"D1_HELPER_ENGAGED|EDGE|ENGAGED|Traceback|Error|error|Exception|KV Cache is allocated|"
                          r"max_total_num_tokens|Capture cuda graph|capture|ready to roll|Load weight|accept|Killed")
        lines = open(logp, errors="replace").read().splitlines()
        with open(os.path.join(a.sd, f"{a.tag}-keylines.txt"), "w") as f:
            f.write("\n".join([x[:400] for x in lines if keep.search(x)][:600]))
            f.write("\n==== TAIL ====\n" + "\n".join(x[:400] for x in lines[-150:]) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
