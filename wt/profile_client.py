"""Where does prefill time go on H100? Profile one cold and one warm prefill with SGLang's
torch profiler and break GPU kernel time down by kernel class (runs inside the GPU container).

Cold: cache flushed, a ~25k-token prompt, max_new_tokens=1 (prefill only).
Warm: next request of the same family, so the shared prefix is (partly) a cache hit.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import re
import time
import urllib.request
from collections import defaultdict

from workload import prompt_ids

# Ordered: the first matching class wins. Patterns match lower-cased CUDA kernel names.
CLASSES = [
    # the chunked delta-rule recurrence itself
    ("gdn_core", r"gated_delta|delta_rule|chunk_fwd|chunk_scaled_dot|solve_tril|recompute_w_u|chunk_local_cumsum"
                 r"|fused_recurrent|chunk_gla|fwd_kernel_h|fwd_kernel_o|merge_16x16|kkt|wy_fast"),
    # what runs before it: what the qwen38-fn-rubin "front fusions" target (conv, l2norm, gating, qkv split)
    ("gdn_front", r"causal_conv1d|conv1d|l2norm|gdn_gating|split_qkv|qkvz|fix_query_key_value|gdn"),
    ("attention", r"flash|fmha|attn|attention|batchprefill|batchdecode|prefill_kernel|mha"),
    ("gemm", r"gemm|nvjet|cutlass|xmma|cublas|sm90_|matmul|splitk|deep_gemm"),
    ("norm", r"rmsnorm|layernorm|norm"),
    ("rope", r"rotary|rope"),
    ("activation", r"silu|gelu|act_and_mul|swiglu|sigmoid"),
    ("sampling_logits", r"softmax|sampling|topk|top_k|argmax|log_softmax"),
    ("memcpy_memset", r"memcpy|memset"),
    ("elementwise_copy", r"elementwise|copy|cat_|catarray|index|gather|scatter|fill|reduce|vectorized"),
]
_COMPILED = [(c, re.compile(p)) for c, p in CLASSES]


def classify(name: str) -> str:
    n = name.lower()
    for c, rx in _COMPILED:
        if rx.search(n):
            return c
    return "other"


def _post(url: str, body: dict | None = None, timeout: float = 1800) -> dict:
    data = json.dumps(body or {}).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("SGLANG_PROFILE_ADMIN_KEY"):  # /start_profile and /stop_profile are admin-only (403 without a key)
        headers["Authorization"] = "Bearer " + os.environ["SGLANG_PROFILE_ADMIN_KEY"]
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except Exception:
        return {"text": raw.decode(errors="replace")}


def _load_trace(out_dir: str, wait_s: float = 300) -> tuple[str, dict]:
    t0 = time.time()
    while time.time() - t0 < wait_s:
        files = sorted(glob.glob(os.path.join(out_dir, "**", "*.json*"), recursive=True), key=os.path.getmtime)
        files = [f for f in files if f.endswith((".json", ".json.gz"))]
        if files:
            f = files[-1]
            time.sleep(3)  # let the writer finish
            opener = gzip.open if f.endswith(".gz") else open
            try:
                with opener(f, "rt") as fh:
                    return f, json.load(fh)
            except Exception:
                pass
        time.sleep(3)
    raise TimeoutError(f"no trace in {out_dir}")


def breakdown(trace: dict, top: int = 25) -> dict:
    ev = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    by_class, by_name = defaultdict(float), defaultdict(lambda: [0.0, 0])
    for e in ev:
        d = float(e.get("dur", 0))
        name = e.get("name", "?")
        by_class[classify(name)] += d
        by_name[name][0] += d
        by_name[name][1] += 1
    busy = sum(by_class.values())
    span = (max(e["ts"] + e.get("dur", 0) for e in ev) - min(e["ts"] for e in ev)) if ev else 0.0
    return {
        "gpu_busy_ms": busy / 1e3,
        "gpu_span_ms": span / 1e3,
        "kernels": len(ev),
        "by_class_ms": {k: round(v / 1e3, 3) for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])},
        "by_class_share": {k: round(v / busy, 4) for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])} if busy else {},
        "top_kernels": [
            {"name": n[:160], "ms": round(v[0] / 1e3, 3), "count": v[1], "class": classify(n)}
            for n, v in sorted(by_name.items(), key=lambda kv: -kv[1][0])[:top]
        ],
    }


def _one(url: str, ids: list[int], out_dir: str, tag: str, max_new: int = 1) -> dict:
    d = os.path.join(out_dir, tag)
    os.makedirs(d, exist_ok=True)
    _post(f"{url}/start_profile", {"output_dir": d, "activities": ["CPU", "GPU"], "profile_id": tag})
    t0 = time.perf_counter()
    res = _post(f"{url}/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0, "ignore_eos": True}})
    wall = time.perf_counter() - t0
    _post(f"{url}/stop_profile")
    f, trace = _load_trace(d)
    meta = res.get("meta_info", {})
    return {"tag": tag, "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens"),
            "completion_tokens": meta.get("completion_tokens"), "request_wall_s": wall, "trace_file": f, **breakdown(trace)}


def profile_prefill(url: str, w: dict, out_dir: str, target_len: int = 25000) -> list[dict]:
    reqs = sorted(w["requests"], key=lambda r: abs(r["input_len"] - target_len))
    cold = reqs[0]
    warm = next(r for r in reqs[1:] if r["family"] == cold["family"])
    # warm the server's kernels/caches with an unrelated short request, then start clean
    _post(f"{url}/generate", {"input_ids": prompt_ids(w, cold)[:512], "sampling_params": {"max_new_tokens": 1}})
    _post(f"{url}/flush_cache")
    out = [_one(url, prompt_ids(w, cold), out_dir, "cold"), _one(url, prompt_ids(w, warm), out_dir, "warm"),
           # same prompt again: almost fully cached, so the window is ~all bs=1 decode steps
           _one(url, prompt_ids(w, warm), out_dir, "decode", max_new=64)]
    for o, r in zip(out, (cold, warm, warm)):
        o.update(rid=r["rid"], family=r["family"], input_len=r["input_len"], shared_len=r["shared_len"])
    return out
