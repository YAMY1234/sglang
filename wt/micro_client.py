"""Server-level microbenchmarks (run inside the GPU container against a fresh server).

Each one isolates a single cost that the end-to-end benchmark mixes together:
  prefill_cold    TTFT of one request with nothing cached, vs input length (prefill scaling, MFU)
  prefill_cached  TTFT of a 5k-token suffix behind a cached prefix of P tokens (what a cache hit buys,
                  and how much a long prefix still costs through attention)
  decode          steady-state time per output token vs batch size and context length
                  (all requests share a cached prefix so the prefill phase stays short)
All requests are greedy with ignore_eos, so lengths are exact. The cache is flushed between cases.
"""
from __future__ import annotations

import asyncio
import json
import statistics as st
import time
import urllib.request

import aiohttp

# Linear-layer parameters touched per token (embedding and lm_head excluded; lm_head runs on the last token only):
# MLP 64 x 3 x 5120 x 17408 = 17.11B; full attn 16 x 5120 x (12288 q+gate + 2048 kv) + 16 x 6144 x 5120 = 1.68B;
# GDN 48 x 5120 x (16384 qkvz + 96 ba) + 48 x 6144 x 5120 = 5.56B.
LINEAR_PARAMS = 24.35e9
ATTN_LAYERS, Q_HEADS, HEAD_DIM = 16, 24, 256
H100_BF16_DENSE_TFLOPS = 989.0


def prefill_flops(L: int, prefix: int = 0) -> float:
    """Linear 2*N per token plus causal attention QK^T and PV (2 * 2 * heads * dim per query-key pair)."""
    pairs = L * prefix + L * L / 2
    return 2 * LINEAR_PARAMS * L + 4 * Q_HEADS * HEAD_DIM * ATTN_LAYERS * pairs


def _post(url: str, body: dict | None = None, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except Exception:
        return {"text": raw.decode(errors="replace")}


def _flush(url: str) -> None:
    for _ in range(30):  # flush_cache refuses while requests are still running
        try:
            _post(f"{url}/flush_cache")
            return
        except Exception:
            time.sleep(1)


class Tokens:
    """A long stream of real-text token ids from the workload (docs + suffix pool), sliced by offset."""

    def __init__(self, w: dict):
        self.ids = [t for d in w["docs"] for t in d] + list(w["suffix_pool"])

    def take(self, n: int, offset: int = 0) -> list[int]:
        offset %= max(1, len(self.ids) - n)
        if offset + n > len(self.ids):
            raise ValueError(f"need {n} tokens, have {len(self.ids)}")
        return self.ids[offset : offset + n]


async def _stream(s: aiohttp.ClientSession, url: str, ids: list[int], max_new: int) -> dict:
    payload = {"input_ids": ids, "stream": True,
               "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True, "temperature": 0.0}}
    t0 = time.perf_counter()
    stamps, last_n, meta = [], 0, {}
    async with s.post(f"{url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            meta = d.get("meta_info", meta)
            n = meta.get("completion_tokens", 0)
            if n > last_n:
                stamps.append((time.perf_counter(), n))
                last_n = n
    return {"t0": t0, "stamps": stamps, "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "spec_verify_ct": meta.get("spec_verify_ct")}


def _one_shot(url: str, ids: list[int], max_new: int = 1) -> dict:
    t0 = time.perf_counter()
    r = _post(f"{url}/generate", {"input_ids": ids,
                                  "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True, "temperature": 0.0}})
    m = r.get("meta_info", {})
    return {"wall_s": time.perf_counter() - t0, "prompt_tokens": m.get("prompt_tokens"), "cached_tokens": m.get("cached_tokens")}


def prefill_cold(url: str, tok: Tokens, lengths=(1024, 2048, 4096, 8192, 16384, 25000, 32768, 40000), reps: int = 2) -> list[dict]:
    out = []
    for i, L in enumerate(lengths):
        walls = []
        for rep in range(reps):
            _flush(url)
            r = _one_shot(url, tok.take(L, offset=7919 * (i * reps + rep)))
            walls.append(r["wall_s"])
        t = min(walls)
        tf = prefill_flops(L) / t / 1e12
        out.append({"input_len": L, "wall_s": t, "walls": walls, "tok_per_s": L / t,
                    "tflops": tf, "mfu_bf16": tf / H100_BF16_DENSE_TFLOPS})
        print(f"[micro] prefill_cold L={L:>6} {t:.3f}s {L / t:,.0f} tok/s {tf:.0f} TFLOPS (bf16 MFU {tf / H100_BF16_DENSE_TFLOPS:.2f})", flush=True)
    return out


def prefill_cached(url: str, tok: Tokens, prefixes=(0, 8192, 16384, 24576, 32768), suffix: int = 5000) -> list[dict]:
    """Prefix lengths are multiples of 8192 so that a level-3 server holds a state checkpoint right at P."""
    out = []
    for i, P in enumerate(prefixes):
        base = tok.take(P + suffix + 1000, offset=104729 * (i + 1))
        _flush(url)
        if P:
            _one_shot(url, base[:P])  # publish KV + state for the prefix
        walls, cached = [], []
        for rep in range(2):  # different suffixes; the second one also tests reuse after the first
            ids = base[:P] + base[P + rep * 500 : P + rep * 500 + suffix]
            r = _one_shot(url, ids)
            walls.append(r["wall_s"]); cached.append(r["cached_tokens"])
        out.append({"prefix": P, "suffix": suffix, "wall_s": min(walls), "walls": walls, "cached_tokens": cached,
                    "tflops_if_hit": prefill_flops(suffix, P) / min(walls) / 1e12})
        print(f"[micro] prefill_cached P={P:>6} S={suffix} {min(walls):.3f}s cached={cached}", flush=True)
    return out


async def _decode_case(url: str, tok: Tokens, b: int, ctx: int, max_new: int, case: int) -> dict:
    uniq = 256
    P = max(0, ctx - uniq)
    base = tok.take(P + uniq * b, offset=15485863 * (case + 1))
    _flush(url)
    if P:
        _one_shot(url, base[:P])
    prompts = [base[:P] + base[P + j * uniq : P + (j + 1) * uniq] for j in range(b)]
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        rs = await asyncio.gather(*(_stream(s, url, p, max_new) for p in prompts))
    # Steady state: the longest stretch with the most requests decoding at once. Normally that is all b of
    # them, from the last first-token to the first finish; if the server admits fewer than b at a time
    # (they run in waves), it is the widest wave, and achieved_batch says how many really ran together.
    spans = [(r["stamps"][0][0], r["stamps"][-1][0]) for r in rs]
    edges = sorted({t for s in spans for t in s})
    segs = []
    for a, z in zip(edges, edges[1:]):
        k = sum(1 for s0, s1 in spans if s0 <= a and z <= s1)
        if segs and segs[-1][2] == k and segs[-1][1] == a:
            segs[-1] = (segs[-1][0], z, k)
        else:
            segs.append((a, z, k))
    achieved = max(k for _, _, k in segs) if segs else 0
    lo, hi, _ = max((s for s in segs if s[2] == achieved), key=lambda s: s[1] - s[0], default=(0, 0, 0))
    per_req, agg_tokens = [], 0
    for r in rs:
        inside = [(t, n) for t, n in r["stamps"] if lo <= t <= hi]
        if len(inside) >= 2:
            dn = inside[-1][1] - inside[0][1]
            per_req.append((inside[-1][0] - inside[0][0]) / max(1, dn))
            agg_tokens += dn
    window = hi - lo
    tpot = st.median(per_req) if per_req else None
    full = [(r["stamps"][-1][0] - r["stamps"][0][0]) / max(1, r["stamps"][-1][1] - r["stamps"][0][1]) for r in rs]
    res = {"batch": b, "achieved_batch": achieved, "ctx": ctx, "max_new": max_new, "steady_window_s": window,
           "tpot_steady_ms": tpot * 1e3 if tpot else None,
           "decode_tok_per_s": agg_tokens / window if window > 0 else None,
           "tpot_full_ms_median": st.median(full) * 1e3,
           "cached_tokens": [r["cached_tokens"] for r in rs][:4],
           "spec_verify_ct": [r["spec_verify_ct"] for r in rs][:4]}
    print(f"[micro] decode b={b:>3} (ran {achieved:>3} at once) ctx={ctx:>6} tpot={res['tpot_steady_ms'] or float('nan'):.2f}ms "
          f"agg={res['decode_tok_per_s'] or 0:,.0f} tok/s (full-run tpot {res['tpot_full_ms_median']:.2f}ms)", flush=True)
    return res


def decode(url: str, tok: Tokens, max_running: int, max_new: int = 256) -> list[dict]:
    cases = [(b, 20000) for b in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128) if b <= max_running]
    cases += [(b, ctx) for ctx in (2048, 40000) for b in (1, 8, 16) if b <= max_running]
    out = []
    for i, (b, ctx) in enumerate(cases):
        try:
            out.append(asyncio.run(_decode_case(url, tok, b, ctx, max_new, i)))
        except Exception as e:
            out.append({"batch": b, "ctx": ctx, "error": repr(e)})
            print(f"[micro] decode b={b} ctx={ctx} failed: {e!r}", flush=True)
    return out


def run(url: str, w: dict, server_info: dict) -> dict:
    tok = Tokens(w)
    st_ = (server_info.get("internal_states") or [{}])[0]
    max_running = int(st_.get("effective_max_running_requests_per_dp") or 16)
    out = {"max_running": max_running, "memory_usage": st_.get("memory_usage")}
    for name, fn in (("prefill_cold", lambda: prefill_cold(url, tok)),
                     ("prefill_cached", lambda: prefill_cached(url, tok)),
                     ("decode", lambda: decode(url, tok, max_running))):
        t0 = time.time()
        try:
            out[name] = fn()
        except Exception as e:
            out[name + "_error"] = repr(e)
            print(f"[micro] {name} failed: {e!r}", flush=True)
        out[name + "_s"] = time.time() - t0
    _flush(url)
    return out
