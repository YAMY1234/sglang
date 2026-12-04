"""Closed-loop streaming client for SGLang's native /generate endpoint (runs inside the GPU container)."""
from __future__ import annotations

import asyncio
import json
import time

import aiohttp

from workload import prompt_ids


async def one(session: aiohttp.ClientSession, url: str, ids: list[int], max_new: int) -> dict:
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True, "temperature": 0.0},
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft, last_n, stamps, meta = None, 0, [], {}
    async with session.post(f"{url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            meta = d.get("meta_info", meta)
            n = meta.get("completion_tokens", 0)
            if n > last_n:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                stamps.append((now, n - last_n))
                last_n = n
    e2e = time.perf_counter() - t0
    return {
        "ttft": ttft, "e2e": e2e, "output_tokens": last_n, "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"), "spec_verify_ct": meta.get("spec_verify_ct"),
        "tpot": (e2e - ttft) / max(1, last_n - 1) if ttft else None,
    }


async def run_level(url: str, w: dict, reqs: list[dict], concurrency: int) -> dict:
    q: asyncio.Queue = asyncio.Queue()
    for r in reqs:
        q.put_nowait(r)
    out: list[dict] = []
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as s:

        async def worker():
            while not q.empty():
                r = q.get_nowait()
                res = await one(s, url, prompt_ids(w, r), r["output_len"])
                res.update(rid=r["rid"], family=r["family"], input_len=r["input_len"], shared_len=r["shared_len"])
                out.append(res)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        dur = time.perf_counter() - t0
    return {"concurrency": concurrency, "duration": dur, "requests": out, "summary": summarize(out, dur)}


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(rs: list[dict], dur: float) -> dict:
    prompt = sum(r["prompt_tokens"] or 0 for r in rs)
    cached = sum(r["cached_tokens"] or 0 for r in rs)
    outtok = sum(r["output_tokens"] for r in rs)
    s = {
        "num_requests": len(rs),
        "duration_s": dur,
        "req_per_s": len(rs) / dur,
        "output_tok_per_s": outtok / dur,
        "input_tok_per_s": prompt / dur,
        "uncached_input_tok_per_s": (prompt - cached) / dur,
        "cache_hit_rate": cached / prompt if prompt else None,
        "ideal_cache_hit_rate": sum(r["shared_len"] for r in rs) / prompt if prompt else None,
    }
    for name in ("ttft", "tpot", "e2e"):
        for p in (0.5, 0.9, 0.99):
            s[f"{name}_p{int(p * 100)}"] = pct([r[name] for r in rs], p)
        vals = [r[name] for r in rs if r[name] is not None]
        s[f"{name}_mean"] = sum(vals) / len(vals) if vals else None
    sv = [r["spec_verify_ct"] for r in rs if r.get("spec_verify_ct")]
    if sv:
        s["spec_accept_len"] = outtok / sum(sv)
    return s


async def warmup(url: str, w: dict) -> list[dict]:
    """Prefill each family's longest shared prefix once, like a long-running server would have."""
    longest = {}
    for r in w["requests"]:
        longest[r["family"]] = max(longest.get(r["family"], 0), r["shared_len"])
    timeout = aiohttp.ClientTimeout(total=3600)
    res = []
    async with aiohttp.ClientSession(timeout=timeout) as s:
        for f, n in sorted(longest.items()):
            res.append(await one(s, url, w["docs"][f][:n], 1))
    return res


PROBE_RIDS = list(range(240, 256))  # never used by the throughput sweep (it uses the first 120)


async def prefix_probe(url: str, w: dict, n: int = 8, max_new: int = 64) -> list[dict]:
    """Correctness of prefix reuse: flush the cache, then run `n` long requests one at a time
    (later ones share a family prefix with earlier ones, so they hit the cache when the config
    allows it). Greedy tokens + logprobs are compared offline against a --disable-radix-cache run."""
    reqs = [r for r in w["requests"] if r["rid"] in PROBE_RIDS]
    # order so every family appears early and then again (second visit can hit)
    reqs = sorted(reqs, key=lambda r: (r["family"], r["rid"]))
    by_fam: dict[int, list] = {}
    for r in reqs:
        by_fam.setdefault(r["family"], []).append(r)
    order = [fam[i] for i in range(4) for fam in by_fam.values() if i < len(fam)][:n]
    out = []
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        async with s.post(f"{url}/flush_cache") as resp:
            await resp.read()
        for r in order:
            body = {"input_ids": prompt_ids(w, r), "return_logprob": True,
                    "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0, "ignore_eos": True}}
            async with s.post(f"{url}/generate", json=body) as resp:
                d = await resp.json()
            m = d["meta_info"]
            lps = m.get("output_token_logprobs") or []
            out.append({"rid": r["rid"], "family": r["family"], "shared_len": r["shared_len"],
                        "cached_tokens": m.get("cached_tokens"),
                        "output_ids": [t[1] for t in lps], "logprobs": [t[0] for t in lps]})
    return out


CORRECTNESS_PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is 37 * 43? Show your work step by step.",
    "Translate to French: 'The weather is nice today, let's go for a walk.'",
    "List the planets of the solar system in order from the Sun.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
]


async def correctness(url: str) -> list[dict]:
    """Greedy chat completions; compared across configurations offline."""
    out = []
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        for p in CORRECTNESS_PROMPTS:
            body = {
                "model": "m",
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 160,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            async with s.post(f"{url}/v1/chat/completions", json=body) as r:
                d = await r.json()
            out.append({"prompt": p, "text": d["choices"][0]["message"]["content"]})
    return out
