"""Server-level microbenchmarks (run inside the GPU container against a fresh server).

Each one isolates a single cost that the end-to-end benchmark mixes together:
  prefill_cold    TTFT of one request with nothing cached, vs input length (prefill scaling, MFU)
  prefill_cached  TTFT of a 5k-token suffix behind a cached prefix of P tokens (what a cache hit buys,
                  and how much a long prefix still costs through attention)
  decode          steady-state time per output token vs batch size and context length
                  (all requests share a cached prefix so the prefill phase stays short)
  residency       how many multi-turn sessions the cache keeps between turns: K sessions take turns
                  round-robin (closed loop, `conc` in flight, each turn = previous prompt + 1k new
                  tokens), K growing; hit vs K shows where KV tokens or state checkpoints run out
  fanout          M siblings sent at once behind one uncached prefix (a subagent fan-out), then a
                  second wave: prefill tokens actually computed vs the ideal (prefix once)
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
    stamps, last_n, meta, out_ids = [], 0, {}, []
    async with s.post(f"{url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            meta = d.get("meta_info", meta)
            chunk = d.get("output_ids")
            if chunk:
                if len(chunk) >= len(out_ids) and chunk[: len(out_ids)] == out_ids:
                    out_ids = list(chunk)
                else:
                    out_ids = out_ids + list(chunk)
            n = meta.get("completion_tokens", 0)
            if n > last_n:
                stamps.append((time.perf_counter(), n))
                last_n = n
    return {"t0": t0, "stamps": stamps, "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "spec_verify_ct": meta.get("spec_verify_ct"),
            "output_ids": out_ids[:last_n] if last_n else out_ids}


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


def _header(tag: int) -> list[int]:
    """Four token ids unique to `tag` (any ids below the vocab size are valid input): prompts with
    different tags never share a prefix, whatever text follows."""
    return [1000 + (tag * 7919 + i * 104729) % 140_000 for i in range(4)]


def _server_load(url: str) -> dict:
    """Pool occupancy from /get_server_info (best effort; field names differ across versions)."""
    try:
        with urllib.request.urlopen(f"{url}/get_server_info", timeout=30) as r:
            info = json.loads(r.read())
        st0 = (info.get("internal_states") or [{}])[0]
        return {k: st0.get(k) for k in ("memory_usage", "token_usage", "mamba_usage", "num_running_reqs")
                if k in st0}
    except Exception as e:
        return {"error": repr(e)[:200]}


async def _closed_loop(s: aiohttp.ClientSession, url: str, jobs: list, conc: int, make, max_new: int,
                       done=None) -> list[dict]:
    """jobs: session ids in send order; at most `conc` in flight and one per session at a time.
    make(sid) -> (prompt ids, info dict); called when the job starts (after its session's previous turn).
    done(sid, result) is called when it finished (result has the generated output_ids)."""
    q: asyncio.Queue = asyncio.Queue()
    for j in jobs:
        q.put_nowait(j)
    locks: dict = {}
    out: list[dict] = []

    async def worker():
        while not q.empty():
            sid = q.get_nowait()
            lock = locks.setdefault(sid, asyncio.Lock())
            async with lock:
                ids, info = make(sid)
                r = await _stream(s, url, ids, max_new)
                if done:
                    done(sid, r)
                t1 = r["stamps"][-1][0] if r["stamps"] else time.perf_counter()
                out.append({**info, "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                            "wall_s": t1 - r["t0"],
                            "ttft_s": (r["stamps"][0][0] - r["t0"]) if r["stamps"] else None})

    await asyncio.gather(*(worker() for _ in range(conc)))
    return out


def residency(url: str, tok: Tokens, ks=(8, 16, 32, 48, 64), L0: int = 16_000, delta: int = 1_000,
              rounds: int = 2, conc: int = 16, max_new: int = 250, lmax: int = 40_000, feed: bool = False) -> list[dict]:
    """Session residency curve. Sessions keep their state across K steps (session i joins at the first
    K > i with a cold first turn). Per K: one unmeasured round to bring every session to a turn
    boundary, then `rounds` measured rounds.
      feed=False: a turn's prompt = its previous prompt + `delta` new tokens (the trace replay's
        semantics: the generated output is not part of the next prompt). The ideal hit is the previous
        prompt, reusable only at a checkpoint where the prompt ends (level 3 keeps one; level 2 does not).
      feed=True: previous prompt + the server's own previous output + `delta` new tokens (a real agent
        loop). The ideal hit is the previous prompt + output, reusable at level 2's request-end checkpoint."""
    n_tok = len(tok.ids)
    assert n_tok > lmax + 1, "token stream too short"
    hist: dict[int, list[int]] = {}   # sid -> last prompt (ids)
    outs: dict[int, list[int]] = {}   # sid -> last generated ids
    pos: dict[int, int] = {}          # sid -> next unread offset of the session's text
    gen: dict[int, int] = {}          # restarts (a session past lmax restarts cold under a new header)

    def make(sid: int):
        prev = hist.get(sid)
        prev_len = 0 if prev is None else len(prev) + (len(outs.get(sid, [])) if feed else 0)
        if prev is not None and prev_len + delta > lmax:
            gen[sid] = gen.get(sid, 0) + 1
            prev, prev_len = None, 0
        if prev is None:
            start = (sid * 104729 * 7 + gen.get(sid, 0) * 15485863) % (n_tok - 2 * lmax)
            ids = _header(sid * 1000 + gen.get(sid, 0)) + tok.ids[start : start + L0]
            pos[sid] = start + L0
        else:
            ids = prev + (outs.get(sid, []) if feed else []) + tok.ids[pos[sid] : pos[sid] + delta]
            pos[sid] += delta
        hist[sid] = ids
        # the last generated token was sampled, never fed, so its KV does not exist
        ideal = max(0, prev_len - 1) if feed and prev is not None else prev_len
        return ids, {"sid": sid, "len": len(ids), "prev": ideal}

    def done(sid: int, r: dict):
        outs[sid] = list(r.get("output_ids") or [])

    out = []
    _flush(url)

    async def main():
        timeout = aiohttp.ClientTimeout(total=7200)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            for K in ks:
                t0 = time.perf_counter()
                await _closed_loop(s, url, list(range(K)), conc, make, max_new, done)  # bring all K to a boundary
                t1 = time.perf_counter()
                rs = await _closed_loop(s, url, [sid for _ in range(rounds) for sid in range(K)], conc, make, max_new, done)
                t2 = time.perf_counter()
                prompt = sum(r["prompt_tokens"] or 0 for r in rs)
                cached = sum(r["cached_tokens"] or 0 for r in rs)
                ideal = sum(r["prev"] for r in rs)
                kept = sum((r["cached_tokens"] or 0) >= 0.9 * r["prev"] for r in rs if r["prev"])
                res = {"K": K, "feed": feed, "requests": len(rs), "hit": cached / prompt, "ideal_hit": ideal / prompt,
                       "hit_over_ideal": cached / ideal if ideal else None,
                       "sessions_retained": kept / max(1, sum(1 for r in rs if r["prev"])),
                       "resident_demand_tokens": sum(len(hist[sid]) + len(outs.get(sid, [])) for sid in range(K)),
                       "new_tokens": prompt - cached, "warm_s": t1 - t0, "measure_s": t2 - t1,
                       "new_tok_per_s": (prompt - cached) / (t2 - t1),
                       "ttft_p50_s": st.median([r["ttft_s"] for r in rs if r["ttft_s"] is not None]),
                       "load": _server_load(url)}
                out.append(res)
                print(f"[micro] residency feed={int(feed)} K={K:>3} demand={res['resident_demand_tokens']:>9,} hit={res['hit']:.3f} "
                      f"(ideal {res['ideal_hit']:.3f}) retained={res['sessions_retained']:.2f} "
                      f"measure={res['measure_s']:.0f}s warm={res['warm_s']:.0f}s", flush=True)

    asyncio.run(main())
    _flush(url)
    return out


def fanout(url: str, tok: Tokens, prefixes=(16_384, 17_000), m: int = 8, suffix: int = 2_000, max_new: int = 32) -> list[dict]:
    """Subagent fan-out: wave 1 sends m siblings at once behind an uncached prefix P (distinct suffixes);
    wave 2 sends m more after wave 1 finished. 17,000 is not a multiple of the 8,192 prefill chunk, so a
    level-3 server has no chunk checkpoint exactly at P; level 2 checkpoints the divergence point."""
    out = []
    n_tok = len(tok.ids)
    for i, P in enumerate(prefixes):
        _flush(url)
        start = (i + 1) * 2_750_159 % (n_tok - P - (2 * m + 1) * suffix)
        base = _header(900_000 + i) + tok.ids[start : start + P]
        tail = tok.ids[start + P : start + P + 2 * m * suffix]

        async def wave(w):
            timeout = aiohttp.ClientTimeout(total=3600)
            async with aiohttp.ClientSession(timeout=timeout) as s:
                t0 = time.perf_counter()
                rs = await asyncio.gather(*(_stream(s, url, base + tail[(w * m + j) * suffix : (w * m + j + 1) * suffix],
                                                    max_new) for j in range(m)))
                return rs, time.perf_counter() - t0

        res = {"prefix": P + 4, "m": m, "suffix": suffix}
        for w in (0, 1):
            rs, wall = asyncio.run(wave(w))
            computed = sum((r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0) for r in rs)
            res[f"wave{w + 1}"] = {"wall_s": wall, "computed_tokens": computed,
                                   "cached": [r["cached_tokens"] for r in rs],
                                   "ttft_max_s": max(r["stamps"][0][0] - r["t0"] for r in rs)}
        res["ideal_wave1"] = P + 4 + m * suffix
        res["ideal_wave2"] = m * suffix
        out.append(res)
        print(f"[micro] fanout P={P:>6} m={m} wave1 computed={res['wave1']['computed_tokens']:,} "
              f"(ideal {res['ideal_wave1']:,}, worst {m * (P + 4 + suffix):,}) {res['wave1']['wall_s']:.2f}s; "
              f"wave2 computed={res['wave2']['computed_tokens']:,} (ideal {res['ideal_wave2']:,})", flush=True)
    _flush(url)
    return out


DEFAULT_PARTS = "prefill_cold,prefill_cached,decode"


def run(url: str, w: dict, server_info: dict, parts: str = DEFAULT_PARTS) -> dict:
    tok = Tokens(w)
    st_ = (server_info.get("internal_states") or [{}])[0]
    max_running = int(st_.get("effective_max_running_requests_per_dp") or 16)
    out = {"max_running": max_running, "memory_usage": st_.get("memory_usage"), "parts": parts}
    fns = {"prefill_cold": lambda: prefill_cold(url, tok),
           "prefill_cached": lambda: prefill_cached(url, tok),
           "decode": lambda: decode(url, tok, max_running),
           "residency": lambda: residency(url, tok),
           "residency_feed": lambda: residency(url, tok, ks=(16, 32, 48), feed=True),
           "residency_probe": lambda: residency(url, tok, ks=(16,), feed=False),
           # Trace-replay semantics (outputs not fed back) across the capacity range: the official measurement.
           "residency_replay": lambda: residency(url, tok, ks=(16, 32, 48), feed=False),
           "fanout": lambda: fanout(url, tok)}
    for name in [x for x in parts.split(",") if x]:
        t0 = time.time()
        try:
            out[name] = fns[name]()
        except Exception as e:
            out[name + "_error"] = repr(e)
            print(f"[micro] {name} failed: {e!r}", flush=True)
        out[name + "_s"] = time.time() - t0
    _flush(url)
    return out
