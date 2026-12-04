"""Session-chaining closed-loop client for workload variant C (multi-turn agentic). Runs inside the
GPU container next to the server, like bench_client.py.

Each lane replays one session window item by item: turn n's prompt is turn n-1's prompt + turn n-1's
output + the tool result, so the client has to wait for turn n-1 and (in "live" mode) feed back the
token ids the server actually generated. A lane whose window starts mid-segment first replays the
preceding context turn unmeasured (AgentX-style warm-up); all warm-ups finish before timing starts.

    feed="live": previous outputs are the server's real output_ids (token-exact; decode tokens reusable)
    feed="stub": previous outputs are the workload's stub tokens (AgentX/aiperf replay semantics:
                 the history is recorded content, so the server's decode tokens are never reused)

run_level(url, w, reqs, concurrency) mirrors bench_client.run_level and returns the same keys
({"concurrency", "duration", "requests", "summary"}, summary from bench_client.summarize), plus
"feed" and "warmup".
"""
from __future__ import annotations

import asyncio
import json
import time

import aiohttp

from bench_client import summarize
from workload import c_prompt, r_prompt


async def generate(session: aiohttp.ClientSession, url: str, ids: list[int], max_new: int) -> dict:
    """Streaming /generate like bench_client.one, but also returns the generated token ids."""
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True, "temperature": 0.0},
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft, last_n, meta, out_ids = None, 0, {}, []
    async with session.post(f"{url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            meta = d.get("meta_info", meta)
            chunk = d.get("output_ids")
            if chunk:
                # cumulative by default; --incremental-streaming-output sends deltas
                if len(chunk) >= len(out_ids) and chunk[: len(out_ids)] == out_ids:
                    out_ids = list(chunk)
                else:
                    out_ids = out_ids + list(chunk)
            n = meta.get("completion_tokens", 0)
            if n > last_n:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                last_n = n
    e2e = time.perf_counter() - t0
    return {
        "ttft": ttft, "e2e": e2e, "output_tokens": last_n, "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"), "spec_verify_ct": meta.get("spec_verify_ct"),
        "tpot": (e2e - ttft) / max(1, last_n - 1) if ttft else None,
        "output_ids": out_ids[:last_n] if last_n else out_ids,
    }


def level_requests(w: dict, concurrency: int) -> list[dict]:
    """The items one concurrency level replays: one session window per lane (w["plan"])."""
    items = []
    for lane, win in enumerate(w["plan"][str(concurrency)]):
        sess = w["sessions"][win["sid"]]["items"]
        for it in sess[win["start"] : win["start"] + win["n"]]:
            items.append({**{k: it[k] for k in ("rid", "sid", "idx", "kind", "input_len", "output_len",
                                                "shared_len", "shared_len_prompt", "ctx")}, "lane": lane})
    return items


def _windows(reqs: list[dict]) -> list[list[dict]]:
    by: dict[int, list[dict]] = {}
    for r in reqs:
        by.setdefault(r["sid"], []).append(r)
    return [sorted(v, key=lambda r: r["idx"]) for v in by.values()]


def _stub(w: dict, sid: int, idx: int) -> list[int]:
    so, sn = w["sessions"][sid]["items"][idx]["stub"]
    return w["pool"][so : so + sn]


def _new(w: dict, it: dict) -> list[int]:
    o, n = w["sessions"][it["sid"]]["items"][it["idx"]]["new"]
    return w["pool"][o : o + n]


async def run_level(url: str, w: dict, reqs: list[dict], concurrency: int, feed: str = "live",
                    think_time: float = 0.0) -> dict:
    assert feed in ("live", "stub")
    windows = _windows(reqs)
    timeout = aiohttp.ClientTimeout(total=3600)
    ctx: dict[int, list[int]] = {}  # sid -> prompt + output of its latest context-bearing item
    warm: list[dict] = []
    async with aiohttp.ClientSession(timeout=timeout) as s:
        # --- warm-up (unmeasured): rebuild the context a mid-segment window starts from
        sem = asyncio.Semaphore(concurrency)

        async def warm_one(win):
            first = next((it for it in win if it["kind"] != "cold"), None)
            if first is None or first["kind"] != "turn":
                return
            sid, cidx = first["sid"], first["ctx"]
            cit = w["sessions"][sid]["items"][cidx]
            prompt = c_prompt(w, sid, cidx)  # history before the window uses stub outputs
            async with sem:
                res = await generate(s, url, prompt, cit["output_len"])
            out = res.pop("output_ids") if feed == "live" else _stub(w, sid, cidx)
            ctx[sid] = prompt + list(out)
            res.update(rid=cit["rid"], sid=sid, idx=cidx)
            warm.append(res)

        await asyncio.gather(*(warm_one(win) for win in windows))

        # --- measured closed loop: `concurrency` lanes, each takes whole session windows
        q: asyncio.Queue = asyncio.Queue()
        for win in windows:
            q.put_nowait(win)
        out: list[dict] = []

        async def worker():
            while not q.empty():
                win = q.get_nowait()
                for it in win:
                    sid = it["sid"]
                    if it["kind"] == "cold":
                        prompt = _new(w, it)
                    elif it["kind"] == "start":
                        prompt = list(w["sys"]) + _new(w, it)
                    else:
                        prompt = ctx[sid] + _new(w, it)
                    res = await generate(s, url, prompt, it["output_len"])
                    gen_ids = res.pop("output_ids")
                    if it["kind"] != "cold":
                        o = gen_ids if feed == "live" else _stub(w, sid, it["idx"])
                        ctx[sid] = prompt + list(o)
                    res.update(rid=it["rid"], family=sid, sid=sid, idx=it["idx"], kind=it["kind"],
                               input_len=len(prompt), planned_input_len=it["input_len"],
                               shared_len=it["shared_len"] if feed == "live" else it["shared_len_prompt"])
                    out.append(res)
                    if think_time > 0:
                        await asyncio.sleep(think_time)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        dur = time.perf_counter() - t0
    return {"concurrency": concurrency, "duration": dur, "requests": out, "summary": summarize(out, dur),
            "feed": feed, "warmup": warm}


def level_requests_r(w: dict, concurrency: int) -> list[dict]:
    """Variant R: the trace requests one level replays, one trace window per lane (w["plan"])."""
    items = []
    for lane, ln in enumerate(w["plan"][str(concurrency)]):
        for j, shared in enumerate(ln["shared"]):
            k = ln["start"] + j
            r = w["reqs"][str(ln["tr"])][str(k)]
            items.append({"tr": ln["tr"], "k": k, "ch": r["ch"], "input_len": r["input_len"],
                          "output_len": r["output_len"], "shared_len": shared, "lane": lane})
    return items


async def run_level_r(url: str, w: dict, concurrency: int, think_time: float = 0.0) -> dict:
    """Variant R (trace replay): prefill every lane's warm-up providers unmeasured (in trace order per
    lane, lanes in parallel), then `concurrency` lanes each replay their window request by request.
    Prompts are trace blocks (stub replay), built before timing starts. Same return keys as run_level."""
    lanes = w["plan"][str(concurrency)]
    items = level_requests_r(w, concurrency)
    prompts = {(it["tr"], it["k"]): r_prompt(w, it["tr"], it["k"]) for it in items}
    timeout = aiohttp.ClientTimeout(total=3600)
    warm: list[dict] = []
    async with aiohttp.ClientSession(timeout=timeout) as s:
        async def warm_lane(ln):
            for k in ln["warm"]:
                res = await generate(s, url, r_prompt(w, ln["tr"], k), 1)
                res.pop("output_ids", None)
                res.update(tr=ln["tr"], k=k)
                warm.append(res)

        await asyncio.gather(*(warm_lane(ln) for ln in lanes))
        out: list[dict] = []

        async def lane(i):
            for it in (x for x in items if x["lane"] == i):
                prompt = prompts[(it["tr"], it["k"])]
                res = await generate(s, url, prompt, it["output_len"])
                res.pop("output_ids", None)
                res.update(rid=f'{it["tr"]}:{it["k"]}', family=it["tr"], sid=it["tr"], idx=it["k"], kind=it["ch"],
                           input_len=len(prompt), planned_input_len=it["input_len"], shared_len=it["shared_len"],
                           lane=i)
                out.append(res)
                if think_time > 0:
                    await asyncio.sleep(think_time)

        t0 = time.perf_counter()
        await asyncio.gather(*(lane(i) for i in range(len(lanes))))
        dur = time.perf_counter() - t0
    return {"concurrency": concurrency, "duration": dur, "requests": out, "summary": summarize(out, dur),
            "feed": "stub", "warmup": warm}


async def warmup(url: str, w: dict) -> list[dict]:
    """Prefill the shared system prompt once (C's analogue of bench_client.warmup). Variant D also
    prefills each cross-user agent prefix (sys + body_k): shared by many users, hot in production.
    Variant R has no global prefix (hash ids are scoped to one trace): its warm-up is per level."""
    if w.get("spec", {}).get("variant") == "R":
        return []
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        res = await generate(s, url, list(w["sys"]), 1)
        res.pop("output_ids", None)
        out = [res]
        if w.get("spec", {}).get("variant") in ("D", "D2"):
            from workload import d_prefix_ids

            for k in range(w["spec"]["num_prefixes"]):
                r = await generate(s, url, d_prefix_ids(w, k), 1)
                r.pop("output_ids", None)
                out.append(r)
    return out
