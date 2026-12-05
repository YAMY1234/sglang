#!/usr/bin/env python3
"""单机 decode / prefill 微基准（容器内跑）：
  microbench.py --port 30000 --ctx 30000 --out 400 --batch 1,4,8 --reps 2
每个 batch 档位发 B 个并发流式请求（各自不同的前缀，互不共享缓存），上下文约 ctx 个 token，强制生成 out 个 token。
报：prefill 速度（ctx / TTFT，只有 B=1 时有意义）、每请求 decode tok/s（(out-1) / (结束 - 首 token)）、合计 decode tok/s、
稳态每轮耗时 steady_round_ms（所有请求都在 decode 的那段窗口里，窗口长 × B / chunk 数）和每个 chunk 的平均 token 数（≈ 接受长度）。
内容是确定性的填充文本，MTP 接受长度不代表 AgentX；用来比较后端 / kernel / flag，不用来报绝对数。"""
import argparse, asyncio, json, time, random, statistics, urllib.request
import aiohttp

WORDS = ("the scheduler allocates a batch of requests and then the worker runs a forward pass over the model "
         "while the cache stores key value pages for every attention layer so that a later turn can reuse the prefix "
         "def class return import for while if else try except lambda yield async await tensor kernel thread queue "
         "error retry timeout commit branch merge review build test deploy metric latency throughput memory").split()


def make_ctx(seed: int, approx_tokens: int) -> str:
    rnd = random.Random(seed)
    parts, n = [f"Session {seed}. Notes follow.\n"], 0
    while n < approx_tokens:
        k = rnd.randint(8, 20)
        parts.append(f"[{n}] " + " ".join(rnd.choice(WORDS) for _ in range(k)) + ".\n")
        n += k + 6  # 每行约 k+6 个 token（粗估，实际以 usage 为准）
    return "".join(parts)


async def one(session, url, model, ctx, out):
    body = dict(model=model, stream=True, stream_options={"include_usage": True}, max_tokens=out, ignore_eos=True,
                messages=[{"role": "user", "content": ctx + "\nSummarize the notes above in great detail, section by section."}])
    t0 = time.perf_counter(); t_first = None; usage = None; ts = []
    async with session.post(url, json=body) as resp:
        async for raw in resp.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if t_first is None and d.get("choices"):
                delta = d["choices"][0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    t_first = time.perf_counter()
            if d.get("choices") and (d["choices"][0].get("delta", {}).get("content") or d["choices"][0].get("delta", {}).get("reasoning_content")):
                ts.append(time.perf_counter())  # 每个 decode 轮发一个 chunk（stream_interval=1）
    t1 = time.perf_counter()
    return dict(ttft=t_first - t0, dec_s=t1 - t_first, ts=ts, prompt=usage["prompt_tokens"], out=usage["completion_tokens"],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))


def metric(port, name):
    try:
        txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    except Exception:
        return None
    for line in txt.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            return float(line.rsplit(" ", 1)[1])
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True); ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--ctx", type=int, default=30000); ap.add_argument("--out", type=int, default=400)
    ap.add_argument("--batch", default="1,4,8"); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--prime", action="store_true", help="先把每个上下文各发一次（max_tokens=1）放进缓存，再并发重发；这样 B 个请求几乎同时开始 decode，稳态窗口干净")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    seed = a.seed
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await one(s, url, a.model, make_ctx(1, 2000), 64)  # 热身
        for b in [int(x) for x in a.batch.split(",")]:
            for rep in range(a.reps):
                ctxs = [make_ctx(seed + i, a.ctx) for i in range(b)]; seed += b
                if a.prime:
                    for c in ctxs:
                        await one(s, url, a.model, c, 1)
                t0 = time.perf_counter()
                rs = await asyncio.gather(*[one(s, url, a.model, c, a.out) for c in ctxs])
                wall = time.perf_counter() - t0
                per = [(r["out"] - 1) / r["dec_s"] for r in rs]
                # 稳态窗口：所有请求都已出首 token、且都还没结束的那一段；每轮每个请求一个 chunk
                w0 = max(r["ts"][0] for r in rs); w1 = min(r["ts"][-1] for r in rs)
                nin = sum(sum(1 for t in r["ts"] if w0 <= t <= w1) for r in rs)
                steady = dict(steady_s=round(w1 - w0, 2), steady_round_ms=round((w1 - w0) * 1e3 / (nin / b), 2) if w1 > w0 and nin > b else None,
                              tok_per_chunk=round(sum(r["out"] for r in rs) / max(1, sum(len(r["ts"]) for r in rs)), 2))
                print(json.dumps(dict(B=b, rep=rep, prompt_tokens=round(statistics.mean(r["prompt"] for r in rs)), cached=sum(r["cached"] for r in rs),
                                      ttft_s=round(statistics.mean(r["ttft"] for r in rs), 2),
                                      prefill_tok_s=round(sum(r["prompt"] for r in rs) / max(r["ttft"] for r in rs)),
                                      dec_tok_s_per_req=round(statistics.mean(per), 1), dec_tok_s_min=round(min(per), 1),
                                      dec_tok_s_total=round(sum(r["out"] - 1 for r in rs) / max(r["dec_s"] for r in rs), 1),
                                      accept_len=metric(a.port, "sglang:spec_accept_length"), wall_s=round(wall, 1), **steady)), flush=True)


asyncio.run(main())
