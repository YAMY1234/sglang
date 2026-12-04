"""Stage-level accuracy check (run once per stage of the optimization stack, not per optimization).

Two measures, both greedy and deterministic:
  long_nll  teacher-forced log-likelihood of the last 4096 tokens of a 16k-token real-text prompt
            (one per workload family): mean NLL, and the argmax token at every position, so two
            configurations can be compared offline for top-1 agreement. Sensitive to small numeric drift
            (FP8 weights, bf16 SSM state) at the long contexts this workload uses.
  gsm8k     exact-match accuracy on the GSM8K test set (non-thinking chat, max 512 new tokens).
            A coarse "did anything break" check on reasoning output.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import time

import aiohttp

from micro_client import _flush, _post

GSM8K = "/results/datasets/gsm8k_test.jsonl"


def long_nll(url: str, w: dict, ctx: int = 16384, scored: int = 4096) -> list[dict]:
    out = []
    for f, doc in enumerate(w["docs"]):
        ids = (doc + w["suffix_pool"])[:ctx]
        _flush(url)
        r = _post(f"{url}/generate", {
            "input_ids": ids, "return_logprob": True, "logprob_start_len": ctx - scored, "top_logprobs_num": 1,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}})
        m = r["meta_info"]
        lps = [x[0] for x in m["input_token_logprobs"] if x[0] is not None]
        top = [x[0][1] if x else None for x in m.get("input_top_logprobs", [])]
        nll = -sum(lps) / len(lps)
        out.append({"family": f, "ctx": ctx, "scored": len(lps), "mean_nll": nll, "ppl": math.exp(nll),
                    "argmax": top, "logprobs": [round(x, 4) for x in lps]})
        print(f"[acc] long_nll family={f} scored={len(lps)} nll={nll:.4f} ppl={math.exp(nll):.3f}", flush=True)
    return out


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


async def _gsm8k(url: str, n: int | None, concurrency: int) -> dict:
    qs = [json.loads(l) for l in open(GSM8K)][:n]
    sem = asyncio.Semaphore(concurrency)
    res: list[dict] = [None] * len(qs)  # type: ignore[list-item]
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as s:

        async def one(i, q):
            body = {"model": "m", "temperature": 0, "max_tokens": 512,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": q["question"] + "\nSolve step by step, then give the final answer as a number on the last line."}]}
            async with sem:
                async with s.post(f"{url}/v1/chat/completions", json=body) as r:
                    d = await r.json()
            text = d["choices"][0]["message"]["content"] or ""
            pred = _last_number(text)
            ok = pred is not None and abs(float(pred) - float(q["answer"])) < 1e-6
            res[i] = {"pred": pred, "gold": q["answer"], "ok": ok}

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i, q) for i, q in enumerate(qs)))
        dur = time.perf_counter() - t0
    acc = sum(r["ok"] for r in res) / len(res)
    print(f"[acc] gsm8k n={len(res)} acc={acc:.4f} ({dur:.0f}s)", flush=True)
    return {"n": len(res), "accuracy": acc, "duration_s": dur, "preds": [r["pred"] for r in res]}


def run(url: str, w: dict, gsm8k_n: int | None = None, concurrency: int = 32) -> dict:
    out = {}
    try:
        out["long_nll"] = long_nll(url, w)
    except Exception as e:
        out["long_nll_error"] = repr(e)
        print(f"[acc] long_nll failed: {e!r}", flush=True)
    try:
        out["gsm8k"] = asyncio.run(_gsm8k(url, gsm8k_n, concurrency))
    except Exception as e:
        out["gsm8k_error"] = repr(e)
        print(f"[acc] gsm8k failed: {e!r}", flush=True)
    _flush(url)
    return out


def compare(a: dict, b: dict) -> dict:
    """Offline: top-1 agreement and NLL delta of run b against reference run a (both bench JSONs)."""
    agree = tot = 0
    dn = []
    for x, y in zip(a["accuracy"]["long_nll"], b["accuracy"]["long_nll"]):
        for p, q in zip(x["argmax"], y["argmax"]):
            if p is not None and q is not None:
                tot += 1
                agree += p == q
        dn.append(y["mean_nll"] - x["mean_nll"])
    return {"top1_agreement": agree / max(1, tot), "positions": tot, "mean_nll_delta": sum(dn) / max(1, len(dn)),
            "gsm8k": (a["accuracy"].get("gsm8k", {}).get("accuracy"), b["accuracy"].get("gsm8k", {}).get("accuracy"))}
