"""Tests for the residency and fan-out microbenchmarks against a fake server whose prefix cache is an
LRU of 64-token blocks with a fixed capacity.

    uv run --no-project --with aiohttp python -m unittest test_micro
"""
from __future__ import annotations

import asyncio
import collections
import json
import random
import threading
import unittest

import micro_client as MC


class FakeLRUServer:
    """/generate with a block-level LRU prefix cache (capacity in blocks) and /flush_cache."""

    def __init__(self, capacity_blocks: int):
        self.cap = capacity_blocks
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.url = None
        self._ready = threading.Event()

    async def generate(self, request):
        from aiohttp import web

        body = await request.json()
        ids, n = body["input_ids"], body["sampling_params"]["max_new_tokens"]
        keys = [hash(tuple(ids[: (b + 1) * 64])) for b in range(len(ids) // 64)]
        hit = 0
        for b, k in enumerate(keys):
            if k not in self.cache:
                break
            self.cache.move_to_end(k)
            hit = (b + 1) * 64
        for k in keys:
            self.cache[k] = True
            self.cache.move_to_end(k)
        while len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        resp = web.StreamResponse()
        await resp.prepare(request)
        await asyncio.sleep(0.002)
        out = [(hash((len(ids), j)) % 140_000) + 1 for j in range(n)]  # deterministic per prompt
        for k in range(1, n + 1):
            out_keys = [hash(tuple(ids + out[: (b + 1) * 64 - len(ids)])) for b in range(len(ids) // 64, (len(ids) + k) // 64)]
            for key in out_keys if k == n else []:   # the finished request's output joins the cache too
                self.cache[key] = True
            d = {"meta_info": {"completion_tokens": k, "prompt_tokens": len(ids), "cached_tokens": hit},
                 "output_ids": out[:k]}
            await resp.write(f"data: {json.dumps(d)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def flush(self, request):
        from aiohttp import web

        self.cache.clear()
        return web.json_response({"ok": True})

    async def info(self, request):
        from aiohttp import web

        return web.json_response({"internal_states": [{"token_usage": len(self.cache) / self.cap}]})

    def start(self):
        def run():
            from aiohttp import web

            async def main():
                app = web.Application(client_max_size=1 << 30)
                app.router.add_post("/generate", self.generate)
                app.router.add_post("/flush_cache", self.flush)
                app.router.add_get("/get_server_info", self.info)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
                self._ready.set()
                while True:
                    await asyncio.sleep(3600)

            asyncio.run(main())

        threading.Thread(target=run, daemon=True).start()
        self._ready.wait(10)
        return self.url


class FakeTokens:
    def __init__(self, n=300_000, seed=0):
        rng = random.Random(seed)
        self.ids = [rng.randrange(1, 150_000) for _ in range(n)]


class TestResidency(unittest.TestCase):
    def test_curve_drops_past_capacity(self):
        srv = FakeLRUServer(capacity_blocks=15_000 // 64)
        url = srv.start()
        res = MC.residency(url, FakeTokens(), ks=(2, 4, 16), L0=2_000, delta=200, rounds=2, conc=4, max_new=4,
                           lmax=8_000)
        by = {r["K"]: r for r in res}
        self.assertGreater(by[2]["hit_over_ideal"], 0.95)   # 2 x ~2.5k tokens fits in 15k
        self.assertGreater(by[4]["hit_over_ideal"], 0.95)
        self.assertLess(by[16]["hit_over_ideal"], 0.2)       # 16 x ~3k round-robin thrashes an LRU of 15k
        self.assertEqual(by[16]["requests"], 32)
        for r in res:
            self.assertGreater(r["ideal_hit"], 0.8)


class TestResidencyFeed(unittest.TestCase):
    def test_feed_reuses_output(self):
        srv = FakeLRUServer(capacity_blocks=10**6)
        url = srv.start()
        res = MC.residency(url, FakeTokens(), ks=(2, 4), L0=2_000, delta=200, rounds=2, conc=4, max_new=100,
                           lmax=8_000, feed=True)
        for r in res:
            self.assertTrue(r["feed"])
            # prompt = previous prompt + previous output + new: the fake caches prompt and output blocks
            self.assertGreater(r["hit_over_ideal"], 0.95)
            self.assertGreater(r["ideal_hit"], 0.85)


class TestFanout(unittest.TestCase):
    def test_waves(self):
        srv = FakeLRUServer(capacity_blocks=10**6)
        url = srv.start()
        res = MC.fanout(url, FakeTokens(), prefixes=(4_096, 4_500), m=4, suffix=300, max_new=4)
        for r in res:
            full = (r["prefix"] // 64) * 64
            # wave 2 finds the whole prefix (block granularity) for every sibling
            self.assertEqual(r["wave2"]["computed_tokens"], 4 * (r["prefix"] + 300 - full))
            self.assertLessEqual(r["wave1"]["computed_tokens"], 4 * (r["prefix"] + 300))


if __name__ == "__main__":
    unittest.main()
