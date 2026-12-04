"""CPU-only checks for workload variants B/C, the hit simulator and the agentic client.

    cd wt && python3 -m unittest test_workload_variants -v
    # the client test needs aiohttp:
    uv run --no-project --with aiohttp python -m unittest test_workload_variants -v
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import unittest
from dataclasses import asdict

import workload as W


class FakeTok:
    """Every corpus word is its own token id; glue strings map to stable negative ids."""

    def encode(self, text, add_special_tokens=False):
        ws = text.split()
        if ws and all(x.isdigit() for x in ws):
            return [int(x) for x in ws]
        return [-(10_000 + (sum(map(ord, text[i : i + 4])) * 31 + i) % 9000) for i in range(0, len(text), 4)]

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}


def fake_corpus(n_texts=40_000, words=400):
    return [" ".join(str(1_000_000 + i * words + j) for j in range(words)) for i in range(n_texts)]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


class TestVariantA(unittest.TestCase):
    def test_unchanged(self):
        # fingerprint of make_requests + summarize computed from the original (pre-variant) workload.py
        reqs = [asdict(r) for r in W.make_requests(256, 4, 0)]
        blob = json.dumps([reqs, W.summarize({"requests": reqs})], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(blob).hexdigest()[:16], "791b1946e5d5be10")


class TestVariantB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = W.build_b("x", fake_corpus(), 256, 6, 0, tok=FakeTok())

    def test_constraints(self):
        s = W.summarize(self.w)
        self.assertAlmostEqual(s["shared_fraction"], 0.80, delta=0.005)
        for k, target in (("p50", 25_000), ("p90", 38_000), ("p99", 40_000)):
            self.assertLess(abs(s["input"][k] - target) / target, 0.06, k)
        for k, target in (("p50", 250), ("p90", 500), ("p99", 600)):
            self.assertLess(abs(s["output"][k] - target) / target, 0.06, k)

    def test_fixed_boundary(self):
        w = self.w
        sys_ids = w["docs"][0][: W.B_SYS_LEN]
        for f, d in enumerate(w["docs"]):
            self.assertEqual(d[: W.B_SYS_LEN], sys_ids)  # global system prompt shared by all families
        for r in w["requests"]:
            self.assertEqual(r["shared_len"], len(w["docs"][r["family"]]))
            ids = W.prompt_ids(w, r)
            self.assertEqual(len(ids), r["input_len"])
            self.assertGreaterEqual(r["input_len"] - r["shared_len"], W.B_MIN_UNIQUE)


class TestVariantC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = W.build_c("x", fake_corpus(), 32, 0, tok=FakeTok())

    def test_constraints(self):
        s = W.summarize(self.w)
        self.assertAlmostEqual(s["shared_fraction"], 0.80, delta=0.01)
        for k, target in (("p50", 25_000), ("p90", 38_000), ("p99", 40_000)):
            self.assertLess(abs(s["input"][k] - target) / target, 0.06, k)
        for k, target in (("p50", 250), ("p90", 500), ("p99", 600)):
            self.assertLess(abs(s["output"][k] - target) / target, 0.06, k)

    def test_prompts_chain(self):
        w = self.w
        for sess in w["sessions"][:6]:
            for it in sess["items"]:
                p = W.c_prompt(w, sess["sid"], it["idx"])
                self.assertEqual(len(p), it["input_len"])
                if it["kind"] == "turn":
                    prev = W.c_prompt(w, sess["sid"], it["ctx"]) + W.c_stub_output(w, sess["sid"], it["ctx"])
                    self.assertEqual(p[: len(prev)], prev)  # append-only growth
                    self.assertEqual(it["shared_len"], len(prev))
                elif it["kind"] == "start":
                    self.assertEqual(p[: W.C_SYS_LEN], w["sys"])

    def test_live_outputs_replace_stubs(self):
        w = self.w
        sess = w["sessions"][0]
        t = next(it for it in sess["items"] if it["kind"] == "turn")
        fake_out = list(range(-500, -500 - w["sessions"][0]["items"][t["ctx"]]["output_len"], -1))
        p = W.c_prompt(w, 0, t["idx"], outputs={t["ctx"]: fake_out})
        ctx_prompt = W.c_prompt(w, 0, t["ctx"])
        self.assertEqual(p[len(ctx_prompt) : len(ctx_prompt) + len(fake_out)], fake_out)
        self.assertEqual(len(p), t["input_len"])

    def test_plan(self):
        sids = [l["sid"] for lanes in self.w["plan"].values() for l in lanes]
        self.assertEqual(len(sids), len(set(sids)))  # levels never share a session
        for c, lanes in self.w["plan"].items():
            self.assertEqual(len(lanes), int(c))
            st = W.c_plan_stats(self.w["sessions"], lanes)  # every level is representative of the workload
            self.assertAlmostEqual(st["ideal_dplus"], 0.80, delta=0.02, msg=c)
            self.assertLess(abs(st["input_mean"] / 25_000 - 1), 0.08, c)


class TestHitSim(unittest.TestCase):
    def _chain(self, outs, P0=10_000, tool=1500):
        sim, seq = W.HitSim(), list(range(1, P0 + 1))
        per = []
        for n, O in enumerate(outs):
            o = list(range((n + 1) * 10**6, (n + 1) * 10**6 + O))
            before = dict(sim.tot)
            sim.add(list(seq), o)
            per.append({k: sim.tot[k] - before[k] for k in sim.tot})
            seq = seq + o + list(range((n + 1) * 10**7, (n + 1) * 10**7 + tool))
        return per

    def test_multiturn_modes(self):
        per = self._chain([300, 300, 300])
        t1 = per[1]
        self.assertEqual(t1[("dplus", "ideal")], 10_300)
        self.assertEqual(t1[("dplus", "l3")], 10_240)       # last decode-tracked 256 boundary
        self.assertEqual(t1[("dminus", "l3")], 9_984)       # prompt-end checkpoint (64 grid)
        self.assertEqual(t1[("dx", "l2")], 0)               # level 2, end state lies in unrepeated tokens
        self.assertEqual(per[2][("dx", "l2")], 9_984)       # ... so it only ever hits the turn before last
        self.assertEqual(t1[("dplus", "grid")], 8_192)

    def test_branch_displaces_prompt_end(self):
        # short outputs that cross no 256 boundary: with decode insertion the next turn can lose a whole turn
        per = self._chain([300, 100, 100, 300])
        self.assertEqual(per[3][("dminus", "l3")], 13_376)
        self.assertEqual(per[3][("dplus", "l3")], 11_840)

    def test_fixed_prefix(self):
        sim = W.HitSim()
        pre = list(range(1, 20_001))
        sim.add(pre, [-1], record=False)  # warm-up of the family prefix
        sim.add(pre + list(range(10**6, 10**6 + 5000)), [-2] * 10)
        self.assertEqual(sim.tot[("dplus", "l2")], 19_968)
        self.assertEqual(sim.tot[("dplus", "l3")], 19_968)
        self.assertEqual(sim.tot[("dplus", "grid")], 16_384)


class TestAgenticClient(unittest.TestCase):
    def test_against_fake_server(self):
        try:
            from aiohttp import web
        except ImportError:
            self.skipTest("aiohttp not installed")
        import bench_agentic

        w = W.build_c("x", fake_corpus(), 32, 0, tok=FakeTok())
        seen = []

        async def generate(request):
            body = await request.json()
            ids, n = body["input_ids"], body["sampling_params"]["max_new_tokens"]
            seen.append(ids)
            resp = web.StreamResponse()
            await resp.prepare(request)
            out = [-(len(ids) * 7 + i) % 151_000 + 1 for i in range(n)]  # deterministic fake generation
            for k in (1, n):
                d = {"output_ids": out[:k], "meta_info": {"completion_tokens": k, "prompt_tokens": len(ids),
                                                         "cached_tokens": 0}}
                await resp.write(f"data: {json.dumps(d)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp

        async def main():
            app = web.Application(client_max_size=1 << 30)
            app.router.add_post("/generate", generate)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            try:
                reqs = bench_agentic.level_requests(w, 4)
                return await bench_agentic.run_level(url, w, reqs, 4)
            finally:
                await runner.cleanup()

        res = asyncio.run(main())
        self.assertEqual(res["summary"]["num_requests"], sum(l["n"] for l in w["plan"]["4"]))
        for r in res["requests"]:
            self.assertEqual(r["input_len"], r["planned_input_len"])
        # live feed: a turn's prompt must contain the previous item's *generated* ids, not its stub
        turns = [r for r in res["requests"] if r["kind"] == "turn"]
        self.assertTrue(turns)
        r = turns[-1]
        it = w["sessions"][r["sid"]]["items"][r["idx"]]
        o, n = it["new"]
        tail = w["pool"][o : o + n]
        prompt = next(x for x in seen if len(x) == r["input_len"] and x[-n:] == tail)
        ctx = w["sessions"][r["sid"]]["items"][it["ctx"]]
        stub = W.c_stub_output(w, r["sid"], it["ctx"])
        start = ctx["input_len"]
        self.assertNotEqual(prompt[start : start + len(stub)], stub)
        expect = [-(ctx["input_len"] * 7 + i) % 151_000 + 1 for i in range(ctx["output_len"])]
        self.assertEqual(prompt[start : start + len(stub)], expect)


if __name__ == "__main__":
    unittest.main()
