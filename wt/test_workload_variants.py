"""CPU-only checks for workload variants B/C/D (A/B/C byte-identical), the hit simulator and the agentic client.

    cd wt && python3 -m unittest test_workload_variants -v   # A/B/C fingerprints, B/C/D constraints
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


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


class TestVariantB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = W.build_b("x", fake_corpus(), 256, 6, 0, tok=FakeTok())

    def test_unchanged(self):
        # whole built workload (fake tokenizer), fingerprinted before variant D was added
        self.assertEqual(fingerprint(self.w), "6a90d4f74dcc15c2")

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

    def test_unchanged(self):
        # whole built workload incl. the level plan (fake tokenizer), fingerprinted before variant D
        self.assertEqual(fingerprint(self.w), "f4bde4b4b2404853")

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


def run_fake_server(w: dict, concurrency: int, warm: bool = False, trace: bool = False):
    """Run bench_agentic (optionally warmup, then run_level) against an in-process fake /generate
    server. Returns (result, list of prompts the server saw)."""
    from aiohttp import web

    import bench_agentic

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
            if warm:
                await bench_agentic.warmup(url, w)
            if trace:
                return await bench_agentic.run_level_r(url, w, concurrency)
            reqs = bench_agentic.level_requests(w, concurrency)
            return await bench_agentic.run_level(url, w, reqs, concurrency)
        finally:
            await runner.cleanup()

    return asyncio.run(main()), seen


def check_live_feed(tc: unittest.TestCase, w: dict, res: dict, seen: list, concurrency: int):
    tc.assertEqual(res["summary"]["num_requests"], sum(l["n"] for l in w["plan"][str(concurrency)]))
    for r in res["requests"]:
        tc.assertEqual(r["input_len"], r["planned_input_len"])
    # live feed: a turn's prompt must contain the previous item's *generated* ids, not its stub
    turns = [r for r in res["requests"] if r["kind"] == "turn"]
    tc.assertTrue(turns)
    r = turns[-1]
    it = w["sessions"][r["sid"]]["items"][r["idx"]]
    o, n = it["new"]
    tail = w["pool"][o : o + n]
    prompt = next(x for x in seen if len(x) == r["input_len"] and x[-n:] == tail)
    ctx = w["sessions"][r["sid"]]["items"][it["ctx"]]
    stub = W.c_stub_output(w, r["sid"], it["ctx"])
    start = ctx["input_len"]
    tc.assertNotEqual(prompt[start : start + len(stub)], stub)
    expect = [-(ctx["input_len"] * 7 + i) % 151_000 + 1 for i in range(ctx["output_len"])]
    tc.assertEqual(prompt[start : start + len(stub)], expect)


class TestAgenticClient(unittest.TestCase):
    def test_against_fake_server(self):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed")
        w = W.build_c("x", fake_corpus(), 32, 0, tok=FakeTok())
        res, seen = run_fake_server(w, 4)
        check_live_feed(self, w, res, seen, 4)

    def test_variant_d_unchanged_client(self):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed")
        w = W.build_d("x", fake_corpus(), 32, 0, tok=FakeTok())
        res, seen = run_fake_server(w, 4, warm=True)
        check_live_feed(self, w, res, seen, 4)
        # warm-up: sys, then every cross-user agent prefix (sys + body_k)
        k = w["spec"]["num_prefixes"]
        self.assertEqual(seen[0], w["sys"])
        for f in range(k):
            self.assertEqual(seen[1 + f], W.d_prefix_ids(w, f))
            self.assertEqual(len(seen[1 + f]), w["spec"]["prefix_len"][f])
        # start items: prompt = sys + agent body + task, i.e. the cross-user prefix comes first
        for r in res["requests"]:
            if r["kind"] == "start":
                it = w["sessions"][r["sid"]]["items"][r["idx"]]
                p = next(x for x in seen if len(x) == r["input_len"] and x[: len(w["sys"])] == w["sys"]
                         and x[-it["new"][1]:] == w["pool"][it["new"][0] : it["new"][0] + it["new"][1]])
                self.assertEqual(len(p), it["input_len"])


class TestVariantD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = W.build_d("x", fake_corpus(), 32, 0, tok=FakeTok())

    def test_constraints(self):
        w = self.w
        s = W.summarize(w)
        st = W.d_stats([it for sess in w["sessions"] for it in sess["items"]])
        self.assertAlmostEqual(st["xshared"], 0.80, delta=0.01)
        for k, target in (("p50", 25_000), ("p90", 38_000), ("p99", 40_000)):
            self.assertLess(abs(s["input"][k] - target) / target, 0.06, k)
        for k, target in (("p50", 250), ("p90", 500), ("p99", 600)):
            self.assertLess(abs(s["output"][k] - target) / target, 0.06, k)
        self.assertGreater(st["ideal_dplus"], st["xshared"] + 0.08)  # own earlier turns come on top
        for c, lanes in w["plan"].items():  # every measured level averages 80% cross-user
            ps = W.d_stats(W._plan_items(w["sessions"], lanes))
            self.assertAlmostEqual(ps["xshared"], 0.80, delta=0.02, msg=c)
            self.assertLess(abs(ps["input_mean"] / 25_000 - 1), 0.08, c)

    def test_cross_user_prefixes(self):
        w = self.w
        pre = {}
        for sess in w["sessions"]:
            for it in sess["items"]:
                p = W.c_prompt(w, sess["sid"], it["idx"])
                self.assertEqual(len(p), it["input_len"])
                self.assertEqual(it["xshared_len"], w["spec"]["prefix_len"][it["fam"]])
                head = p[: it["xshared_len"]]
                self.assertEqual(pre.setdefault(it["fam"], head), head)  # same agent -> same prefix
                if it["kind"] == "turn":
                    prev = W.c_prompt(w, sess["sid"], it["ctx"]) + W.c_stub_output(w, sess["sid"], it["ctx"])
                    self.assertEqual(p[: len(prev)], prev)
        self.assertEqual(len(pre), w["spec"]["num_prefixes"])
        heads = list(pre.values())
        for i in range(len(heads)):  # agents share only the global sys, then diverge
            for j in range(i + 1, len(heads)):
                self.assertEqual(heads[i][: W.D_SYS_LEN], heads[j][: W.D_SYS_LEN])
                self.assertNotEqual(heads[i][W.D_SYS_LEN : W.D_SYS_LEN + 64], heads[j][W.D_SYS_LEN : W.D_SYS_LEN + 64])
        # every cross-user prefix is shared by many sessions (users)
        users = {}
        for r in w["requests"]:
            users.setdefault(r["fam"], set()).add(r["sid"])
        self.assertTrue(all(len(u) >= 8 for u in users.values()), {f: len(u) for f, u in users.items()})



class TestVariantD2(unittest.TestCase):
    """D2: one system prompt for every conversation (~65% of a request) + the conversation's own history;
    request-mean total share 0.80 (the user's reading, 2026-12-04)."""

    @classmethod
    def setUpClass(cls):
        cls.w = W.build_d2("x", fake_corpus(), 32, 0, tok=FakeTok())

    def test_constraints(self):
        w = self.w
        s = W.summarize(w)
        st = W.d2_stats([it for sess in w["sessions"] for it in sess["items"]])
        self.assertAlmostEqual(st["shared_request_mean"], 0.80, delta=0.01)
        self.assertAlmostEqual(st["xshared_request_mean"], w["spec"]["sys_share"], delta=0.01)
        self.assertGreater(st["shared_request_mean"], st["xshared_request_mean"] + 0.10)  # own history on top
        for k, target in (("p50", 25_000), ("p90", 38_000), ("p99", 40_000)):
            self.assertLess(abs(s["input"][k] - target) / target, 0.06, k)
        for k, target in (("p50", 250), ("p90", 500), ("p99", 600)):
            self.assertLess(abs(s["output"][k] - target) / target, 0.06, k)
        for c, lanes in w["plan"].items():  # every measured level averages ~80% shared per request
            ps = W.d2_stats(W._plan_items(w["sessions"], lanes))
            self.assertAlmostEqual(ps["shared_request_mean"], 0.80, delta=0.03, msg=c)
            self.assertLess(abs(ps["input_mean"] / 25_000 - 1), 0.10, c)

    def test_one_system_prompt_and_chaining(self):
        w = self.w
        self.assertEqual(w["spec"]["num_prefixes"], 1)
        P = w["spec"]["prefix_len"][0]
        head = None
        for sess in w["sessions"]:
            for it in sess["items"]:
                p = W.c_prompt(w, sess["sid"], it["idx"])
                self.assertEqual(len(p), it["input_len"])
                self.assertEqual(it["xshared_len"], P)
                head = head or p[:P]
                self.assertEqual(p[:P], head)  # every request of every conversation starts with the same prompt
                if it["kind"] == "turn":
                    prev = W.c_prompt(w, sess["sid"], it["ctx"]) + W.c_stub_output(w, sess["sid"], it["ctx"])
                    self.assertEqual(p[: len(prev)], prev)
                    self.assertEqual(it["shared_len"], len(prev))

    def test_client_and_warmup(self):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed")
        w = self.w
        res, seen = run_fake_server(w, 4, warm=True)
        check_live_feed(self, w, res, seen, 4)
        self.assertEqual(seen[0], w["sys"])
        self.assertEqual(seen[1], W.d_prefix_ids(w, 0))  # the whole system prompt is warmed: hot in production


def fake_traces(path: str, n_traces: int = 80, seed: int = 0) -> None:
    """Weka-format traces with chained hash ids: a main chain (system prompt, then growing turns) and
    subagents that share their own system prompt with each other; contexts run past R_LMAX."""
    import random

    rng = random.Random(seed)
    with open(path, "w") as fh:
        for t in range(n_traces):
            nxt = iter(range(10**9))
            reqs, clock = [], 0.0

            def chain(prefix, turns, start_blocks, step):
                nonlocal clock
                h, out = list(prefix) + [next(nxt) for _ in range(start_blocks)], []
                for _ in range(turns):
                    L = len(h) * 64 - rng.randrange(64)
                    clock += 1.0
                    out.append({"t": clock, "model": "m", "in": L, "out": rng.randrange(20, 3000), "hash_ids": list(h),
                                "type": "s"})
                    h = h[: L // 64] + [next(nxt) for _ in range(rng.randrange(*step) + 1)]
                return out

            sys_main = [next(nxt) for _ in range(rng.randrange(150, 300))]
            reqs += chain(sys_main, rng.randrange(8, 30), 10, (5, 80))
            sys_sub = [next(nxt) for _ in range(rng.randrange(40, 120))]
            for a in range(rng.randrange(1, 5)):
                inner = chain(sys_sub, rng.randrange(3, 25), rng.randrange(2, 60), (10, 120))
                reqs.append({"type": "subagent", "t": inner[0]["t"], "agent_id": f"a{a}", "requests": inner})
            fh.write(json.dumps({"id": f"tr{t:03d}", "block_size": 64, "hash_id_scope": "local", "requests": reqs}) + "\n")


class TestVariantR(unittest.TestCase):
    """R: replay of real traces; synthetic weka-format traces stand in for the dataset here."""

    @classmethod
    def setUpClass(cls):
        import os
        import tempfile

        cls.dir = tempfile.mkdtemp()
        cls.path = os.path.join(cls.dir, "traces.jsonl")
        fake_traces(cls.path)
        cls.tp = W.r_trace_plan(cls.path, 0)
        cls.w = W.build_r("x", fake_corpus(2_000), cls.tp, tok=FakeTok(), pool_tokens=200_000)

    def test_selection(self):
        traces = W.r_load(self.path)
        kept, p = W.r_select(traces, 0)
        self.assertTrue(all(0 < x <= 1 for x in p))
        ncut = 0
        for tr in kept:
            seen = set()
            for r in tr["reqs"]:
                self.assertLessEqual(r["input_len"], W.R_LMAX)
                self.assertEqual(r["input_len"], r["in_trace"] - sum(b - a for a, b in r["cuts"]))
                ncut += bool(r["cuts"])
                n = 0
                while n < len(r["h"]) and r["h"][n] in seen:
                    n += 1
                self.assertEqual(r["shared_len"], W._r_post(r["cuts"], min(n * 64, r["in_trace"])))
                if r["prov"] is not None:  # the provider really holds the whole shared prefix
                    pv = tr["reqs"][r["prov"]]
                    self.assertEqual(pv["h"][:n], r["h"][:n])
                seen.update(r["h"][: r["in_trace"] // 64])
        self.assertGreater(ncut, 0)  # the fake traces' replies are longer than the mapped outputs
        self.assertEqual(W.r_select(traces, 0)[0], kept)  # deterministic

    def test_prompts_follow_hash_ids(self):
        w = self.w
        for ti, reqs in w["reqs"].items():
            ks = sorted(reqs, key=int)
            prompts = {k: W.r_prompt(w, ti, k) for k in ks}
            for k in ks:
                self.assertEqual(len(prompts[k]), reqs[k]["input_len"])
            for a, b in zip(ks, ks[1:]):
                ra, rb = reqs[a], reqs[b]
                ha, hb = ra["h"], rb["h"]
                n = 0
                while n < min(len(ha), len(hb)) and ha[n] == hb[n]:
                    n += 1
                pre = min(n * 64, ra["in_trace"], rb["in_trace"])
                m = W._r_post(ra["cuts"], pre)
                self.assertEqual(m, W._r_post(rb["cuts"], pre))  # the shared content is shortened the same way
                self.assertEqual(prompts[a][:m], prompts[b][:m])
                if m < min(len(prompts[a]), len(prompts[b])):
                    self.assertNotEqual(prompts[a][m], prompts[b][m])

    def test_shortened_history(self):
        # p: 15 full blocks + 40 tokens, reply 500 tokens; r continues right after p (its prompt holds the
        # reply and 460 tokens of new content). With a mapped reply of 100, r loses [1100, 1500).
        p = {"in": 15 * 64 + 40, "out": 500, "h": list(range(16))}
        r = {"in": 1960, "out": 50, "h": list(range(15)) + list(range(100, 116))}
        s = {"in": 3000, "out": 50, "h": r["h"][:30] + list(range(200, 217))}  # continues r
        cuts = W.r_cuts([p, r, s], lambda o: 100)
        self.assertEqual(cuts[r["h"][1100 // 64]], (1100, 1500))
        self.assertEqual(W._r_req_cuts(r["h"], r["in"], cuts)[0], [1100, 1500])
        self.assertEqual(W._r_req_cuts(s["h"], s["in"], cuts)[0], [1100, 1500])  # later prompts cut it too
        self.assertEqual(W._r_req_cuts(p["h"], p["in"], cuts), [])
        self.assertEqual(W._r_post([[1100, 1500]], 1960), 1560)

    def test_plan_reproduces_trace_sharing(self):
        w, tp = self.w, self.tp
        used = []
        for c, lanes in w["plan"].items():
            self.assertEqual(len(lanes), int(c))
            self.assertEqual(len({ln["tr"] for ln in lanes}), int(c))
            used += [ln["tr"] for ln in lanes]
            for ln in lanes:
                for j, s in enumerate(ln["shared"]):  # warm-ups + earlier window requests give the full-history hit
                    self.assertEqual(s, w["reqs"][str(ln["tr"])][str(ln["start"] + j)]["shared_len"])
        self.assertEqual(len(used), len(set(used)))  # no trace in two levels
        st = W.summarize_variant_r(w)
        self.assertEqual(set(st["levels"]), set(w["plan"]))

    def test_client(self):
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed")
        w = self.w
        lanes = w["plan"]["4"]
        res, seen = run_fake_server(w, 4, warm=True, trace=True)
        n_warm = sum(len(ln["warm"]) for ln in lanes)
        n_meas = sum(ln["n"] for ln in lanes)
        self.assertEqual(len(res["warmup"]), n_warm)
        self.assertEqual(res["summary"]["num_requests"], n_meas)
        self.assertEqual(len(seen), n_warm + n_meas)  # global warmup sends nothing for R
        for r in res["requests"]:
            self.assertEqual(r["input_len"], r["planned_input_len"])
            self.assertIn(W.r_prompt(w, r["sid"], r["idx"]), seen)
        for i, ln in enumerate(lanes):  # each lane replays its window in trace order
            ks = [r["idx"] for r in res["requests"] if r["lane"] == i]
            self.assertEqual(ks, list(range(ln["start"], ln["start"] + ln["n"])))


if __name__ == "__main__":
    unittest.main()
