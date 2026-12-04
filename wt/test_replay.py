"""Tests for the end-to-end replay (replay.py): chain detection, tree dependencies, the scheduler's
timing rules, HitSim, and the live client against an in-process fake server with a prefix cache.

    uv run --no-project --with aiohttp python -m unittest test_replay
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest

import replay as RP
import workload as W
from test_workload_variants import FakeTok, fake_corpus, fake_traces


def req(i, t, end, h, L=None, model="m", ch="main"):
    return {"i": i, "t": t, "end": end, "h": list(h), "in": L if L is not None else len(h) * 64, "model": model,
            "ch": ch, "out": 100}


class TestChains(unittest.TestCase):
    def test_extension_fork_seam_model(self):
        s = [req(0, 0, 1, [1, 2, 3]),
             req(1, 2, 3, [1, 2, 3, 4, 5]),            # extends 0
             req(2, 4, 9, [1, 2, 3, 4, 5, 6]),         # extends 1
             req(3, 4.5, 8, [1, 2, 3, 4, 5, 70, 71]),  # starts while 2 runs: a forked worker
             req(4, 10, 11, [1, 2, 3, 4, 5, 6, 7]),    # extends 2
             req(5, 12, 13, [1, 2, 9]),                # keeps a prefix of 4, whose tail is never reused: seam
             req(6, 14, 15, [1, 2, 9, 10], model="x")]  # other model: spawn
        out = RP.r_chains(s, "main")
        c = {i: v[0] for i, v in out.items()}
        self.assertEqual(c[0], "main")
        self.assertEqual({c[1], c[2], c[4], c[5]}, {"main"})
        self.assertNotEqual(c[3], "main")
        self.assertEqual(out[3][1], "main")  # forked from main
        self.assertNotIn(c[6], {"main", c[3]})

    def test_seam_needs_tail_unused(self):
        s = [req(0, 0, 1, [1, 2, 3, 4]),
             req(1, 2, 3, [1, 2, 8]),        # prefix of 0, but 2 later extends 0's full state
             req(2, 4, 5, [1, 2, 3, 4, 5])]
        c = {i: v[0] for i, v in RP.r_chains(s, "main").items()}
        self.assertNotEqual(c[1], c[0])
        self.assertEqual(c[2], c[0])


class TestTree(unittest.TestCase):
    def flat_kept(self, flat, keep):
        kept = []
        for k, i in enumerate(keep):
            r = flat[i]
            kept.append({"k": k, "i": i, "ch": r["ch"], "t": r["t"], "end": r["end"], "input_len": r["in"],
                         "in_trace": r["in"], "cuts": [], "output_len": 10, "h": r["h"], "model": r["model"],
                         "shared_len": 0})
        return kept

    def test_spawn_join_background_orphan(self):
        flat = [req(0, 0, 2, [1, 2]),                          # main 0
                req(1, 3, 4, [50, 51], ch="A"),                # subagent A (foreground)
                req(2, 5, 6, [50, 51, 52], ch="A"),
                req(3, 7, 8, [60], ch="B"),                    # subagent B (background: outlives main 1)
                req(4, 9, 10, [1, 2, 3]),                      # main 1: joins A
                req(5, 11, 30, [60, 61], ch="B"),
                req(6, 31, 32, [1, 2, 3, 4]),                  # main 2: joins B
                req(7, 40, 41, [1, 2, 3, 4, 5], L=50_000),     # main 3: too long (dropped)
                req(8, 42, 43, [80], ch="C")]                  # subagent C: spawned by the dropped main 3
        for i, r in enumerate(flat):
            r["i"] = i
        tree = RP.r_tree(flat, self.flat_kept(flat, [0, 1, 2, 3, 4, 5, 6, 8]), "tr", 0)
        by_i = {r["k"]: r for r in tree["reqs"]}
        k = {i: n for n, i in enumerate([0, 1, 2, 3, 4, 5, 6, 8])}
        self.assertEqual(by_i[k[1]]["deps"], [k[0]])            # A spawned off main 0
        self.assertEqual(by_i[k[2]]["deps"], [k[1]])            # chain predecessor
        self.assertEqual(by_i[k[4]]["deps"], sorted([k[0], k[2]]))  # main 1 joins A only
        self.assertEqual(by_i[k[6]]["deps"], sorted([k[4], k[5]]))  # B joins at main 2
        self.assertEqual(by_i[k[8]]["deps"], [k[6]])            # C hangs off the last kept main turn
        self.assertEqual(tree["chains"]["sa:A"]["kind"], "child")


class TestScheduler(unittest.TestCase):
    def tree(self, gaps, ti=0, chain="main"):
        """One serial chain: request j starts gaps[j-1] s after j-1 ended (recorded); api_time 1 s."""
        reqs, t = [], 0.0
        for j in range(len(gaps) + 1):
            reqs.append({"k": j, "chain": chain, "t": t, "end": t + 1.0, "deps": [j - 1] if j else [],
                         "in_trace": 640, "input_len": 640, "output_len": 5, "cuts": [], "h": list(range(10 + j)),
                         "model": "m", "shared_len": 0})
            if j < len(gaps):
                t += 1.0 + gaps[j]
        return {"ti": ti, "id": f"t{ti}", "reqs": reqs, "chains": {}}

    def drive(self, rp, service=0.5, until=1e9):
        """Event loop with a fixed service time; returns [(time sent, play, k)]."""
        now, inflight, log = 0.0, [], []
        rp.go(now)
        while now < until:
            sends, nxt = rp.poll(now)
            for p, k in sends:
                log.append((now, p, k))
                inflight.append((now + service, p, k))
            if not inflight and nxt is None:
                break
            cand = [x[0] for x in inflight] + ([nxt] if nxt is not None else [])
            now = max(now, min(cand))
            for x in [x for x in inflight if x[0] <= now]:
                inflight.remove(x)
                rp.done(x[1], x[2], now)
        return log

    def test_recorded_gaps_and_global_cap(self):
        rp = RP.Replay([self.tree([3.0, 100.0])], [0], 1, "r", prime=False)
        rp.begin(0.0)
        log = self.drive(rp, until=40)
        t = [x[0] for x in log[:3]]
        self.assertAlmostEqual(t[1] - t[0], 0.5 + 3.0)   # done + recorded gap
        self.assertAlmostEqual(t[2] - t[1], 0.5 + 10.0)  # 100 s idle with nothing in flight -> 10 s

    def test_tree_cap_with_other_lane_busy(self):
        busy = self.tree([0.0] * 2000, ti=1)
        idle = self.tree([1000.0], ti=0)
        rp = RP.Replay([idle, busy], [0, 1], 2, "r", prime=False, seed=1)
        rp.begin(0.0)
        log = self.drive(rp, until=400)
        ts = [x[0] for x in log if x[1].tree["ti"] == 0]
        self.assertGreaterEqual(len(ts), 2)
        self.assertAlmostEqual(ts[1] - ts[0], 0.5 + 300.0, places=6)

    def test_recycle_cycles_all_trees_with_new_markers(self):
        trees = [self.tree([0.0], ti=i) for i in range(3)]
        rp = RP.Replay(trees, [0, 1, 2], 1, "r", prime=False)
        rp.begin(0.0)
        self.drive(rp, until=30)
        seq = [p.tree["ti"] for p in rp.history]
        self.assertEqual(sorted(seq[:3]), [0, 1, 2])          # each tree once before any repeats
        self.assertEqual(seq[3:6], seq[:3])
        marks = [p.mark for p in rp.history]
        self.assertEqual(len(set(marks)), len(marks))          # a recycled tree gets a new marker
        self.assertEqual(rp.history[3].recycle_pass, 1)

    def test_primer_and_t_star(self):
        tr = self.tree([2.0] * 9)
        rp = RP.Replay([tr], [0], 1, "r", prime=True, seed=5)
        primers = rp.begin(0.0)
        p = rp.plays[0]
        self.assertTrue(p.skip)
        self.assertEqual([k for _, k in primers], [max(p.skip)])  # the chain's last request before t*
        log = self.drive(rp, until=60)
        sent = [k for _, _, k in log]
        self.assertEqual(sent[0], max(p.skip) + 1)
        self.assertAlmostEqual(log[0][0], 0.0)                # global min first offset removed

    def test_dag_respected_on_real_shape(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "tr.jsonl")
        fake_traces(path, n_traces=30)
        tf = RP.r_tree_file(path, 0)
        rp = RP.Replay(tf["trees"], tf["measure"], 4, "r", prime=True)
        rp.begin(0.0)
        log = self.drive(rp, service=0.7, until=300)
        done_before = {}
        for t, p, k in log:
            for dep in p.reqs[k]["deps"]:
                if dep not in p.skip:
                    self.assertIn((id(p), dep), done_before)
                    self.assertLessEqual(done_before[(id(p), dep)], t + 1e-9)
            done_before[(id(p), k)] = t + 0.7


class TestHitSimAndClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        path = os.path.join(cls.dir, "tr.jsonl")
        fake_traces(path, n_traces=40)
        cls.tf = RP.r_tree_file(path, 0)
        tp = W.r_trace_plan(path, 0)
        cls.w = W.build_r("x", fake_corpus(2_000), tp, tok=FakeTok(), pool_tokens=200_000)

    def test_hitsim(self):
        r = RP.hitsim(self.tf["trees"], self.tf["warm"], self.tf["measure"], 4, warm_s=30, dur_s=60)
        st = r["measure"]["stats"]
        self.assertGreater(st["requests"], 0)
        self.assertGreater(st["ideal_tokw"], 0.3)
        self.assertLessEqual(max(x["t_send"] for x in r["measure"]["rows"]), 60.0 + 1e-6)

    def test_live_client_isolation(self):
        """Fake server with a block-level prefix cache: measured requests hit only prefixes their own
        play sent (never the warm-up's), prompt and output lengths are exact, deadline honoured."""
        from aiohttp import web

        cache: dict[tuple, str] = {}  # prefix of whole 64-blocks -> phase that inserted it
        seen = []

        async def generate(request):
            body = await request.json()
            ids, n = body["input_ids"], body["sampling_params"]["max_new_tokens"]
            phase = "warm" if state["phase"] == "warm" else "meas"
            hit, owners = 0, set()
            for b in range(len(ids) // 64):
                key = tuple(ids[: (b + 1) * 64])
                if key not in cache:
                    break
                hit, _ = (b + 1) * 64, owners.add(cache[key])
            for b in range(len(ids) // 64):
                cache.setdefault(tuple(ids[: (b + 1) * 64]), phase)
            seen.append((phase, len(ids), hit, owners, n))
            resp = web.StreamResponse()
            await resp.prepare(request)
            await asyncio.sleep(0.01)
            for k in (1, n):
                d = {"meta_info": {"completion_tokens": k, "prompt_tokens": len(ids), "cached_tokens": hit}}
                await resp.write(f"data: {json.dumps(d)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp

        state = {"phase": "warm"}

        async def main():
            app = web.Application(client_max_size=1 << 30)
            app.router.add_post("/generate", generate)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
            import aiohttp

            try:
                async with aiohttp.ClientSession() as s:
                    wp = await RP.run_phase(s, url, self.w["pool"], 0, self.tf["trees"], self.tf["warm"], 3,
                                            "x:warmup", 3.0, False, log=lambda *_: None)
                    state["phase"] = "meas"
                    mp = await RP.run_phase(s, url, self.w["pool"], 0, self.tf["trees"], self.tf["measure"], 3,
                                            "x", 4.0, True, log=lambda *_: None)
                return wp, mp
            finally:
                await runner.cleanup()

        wp, mp = asyncio.run(main())
        meas = [x for x in seen if x[0] == "meas"]
        self.assertTrue(meas)
        for _, L, hit, owners, n in meas:
            self.assertNotIn("warm", owners)  # never a warm-up prefix
        rows = mp["rows"]
        self.assertTrue(rows)
        for r in rows:
            self.assertTrue(r["ok"])
            self.assertEqual(r["prompt_tokens"], r["input_len"])
            self.assertEqual(r["output_tokens"], r["output_len"])
            self.assertLessEqual(r["cached_tokens"], r["shared_len"] + 63)  # server hit <= ideal (block granularity)
        self.assertFalse(any(r["late"] for r in rows))
        s = RP.e2e_summary(mp)
        self.assertEqual(s["requests"], len(rows))
        self.assertGreater(s["inflight_mean"], 0)


if __name__ == "__main__":
    unittest.main()
