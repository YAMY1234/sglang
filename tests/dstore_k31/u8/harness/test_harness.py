#!/usr/bin/env python3
"""Small CPU fixtures; run with python3.12 -I -B harness/test_harness.py."""
import contextlib
import importlib.util
import io
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


reader = module("read_mechanism")
probe_module = module("dstore_probe")
variant_module = module("render_variants")


def parallel():
    return SimpleNamespace(tp_rank=0, pp_rank=0, attn_dp_rank=0, attn_tp_rank=0,
                           dcp_rank=0, attn_dcp_rank=0, dp_rank=None,
                           dcp_group=SimpleNamespace(ranks=[0, 1, 2, 3]))


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value):
        path = self.root / name
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def test_existing_stats_do_not_invent_round_p99_or_landing(self):
        path = self.write("rank.log", "[ATRIUM_SGL] d.gen.0 stats claims=5 gen_dones=4 admit_plan_ms p50=1 p99=2 keeper held_pages=7 adopted=4 apply_calls=10 apply_us_sum=500 apply_us_max=90 mover loads=2 load_bytes=1024\n")
        result = reader.read_logs([path], 0, 2000000000, reader.offset("+00:00"))
        row = result["ranks"]["d.gen.0"][0]
        self.assertEqual(row["rank"]["claims"], 5)
        self.assertEqual(row["keeper"]["held_pages"], 7)
        self.assertEqual(row["mover"]["loads"], 2)
        self.assertIsNone(result["keeper_round_p99_us"])
        self.assertIsNone(result["native_landing_count"])
        self.assertIsNone(row["time"])

    def verdict_log(self, body, stamp="2026-12-11T10:00:01", rank="p.pp3"):
        return f"{stamp} [ATRIUM_SGL] {rank} stats dstore_role=ctx {body}\n"

    def verdict_result(self, text):
        path = self.write("verdict.log", text)
        start = reader.instant("2026-12-11T10:00:00Z")
        result = reader.read_logs([path], start, start + 60, reader.offset("+00:00"))
        return reader.verdict_summary(result)

    def test_verdict_counters_report_exact_stage_and_failed_arm(self):
        result = self.verdict_result(self.verdict_log(
            "dstore_fetch_stage=3 void_count=2 failed_transfer_count=1 verdict_waits=5 verdict_wait_us=900"))
        stage = result["per_rank_stage"]["p.pp3"]
        self.assertEqual([stage[key] for key in reader.VERDICT_KEYS], [2, 1, 5, 900])
        self.assertEqual(stage["stage"], 3)
        self.assertEqual(result["status"], "FAILED_TRANSFER")
        self.assertTrue(result["failed_transfer_observed"])
        self.assertEqual(result["failed_transfer_ranks"], ["p.pp3"])

    def test_verdict_explicit_zero_is_distinct_from_missing(self):
        result = self.verdict_result(self.verdict_log(
            "dstore_fetch_stage=0 void_count=0 failed_transfer_count=0 verdict_waits=0 verdict_wait_us=0"))
        self.assertFalse(result["failed_transfer_observed"])
        missing = self.verdict_result(self.verdict_log("dstore_fetch_stage=0 dstore_void=0"))
        self.assertIsNone(missing["failed_transfer_observed"])
        self.assertEqual(missing["status"], "UNKNOWN")
        self.assertEqual(missing["missing_counter_ranks"], ["p.pp3"])
        self.assertTrue(all(missing["per_rank_stage"]["p.pp3"][key] is None for key in reader.VERDICT_KEYS))

    def test_verdict_untimed_and_outside_window_never_supply_zero(self):
        body = "dstore_fetch_stage=0 void_count=0 failed_transfer_count=0 verdict_waits=0 verdict_wait_us=0"
        result = self.verdict_result(self.verdict_log(body, stamp="") + self.verdict_log(body, stamp="2026-12-11T09:59:59"))
        self.assertIsNone(result["failed_transfer_observed"])
        self.assertFalse(result["per_rank_stage"])

    def test_verdict_multiple_groups_stay_separate_and_reset_cannot_hide_failure(self):
        body = "dstore_fetch_stage=3 void_count=1 failed_transfer_count=1 verdict_waits=0 verdict_wait_us=0"
        zero = "dstore_fetch_stage=3 void_count=0 failed_transfer_count=0 verdict_waits=0 verdict_wait_us=0"
        result = self.verdict_result(self.verdict_log(zero, stamp="2026-12-11T10:00:02") +
                                     self.verdict_log(body) + self.verdict_log(zero, rank="other.pp3"))
        self.assertEqual(len(result["per_rank_stage"]), 2)
        self.assertEqual(result["per_rank_stage"]["p.pp3"]["void_count"], 0)
        self.assertTrue(result["failed_transfer_observed"])
        self.assertEqual(result["failed_transfer_ranks"], ["p.pp3"])

    def test_verdict_decode_rank_is_not_a_prefill_stage(self):
        result = self.verdict_result(self.verdict_log(
            "dstore_fetch_stage=0 void_count=0 failed_transfer_count=0 verdict_waits=0 verdict_wait_us=0").replace(
                "dstore_role=ctx", "dstore_role=gen"))
        self.assertFalse(result["per_rank_stage"])
        self.assertIsNone(result["failed_transfer_observed"])

    def test_verdict_cli_prints_counters_and_writes_readout(self):
        log = self.write("p.log", self.verdict_log(
            "dstore_fetch_stage=3 void_count=1 failed_transfer_count=1 verdict_waits=2 verdict_wait_us=30"))
        target = self.root / "readout.json"
        argv = ["read_mechanism", "logs", "--rank-log", str(log),
                "--start", "2026-12-11T10:00:00Z", "--end", "2026-12-11T10:01:00Z",
                "--log-utc-offset=+00:00", "--out", str(target)]
        out = io.StringIO()
        with patch("sys.argv", argv), contextlib.redirect_stdout(out):
            reader.main()
        printed = json.loads(out.getvalue())["verdict_counters"]
        saved = json.loads(target.read_text())
        self.assertEqual(saved["verdict_counters"], printed)
        self.assertEqual(printed["status"], "FAILED_TRANSFER")
        self.assertIsNone(saved["T2_pass"])

    def test_verdict_bad_numeric_counter_is_refused(self):
        for field in ("void_count=-1", "verdict_waits=0.5", "verdict_wait_us=1e999"):
            with self.assertRaises(ValueError):
                self.verdict_result(self.verdict_log(field))

    def test_native_rounded_usage_remains_nonexact(self):
        path = self.write("d.out", "[2026-12-11 00:00:01 DP0 TP0] Decode batch, #running-req: 2, pre-allocated usage: 0.93, #prealloc-req: 91, #transfer-req: 13, #retracted-req: 0\n")
        start = reader.instant("2026-12-11T08:00:00Z")
        data = reader.read_logs([path], start, start + 2, reader.offset("-08:00"))
        row = next(iter(data["native_decode_series"].values()))[0]
        self.assertEqual(row["preallocated_usage_rounded"], .93)
        self.assertEqual(row["transfer_requests"], 13)
        self.assertIsNone(row["reserved_pages"])
        self.assertFalse(reader.read_logs([path], start + 2, start + 3, reader.offset("-08:00"))["native_decode_series"])

    def test_excerpts_and_invalid_json_do_not_pass(self):
        path = self.write("excerpt.log", "[aria-op excerpt: omitted 1000 lines]\n")
        with self.assertRaises(ValueError):
            reader.read_logs([path], 0, 2e9, reader.offset("+00:00"))
        service = self.write("service.jsonl", '{"t":1,"counters":{}}\nnot json\n')
        with self.assertRaises(ValueError):
            reader.read_service([service], 0, 2)

    def test_service_counter_scope_and_time(self):
        path = self.write("service.jsonl", '{"t":1,"counters":{"claims":2,"landed":9},"msgs":{"CLAIM":4}}\n')
        row = reader.read_service([path], 0, 2)[0]
        self.assertEqual(row["counters"]["claims"], 2)
        self.assertEqual(row["counters"]["landed"], 9)
        self.assertEqual(row["messages"]["CLAIM"], 4)

    def test_member_missing_is_unknown_and_group_size_validated(self):
        result = reader.compare_members({"d0": ["a", "b", "c", "d"]}, {"ranks": {}})
        self.assertIsNone(result["d0"]["held_page_counts_equal_at_latest_samples"])
        with self.assertRaises(ValueError):
            reader.compare_members({"d0": ["a", "a", "c", "d"]}, {"ranks": {}})

    def trace(self, events, **overrides):
        meta = {"host": "h", "complete": True, "dropped": 0, "stream_id": "h.1", "chunk_index": 0, "final": True}
        meta.update(overrides)
        return self.write("trace.json", {"dstore_probe": meta, "traceEvents": events})

    def test_trace_exact_p99_and_allocator_width_once(self):
        events = [{"name": "atrium.keeper.round", "ph": "X", "ts": 1000000 + i, "dur": i + 1,
                   "pid": 1, "args": {"rank": "d0"}} for i in range(100)]
        events += [{"name": "sglang.decode.reserved", "ph": "C", "ts": 1000000, "pid": 1,
                    "args": {"rank": "d0", "allocator_page_tokens": 256, "full_private_tokens": 768}}]
        events += [{"name": "sglang.decode.landed", "ph": "C", "ts": 1000001, "pid": 1,
                    "args": {"rank": "d0", "requests": 2}}]
        result = reader.read_trace([self.trace(events)], 0, 2)
        self.assertEqual(result["keeper"]["h:1:d0"]["p99_us"], 99)
        self.assertEqual(result["reserved_pages_over_time"]["h:1:d0"][0]["reserved_pages"], 3)
        self.assertEqual(result["native_landing_counts"]["h:1:d0"], 2)

    def test_trace_missing_final_overflow_and_gaps_refused(self):
        for override in ({"final": False}, {"dropped": 1}, {"chunk_index": 1}):
            with self.assertRaises(ValueError):
                reader.read_trace([self.trace([], **override)], 0, 2)

    def test_nonintegral_reserved_pages_refused(self):
        event = {"name": "sglang.decode.reserved", "ph": "C", "ts": 1, "pid": 1,
                 "args": {"rank": "d0", "allocator_page_tokens": 256, "full_private_tokens": 257}}
        with self.assertRaises(ValueError):
            reader.read_trace([self.trace([event])], 0, 2)

    def manifest(self, b=.0101):
        runs = []
        for i in range(9):
            aggregate = self.write(f"run{i}.json", {"fixture_run": i, "request_metrics": {"latency": {"tpot": {"p50": b if i % 3 == 1 else .010 + (.0002 if i % 3 == 2 else 0)}}}})
            start, end = i * 10, i * 10 + 9
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
            export = self.write(f"export{i}.json", {"start_time": iso(start), "end_time": iso(end)})
            benchmark = self.write(f"benchmark{i}.out", f"PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns={start * 10**9}, requests_end_ns={end * 10**9})\n")
            conditions = self.write(f"conditions{i}.json", {"fixture_only": True})
            readers = [f"p.pp{pp}" for pp in range(8)]
            no_read_log = self.write(f"read{i}.log", "".join(
                f"{datetime.fromtimestamp(t, timezone.utc).strftime('%FT%T')} [ATRIUM_SGL] {rank} stats plan_miss=2 admit_plan_ms p99=0 mover \n"
                for t in (max(0, start - 1), end + 1) for rank in readers))
            runs.append({"arm": "dstore_no_read" if i % 3 == 1 else "native", "aggregate": str(aggregate),
                         "nodes": ["p0", "p1", "d0", "d1"], "gpu_ids": [0, 1, 2, 3],
                         "shape": "P_PP8_D_TP8_ATTNDP2_DCP4", "replay_sha256": "fixture",
                         "clock_policy": "fixture", "power_limit_w": 1400, "source_sha": "fixture",
                         "start": start, "end": end, "profiled": False,
                         "profile_export": str(export), "benchmark_log": str(benchmark),
                         "clean_completion": True, "conditions_source": str(conditions),
                         "rank_log_utc_offset": "+00:00", "rank_log_timezone_source": str(conditions),
                         "expected_readers": readers, "no_read_logs": [str(no_read_log)]})
        return {"statistic": "p50", "runs": runs}

    def test_aba_three_triplets_and_noise_floor(self):
        result = reader.compare_tpot(self.write("manifest.json", self.manifest()))
        self.assertEqual(result["native_ms"]["n"], 6)
        self.assertEqual(result["dstore_no_read_ms"]["n"], 3)
        self.assertEqual(result["descriptive_classification"], "tied")
        self.assertIsNone(result["verdict"])
        self.assertTrue(all(p["proven"] for p in result["no_read_proofs"]))
        self.assertAlmostEqual(result["aa_noise_floor_ms"], .2)
        slower = reader.compare_tpot(self.write("manifest.json", self.manifest(.011)))
        self.assertEqual(slower["descriptive_classification"], "slower")

    def test_comparison_refuses_missing_repeats_nodes_and_order(self):
        for change in ("repeat", "node", "order"):
            data = self.manifest()
            if change == "repeat":
                data["runs"] = data["runs"][:3]
            elif change == "node":
                data["runs"][1]["nodes"] = ["other"]
            else:
                data["runs"][0]["arm"] = "dstore_no_read"
            with self.assertRaises(ValueError):
                reader.compare_tpot(self.write("manifest.json", data))

    def test_missing_no_read_and_profiled_arm_get_no_verdict(self):
        data = self.manifest()
        data["runs"][1]["no_read_logs"] = []
        data["runs"][1]["no_read_verified"] = True  # unsupported boolean cannot bless absent logs
        data["runs"][4]["profiled"] = True
        result = reader.compare_tpot(self.write("manifest.json", data))
        self.assertIsNone(result["verdict"])
        self.assertEqual(len(result["problems"]), 2)

    def test_duplicate_aggregate_and_mismatched_window_rejected(self):
        data = self.manifest()
        data["runs"][1]["aggregate"] = data["runs"][0]["aggregate"]
        with self.assertRaises(ValueError):
            reader.compare_tpot(self.write("manifest.json", data))
        data = self.manifest()
        data["runs"][1]["start"] += 1
        with self.assertRaises(ValueError):
            reader.compare_tpot(self.write("manifest.json", data))

    def test_missing_conditions_artifact_refused(self):
        data = self.manifest()
        data["runs"][0]["conditions_source"] = "nonexistent"
        with self.assertRaises(OSError):
            reader.compare_tpot(self.write("manifest.json", data))

    def test_no_read_requires_bracketing_all_readers_and_zero_counters(self):
        data = self.manifest()
        run = data["runs"][1]
        log = Path(run["no_read_logs"][0])
        log.write_text(log.read_text().replace("mover ", "mover loads=1 "))
        result = reader.compare_tpot(self.write("manifest.json", data))
        self.assertFalse(result["no_read_proofs"][0]["proven"])

    def test_no_read_does_not_borrow_client_timezone(self):
        data = self.manifest()
        data["runs"][1]["rank_log_utc_offset"] = "+01:00"
        result = reader.compare_tpot(self.write("manifest.json", data))
        self.assertIsNone(result["no_read_proofs"][0]["proven"])

    def test_probe_preserves_return_and_records_whole_round(self):
        emitted = []
        recorder = SimpleNamespace(emit=lambda *args: emitted.append(args))
        times = iter([0, 123000])
        probe = probe_module.Probe(recorder, parallel, wall_ns=lambda: 1000000000, monotonic_ns=lambda: next(times))
        keeper = SimpleNamespace(rank=SimpleNamespace(cfg=SimpleNamespace(name="d0")),
                                 stats=SimpleNamespace(as_dict=lambda: {"received": 2, "adopted": 1}))
        sentinel = object()
        self.assertIs(probe.around_round(lambda obj: sentinel, keeper), sentinel)
        self.assertEqual(emitted[0][0], "atrium.keeper.round")
        self.assertEqual(emitted[0][-1], 123000)
        result = [SimpleNamespace(rid="r1"), SimpleNamespace(rid="r2")]
        self.assertIsNone(probe.after_transferred(result, SimpleNamespace(scheduler=SimpleNamespace(tp_rank=0))))
        self.assertEqual(emitted[-1][-1]["requests"], 2)

    def test_probe_reservation_uses_native_metadata_and_throttles(self):
        emitted = []
        recorder = SimpleNamespace(emit=lambda *args: emitted.append(args))
        queue = SimpleNamespace(pre_allocated_token_counts=lambda: (768, 0),
                                token_to_kv_pool_allocator=SimpleNamespace(page_size=256),
                                transfer_queue=SimpleNamespace(queue=[1, 2]),
                                queue=[SimpleNamespace(waiting_for_input=True)])
        sched = SimpleNamespace(disagg_decode_prealloc_queue=queue, dp_rank=0, tp_rank=3, pp_rank=0)
        probe = probe_module.Probe(recorder, parallel, wall_ns=lambda: 1000000000, monotonic_ns=lambda: 0)
        probe.after_process(None, sched)
        probe.after_process(None, sched)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][-1]["full_private_tokens"], 768)
        self.assertEqual(emitted[0][-1]["waiting_for_input_requests"], 1)

    def test_native_identity_rejects_missing_parallel_state(self):
        with self.assertRaises(AttributeError):
            probe_module.native_identity(SimpleNamespace())
        key, identity = probe_module.native_identity(parallel())
        self.assertIn("attn_dp_rank=0", key)
        self.assertEqual(identity["dcp_group_ranks"], [0, 1, 2, 3])

    def test_writer_produces_complete_trace_stream(self):
        recorder = probe_module.Recorder(self.root, interval_s=.001)
        recorder.emit("atrium.keeper.round", "X", 1000000000, "d0", duration_ns=25000)
        recorder.close()
        result = reader.read_trace(sorted(self.root.glob("trace.*.json")), 0, 2)
        self.assertEqual(next(iter(result["keeper"].values()))["p99_us"], 25)

    def test_capture_deadline_finalizes_without_server_shutdown(self):
        recorder = probe_module.Recorder(self.root, interval_s=.001, end_ns=time.time_ns() + 5_000_000)
        recorder.emit("atrium.keeper.round", "X", time.time_ns(), "d0", duration_ns=25000)
        recorder.thread.join(timeout=1)
        self.assertFalse(recorder.thread.is_alive())
        result = reader.read_trace(sorted(self.root.glob("trace.*.json")), 0, 2e9)
        self.assertEqual(next(iter(result["keeper"].values()))["p99_us"], 25)

    def test_diagnostic_variants_never_enable_probe_on_timing_arms(self):
        native = {"roles": {role: {"env": {}, "args": {}} for role in ("prefill", "decode")}}
        dstore = json.loads(json.dumps(native))
        dstore["roles"]["decode"]["env"] = {"ATRIUM_ROLE": "gen", "SGLANG_PLUGINS": "atrium"}
        result = variant_module.render(dstore, native, "/cluster/probe", "/cluster/output",
                                       "2026-12-11T00:00:00Z", "2026-12-11T00:01:00Z")
        self.assertIn("dstore_mechanism_probe", result["dstore-early-diagnostic"]["roles"]["decode"]["env"]["SGLANG_PLUGINS"])
        for name in ("native-timing", "dstore-timing"):
            self.assertNotIn("DSTORE_MECHANISM_PROBE_DIR", result[name]["roles"]["decode"]["env"])
        dstore["open"] = "OPEN_Q2"
        with self.assertRaises(ValueError):
            variant_module.render(dstore, native, "/cluster/probe", "/cluster/output",
                                  "2026-12-11T00:00:00Z", "2026-12-11T00:01:00Z")


if __name__ == "__main__":
    unittest.main()
