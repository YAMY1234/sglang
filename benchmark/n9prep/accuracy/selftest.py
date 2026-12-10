#!/usr/bin/env python3
"""Small CPU known-answer checks; all records are synthetic and deleted after use."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n9_accuracy_read
import n9_window_read


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def main():
    with tempfile.TemporaryDirectory(prefix="n9-accuracy-selftest-") as td:
        root = Path(td)
        logs, acc = root / "logs", root / "accuracy"
        logs.mkdir()
        controls = [str(root / "ctl" / (g + ".json")) for g in ("group1", "group2")]
        put(acc / "status.json", {"control_files": controls})
        utc = "2026-12-10T11:00:00Z"
        t0 = dt.datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()
        events = []
        for arm in ("OFF1", "OFF2", "ON1", "ON2"):
            h8 = arm.startswith("ON")
            for group, ctl in enumerate(controls):
                for stage in range(8):
                    events.append({"event": "STAT", "arm": "accuracy-" + arm, "h8": h8, "indexer": "", "stage": stage,
                                   "pid": group * 100 + stage, "ctl": ctl, "forward_id": 1, "utc": utc,
                                   "counts": {"forwards": 1, "new_tokens": 8, "cached_tokens": 0,
                                              "h8_calls": 3 if h8 else 0, "trtllm_calls": 0 if h8 else 3, "indexer_calls": {}}})
            for cls, n in (("T1", 50), ("L", 64), ("T2", 50), ("T3", 50)):
                path = acc / arm / "client" / (cls + ".jsonl")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w") as f:
                    for i in range(n):
                        r = {"id": cls + str(i), "cls": cls, "status": 200, "tokens": [" ", "123"] + ["x"] * 62,
                             "logprobs": [-.1] * 64, "answer_ok": True, "cached_tokens": 0}
                        f.write(json.dumps(r) + "\n")
        engine = logs / "server_prefill_w1.out"
        engine.write_text("".join("[k31-r1210] " + json.dumps(r) + "\n" for r in events))
        summary, _ = n9_accuracy_read.read(acc, logs, 10)
        assert summary["primary"] == "PASS", summary
        print("PASS identical 214-record OFF1/OFF2/ON1/ON2 with 16-rank actual-route evidence")
        for arm in ("ON1", "ON2"):
            path = acc / arm / "client" / "T3.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["logprobs"][1] = -.2
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary, _ = n9_accuracy_read.read(acc, logs, 10)
        assert summary["primary"] == "FAIL" and summary["both_moved"] == ["T30"], summary
        print("PASS known moved-in-both item gives PRIMARY FAIL")
        (acc / "ON2" / "client" / "L.jsonl").unlink()
        summary, _ = n9_accuracy_read.read(acc, logs, 10)
        assert summary["primary"] == "VOID", summary
        print("PASS missing 64-record pass gives VOID, not FAIL")

        pp = logs / "ppdiag"
        pp.mkdir()
        events = []
        for group, ctl in enumerate(controls):
            for stage in range(8):
                pid = group * 100 + stage
                (pp / f"fwd-pp{stage}-{pid}.csv").write_text("wall_s,fwd_ms,gap_cpu_ms,gap_dep_ms,new_tokens,cached_tokens,has_load,queue_len\n" +
                    "".join(f"{t0+t},120,5,1,16384,196608,1,20\n" for t in (0, 1, 2)))
                for t, count, event in ((-1, 0, "ACK"), (0, 1, "STAT"), (3, 11, "STAT"), (4.5, 11, "END_ARM")):
                    events.append({"event": event, "arm": "A1", "h8": group == 0, "indexer": "", "stage": stage,
                        "pid": pid, "ctl": ctl, "forward_id": count,
                        "utc": dt.datetime.fromtimestamp(t0 + t, dt.timezone.utc).isoformat(),
                        "counts": {"forwards": count, "new_tokens": count * 16384, "cached_tokens": count * 196608,
                                   "h8_calls": count * 3 if group == 0 else 0,
                                   "trtllm_calls": count * 3 if group else 0, "indexer_calls": {}}})
        engine.write_text("".join("[k31-r1210] " + json.dumps(r) + "\n" for r in events))
        (logs / "server_decode_w1.out").write_text("[2026-12-10 11:00:01 TP0] Decode batch, #running-req: 100, token usage: 0.78, #queue-req: 12\n")
        (logs / "service_metrics-prefill.out").write_text("".join(
            f"N9_POWER host{host} 2026/12/10 11:00:01.000, {gpu}, 2316, 2300, 2300, 100\n"
            for host in range(4) for gpu in range(4)))
        export = logs / "profile_export.jsonl"
        export.write_text("".join(json.dumps({"metadata": {"request_id": str(i), "benchmark_phase": "profiling",
                  "request_start_ns": int((t0 + i) * 1e9), "request_end_ns": int((t0 + i + 1) * 1e9)},
                  "metrics": {"input_sequence_length": {"value": 100}, "output_sequence_length": {"value": 20},
                              "time_to_first_token": {"value": (i + 1) * 1000}}}) + "\n" for i in range(2)))
        manifest = {"logs": str(logs), "ppdiag": str(pp), "log_utc_offset_seconds": 0,
                    "groups": {"group1": [controls[0]], "group2": [controls[1]]}, "client_exports": [str(export)],
                    "windows": [{"name": "A1", "arm": "A1", "start": t0, "end": t0 + 4, "concurrency": 960}]}
        result = n9_window_read.read(manifest)
        w = result["windows"][0]
        assert w["valid"], w["issues"]
        assert len(w["per_stage"]) == 16 and all(r["period_ms"]["mean"] == 126 for r in w["per_stage"])
        assert w["client"]["y_tokens_s_gpu"] == 1.875 and w["client"]["ttft"]["p90"] == 2
        assert w["prefill_new_tok_s"] == {"group1": 12288.0, "group2": 12288.0}
        assert w["engine_routes"][0]["effective_h8"] and not w["engine_routes"][8]["effective_h8"]
        assert len(w["gpu_telemetry"]) == 16 and len(w["temporal_blocks"]) == 3
        print("PASS period 126=120+5+1 on 16 stages; actual crossover routes; newtok/s; y=1.875; TTFT p90=2s")
        old = {**events[0], "event": "END_ARM", "arm": "PREVIOUS", "utc": dt.datetime.fromtimestamp(t0 + .1, dt.timezone.utc).isoformat()}
        engine.write_text(engine.read_text() + "[k31-r1210] " + json.dumps(old) + "\n")
        assert n9_window_read.read(manifest)["windows"][0]["valid"]
        print("PASS previous-arm END_ARM just after nominal start does not contaminate current arm")
        delayed = [{**r, "utc": dt.datetime.fromtimestamp(t0 + .5, dt.timezone.utc).isoformat()}
                   if r["event"] == "ACK" and r["pid"] == 0 else r for r in events]
        engine.write_text("".join("[k31-r1210] " + json.dumps(r) + "\n" for r in delayed))
        bounded = n9_window_read.read(manifest)["windows"][0]
        assert bounded["start"] == t0 + .5 and all(r["n"] == 2 for r in bounded["per_stage"])
        assert bounded["client"]["ttft"]["n"] == 1 and len(bounded["effective_boundaries"]) == 16
        print("PASS latest of16 ACKs clips every CSV and client metric to common effective boundary")
        engine.write_text(engine.read_text().replace('"arm": "A1"', '"arm": "WRONG"', 1))
        result = n9_window_read.read(manifest)
        assert not result["windows"][0]["valid"]
        print("PASS engine/control arm disagreement invalidates attribution")
        pack = root / "fakepack"
        put(pack / "prompts.json", {})
        p = subprocess.run([sys.executable, "-I", "-B", str(HERE / "n9_accuracy.py"), "--pack", str(pack),
                            "--out", str(root / "dry"), "--endpoint", "http://fake.invalid:30000",
                            "--control-files", *controls, "--engine-log-root", str(logs), "--dry-run"], capture_output=True, text=True)
        dry = json.loads(p.stdout)
        assert dry["status"] == "DRY_RUN" and len(dry["collections"]) == 4, p.stdout + p.stderr
        assert not any(Path(c).exists() for c in controls)
        print("PASS dry collector plans all 4 collections; no HTTP, no control writes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
