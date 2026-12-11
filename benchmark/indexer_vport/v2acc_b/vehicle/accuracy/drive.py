#!/usr/bin/env python3
"""Run OFF/V2/OFF sequentially against one dedicated, quiescent aggregate server.

The caller owns the boot and claim. The control path must be visible identically
to every PP rank. No process or claim is released here. Per-arm cache flushes
preserve internal client re-hits while preventing KV contamination across arms.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

CLIENT_SHA = "9527459343d0c5657fec69db3a733987f369d71fe465de9610d318545473005f"
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_v2_ready(path, timeout, event):
    """Wait with the endpoint quiescent and still OFF until step 1 passes."""
    started = time.monotonic()
    deadline = started + timeout
    while True:
        reason = "marker missing"
        try:
            raw = path.read_bytes()
            marker = json.loads(raw)
            if isinstance(marker, dict) and marker.get("event") == "done":
                if marker.get("verdict") != "PASS":
                    event(event="v2_gate_failed", marker=str(path), proof=marker)
                    raise SystemExit("NO READ: step-1 equality marker completed without PASS")
                event(event="v2_gate_pass", marker=str(path), marker_sha256=hashlib.sha256(raw).hexdigest(),
                      waited_seconds=time.monotonic()-started, proof=marker)
                return
            reason = "marker has not reached event=done"
        except (OSError, ValueError) as error:
            reason = f"{type(error).__name__}: {error}"
        remaining = deadline-time.monotonic()
        event(event="v2_gate_wait", marker=str(path), reason=reason,
              waited_seconds=time.monotonic()-started, remaining_seconds=max(0, remaining))
        if remaining <= 0:
            event(event="v2_gate_timeout", marker=str(path), timeout_seconds=timeout)
            raise SystemExit("NO READ: timed out waiting for step-1 equality PASS; V2 was not enabled")
        time.sleep(min(15, remaining))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--control", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--client", type=Path, default=Path(__file__).parent / "source/acc_tok_client.py")
    p.add_argument("--arm-budget-seconds", type=int, default=3600)
    p.add_argument("--v2-mode", default="vport2")
    p.add_argument("--v2-ready-file", required=True, type=Path,
                   help="step-1 JSON marker; V2 requires event=done and verdict=PASS")
    p.add_argument("--gate-timeout", type=float, default=1800,
                   help="finite seconds to wait after OFF1 for step-1 equality (default 1800)")
    a = p.parse_args()
    if not math.isfinite(a.gate_timeout) or a.gate_timeout <= 0:
        p.error("--gate-timeout must be finite and positive")
    if hashlib.sha256(a.client.read_bytes()).hexdigest() != CLIENT_SHA:
        raise SystemExit("pinned client hash mismatch")
    manifest = json.loads((a.pack / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if hashlib.sha256((a.pack / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"derived pack hash mismatch: {name}")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "pack-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    events = a.out / "driver.jsonl"

    def event(**kw):
        obj = dict(epoch=time.time(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw)
        with events.open("a") as f:
            f.write(json.dumps(obj) + "\n")
        print(json.dumps(obj), flush=True)

    event(event="start", endpoint=a.endpoint, control=str(a.control), client_sha256=CLIENT_SHA,
          pack=manifest, arms=["off1", "v2", "off2"], v2_ready_file=str(a.v2_ready_file),
          gate_timeout_seconds=a.gate_timeout)
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    env.pop("ACC_PASSES", None)
    for arm, mode in (("off1", ""), ("v2", a.v2_mode), ("off2", "")):
        if arm == "v2":
            wait_v2_ready(a.v2_ready_file, a.gate_timeout, event)
        # The previous synchronous client has returned; this endpoint also refuses
        # to flush while any scheduler has pending/running work.
        req = urllib.request.Request(a.endpoint.rstrip("/") + "/flush_cache?timeout=60", method="POST")
        with OPEN.open(req, timeout=90) as r:
            body = r.read().decode()
            if r.status != 200 or not body.startswith("Cache flushed."):
                raise RuntimeError(f"flush failed: status={r.status} body={body[:300]}")
        event(event="flushed", arm=arm, response=body)
        control = {"arm": arm, "SGLANG_K31_IDX_R1210": mode, "SGLANG_DSA_PREFILL_H8": "0"}
        tmp = a.control.with_name(a.control.name + f".v2acc-{os.getpid()}.tmp")
        tmp.write_text(json.dumps(control) + "\n")
        os.replace(tmp, a.control)
        event(event="arm_start", arm=arm, control=control)
        arm_out = a.out / arm / "eval_pre" / "tok"
        arm_out.parent.mkdir(parents=True)
        with (a.out / arm / "client.stdout").open("w") as log:
            run = subprocess.run([sys.executable, "-I", "-B", str(a.client), str(a.pack), str(arm_out),
                                  a.endpoint, "on" if arm == "v2" else arm, "three",
                                  str(a.arm_budget_seconds), "0", "1"], env=env, stdout=log, stderr=subprocess.STDOUT)
        event(event="arm_end", arm=arm, rc=run.returncode)
        if run.returncode:
            raise SystemExit(f"NO READ: {arm} client exit {run.returncode}")
    # Trigger OFF2's exact END_ARM counters on every PP rank. This tiny request
    # is a separately recorded diagnostic, outside all three counted arms.
    control = {"arm": "complete-off", "SGLANG_K31_IDX_R1210": "", "SGLANG_DSA_PREFILL_H8": "0"}
    tmp = a.control.with_name(a.control.name + f".v2acc-{os.getpid()}.tmp")
    tmp.write_text(json.dumps(control) + "\n")
    os.replace(tmp, a.control)
    event(event="final_dump_start", control=control)
    spec = importlib.util.spec_from_file_location("v2acc_pinned_client", a.client)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    model = json.loads((a.out / "off2/eval_pre/tok/DONE.json").read_text())["model"]
    final_probe = client.Client(a.endpoint.rstrip("/"), model).ask(client.PROBE, {"max_tokens": 1})
    final_path = a.out / "final-probe.json"
    final_path.write_text(json.dumps(final_probe, indent=2) + "\n")
    event(event="final_dump", probe=str(final_path), status=final_probe.get("status"),
          error=final_probe.get("error"), counted=False)
    if final_probe.get("status") != 200 or final_probe.get("error") or not final_probe.get("tokens"):
        raise SystemExit("NO READ: final counter-dump probe failed")
    event(event="done")


if __name__ == "__main__":
    main()
