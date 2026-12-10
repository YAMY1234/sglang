"""Standalone served-kernel census; emits JSONL, never profiles timed work."""

import argparse
import importlib
import json
import os
import re
import statistics
import subprocess
import threading
import time
import traceback

import torch


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), default=str), flush=True)


class Telemetry:
    def __enter__(self):
        self.rows = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
             "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu",
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()
        return self

    def read(self):
        for line in self.proc.stdout:
            try:
                self.rows.append([float(x.strip()) for x in line.split(",")])
            except ValueError:
                pass

    def __exit__(self, *args):
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.thread.join(timeout=2)

    def summary(self):
        keys = ("sm_mhz", "mem_mhz", "power_w", "power_limit_w", "util_pct")
        return {key: {"median": statistics.median(r[i] for r in self.rows),
                      "min": min(r[i] for r in self.rows),
                      "max": max(r[i] for r in self.rows)}
                for i, key in enumerate(keys)} if self.rows else {}


def prepare(case, calls):
    fn = case["fn"]
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    if case.get("eager_only"):
        class Eager:
            def replay(self):
                return fn()
        return Eager()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # FlashInfer keys recurrent workspaces by stream and exact tensor views.
        for _ in range(3):
            fn()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(calls):
                fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph


def trial(graph, calls, warm_s, time_s):
    start_wall = time.monotonic()
    while time.monotonic() - start_wall < warm_s:
        for _ in range(16):
            graph.replay()
        torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    graph.replay()
    b.record()
    b.synchronize()
    graphs = max(16, min(20000, int(time_s * 1000 / max(a.elapsed_time(b), 0.001))))
    pairs = []
    with Telemetry() as telemetry:
        for _ in range(graphs):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            pairs.append((a, b))
        torch.cuda.synchronize()
    values = sorted(a.elapsed_time(b) / calls for a, b in pairs)
    return dict(ms=statistics.median(values), p10_ms=values[len(values)//10],
                p90_ms=values[len(values)*9//10], graphs=graphs, calls_per_graph=calls,
                telemetry=telemetry.summary())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modules", default="kda_cases,small_cases")
    p.add_argument("--filter", default="")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--warm-s", type=float, default=1.0)
    p.add_argument("--time-s", type=float, default=1.0)
    args = p.parse_args()
    assert args.reps >= 3
    torch.manual_seed(1210)
    torch.set_num_threads(4)
    prop = torch.cuda.get_device_properties(0)
    emit("environment", gpu=prop.name, cc=torch.cuda.get_device_capability(),
         sms=prop.multi_processor_count, torch=torch.__version__,
         claim=os.environ.get("GPOOL_CLAIM"), gpu_id=os.environ.get("CUDA_VISIBLE_DEVICES"),
         slurm_step=os.environ.get("SLURM_STEP_ID"), env={k:v for k,v in os.environ.items()
         if k.startswith(("K31PF_", "SGLANG_K31_", "SGLANG_KDA_"))}, args=vars(args))
    cases = []
    for module in args.modules.split(","):
        try:
            mod = importlib.import_module(module)
            if hasattr(mod, "CASE_FACTORIES"):
                def independent_cases():
                    for factory in mod.CASE_FACTORIES:
                        try:
                            yield factory(torch, "cuda")
                        except Exception:
                            emit("case_error", name=factory.__name__, error=traceback.format_exc())
                source = independent_cases()
            else:
                source = mod.make_cases(torch, "cuda")
            for case in source:
                if args.filter and not re.search(args.filter, case["name"]):
                    continue
                if "error" in case:
                    emit("case_error", **case)
                    continue
                emit("case", **{k:v for k,v in case.items() if k not in ("fn", "check", "inputs", "reset")})
                try:
                    if "check" in case:
                        emit("check", name=case["name"], result=case["check"]())
                    case["graph"] = prepare(case, args.calls)
                    case["timed_calls"] = 1 if case.get("eager_only") else args.calls
                    case["results"] = []
                    cases.append(case)
                    emit("ready", name=case["name"])
                except Exception:
                    emit("case_error", name=case["name"], error=traceback.format_exc())
        except Exception:
            emit("module_error", module=module, error=traceback.format_exc())
    for rep in range(args.reps):
        ordered = cases if rep % 2 == 0 else list(reversed(cases))
        for case in ordered:
            result = trial(case["graph"], case["timed_calls"], args.warm_s, args.time_s)
            case["results"].append(result)
            emit("trial", name=case["name"], rep=rep, order="forward" if rep%2==0 else "reverse", **result)
    for case in cases:
        values = [r["ms"] for r in case["results"]]
        ms = statistics.median(values)
        emit("summary", name=case["name"], median_ms=ms, min_ms=min(values), max_ms=max(values),
             reps=len(values), logical_bytes=case.get("bytes"),
             logical_tb_s=case.get("bytes", 0)/ms/1e9,
             sol_ms=case.get("sol_ms"), layers_stage=case.get("layers_stage"),
             stage_ms=ms*case.get("layers_stage", 0))
    emit("done", cases=len(cases))


if __name__ == "__main__":
    main()
