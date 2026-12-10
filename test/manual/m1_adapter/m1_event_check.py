#!/usr/bin/env python3
"""One-GPU adapter event check; no serving-performance or native-poster claim.

Runs the unchanged F2 v6 E1-E4 first, then source-extracted M1 COW methods.
The load stand-in is a delayed CUDA write; its counter enqueues wait_event and
never synchronizes the host. This is the native Atrium half's required contract,
not a test of an Atrium implementation. Slot 1 (COW source), 2 (COW destination),
and 3 (private load destination) are disjoint. Both local copy and forward read
run on F; the load runs on D. Negative controls remove the data wait or falsely
use the loading slot as a COW source and must produce unequal bytes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f2_event_check_v6 as f2
from m1_test_support import adapter_env, extract_methods, queue_batch, verdict_adapter
import torch


class Pool:
    kda_fold_pending = None

    def __init__(self, rows):
        self.rows = rows

    def copy_from(self, src, dst):
        self.rows[dst] = self.rows[src]


class NativeCounter:
    consumer_index = 0

    def __init__(self, stream, event, drop_wait=False):
        self.stream, self.event, self.drop_wait = stream, event, drop_wait
        self.calls = []

    def wait_until(self, layer):
        self.calls.append(layer)
        if not self.drop_wait:
            self.stream.wait_event(self.event)


def cow_trial(src, gpu, bypass, *, drop_wait=False, source_is_load=False):
    """Record order and bytes; host launch must return while load is pending."""
    torch.cuda.synchronize()
    rows = torch.zeros((4, f2.W), dtype=torch.int32, device=f2.DEV)
    rows[1] = 17
    torch.cuda.synchronize()
    load_done, cow_done, read_done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    counter = NativeCounter(gpu.F, load_done, drop_wait)
    pool = SimpleNamespace(
        mamba_pool=Pool(rows), layer_transfer_counter=counter,
        _external_linker_cow_counter=counter,
        mamba_map={40: 0}, start_layer=40,
        _pending_cow=None, _cow_per_layer_logged=False,
    )
    methods = extract_methods(
        src, "mem_cache/memory_pool.py", "HybridReqToTokenPool",
        ["copy_mamba_state", "mamba2_layer_index"],
        {"envs": adapter_env(cow=bypass), "MambaPool": Pool},
    )
    for name, func in methods.items():
        setattr(pool, name, types.MethodType(func, pool))
    # All index tensors are constructed before the delay-sensitive enqueue.
    with torch.cuda.stream(gpu.F):
        source = f2.dev([3 if source_is_load else 1])
        target = f2.dev([2])
        read_indices = f2.dev([2, 3])
    torch.cuda.synchronize()
    with torch.cuda.stream(gpu.D):
        torch.cuda._sleep(int(gpu.ms * gpu.cycles_per_ms))
        rows[3] = 91
        load_done.record()
    call_start = time.perf_counter()
    with torch.cuda.stream(gpu.F):
        pool.copy_mamba_state(source, target)
        before_layer_calls = list(counter.calls)
        cow_done.record()
        pool.mamba2_layer_index(40)
        out = rows[read_indices].clone()
        read_done.record()
    call_ms = (time.perf_counter() - call_start) * 1e3
    pending_after_launch = not load_done.query()
    read_done.synchronize()  # result boundary, never part of launch
    torch.cuda.synchronize()
    expected = torch.empty_like(out)
    expected[0] = 91 if source_is_load else 17
    expected[1] = 91
    same = bool(torch.equal(out, expected))
    return {
        "bypass": bypass, "drop_wait": drop_wait, "source_is_load": source_is_load,
        "pending_after_launch": pending_after_launch,
        "cow_wait_calls": before_layer_calls, "all_wait_calls": counter.calls,
        "same_bytes": same,
        "cow_minus_load_ms": load_done.elapsed_time(cow_done),
        "read_minus_load_ms": load_done.elapsed_time(read_done),
        "launch_call_ms_label_only": call_ms,
    }


def run_cow(src, gpu):
    # Warm up generic torch indexing/copy kernels, then retain three A/B/A orders.
    cow_trial(src, gpu, False)
    trials = [cow_trial(src, gpu, bypass) for _ in range(3) for bypass in (False, True, False)]
    negatives = [cow_trial(src, gpu, True, drop_wait=True),
                 cow_trial(src, gpu, True, source_is_load=True)]
    safe = all(t["same_bytes"] and t["read_minus_load_ms"] >= 0 for t in trials)
    bypasses = [t for t in trials if t["bypass"]]
    tested = [t for t in bypasses if t["pending_after_launch"]]
    independent = all(t["cow_wait_calls"] == [] and t["cow_minus_load_ms"] < 0 for t in tested)
    negatives_hit = all(not t["same_bytes"] for t in negatives)
    word = "FAIL" if not (safe and independent and negatives_hit) else (
        "PASS" if len(tested) == 3 else "NO READ")
    return {"word": word, "trials": trials, "negative_controls": negatives,
            "tested_bypass_launches": len(tested),
            "scope": "actual adapter COW methods, native-counter stand-in, no Atrium code; no throughput claim"}


class VerdictBackend:
    def __init__(self):
        self.index = -1
        self.events = {}
        self.landed = {}
        self.calls = []

    def start_layer_wise_loading(self):
        self.index += 1
        return self.index

    def finish_layer_wise_loading(self, index):
        event = self.events[index]
        self.calls.append({"index": index, "ready_before_finish": event.query()})
        event.synchronize()
        return self.landed[index]


def verdict_trial(src, gpu, first_landed):
    backend = VerdictBackend()
    wrapper, cache, scheduler, reductions = verdict_adapter(src, backend, torch)
    first = queue_batch(wrapper, "first")
    second = queue_batch(wrapper, "second")
    ev1, ev2, done1, done2 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    backend.events = {first.hicache_consumer_index: ev1, second.hicache_consumer_index: ev2}
    backend.landed = {first.hicache_consumer_index: first_landed,
                      second.hicache_consumer_index: True}
    rows = torch.zeros((2, f2.W), dtype=torch.int32, device=f2.DEV)
    torch.cuda.synchronize()
    with torch.cuda.stream(gpu.D):
        torch.cuda._sleep(int(gpu.ms * gpu.cycles_per_ms))
        rows[0] = 31
        ev1.record()
        torch.cuda._sleep(int(gpu.ms * gpu.cycles_per_ms))
        rows[1] = 37
        ev2.record()
    with torch.cuda.stream(gpu.F):
        gpu.F.wait_event(ev1)
        out1 = rows[0].clone()
        done1.record()
        gpu.F.wait_event(ev2)
        out2 = rows[1].clone()
        done2.record()
    scheduler._finish_external_linker_batch(first, at_result=False)
    scheduler._finish_external_linker_batch(second, at_result=False)
    launch_calls = list(backend.calls)
    pending_after_launch = not ev1.query()
    done1.synchronize()  # result boundary, before processing result 1
    scheduler._finish_external_linker_batch(first, at_result=True)
    preserved_second = (wrapper.load_rids(second.hicache_consumer_index) == {"second"}
                        and wrapper.has_pending_load("second")
                        and "second" in wrapper.private_load_indices)
    calls_after_first = list(backend.calls)
    done2.synchronize()
    scheduler._finish_external_linker_batch(second, at_result=True)
    result = {
        "first_landed": first_landed, "pending_after_launch": pending_after_launch,
        "launch_finish_calls": launch_calls, "calls_after_first": calls_after_first,
        "all_finish_calls": backend.calls, "second_preserved_after_first": preserved_second,
        "first_marked_failed": first.reqs[0].skip_radix_cache_insert,
        "second_marked_failed": second.reqs[0].skip_radix_cache_insert,
        "same_bytes": bool((out1 == 31).all() and (out2 == 37).all()),
        "first_read_minus_load_ms": ev1.elapsed_time(done1),
        "second_read_minus_load_ms": ev2.elapsed_time(done2),
        "pending_after_results": bool(wrapper.pending_load_batches or wrapper.pending_load_indices),
        "reductions": reductions,
    }
    return result


def run_verdict(src, gpu):
    trials = [verdict_trial(src, gpu, landed) for landed in (True, False, True)]
    safe = all(t["launch_finish_calls"] == [] and t["second_preserved_after_first"]
               and t["first_marked_failed"] == (not t["first_landed"])
               and not t["second_marked_failed"] and t["same_bytes"]
               and t["first_read_minus_load_ms"] >= 0 and t["second_read_minus_load_ms"] >= 0
               and not t["pending_after_results"]
               and [x["index"] for x in t["calls_after_first"]] == [0]
               and [x["index"] for x in t["all_finish_calls"]] == [0, 1]
               and all(x["ready_before_finish"] for x in t["all_finish_calls"])
               for t in trials)
    tested = sum(t["pending_after_launch"] for t in trials)
    word = "FAIL" if not safe else ("PASS" if tested == 3 else "NO READ")
    return {"word": word, "trials": trials, "tested_pending_launches": tested,
            "scope": "actual scheduler/wrapper/tree verdict methods, event-backed native load stand-in"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", type=float, default=50.0)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--min-tested", type=int, default=20)
    ap.add_argument("--spread", type=int, default=99)
    ap.add_argument("--ops", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pool_name, mods = f2.load_build(args.src)
    gpu = f2.GPU(args.ms)
    result = {
        "args": vars(args), "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cycles_per_ms": round(gpu.cycles_per_ms),
        "calibration_rates": [round(r) for r in gpu.rates],
    }
    print("SCOPE one-GPU event correctness only; native posting is modeled; no latency/throughput gain claim", flush=True)
    try:
        with torch.cuda.stream(gpu.S):
            f2.run(args, pool_name, mods, gpu, result)
        f2_ok = (result.get("E1", {}).get("E1_word") == "PASS"
                 and all(result.get(key) == "PASS" for key in ("E2_word", "E3_word", "E4_word")))
        if not f2_ok:
            result["M1_COW"] = {"word": "NO READ", "reason": "F2 E1-E4 did not all pass"}
            result["M1_VERDICT"] = {"word": "NO READ", "reason": "F2 E1-E4 did not all pass"}
        else:
            result["phase"] = "M1_COW"
            result["M1_COW"] = run_cow(args.src, gpu)
            result["phase"] = "M1_VERDICT"
            result["M1_VERDICT"] = run_verdict(args.src, gpu)
        print("M1_COW " + json.dumps(result["M1_COW"]), flush=True)
        print("M1_VERDICT " + json.dumps(result["M1_VERDICT"]), flush=True)
        result["phase"] = "done"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["source_sha256"] = {
            rel: hashlib.sha256((Path(args.src) / "python/sglang/srt" / rel).read_bytes()).hexdigest()
            for rel in ("mem_cache/memory_pool.py", "mem_cache/allocator/free_hold.py",
                        "mem_cache/allocator/paged.py", "mem_cache/allocator/mamba.py",
                        "mem_cache/allocator/base.py", "mem_cache/hicache_storage.py",
                        "managers/pp_f2_switch.py", "mem_cache/unified_cache/unified_cache_linker.py",
                        "mem_cache/unified_radix_cache.py", "managers/scheduler.py")
        }
        with open(Path(args.out) / "m1-event-check.json", "w") as output:
            json.dump(result, output, indent=2, default=str)
    if any(result[name]["word"] != "PASS" for name in ("M1_COW", "M1_VERDICT")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
