#!/usr/bin/env python3
"""K3.1 sparse MLA: full-duty interleaved events and per-head FP32 checks.

Input/FlashInfer/h8 call provenance: kern-prefill3/p5h8/bench/p5h8_r2.py.
This harness deliberately does not reproduce that file's spin/probe/duty design.
Run in the K3.1 container, on an allocated GPU. It never allocates a GPU itself.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time


HQ, HP, DQK, DV, TOPK = 96, 128, 576, 512, 2048
SCALE = (128 + 64) ** -0.5  # Served model's pre-absorption qk_nope + qk_rope width.
FORMS = {"g3": (0,) * 36 + (3,), "g3sf": (0,) * 36 + (3, 0, 1)}
PROVENANCE = "kern-prefill3/p5h8/bench/p5h8_r2.py (12-04 KP3-H8 r2)"
torch = None  # --help and syntax validation do not import a GPU stack.


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--candidate", default="sglang.kernels.ops.attention.dsa.sparse_mla_h8",
                   help="Module or module:factory; factory(data, args) returns a zero-argument callable.")
    p.add_argument("--candidate-entry", default="sparse_mla_prefill_h8_physical")
    p.add_argument("--candidate-form", choices=FORMS, default="g3")
    p.add_argument("--arms", default="A,B,C_g3,C_g3sf", help="Arms to run; use A for GB300 served/reference smoke.")
    p.add_argument("--original", default="vllm.models.kimi_k3.nvidia.specialized_prefill.sparse_mla_h8")
    p.add_argument("--original-forms", default="g3,g3sf", help="Comma-separated original forms, or none.")
    p.add_argument("--shapes", default="98k,197k,rig")
    p.add_argument("--rows", type=int, default=16384)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seconds", type=float, default=6.0, help="Target mixed-stream duration per repetition.")
    p.add_argument("--warmup-seconds", type=float, default=2.0)
    p.add_argument("--calls-per-slot", type=int, default=32,
                   help="Contiguous calls per A1/B/A2/C slot, long enough for NVML attribution.")
    p.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reference-rows", type=int, default=64)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--qk-scale", type=float, default=SCALE,
                   help="Served model default 192**-0.5; historical KP3-H8 used 576**-0.5.")
    p.add_argument("--nvml-interval", type=float, default=0.01)
    p.add_argument("--nvml-index", type=int, help="Physical NVML index; otherwise match CUDA UUID first.")
    p.add_argument("--cluster", default=os.getenv("GPOOL_CLUSTER", "unspecified"))
    p.add_argument("--workspace-mib", type=int, default=512)
    p.add_argument("--skip-reference", action="store_true")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--profile-names", action="store_true",
                   help="After all timing windows, profile one call/arm/shape for CUDA kernel names only.")
    p.add_argument("--smoke", action="store_true", help="128 rows, 1 repetition, 0.1 s; never a performance claim.")
    a = p.parse_args()
    if a.smoke:
        a.rows, a.reps, a.seconds, a.warmup_seconds = 128, 1, 0.1, 0.05
        a.calls_per_slot, a.reference_rows = 2, 8
    a.shapes = a.shapes.split(",")
    a.original_forms = [] if a.original_forms == "none" else a.original_forms.split(",")
    a.arms = a.arms.split(",")
    if "A" not in a.arms or any(s not in ("A", "B", "C_g3", "C_g3sf") for s in a.arms):
        p.error("--arms must include A and may include B,C_g3,C_g3sf")
    a.original_forms = [s for s in a.original_forms if "C_" + s in a.arms]
    if any(s not in ("98k", "197k", "rig", "fresh") for s in a.shapes):
        p.error("--shapes must contain 98k, 197k, rig, or fresh")
    if any(s not in FORMS for s in a.original_forms):
        p.error("--original-forms must contain g3, g3sf, or none")
    if min(a.rows, a.reps, a.calls_per_slot, a.reference_rows) < 1 or a.rows % 2:
        p.error("rows must be positive/even; reps/calls-per-slot/reference-rows must be positive")
    if a.seconds <= 0 or a.warmup_seconds < 0 or a.nvml_interval <= 0:
        p.error("seconds and nvml-interval must be positive; warmup-seconds must be nonnegative")
    if not math.isfinite(a.qk_scale) or a.qk_scale <= 0:
        p.error("qk-scale must be finite and positive")
    a.out.mkdir(parents=True, exist_ok=True)
    return a


class Log:
    def __init__(self, path):
        self.f = path.open("a", buffering=1)

    def emit(self, part, **kw):
        record = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "part": part, **kw}
        line = json.dumps(record, allow_nan=False, default=str)
        print(line, flush=True)
        self.f.write(line + "\n")


def source(module):
    path = Path(module.__file__)
    return {"module": module.__name__, "file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def describe_shape(name, rows, scale=SCALE):
    if name == "rig":
        lengths, prefixes = [rows // 2, rows // 2], [98304, 98304]
    elif name == "fresh":
        lengths, prefixes = [rows], [0]
    else:
        lengths, prefixes = [rows], [98304 if name == "98k" else 196608]
    offsets, capacity, total_pairs = [], 0, 0
    for count, prefix in zip(lengths, prefixes):
        offsets.append(capacity)
        capacity += (prefix + count + 63) // 64 * 64
        total_pairs += count * prefix + count * (count + 1) // 2
    return {"name": name, "rows": rows, "segment_rows": lengths, "prefixes": prefixes,
            "physical_offsets": offsets, "kv_capacity": capacity, "available_key_pairs": total_pairs,
            "mean_available_keys": total_pairs / rows, "heads": HQ, "padded_heads": HP,
            "qk_dim": DQK, "value_dim": DV, "topk": TOPK, "physical_page_size": 64,
            "q_dtype": "float8_e4m3fn", "latent_kv_dtype": "float8_e4m3fn",
            "rope_dtype": "float8_e4m3fn", "output_dtype": "bfloat16", "qk_scale": scale,
            "index_pattern": "legacy random with replacement; short rows enumerate valid keys then -1"}


def make_data(name, args):
    spec = describe_shape(name, args.rows, args.qk_scale)
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    kv = (torch.randn(spec["kv_capacity"] // 64, 1, 64, DQK, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    q = (torch.randn(args.rows, HQ, DQK, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    qpad = torch.zeros(args.rows, 1, HP, DQK, device=device, dtype=torch.float8_e4m3fn)
    qpad[:, 0, :HQ] = q
    contexts, requests, offsets = [], [], []
    for req, (count, prefix, offset) in enumerate(zip(spec["segment_rows"], spec["prefixes"], spec["physical_offsets"])):
        contexts.append(torch.arange(1, count + 1, device=device, dtype=torch.int32) + prefix)
        requests.append(torch.full((count,), req, device=device, dtype=torch.int32))
        offsets.append(torch.full((count,), offset, device=device, dtype=torch.int32))
    ctx, req, row_offsets = torch.cat(contexts), torch.cat(requests), torch.cat(offsets)
    logical = (torch.rand(args.rows, TOPK, device=device, generator=gen) * ctx[:, None]).to(torch.int32)
    cols = torch.arange(TOPK, device=device, dtype=torch.int32)
    short = ctx < TOPK
    logical[short] = torch.where(cols[None, :] < ctx[short, None], cols[None, :], -1)
    physical = torch.where(logical >= 0, logical + row_offsets[:, None], -1).contiguous()
    nblocks = max((p + n + 63) // 64 for p, n in zip(spec["prefixes"], spec["segment_rows"]))
    blocks = torch.zeros(len(spec["prefixes"]), nblocks, dtype=torch.int32, device=device)
    for i, (prefix, count, offset) in enumerate(zip(spec["prefixes"], spec["segment_rows"], spec["physical_offsets"])):
        nb = (prefix + count + 63) // 64
        blocks[i, :nb] = torch.arange(nb, dtype=torch.int32, device=device) + offset // 64
    spec["valid_selected_pairs"] = int(ctx.clamp(max=TOPK).sum().item())
    return {"spec": spec, "q": q, "q8": q, "qpad": qpad, "kv": kv, "kv_flat": kv.view(-1, DQK),
            "logical_indices": logical.contiguous(), "physical_indices": physical,
            "block_tables": blocks, "request_ids": req, "contexts": ctx,
            "seq_lens": ctx.clamp(max=TOPK), "served_block_tables": physical.unsqueeze(1),
            "max_seq_len": int(ctx.max().item()), "scale": args.qk_scale,
            "workspace": torch.zeros(args.workspace_mib * 1024 * 1024, device=device, dtype=torch.uint8)}


def make_arms(data, args, log):
    import flashinfer
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

    def served():
        return trtllm_batch_decode_with_kv_cache_mla(
            query=data["qpad"], kv_cache=data["kv"], workspace_buffer=data["workspace"],
            qk_nope_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64,
            block_tables=data["served_block_tables"], seq_lens=data["seq_lens"],
            max_seq_len=data["max_seq_len"], sparse_mla_top_k=TOPK,
            bmm1_scale=data["scale"], backend="trtllm-gen")[:, 0, :HQ]

    arms = {"A": served}
    sources = {"served_flashinfer": source(flashinfer)}
    if "B" in args.arms:
        modname, sep, factory = args.candidate.partition(":")
        candidate = importlib.import_module(modname)
        if sep:
            b = getattr(candidate, factory)(data, args)
        elif hasattr(candidate, "build_benchmark_arm"):
            b = candidate.build_benchmark_arm(data, args)
        else:
            fn = getattr(candidate, args.candidate_entry)

            def b():
                return fn(data["q8"], data["kv_flat"], data["physical_indices"], data["scale"], 1.0,
                          knobs=FORMS[args.candidate_form])

        if not callable(b):
            raise TypeError("candidate factory must return a zero-argument callable")
        arms["B"] = b
        sources["candidate"] = source(candidate)
    if args.original_forms:
        original = importlib.import_module(args.original)
        sources["original_h8"] = source(original)
        for form in args.original_forms:
            def original_call(form=form):
                return original.sparse_mla_prefill_h8_logical(
                    data["q8"], data["kv_flat"], data["logical_indices"], data["request_ids"],
                    data["block_tables"], 64, 64, data["scale"], 1.0, knobs=FORMS[form])
            arms["C_" + form] = original_call
    log.emit("sources", shape=data["spec"]["name"], sources=sources,
             flashinfer_version=getattr(flashinfer, "__version__", None),
             candidate_form=args.candidate_form, original_forms=args.original_forms)
    return arms


def unpack(value):
    if isinstance(value, torch.Tensor):
        return value, None
    if isinstance(value, dict):
        return value["output"], value.get("lse")
    if isinstance(value, (list, tuple)):
        return value[0], value[1] if len(value) > 1 else None
    raise TypeError(f"unsupported result type: {type(value)}")


def fp32_reference(data, rows):
    """FP8-decoded math, FP32 matmul/softmax/PV, TF32 disabled in main."""
    outputs, lses = [], []
    # Decode before indexing: some torch builds do not provide FP8 index_cuda.
    kv_fp32 = data["kv_flat"].float()
    for row in rows.tolist():
        idx = data["physical_indices"][row]
        keys = kv_fp32[idx[idx >= 0].long()]
        scores = (data["q8"][row].float() @ keys.T) * data["scale"]
        outputs.append(torch.softmax(scores, dim=-1) @ keys[:, :DV])
        lses.append(torch.logsumexp(scores, dim=-1))
    return torch.stack(outputs), torch.stack(lses)


def errors_per_head(actual, expected):
    """Bound temporary memory for full [16384,96,512] comparisons."""
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    h = actual.shape[1]
    maxima = torch.zeros(h, device=actual.device)
    relative = torch.zeros_like(maxima)
    diff_sq = torch.zeros(h, device=actual.device, dtype=torch.float64)
    ref_sq = torch.zeros_like(diff_sq)
    different = torch.zeros(h, device=actual.device, dtype=torch.int64)
    nonfinite = torch.zeros_like(different)
    different_bits = torch.zeros_like(different)
    same_dtype = actual.dtype == expected.dtype
    count = actual.shape[0] * math.prod(actual.shape[2:])
    for start in range(0, actual.shape[0], 64):
        raw_a, raw_b = actual[start:start + 64], expected[start:start + 64]
        if same_dtype:
            ab = raw_a.contiguous().view(torch.uint8).reshape(raw_a.shape[0], h, -1)
            bb = raw_b.contiguous().view(torch.uint8).reshape(raw_b.shape[0], h, -1)
            different_bits += (ab != bb).sum(dim=(0, 2))
        a, b = raw_a.float(), raw_b.float()
        if a.ndim == 2:
            a, b = a.unsqueeze(-1), b.unsqueeze(-1)
        d = (a - b).abs()
        finite = torch.isfinite(a) & torch.isfinite(b)
        nonfinite += (~finite).sum(dim=(0, 2))
        # Non-finite values are counted and force failed numerical status below.
        d = torch.where(finite, d, 0.0)
        clean_b = torch.where(finite, b, 0.0)
        maxima = torch.maximum(maxima, d.amax(dim=(0, 2)))
        relative = torch.maximum(relative, (d / clean_b.abs().clamp_min(1e-3)).amax(dim=(0, 2)))
        diff_sq += (d.double() ** 2).sum(dim=(0, 2))
        ref_sq += (clean_b.double() ** 2).sum(dim=(0, 2))
        different += ((a != b) & finite).sum(dim=(0, 2))
    rows = zip(maxima.tolist(), relative.tolist(), diff_sq.tolist(), ref_sq.tolist(), different.tolist(), nonfinite.tolist())
    per_head = [{"head": i, "max_abs": ma, "max_relative_floor_1e-3": mr,
                 "relative_l2": math.sqrt(ds / max(rs, 1e-60)), "different_elements": nd,
                 "nonfinite_elements": nf, "elements": count}
                for i, (ma, mr, ds, rs, nd, nf) in enumerate(rows)]
    return {"aggregate": {"max_abs": float(maxima.max()), "max_relative_floor_1e-3": float(relative.max()),
                           "relative_l2": math.sqrt(float(diff_sq.sum()) / max(float(ref_sq.sum()), 1e-60)),
                           "different_elements": int(different.sum()), "nonfinite_elements": int(nonfinite.sum()),
                           "elements": count * h, "exact_equal": bool((different + nonfinite).sum() == 0),
                           "bitwise_equal": same_dtype and bool((different_bits + nonfinite).sum() == 0)},
            "per_head": per_head}


def sample_rows(args, device):
    # Include short/long transition and the second segment, plus a uniform grid.
    important = [0, 1, 2046, 2047, 2048, args.rows // 2 - 1, args.rows // 2, args.rows - 1]
    chosen = {x for x in important if 0 <= x < args.rows}
    n = min(args.reference_rows, args.rows)
    if len(chosen) > n:
        chosen = set(sorted(chosen)[:n])
    for x in torch.linspace(0, args.rows - 1, n, device="cpu").long().tolist():
        if len(chosen) == n:
            break
        chosen.add(x)
    for x in range(args.rows):
        if len(chosen) == n:
            break
        chosen.add(x)
    return torch.tensor(sorted(chosen), device=device, dtype=torch.long)


def numerical_checks(data, outputs, args, log):
    rows = sample_rows(args, data["q8"].device)
    ref, ref_lse = fp32_reference(data, rows)
    checks = {}
    for name, (out, lse) in outputs.items():
        checks[name + "_vs_fp32"] = errors_per_head(out[rows], ref)
        if name != "A":
            checks[name + "_vs_served_full"] = errors_per_head(out, outputs["A"][0])
        if lse is not None:
            if lse.shape == (HQ, args.rows):
                lse = lse.T
            if lse.shape == (args.rows, HQ):
                checks[name + "_lse_vs_fp32_natural_log"] = errors_per_head(lse[rows], ref_lse)
            else:
                log.emit("lse_not_compared", shape=data["spec"]["name"], arm=name, lse_shape=list(lse.shape),
                         reason="unknown LSE layout; factory should return [rows,heads] natural-log LSE")
    if "B" in outputs and "C_g3" in outputs:
        checks["B_vs_C_g3_full"] = errors_per_head(outputs["B"][0], outputs["C_g3"][0])
    candidate_check = checks.get("B_vs_served_full", {}).get("aggregate")
    status = ("served/reference only; candidate not run" if candidate_check is None else
              "invalid: non-finite output" if candidate_check["nonfinite_elements"] else
              "bitwise equal to served output" if candidate_check["bitwise_equal"] else
              "numerics changed: needs accuracy run")
    document = {"shape": data["spec"], "reference_rows": rows.tolist(), "reference": "FP32, TF32 off, quantized inputs decoded exactly",
                "checks": checks, "numerics_status": status,
                "lse_api": {name: ("not returned" if value[1] is None else "returned; assumes natural log")
                            for name, value in outputs.items()}}
    path = args.out / (data["spec"]["name"] + "-errors.json")
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    log.emit("numerics", shape=data["spec"]["name"], reference_rows=len(rows), per_head_file=str(path),
             numerics_status=status, lse_api=document["lse_api"],
             aggregate={name: value["aggregate"] for name, value in checks.items()})


def distribution(values):
    if not values:
        return {"count": 0}
    xs = sorted(values)
    return {"count": len(xs), "median": statistics.median(xs), "min": xs[0], "max": xs[-1],
            "p10": xs[int((len(xs) - 1) * 0.1)], "p90": xs[int((len(xs) - 1) * 0.9)]}


class Nvml:
    """Sample only real queued work; event boundaries attribute samples to slots.

    NVML sensors may average across adjacent arms. These are sensor snapshots
    during a mixed stream, not a cycle counter or a claimed per-kernel clock.
    """
    def __init__(self, args, log):
        self.error = None
        self.interval = args.nvml_interval
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            if args.nvml_index is not None:
                self.handle = nv.nvmlDeviceGetHandleByIndex(args.nvml_index)
            else:
                uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
                if uuid:
                    self.handle = nv.nvmlDeviceGetHandleByUUID(str(uuid))
                else:
                    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
                    self.handle = (nv.nvmlDeviceGetHandleByIndex(int(cvd)) if cvd.isdigit()
                                   else nv.nvmlDeviceGetHandleByUUID(cvd))
            cap = nv.nvmlDeviceGetEnforcedPowerLimit(self.handle) / 1000
            log.emit("nvml_device", uuid=nv.nvmlDeviceGetUUID(self.handle), power_cap_w=cap,
                     sample_interval_s=self.interval,
                     attribution="event-bracketed slot in mixed stream; sensor averaging may span neighboring arms")
        except Exception as e:
            self.error = repr(e)
            log.emit("nvml_unavailable", error=self.error)

    def start(self, slots):
        self.slots, self.samples, self.stop_event = slots, [], threading.Event()
        if self.error is None:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        torch.cuda.set_device(0)
        nv, h, position = self.nv, self.handle, 0
        while not self.stop_event.is_set():
            while position < len(self.slots) and self.slots[position]["end"].query():
                position += 1
            if position < len(self.slots):
                slot = self.slots[position]
                if slot["start"].query():
                    try:
                        self.samples.append({"monotonic_s": time.monotonic(), "slot": slot["slot"],
                                             "arm": slot["arm"], "cycle": slot["cycle"],
                                             "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                                             "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
                                             "throttle_reasons": nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),
                                             "temperature_c": nv.nvmlDeviceGetTemperature(h, 0)})
                    except Exception as e:
                        self.error = repr(e)
                        break
            self.stop_event.wait(self.interval)  # CPU sampler wait; adds no GPU idle or spin.

    def stop(self):
        self.stop_event.set()
        if hasattr(self, "thread"):
            self.thread.join(timeout=2)
        return self.samples


def telemetry_summary(samples):
    return {"samples": len(samples), "sm_clock_mhz": distribution([s["sm_clock_mhz"] for s in samples]),
            "power_w": distribution([s["power_w"] for s in samples]),
            "temperature_c": distribution([s["temperature_c"] for s in samples]),
            "power_cap_reason_share": sum(bool(s["throttle_reasons"] & 0x4) for s in samples) / max(len(samples), 1)}


def event():
    return torch.cuda.Event(enable_timing=True)


def timing_calls(arms, args):
    if not args.graph:
        return arms, {}
    calls, keepalive = {}, {}
    for name, fn in arms.items():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = fn()
        torch.cuda.synchronize()
        calls[name] = graph.replay
        keepalive[name] = (graph, out)
    return calls, keepalive


def measure(data, arms, args, log, nvml):
    calls, keepalive = timing_calls(arms, args)
    order = [("A1", "A")]
    if "B" in calls:
        order.append(("B", "B"))
    order.append(("A2", "A"))
    order += [(name, name) for name in calls if name.startswith("C_")]
    estimates = {}
    for name, fn in calls.items():
        start, end = event(), event()
        start.record()
        fn()
        end.record()
        end.synchronize()
        estimates[name] = start.elapsed_time(end)
    cycle_ms = sum(estimates[arm] for _, arm in order) * args.calls_per_slot
    cycles = max(1, math.ceil(args.seconds * 1000 / max(cycle_ms, 0.01)))
    # Allocate all timing events first; they are recorded only when queued.
    summaries = []
    for rep in range(args.reps):
        slots = []
        allocated = [{"start": event(), "end": event(), "slot": slot, "arm": arm, "cycle": cycle}
                     for cycle in range(cycles) for slot, arm in order]
        warmup_cycles = max(1, math.ceil(args.warmup_seconds * 1000 / max(cycle_ms, 0.01)))
        for _ in range(warmup_cycles):
            for _, arm in order:
                for _ in range(args.calls_per_slot):
                    calls[arm]()
        nvml.start(slots)
        window_start, window_end = event(), event()
        window_start.record()
        for slot in allocated:
            slot["start"].record()
            for _ in range(args.calls_per_slot):
                calls[slot["arm"]]()
            slot["end"].record()
            slots.append(slot)  # Both boundaries have been recorded before the sampler can inspect them.
        window_end.record()
        window_end.synchronize()
        samples = nvml.stop()
        elapsed_ms = window_start.elapsed_time(window_end)
        slot_times = {slot: [] for slot, _ in order}
        for slot in slots:
            ms = slot["start"].elapsed_time(slot["end"])
            slot_times[slot["slot"]].append(ms / args.calls_per_slot)
            log.emit("timing_raw", shape=data["spec"]["name"], repetition=rep, cycle=slot["cycle"],
                     slot=slot["slot"], arm=slot["arm"], calls=args.calls_per_slot,
                     total_ms=ms, ms_per_call=ms / args.calls_per_slot)
        # Raw sensor data remains small; no kernel profiling occurs in this harness.
        log.emit("nvml_raw", shape=data["spec"]["name"], repetition=rep, samples=samples, error=nvml.error)
        arm_summary = {}
        for slot, arm in order:
            relevant = [s for s in samples if s["slot"] == slot]
            arm_summary[slot] = {"arm": arm, "ms_per_call": distribution(slot_times[slot]),
                                 "nvml": telemetry_summary(relevant)}
        sum_slot_ms = sum(sum(v) * args.calls_per_slot for v in slot_times.values())
        summary = {"shape": data["spec"]["name"], "repetition": rep, "graph": args.graph,
                   "window_ms": elapsed_ms, "calls_per_slot": args.calls_per_slot, "cycles": cycles,
                   "scheduled_slot_time_fraction": sum_slot_ms / elapsed_ms,
                   "arms": arm_summary, "mixed_stream_nvml": telemetry_summary(samples),
                   "no_probe_or_idle_spin": True}
        log.emit("timing_repetition", **summary)
        summaries.append(summary)
    combined = {}
    for slot, arm in order:
        medians = [s["arms"][slot]["ms_per_call"]["median"] for s in summaries]
        combined[slot] = {"arm": arm, "repetition_medians_ms": medians,
                          "ms_per_call": distribution(medians), "repetitions": len(medians)}
    log.emit("timing_summary", shape=data["spec"]["name"], arms=combined,
             claim_eligible_shape_and_reps=(args.rows == 16384 and args.reps >= 3 and not args.smoke),
             note="Inspect clock/power/full-duty records before a claim; overlapping spread is tied.")
    del keepalive


def profile_names(shape, arms, log):
    from torch.profiler import ProfilerActivity, profile
    for name, fn in arms.items():
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            output = fn()
            torch.cuda.synchronize()
        names = sorted({e.name for e in profiler.events() if str(e.device_type).endswith("CUDA")})
        log.emit("profile_kernel_names", shape=shape, arm=name, cuda_kernel_names=names,
                 not_used_for_timings=True, position="separate pass after every timing window has finished")
        del output, profiler


def main():
    global torch
    args = arguments()
    import torch as torch_module
    torch = torch_module
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    log = Log(args.out / "bench.jsonl")
    props = torch.cuda.get_device_properties(0)
    log.emit("environment", torch=torch.__version__, cuda=torch.version.cuda, gpu=props.name,
             sms=props.multi_processor_count, cluster=args.cluster, host=os.uname().nodename,
             cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), claim=os.getenv("GPOOL_CLAIM"),
             source=PROVENANCE, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             args=vars(args), tf32=False,
             arithmetic="FP8 e4m3 Q/KV including rope, configurable qk_scale (model default192**-0.5), BF16 output",
             timing="same CUDA stream, A1/B/A2/C_g3/C_g3sf blocks; no idle/spin/probe; optional per-arm graphs")
    nvml = Nvml(args, log)
    with torch.inference_mode():
        for shape in args.shapes:
            data = make_data(shape, args)
            log.emit("shape", **data["spec"])
            arms = make_arms(data, args, log)
            outputs = {}
            for name, fn in arms.items():
                t0 = time.monotonic()
                output, lse = unpack(fn())
                torch.cuda.synchronize()
                if tuple(output.shape) != (args.rows, HQ, DV):
                    raise ValueError(f"{name} output shape {output.shape}, expected {(args.rows, HQ, DV)}")
                outputs[name] = (output, lse)
                log.emit("compile", shape=shape, arm=name, first_call_s=time.monotonic() - t0,
                         output_shape=list(output.shape), output_dtype=str(output.dtype),
                         lse_shape=None if lse is None else list(lse.shape),
                         note="first-call wall time includes JIT; not a kernel timing")
            if not args.compile_only and not args.skip_reference:
                numerical_checks(data, outputs, args, log)
            del outputs, output, lse
            if not args.compile_only:
                measure(data, arms, args, log, nvml)
            del arms, data
            torch.cuda.empty_cache()
        if args.profile_names and not args.compile_only:
            # Rebuild shapes only after all numerical/timing passes have ended;
            # no profiler is active during any measured timing window.
            for shape in args.shapes:
                data = make_data(shape, args)
                arms = make_arms(data, args, log)
                profile_names(shape, arms, log)
                del arms, data
                torch.cuda.empty_cache()
    log.emit("done", compile_only=args.compile_only, smoke=args.smoke)


if __name__ == "__main__":
    main()
