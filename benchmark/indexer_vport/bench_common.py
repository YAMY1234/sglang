"""Shared harness helpers adapted from the idx-cuda standalone benchmark.

Copied from the frozen source listed in SOURCES.json; no runtime import from
another task directory and no GPU execution occurs at import time.
"""
from __future__ import annotations
import ast
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

H, D, TOPK, PAGE = 32, 128, 2048, 64


C9 = [
    "768:97536;2688:103808;8171:21;4640:4448", "8192:98304;8192:8192",
    "8192:16384;8192:98304", "8192:24576;8064:98304;70:98304",
    "8192:32768;128:106368;7866:98374;128:98304", "8192:40960;256:106240;7936:98432",
    "8192:49152;128:106368;8064:98304", "8192:57344;128:106368;8064:98304",
    "8192:65536;128:106368;7680:98304;52:98304",
    "8192:73728;384:105984;7244:98356;37:98304",
    "8192:81920;128:106368;896:105600;6363:98341;84:98304",
    "8192:90112;1792:104704;5676:98388;50:98304",
    "8192:98304;2432:104064;5070:98354;60:98304",
    "3072:103424;8004:98364;4736:98304;19:98304",
]


SHAPES = {f"f{i+1:02d}": [tuple(map(int, t.split(":"))) for t in s.split(";")] for i, s in enumerate(C9)}


SHAPES["L1"] = [(8192, 98304), (8192, 98304)]


SHAPES["small"] = [(512, 32768 - 512)]


SHAPE_SOURCE = "kroof1/runs/hc-1209171348/hc.log: build entries"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairs_of(segs):
    return sum(r * c + r * (r + 1) // 2 for r, c in segs)


def csv(s):
    return [v for v in s.split(",") if v]


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Reporter:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path.resolve()
        self.f = path.open("w")

    def emit(self, part, **kw):
        line = json.dumps(dict(utc=utc(), part=part, source_file=str(self.path), **kw), default=str)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def shapes_for(a):
    shapes = dict(SHAPES)
    if a.hc_log:
        seen = {}
        for line in a.hc_log.read_text().splitlines():
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if d.get("part") == "build" and "segs" in d:
                segs = [tuple(map(int, z)) for z in d["segs"]]
                assert pairs_of(segs) == d["pairs"], d
                assert d["shape"] not in seen or seen[d["shape"]] == segs
                seen[d["shape"]] = segs
        shapes.update(seen)
    if a.shapes_json:
        shapes.update({k: [tuple(map(int, z)) for z in v] for k, v in json.loads(a.shapes_json.read_text()).items()})
    names = ["L1"] + [f"f{i:02d}" for i in range(1, 15)] if a.shapes == "all" else ([] if a.shapes == "none" else csv(a.shapes))
    for name in names:
        if name not in shapes:
            raise ValueError(f"unknown shape {name}")
        if any(r < 1 or c < 0 for r, c in shapes[name]):
            raise ValueError(f"invalid segments for {name}: {shapes[name]}")
    return shapes, names


def device_meta(torch):
    p = torch.cuda.get_device_properties(0)
    return dict(gpu=p.name, gpu_uuid=str(p.uuid), sm_count=p.multi_processor_count,
                capability=list(torch.cuda.get_device_capability(0)), host=os.uname().nodename,
                claim=os.environ.get("GPOOL_CLAIM"), gpool_gpus=os.environ.get("GPOOL_GPUS"),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__)


class ClockSampler:
    """NVML sampler for the torch UUID, falling back to nvidia-smi by UUID."""
    def __init__(self, torch):
        self.uuid = str(torch.cuda.get_device_properties(0).uuid)
        if not self.uuid.startswith("GPU-"):
            self.uuid = "GPU-" + self.uuid
        self.samples, self.stop = [], threading.Event()
        self.limit_w, self.backend, self.error = None, None, None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.h = nv.nvmlDeviceGetHandleByUUID(self.uuid)
            self.limit_w = nv.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000
            self.backend = "nvml"
        except Exception as exc:
            self.error = repr(exc)
            self.backend = "nvidia-smi"

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        if self.backend == "nvidia-smi":
            try:
                self.proc = subprocess.Popen(["nvidia-smi", "-i", self.uuid,
                    "--query-gpu=clocks.sm,power.draw,power.limit", "--format=csv,noheader,nounits", "-lms", "100"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for line in self.proc.stdout:
                    try:
                        clk, watts, limit = map(float, line.strip().split(","))
                        self.limit_w = limit
                        self.samples.append(dict(t=time.monotonic(), mhz=clk, watts=watts, reasons=None))
                    except ValueError:
                        pass
                    if self.stop.is_set():
                        break
            except Exception as exc:
                self.error = repr(exc)
            return
        while not self.stop.is_set():
            try:
                nv, h = self.nv, self.h
                reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
                self.samples.append(dict(t=time.monotonic(), mhz=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    watts=nv.nvmlDeviceGetPowerUsage(h) / 1000, reasons=int(reasons(h))))
            except Exception as exc:
                self.error = repr(exc)
            self.stop.wait(0.05)

    def __exit__(self, *exc):
        self.stop.set()
        if hasattr(self, "proc"):
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self.thread.join(timeout=5)

    def between(self, start, end):
        values = [s for s in self.samples if start <= s["t"] <= end]
        if not values:
            return dict(clock_samples=0, clock_mhz=None, power_w=None, power_limit_w=self.limit_w,
                        clock_backend=self.backend, clock_error=self.error)
        clocks, watts = [s["mhz"] for s in values], [s["watts"] for s in values]
        reasons = [s["reasons"] for s in values if s["reasons"] is not None]
        return dict(clock_samples=len(values), clock_mhz=statistics.median(clocks), clock_min_mhz=min(clocks),
                    clock_max_mhz=max(clocks), power_w=statistics.median(watts), power_limit_w=self.limit_w,
                    power_cap_reason_fraction=(sum(bool(r & 4) for r in reasons) / len(reasons)) if reasons else None,
                    clock_backend=self.backend, clocks=values)


def quant_fp8(torch, q, k, w):
    # Operation ordering from p3_ref.fp8_q and fp8_keys_served. Synthetic only.
    qs = torch.exp2(torch.ceil(torch.log2(q.float().abs().amax(-1).clamp_min(1e-30) / 448.0)))
    ks = (k.float().abs().amax(-1) / 448.0).clamp_min(1e-12).float()
    return dict(q=(q.float() / qs[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(),
                kv=(k.float() / ks[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(),
                sc=ks.contiguous(), w32=(w.float() * qs).contiguous())


def build_meta(torch, segs, dev):
    starts, ends, batches, off = [], [], [], 0
    for b, (r, cached) in enumerate(segs):
        starts.extend([off] * r)
        ends.extend(range(off + cached + 1, off + cached + r + 1))
        batches.extend([b] * r)
        off += cached + r
    t = lambda v: torch.tensor(v, dtype=torch.int32, device=dev)
    ks, ke, rb = t(starts), t(ends), t(batches)
    width = (max(r + c for r, c in segs) + PAGE - 1) // PAGE
    # Local column -> physical slot; separate request bases are unnecessary for
    # equality but distinct mappings exercise row_to_batch/page_table handling.
    pt = torch.arange(len(segs) * width, device=dev, dtype=torch.int32).view(len(segs), width)
    return dict(ks=ks, ke=ke, lengths=ke - ks, rb=rb, pt=pt, page_size=PAGE)


def capture_keys_served_store(torch, key):
    """Replay the served CUDA key quantizer; it ignores query scale_fmt.

    Cache page layout is [64*128 FP8 bytes | 64 FP32 scales]. Using the actual
    store op preserves its amax/448, reciprocal multiplication and FP8 rounding.
    """
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import fused_store_index_k_cache
    count = key.shape[0]
    pages = (count + PAGE - 1) // PAGE
    packed = torch.empty((pages, PAGE * (D + 4)), device=key.device, dtype=torch.uint8)
    loc = torch.arange(count, device=key.device, dtype=torch.int64)
    fused_store_index_k_cache(key, packed, loc, PAGE)
    qkey = packed[:, :PAGE * D].contiguous().view(torch.float8_e4m3fn).reshape(-1, D)[:count].contiguous()
    scales = packed[:, PAGE * D:].contiguous().view(torch.float32).reshape(-1)[:count].contiguous()
    return qkey, scales


def captured_inputs(torch, a):
    """Yield all sampled query rows, with complete real key chains per prompt.

    i1b captures pre-quant BF16, not FP8 op arguments. Reconstruct using captured
    block_size/scale_fmt and the serving quantizer; label this distinction.
    """
    quant = importlib.import_module("sglang.kernels.ops.quantization.act_quant_" + a.capture_quantization).act_quant
    files = sorted(a.capture_dir.glob("L??-[0-9]*.pt"), key=lambda p: (p.name[:3], int(p.stem.rsplit("-", 1)[1])))
    layers = set(csv(a.capture_layers)) if a.capture_layers != "all" else None
    files = [p for p in files if layers is None or p.name[:3] in layers]
    if not files:
        raise ValueError(f"no indexer capture files under {a.capture_dir}")
    last_layer, prompt, key_parts, key_count, emitted = None, -1, [], 0, 0
    for path in files:
        c = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        layer = path.name[:3]
        pos = c["positions"].reshape(-1).to(torch.int64)
        if layer != last_layer or int(pos[0]) == 0:
            key_parts, key_count, prompt = [], 0, prompt + 1 if layer == last_layer else 0
            last_layer = layer
        # Captures were one request per forward; rejecting gaps prevents silently
        # scoring reconstructed rows against missing history.
        expected = torch.arange(key_count, key_count + pos.numel(), dtype=torch.int64)
        if not torch.equal(pos, expected):
            raise ValueError(f"capture position gap/multi-request layout in {path}; expected start {key_count}, got {int(pos[0])}")
        key_parts.append(c["key"])
        key_count += pos.numel()
        if not c["query"].shape[0]:
            continue
        q = c["query"].to(device="cuda").contiguous()
        k = torch.cat(key_parts).to(device="cuda").contiguous()
        w = c["w"].to(device="cuda", dtype=torch.float32)
        q8, qs = quant(q, int(c["block_size"]), c["scale_fmt"])
        k8, sc = capture_keys_served_store(torch, k)
        ke = (pos[c["rows"].long()] + 1).to(device="cuda", dtype=torch.int32)
        n = q.shape[0]
        inp = dict(q=q8.contiguous(), kv=k8.reshape(-1, D).contiguous(), sc=sc.reshape(-1).contiguous(),
                   w32=(w.unsqueeze(-1) * qs * float(c["softmax_scale"])).reshape(n, H).contiguous(),
                   ks=torch.zeros(n, dtype=torch.int32, device="cuda"), ke=ke, lengths=ke,
                   rb=torch.zeros(n, dtype=torch.int32, device="cuda"),
                   pt=torch.arange((key_count + PAGE - 1) // PAGE, device="cuda", dtype=torch.int32)[None, :], page_size=PAGE)
        info = dict(shape=path.stem, kind="real_capture_reconstructed", rows=n, keys=key_count,
                    pairs=int(ke.long().sum()), input_source=str(path), input_sha256=sha(path), layer=layer,
                    prompt_index=prompt, formal_segments=c.get("segments", c.get("segs")),
                    reconstructed_capture_segments=[[int(pos.numel()), int(pos[0])]],
                    captured_query_rows=n, captured_forward_new_rows=int(pos.numel()),
                    captured_seq_lens=None if c.get("seq_lens") is None else c["seq_lens"].tolist(),
                    capture_quantization=a.capture_quantization, capture_key_quantization="served fused_store_index_k_cache",
                    capture_block_size=int(c["block_size"]),
                    capture_scale_fmt=c["scale_fmt"], capture_wsrc=c.get("wsrc"),
                    coverage="all captured sampled rows; pre-quant BF16 reconstructed, original FP8 not saved")
        yield inp, info
        emitted += 1
        if a.capture_limit and emitted >= a.capture_limit:
            return


class Call:
    def __init__(self, torch, module, inp, symbol, cuh=None, served=False):
        self.torch, self.module, self.inp, self.symbol, self.cuh = torch, module, inp, symbol, cuh
        self.served = served
        rows, nk = inp["q"].shape[0], inp["kv"].shape[0]
        # The candidate may expose a dedicated size API. Otherwise the served
        # scratch bound also fits the streaming histogram variant; preallocate
        # for both arms so timed calls do not allocate large buffers.
        sizefn = getattr(module, "radix_workspace_bytes", None) if symbol != "fused_indexer_topk" else None
        if sizefn:
            nbytes = sizefn(rows, nk)
        else:
            nbytes = rows * module.scratch_bytes_per_row(nk) + module.workspace_fixed_bytes(nk)
        self.ws = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        self.out = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
        self.stats = torch.zeros(module.NUM_STATS, dtype=torch.int64, device="cuda")
        self.last = None

    def __call__(self):
        i = self.inp
        kwargs = dict(out=self.out, workspace=self.ws, stats=self.stats, serving=True)
        if self.cuh:
            kwargs["cuh_path"] = str(self.cuh)
        if self.served or self.symbol == "fused_indexer_topk":
            kwargs.update(select2=True, sample_stride=16, rank=192)
        self.last = getattr(self.module, self.symbol)(i["q"], i["kv"], i["sc"], i["w32"], i["ks"], i["ke"],
            i["lengths"], i["rb"], i["pt"], i["page_size"], TOPK, **kwargs)
        return self.last.out if hasattr(self.last, "out") else self.last


def warm(torch, fn, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for _ in range(8):
            fn()
        torch.cuda.synchronize()


def graph_call(torch, fn):
    fn()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    return graph.replay, graph


def time_block(torch, fn, seconds):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); fn(); b.record(); b.synchronize()
    pilot = a.elapsed_time(b)
    count = max(5, int(seconds * 1000 / max(pilot, 0.001)))
    # Ten chunks bound event overhead and expose a within-repetition spread.
    chunks = min(10, count)
    per = (count + chunks - 1) // chunks
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(chunks)]
    begin = time.monotonic()
    for a, b in events:
        a.record()
        for _ in range(per):
            fn()
        b.record()
    events[-1][1].synchronize()
    end = time.monotonic()
    ms = [a.elapsed_time(b) / per for a, b in events]
    return dict(ms=statistics.median(ms), min_ms=min(ms), max_ms=max(ms), block_ms=ms,
                calls=chunks * per, begin=begin, end=end)


def load_vllm(torch, a, shapes):
    if not a.vllm_hc:
        raise ValueError("vllm arm requires --vllm-hc original bench_hc.py")
    if a.vllm_overlay:
        sys.path.insert(0, str(a.vllm_overlay))
    pidx = importlib.import_module("vllm.models.kimi_k3.nvidia.specialized_prefill.indexer")
    istep = importlib.import_module("vllm.models.kimi_k3.nvidia.specialized_prefill.indexer_step")
    want = {"indexer.py": "99f1d10dacf74019", "indexer_step.py": "ba59a90ace76f364"}
    got = {"indexer.py": sha(pidx.__file__)[:16], "indexer_step.py": sha(istep.__file__)[:16]}
    if got != want:
        raise ValueError(f"vLLM overlay differs from task B5: {got} != {want}")
    qm = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.dsa_indexer_mxfp4")
    dg = importlib.import_module("vllm.utils.deep_gemm")
    dev = torch.device("cuda", 0)
    hc_shapes = {k: v for k, v in shapes.items() if k != "small"}
    hc_shapes["n136"] = [(16384, 136000 - 16384)]
    glob = dict(torch=torch, dev=dev, H=pidx.HEADS, D=D, TOPK=TOPK, SHAPES=hc_shapes,
                pidx=pidx, istep=istep, mxfp4_q_quant=qm.mxfp4_q_quant,
                mqa_logits_mx_inputs=dg.mqa_logits_mx_inputs, pairs_of=pairs_of,
                E2M1=torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=dev))
    tree = ast.parse(a.vllm_hc.read_text())
    names = {"Chunk", "mxfp4", "keys_for", "build", "flagged"}
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in defs} != names:
        raise ValueError("bench_hc.py helper definitions missing")
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(a.vllm_hc), "exec"), glob)
    return glob, dict(bench_hc=str(a.vllm_hc), bench_hc_sha256=sha(a.vllm_hc), vllm_overlay=got,
                      vllm_files=[pidx.__file__, istep.__file__])
