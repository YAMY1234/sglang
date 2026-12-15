# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""WQ-MX: the DSA DCP target-verify index logits on MXFP4 operands (part of k31ht_idxmx, K31_IDXK4=1). The WQ kernel shape of
the k31ht_wq2 headers (one Q-row query block a request, 4 math warpgroups) with DeepGEMM's MX block-scaled MMA:
MXFP4 query [B, N, 32, 64] packed + int32 ue8m0 x4 scales [B, N, 32], MXFP4 index-K pages [blocks, 64, 1, 68] (DeepGEMM's fused FP4
paged layout), FP32 head gates [B * N, 32] and logits. Same operands and schedule as deep_gemm.fp8_fp4_paged_mqa_logits; the kernel
(dg_logits_wqmx.cuh) is bitwise equal to DeepGEMM's FP4 paged kernel on the same operands (several shapes, both row splits, graph
replay; mutants caught). This module launches it through the CUDA driver (embedded headers, nvcc with DeepGEMM's flags) with MX
tensor maps; K31_DG_KV_EF unset (0).

Engages (paged_fn) only when: cc 10.7; DCP size > 1 (with K31HT_DSA_SELECT on, the trigger form, whose successor
gvr_2 waits first; otherwise the NT form = the same header with its early launch_dependents line removed, so the dependent launch
is implied at grid exit as for the served 1blk kernel and DeepGEMM 0.2.8's paged logits);
Q = next_n in 5..7 (Q8 does not fit TMEM in this form); packed int8 query [B, Q, 32, 64] contiguous + int32 scales [B, Q, 32]
contiguous; uint8 pages [blocks, 64, 1, 68] with 68-byte rows and a 16-byte-multiple page stride; FP32 gates [B * Q, 32] unit column
stride; int32 context lengths [B, Q] contiguous; int32 block table unit column stride; int32 schedule [SMs + 1, 2]; no clean_logits;
under capture, a kernel already built in this process. Every decision reads process config and shapes only (rank-uniform, no
collective). Otherwise the stock deep_gemm.fp8_fp4_paged_mqa_logits runs (same operands)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import torch

from . import wqmx_headers

CC = (10, 7)
HEADS, HEAD_DIM, PAGE = 32, 128, 64
VAL_B, ROW_B = 64, 68
SWIZZLE = HEAD_DIM // 2  # 64-byte swizzle for packed FP4 rows (DeepGEMM's FP4 maps)
SPLIT_KV = 256
SPECIALIZED_THREADS, MATH_THREADS = 128, 256
LOGITS_ALIGN = 1024 // 4
MAX_SHARED = 232448
SPLIT = 2
KV_STAGES = 10  # DeepGEMM's FP4 paged launch value
SYMBOL = "k31_dg_logits_wqmx"
NVCC_FLAGS = (
    "-O3", "--compiler-options=-O3", "--ptxas-options=--register-usage-level=10", "--generate-line-info", "-std=c++20",
    "--compiler-options=-fPIC", "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
    "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi",
)
STATS = {"engaged": 0, "engaged_capturing": 0, "declined": 0}
_DECLINES: set = set()
_ENGAGE_LOGGED = [False]


def driver():
    from cuda.bindings import driver

    return driver


def check(result: tuple, what: str) -> tuple:
    if int(result[0]) != 0:
        raise RuntimeError(f"{what} failed: {result[0]!r}")
    return result[1:]


def cache_dir() -> Path:
    root = os.environ.get("SGLANG_CACHE_DIR") or "~/.cache/sglang"
    return Path(os.path.expanduser(root)) / "k31ht_wqmx"


class Kernel:
    def __init__(self, function, block, shared, cubin):
        self.function, self.block, self.shared_memory_bytes, self.cubin = function, tuple(block), shared, cubin
        self.sha256 = hashlib.sha256(cubin).hexdigest()


def load(cubin: bytes, symbol: str, block, shared: int) -> Kernel:
    cu = driver()
    (module,) = check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
    (function,) = check(cu.cuModuleGetFunction(module, symbol.encode()), symbol)
    if shared > 48 * 1024:
        check(cu.cuFuncSetAttribute(function, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared),
              "cuFuncSetAttribute")
    return Kernel(function, block, shared, cubin)


def launch(kernel: Kernel, grid, arguments: list, stream: int) -> None:
    """cuLaunchKernelEx, plain stream-ordered launch (no programmatic serialization). Graph-capturable."""
    cu = driver()
    addresses = [a.getPtr() if isinstance(a, cu.CUtensorMap) else ctypes.addressof(a) for a in arguments]
    pointer_array = (ctypes.c_void_p * len(addresses))(*addresses)
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid
    config.blockDimX, config.blockDimY, config.blockDimZ = kernel.block
    config.sharedMemBytes = kernel.shared_memory_bytes
    config.hStream = cu.CUstream(stream)
    config.attrs = []
    config.numAttrs = 0
    check(cu.cuLaunchKernelEx(config, kernel.function, ctypes.addressof(pointer_array), 0), "cuLaunchKernelEx")


def materialize() -> Path:
    """Write wqmx_headers.HEADERS under cache_dir()/src-<digest>/ once (atomic rename); check every file's sha256."""
    digest = hashlib.sha256("".join(f"{k}\0{v}\0" for k, v in sorted(wqmx_headers.SHA256.items())).encode()).hexdigest()[:24]
    final = cache_dir() / f"src-{digest}"
    if not final.is_dir():
        final.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"src-{digest}.", dir=str(final.parent)))
        for rel, text in wqmx_headers.HEADERS.items():
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        try:
            work.rename(final)
        except OSError:
            if not final.is_dir():
                raise
    for rel, sha in wqmx_headers.SHA256.items():
        if hashlib.sha256((final / rel).read_bytes()).hexdigest() != sha:
            raise RuntimeError(f"K31_IDXK4 WQ-MX: {final / rel} does not match its sha256")
    return final


def _up(x, a):
    return -(-x // a) * a


def storage_bytes(q: int, q_stages: int, kv_stages: int, tmem_stages: int) -> int:
    """sizeof(MQALogitsSharedStorage<32, 128, true, q, 256, ..., float_e2m1_t, float>)."""
    umma_n = _up(q * HEADS, 8)
    off = q_stages * umma_n * VAL_B + kv_stages * SPLIT_KV * VAL_B
    off = _up(off, 128) + q_stages * _up(umma_n, 128) * 4
    off = _up(off, 128) + kv_stages * SPLIT_KV * 4
    off = _up(off, 128) + q_stages * _up(q * HEADS * 4, 128)
    off += 8 * 2 * (q_stages + kv_stages + tmem_stages) + 4
    return _up(off, 512)


@cache
def config(q: int) -> tuple:
    """(q_stages, kv_stages, tmem_stages, shared_bytes) at Q = ``q`` (5..7), the default WQ-MX configuration."""
    if not 4 < q <= 7:
        raise ValueError(f"K31_IDXK4 WQ-MX: Q in 5..7, got {q}")
    tmem = 3 if 3 * HEADS * q + 16 <= 512 else 2
    if 2 * HEADS * q + 16 > 512:
        raise ValueError(f"K31_IDXK4 WQ-MX: Q {q} does not fit TMEM")
    size = storage_bytes(q, 2, KV_STAGES, tmem)
    if size > MAX_SHARED:
        raise ValueError(f"K31_IDXK4 WQ-MX: {KV_STAGES} index-K stages need {size} B > {MAX_SHARED}")
    return 2, KV_STAGES, tmem, size


def threads() -> int:
    return SPECIALIZED_THREADS + MATH_THREADS * SPLIT


def source(q: int, nt: str = "") -> str:
    """The WQ-MX unit text at Q = ``q`` (row split 2; no evict-first or test-mutant prefix)."""
    q_stages, kv, tmem, size = config(q)
    return f"""
#include <{'dg_logits_wqmx_nt.cuh' if nt else 'dg_logits_wqmx.cuh'}>{('  // v0.4 NT form, header sha256 ' + nt) if nt else ''}

using namespace deep_gemm;

static_assert(sizeof(layout::MQALogitsSharedStorage<
    {HEADS}, {HEAD_DIM}, true, {q}, {SPLIT_KV}, {q_stages}, {kv}, {tmem}, cutlass::float_e2m1_t, float
>) == {size}, "Incorrect WQ-MX logits shared-memory size");

extern "C" __global__ void __launch_bounds__({threads()}, 1) {SYMBOL}(
        const uint32_t num_q_tokens_total, const uint32_t logits_stride, const uint32_t block_table_stride,
        const uint32_t* context_lens, float* logits, const uint32_t* block_table, const uint32_t* indices,
        const uint32_t* schedule_meta,
        const __grid_constant__ cute::TmaDescriptor tensor_map_q, const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
        const __grid_constant__ cute::TmaDescriptor tensor_map_kv, const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
        const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {{
    k31_paged_mqa_logits_wq_mx<{q}, {q_stages}, {kv}, {tmem}, {SPLIT}, cutlass::float_e2m1_t>(
        num_q_tokens_total, logits_stride, block_table_stride, context_lens, logits, block_table, schedule_meta,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights);
}}
"""


def nvcc() -> str:
    root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    return str(Path(root) / "bin" / "nvcc")


def dg_include() -> str:
    import deep_gemm

    return str(Path(deep_gemm.__file__).resolve().parent / "include")


def compile_unit(text: str, src: Path) -> bytes:
    """nvcc ``text`` to a cubin (sm_100f, DeepGEMM's flags), headers from ``src`` and ``src``/dg_include ahead of the installed
    DeepGEMM include tree (CUTLASS / CuTe). Disk cache keyed by unit text, header digests, flags and the nvcc version."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("K31_IDXK4 WQ-MX: compiling inside CUDA-graph capture")
    version = subprocess.run([nvcc(), "--version"], capture_output=True, text=True, check=True).stdout
    flags = ("--gpu-architecture=sm_100f", *NVCC_FLAGS, "--include-path", str(src), "--include-path", str(src / "dg_include"),
             "--include-path", dg_include())
    key = hashlib.sha256("\0".join([text, *sorted(wqmx_headers.SHA256.values()), *flags, version]).encode()).hexdigest()[:24]
    cached = cache_dir() / f"wqmx-{key}.cubin"
    if cached.is_file():
        return cached.read_bytes()
    with tempfile.TemporaryDirectory() as work:
        unit, out = Path(work, "kernel.cu"), Path(work, "kernel.cubin")
        unit.write_text(text)
        result = subprocess.run([nvcc(), str(unit), "--cubin", "--output-file", str(out), *flags], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"K31_IDXK4 WQ-MX: nvcc failed: {result.stderr[-4000:]}")
        data = out.read_bytes()
    cached.parent.mkdir(parents=True, exist_ok=True)
    temporary = cached.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(cached)
    return data


# The header's PDL synchronization (the k31ht_wq2 launcher's check_header, unchanged): one grid-dependency wait directly followed by thread 0's
# fence.acq_rel.gpu + launch_dependents block, then the two TMA producer branches each starting with fence.proxy.async.global.
_WAIT = "cudaGridDependencySynchronize();"
_TRIGGER = r'asm volatile("fence.acq_rel.gpu;\n\tgriddepcontrol.launch_dependents;" ::: "memory");'
_TRIGGER_BLOCK = ("if (threadIdx.x == 0) {", _TRIGGER, "}", "__syncwarp();")
_FENCE = 'asm volatile("fence.proxy.async.global;" ::: "memory");'
_TMA_BRANCHES = ("if (warp_idx == kSpecWarpStart) {", "} else if (warp_idx == kSpecWarpStart + 1) {")
_AFTER_TMA_BRANCHES = "} else if (warp_idx == kSpecWarpStart + 2) {"


def check_header(text: str) -> None:
    code = [line for line in (raw.strip() for raw in text.splitlines()) if line and not line.startswith("//")]
    problems = []
    if code.count(_FENCE) != 2:
        problems.append(f"{code.count(_FENCE)} async-proxy fences, expected 2")
    unfenced = sum(1 for line in code
                   if ("cudaTriggerProgrammaticLaunchCompletion" in line or "launch_dependents" in line) and line != _TRIGGER)
    if unfenced:
        problems.append(f"{unfenced} dependent-launch triggers without the fence")
    if code.count(_WAIT) != 1 or code.count(_TRIGGER) != 1:
        problems.append(f"{code.count(_WAIT)} grid-dependency waits and {code.count(_TRIGGER)} fenced triggers, expected 1 each")
    else:
        wait = code.index(_WAIT)
        if tuple(code[wait + 1:wait + 1 + len(_TRIGGER_BLOCK)]) != _TRIGGER_BLOCK:
            problems.append("thread 0's fenced trigger block does not directly follow the wait")
        heads = [next((i for i in range(wait, len(code)) if code[i] == opener), None)
                 for opener in (*_TMA_BRANCHES, _AFTER_TMA_BRANCHES)]
        if None in heads or not heads[0] < heads[1] < heads[2]:
            problems.append("the TMA producer branches were not found after the wait")
        else:
            for name, head in zip(("q / weights", "index-K / scales"), heads[:2]):
                if code[head + 1] != _FENCE:
                    problems.append(f"the {name} TMA branch does not start with the fence")
            stray = sum(1 for i, line in enumerate(code) if "tma::copy" in line and not heads[0] < i < heads[2])
            if stray:
                problems.append(f"{stray} TMA copies outside the fenced branches")
    if text.count("void k31_paged_mqa_logits_wq_mx(") != 1:
        problems.append("no single WQ-MX entry")
    if problems:
        raise RuntimeError("K31_IDXK4 WQ-MX: dg_logits_wqmx.cuh lost its synchronization or entry: " + "; ".join(problems))


_NT_LINE = "// K31 WQ-MX NT form (v0.4): no early launch_dependents; the dependent launch is implied at grid exit"


def derive_nt(text: str) -> str:
    """dg_logits_wqmx.cuh with its one fenced trigger line replaced by a comment (nothing else changes)."""
    lines = text.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.strip() == _TRIGGER]
    if len(hits) != 1:
        raise RuntimeError(f"K31_IDXK4 WQ-MX NT: {len(hits)} trigger lines, expected 1")
    line = lines[hits[0]]
    lines[hits[0]] = line[:len(line) - len(line.lstrip())] + _NT_LINE + "\n"
    return "".join(lines)


def check_header_nt(text: str) -> None:
    """The NT header keeps the one grid-dependency wait and both async-proxy fences and has no dependent-launch trigger."""
    code = [line for line in (raw.strip() for raw in text.splitlines()) if line and not line.startswith("//")]
    problems = []
    if code.count(_WAIT) != 1:
        problems.append(f"{code.count(_WAIT)} grid-dependency waits, expected 1")
    if code.count(_FENCE) != 2:
        problems.append(f"{code.count(_FENCE)} async-proxy fences, expected 2")
    trig = sum(1 for line in code if "launch_dependents" in line or "cudaTriggerProgrammaticLaunchCompletion" in line)
    if trig:
        problems.append(f"{trig} dependent-launch triggers, expected 0")
    if text.count("void k31_paged_mqa_logits_wq_mx(") != 1:
        problems.append("no single WQ-MX entry")
    if problems:
        raise RuntimeError("K31_IDXK4 WQ-MX NT: " + "; ".join(problems))


def materialize_nt(src: Path, text: str) -> str:
    """Write dg_logits_wqmx_nt.cuh next to the checked header (atomic); return its sha256 (part of the unit text, so the cache key)."""
    nt = derive_nt(text)
    check_header_nt(nt)
    sha = hashlib.sha256(nt.encode("utf-8")).hexdigest()
    path = src / "dg_logits_wqmx_nt.cuh"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(nt.encode("utf-8"))
        temporary.replace(path)
    return sha


_BUILT: set = set()


@cache
def build(device_index: int, q: int, nt: bool = False) -> Kernel:
    """Check the header, compile (disk cache) and load WQ-MX at Q = ``q`` (``nt``: the NT form). Call outside CUDA-graph capture."""
    src = materialize()
    text = (src / "dg_logits_wqmx.cuh").read_text(encoding="utf-8")
    check_header(text)
    tag = materialize_nt(src, text) if nt else ""
    with torch.cuda.device(device_index):
        cubin = compile_unit(source(q, tag), src)
        kernel = load(cubin, SYMBOL, (threads(), 1, 1), config(q)[3])
    _BUILT.add((device_index, q, bool(nt)))
    return kernel


def _encode(dtype, base: int, dims, strides_bytes, box, swizzle):
    cu = driver()
    u64, u32 = cu.cuuint64_t, cu.cuuint32_t
    (tensor_map,) = check(
        cu.cuTensorMapEncodeTiled(
            dtype, len(dims), base, [u64(d) for d in dims], [u64(s) for s in strides_bytes], [u32(b) for b in box],
            [u32(1)] * len(dims), cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled(K31_IDXK4 WQ-MX)",
    )
    return tensor_map


_maps: dict = {}


def tensor_maps(q4, sf_q, pages, weights, q):
    """(q, sf_q, kv, sf_kv, weights) maps; keyed by every value a map encodes (graph buffers are
    sliced per batch size from one allocation, so one address recurs with other row counts)."""
    rows = q4.shape[0] * q4.shape[1]
    blocks = pages.shape[0]
    page_bytes = pages.stride(0)
    key = (q4.data_ptr(), sf_q.data_ptr(), rows, pages.data_ptr(), blocks, page_bytes, weights.data_ptr(), weights.stride(0), q)
    maps = _maps.get(key)
    if maps is None:
        cu = driver()
        dt = cu.CUtensorMapDataType
        fp4, i32, f32 = dt.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, dt.CU_TENSOR_MAP_DATA_TYPE_INT32, dt.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
        sw64, none = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
        base = pages.data_ptr()
        tm_q = _encode(fp4, q4.data_ptr(), (HEAD_DIM, rows * HEADS), (VAL_B,), (2 * SWIZZLE, q * HEADS), sw64)
        tm_sf_q = _encode(i32, sf_q.data_ptr(), (HEADS, rows), (HEADS * 4,), (HEADS, q), none)
        tm_kv = _encode(fp4, base, (HEAD_DIM, PAGE, blocks), (VAL_B, page_bytes), (2 * SWIZZLE, PAGE, 1), sw64)
        tm_sf_kv = _encode(i32, base + PAGE * VAL_B, (PAGE, blocks), (page_bytes,), (PAGE, 1), none)
        tm_w = _encode(f32, weights.data_ptr(), (HEADS, rows), (weights.stride(0) * 4,), (HEADS, q), none)
        maps = _maps[key] = (tm_q, tm_sf_q, tm_kv, tm_sf_kv, tm_w)
    return maps


def logits_wqmx(q4, sf_q, fused_cache, weights, context_lens, block_table, schedule, max_context_len, nt=False):
    """FP32 logits [B * Q, max_context_len] with DeepGEMM's padded row stride. Callers check eligibility first (why_not)."""
    batch, next_n = q4.shape[0], q4.shape[1]
    blocks, page, _, row = fused_cache.shape
    rows = batch * next_n
    stride = -(-(-(-max_context_len // SPLIT_KV) * SPLIT_KV) // LOGITS_ALIGN) * LOGITS_ALIGN
    logits = torch.empty((rows, stride), device=q4.device, dtype=torch.float32)[:, :max_context_len]
    device_index = q4.device.index if q4.device.index is not None else torch.cuda.current_device()
    kernel = build(device_index, next_n, bool(nt))
    pages = fused_cache.as_strided((blocks, page * row), (fused_cache.stride(0), 1))
    tm_q, tm_sf_q, tm_kv, tm_sf_kv, tm_w = tensor_maps(q4, sf_q, pages, weights, next_n)
    args = [
        ctypes.c_uint32(rows), ctypes.c_uint32(stride), ctypes.c_uint32(block_table.stride(0)),
        ctypes.c_void_p(context_lens.data_ptr()), ctypes.c_void_p(logits.data_ptr()),
        ctypes.c_void_p(block_table.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(schedule.data_ptr()),
        tm_q, tm_sf_q, tm_kv, tm_sf_kv, tm_w,
    ]
    launch(kernel, (schedule.shape[0] - 1, 1, 1), args, torch.cuda.current_stream().cuda_stream)
    return logits, kernel


def why_not(q4, sf_q, kv_cache, weights, context_lens, block_table, schedule, max_context_len, clean_logits, nt=False):
    """None when the call is eligible for WQ-MX, else the reason (shapes and process config only)."""
    if clean_logits:
        return "clean_logits"
    if not q4.is_cuda or tuple(torch.cuda.get_device_capability(q4.device)) != CC:
        return f"device cc {tuple(torch.cuda.get_device_capability(q4.device)) if q4.is_cuda else 'cpu'} != {CC}"
    if q4.dim() != 4 or tuple(q4.shape[2:]) != (HEADS, VAL_B) or q4.dtype != torch.int8 or not q4.is_contiguous():
        return f"query {tuple(q4.shape)} {q4.dtype} contiguous={q4.is_contiguous()}"
    batch, next_n = q4.shape[0], q4.shape[1]
    if tuple(sf_q.shape) != (batch, next_n, HEADS) or sf_q.dtype != torch.int32 or not sf_q.is_contiguous():
        return f"query scales {tuple(sf_q.shape)} {sf_q.dtype} contiguous={sf_q.is_contiguous()}"
    if not 4 < next_n <= 7:
        return f"next_n {next_n} outside 5..7"
    if batch == 0:
        return "empty batch"
    if (kv_cache.dim() != 4 or tuple(kv_cache.shape[1:]) != (PAGE, 1, ROW_B) or kv_cache.dtype != torch.uint8
            or kv_cache.stride(1) != ROW_B or kv_cache.stride(3) != 1 or kv_cache.stride(0) % 16):
        return f"index-K cache {tuple(kv_cache.shape)} {kv_cache.dtype} strides {tuple(kv_cache.stride())}"
    if (weights.dtype != torch.float32 or weights.dim() != 2 or tuple(weights.shape) != (batch * next_n, HEADS)
            or weights.stride(1) != 1):
        return f"head gates {tuple(weights.shape)} {weights.dtype} strides {tuple(weights.stride())}"
    if context_lens.dtype != torch.int32 or tuple(context_lens.shape) != (batch, next_n) or not context_lens.is_contiguous():
        return f"context lengths {tuple(context_lens.shape)} {context_lens.dtype}"
    if block_table.dtype != torch.int32 or block_table.dim() != 2 or block_table.shape[0] != batch or block_table.stride(1) != 1:
        return f"block table {tuple(block_table.shape)} {block_table.dtype} strides {tuple(block_table.stride())}"
    if schedule.dtype != torch.int32 or schedule.dim() != 2 or schedule.shape[1] != 2 or schedule.shape[0] < 2:
        return f"schedule {tuple(schedule.shape)} {schedule.dtype}"
    device_index = q4.device.index if q4.device.index is not None else torch.cuda.current_device()
    if (device_index, next_n, bool(nt)) not in _BUILT and torch.cuda.is_current_stream_capturing():
        return f"Q {next_n} not built before CUDA-graph capture"
    return None


def successor_waits_first(dcp_size: int):
    """None when the next kernel is the gvr_2 top-k (DCP size > 1, K31HT_DSA_SELECT on), else the reason."""
    if dcp_size <= 1:
        return f"dcp_size {dcp_size} (next kernel is not the DCP gvr_2 top-k)"
    sharded = sys.modules.get("sglang.srt.layers.attention.dsa.dsa_dcp_sharded")
    select = getattr(sharded, "_k31ht_select", None)
    if not getattr(select, "ENABLED", False):
        return "K31HT_DSA_SELECT off (next kernel is not the gvr_2 top-k)"
    return None


def decline(reason: str) -> None:
    STATS["declined"] += 1
    if reason not in _DECLINES:
        _DECLINES.add(reason)
        print(f"K31_IDXK4 WQMX DECLINE pid={os.getpid()} reason={reason}", file=sys.stderr, flush=True)


def engaged_line(q4, max_context_len, kernel, nt=False) -> None:
    capturing = torch.cuda.is_current_stream_capturing()
    STATS["engaged"] += 1
    STATS["engaged_capturing"] += int(capturing)
    if not _ENGAGE_LOGGED[0]:
        _ENGAGE_LOGGED[0] = True
        print(f"K31_IDXK4 WQMX ENGAGE pid={os.getpid()} dev={torch.cuda.get_device_name(q4.device)!r} "
              f"cc={'.'.join(map(str, torch.cuda.get_device_capability(q4.device)))} B={q4.shape[0]} next_n={q4.shape[1]} "
              f"width={max_context_len} capturing={int(capturing)} kv_stages={KV_STAGES} form={'nt' if nt else 'trigger'} "
              f"cubin_sha256={kernel.sha256[:16]}",
              file=sys.stderr, flush=True)
