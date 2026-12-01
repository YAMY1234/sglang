"""SM count of the green context ("lane") that owns the current CUDA stream.

Two-lane serving runs decode and prefill concurrently in one process, each on the streams of its own green context.
Kernels that size their grid from the device's SM count then oversubscribe their lane, and the ones that need every
CTA resident (grid barriers, cooperative launches) can hang. With SGLANG_LANE_SM=1 those kernels size their grid with
lane_sm_count(): the SM count of the green context of the current stream (cuStreamGetGreenCtx), or the whole device
for a stream outside a green context. With it unset every helper returns the whole device's count and the callers keep
their original paths.

The grid is decided when the kernel is launched or captured, so a lane's kernels (and its CUDA graph captures) must be
issued on that lane's streams.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_LANE_SM", "0") == "1"
_CU_DEV_RESOURCE_TYPE_SM = 1
# CUdevResource: CUdevResourceType type; unsigned char _internal_padding[92]; union { CUdevSmResource sm; ... }.
# CUdevSmResource starts with unsigned int smCount.
_SM_COUNT_OFFSET = 96
_RESOURCE_BYTES = 512

_get_device_properties = torch.cuda.get_device_properties
_raw_stream = torch._C._cuda_getCurrentRawStream

# raw stream handle -> (SM count, lane key); lane key: the green context handle, 0 outside one
_by_stream: dict = {}
_device_sms: dict = {}
_lock = threading.Lock()
_cu = None
_cublas = None


def lane_sm_enabled() -> bool:
    return _ENABLED


def _index(device) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def device_sm_count(device=None) -> int:
    """The whole device's SM count."""
    idx = _index(device)
    n = _device_sms.get(idx)
    if n is None:
        n = int(_get_device_properties(idx).multi_processor_count)
        _device_sms[idx] = n
    return n


def _driver():
    global _cu
    if _cu is None:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuStreamGetGreenCtx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        cu.cuStreamGetGreenCtx.restype = ctypes.c_int
        cu.cuGreenCtxGetDevResource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        cu.cuGreenCtxGetDevResource.restype = ctypes.c_int
        _cu = cu
    return _cu


def _query(handle: int, idx: int) -> tuple:
    """(SM count, lane key) of a raw stream handle: its green context's SMs, or the device's."""
    full = device_sm_count(idx)
    if handle in (0, 1, 2):  # legacy / per-thread default streams
        return full, 0
    cu = _driver()
    gctx = ctypes.c_void_p()
    if cu.cuStreamGetGreenCtx(ctypes.c_void_p(handle), ctypes.byref(gctx)) != 0 or not gctx.value:
        return full, 0
    buf = (ctypes.c_ubyte * _RESOURCE_BYTES)()
    rc = cu.cuGreenCtxGetDevResource(gctx, buf, _CU_DEV_RESOURCE_TYPE_SM)
    if rc != 0:
        raise RuntimeError(f"cuGreenCtxGetDevResource failed ({rc}) for stream {handle:#x}")
    n = ctypes.c_uint.from_buffer(buf, _SM_COUNT_OFFSET).value
    if not 0 < n <= full:
        raise RuntimeError(f"green context of stream {handle:#x} reports {n} SMs (device {full})")
    return int(n), int(gctx.value)


def _handle(stream) -> int:
    if isinstance(stream, int):
        return stream
    return int(stream.cuda_stream)


def _lookup(handle: int, idx: int) -> tuple:
    v = _by_stream.get(handle)
    if v is None:
        with _lock:
            v = _by_stream.get(handle)
            if v is None:
                v = _query(handle, idx)
                _by_stream[handle] = v
                if v[1]:
                    logger.info("lane_sm: stream %#x is in green context %#x with %d SMs", handle, v[1], v[0])
    return v


def register_lane_stream(stream, sm_count: int, key: Optional[int] = None) -> None:
    """Record a stream's lane SM count without the driver query (e.g. a stream made by cuStreamCreate in a context from
    cuCtxFromGreenCtx, or a test that fakes a lane). key: the lane identity for per-lane workspaces (default -sm_count)."""
    _by_stream[_handle(stream)] = (int(sm_count), int(key) if key is not None else -int(sm_count))


def stream_sm_count(stream, device=None) -> int:
    """SM count available to ``stream`` (its green context's, else the device's)."""
    idx = _index(device)
    if not _ENABLED:
        return device_sm_count(idx)
    return _lookup(_handle(stream), idx)[0]


def lane_sm_count(device: Union[None, int, str, torch.device] = None) -> int:
    """SM count available to the current stream of ``device``: its green context's SMs, else the whole device."""
    idx = _index(device)
    if not _ENABLED:
        return device_sm_count(idx)
    return _lookup(_raw_stream(idx), idx)[0]


def lane_key(device: Union[None, int, str, torch.device] = None) -> tuple:
    """Identity of the current stream's lane, for per-lane workspaces and counters: (device index, green context
    handle), handle 0 outside a green context (and always 0 with SGLANG_LANE_SM unset)."""
    idx = _index(device)
    if not _ENABLED:
        return (idx, 0)
    return (idx, _lookup(_raw_stream(idx), idx)[1])


def lane_apply_cublas(device=None) -> None:
    """Set the current thread's torch cuBLAS handle's SM count target to the current lane's SMs (0 = no target on the
    whole device). cuBLAS handles are per thread: call after selecting a lane's stream, again after switching lanes."""
    global _cublas
    if not _ENABLED:
        return
    if _cublas is None:
        _cublas = False
        for line in open("/proc/self/maps"):
            path = line.split()[-1]
            name = os.path.basename(path)
            if name.startswith("libcublas.so"):
                fn = ctypes.CDLL(path).cublasSetSmCountTarget
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
                fn.restype = ctypes.c_int
                _cublas = fn
                break
    if not _cublas:
        raise RuntimeError("lane_apply_cublas: libcublas is not loaded")
    idx = _index(device)
    n = lane_sm_count(idx)
    rc = _cublas(ctypes.c_void_p(torch.cuda.current_blas_handle()), 0 if n >= device_sm_count(idx) else n)
    if rc != 0:
        raise RuntimeError(f"cublasSetSmCountTarget failed ({rc})")


def flashinfer_coop_reserved_sms(lane_sms, device_sms: int, reserve: int = 8) -> int:
    """FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS for a process whose lanes have ``lane_sms`` SMs.

    FlashInfer's trtllm-gen MoE routing sizes its cooperative grid once per process (static SM count of the device
    minus this reserve), so the grid must fit the smallest lane: device - min(lanes) + reserve."""
    return int(device_sms) - min(int(x) for x in lane_sms) + int(reserve)
