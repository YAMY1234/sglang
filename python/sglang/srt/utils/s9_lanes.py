"""S9b two-lane execution (green-context SM split inside one scheduler process).

SGLANG_S9_TWOLANE=1 (default off) splits the GPU into two green contexts: lane A runs the decode
rounds (spec verify, draft, draft-extend, post-verify graphs) and lane B the prefill forwards.
All of a lane's GPU work goes to that lane's streams; a lane has one green stream per stream the
code touches (scheduler / forward / copy / helper streams), created in the lane's green context.
Lanes never join through a common stream: cross-lane order is explicit (handoff events).

Host side runs on one thread: the scheduler loop serves both lanes, and the decode lane is also
served from checkpoints between the segments of the prefill's breakable CUDA graph replay, so a
decode round can be launched while a 16K prefill is being launched. Per-forward host state the
prefill set before a checkpoint (attention metadata, model-level per-forward attributes) is saved
and restored around the nested decode work (the attribute set is learned from the first prefill
forwards, see learn_*).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_S9_TWOLANE", "0") == "1"
_SMS = [int(x) for x in os.environ.get("SGLANG_S9_LANE_SMS", "112,100").split(",")]
# Driver work-queue isolation between the two green contexts (CUDA 13.1+ workqueue config resource).
_WQ_BALANCED = os.environ.get("SGLANG_S9_WQ_BALANCED", "1") == "1"
_WQ_LIMIT = int(os.environ.get("SGLANG_S9_WQ_LIMIT", "16"))
# Every Python SM-count query reports min(A, B) (prototype S9_SMCONST): one value for every cache in the process.
_SM_REPORT = os.environ.get("SGLANG_S9_SM_REPORT", "min")


def _log(msg: str) -> None:
    sys.stderr.write(f"[s9b] {msg}\n")
    sys.stderr.flush()


class _State:
    installed = False
    created = False
    device = None
    gctx: Dict[str, Any] = {}
    sm: Dict[str, int] = {}
    twins: Dict[Tuple[int, str], Any] = {}  # (original handle, lane) -> lane stream
    twin_of: Dict[int, Tuple[int, str]] = {}  # lane stream handle -> (original handle, lane)
    wq_mode = "none"
    cublas = None
    ckpt_fn = None
    ckpt_ok = False
    learned: List[Tuple[Any, str]] = []
    learn_n = 0
    stats: Dict[str, Any] = {"twins": 0, "ckpt_calls": 0, "ckpt_served": 0, "restored_attrs": 0}
    xlane: Dict[str, int] = {}
    # called as fn(leaving_lane) on the leaving lane's current stream, before every lane switch (enter and exit)
    switch_hooks: List[Any] = []


S = _State
_tl = threading.local()


def current_lane() -> Optional[str]:
    return getattr(_tl, "lane", None)


def report_sm() -> Optional[int]:
    if not ENABLED:
        return None
    if _SM_REPORT == "min":
        return min(S.sm.values()) if S.sm else min(_SMS)
    return None


# ----------------------------------------------------------------------------- green contexts
def _cu_check(r):
    from cuda.bindings import driver as cu

    err = r[0] if isinstance(r, tuple) else r
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    if isinstance(r, tuple):
        return r[1] if len(r) == 2 else r[1:]
    return None


def _find(enum_cls, *parts):
    for name in dir(enum_cls):
        if all(p in name for p in parts):
            return getattr(enum_cls, name)
    return None


def _create():
    """Two green contexts on the current device: A = _SMS[0] SMs (rounded up by the driver), B = the rest."""
    import torch
    from cuda.bindings import driver as cu

    dev = torch.cuda.current_device()
    torch.cuda.init()
    torch.empty(1, device="cuda")  # primary context current on this thread
    _cu_check(cu.cuInit(0))
    cudev = _cu_check(cu.cuDeviceGet(dev))
    RT = cu.CUdevResourceType
    sm_res = _cu_check(cu.cuDeviceGetDevResource(cudev, RT.CU_DEV_RESOURCE_TYPE_SM))
    res, nb, remaining = _cu_check(cu.cuDevSmResourceSplitByCount(1, sm_res, 0, _SMS[0]))
    a_res = res[0] if isinstance(res, (list, tuple)) else res
    wq = None
    if _WQ_BALANCED:
        try:
            wq_type = _find(RT, "WORKQUEUE_CONFIG")
            wq = _cu_check(cu.cuDeviceGetDevResource(cudev, wq_type))
            scope_enum = next(getattr(cu, n) for n in dir(cu) if "WorkqueueConfigScope" in n)
            bal = _find(scope_enum, "BALANCED")
            wq.wqConfig.sharingScope = bal
            wq.wqConfig.wqConcurrencyLimit = _WQ_LIMIT
            S.wq_mode = f"balanced(limit={_WQ_LIMIT})"
        except Exception as e:  # noqa: BLE001
            _log(f"workqueue config unavailable ({e!r}); green contexts share the device work queues")
            wq = None
            S.wq_mode = f"device(err {e!r})"
    flag = _find(cu.CUgreenCtxCreate_flags, "DEFAULT_STREAM")
    for lane, r in (("A", a_res), ("B", remaining)):
        rs = [r] + ([wq] if wq is not None else [])
        desc = _cu_check(cu.cuDevResourceGenerateDesc(rs, len(rs)))
        g = _cu_check(cu.cuGreenCtxCreate(desc, cudev, flag))
        got = _cu_check(cu.cuGreenCtxGetDevResource(g, RT.CU_DEV_RESOURCE_TYPE_SM))
        S.gctx[lane] = g
        S.sm[lane] = int(got.sm.smCount)
    S.device = dev
    S.created = True
    _log(f"green contexts on device {dev}: A {S.sm['A']} SMs (decode), B {S.sm['B']} SMs (prefill), "
         f"work queues {S.wq_mode}, CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')}")
    try:
        from sglang.srt.utils import lane_sm  # K23 (T2), optional

        S.lane_sm = lane_sm
    except Exception:
        S.lane_sm = None


def new_stream(lane: str, priority: int = 0):
    """A non-blocking stream in the lane's green context, as a torch ExternalStream."""
    import torch
    from cuda.bindings import driver as cu

    if not S.created:
        _create()
    flags = _find(cu.CUstream_flags, "NON_BLOCKING")
    h = _cu_check(cu.cuGreenCtxStreamCreate(S.gctx[lane], int(flags), int(priority)))
    s = torch.cuda.ExternalStream(stream_ptr=int(h), device=torch.device("cuda", S.device))
    lsm = getattr(S, "lane_sm", None)
    if lsm is not None:
        try:
            lsm.register_lane_stream(s, S.sm[lane])
        except Exception:
            pass
    return s


def twin(s, lane: Optional[str] = None):
    """The lane's stream for stream s (s itself outside lanes). A stream of the other lane maps to this lane's twin."""
    lane = lane or current_lane()
    if lane is None or s is None:
        return s
    h = s.cuda_stream
    t = S.twin_of.get(h)
    if t is not None:
        if t[1] == lane:
            return s
        h = t[0]
    tw = S.twins.get((h, lane))
    if tw is None:
        try:
            prio = int(s.priority)
        except Exception:
            prio = 0
        tw = new_stream(lane, prio)
        S.twins[(h, lane)] = tw
        S.twin_of[tw.cuda_stream] = (h, lane)
        S.stats["twins"] += 1
    return tw


# ----------------------------------------------------------------------------- torch patches
def _install_torch():
    import torch

    T = torch.cuda
    _gdp = T.get_device_properties
    _sw = T.Stream.wait_stream
    _swe = T.Stream.wait_event
    _sre = T.Stream.record_event
    _sq = T.Stream.query
    _ssy = T.Stream.synchronize
    _er = T.Event.record
    _ew = T.Event.wait
    _sce = T.StreamContext.__enter__
    _scx = T.StreamContext.__exit__
    _rs = torch.Tensor.record_stream
    global _RS
    _RS = _rs
    _set = T.set_stream
    S.raw_record = torch._C._CudaEventBase.record
    S.raw_wait = torch._C._CudaEventBase.wait

    class _Props:
        __slots__ = ("_p",)

        def __init__(self, p):
            self._p = p

        def __getattr__(self, k):
            v = getattr(self._p, k)
            if k == "multi_processor_count":
                r = report_sm()
                if r is not None:
                    return r
            return v

        def __repr__(self):
            return repr(self._p)

    def get_device_properties(*a, **k):
        return _Props(_gdp(*a, **k))

    T.get_device_properties = get_device_properties

    def wait_stream(self, other):
        return _sw(twin(self), twin(other))

    def wait_event(self, ev):
        _xlane(ev)
        return _swe(twin(self), ev)

    def record_event(self, ev=None):
        return _sre(twin(self), ev)

    def query(self):
        return _sq(twin(self))

    def synchronize(self):
        return _ssy(twin(self))

    def ev_record(self, stream=None):
        try:
            self._s9_lane = current_lane()
        except Exception:
            pass
        return _er(self, twin(stream) if stream is not None else None)

    def ev_wait(self, stream=None):
        _xlane(self)
        return _ew(self, twin(stream) if stream is not None else None)

    def sc_enter(self):
        # re-entrant: a StreamContext object (e.g. the scheduler's forward_stream_ctx) is entered again by a nested
        # decode pass inside a prefill launch; torch keeps the previous streams on the object, so save them too
        st = self.__dict__.setdefault("_s9_saved", [])
        st.append((self.stream, self.__dict__.get("src_prev_stream"), self.__dict__.get("dst_prev_stream")))
        if current_lane() is not None and self.stream is not None:
            self.stream = twin(self.stream)
        return _sce(self)

    def sc_exit(self, *a):
        try:
            return _scx(self, *a)
        finally:
            st = self.__dict__.get("_s9_saved")
            if st:
                self.stream, sp, dp = st.pop()
                self.__dict__["src_prev_stream"] = sp
                self.__dict__["dst_prev_stream"] = dp

    def record_stream(self, stream):
        return _rs(self, twin(stream))

    def set_stream(stream):
        # a lane stream is set as is: StreamContext.__exit__ restores the previous (possibly other-lane) stream this way
        if stream is not None and stream.cuda_stream in S.twin_of:
            return _set(stream)
        return _set(twin(stream))

    # cudaFree's implicit device synchronisation (and torch.cuda.synchronize) cover the primary context only, not the
    # green contexts' streams: torch.cuda.graph() -> empty_cache() during a lazy capture (post-verify graphs at a new
    # batch size) could release cached blocks a lane's queued kernels still read or write. Two lanes: keep the cache.
    _ec = T.empty_cache

    def empty_cache():
        if S.created:
            S.stats["empty_cache_skipped"] = S.stats.get("empty_cache_skipped", 0) + 1
            return None
        return _ec()

    T.empty_cache = empty_cache
    try:
        import torch.cuda.memory as _tcm

        _tcm.empty_cache = empty_cache
    except Exception:
        pass
    T.Stream.wait_stream = wait_stream
    T.Stream.wait_event = wait_event
    T.Stream.record_event = record_event
    T.Stream.query = query
    T.Stream.synchronize = synchronize
    T.Event.record = ev_record
    T.Event.wait = ev_wait
    T.StreamContext.__enter__ = sc_enter
    T.StreamContext.__exit__ = sc_exit
    torch.Tensor.record_stream = record_stream
    T.set_stream = set_stream


def _xlane(ev) -> None:
    """Count (and log the first few of) GPU waits in one lane on an event the other lane recorded: such a wait makes
    that lane's stream wait for the other lane's work. The explicit handoff waits use raw_wait_event and are not seen."""
    cur = current_lane()
    if cur is None:
        return
    src = getattr(ev, "_s9_lane", None)
    if src is None or src == cur:
        return
    f = sys._getframe(2)
    site = []
    while f is not None and len(site) < 4:
        site.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}:{f.f_code.co_name}")
        f = f.f_back
    key = " < ".join(site)
    n = S.xlane.get(key, 0) + 1
    S.xlane[key] = n
    if n <= 3 or n in (10, 100, 1000):
        _log(f"cross-lane wait #{n}: lane {cur} waits on a lane-{src} event at {key}")


def raw_wait_event(ev, stream) -> None:
    """stream waits for ev, bypassing the lane remap (explicit cross-lane edge)."""
    S.raw_wait(ev, stream)


def raw_record(ev, stream) -> None:
    S.raw_record(ev, stream)


def _set_cublas(lane: Optional[str]) -> None:
    try:
        import ctypes

        import torch

        if S.cublas is None:
            path = None
            for ln in open("/proc/self/maps"):
                p = ln.split()[-1]
                if "libcublas.so" in p and "Lt" not in os.path.basename(p):
                    path = p
                    break
            S.cublas = False
            if path:
                fn = ctypes.CDLL(path).cublasSetSmCountTarget
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
                S.cublas = fn
        if S.cublas:
            n = S.sm.get(lane, 0) if lane in ("A", "B") else 0
            S.cublas(ctypes.c_void_p(torch.cuda.current_blas_handle()), int(n))
    except Exception as e:  # noqa: BLE001
        if S.cublas is not False:
            _log(f"cublas SM target error {e!r}")
        S.cublas = False


@contextlib.contextmanager
def lane(name: str, base_stream=None, capture: bool = False):
    """Run the body in lane `name`: every stream it touches is that lane's twin; the current stream becomes the twin
    of base_stream (default: the current stream)."""
    import torch

    prev = current_lane()
    if prev == name:
        yield
        return
    if not S.created:
        _create()
    if capture:
        torch.cuda.synchronize()
    base = base_stream if base_stream is not None else torch.cuda.current_stream()
    cm = torch.cuda.stream(base)
    _switching(prev)
    _tl.lane = name
    _set_cublas(name)
    cm.__enter__()  # base -> its lane twin (sc_enter)
    try:
        yield
    finally:
        _switching(name)
        # back to the previous lane BEFORE the stream context restores the previous stream, so that stream is not
        # remapped into this lane (a nested lane-A pass inside a lane-B launch must hand lane B its own stream back)
        _tl.lane = prev
        try:
            cm.__exit__(None, None, None)
        finally:
            _set_cublas(prev)


def _switching(leaving: Optional[str]) -> None:
    for fn in S.switch_hooks:
        fn(leaving)


# Objects never walked for tensors (shared pools, trees, configs: their tensors are not the batch's)
_WALK_NOT = ("Pool", "Allocator", "Cache", "Tree", "Node", "Controller", "Config", "Storage", "Manager", "Runner",
             "Worker", "Scheduler", "Model", "Backend", "Tokenizer", "Grammar", "Stream", "Event")


def cuda_tensors(obj, depth: int = 4, out=None, seen=None):
    """Device tensors reachable from obj (a batch / spec info / request) through sglang objects, lists and dicts,
    skipping shared structures (pools, trees, configs, runners)."""
    import torch

    out = [] if out is None else out
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            out.append(obj)
        return out
    if isinstance(obj, (list, tuple)):
        if 0 < len(obj) <= 4096 and not isinstance(obj[0], (int, float, str, bool, bytes)):
            for x in obj:
                cuda_tensors(x, depth - 1, out, seen)
        return out
    if isinstance(obj, dict):
        if len(obj) <= 4096:
            for x in obj.values():
                cuda_tensors(x, depth - 1, out, seen)
        return out
    d = getattr(obj, "__dict__", None)
    if d is None or not (getattr(type(obj), "__module__", "") or "").startswith("sglang"):
        return out
    if any(x in type(obj).__name__ for x in _WALK_NOT):
        return out
    for v in d.values():
        cuda_tensors(v, depth - 1, out, seen)
    return out


def record_on(tensors, streams) -> int:
    """record_stream every tensor's block on every stream (a lane reading another lane's tensors: the caching
    allocator must not hand the block back to the allocating lane before these streams pass the free)."""
    seen = set()
    n = 0
    for t in tensors:
        try:
            k = t.untyped_storage().data_ptr()
        except Exception:
            continue
        if k == 0 or k in seen:
            continue
        seen.add(k)
        for st in streams:
            _RS(t, st)
            n += 1
    return n


_RS = None  # torch's own Tensor.record_stream (the lane-remapping wrapper is installed over it)


# ----------------------------------------------------------------------------- graph capture / replay hooks
def _patch_graph_runners():
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner as dmod
    from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as pmod
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as bmod
    from sglang.srt.model_executor.runner_utils import pool as gp

    D = dmod.DecodeCudaGraphRunner
    dcap = D.capture

    def d_capture(self, *a, **k):
        _log(f"capture {type(self).__name__} on lane A")
        with lane("A", capture=True):
            return dcap(self, *a, **k)

    D.capture = d_capture

    P = pmod.PrefillCudaGraphRunner
    pcap = P.capture

    def p_capture(self, *a, **k):
        # decode and prefill graphs replay concurrently: the prefill graphs get their own memory pool
        saved = gp.get_global_graph_memory_pool()
        gp.set_global_graph_memory_pool(None)
        _log(f"capture {type(self).__name__} on lane B (own graph pool)")
        try:
            with lane("B", capture=True):
                return pcap(self, *a, **k)
        finally:
            gp.set_global_graph_memory_pool(saved)

    P.capture = p_capture

    BG = bmod.BreakableCUDAGraph
    get_dm = bmod.get_device_module
    csv = bmod._current_stream_var

    sync_dbg = os.environ.get("SGLANG_S9D_SYNC_SEGMENTS", "0") == "1"

    def _sync(where):
        try:
            get_dm().current_stream().synchronize()
        except Exception:
            _log(f"SYNC_SEGMENTS: CUDA error surfaced right after {where} (lane {current_lane()})")
            raise

    def replay(self) -> None:
        stream = get_dm().current_stream()
        token = csv.set(stream)
        try:
            n = len(self._break_fns)
            for i, seg in enumerate(self._segments):
                seg.replay()
                if sync_dbg:
                    _sync(f"graph segment {i}/{len(self._segments)}")
                if i < n:
                    self._break_fns[i]()
                    if sync_dbg:
                        fn = self._break_fns[i]
                        _sync(f"break fn {i} {getattr(fn, '__qualname__', None) or getattr(getattr(fn, 'func', None), '__qualname__', repr(fn))[:80]}")
                    if S.ckpt_ok and S.ckpt_fn is not None:
                        checkpoint()
        finally:
            csv.reset(token)

    BG.replay = replay


def _patch_qsa():
    import importlib

    try:
        pd = importlib.import_module("sglang.srt.layers.attention.qsa.pool_decode")
    except Exception as e:  # noqa: BLE001
        _log(f"qsa pool_decode not patched {e!r}")
        return
    o = pd._num_sms

    def _num_sms(device):
        r = report_sm()
        return r if r is not None else o(device)

    pd._num_sms = _num_sms
    for name in ("sglang.srt.layers.attention.qsa.prefill_select", "sglang.srt.layers.attention.qsa.pool_union_decode",
                 "sglang.srt.layers.attention.qsa.pool_union_ws"):
        try:
            m = importlib.import_module(name)
        except Exception:
            continue
        if getattr(m, "_num_sms", None) is o:
            m._num_sms = _num_sms


def _patch_max_active_clusters():
    """CuTe DSL persistent kernels size their grid by the device's max active clusters (occupancy API, whole GPU).
    On a lane that is a grid wider than the lane: the excess clusters run as a second, mostly idle wave. Scale it by
    the current stream's lane SMs (K23 lane_sm); compile happens under the lane's stream."""
    try:
        from sglang.srt.utils.lane_sm import device_sm_count, lane_sm_count, lane_sm_enabled
    except Exception:
        return
    if not lane_sm_enabled():
        return

    def cap(n):
        try:
            lsm, dsm = lane_sm_count(), device_sm_count()
            if 0 < lsm < dsm:
                return max(1, int(n) * lsm // dsm)
        except Exception:
            pass
        return n

    try:
        import cutlass.utils as cu

        HI = cu.HardwareInfo
        o = HI.get_max_active_clusters

        def gmac(self, *a, **k):
            return cap(o(self, *a, **k))

        HI.get_max_active_clusters = gmac
    except Exception as e:  # noqa: BLE001
        _log(f"cutlass HardwareInfo not patched {e!r}")
    try:
        import flashinfer.cute_dsl.utils as fu

        o2 = fu.get_max_active_clusters

        def g2(*a, **k):
            return cap(o2(*a, **k))

        fu.get_max_active_clusters = g2
    except Exception as e:  # noqa: BLE001
        _log(f"flashinfer get_max_active_clusters not patched {e!r}")


def _patch_input_pool():
    """S9d: the process-wide forward-input buffer pool (model_executor.input_buffers) coalesces same-named static
    inputs of every runner (req_pool_indices, seq_lens, input_ids, positions, ...) into one allocation, safe only if
    the forwards that use them are sequential. With two lanes the prefill-lane runners (PrefillCudaGraphRunner, the
    EagerRunner) and the decode-lane graph runners replay concurrently: give lane-B runners their own pool. The keys
    both groups register are logged (what the stock pool would have aliased across lanes)."""
    try:
        from sglang.srt.model_executor import input_buffers as IB
        from sglang.srt.model_executor import cuda_graph_buffer_registry as R
        from sglang.srt.model_executor.runner import eager_runner as E
        from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as P
    except Exception as e:  # noqa: BLE001
        _log(f"input pool not split {e!r}")
        return
    orig = IB.share_input_buffer
    pool_b: Dict[Any, Any] = {}
    S.pool_keys = {"A": set(), "B": set()}

    def share(name, new_buffer):
        g = getattr(S, "reg_group", "A")
        key = (name, new_buffer.numel(), new_buffer.dtype, new_buffer.device)
        S.pool_keys[g].add(key)
        if g != "B":
            return orig(name, new_buffer)
        canonical = pool_b.get(key)
        if canonical is None:
            pool_b[key] = new_buffer
            canonical = new_buffer
        return canonical.as_strided(new_buffer.size(), new_buffer.stride())

    IB.share_input_buffer = share
    if getattr(R, "share_input_buffer", None) is orig:
        R.share_input_buffer = share

    def as_b(cls):
        init = cls.__init__

        def __init__(self, *a, **k):
            prev = getattr(S, "reg_group", "A")
            S.reg_group = "B"
            try:
                return init(self, *a, **k)
            finally:
                S.reg_group = prev

        cls.__init__ = __init__

    as_b(P.PrefillCudaGraphRunner)
    as_b(E.EagerRunner)


class LaneKeyedDict(dict):
    """A module-level scratch / workspace cache keyed additionally by the current lane: one buffer per lane, so the
    two lanes' concurrent kernels never share a scratch. Graphs captured on a lane keep that lane's buffer."""

    def _k(self, k):
        return (current_lane(), k)

    def __contains__(self, k):
        return dict.__contains__(self, self._k(k))

    def __getitem__(self, k):
        return dict.__getitem__(self, self._k(k))

    def __setitem__(self, k, v):
        dict.__setitem__(self, self._k(k), v)

    def __delitem__(self, k):
        dict.__delitem__(self, self._k(k))

    def get(self, k, default=None):
        return dict.get(self, self._k(k), default)

    def setdefault(self, k, default=None):
        return dict.setdefault(self, self._k(k), default)

    def pop(self, k, *default):
        return dict.pop(self, self._k(k), *default)


# (module, attribute) of process-wide scratch caches both lanes' kernels use (S9d audit, audit_shared_scratch.md)
_LANE_CACHES = (
    ("sglang.srt.layers.bf16_gemm_pins", "_runners"),       # cuBLASLt pinned GEMMs: runner closes over its workspace
    ("sglang.srt.layers.bf16_gemm_pins", "_workspaces"),    # split-K workspace per (device, n, k)
    ("sglang.kernels.ops.gemm.hc_mix_splitk", "_scratch_cache"),
    ("sglang.kernels.ops.gemm.hc_mix_splitk", "_wide_scratch_cache"),
    ("sglang.kernels.ops.elementwise.hc_combine", "_partials_cache"),
)


def _patch_lane_caches():
    import importlib

    done = []
    for mod, attr in _LANE_CACHES:
        try:
            m = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001
            _log(f"lane cache {mod}.{attr} not patched {e!r}")
            continue
        cur = getattr(m, attr, None)
        if isinstance(cur, dict) and not isinstance(cur, LaneKeyedDict):
            assert not cur, f"{mod}.{attr} already filled before the lanes were installed"
            setattr(m, attr, LaneKeyedDict())
            done.append(f"{mod.rsplit('.', 1)[-1]}.{attr}")
    # The prefill graphs' eager logits tail wrote into the process-wide GraphSharedOutput buffer that the decode
    # graphs also write and read: the prefill lane allocates its logits per call instead.
    try:
        from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as P

        P.PrefillCudaGraphRunner._next_token_logits_buffer = lambda self, rows: None
        done.append("prefill logits -> per call")
    except Exception as e:  # noqa: BLE001
        _log(f"prefill logits buffer not patched {e!r}")
    _log(f"per-lane scratch: {done}")


def input_pool_report() -> str:
    k = getattr(S, "pool_keys", None)
    if not k:
        return "input pool not split"
    both = sorted((n, numel, str(dt)) for (n, numel, dt, _) in k["A"] & k["B"])
    return f"input pool split: A {len(k['A'])} keys, B {len(k['B'])} keys; stock pool would alias across lanes: {both}"


def install() -> None:
    """Patch torch / graph runners once per scheduler process (before the model runner is created)."""
    if not ENABLED or S.installed:
        return
    S.installed = True
    _install_torch()
    _patch_graph_runners()
    _patch_input_pool()
    _patch_lane_caches()
    if report_sm() is not None:
        _patch_qsa()
    else:
        _patch_max_active_clusters()  # prototype treatment; with K23's lane_sm (SGLANG_S9_SM_REPORT=none) the kernels ask per lane
    _log(f"installed in pid {os.getpid()}: lanes {_SMS}, SM report {report_sm()}, "
         f"CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')}")


# ----------------------------------------------------------------------------- checkpoints + transient host state
_MISSING = object()
_SKIP_KEYS = {"_parameters", "_buffers", "_modules", "_forward_hooks", "_forward_pre_hooks", "_backward_hooks",
              "_state_dict_hooks", "_load_state_dict_pre_hooks", "_non_persistent_buffers_set", "training"}


# Objects whose per-forward attributes are learned: model modules, attention / linear-attention backends and their
# helpers, graph runners. Never memory pools / allocators / caches / controllers: lane A's allocations must survive.
_LEARN_NAME = ("Backend", "Indexer", "Metadata", "Runner", "Attn", "Attention", "Sparse", "Qsa", "QSA", "Gdn", "GDN", "Ple",
               "PLE", "Mamba", "Hc", "HC")
_LEARN_NOT = ("Pool", "Allocator", "Cache", "Controller", "Band", "Chain", "Tree", "Storage", "Coordinator", "Router",
              "Manager", "Ring", "Batch", "Req", "Output", "Event", "Stream")
_LEARN_MODS = ("sglang.srt.layers", "sglang.srt.models", "sglang.srt.model_executor")


def _candidate(v) -> bool:
    import torch

    t = type(v)
    m = getattr(t, "__module__", "") or ""
    if not m.startswith("sglang") or not hasattr(v, "__dict__"):
        return False
    if isinstance(v, torch.nn.Module):
        return True
    n = t.__name__
    if any(x in n for x in _LEARN_NOT):
        return False
    return any(x in n for x in _LEARN_NAME)


def _scan(roots, max_objs: int = 40000):
    import torch

    out = {}
    stack = list(roots)
    while stack and len(out) < max_objs:
        o = stack.pop()
        if id(o) in out:
            continue
        d = getattr(o, "__dict__", None)
        if not isinstance(d, dict):
            continue
        snap = {k: v for k, v in d.items() if k not in _SKIP_KEYS}
        out[id(o)] = (o, snap)
        if isinstance(o, torch.nn.Module):
            stack.extend(m for m in o._modules.values() if m is not None)
        for v in snap.values():
            if _candidate(v):
                stack.append(v)
            elif isinstance(v, (list, tuple)) and len(v) <= 128:
                stack.extend(x for x in v if _candidate(x))
            elif isinstance(v, dict) and len(v) <= 128:
                stack.extend(x for x in v.values() if _candidate(x))
    mods = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith(_LEARN_MODS) or mod is None:
            continue
        d = getattr(mod, "__dict__", None)
        if d is None:
            continue
        mods[name] = (mod, {k: v for k, v in d.items() if not k.startswith("__") and not callable(v)
                            and type(v).__name__ != "module"})
    return out, mods


def learn_begin(roots):
    if S.learn_n >= 3:
        return None
    return _scan(roots)


def learn_end(before, roots) -> None:
    if before is None:
        return
    import torch

    after = _scan(roots)
    found = []
    for i, (o, b) in before[0].items():
        a = after[0].get(i)
        if a is None:
            continue
        for k in set(b) | set(a[1]):
            vb, va = b.get(k, _MISSING), a[1].get(k, _MISSING)
            if vb is va:
                continue
            if type(va) is int or type(va) is float:
                continue  # counters / cursors keep advancing (rings shared by both lanes)
            found.append((o, k, "obj"))
    for name, (mod, b) in before[1].items():
        a = after[1].get(name)
        if a is None:
            continue
        for k in set(b) | set(a[1]):
            vb, va = b.get(k, _MISSING), a[1].get(k, _MISSING)
            if vb is va or type(va) in (int, float):
                continue
            found.append((mod, k, "mod"))
    have = {(id(o), k) for o, k in S.learned}
    new = [(o, k) for o, k, _ in found if (id(o), k) not in have]
    S.learned.extend(new)
    S.learn_n += 1
    _log(f"learned {len(new)} prefill-transient attrs (total {len(S.learned)}): "
         + ", ".join(f"{type(o).__name__ if not hasattr(o, '__file__') else o.__name__}.{k}" for o, k in new[:80]))


def save_transient():
    out = []
    for o, k in S.learned:
        out.append((o, k, o.__dict__.get(k, _MISSING)))
    return out


def restore_transient(saved) -> None:
    n = 0
    for o, k, v in saved:
        d = o.__dict__
        cur = d.get(k, _MISSING)
        if cur is v:
            continue
        n += 1
        if v is _MISSING:
            d.pop(k, None)
        else:
            d[k] = v
    S.stats["restored_attrs"] += n


_NO_NESTED = os.environ.get("SGLANG_S9D_NO_NESTED", "0") == "1"  # debug / safe mode: no lane-A work inside a B launch


def checkpoint() -> None:
    S.stats["ckpt_calls"] += 1
    fn = S.ckpt_fn
    if fn is None or _NO_NESTED:
        return
    ok = S.ckpt_ok
    S.ckpt_ok = False  # no nesting inside the nested decode work
    try:
        if fn():
            S.stats["ckpt_served"] += 1
    finally:
        S.ckpt_ok = ok


# ----------------------------------------------------------------------------- lane instrumentation
class LaneInstr:
    """CUDA events around every batch of each lane -> <dir>/lanes-<pid>.jsonl rows
    [lane, kind, bs, ext, start_us, end_us, host_launch_us, t_wall, nested] (start/end relative to one reference event)."""

    def __init__(self, out_dir: Optional[str]):
        self.out = out_dir
        self.pending = []
        self.rows = []
        self.ref = None
        self.free = []
        self.last_dump = 0.0
        self.path = None
        self.extra = []

    def _ev(self):
        import torch

        return self.free.pop() if self.free else torch.cuda.Event(enable_timing=True)

    def begin(self, stream):
        if self.out is None:
            return None
        import torch

        if self.ref is None:
            self.ref = torch.cuda.Event(enable_timing=True)
            raw_record(self.ref, stream)
        e = self._ev()
        raw_record(e, stream)
        return [e, time.perf_counter()]

    def end(self, tok, stream, lane_name, batch, nested=0):
        if tok is None:
            return
        e = self._ev()
        raw_record(e, stream)
        try:
            fm = batch.forward_mode
            kind = "d" if fm.is_decode() else ("e" if fm.is_extend() else "o")
            ext = int(batch.extend_num_tokens or 0) if kind == "e" else 0
            bs = batch.batch_size()
        except Exception:
            kind, ext, bs = "o?", 0, -1
        self.pending.append([tok[0], e, [lane_name, kind, bs, ext], round((time.perf_counter() - tok[1]) * 1e6),
                             round(time.time(), 4), nested])

    def note(self, rec):
        if self.out is not None:
            self.extra.append(rec)

    def harvest(self):
        if self.out is None:
            return
        p = self.pending
        keep = []
        for it in p:
            a, b, info, host, tw, nested = it
            if b.query():
                s = self.ref.elapsed_time(a) * 1e3
                en = self.ref.elapsed_time(b) * 1e3
                self.rows.append(info + [round(s, 1), round(en, 1), host, tw, nested])
                self.free.extend((a, b))
            else:
                keep.append(it)
        self.pending = keep
        now = time.time()
        if now - self.last_dump > 0.5:
            self.dump(now)

    def dump(self, now=None):
        self.last_dump = now or time.time()
        if not self.rows and not self.extra:
            return
        if self.path is None:
            os.makedirs(self.out, exist_ok=True)
            self.path = os.path.join(self.out, f"lanes-{os.getpid()}.jsonl")
        try:
            with open(self.path, "a") as f:
                for r in self.rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
                for r in self.extra:
                    f.write(json.dumps({"x": r}, separators=(",", ":")) + "\n")
            self.rows, self.extra = [], []
        except OSError:
            pass
