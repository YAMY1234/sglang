"""Stage FusedMoE weight loads in pinned host mirrors and copy each param to the GPU once (SGLANG_Q38_LOAD_SLAB=1).

While active, a CPU->CUDA ``copy_`` whose destination is a view of a large FusedMoE parameter is written
into a pinned host mirror of that parameter instead; a mirror whose every element was written goes to the
GPU in one copy, the rest copy their written regions at ``close()``. Mirrors are pooled by shape and freed
at ``close()``.

TOOLS21 (12-17) additions. Each is off unless its env key is set, and none changes a value: they change only how
the same bytes reach their destination (tools21/README.md §3).
- SGLANG_Q38_LOAD_SMALL=1: every FusedMoE parameter below 1 MiB that owns its whole GPU storage (per-expert
  input_scale / weight_scale_2, ...) lives in a host copy during the load: param.data is swapped to a CPU tensor
  (one D2H copy), so the ~37K per-expert scalar writes per rank (FusedMoE weight loader: `.to(param.data.device)` and
  `param_data[expert_id] = ...`, 30-40 % of the main thread's load samples in tools19 bp1) become host stores instead
  of synchronous tiny H2D copies. close() copies each back into its original GPU tensor (one H2D copy) and restores
  param.data, so every other reference to that tensor stays valid.
- SGLANG_Q38_LOAD_MT=<n>: host-source copies of >= 8 MiB (slab staging, PLE rows into the pinned table) run with n
  intra-op threads; load_model sets torch threads to 1 for the whole load.
- SGLANG_Q38_LOADPROF=1: an all-thread stack sampler (10 ms) between SlabLoader() and close(); close() logs the top
  sites of the main thread and of the shard-reader threads (Q38_LOADPROF lines).
- SGLANG_Q38_LOAD_SUM=1: close() logs an exact integer checksum of every model parameter and buffer per rank
  (Q38_LOAD_SUM line); equal sums across arms mean a bitwise-identical loaded state.
Every close() logs one Q38_LOAD_T line (load_weights wall up to close, flush and checksum seconds).

TOOLS22 (12-17) additions, for the /raid load snapshot (q38_load_snap.py):
- flush(): writes every open mirror and moves SMALL params back to their GPU tensors while interception stays on, so
  the snapshot sees the loop's final values; close() after a flush has nothing left to write. _ACTIVE is the open
  SlabLoader (None after close).
- SGLANG_Q38_LOAD_SUM=1 also writes one row per tensor (parameters, buffers, and tensors held in module attributes)
  to <arm dir>/loadsum-r<rank>-<n>.tsv (arm dir = dirname of SGLANG_TORCH_PROFILER_DIR, n = 0 target, 1 draft) and
  logs Q38_LOAD_SUMF; attribute tensors are informational and stay out of the Q38_LOAD_SUM `all` value.
"""

import collections
import contextlib
import logging
import os
import sys
import threading
import time

import torch

logger = logging.getLogger(__name__)

_MIN_BYTES = 1 << 20
_ACTIVE = None
_N_CLOSED = [0]
_MT_MIN_BYTES = 8 << 20


def _env_on(key):
    return os.environ.get(key, "0") not in ("", "0")


def _rank():
    try:
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return -1


@contextlib.contextmanager
def _threads(n):
    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


class _Sampler:
    """All-thread stack sampler: per thread role (main / reader / other), counts of the innermost frame in a file of
    interest (weight loading, MoE, slab, PLE), else the innermost frame."""

    KEYS = ("slab_loader", "weight_utils", "layer.py", "modelopt", "qwen4_exp", "ple_", "loader.py", "safetensors",
            "threading.py", "concurrent")

    def __init__(self, period=0.01):
        self.period = period
        self.counts = collections.defaultdict(collections.Counter)
        self.n = 0
        self.stop_ev = threading.Event()
        self.main_id = threading.main_thread().ident
        self.th = threading.Thread(target=self._run, name="q38-loadprof", daemon=True)
        self.th.start()

    def _role(self, tid, names):
        if tid == self.main_id:
            return "main"
        nm = names.get(tid, "")
        return "reader" if nm.startswith("ThreadPoolExecutor") else "other"

    def _run(self):
        me = threading.get_ident()
        while not self.stop_ev.wait(self.period):
            names = {t.ident: t.name for t in threading.enumerate()}
            for tid, fr in sys._current_frames().items():
                if tid == me:
                    continue
                role = self._role(tid, names)
                site, f = None, fr
                leaf = "%s:%d:%s" % (os.path.basename(fr.f_code.co_filename), fr.f_lineno, fr.f_code.co_name)
                while f is not None:
                    fn = os.path.basename(f.f_code.co_filename)
                    if any(k in fn for k in self.KEYS):
                        site = "%s:%d:%s" % (fn, f.f_lineno, f.f_code.co_name)
                        break
                    f = f.f_back
                self.counts[role][site or leaf] += 1
            self.n += 1

    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=2)
        rk = _rank()
        for role in ("main", "reader", "other"):
            c = self.counts.get(role)
            if not c:
                continue
            tot = sum(c.values())
            top = " | ".join("%s %d" % (k, v) for k, v in c.most_common(12 if role == "main" else 8))
            logger.info("Q38_LOADPROF rank=%d role=%s samples=%d ticks=%d top: %s", rk, role, tot, self.n, top)


def _isum(t):
    """Exact, order-independent integer checksum of t's bytes (position-weighted), computed on the GPU in chunks."""
    dev = t.device if t.is_cuda else torch.device("cuda", torch.cuda.current_device())
    b = t.detach()
    if not b.is_contiguous():
        b = b.contiguous()
    b = b.reshape(-1).view(torch.uint8)
    acc, ch = 0, 1 << 26
    for i in range(0, b.numel(), ch):
        c = b[i:i + ch].to(dev, non_blocking=False).to(torch.int64)
        w = torch.arange(i, i + c.numel(), device=dev, dtype=torch.int64) % 65521 + 1
        acc = (acc * 1000003 + int((c * w).sum().item())) % (1 << 61)
    return acc


def _rows(model, attrs=False):
    """[(kind, name, tensor)]: parameters and buffers in module order; with attrs, then tensors in module attributes"""
    out = [("p", n, t.data) for n, t in model.named_parameters(remove_duplicate=False)]
    out += [("b", n, t) for n, t in model.named_buffers()]
    if attrs:
        for mn, m in model.named_modules():
            for k, v in list(vars(m).items()):
                if isinstance(v, torch.nn.Parameter):
                    continue
                vs = [("", v)] if isinstance(v, torch.Tensor) else (
                    [("[%d]" % i, x) for i, x in enumerate(v) if isinstance(x, torch.Tensor)]
                    if isinstance(v, (list, tuple)) else [])
                for suf, t in vs:
                    out.append(("a", "%s%s%s" % (mn + "." if mn else "", k, suf), t))
    return out


def load_checksum(model, detail=None):
    """(all, n, bytes, failed): checksum over every CPU / CUDA parameter and buffer, in module order. With a detail
    list, appends (kind, name, dtype, shape, sum or None) per tensor, attribute tensors included (not in `all`)."""
    acc, n, nb, bad = 0, 0, 0, 0
    for kind, name, t in _rows(model, attrs=detail is not None):
        if t is None or t.numel() == 0 or t.device.type not in ("cpu", "cuda"):
            continue
        try:
            s = _isum(t)
        except (RuntimeError, TypeError):
            s = None
        if detail is not None:
            detail.append((kind, name, str(t.dtype), tuple(t.shape), s))
        if kind == "a":
            continue
        if s is None:
            bad += 1
            continue
        acc = (acc * 1000003 + s) % (1 << 61)
        n += 1
        nb += t.numel() * t.element_size()
    return acc, n, nb, bad


def _write_sumf(detail, rk, seq):
    prof = os.environ.get("SGLANG_TORCH_PROFILER_DIR", "")
    if not prof:
        return None
    path = os.path.join(os.path.dirname(os.path.normpath(prof)), "loadsum-r%d-%d.tsv" % (rk, seq))
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        for kind, name, dt, shape, sm in detail:
            f.write("%s\t%s\t%s\t%s\t%s\n" % (kind, name, dt, "x".join(map(str, shape)),
                                                "ERR" if sm is None else "%016x" % sm))
    os.replace(tmp, path)
    return path


class SlabLoader:
    def __init__(self, model, small=None, mt=None, prof=None, csum=None):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        self.t0 = time.perf_counter()
        self.model = model
        self.small_on = _env_on("SGLANG_Q38_LOAD_SMALL") if small is None else small
        self.mt = int(os.environ.get("SGLANG_Q38_LOAD_MT", "0") or 0) if mt is None else mt
        self.csum = _env_on("SGLANG_Q38_LOAD_SUM") if csum is None else csum
        self.sampler = _Sampler() if (_env_on("SGLANG_Q38_LOADPROF") if prof is None else prof) else None
        self.params = {}
        small_cand = []
        for mod in model.modules():
            if not isinstance(mod, FusedMoE):
                continue
            for p in mod.parameters(recurse=False):
                d = p.data
                if d.is_cuda and d.is_contiguous() and d.numel() * d.element_size() >= _MIN_BYTES:
                    self.params[d.untyped_storage().data_ptr()] = d
                elif d.is_cuda and d.numel() * d.element_size() < _MIN_BYTES:
                    small_cand.append(p)
        # TOOLS21 SMALL: only parameters that own their whole storage, and no storage shared by two parameters
        self.small = []
        self.small_skipped = 0
        if self.small_on:
            by_st = collections.Counter(p.data.untyped_storage().data_ptr() for p in small_cand)
            for p in small_cand:
                d = p.data
                st = d.untyped_storage()
                if (by_st[st.data_ptr()] != 1 or d.storage_offset() != 0 or not d.is_contiguous()
                        or d.numel() * d.element_size() != st.nbytes()):
                    self.small_skipped += 1
                    continue
                self.small.append((p, d))
                p.data = d.to("cpu")
        self.n_mt = 0
        self.open = {}  # storage ptr -> [mirror, written elements, [(dst view, mirror view)]]
        self.pool = {}
        self.pinned = self.peak = 0
        self.n_slab = self.n_partial = 0
        self.n_small_done = self.n_small_bytes = 0
        self.orig = torch.Tensor.copy_
        slab = self

        def copy_(dst, src, non_blocking=False):
            if src.device.type == "cpu" and dst.device.type == "cuda" and src.dtype == dst.dtype and src.shape == dst.shape:
                p = slab.params.get(dst.untyped_storage().data_ptr())
                if p is not None:
                    slab._stage(p, dst, src)
                    return dst
            if slab.mt > 1 and src.device.type == "cpu" and dst.device.type == "cpu" and \
                    src.numel() * src.element_size() >= _MT_MIN_BYTES:
                slab.n_mt += 1
                with _threads(slab.mt):
                    return slab.orig(dst, src, non_blocking)
            return slab.orig(dst, src, non_blocking)

        torch.Tensor.copy_ = copy_
        global _ACTIVE
        _ACTIVE = self

    def flush(self):
        """TOOLS22: write every open mirror's staged regions and move SMALL params back to their GPU tensors; copy_
        interception stays on. Returns the number of partial mirrors written."""
        n = 0
        for ptr in list(self.open):
            p = self.params[ptr]
            for dst, hv in self.open[ptr][2]:
                self.orig(dst, hv)
            self.n_partial += 1
            self._retire(ptr, p)
            n += 1
        for p, d in self.small:  # TOOLS21 SMALL: one H2D copy per parameter into its original GPU tensor
            h = p.data
            self.n_small_bytes += h.numel() * h.element_size()
            self.orig(d, h)
            p.data = d
        self.n_small_done += len(self.small)
        self.small = []
        return n

    def _mirror(self, p):
        key = (tuple(p.shape), p.dtype)
        free = self.pool.get(key)
        if free:
            return free.pop()
        m = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)
        self.pinned += m.numel() * m.element_size()
        self.peak = max(self.peak, self.pinned)
        return m

    def _stage(self, p, dst, src):
        ptr = dst.untyped_storage().data_ptr()
        ent = self.open.get(ptr)
        if ent is None:
            ent = self.open[ptr] = [self._mirror(p), 0, []]
        m = ent[0]
        hv = torch.as_strided(m, dst.size(), dst.stride(), dst.storage_offset() - p.storage_offset())
        if self.mt > 1 and src.numel() * src.element_size() >= _MT_MIN_BYTES:
            self.n_mt += 1
            with _threads(self.mt):
                self.orig(hv, src)
        else:
            self.orig(hv, src)
        ent[1] += dst.numel()
        ent[2].append((dst, hv))
        if ent[1] >= p.numel():
            self.orig(p, m)
            self.n_slab += 1
            self._retire(ptr, p)

    def _retire(self, ptr, p):
        m = self.open.pop(ptr)[0]
        self.pool.setdefault((tuple(p.shape), p.dtype), []).append(m)

    def close(self):
        t_close = time.perf_counter()
        torch.Tensor.copy_ = self.orig
        global _ACTIVE
        _ACTIVE = None
        self.flush()
        nsb = self.n_small_bytes
        torch.cuda.synchronize()
        t_flush = time.perf_counter()
        self.pool.clear()
        empty = getattr(torch._C, "_host_emptyCache", None)
        if empty is not None:
            empty()
        logger.info(
            "Slab loader: %d params in one copy, %d partial, peak pinned %.2f GB (freed%s)",
            self.n_slab, self.n_partial, self.peak / 1e9, "" if empty else ", host cache not emptied",
        )
        rk = _rank()
        if self.small_on:
            logger.info("Q38_LOAD_SMALL rank=%d staged %d params (%.1f KB) on host, skipped %d (shared/partial storage)",
                        rk, self.n_small_done, nsb / 1e3, self.small_skipped)
        if self.sampler is not None:
            self.sampler.stop()
        t_sum = 0.0
        if self.csum:
            s0 = time.perf_counter()
            detail = []
            acc, n, nb, bad = load_checksum(self.model, detail)
            t_sum = time.perf_counter() - s0
            logger.info("Q38_LOAD_SUM rank=%d all=%016x tensors=%d bytes=%d failed=%d (%.2f s)", rk, acc, n, nb, bad, t_sum)
            try:
                path = _write_sumf(detail, rk, _N_CLOSED[0])
                attrs = [d for d in detail if d[0] == "a"]
                logger.info("Q38_LOAD_SUMF rank=%d seq=%d rows=%d attr_rows=%d attr_failed=%d file=%s", rk, _N_CLOSED[0],
                            len(detail), len(attrs), sum(d[4] is None for d in attrs), path)
            except OSError as e:
                logger.warning("Q38_LOAD_SUMF rank=%d not written: %s", rk, e)
        _N_CLOSED[0] += 1
        logger.info("Q38_LOAD_T rank=%d load_weights_s=%.2f flush_s=%.3f sum_s=%.2f small=%d mt=%d mt_copies=%d",
                    rk, t_close - self.t0, t_flush - t_close, t_sum, int(self.small_on), self.mt, self.n_mt)


def q38_preflight():
    """ovlpre hook (GPU 0, no model): the SMALL / MT / slab paths give bitwise the same parameters as direct writes,
    on the same write sequences the FusedMoE weight loader uses; shared storages are left on the GPU."""
    if not torch.cuda.is_available():
        return
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    def build():
        root = torch.nn.Module()
        m = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(m)
        z = dict(device="cuda")
        m.register_parameter("w13_weight", torch.nn.Parameter(torch.zeros(4, 512, 1024, dtype=torch.uint8, **z), False))
        m.register_parameter("w13_input_scale", torch.nn.Parameter(torch.ones(4, dtype=torch.float32, **z), False))
        m.register_parameter("w13_weight_scale_2", torch.nn.Parameter(torch.ones(4, 2, dtype=torch.float32, **z), False))
        m.register_parameter("w2_weight_scale", torch.nn.Parameter(torch.zeros(4, 64, 32, dtype=torch.float8_e4m3fn, **z), False))
        m.register_parameter("w2_input_scale", torch.nn.Parameter(torch.ones(4, dtype=torch.float32, **z), False))
        m.register_parameter("alias_a", torch.nn.Parameter(torch.ones(4, dtype=torch.float32, **z), False))
        m.register_parameter("alias_b", torch.nn.Parameter(m.alias_a.data, False))
        root.moe = m
        root.host = torch.zeros(5 << 20, dtype=torch.int32).pin_memory()
        return root

    g = torch.Generator().manual_seed(7)
    src_big = torch.randint(0, 255, (4, 512, 1024), generator=g, dtype=torch.uint8)
    src_bs = torch.randn(4, 64, 32, generator=g).to(torch.float8_e4m3fn)
    scal = torch.randn(4, 3, generator=g).abs()
    src_host = torch.randint(-2 ** 31, 2 ** 31 - 1, (5 << 20,), generator=g, dtype=torch.int32)

    def write(root):
        m = root.moe
        for e in range(4):
            x = scal[e, 0].clone().to(m.w13_input_scale.data.device)  # FusedMoE input_scale path (.to, then setitem)
            m.w13_input_scale.data[e] = x
            m.w13_weight_scale_2.data[e][0] = scal[e, 1].clone()  # per-tensor scale, w1 / w3
            m.w13_weight_scale_2.data[e][1] = scal[e, 2].clone()
            m.w2_input_scale.data[e] = scal[e, 2].clone()
            m.alias_b.data[e] = scal[e, 0].clone()
            m.w2_weight_scale.data[e].narrow(0, 0, 64).copy_(src_bs[e])  # block scale (small param, copy_)
            m.w13_weight.data[e].narrow(0, 0, 512).copy_(src_big[e])  # slab path (>= 1 MiB param)
        root.host.copy_(src_host)  # PLE-like host->host copy (MT path)

    ref = build()
    write(ref)
    torch.cuda.synchronize()
    got = build()
    ptrs = {n: p.data_ptr() for n, p in got.named_parameters(remove_duplicate=False)}
    s = SlabLoader(got, small=True, mt=8, prof=True, csum=True)
    assert len(s.small) == 4 and s.small_skipped == 2, (len(s.small), s.small_skipped)
    write(got)
    assert _ACTIVE is s
    s.flush()  # TOOLS22: after flush (interception still on) every parameter already holds its final bytes
    torch.cuda.synchronize()
    for (n, a), (_, b) in zip(ref.named_parameters(remove_duplicate=False), got.named_parameters(remove_duplicate=False)):
        assert b.data.is_cuda and torch.equal(a.data.view(torch.uint8), b.data.view(torch.uint8)), n
    s.close()
    assert _ACTIVE is None
    for (n, a), (_, b) in zip(ref.named_parameters(remove_duplicate=False), got.named_parameters(remove_duplicate=False)):
        assert b.data.is_cuda and b.data_ptr() == ptrs[n], n
        assert torch.equal(a.data.view(torch.uint8), b.data.view(torch.uint8)), n
    assert torch.equal(ref.host, got.host)
    assert s.n_mt >= 1 and s.n_slab == 1, (s.n_mt, s.n_slab)
    assert load_checksum(ref) == load_checksum(got)
    logger.info("Q38_LOAD preflight ok: small 4 staged / 2 shared skipped, slab 1, mt %d, bitwise equal", s.n_mt)
