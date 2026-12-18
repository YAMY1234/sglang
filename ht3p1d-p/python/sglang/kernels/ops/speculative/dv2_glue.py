"""dv2 D3e (SGLANG_DV2_GLUE=1): the v2 corrector's window glue as single kernels (dv2_glue.cu), for CorrectorContext.

Replaces three torch chains with one launch each, on the same streams and with the same values (bitwise class):
  gather       : CorrectorContext.gather (positions, floors, ring locs, row gather, masked fill: 13 kernels, ~24 us on the c1 critical
                 path in the draft graph, TP-0 trace) -> cwin_gather;
  verify_locs  : CorrectorContext.verify_locs (keep mask, ring locs, where: 11 kernels on the main stream before the window append)
                 -> cwin_vlocs;
  write_blocks : project_context's torch.stack + the index_put of CorrectorContext.write -> the per-block cross_kv GEMMs (unchanged)
                 + cwin_store (row 0, the ring's dummy row that the torch write sends dropped positions to, is not written; no read
                 ever gathers it).
Declines (DV2GlueDecline, at construction, from config / shapes / toolchain only) unless the ring is the corrector window ring (dcp 1,
rows_per_req == window) and the window buffer is a contiguous BF16 [1 + rows * window, layers, 2 * width] tensor. The paths give the same
bytes, so ranks need no vote. The kernel source is built once per source md5 with nvcc into SGLANG_DV2_D1B_CACHE (as d1b / d2) and
loaded with ctypes; every launch is CUDA-graph capturable (it allocates its outputs on the current stream's pool). Lane dv2, 11-23;
VR200 internal.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import torch

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dv2_glue.cu")


class DV2GlueDecline(RuntimeError):
    """The window ring / buffer does not match the glue kernels (or the device / toolchain cannot build them)."""


_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available():
        raise DV2GlueDecline("glue needs CUDA")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")  # the arch-specific target, as d1b / d2 (sm_107a on VR200)
    src = open(_SRC, "rb").read()
    tag = hashlib.md5(src).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libdv2glue_{tag}_sm{arch}.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", f"arch=compute_{arch},code=sm_{arch}", "-o", tmp,
               _SRC]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise DV2GlueDecline("glue build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    vp, ci, cll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    lib.cwin_gather.argtypes = [vp, ci, vp, vp, ci, vp, ci, cll, ci, ci, vp, vp, vp]
    lib.cwin_vlocs.argtypes = [vp, ci, vp, ci, vp, ci, ci, ci, ci, ci, vp, vp]
    lib.cwin_store.argtypes = [vp, ci, ci, vp, ci, vp, vp, vp, vp, cll, vp]
    for f in (lib.cwin_gather, lib.cwin_vlocs, lib.cwin_store, lib.dv2_glue_version):
        f.restype = ci
    lib.dv2_glue_mut.restype = ci
    if int(lib.dv2_glue_version()) != 1 or int(lib.dv2_glue_mut()) != 0:
        raise DV2GlueDecline("glue build is not the plain version 1 build")
    _LIB = lib
    return lib


def _idx(t: torch.Tensor) -> int:
    if t.dtype == torch.int64:
        return 1
    if t.dtype == torch.int32:
        return 0
    raise RuntimeError(f"dv2 glue: index dtype {t.dtype}")


def _stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class CorrectorGlue:
    """Launches for one CorrectorContext (its ring and window buffer are fixed at construction)."""

    def __init__(self, *, kv: torch.Tensor, ring, window: int):
        bad = []
        if getattr(ring, "dcp_size", None) != 1:
            bad.append(f"dcp={getattr(ring, 'dcp_size', None)}")
        if getattr(ring, "rows_per_req", None) != window or getattr(ring, "span", None) != window:
            bad.append(f"ring rows {getattr(ring, 'rows_per_req', None)} span {getattr(ring, 'span', None)} != window {window}")
        if kv.dtype != torch.bfloat16 or kv.dim() != 3 or not kv.is_contiguous() or kv.device.type != "cuda":
            bad.append(f"window buffer {kv.dtype} {tuple(kv.shape)} contiguous={kv.is_contiguous()} {kv.device}")
        elif (kv.shape[1] * kv.shape[2] * 2) % 16 or (kv.shape[2] * 2) % 16 or kv.shape[1] > 4:
            bad.append(f"window row {tuple(kv.shape[1:])}")
        if ring.min_pos.dtype != torch.int32 or not ring.min_pos.is_contiguous():
            bad.append(f"min_pos {ring.min_pos.dtype}")
        if bad:
            raise DV2GlueDecline("; ".join(bad))
        self.lib = _lib()
        self.kv, self.ring, self.window = kv, ring, int(window)
        self.nblk, self.width2 = int(kv.shape[1]), int(kv.shape[2])
        self.row_bytes = self.nblk * self.width2 * 2
        self.gathers = self.vlocs = self.stores = 0  # host counts: captures + eager calls

    def gather(self, req_pool_indices: torch.Tensor, positions: torch.Tensor, pos_stride: int, bs: int):
        """ctx [bs, W, layers, 2 * width] BF16 and valid [bs, W] bool; the anchors are positions[b * pos_stride]."""
        W = self.window
        if bs == 0:
            return (torch.empty((0, W, self.nblk, self.width2), dtype=self.kv.dtype, device=self.kv.device),
                    torch.empty((0, W), dtype=torch.bool, device=self.kv.device))  # fmt: skip
        req = req_pool_indices if req_pool_indices.is_contiguous() else req_pool_indices.contiguous()
        if not positions.is_contiguous():
            raise RuntimeError("dv2 glue gather: positions must be contiguous (strided anchors are read in-kernel)")
        ctx = torch.empty((bs, W, self.nblk, self.width2), dtype=self.kv.dtype, device=self.kv.device)
        valid = torch.empty((bs, W), dtype=torch.bool, device=self.kv.device)
        rc = self.lib.cwin_gather(self.kv.data_ptr(), self.row_bytes, self.ring.min_pos.data_ptr(), req.data_ptr(), _idx(req),
                                  positions.data_ptr(), _idx(positions), int(pos_stride), W, int(bs), ctx.data_ptr(), valid.data_ptr(),
                                  _stream())  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"dv2 glue cwin_gather rc={rc}")
        self.gathers += 1
        return ctx, valid

    def verify_locs(self, req_pool_indices: torch.Tensor, positions: torch.Tensor, commit_lens: torch.Tensor) -> torch.Tensor:
        """[bs * L] int64 ring rows of the kept verify positions (0 for the dropped ones); positions is [bs, L]."""
        bs, L = int(positions.shape[0]), int(positions.shape[1])
        req = req_pool_indices.contiguous()
        pos = positions.contiguous()
        commit = commit_lens.contiguous()
        out = torch.empty((bs * L,), dtype=torch.int64, device=pos.device)
        if bs * L == 0:
            return out
        rc = self.lib.cwin_vlocs(req.data_ptr(), _idx(req), pos.data_ptr(), _idx(pos), commit.data_ptr(), _idx(commit), bs, L, self.window,
                                 int(self.ring.span), out.data_ptr(), _stream())  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"dv2 glue cwin_vlocs rc={rc}")
        self.vlocs += 1
        return out

    def store(self, locs: torch.Tensor, srcs) -> None:
        """kv[locs[n], j] = srcs[j][n] for locs[n] != 0; srcs are the per-block [N, 2 * width] BF16 projections."""
        if len(srcs) != self.nblk:
            raise RuntimeError(f"dv2 glue store: {len(srcs)} sources for {self.nblk} blocks")
        locs = locs if (locs.dtype == torch.int64 and locs.is_contiguous()) else locs.to(torch.int64).contiguous()
        n = int(locs.numel())
        if n == 0:
            return
        stride = None
        ptrs = []
        for s in srcs:
            if s.dtype != self.kv.dtype or s.dim() != 2 or s.shape[0] != n or s.shape[1] != self.width2 or s.stride(1) != 1:
                raise RuntimeError(f"dv2 glue store: source {s.dtype} {tuple(s.shape)} stride {s.stride()}")
            if stride is None:
                stride = s.stride(0)
            elif s.stride(0) != stride:
                raise RuntimeError("dv2 glue store: sources with different row strides")
            if s.data_ptr() % 16 or (stride * 2) % 16:
                raise RuntimeError("dv2 glue store: unaligned source")
            ptrs.append(s.data_ptr())
        ptrs += [0] * (4 - len(ptrs))
        rc = self.lib.cwin_store(self.kv.data_ptr(), self.width2 * 2, self.nblk, locs.data_ptr(), n, *ptrs, int(stride * 2), _stream())
        if rc != 0:
            raise RuntimeError(f"dv2 glue cwin_store rc={rc}")
        self.stores += 1
