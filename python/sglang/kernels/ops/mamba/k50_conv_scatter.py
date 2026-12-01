# SPDX-License-Identifier: Apache-2.0
"""K50 (q38fn-solis): post-verify conv-window scatter (``fused_conv_window_scatter_with_mask``) as a vectorized CuTe DSL
copy for the deduplicated sliding-window layout.

The source row of (layer, request) is one dense [D, T + 2] bf16 buffer (step t's window = columns t .. t + 2); the
destination conv state is a dense [D, 3] row. A thread owns 8 channels: W = T + 2 16-byte loads read their whole
window rows (8 x W elements, contiguous), the accepted step's 3 columns are picked with byte permutes, and three 16-byte
stores write the 8 x 3 destination elements. The accepted step is uniform per CTA (one request per blockIdx.y), so the
column pick is a uniform branch over the T static cases. Same bits as the Triton kernel (a copy).

``k50_conv_window_scatter`` returns False (the caller runs the Triton kernel) for any layout it does not cover."""

from __future__ import annotations

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

try:
    from sglang.kernels.ops.attention.linear.gdn_ucache_rubin import _umma_helpers_rubin as U
    from sglang.kernels.ops.attention.linear.gdn_ucache_rubin.device_target import gdn_compile_options
except ImportError:  # pragma: no cover
    U = None

THREADS = 128
KM1 = 3


class K50ConvWindowScatter:
    def __init__(self, W: int):
        self.W = int(W)          # window-row columns = T + 2
        self.T = self.W - KM1 + 1

    @cute.jit
    def __call__(
        self,
        dst_idx: cute.Tensor,
        step_idx: cute.Tensor,
        src_idx: cute.Tensor,
        src: Int64,
        dst: Int64,
        n_layers: Int32,
        n_groups: Int32,
        s_layer: Int64,
        s_req: Int64,
        d_layer: Int64,
        d_req: Int64,
        src_rows: Int32,
        dst_rows: Int32,
        stream,
    ):
        self.kernel(dst_idx, step_idx, src_idx, src, dst, n_groups, s_layer, s_req, d_layer, d_req, src_rows,
                    dst_rows).launch(
            grid=((n_groups + THREADS - 1) // THREADS, dst_idx.shape[0], n_layers),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, dst_idx, step_idx, src_idx, src, dst, n_groups, s_layer, s_req, d_layer, d_req, src_rows,
               dst_rows):
        W = self.W
        tid, _, _ = cute.arch.thread_idx()
        bx, req, layer = cute.arch.block_idx()
        g = bx * THREADS + tid
        step = Int32(step_idx[req])
        di = Int32(dst_idx[req])
        si = Int32(src_idx[req])
        act = (Int32(g < n_groups) * Int32(step >= 0) * Int32(step < self.T) * Int32(di >= 0)
               * Int32(di < dst_rows) * Int32(si >= 0) * Int32(si < src_rows))
        sb = src + Int64(layer) * s_layer + Int64(si) * s_req + Int64(g) * (8 * W * 2)
        db = dst + Int64(layer) * d_layer + Int64(di) * d_req + Int64(g) * (8 * KM1 * 2)
        words = []
        for i in cutlass.range_constexpr(W):
            words.extend(U.ldg_v4_if(act, sb + Int64(16 * i)))

        for s in cutlass.range_constexpr(self.T):
            if step == s:
                self._store_step(words, s, act, db)

    def _store_step(self, words, s, act, db):
        """Accepted step s (static): the 8 channels' columns s .. s + 2 as 12 words, three 16-byte stores."""
        W = self.W
        ow = []
        for m in range(0, 8 * KM1, 2):
            e_lo = (m // KM1) * W + s + m % KM1
            e_hi = ((m + 1) // KM1) * W + s + (m + 1) % KM1
            sel = (0x10 if e_lo % 2 == 0 else 0x32) | ((0x54 if e_hi % 2 == 0 else 0x76) << 8)
            ow.append(U.prmt(words[e_lo // 2], words[e_hi // 2], sel))
        for i in range(KM1):
            U.stg_v4_if(act, db + Int64(16 * i), ow[4 * i], ow[4 * i + 1], ow[4 * i + 2], ow[4 * i + 3])


_KERNELS: dict = {}
_CAPTURE_FALLBACK_LOGGED = False
_ENGAGED_LOGGED = [False]


def _compiled(W: int, device: torch.device):
    key = (W, str(device))
    fn = _KERNELS.get(key)
    if fn is None:
        n = cute.sym_int()

        def ft():
            return cute.runtime.make_fake_tensor(Int32, (n,), stride=(1,), assumed_align=4)

        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = gdn_compile_options(device, cute.EnableTVMFFI(True))
        fn = cute.compile[opts](K50ConvWindowScatter(W), ft(), ft(), ft(), Int64(0), Int64(0), Int32(1), Int32(1),
                                Int64(0), Int64(0), Int64(0), Int64(0), Int32(1), Int32(1), stream)
        _KERNELS[key] = fn
    return fn


def k50_conv_window_scatter(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw=None) -> bool:
    """``fused_conv_window_scatter_with_mask`` for dst [L, cache, D, 3] (dense entries) and the deduplicated window view
    src [L, rows, T, D, 3] (strides (., ., 1, T + 2, 1)), bf16 / fp16, D % 8 == 0, 16-byte aligned rows. Returns False
    (nothing launched) otherwise."""
    if U is None or dst.ndim != 4 or src.ndim != 5 or dst.dtype != src.dtype or dst.element_size() != 2:
        return False
    if not (dst.is_cuda and src.is_cuda and dst.device == src.device):
        return False
    L, rows, T, D, km1 = src.shape
    st = src.stride()
    if km1 != KM1 or tuple(dst.shape[2:]) != (D, KM1) or D % 8 or dst.shape[0] != L:
        return False
    if not (st[2] == 1 and st[3] == T + 2 and st[4] == 1 and dst.stride(3) == 1 and dst.stride(2) == KM1):
        return False
    if (src.data_ptr() % 16 or dst.data_ptr() % 16 or (2 * st[0]) % 16 or (2 * st[1]) % 16
            or (2 * dst.stride(0)) % 16 or (2 * dst.stride(1)) % 16):
        return False
    if dst_indices_raw.ndim != 1 or step_indices_raw.shape != dst_indices_raw.shape:
        return False
    n = step_indices_raw.shape[0]
    if n == 0 or dst.numel() == 0:
        return True
    di = dst_indices_raw.to(torch.int32).contiguous()
    si = step_indices_raw.to(torch.int32).contiguous()
    if src_indices_raw is None:
        sr = torch.arange(n, dtype=torch.int32, device=si.device)
    else:
        if src_indices_raw.shape != step_indices_raw.shape:
            return False
        sr = src_indices_raw.to(torch.int32).contiguous()
    if (T + 2, str(dst.device)) not in _KERNELS and torch.cuda.is_current_stream_capturing():
        # never JIT inside a graph capture: this capture keeps the Triton kernel (an eager call compiles first)
        global _CAPTURE_FALLBACK_LOGGED
        if not _CAPTURE_FALLBACK_LOGGED:
            _CAPTURE_FALLBACK_LOGGED = True
            print("[k50_conv_scatter] first call under CUDA graph capture: Triton scatter kept for this graph", flush=True)
        return False
    fn = _compiled(T + 2, dst.device)
    if not _ENGAGED_LOGGED[0]:
        _ENGAGED_LOGGED[0] = True
        print(f"[k50_conv_scatter] engaged: W {T + 2}, D {D}, layers {L}", flush=True)
    fn(di, si, sr, src.data_ptr(), dst.data_ptr(), L, D // 8, 2 * st[0], 2 * st[1], 2 * dst.stride(0),
       2 * dst.stride(1), rows, dst.shape[1])
    return True
