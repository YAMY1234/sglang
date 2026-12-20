# w24/fmha/skdec/api.py (2026-12-10): host wrapper for MuseSkDecode (stream-K paged verify attention, sm_107).
# One compile per (kv stride pattern, config); batch size, page count and page-table width are runtime values, so
# a single compiled kernel serves every CUDA-graph batch size. Workspace + counters are owned by the runner and
# must not be shared by concurrently running launches (same rule as trtllm-gen's multi-CTA counters).
import os
import torch
import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass.cute.runtime import from_dlpack, make_fake_tensor, make_fake_stream

from .skdec import MuseSkDecode
from .skdec2 import MuseSkDecode2

FP8 = torch.float8_e4m3fn
# TVM-FFI calling convention: torch tensors are passed straight in, the launch goes on torch's current stream
# (CUDA-graph capturable), no per-call dlpack conversion.
COMPILE_OPTIONS = os.environ.get("SKDEC_COMPILE_OPTIONS", "--enable-tvm-ffi --opt-level 3")


class SkDecodeRunner:
    def __init__(self, device, num_ctas=None, num_kv_heads=4, max_batch=512, version=None, **kw):
        props = torch.cuda.get_device_properties(device)
        self.G = int(num_ctas or props.multi_processor_count)
        self.HKV = num_kv_heads
        self.max_batch = max_batch
        self.version = int(version or os.environ.get("SKDEC_VERSION", "2"))
        self.kw = dict(kw)
        if "regs" in self.kw:
            self.kw["regs"] = tuple(self.kw["regs"])
        self.ws_o = torch.empty((4 * self.G, 64, 64), dtype=torch.float32, device=device)
        self.ws_ml = torch.empty((4 * self.G, 2, 64), dtype=torch.float32, device=device)
        self.cnt = torch.zeros((max_batch * num_kv_heads,), dtype=torch.int32, device=device)
        self._compiled = {}
        self.kernel_obj = None

    def _compile(self, kv_strides):
        key = kv_strides
        if key in self._compiled:
            return self._compiled[key]
        cls = MuseSkDecode2 if self.version == 2 else MuseSkDecode
        obj = cls(self.G, num_kv_heads=self.HKV, max_batch=self.max_batch, **self.kw)
        bsym = cute.sym_int()
        psym = cute.sym_int()
        wsym = cute.sym_int()
        bts = cute.sym_int()
        f8 = cutlass.Float8E4M3FN
        q = make_fake_tensor(f8, (bsym, 8, 8 * self.HKV, 64), stride=(8 * 8 * self.HKV * 64, 8 * self.HKV * 64, 64, 1), assumed_align=16)
        o = make_fake_tensor(cutlass.BFloat16, (bsym, 8, 8 * self.HKV, 64), stride=(8 * 8 * self.HKV * 64, 8 * self.HKV * 64, 64, 1), assumed_align=16)
        k = make_fake_tensor(f8, (psym, self.HKV, 128, 64), stride=kv_strides, assumed_align=16)
        v = make_fake_tensor(f8, (psym, self.HKV, 128, 64), stride=kv_strides, assumed_align=16)
        bt = make_fake_tensor(cutlass.Int32, (bsym, wsym), stride=(bts, 1), assumed_align=4)
        sl = make_fake_tensor(cutlass.Int32, (bsym,), stride=(1,), assumed_align=4)
        G = self.G
        wo = make_fake_tensor(cutlass.Float32, (4 * G, 64, 64), stride=(4096, 64, 1), assumed_align=16)
        wml = make_fake_tensor(cutlass.Float32, (4 * G, 2, 64), stride=(128, 64, 1), assumed_align=16)
        cnt = make_fake_tensor(cutlass.Int32, (self.max_batch * self.HKV,), stride=(1,), assumed_align=16)
        comp = cute.compile(obj, q, k, v, bt, sl, o, wo, wml, cnt,
                            cutlass.Float32(1.0), cutlass.Float32(1.0), make_fake_stream(use_tvm_ffi_env_stream=True),
                            options=COMPILE_OPTIONS)
        self._compiled[key] = comp
        self.kernel_obj = obj
        return comp

    def run(self, q, k_cache, v_cache, block_table, seq_lens, out, scale_s, scale_o=1.0):
        """q [B*8, 32, 64] fp8; k/v_cache [P, HKV, 128, 64] fp8 views (HND or NHD-permuted); block_table [B, W]
        int32; seq_lens [B] int32 (incl. the 8 verify tokens); out [B*8, 32, 64] bf16. Returns out."""
        B = seq_lens.shape[0]
        assert B <= self.max_batch and q.shape[0] == B * 8 and k_cache.stride(-1) == 1
        assert k_cache.stride() == v_cache.stride()
        # pair=1 reads a head pair's 128 B token rows: NHD pool only (head stride 64, token stride 256)
        assert not self.kw.get("pair") or (k_cache.stride(1) == 64 and k_cache.stride(2) == 64 * k_cache.shape[1])
        comp = self._compile(tuple(int(x) for x in k_cache.stride()))
        q4 = q.view(B, 8, 8 * self.HKV, 64)
        o4 = out.view(B, 8, 8 * self.HKV, 64)
        comp(q4, k_cache, v_cache, block_table, seq_lens, o4, self.ws_o, self.ws_ml, self.cnt,
             float(scale_s), float(scale_o))
        return out
