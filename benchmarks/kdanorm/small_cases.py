"""Served 63be424223 small kernels, T=16384, TP1 / PP8, synthetic operands.

``bytes`` is mandatory logical interface traffic, not measured DRAM traffic.
``layers_stage`` is the exact call count on pacing PP1 (layers 12..23 zero based).
SOL uses the supplied kern-sol.md striped-HBM estimate, 14.4 TB/s. These are
streaming lower bounds; launch/compute/dependency costs are not modeled.
Every factory is isolated: an unavailable dependency yields an error record.
"""

from __future__ import annotations

import os

T, H, LATENT, SHARED = 16384, 7168, 3584, 6144
EPS, BETA, LINEAR_BETA = 1e-5, 4.0, 25.0
HBM_TB_S = 14.4


def _case(name, fn, byte_count, layers_stage, shape, note, **extra):
    return dict(name=name, fn=fn, bytes=int(byte_count), layers_stage=layers_stage,
                sol_ms=byte_count / (HBM_TB_S * 1e9), shape=shape, note=note, **extra)


def make_cases(torch, device):
    """Yield independent cases; import/allocation failures do not end the census.

    Caller must warm each fn before graph capture (JIT and MLA LUT initialization).
    Retain graph-returned tensors or use a graph-private pool as in the runner.
    No runtime context or distributed process group is needed by these low-level
    entry points beyond the normal sglang import/platform initialization.
    """
    os.environ.setdefault("K31PF_MLAGATE2", "2")
    bf16 = torch.bfloat16
    cache = {}

    def rand(key, shape, dtype=bf16):
        if key not in cache:
            cache[key] = torch.randn(shape, dtype=dtype, device=device)
        return cache[key]

    def build_situ():
        from sglang.kernels.ops.activation.kimi_k3_situ_and_mul import situ_and_mul_mxfp8
        x = rand("shared_gate_up", (T, SHARED * 2))
        return _case("shared_situ_mxfp8", lambda: situ_and_mul_mxfp8(x, BETA, LINEAR_BETA),
                     T * SHARED * (4 + 1 + 1 / 32), 12, [T, 2 * SHARED],
                     "Served K31PF_SITUQ=1; BF16 input (explicit gate in kimi_k3.py), "
                     "MXFP8 output+128x4-swizzled E8M0 scales. Corrects kern-sol.md's "
                     "FP32 input assumption: Basis-B excludes shared experts from FP32 fused front.")

    def build_mxfp8():
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize
        x = rand("hidden", (T, H))
        return _case("input_mxfp8_quant", lambda: flashinfer_mxfp8_quantize(
            x, is_sf_swizzled_layout=True, alignment=32),
            T * H * (2 + 1 + 1 / 32), 21, [T, H],
            "Served CuTe DSL quant: 9 KDA QX1 calls +12 shared gate_up calls on PP1; "
            "full-model count 69+92=161. One physical quant per case call.")

    def build_add():
        a, b = rand("hidden", (T, H)), rand("residual", (T, H))
        return _case("residual_add", lambda: a + b, T * H * 6, 11, [T, H],
                     "Exact served torch BF16 add in attn_residual._aggregate_fused_add; "
                     "PP1 boundary resets prefix once, so 11 calls, full-model86.")

    def build_add3():
        from sglang.kernels.ops.elementwise.add3 import add3
        a, b, c = (rand(k, (T, H)) for k in ("hidden", "residual", "shared_out"))
        return _case("moe_add3", lambda: add3(a, b, c, prefetch_bc=True),
                     T * H * 8, 12, [T, H],
                     "Served CUDA JIT, double-round BF16(BF16(a+b)+c), prefetch_bc=True "
                     "as latent-up tail; full-model92.")

    def build_nvfp4():
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize
        if fp4_quantize is None:
            raise ImportError("flashinfer fp4_quantize unavailable")
        x = rand("latent", (T, LATENT))
        unit = torch.ones(1, dtype=torch.float32, device=device)
        return _case("latent_input_nvfp4", lambda: fp4_quantize(
            x, unit, sf_vec_size=16, is_sf_swizzled_layout=False),
            T * LATENT * (2 + .5 + 1 / 16) + 4, 12, [T, LATENT],
            "Served cutedsl_a4w4_prefill._quantize_tokens: BF16->NVFP4 with unit global "
            "scale and linear E4M3 block16 scales. fp4_utils selects its served backend.")

    def build_rms(name, dim, count, note):
        from sgl_kernel import rmsnorm
        if dim in (1536, 512):
            # Fused Q-A/KV-A projection is split without a contiguous copy.
            projection = rand("dsa_qkv_a", (T, 1536 + 512 + 64))
            x = projection[:, :1536] if dim == 1536 else projection[:, 1536:2048]
            note += "; input row stride2112 from fused Q-A/KV-A projection"
        else:
            x = rand("rms_input_" + str(dim), (T, dim))
        weight = rand("rms_weight_" + str(dim), (dim,))
        return _case(name, lambda: rmsnorm(x, weight, EPS), T * dim * 4 + dim * 2,
                     count, [T, dim], note + "; same sgl_kernel.rmsnorm called by RMSNorm.forward_cuda.")

    def build_mlagate():
        from sglang.kernels.ops.elementwise.mla_output_gate import kimi_k3_mla_output_gate
        x, gate = rand("mla_x", (T, 96 * 128)), rand("mla_gate", (T, 96 * 128))
        return _case("dsa_output_gate", lambda: kimi_k3_mla_output_gate(x, gate),
                     T * 96 * 128 * 6, 3, [T, 96 * 128],
                     "Served K31PF_MLAGATE2=2 BF16 sigmoid LUT, BF16 sigmoid then BF16 mul; "
                     "kernel LUT initialized before timing.")

    def build_qcast():
        from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads
        # q_nope from batched absorbed Q projection is head-major before transpose;
        # preserve that noncontiguous served layout rather than flattening it.
        qn = rand("q_nope_head_major", (96, T, 512)).transpose(0, 1)
        # q_b_proj emits [nope128|rope64]; CUDA rotary updates that view in
        # place (rotary_embedding/base.py forward_cuda returns query itself).
        qr = rand("q_projection", (T, 96, 192))[:, :, 128:]
        out = torch.zeros((T, 128, 576), dtype=torch.float8_e4m3fn, device=device)
        return _case("dsa_q_concat_cast", lambda: concat_and_cast_q_fp8_heads(out, qn, qr),
                     T * 96 * 576 * 3, 3, [T, 96, 512, 64],
                     "Served TRTLLM _trtllm_q_fp8 fused BF16->FP8 concat/cast; "
                     "96 valid heads in128-head padded output; persistent pad initialized "
                     "outside timing, logical valid-head bytes only; q_nope head-major stride, "
                     "q_rope stride(18432,192,1) from inplace-rope Q projection slice.")

    def build_attn(depth, write=False):
        from sglang.kernels.ops.attention.attn_res import attn_res_fused_tma
        prefix = rand("hidden", (T, H))
        nb = depth + int(write)
        bank = rand(f"attn_bank_nb{nb}", (T, nb, H))
        cw, ow = rand("attn_cw", (H,)), rand("attn_ow", (H,))
        out = torch.empty_like(prefix)

        def fn():
            attn_res_fused_tma(prefix, bank, cw, ow, out, depth, EPS, write_prefix=write)
            return out

        count = 1 if depth == 1 and write else 23 if depth == 2 and not write else 0
        return _case(f"attn_res_depth{depth}" + ("_write" if write else ""), fn,
                     T * H * 2 * (depth + 2 + int(write)) + H * 4, count,
                     [T, nb, H, depth],
                     "Served fused TMA score+online-softmax+combine+output RMSNorm; "
                     "PP1 has1 depth1 boundary-write plus23 depth2 reads. Other depth cases "
                     "are census only (layers_stage=0), not additive PP1 work.")

    factories = [
        ("shared_situ_mxfp8", build_situ), ("input_mxfp8_quant", build_mxfp8),
        ("residual_add", build_add), ("moe_add3", build_add3),
        ("latent_input_nvfp4", build_nvfp4),
        ("latent_rmsnorm", lambda: build_rms("latent_rmsnorm", LATENT, 12, "MoE latent norm, full-model92")),
        ("dsa_q_lora_rmsnorm", lambda: build_rms("dsa_q_lora_rmsnorm", 1536, 3, "DSA q_a_layernorm")),
        ("dsa_kv_lora_rmsnorm", lambda: build_rms("dsa_kv_lora_rmsnorm", 512, 3, "DSA kv_a_layernorm")),
        ("dsa_output_gate", build_mlagate), ("dsa_q_concat_cast", build_qcast),
        ("attn_res_depth1_write", lambda: build_attn(1, True)),
    ]
    factories += [(f"attn_res_depth{d}", lambda d=d: build_attn(d)) for d in range(1, 9)]
    for name, factory in factories:
        try:
            yield factory()
        except Exception as exc:
            yield dict(name=name, fn=None, bytes=0, layers_stage=0, sol_ms=0,
                       shape=[], note="case construction failed", error=f"{type(exc).__name__}: {exc}")
