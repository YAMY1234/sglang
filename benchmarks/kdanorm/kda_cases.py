"""Standalone served KDA cases for the r1210 T=16384 PP8 benchmark.

The callable factories are deliberately separate: a FlashInfer import/build
failure must not prevent the conv and norm baseline measurements. No distributed
process group or model weights are needed. Inputs are seeded synthetic BF16,
with the model's dimensions and the served tensor layouts, not captured values.

Source: 63be424223, kimi_k3.py KimiK3LinearAttention.forward_qkvbfg_fused /
forward; kda_backend.py _convolve_prefill / forward_extend;
kda_flashinfer_prefill.py FlashInferKDAPrefillKernel.extend. The serving recipe
sets CONV1D_FWD_WIDE, KDA_PREFILL_CONV_QKV_PLANES, K31PF_NORMQ, and FI_SM107.
"""

from __future__ import annotations

import os

TOKENS = 16384
HEADS = 96
HEAD_DIM = 128
WIDTH = HEADS * HEAD_DIM
SEQ_LENS = (8192, 8192)
EPS = 1e-5
LAYERS_STAGE = 9  # pacing PP stage 1: 12 layers, of which 3 are DSA
HBM_BYTES_PER_MS = 14.4e9  # kern-sol.md striped VR200 analytical model


def _randn(torch, shape, device, *, dtype=None, seed=1210):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(
        shape, dtype=dtype or torch.bfloat16, device=device, generator=generator
    )


def _case(name, fn, byte_count, shape, note, **extra):
    return dict(
        name=name,
        fn=fn,
        bytes=int(byte_count),
        layers_stage=LAYERS_STAGE,
        sol_ms=byte_count / HBM_BYTES_PER_MS,
        shape=shape,
        note=note,
        **extra,
    )


def make_conv(torch, device):
    """AK ex2ftz conv, fused QKV, width=4, planar contiguous outputs."""
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    if os.environ.get("SGLANG_K31_CONV1D_FWD_WIDE") != "1":
        raise ValueError("served conv requires SGLANG_K31_CONV1D_FWD_WIDE=1")
    # QKV is a slice of the merged [q,k,v,g] projection; its token pitch is
    # 4*WIDTH, not 3*WIDTH. A packed contiguous QKV would benchmark another path.
    qkvg = _randn(torch, (TOKENS, 4 * WIDTH), device, seed=12101)
    qkv = qkvg[:, : 3 * WIDTH]
    # The model explicitly constructs qkv_conv1d with params_dtype=float32.
    weight = _randn(torch, (3 * WIDTH, 4), device, dtype=torch.float32, seed=12102)
    weight.mul_(0.1)
    pool = torch.empty((4, 3, 3 * WIDTH), dtype=torch.bfloat16, device=device)
    pool.zero_()
    cache_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 8192, TOKENS], dtype=torch.int32, device=device)
    has_initial = torch.ones((2,), dtype=torch.bool, device=device)
    # Initialize to the same raw tail that the kernel writes. Repeated calls
    # therefore read and write identical state, with no timed reset/copy kernel.
    pool[1].copy_(qkv[8189:8192])
    pool[3].copy_(qkv[16381:TOKENS])
    states = pool.transpose(-1, -2)

    def run():
        return causal_conv1d_fn(
            qkv.transpose(0, 1),
            weight,
            None,
            conv_states=states,
            query_start_loc=starts,
            seq_lens_cpu=list(SEQ_LENS),
            cache_indices=cache_indices,
            has_initial_state=has_initial,
            activation="silu",
            output_split_size=WIDTH,
        )

    main_bytes = TOKENS * 3 * WIDTH * 4
    state_bytes = 2 * len(SEQ_LENS) * 3 * 3 * WIDTH * 2
    weight_bytes = 3 * WIDTH * 4 * 4
    return _case(
        "kda_conv_ak",
        run,
        main_bytes + state_bytes + weight_bytes,
        "T16384=2x8192,H96,D128; qkv bf16 token stride49152; weights fp32 [36864,4]; planar output",
        "served AK ex2ftz, WIDE=(64,512,4,unroll4); no bias; cached prefix; logical bytes=BF16 input+output + touched state read/write + FP32 weights; SOL is bandwidth-only, not instruction/latency floor",
        inputs=dict(qkv=qkv, weight=weight, states=states, starts=starts, cache_indices=cache_indices, has_initial=has_initial),
    )


def make_core(torch, device):
    """Served FlashInfer v0.7.4+SILFIX core, including gate and beta math."""
    from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
        FlashInferKDAPrefillKernel,
    )

    if os.environ.get("SGLANG_K31_KDA_PREFILL_FI_SM107") != "1":
        raise ValueError("served core requires SGLANG_K31_KDA_PREFILL_FI_SM107=1")
    backend = FlashInferKDAPrefillKernel()
    q = _randn(torch, (1, TOKENS, HEADS, HEAD_DIM), device, seed=12103)
    k = _randn(torch, q.shape, device, seed=12104)
    v = _randn(torch, q.shape, device, seed=12105)
    g = _randn(torch, q.shape, device, seed=12106)
    beta = _randn(torch, (1, TOKENS, HEADS), device, seed=12107)
    a_log = torch.zeros((1, 1, HEADS, 1), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((WIDTH,), dtype=torch.float32, device=device)
    states = torch.zeros((4, HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    cache_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 8192, TOKENS], dtype=torch.int32, device=device)
    starts64 = starts.to(torch.int64)
    backend.seed_query_start_loc(starts64, SEQ_LENS)

    def run():
        return backend.extend(
            q, k, v, g, beta,
            ssm_states=states,
            cache_indices=cache_indices,
            query_start_loc=starts,
            query_start_loc_i64=starts64,
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
        )

    # Core updates state in place, exactly as served. With these long, decaying
    # sequences each warmup ends at the same state; reset is supplied for
    # correctness experiments and must be called outside a timed interval.
    def reset():
        states.zero_()

    main_bytes = TOKENS * (5 * WIDTH * 2 + HEADS * 2)
    state_bytes = 2 * len(SEQ_LENS) * HEADS * HEAD_DIM * HEAD_DIM * 4
    param_bytes = (HEADS + WIDTH) * 4
    return _case(
        "kda_core_fi_v074_silfix",
        run,
        main_bytes + state_bytes + param_bytes,
        "T16384=2x8192,H96,K=V128; q/k/v/g/beta bf16; state fp32; safe gate -5",
        "exact served extend wrapper; contiguous Q/K/V planes; qk L2 norm, gate, beta sigmoid inside; indexed prefix state; no intermediate checkpoints (recipe MAMBA_CHUNK_CKPT=none); logical mandatory interface bytes only, excludes chunk scratch and serial recurrence; bandwidth SOL is incomplete",
        reset=reset,
        eager_only=True,
        inputs=dict(q=q, k=k, v=v, g=g, beta=beta, a_log=a_log, dt_bias=dt_bias, states=states, starts=starts, starts64=starts64, cache_indices=cache_indices),
    )


def make_norm(torch, device):
    """Already-fused served AK gated RMSNorm + BF16-round + MXFP8 quant."""
    from sglang.kernels.ops.attention.fla.fused_norm_gate import (
        rms_norm_sigmoid_gated_mxfp8,
    )

    x = _randn(torch, (1, TOKENS, HEADS, HEAD_DIM), device, seed=12108)
    qkvg = _randn(torch, (TOKENS, 4 * WIDTH), device, seed=12109)
    gate = qkvg[:, 3 * WIDTH :].view(TOKENS, HEADS, HEAD_DIM)
    weight = _randn(torch, (HEAD_DIM,), device, seed=12110)

    def run():
        return rms_norm_sigmoid_gated_mxfp8(x, gate, weight, EPS)

    # rstd is an actual store in the served inference kernel, though the caller
    # discards it. Include it separately from the coarse kern-sol.md byte row.
    main_bytes = TOKENS * WIDTH * (4 + 1 + 1 / 32)
    rstd_bytes = TOKENS * HEADS * 4
    return _case(
        "kda_gated_norm_mxfp8_ak",
        run,
        main_bytes + rstd_bytes + HEAD_DIM * 2,
        "T16384,H96,D128; x bf16 contiguous; gate bf16 token stride49152; MXFP8+swizzled UE8M0 out; eps1e-5",
        "served AK ex2ftz3, K31PF_NORMQ=1 already fuses norm+sigmoid+quant; output preserves intermediate BF16 rounding; logical bytes=2 BF16 reads + FP8/UE8M0 stores + FP32 rstd store + weight; bandwidth SOL omits sigmoid/div/reduction issue cost",
        inputs=dict(x=x, gate=gate, weight=weight, eps=EPS),
    )


CASE_FACTORIES = (make_conv, make_core, make_norm)


def make_cases(torch, device):
    """Yield independent cases, so callers can instead handle each factory."""
    for factory in CASE_FACTORIES:
        yield factory(torch, device)
