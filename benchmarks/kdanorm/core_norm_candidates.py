"""Experimental engine-output RMS/gate/MXFP8 fusion; never installed in serving.

The served SILFIX core is copied into cluster task storage. Only the engine
host ABI and its two output-drain call sites change; all recurrent arithmetic,
TMEM drains, BF16 output rounding, and producer/consumer barriers are retained.
The epilogue warp consumes the existing complete [BT,128] BF16 shared tile.
Numerical equality is a measured property, not assumed from the formulas.
After production core edits, set KDANORM_CORE_REFERENCE_SOURCE to the preserved
original source. Both the fused source copy and direct-host control use it,
and the original SHA256 guard remains mandatory.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

from core_register_candidates import (
    SERVED_BLOB, SERVED_SHA256, _reference_module, _reference_source,
)
from kda_cases import HEADS, HEAD_DIM, TOKENS, WIDTH, EPS, _randn, make_core


# Eight adjacent columns per lane, two independent rows per warp, matching the
# served Triton norm's load vector width. Explicit PTX prevents contraction of
# the served separate FP32 multiply/add and sigmoid/div operations.
EPILOGUE_SOURCE = r'''
@cute.jit
def kdanorm_mul(a: cutlass.Float32, b: cutlass.Float32):
    return prims.inline_ptx_hl(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Float32], read_only_args=[a, b])


@cute.jit
def kdanorm_add(a: cutlass.Float32, b: cutlass.Float32):
    return prims.inline_ptx_hl(
        "add.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Float32], read_only_args=[a, b])


@cute.jit
def kdanorm_rstd(value: cutlass.Float32):
    return prims.inline_ptx_hl(
        """{
          .reg .f32 root;
          sqrt.approx.ftz.f32 root, {$r0};
          div.full.f32 {$w0}, 1.0, root;
        }""",
        write_only_types=[cutlass.Float32], read_only_args=[value])


@cute.jit
def kdanorm_sigmoid(value: cutlass.Float32):
    return prims.inline_ptx_hl(
        """{
          .reg .f32 temp;
          mul.rn.f32 temp, {$r0}, -1.4426950408889634;
          ex2.approx.ftz.f32 temp, temp;
          add.rn.f32 temp, temp, 1.0;
          div.full.f32 {$w0}, 1.0, temp;
        }""",
        write_only_types=[cutlass.Float32], read_only_args=[value])


@cute.jit
def kdanorm_abs(value: cutlass.Float32):
    return prims.inline_ptx_hl(
        "abs.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Float32], read_only_args=[value])


@cute.jit
def kdanorm_ceil_scale(value: cutlass.Float32):
    return prims.inline_ptx_hl(
        """{
          .reg .b32 bits, exponent, mantissa, rounded;
          .reg .pred has_man, subnormal, low_man, zero;
          mov.b32 bits, {$r0};
          shr.u32 exponent, bits, 23;
          and.b32 exponent, exponent, 255;
          and.b32 mantissa, bits, 0x7fffff;
          setp.ne.u32 has_man, mantissa, 0;
          selp.b32 rounded, 1, 0, has_man;
          add.u32 rounded, exponent, rounded;
          setp.eq.u32 subnormal, exponent, 0;
          setp.le.u32 low_man, mantissa, 0x400000;
          and.pred subnormal, subnormal, low_man;
          selp.b32 rounded, exponent, rounded, subnormal;
          min.u32 rounded, rounded, 254;
          setp.le.f32 zero, {$r0}, 0.0;
          selp.b32 {$w0}, 0, rounded, zero;
        }""",
        write_only_types=[cutlass.Int32], read_only_args=[value])


@cute.jit
def kdanorm_inverse_scale(exponent: cutlass.Int32):
    return prims.inline_ptx_hl(
        """{
          .reg .b32 bits;
          .reg .pred zero;
          sub.s32 bits, 254, {$r0};
          max.s32 bits, bits, 0;
          shl.b32 bits, bits, 23;
          setp.eq.s32 zero, {$r0}, 0;
          selp.b32 bits, 0, bits, zero;
          mov.b32 {$w0}, bits;
        }""",
        write_only_types=[cutlass.Float32], read_only_args=[exponent])


@cute.jit
def kdanorm_pack_fp8(a: cutlass.Float32, b: cutlass.Float32,
                     c: cutlass.Float32, d: cutlass.Float32):
    return prims.inline_ptx_hl(
        """{
          .reg .b16 lo, hi;
          cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};
          cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};
          mov.b32 {$w0}, {lo, hi};
        }""",
        write_only_types=[cutlass.Int32], read_only_args=[a, b, c, d])


@cute.jit
def kdanorm_wait_and_store_output(
    o_smem, output_ready_mbar, output_consumed_mbar,
    sequence_start, head_idx, seqlen, output_chunk, lane,
    O_STAGES: cutlass.Constexpr,
    norm_gate: cute.Tensor, norm_weight: cute.Tensor,
    norm_q: cute.Tensor, norm_sf: cute.Tensor,
):
    output_chunk_start = output_chunk * BT
    o_stage = output_chunk % O_STAGES
    o_stage_base = o_stage * O_SMEM_STAGE_SIZE
    output_ready_wait(output_ready_mbar.subview(o_stage),
                      (output_chunk // O_STAGES) % 2)
    values = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
    squares = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
    col_base = (lane % 16) * 8
    for row_pair in cutlass.range(BT // 2, unroll=1):
        token_in_tile = row_pair * 2 + lane // 16
        token = sequence_start + output_chunk_start + token_in_tile
        valid = output_chunk_start + token_in_tile < seqlen
        for col in cutlass.range_constexpr(8):
            pos = o_smem_swizzle_128b_elem_index(
                o_stage_base, col_base + col, token_in_tile)
            values[col] = cutlass.Float32(o_smem[pos])
            squares[col] = kdanorm_mul(values[col], values[col])
        # Candidate balanced tree; full-shape equality checks determine whether
        # this matches the served Triton reduction's instruction ordering.
        s0 = kdanorm_add(squares[0], squares[4])
        s1 = kdanorm_add(squares[1], squares[5])
        s2 = kdanorm_add(squares[2], squares[6])
        s3 = kdanorm_add(squares[3], squares[7])
        total = kdanorm_add(kdanorm_add(s0, s2), kdanorm_add(s1, s3))
        for offset in cutlass.range_constexpr(4):
            peer = cutlass.Float32(prims.shfl_sync(
                cute.arch.FULL_MASK, total, 8 >> offset, 0x1f, prims.Shfl.BFLY))
            total = kdanorm_add(total, peer)
        rstd = kdanorm_rstd(kdanorm_add(
            kdanorm_mul(total, cutlass.Float32(1.0 / 128.0)),
            cutlass.Float32(1.0e-5)))
        maximum = cutlass.Float32(0.0)
        for col in cutlass.range_constexpr(8):
            g = cutlass.Float32(0.0)
            if valid:
                g = cutlass.Float32(norm_gate[token, head_idx, col_base + col])
            weight = cutlass.Float32(norm_weight[col_base + col])
            y = kdanorm_mul(kdanorm_mul(values[col], rstd), weight)
            y = kdanorm_mul(y, kdanorm_sigmoid(g))
            values[col] = y.to(cutlass.BFloat16).to(cutlass.Float32)
            maximum = cutlass.max(maximum, kdanorm_abs(values[col]))
        for offset in cutlass.range_constexpr(2):
            peer = cutlass.Float32(prims.shfl_sync(
                cute.arch.FULL_MASK, maximum, 2 >> offset, 0x1f, prims.Shfl.BFLY))
            maximum = cutlass.max(maximum, peer)
        exponent = kdanorm_ceil_scale(kdanorm_mul(maximum, cutlass.Float32(1.0 / 448.0)))
        inverse = kdanorm_inverse_scale(exponent)
        for col in cutlass.range_constexpr(8):
            values[col] = cutlass.max(cutlass.Float32(-448.0), cutlass.min(
                cutlass.Float32(448.0), kdanorm_mul(values[col], inverse)))
        if valid:
            norm_q[token, head_idx, col_base // 4] = kdanorm_pack_fp8(
                values[0], values[1], values[2], values[3])
            norm_q[token, head_idx, col_base // 4 + 1] = kdanorm_pack_fp8(
                values[4], values[5], values[6], values[7])
            if lane % 4 == 0:
                scale_col = head_idx * 4 + (lane % 16) // 4
                sf_offset = (scale_col % 4 + (scale_col // 4) * 512
                    + (token % 32) * 16 + ((token % 128) // 32) * 4
                    + (token // 128) * 128 * norm_q.shape[1] * 4)
                norm_sf[sf_offset] = exponent.to(cutlass.Uint8)
    prims.bar_warp_sync(cute.arch.FULL_MASK)
    output_consumed_arrive(output_consumed_mbar.subview(o_stage))


'''


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one source site: {old[:100]!r}")
    return source.replace(old, new, 1)


def _patch_function(source, name, transform):
    start = source.index(f"\ndef {name}(")
    ends = [pos for marker in ("\ndef ", "\n@")
            if (pos := source.find(marker, start + 1)) >= 0]
    end = min(ends) if ends else len(source)
    return source[:start] + transform(source[start:end]) + source[end:]


def _fused_source(source):
    extra_signature = ("    norm_gate: cute.Tensor,\n    norm_weight: cute.Tensor,\n"
                       "    norm_q: cute.Tensor,\n    norm_sf: cute.Tensor,\n")

    def patch_kernel(body):
        body = _replace_once(body, "    SCALE: cutlass.Float32,\n",
                             extra_signature + "    SCALE: cutlass.Float32,\n")
        full = """                    epilogue_wait_and_store_full_output(
                        tma_desc_o,
                        o_smem,
                        output_ready_mbar,
                        output_consumed_mbar,
                        sequence_start,
                        bidy,
                        output_chunk,
                        O_STAGE_COUNT,
                    )"""
        full_new = """                    kdanorm_wait_and_store_output(
                        o_smem, output_ready_mbar, output_consumed_mbar,
                        sequence_start, bidy, seqlen, output_chunk, lane,
                        O_STAGE_COUNT, norm_gate, norm_weight, norm_q, norm_sf,
                    )"""
        final = """                epilogue_wait_and_store_final_output(
                    tma_desc_o,
                    out,
                    o_smem,
                    output_ready_mbar,
                    output_consumed_mbar,
                    sequence_start,
                    bidy,
                    seqlen,
                    output_chunk,
                    lane,
                    O_STAGE_COUNT,
                )"""
        final_new = """                kdanorm_wait_and_store_output(
                    o_smem, output_ready_mbar, output_consumed_mbar,
                    sequence_start, bidy, seqlen, output_chunk, lane,
                    O_STAGE_COUNT, norm_gate, norm_weight, norm_q, norm_sf,
                )"""
        return _replace_once(_replace_once(body, full, full_new), final, final_new)

    def patch_host(body):
        body = _replace_once(body, "    stream,\n", extra_signature + "    stream,\n")
        return _replace_once(body, "        final_state,\n        SCALE,\n",
                             "        final_state,\n        norm_gate, norm_weight, norm_q, norm_sf,\n        SCALE,\n")

    source = _patch_function(source, "kernel", patch_kernel)
    source = _patch_function(source, "host", patch_host)
    return _replace_once(source, "@cute.kernel\ndef kernel(\n",
                         EPILOGUE_SOURCE + "@cute.kernel\ndef kernel(\n")


def _load_candidate():
    source_path, raw = _reference_source()
    source = _fused_source(raw.decode())
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    name = f"kdanorm_core_norm_{source_hash[:12]}"
    if name in sys.modules:
        return sys.modules[name], sys.modules[name]._kdanorm_provenance
    if os.environ.get("KDANORM_CORE_SRC_DIR"):
        directory = Path(os.environ["KDANORM_CORE_SRC_DIR"])
    elif os.environ.get("SGLANG_CACHE_DIR"):
        directory = Path(os.environ["SGLANG_CACHE_DIR"]).parent / "core-tuning-src"
    else:
        raise ValueError("set SGLANG_CACHE_DIR or KDANORM_CORE_SRC_DIR to cluster task storage")
    directory.mkdir(parents=True, exist_ok=True)
    candidate_path = directory / f"{name}.py"
    candidate_path.write_text(source)
    provenance = dict(served_source=str(source_path), served_git_blob=SERVED_BLOB,
                      served_sha256=SERVED_SHA256, candidate_source=str(candidate_path),
                      candidate_sha256=source_hash, silfix_preserved=True,
                      recurrence_math_changed=False, norm_numerics="unverified",
                      change="engine ABI plus output drain only; existing BF16 shared tile consumed")
    candidate_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    spec = importlib.util.spec_from_file_location(name, candidate_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    module._kdanorm_provenance = provenance
    return module, provenance


def _compile_host(module, fused):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor as F, make_fake_stream

    fakes, _, _, _ = module._unified_fakes(
        cutlass.BFloat16, cutlass.Float32, True, True, False, True, False,
        cutlass.BFloat16)
    # Engine host ABI: q,k,v,g,A,dt,beta,cu,order,indices,initial,out,final.
    args = [*fakes[:9], fakes[10], fakes[18], fakes[19], fakes[20]]
    if fused:
        args.extend([
            cute.runtime.make_fake_tensor(cutlass.BFloat16,
                shape=(TOKENS, HEADS, HEAD_DIM), stride=(4 * WIDTH, HEAD_DIM, 1), assumed_align=16),
            F(cutlass.BFloat16, (HEAD_DIM,), stride_order=(0,), assumed_align=16),
            F(cutlass.Int32, (TOKENS, HEADS, HEAD_DIM // 4), stride_order=(2, 1, 0), assumed_align=16),
            F(cutlass.Uint8, (TOKENS * HEADS * 4,), stride_order=(0,), assumed_align=16),
        ])
    return cute.compile(module.host, *args, make_fake_stream(), module.DEFAULT_SCALE,
                        None, None, None, 0, True, -5.0 * module.LOG2_E,
                        module.THREADS_PER_CTA, cutlass.BFloat16,
                        options="--enable-tvm-ffi")


def _errors(torch, actual, reference):
    a, b = actual.reshape(-1), reference.reshape(-1)
    maxima = [torch.zeros((), device=a.device, dtype=torch.float32) for _ in range(2)]
    unequal = torch.zeros((), device=a.device, dtype=torch.int64)
    nonfinite = torch.zeros_like(unequal)
    for start in range(0, a.numel(), 1 << 20):
        x = a[start:start + (1 << 20)].float()
        y = b[start:start + (1 << 20)].float()
        delta = (x - y).abs()
        maxima[0] = torch.maximum(maxima[0], delta.max())
        maxima[1] = torch.maximum(maxima[1], (delta / y.abs().clamp_min(1e-8)).max())
        unequal += (x != y).sum()
        nonfinite += (~torch.isfinite(x)).sum()
    return dict(max_abs=maxima[0].item(), max_rel=maxima[1].item(),
                rel_denominator_floor=1e-8, unequal=unequal.item(),
                nonfinite=nonfinite.item(), elements=a.numel())


def make_cases(torch, device):
    from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_sigmoid_gated_mxfp8
    import cuda.bindings.driver as cuda_driver

    if os.environ.get("SGLANG_R1210_KDANORM_NORM", "0") != "0":
        raise ValueError("fusion reference must use served norm: unset SGLANG_R1210_KDANORM_NORM")
    base = make_core(torch, device)
    inp = base["inputs"]
    qkvg = _randn(torch, (TOKENS, 4 * WIDTH), device, seed=12109)
    gate = qkvg[:, 3 * WIDTH:].view(TOKENS, HEADS, HEAD_DIM)
    weight = _randn(torch, (HEAD_DIM,), device, seed=12110)

    def reference():
        return rms_norm_sigmoid_gated_mxfp8(base["fn"](), gate, weight, EPS)

    combined_bytes = base["bytes"] + TOKENS * WIDTH * (4 + 1 + 1 / 32) + TOKENS * HEADS * 4 + HEAD_DIM * 2
    case_base = dict(name="kda_core_then_normq_served", fn=reference,
                     bytes=int(combined_bytes), layers_stage=9,
                     sol_ms=combined_bytes / 14.4e9, shape=base["shape"],
                     note="exact served core then AK gated norm/MXFP8; synthetic tensors; eager CUDA events",
                     eager_only=True, reset=base["reset"])
    yield case_base

    def compare(run):
        states = inp["states"]
        saved = states.clone()
        try:
            states.zero_()
            ref_q, ref_sf = reference()
            ref_state = states.clone()
            states.zero_()
            actual_q, actual_sf = run()
            return dict(q=_errors(torch, actual_q, ref_q), sf=_errors(torch, actual_sf, ref_sf),
                        state=_errors(torch, states, ref_state))
        finally:
            states.copy_(saved)

    served_module = _reference_module()
    order = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out = torch.empty_like(inp["q"])
    qout = torch.empty((TOKENS, WIDTH), device=device, dtype=torch.float8_e4m3fn)
    qout_i32 = qout.view(torch.int32).view(TOKENS, HEADS, HEAD_DIM // 4)
    sfout = torch.empty((TOKENS * HEADS * 4,), device=device, dtype=torch.uint8)

    for fused in (False, True):
        name = "kda_core_normq_fused_epilogue" if fused else "kda_core_direct_then_normq_control"
        try:
            module, provenance = _load_candidate() if fused else (served_module, {})
            compiled = _compile_host(module, fused)
            args = [inp["q"], inp["k"], inp["v"], inp["g"],
                    inp["a_log"].view(HEADS), inp["dt_bias"].view(HEADS, HEAD_DIM),
                    inp["beta"], inp["starts64"], order, inp["cache_indices"],
                    inp["states"], out, inp["states"]]
            if fused:
                args.extend([gate, weight, qout_i32, sfout])

            def run(compiled=compiled, args=args, fused=fused):
                stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
                compiled(*args, stream, module.DEFAULT_SCALE, None, None, None, 0)
                if fused:
                    return qout, sfout
                return rms_norm_sigmoid_gated_mxfp8(out, gate, weight, EPS)

            candidate = dict(case_base)
            byte_count = combined_bytes - (TOKENS * WIDTH * 4 + TOKENS * HEADS * 4) if fused else combined_bytes
            candidate.update(name=name, fn=run, bytes=int(byte_count), sol_ms=byte_count / 14.4e9,
                             provenance=provenance,
                             note=("experimental engine+norm epilogue; existing BF16 output tile and barriers retained; "
                                   "norm reduction/quant numerics require measured comparison; direct host ABI with fixed preplanned sequence order"
                                   if fused else "unmodified served engine direct host ABI then served norm; controls wrapper/planner differences"))
            candidate["check"] = lambda run=run: compare(run)
            yield candidate
        except Exception:
            yield dict(name=name, error=traceback.format_exc())
