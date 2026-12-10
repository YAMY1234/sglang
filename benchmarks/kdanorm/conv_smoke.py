"""Untimed, independent-state comparison with the served AK width4 conv.

Run in the same container/GPU claim as the benchmark, for example:
  python conv_smoke.py --bt 16 --bc 256 --warps 4

This deliberately does not initialize state to the input tail: old state and
new state differ, exposing incorrect state updates and read/write races that a
steady-state timing fixture cannot see.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os


def _errors(torch, actual, expected):
    """Compare slabs without retaining full FP32 copies of formal outputs."""
    bitwise = bool(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
    max_abs, max_rel, mismatches = 0.0, 0.0, 0
    # Output [3,T,width] and state [slots,C,3] both allow a leading-axis slab.
    if actual.ndim == 3 and actual.shape[-1] > 3:
        slabs = ((actual[:, i:i + 64], expected[:, i:i + 64])
                 for i in range(0, actual.shape[1], 64))
    else:
        slabs = ((actual[i:i + 1], expected[i:i + 1]) for i in range(actual.shape[0]))
    for a, b in slabs:
        mismatches += int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
        af, bf = a.float(), b.float()
        diff = (af - bf).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        max_rel = max(max_rel, float((diff / bf.abs().clamp_min(1e-6)).max().item()))
    return dict(bitwise=bitwise, mismatch_bytes=mismatches,
                max_abs=max_abs, max_rel=max_rel, relative_floor=1e-6)


def run_smoke(torch, device="cuda", *, candidate=None, bt=16, bc=256, warps=4,
              repeats=3, emit=None):
    """Return JSON-compatible records; raises no assertion before reporting all cases.

    candidate has conv_tile's signature. Runtime code path integration can pass
    a wrapper that invokes the served entry point with its experimental switch.
    """
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    if candidate is None:
        from conv_tile_impl import conv_tile
        candidate = conv_tile

    if os.environ.get("SGLANG_K31_CONV1D_FWD_WIDE") != "1":
        raise ValueError("Reference must use served SGLANG_K31_CONV1D_FWD_WIDE=1")
    width, channels = 96 * 128, 3 * 96 * 128
    fixtures = [
        ("formal_cached", [8192, 8192], [True, True], False),
        ("ragged_cached", [3, 7, 33, 65], [True] * 4, False),
        ("ragged_uncached", [3, 7, 33, 65], [False] * 4, False),
        ("ragged_mixed", [3, 7, 33, 65], [True, False, True, False], False),
        ("boundary_sign_cancellation", [3, 7, 33, 65], [True, False, False, True], True),
    ]
    records = []
    for fixture_index, (name, lengths, flags, special) in enumerate(fixtures):
        seed = 121020 + fixture_index
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        total = sum(lengths)
        qkvg = torch.randn((total, 4 * width), dtype=torch.bfloat16,
                          device=device, generator=gen)
        qkv = qkvg[:, :channels]
        weights = torch.randn((channels, 4), dtype=torch.float32,
                              device=device, generator=gen) * .1
        initial_pool = torch.randn((len(lengths) + 2, 3, channels),
                                   dtype=torch.bfloat16, device=device, generator=gen)
        if special:
            # Exact BF16 powers, subnormals, signs, signed zero and large values
            # combine with alternating tap signs to exercise cancellation.
            values = torch.tensor([-64., -32., -1., -2. ** -7, -2. ** -126,
                                   -2. ** -133, -0., 0., 2. ** -133, 2. ** -126,
                                   2. ** -7, 1., 32., 64.],
                                  dtype=torch.bfloat16, device=device)
            col = torch.arange(channels, device=device)
            row = torch.arange(total, device=device)[:, None]
            qkv.copy_(values[(row * 3 + col[None, :]) % values.numel()])
            tap_sets = torch.tensor([[1., -1., 1., -1.], [.5, .25, -.25, -.5],
                                     [1e-8, -1e-8, 1e-8, -1e-8],
                                     [1e8, -1e8, -1e8, 1e8]],
                                    dtype=torch.float32, device=device)
            weights.copy_(tap_sets[col % 4])
            state_row = torch.arange(initial_pool.shape[0] * 3, device=device)[:, None]
            initial_pool.copy_(values[(state_row * 5 + col[None, :] + 1) % values.numel()]
                               .reshape_as(initial_pool))
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        starts = torch.tensor(cumulative, dtype=torch.int32, device=device)
        indices = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device=device)
        has_initial = torch.tensor(flags, dtype=torch.bool, device=device)
        # Preserve the actual channel-major view of token-major pooled state.
        ref_pool, test_pool = initial_pool.clone(), initial_pool.clone()
        ref_states, test_states = ref_pool.transpose(-1, -2), test_pool.transpose(-1, -2)
        for rep in range(repeats):
            ref_pool.copy_(initial_pool)
            test_pool.copy_(initial_pool)
            reference = causal_conv1d_fn(
                qkv.T, weights, None, conv_states=ref_states,
                query_start_loc=starts, seq_lens_cpu=lengths,
                cache_indices=indices, has_initial_state=has_initial,
                activation="silu", output_split_size=width,
            )
            output = candidate(qkv.T, weights, test_states, indices, has_initial,
                               starts, lengths, width, bt=bt, bc=bc, warps=warps)
            torch.cuda.synchronize()
            out_error = _errors(torch, output, reference)
            # Compare token-major pools so uint8 views have contiguous final dims.
            state_error = _errors(torch, test_pool, ref_pool)
            record = dict(fixture=name, seed=seed, rep=rep, lengths=lengths,
                          has_initial=flags, input_shape=list(qkv.shape),
                          input_stride=list(qkv.stride()), weight_dtype="float32",
                          state_dtype="bfloat16", bt=bt, bc=bc, warps=warps,
                          output=out_error, state=state_error,
                          passed=out_error["bitwise"] and state_error["bitwise"])
            records.append(record)
            if emit is not None:
                emit(record)
    return records


def run_served_smoke(torch, device="cuda", *, repeats=3, emit=None):
    """Exercise causal_conv1d_fn with the production switch off/on.

    Record the actual Triton launch kwargs to prove that formal input selects
    BLOCK_M128 and the ragged fixtures retain BLOCK_M64. The kernel symbol is
    restored before returning; production code gains no instrumentation.
    """
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod
    env_name = "SGLANG_R1210_KDANORM_CONV"
    old_env = os.environ.get(env_name)
    original_kernel = mod._causal_conv1d_fwd_kernel
    launches = []

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(dict(switch=os.environ.get(env_name, "0"),
                                     block_m=kwargs["BLOCK_M"], block_n=kwargs["BLOCK_N"],
                                     num_warps=kwargs["num_warps"], unroll4=kwargs["UNROLL4"]))
                return original_kernel[grid](*args, **kwargs)
            return launch

    def candidate(x, weights, states, indices, has_initial, starts, lengths,
                  split, *, bt, bc, warps):
        os.environ[env_name] = "1"
        try:
            return mod.causal_conv1d_fn(
                x, weights, None, conv_states=states, query_start_loc=starts,
                seq_lens_cpu=lengths, cache_indices=indices,
                has_initial_state=has_initial, activation="silu", output_split_size=split,
            )
        finally:
            os.environ[env_name] = "0"

    def report(record):
        off, on = launches[-2:]
        expect_m = 128 if sum(record["lengths"]) == 16384 else 64
        dispatch_ok = (off == dict(switch="0", block_m=64, block_n=512, num_warps=4, unroll4=True)
                       and on == dict(switch="1", block_m=expect_m, block_n=512, num_warps=4, unroll4=True))
        record.update(entrypoint="causal_conv1d_fn", switch=env_name,
                      off_launch=off, on_launch=on, dispatch_ok=dispatch_ok,
                      passed=record["passed"] and dispatch_ok)
        if emit is not None:
            emit(record)

    try:
        mod._causal_conv1d_fwd_kernel = RecordingKernel()
        os.environ[env_name] = "0"
        return run_smoke(torch, device, candidate=candidate, bt=128, bc=512,
                         warps=4, repeats=repeats, emit=report)
    finally:
        mod._causal_conv1d_fwd_kernel = original_kernel
        if old_env is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = old_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bt", type=int, default=16)
    parser.add_argument("--bc", type=int, default=256)
    parser.add_argument("--warps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--candidate", default="conv_tile_impl:conv_tile")
    parser.add_argument("--served-switch", action="store_true",
                        help="smoke actual causal_conv1d_fn off/on production launch switch")
    args = parser.parse_args()
    os.environ.setdefault("SGLANG_K31_CONV1D_FWD_WIDE", "1")
    import torch
    torch.set_num_threads(4)
    print(json.dumps(dict(kind="environment", gpu=torch.cuda.get_device_name(),
                          cc=torch.cuda.get_device_capability(), claim=os.environ.get("GPOOL_CLAIM"),
                          candidate=args.candidate, config=vars(args))), flush=True)
    emit = lambda r: print(json.dumps(dict(kind="conv_smoke", **r)), flush=True)
    if args.served_switch:
        records = run_served_smoke(torch, repeats=args.repeats, emit=emit)
    else:
        module, function = args.candidate.split(":", 1)
        candidate = getattr(importlib.import_module(module), function)
        records = run_smoke(torch, candidate=candidate, bt=args.bt, bc=args.bc,
                            warps=args.warps, repeats=args.repeats, emit=emit)
    passed = all(r["passed"] for r in records)
    print(json.dumps(dict(kind="done", passed=passed, checks=len(records))), flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
