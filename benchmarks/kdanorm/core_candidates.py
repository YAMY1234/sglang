"""Controlled route experiments for the served FlashInfer KDA core.

No GPU work occurs at import. Factories reuse a make_core() baseline case and
keep its public SGLang -> FlashInfer call path. Only FlashInfer's compiled-kernel
resolver is temporarily replaced during the call. This is a single-process
benchmark mechanism, not a proposed serving monkey patch.

At T16384=2x8192,H96 the served BT16 router chooses engine: the decomp grid
has 2*2*96=384 CTAs, exceeding VR200's 212 SMs. Forced decomp is an existing
implementation of the same chunk factorization, with a chunk-parallel prep
followed by a two-value-half recurrence. Rounding may differ; measure it.
"""

from __future__ import annotations

import importlib
from contextlib import contextmanager


@contextmanager
def _compiled_resolver(prefill, compiled):
    original = prefill._get_compiled_cute_dsl_kda

    def resolve(**kwargs):
        # Do not silently reuse the specialization for a different contract.
        if not (
            kwargs["lower_bound"] == -5.0
            and kwargs["has_state_in"]
            and kwargs["has_state_out"]
            and kwargs["has_state_indices"]
            and not kwargs["has_state_ckpt"]
            and not kwargs["has_checkpoint_state_indices"]
        ):
            raise ValueError(f"unexpected KDA benchmark contract: {kwargs}")
        return compiled

    prefill._get_compiled_cute_dsl_kda = resolve
    try:
        yield
    finally:
        prefill._get_compiled_cute_dsl_kda = original


def make_route(torch, device, base_case, *, mode="decomp", chunks_per_cta=4):
    """Force one existing route while retaining served output/workspace setup.

    ``chunks_per_cta`` is the runtime grid parameter K1_CPC. The source default
    is 4; changing it does not recompile or change tile arithmetic. The default
    candidate should be timed first, then 1/2/8 only if decomp has headroom.
    """
    if mode not in ("engine", "decomp"):
        raise ValueError(mode)
    if chunks_per_cta not in (1, 2, 4, 8):
        raise ValueError(chunks_per_cta)
    import cutlass
    from flashinfer import kda_prefill_cute

    # The baseline factory must install the v0.7.4+SILFIX module before this
    # import. Never load a second copy or silently substitute the image module.
    module = importlib.import_module("flashinfer.kda_kernels.kda_chunked_bt16")
    if "flashinfer_kda_v074" not in module.__file__:
        raise RuntimeError(f"served vendored KDA was not installed: {module.__file__}")
    compiled = module.compile(
        dtype=cutlass.BFloat16,
        state_dtype=cutlass.Float32,
        gate_dtype=cutlass.BFloat16,
        safe_gate=True,
        gate_lower_bound=-5.0,
        has_state_in=True,
        has_state_out=True,
        has_state_ckpt=False,
        has_state_indices=True,
        has_checkpoint_state_indices=False,
        mode=mode,
    )
    original_fn = base_case["fn"]

    def run():
        old_cpc = module.K1_CPC
        try:
            module.K1_CPC = chunks_per_cta
            with _compiled_resolver(kda_prefill_cute, compiled):
                return original_fn()
        finally:
            module.K1_CPC = old_cpc

    name = f"kda_core_forced_{mode}"
    if mode == "decomp":
        name += f"_cpc{chunks_per_cta}"
    result = {
        k: v for k, v in base_case.items() if k not in ("name", "fn", "note")
    }
    result.update(
        name=name,
        fn=run,
        note=(
            base_case["note"]
            + f"; candidate: existing BT16 compile(mode={mode!r}), K1_CPC={chunks_per_cta}; "
            "same served wrapper/allocations; compare output AND final indexed state; "
            "numerics unverified until measured; mandatory byte/SOL model unchanged, actual decomp scratch traffic is larger"
        ),
    )
    return result


def make_decomp(torch, device, base_case):
    return make_route(torch, device, base_case, mode="decomp")


def make_engine_control(torch, device, base_case):
    """Control arm: same route as formal-shape auto, specialized branch."""
    return make_route(torch, device, base_case, mode="engine")


def compare_with_served(torch, base_case, candidate_case):
    """Outside timing: compare output and state from identical FP32 states.

    Full output is 0.4 GB, so reduce errors in token slices rather than forming
    multiple full FP32 copies. The starting pool is restored afterwards.
    """
    states = base_case["inputs"]["states"]
    saved = states.clone()

    def errors(a, b):
        af = a.reshape(-1)
        bf = b.reshape(-1)
        max_abs = torch.zeros((), dtype=torch.float32, device=a.device)
        max_rel = torch.zeros_like(max_abs)
        unequal = torch.zeros((), dtype=torch.int64, device=a.device)
        nonfinite = torch.zeros_like(unequal)
        for start in range(0, af.numel(), 1 << 20):
            x = af[start : start + (1 << 20)].float()
            y = bf[start : start + (1 << 20)].float()
            delta = (x - y).abs()
            max_abs = torch.maximum(max_abs, delta.max())
            max_rel = torch.maximum(max_rel, (delta / x.abs().clamp_min(1e-8)).max())
            unequal += (x != y).sum()
            nonfinite += (~torch.isfinite(y)).sum()
        return dict(
            max_abs=float(max_abs.item()),
            max_rel=float(max_rel.item()),
            rel_denominator_floor=1e-8,
            unequal=int(unequal.item()),
            nonfinite=int(nonfinite.item()),
            elements=a.numel(),
        )

    try:
        # Compare from the same deterministic state, regardless of how many
        # warmup iterations the preceding arm executed.
        states.zero_()
        reference = base_case["fn"]()
        reference_state = states.clone()
        states.zero_()
        candidate = candidate_case["fn"]()
        candidate_state = states.clone()
        return dict(output=errors(reference, candidate), state=errors(reference_state, candidate_state))
    finally:
        states.copy_(saved)


def make_cases(torch, device):
    """Runner entry point: baseline, same-route control, forced decomp4.

    These cases share the exact tensors and the indexed state pool. The check
    callback resets the pool for reference and candidate, then restores the
    caller's prior state. ``eager_only`` records the served wrapper's explicit
    workspace requirement: the benchmark runner should use its eager-event
    fallback, not silently change the serving call to make it graph-capturable.
    """
    from kda_cases import make_core

    base = make_core(torch, device)
    base["eager_only"] = True
    yield base
    for factory in (make_engine_control, make_decomp):
        try:
            candidate = factory(torch, device, base)
            candidate["eager_only"] = True
            candidate["check"] = lambda c=candidate: compare_with_served(torch, base, c)
            yield candidate
        except Exception:
            import traceback

            yield dict(name=factory.__name__, error=traceback.format_exc())
