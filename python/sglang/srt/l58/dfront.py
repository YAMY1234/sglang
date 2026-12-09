"""L58 (default off, SGLANG_L58_DFRONT=1): TEP decode MoE front in one launch.

For the deferred-finalize MoE of an EP rank (128 local experts at an offset, 512 experts, top-10, H 2560) at
SGLANG_L58_DFRONT_ROWS rows (default 4,8,12,16), the router GEMM is skipped in the model and TRT's
MoeDecodeFrontKernel (vendored in l58/trtbw) computes the router logits, the top-10 Renormalize routing, the
NVFP4 activation quant and the pre-routed tables in one kernel. FlashInfer's prepared-routing (DA) body then
runs FC1/FC2 at the tactic the tuner picks for the stock call. Output ABI as q38_fused_routing.run.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_L58_DFRONT", "0") == "1"
ROWS = {int(r) for r in os.environ.get("SGLANG_L58_DFRONT_ROWS", "4,8,12,16").split(",") if r}
E, TOP_K, H, K_WARPS = 512, 10, 2560, 20
_STATE: dict = {}
_LOGGED: set = set()
# (router weight, logits buffer) handed from Qwen2MoeSparseMoeBlock._forward_router_experts to the run hook
PENDING: dict = {}


def _once(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        logger.info(msg)


def wants(hidden_states, gate_weight, experts) -> bool:
    rows = hidden_states.shape[0]
    if not (ENABLED and rows in ROWS):
        return False
    from sglang.srt.layers.moe.moe_runner import q38_fused_routing as qfr

    w13 = getattr(experts, "w13_weight", None)
    return (qfr.wants(rows) and w13 is not None and w13.dtype == torch.uint8  # NVFP4 experts reach the run hook
            and rows in ROWS and hidden_states.dtype == torch.bfloat16 and hidden_states.shape[1] == H
            and hidden_states.stride(1) == 1 and hidden_states.stride(0) % 8 == 0
            and gate_weight.shape == (E, H) and gate_weight.is_contiguous()
            and getattr(experts, "num_local_experts", None) == 128
            and not torch.compiler.is_compiling())


def defer_router(hidden_states, gate_weight):
    """Placeholder logits the front fills; the run hook must consume it (else it computes them itself)."""
    logits = hidden_states.new_empty((hidden_states.shape[0], E))
    PENDING["x"] = (logits, gate_weight, hidden_states)
    return logits


def _table_sizes(rows, num_local, tile):
    rem = rows * TOP_K
    filled = min(num_local, rem)
    ctas = filled + ((rem - filled) // tile if rem > filled else 0)
    return [rows * TOP_K, (ctas + 1) * tile, ctas, ctas, 1, 1]


def _compile(rows, stride, num_local, tile):
    key = ("fn", rows, stride, num_local, tile)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from .trtbw.moe_decode_front import MoeDecodeFrontKernel

    fn = None
    if rows * TOP_K <= 32 * K_WARPS and num_local % 32 == 0 and num_local <= 32 * K_WARPS:
        kern = MoeDecodeFrontKernel(num_rows=rows, k_extent=H, k_warps=K_WARPS, use_pdl=True, num_experts=E,
                                    top_k=TOP_K, num_local=num_local, tile=tile, a_stride=stride)
        dev = torch.device("cuda", torch.cuda.current_device())
        a = torch.empty([rows, stride], dtype=torch.bfloat16, device=dev)[:, :H]
        w = torch.empty([E, H], dtype=torch.bfloat16, device=dev)
        c = torch.empty([rows, E], dtype=torch.bfloat16, device=dev)
        z = cutlass.Int64(0)
        fn = cute.compile(kern, from_dlpack(a, assumed_align=16), from_dlpack(w, assumed_align=16),
                          from_dlpack(c, assumed_align=16), z, z, z, z, z, z, z, cutlass.Int32(0),
                          cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        logger.info("L58 dfront compiled rows=%d stride=%d local=%d tile=%d", rows, stride, num_local, tile)
    _STATE[key] = fn
    return fn


def install():
    from sglang.srt.layers.moe.moe_runner import q38_fused_routing as qfr

    orig_run = qfr.run

    def _fallback(hidden_states, topk_output, quant_info, moe_kwargs, why):
        p = PENDING.pop("x", None)
        if p is not None and p[0] is topk_output.router_logits:
            torch.mm(p[2], p[1].t(), out=p[0])  # the router GEMM we skipped
        _once(f"L58 dfront not taken: {why}")
        return orig_run(hidden_states=hidden_states, topk_output=topk_output, quant_info=quant_info, moe_kwargs=moe_kwargs)

    def run(*, hidden_states, topk_output, quant_info, moe_kwargs):
        p = PENDING.get("x")
        if p is None or p[0] is not topk_output.router_logits:
            return orig_run(hidden_states=hidden_states, topk_output=topk_output, quant_info=quant_info, moe_kwargs=moe_kwargs)
        rows = hidden_states.shape[0]
        nl, off = quant_info.local_num_experts, quant_info.local_expert_offset
        from flashinfer.autotuner import AutoTuner
        from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

        from sglang.srt.layers.moe.utils import RoutingMethodType

        cfg = topk_output.topk_config
        miss = next((r for ok, r in (
            (cfg.top_k == TOP_K and cfg.correction_bias is None and not cfg.num_expert_group and not cfg.topk_group, "routing config"),
            (quant_info.routing_method_type == RoutingMethodType.RenormalizeNaive, "routing method"),
            (quant_info.global_num_experts == E and nl == 128 and off % nl == 0, "expert layout"),
            (qfr._quant_recipe_matches(), "fp4 quant recipe"),
            (p[2] is hidden_states, "input tensor"),
            (not AutoTuner.get().is_tuning_mode, "autotuning"),
        ) if not ok), None)
        if miss is not None:
            return _fallback(hidden_states, topk_output, quant_info, moe_kwargs, miss)
        dev = hidden_states.device
        logits = topk_output.router_logits
        if moe_kwargs.get("output") is None:
            moe_kwargs = dict(moe_kwargs, output=hidden_states.new_empty((rows, H)))
        ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=dev)
        weights = torch.empty((rows, TOP_K), dtype=torch.bfloat16, device=dev)
        inputs = MoeRunnerInputs(output=moe_kwargs["output"], routing_logits=logits, topk_ids=ids, expert_weights=weights,
                                 hidden_states=moe_kwargs["hidden_states"], hidden_states_scale=moe_kwargs["hidden_states_scale"],
                                 gemm1_lora_delta=None, per_token_scale=None)
        runner, tuning_config, rkw = qfr._stock_runner(moe_kwargs, inputs)
        _, tactic = AutoTuner.get().choose_one(qfr._MOE_OP, [runner], tuning_config, inputs.to_list(), **rkw)
        tactic = [-1, -1] if isinstance(tactic, int) else [int(v) for v in tactic]
        tile = tactic[0] if min(tactic) >= 0 else qfr._default_tile_n(rows, nl, torch.cuda.get_device_capability(dev) == (10, 7))
        fn = _compile(rows, hidden_states.stride(0), nl, tile)
        if fn is None:
            return _fallback(hidden_states, topk_output, quant_info, moe_kwargs, f"no compiled front rows={rows} tile={tile}")
        # Per layer (keyed by its expert weights): tables, ids, weights, staging buffer; the deferred finalize reads them later.
        tkey = ("tab", quant_info.w13_weight.data_ptr(), rows, tile)
        if tkey not in _STATE:
            if torch.cuda.is_current_stream_capturing():
                return _fallback(hidden_states, topk_output, quant_info, moe_kwargs, "first use in capture")
            sizes = _table_sizes(rows, nl, tile)
            tab = torch.zeros(sum(sizes) + 64, dtype=torch.int32, device=dev)
            tw = torch.zeros((rows, TOP_K), dtype=torch.bfloat16, device=dev)
            tids = torch.zeros((rows, TOP_K), dtype=torch.int32, device=dev)
            stage = torch.zeros(32 * E, dtype=torch.int32, device=dev)
            e2p, p2t, cte, ctl, nct, npd = torch.split(tab[: sum(sizes)], sizes)
            i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
            md = TrtllmMoERoutingMetadataSlot(
                tile_n=tile, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=e2p, permuted_idx_to_token_idx=p2t,
                expert_weights=tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
                cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
            _STATE[tkey] = (tab, tids, tw, stage, md, e2p)
        tab, tids, tw, stage, md, e2p = _STATE[tkey]
        PENDING.pop("x", None)
        inputs = MoeRunnerInputs(output=moe_kwargs["output"], routing_logits=logits, topk_ids=tids, expert_weights=tw,
                                 hidden_states=moe_kwargs["hidden_states"], hidden_states_scale=moe_kwargs["hidden_states_scale"],
                                 gemm1_lora_delta=None, per_token_scale=None)
        import cuda.bindings.driver as cuda
        import cutlass
        from cutlass.cute.runtime import from_dlpack

        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        fn(from_dlpack(hidden_states, assumed_align=16), from_dlpack(p[1], assumed_align=16),
           from_dlpack(logits, assumed_align=16), P(quant_info.w13_input_scale_quant), P(moe_kwargs["hidden_states"]),
           P(moe_kwargs["hidden_states_scale"]), P(tids), P(tw), P(tab), P(stage), cutlass.Int32(off),
           cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        flat = inputs.to_list()
        mdl = list(md.tensors())
        ws = runner.forward(flat, tactic=tactic, do_preparation=True, da_routing_metadata=mdl, **rkw)
        gemm2 = runner.forward(flat, tactic=tactic, da_routing_metadata=mdl, da_body_workspace=ws, **rkw)[0]
        if not isinstance(gemm2, torch.Tensor):
            gemm2 = torch.from_dlpack(gemm2)
        _once(f"L58 dfront engaged: rows={rows} local={nl} offset={off} tile={tile} tactic={tactic}")
        return [gemm2, tw, e2p]

    qfr.run = run
    logger.info("L58 dfront installed: rows=%s", sorted(ROWS))


if ENABLED:
    install()
