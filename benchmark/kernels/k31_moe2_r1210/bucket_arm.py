"""Benchmark-only sequential expert buckets, using the served FC1/FC2 kernels.

The schedule is quantize -> zero output -> [sort, FC1, FC2] per expert bucket.
Weights, scales, activation, tile/cluster tactics and final atomics are unchanged.
Each bucket has its own diagnostic workspace so its exact FC1 bytes remain
available after run(), with no copies or diagnostic kernels in the timed path.
"""

_weights = None
_state = None


def _runtime():
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill

    return cutedsl_a4w4_prefill


def prepare_raw(w13, s13, w2, s2, weights):
    """Keep the original served representation; do not repack or copy weights."""
    global _weights
    if _weights is not None and weights is not _weights:
        raise ValueError("bucket arm only supports its original prepared weights")
    _weights = weights
    return weights


def _checked(weights):
    if _weights is None or weights is not _weights:
        raise RuntimeError("bucket arm needs prepare_raw with these weights")
    if _state is None:
        raise RuntimeError("bucket arm needs setup before run/snapshot")
    return _state


def _params(a4w4, num_tokens):
    from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    table = a4w4._table
    if table is None or num_tokens > table.max_tokens:
        raise RuntimeError("bucket arm requires a served tactic for this token count")
    tactic = table.tactics.get(map_to_hybrid_bucket(num_tokens, table.max_tokens))
    if tactic is None:
        raise RuntimeError("bucket arm cannot fall back to autotuned/untuned execution")
    p = _extract_tactic_params(tactic)
    if max(p["gemm1_cluster_shape_mn"][0], p["gemm2_cluster_shape_mn"][0]) > 1:
        raise RuntimeError("bucket arm requires the served single-CTA Rubin tactic")
    return p


def setup(weights, top_k=16, bucket_size=None):
    """Allocate persistent buffers; choose 448, 224 or 112 experts per bucket.

    An explicit bucket_size takes precedence over K31_MOE2_BUCKET_EXPERTS.
    Setup performs no localization, green-context creation or cache patching.
    """
    import inspect
    import os

    import torch
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
        blockscaled_contiguous_gather_grouped_gemm_act_fusion,
    )
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
        blockscaled_contiguous_grouped_gemm_finalize_fusion,
    )
    from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
        normalize_cute_dsl_moe_activation_type,
    )
    from flashinfer.tllm_enums import ActivationType

    global _state
    if weights is not _weights or _weights is None:
        raise RuntimeError("bucket setup needs prepare_raw first")
    a4w4 = _runtime()
    table = a4w4._table
    if table is None or not table.tactics:
        raise RuntimeError("bucket setup requires the loaded served tactic table")
    size = int(os.environ.get("K31_MOE2_BUCKET_EXPERTS", "448")) if bucket_size is None else int(bucket_size)
    if size not in (448, 224, 112) or weights.num_experts % size:
        raise ValueError("bucket size must be 448, 224 or 112 and divide num_experts")
    if _state is not None:
        if _state["size"] != size or _state["top_k"] != top_k:
            raise RuntimeError("bucket setup cannot change an existing adapter configuration")
        return status()
    max_tokens = table.max_tokens
    tiles = {tactic[0] for tactic in table.tactics.values()}
    num_tiles = max(get_max_num_tiles(max_tokens, top_k, size, tile) for tile in tiles)
    permuted = max(get_max_num_permuted_tokens(max_tokens, top_k, size, tile) for tile in tiles)
    cols = a4w4._fc1_sf_cols(weights.inter)

    def new(n, dtype=torch.int32):
        return torch.empty(n, dtype=dtype, device=weights.w13.device)

    buckets = []
    for start in range(0, weights.num_experts, size):
        # The served MMA scale layout has its expert dimension at a different
        # axis from the ordinary packed weights. Reuse the base layout-aware
        # expert view helper for all six expert-indexed tensors.
        views = {
            name: a4w4._dl_narrow(getattr(weights, name), weights.num_experts, start, size)
            for name in a4w4._DL_HALF_FIELDS
        }
        ws = a4w4._Workspace(
            tile_expert=new(num_tiles),
            tile_limit=new(num_tiles),
            expanded_to_permuted=new(max_tokens * top_k),
            permuted_to_expanded=new(permuted),
            total_padded=new(1),
            non_exiting_tiles=new(1),
            fc1=new(permuted * weights.inter // 2, torch.uint8),
            fc1_sf=new(permuted * cols, torch.uint8),
        )
        buckets.append(dict(start=start, weights=views, ws=ws))
    activation, gated = normalize_cute_dsl_moe_activation_type(ActivationType.Swiglu.value)
    sig = inspect.signature(_moe_core_impl).parameters
    _state = dict(
        size=size, top_k=top_k, max_tokens=max_tokens, buckets=buckets,
        gemm1=blockscaled_contiguous_gather_grouped_gemm_act_fusion,
        gemm2=blockscaled_contiguous_grouped_gemm_finalize_fusion,
        activation=activation.value, gated=gated,
        swiglu={key: sig[key].default for key in ("swiglu_alpha", "swiglu_beta", "swiglu_limit")},
        last_shape=None,
    )
    return status()


def status():
    if _state is None:
        return dict(ready=False)
    a4w4 = _runtime()
    return dict(
        ready=True,
        bucket_experts=_state["size"],
        expert_ranges=[(b["start"], b["start"] + _state["size"]) for b in _state["buckets"]],
        schedule="quantize once; memset once; sequential sort/FC1/FC2 per expert bucket",
        weights="views of the original served tensors, no copies or conversions",
        tactics="the loaded served table, unchanged",
        workspace_bytes=sum(
            getattr(b["ws"], field).nbytes
            for b in _state["buckets"] for field in a4w4._Workspace.__struct_fields__
        ),
    )


def run(weights, x, ids, route_w, output):
    """Execute every bucket on the current full-GPU stream; never fall back."""
    import torch
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
        moe_output_memset_inplace,
        moe_sort,
    )

    st = _checked(weights)
    a4w4 = _runtime()
    num_tokens, top_k = ids.shape
    if top_k != st["top_k"] or num_tokens > st["max_tokens"]:
        raise ValueError("bucket call exceeds its setup token count/top-k")
    p = _params(a4w4, num_tokens)
    tile = p["tile_size"]
    num_tiles = get_max_num_tiles(num_tokens, top_k, st["size"], tile)
    permuted = get_max_num_permuted_tokens(num_tokens, top_k, st["size"], tile)
    cols = a4w4._fc1_sf_cols(weights.inter)
    x_fp4, x_sf = a4w4._quantize_tokens(weights, x)
    ids_i32 = ids.to(torch.int32)
    moe_output_memset_inplace(output)
    for bucket in st["buckets"]:
        ws, w = bucket["ws"], bucket["weights"]
        te, tl, _e2p, p2e, _total, nx = moe_sort(
            token_selected_experts=ids_i32,
            token_final_scales=route_w,
            num_experts=weights.num_experts,
            top_k=top_k,
            local_expert_offset=bucket["start"],
            num_local_experts=st["size"],
            tile_tokens_dim=tile,
            enable_pdl=True,
            out_tile_idx_to_expert_idx=ws.tile_expert[:num_tiles],
            out_tile_idx_to_mn_limit=ws.tile_limit[:num_tiles],
            out_expanded_idx_to_permuted_idx=ws.expanded_to_permuted[:num_tokens * top_k].view(num_tokens, top_k),
            out_permuted_idx_to_expanded_idx=ws.permuted_to_expanded[:permuted],
            out_total_num_padded_tokens=ws.total_padded,
            out_num_non_exiting_tiles=ws.non_exiting_tiles,
        )
        # moe_sort returns local expert IDs for indexing the sliced weights,
        # but p2e still indexes global (token, top-k slot) expanded routes.
        intermediate, intermediate_sf = st["gemm1"](
            a=x_fp4, b=w["w13"], a_scale=x_sf, b_scale=w["w13_sf"],
            alpha=w["w1_alpha"],
            tile_idx_to_expert_idx=te, tile_idx_to_mn_limit=tl,
            token_id_mapping=p2e, num_non_exiting_tiles=nx,
            out=ws.fc1[:permuted * weights.inter // 2].view(permuted, weights.inter // 2),
            out_scale=ws.fc1_sf[:permuted * cols].view(32, 4, permuted // 128, 4, cols // 4, 1),
            global_scale=weights.unit_scale, a_per_token_scale=None,
            c_dtype="float4_e2m1fn", a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn", sf_vec_size=a4w4._SF_VEC,
            quantize_output=True, topk=top_k,
            mma_tiler_mn=p["gemm1_mma_tiler_mn"],
            cluster_shape_mn=p["gemm1_cluster_shape_mn"],
            mma_tiler=p["gemm1_mma_tiler"], mma_inst_shape=p["gemm1_mma_inst_shape"],
            enable_pdl=True, activation_type=st["activation"],
            **st["swiglu"], situ_beta=weights.beta, situ_linear_beta=weights.lbeta,
            gated=st["gated"],
        )
        st["gemm2"](
            a=intermediate, b=w["w2"], a_scale=intermediate_sf, b_scale=w["w2_sf"],
            alpha=w["w2_alpha"], tile_idx_to_expert_idx=te,
            num_non_exiting_tiles=nx, tile_idx_to_mn_limit=tl,
            permuted_idx_to_expanded_idx=p2e,
            token_final_scales=route_w, out=output, a_per_token_scale=None,
            a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn", sf_vec_size=a4w4._SF_VEC,
            out_dtype="bfloat16", mma_tiler_mn=p["gemm2_mma_tiler_mn"],
            mma_tiler=p["gemm2_mma_tiler"], mma_inst_shape=p["gemm2_mma_inst_shape"],
            cluster_shape_mn=p["gemm2_cluster_shape_mn"],
            enable_pdl=True, use_fused_finalize=True,
        )
    st["last_shape"] = (num_tokens, top_k, tile)
    return output


def fill_fc1_sentinel():
    """Initialize diagnostic buffers before a correctness call, never in run()."""
    st = _checked(_weights)
    for bucket in st["buckets"]:
        bucket["ws"].fc1.fill_(0x5A)
        bucket["ws"].fc1_sf.fill_(0x5A)


def fc1_snapshot(weights, ids):
    """Map every bucket's valid FP4 bytes/scales back to token/top-k order."""
    import torch
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens

    st = _checked(weights)
    a4w4 = _runtime()
    num_tokens, top_k = ids.shape
    tile = _params(a4w4, num_tokens)["tile_size"]
    if st["last_shape"] != (num_tokens, top_k, tile):
        raise RuntimeError("bucket FC1 snapshot requires an immediately preceding matching run")
    permuted = get_max_num_permuted_tokens(num_tokens, top_k, st["size"], tile)
    cols = a4w4._fc1_sf_cols(weights.inter)
    routes = num_tokens * top_k
    data = torch.empty((routes, weights.inter // 2), device=ids.device, dtype=torch.uint8)
    sf = torch.empty((routes, cols), device=ids.device, dtype=torch.uint8)
    e2p = torch.empty((routes,), device=ids.device, dtype=torch.int64)
    flat_ids = ids.reshape(-1)
    if int(flat_ids.min()) < 0 or int(flat_ids.max()) >= weights.num_experts:
        raise RuntimeError("bucket FC1 snapshot saw a route outside the expert range")
    padded_rows = 0
    for index, bucket in enumerate(st["buckets"]):
        ws = bucket["ws"]
        selected = (flat_ids >= bucket["start"]) & (flat_ids < bucket["start"] + st["size"])
        mapping = ws.expanded_to_permuted[:routes].long()[selected]
        if mapping.numel() and (int(mapping.min()) < 0 or int(mapping.max()) >= permuted):
            raise RuntimeError(f"bucket {index} FC1 map is outside its buffer")
        values = ws.fc1[:permuted * weights.inter // 2].view(permuted, weights.inter // 2)
        scales = ws.fc1_sf[:permuted * cols].view(permuted // 128, cols // 4, 32, 4, 4)
        scales = scales.permute(0, 3, 2, 1, 4).reshape(permuted, cols)
        data[selected] = values[mapping]
        sf[selected] = scales[mapping]
        e2p[selected] = mapping + index * permuted
        padded_rows += int(ws.total_padded.item())
    return dict(e2p=e2p, data=data, sf=sf, padded_rows=padded_rows)
