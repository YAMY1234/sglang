# prefill-moe PMOE112.2 P2C core (11-30 PST, Claude Code; G2V loader PMOE131.1 12-01; VR200 internal; RIG ONLY until handed). DESIGN_P2C.md s1 (a)-(c), s2, s3a.
# The A4W4 MoE body with GEMM1 split into same-expert 2-CTA pair tiles (K1, stock FlashInfer kernel, tile 256, cluster (2,1)) and 128-row
# singles (K2, vendored cta_group::1 kernel with a device tile offset), over the P2C joint map; GEMM2 is the stock tile-128 finalize over the
# joint map. Launch order on one stream: moe_sort (PDL) -> p2c_maps (Triton, plain launch) -> K1 (PDL, waits) -> K2 (PDL, waits) ->
# output memset -> GEMM2 (PDL, waits). Same sequence and arguments as FlashInfer 0.7.2 _moe_core_impl (W4A4, fused finalize, sync memset)
# apart from the split GEMM1 and the joint maps.
import hashlib
import importlib
import importlib.abc
import importlib.util
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import p2c_maps as PM  # noqa: E402

# FlashInfer v0.7.2 sources the vendored pair was built from (mk_vendor.py); the image's installed copies must be these exact blobs.
SRC_BLOBS = {
    "flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion": "e34cf69e3b4c52ac1ed68dd5511243c921ad8984",
    "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion": "7ee7dae2f3db05755be977c3b53ad8f90bcd676b",
}
VEND = {
    "flashinfer.fused_moe.cute_dsl.rubin.k31_p2c_gather_kernel": os.path.join(_HERE, "k31_p2c_gather_kernel.py"),
    "flashinfer.fused_moe.cute_dsl.k31_p2c_act_fusion": os.path.join(_HERE, "k31_p2c_act_fusion.py"),
}


def git_blob(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        f = VEND.get(fullname) or G2V_VEND.get(fullname)
        return importlib.util.spec_from_file_location(fullname, f) if f else None


# G2V (PMOE114.1): the vendored v0.7.2 finalize pair (mk_vendor_g2v.py) and the installed sources it was built from.
# PMOE131.1 (12-01): each value is the tuple of accepted git blobs. The Rubin finalize may also be FlashInfer v0.7.3's file (blob 6671f68b,
# file md5 dd8e6404), the overlay HT P kits mount over a 0.7.2 image so the stock path below 8,192 rows carries #6307. Safe because the
# vendored pair imports nothing from that module (k31_g2v_finalize_kernel.py imports only cutlass / cuda; k31_g2v_finalize_fusion.py imports
# flashinfer.utils, flashinfer.cute_dsl.utils, the Blackwell kernel and the vendored Rubin kernel), the G2V kernel 962f00f6 already carries
# #6307, and 0.7.3's other change to that file (#6950: unfused mode, valid-column bound) is not on the G2V path. The finalize wrapper stays
# v0.7.2 only (0.7.3's wrapper is blob c7665547; a full 0.7.3 image also changes the act wrapper, which load_vendored refuses).
G2V_SRC_BLOBS = {
    "flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_grouped_gemm_finalize_fusion": (
        "d471b5f8ca87cf23464d0ab3a96cb5ce03e99d34",  # v0.7.2 (file md5 7d1d1b13)
        "6671f68b1e9567387448996f0e689c6386b35fc6",  # v0.7.3 (file md5 dd8e6404, the #6307 overlay)
    ),
    "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion": ("c38ab8bcc28fc8a77ceead816ddd2d8ad7fbea14",),
}
G2V_FOUND = {}  # module -> installed blob, filled by load_g2v() (units and boot logs read it)
G2V_VEND = {
    "flashinfer.fused_moe.cute_dsl.rubin.k31_g2v_finalize_kernel": os.path.join(_HERE, "k31_g2v_finalize_kernel.py"),
    "flashinfer.fused_moe.cute_dsl.k31_g2v_finalize_fusion": os.path.join(_HERE, "k31_g2v_finalize_fusion.py"),
}
_VA = None
_VF = None


def load_vendored():
    """Checks the installed stock blobs, then imports the vendored wrapper (and through it the vendored kernel) inside FlashInfer's package."""
    global _VA
    if _VA is not None:
        return _VA
    found = {}
    for name, want in SRC_BLOBS.items():
        spec = importlib.util.find_spec(name)
        got = git_blob(open(spec.origin, "rb").read())
        found[name] = got
        if got != want:
            raise RuntimeError("installed %s is blob %s, vendored from %s" % (name, got, want))
    importlib.import_module("flashinfer.fused_moe.cute_dsl.rubin")
    sys.meta_path.insert(0, _Finder())
    _VA = importlib.import_module("flashinfer.fused_moe.cute_dsl.k31_p2c_act_fusion")
    return _VA


def load_g2v():
    """G2V: checks the installed stock finalize blobs, then imports the vendored finalize wrapper (and through it the kernel)."""
    global _VF
    if _VF is not None:
        return _VF
    load_vendored()  # the finder is installed there (once)
    for name, want in G2V_SRC_BLOBS.items():
        spec = importlib.util.find_spec(name)
        got = git_blob(open(spec.origin, "rb").read())
        if got not in want:
            raise RuntimeError("installed %s is blob %s, G2V accepts %s" % (name, got, " or ".join(want)))
        G2V_FOUND[name] = got
    _VF = importlib.import_module("flashinfer.fused_moe.cute_dsl.k31_g2v_finalize_fusion")
    return _VF


def fc1_sf_cols(inter):
    return 4 * ((inter + 63) // 64)


def alloc_ws(num_tokens, top_k, num_experts, inter, device, tile=128):
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens, get_max_num_tiles
    mt = get_max_num_tiles(num_tokens, top_k, num_experts, tile)
    pm = get_max_num_permuted_tokens(num_tokens, top_k, num_experts, tile)
    assert pm == mt * tile, ("permuted rows != tiles x 128", pm, mt)
    i32 = dict(dtype=torch.int32, device=device)
    nx2 = torch.empty((2,), **i32)        # [count (moe_sort), s_start (p2c_maps)]
    maps = PM.p2c_maps_alloc(mt, device, tile)
    maps["s_start"] = nx2[1:2]
    ws = {
        "max_tiles": mt, "permuted": pm, "inter": inter,
        "tile_expert": torch.empty((mt,), **i32), "tile_limit": torch.empty((mt,), **i32),
        "e2p": torch.empty((num_tokens * top_k,), **i32), "p2e": torch.empty((pm,), **i32),
        "total_padded": torch.empty((1,), **i32), "nx2": nx2, "maps": maps,
        "fc1": torch.empty((pm * inter // 2,), dtype=torch.uint8, device=device),
        "fc1_sf": torch.empty((pm * fc1_sf_cols(inter),), dtype=torch.uint8, device=device),
    }
    return ws


def gemm1_args(w, top_k, enable_pdl):
    from flashinfer.tllm_enums import ActivationType
    return dict(b=w["w13"], b_scale=w["w13_sf"], alpha=w["w1_alpha"], global_scale=w["unit_scale"], c_dtype="float4_e2m1fn",
                a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn", sf_dtype="float8_e4m3fn", sf_vec_size=16, quantize_output=True,
                topk=top_k, enable_pdl=enable_pdl, activation_type=ActivationType.Swiglu.value, situ_beta=w["beta"],
                situ_linear_beta=w["lbeta"], gated=True)


def p2c_moe(x, x_sf, ids, wts, w, num_experts, ws, out, tS, tK1, enable_pdl=True, stop_after=None, k1_count=None, k1_plant=0,
            map_plant=0):
    """x [T, H/2] uint8 (NVFP4), x_sf [T, H/16] e4m3, ids [T, k] int32, wts [T, k] fp32 -> out [T, H] bf16 (atomic finalize into zeros).
    tS: served Rubin tactic (tile 128, cg1); tK1: the 2-CTA GEMM1 tactic part ((256, N, 256), (256, N, 128), (2, 1), raster).
    Unit hooks (default off): stop_after in {'maps', 'K1', 'K2'}; k1_count 'round' (P + 1) / 'units' (2 P); k1_plant 3 = PLANT-HANG kernel copy
    as K1; map_plant 1 / 2 = p2c_maps plants."""
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
        blockscaled_contiguous_gather_grouped_gemm_act_fusion as act_stock)
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
        blockscaled_contiguous_grouped_gemm_finalize_fusion as fin_stock)
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_output_memset_inplace, moe_sort
    from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
    VA = load_vendored()
    num_tokens, top_k = ids.shape
    p = _extract_tactic_params(tS)
    assert p["tile_size"] == 128 and tuple(p["gemm1_cluster_shape_mn"]) == (1, 1) and p["gemm1_mma_inst_shape"][0] == 128, ("tS", tS)
    k1_tiler, k1_inst, k1_cluster, k1_raster = tK1
    assert k1_inst[0] == 256 and tuple(k1_cluster) == (2, 1) and k1_tiler[0] == 256, ("tK1", tK1)
    # _moe_core_impl passes no raster flag to either GEMM (kernel default False); so do we, and a tactic that asks for raster_along_m is refused
    assert not k1_raster and not p["gemm1_raster_along_m"] and not p["gemm2_raster_along_m"], ("raster", tS, tK1)
    pm, mt = ws["permuted"], ws["max_tiles"]
    nx2, maps = ws["nx2"], ws["maps"]
    moe_sort(token_selected_experts=ids, token_final_scales=wts, num_experts=num_experts, top_k=top_k, local_expert_offset=0,
             num_local_experts=num_experts, tile_tokens_dim=128, enable_pdl=enable_pdl,
             out_tile_idx_to_expert_idx=ws["tile_expert"], out_tile_idx_to_mn_limit=ws["tile_limit"],
             out_expanded_idx_to_permuted_idx=ws["e2p"][: num_tokens * top_k].view(num_tokens, top_k),
             out_permuted_idx_to_expanded_idx=ws["p2e"], out_total_num_padded_tokens=ws["total_padded"],
             out_num_non_exiting_tiles=nx2[0:1])
    PM.p2c_maps(ws["tile_expert"], ws["tile_limit"], ws["p2e"], nx2[0:1], maps, plant=map_plant)
    if stop_after == "maps":
        return out
    inter = ws["inter"]
    fc1 = ws["fc1"][: pm * inter // 2].view(pm, inter // 2)
    cols = fc1_sf_cols(inter)
    fc1_sf = ws["fc1_sf"][: pm * cols].view(32, 4, pm // 128, 4, cols // 4, 1)
    g1 = gemm1_args(w, top_k, enable_pdl)
    k1n = maps["num_pairs"]
    if k1_count == "round":
        k1n = maps["num_pairs"] + 1
    elif k1_count == "units":
        k1n = maps["num_pairs"] * 2
    k1 = act_stock if k1_plant == 0 else VA.blockscaled_contiguous_gather_grouped_gemm_act_fusion
    k1x = {} if k1_plant == 0 else {"k31_plant": k1_plant}
    k1(a=x, a_scale=x_sf, tile_idx_to_expert_idx=maps["p_expert"], tile_idx_to_mn_limit=maps["p_limit"],
       token_id_mapping=maps["perm2exp"][:pm], num_non_exiting_tiles=k1n, out=fc1, out_scale=fc1_sf, mma_tiler_mn=(k1_tiler[0], k1_tiler[1]),
       cluster_shape_mn=tuple(k1_cluster), mma_tiler=tuple(k1_tiler), mma_inst_shape=tuple(k1_inst), **g1, **k1x)
    if stop_after == "K1":
        return out
    VA.blockscaled_contiguous_gather_grouped_gemm_act_fusion(
        a=x, a_scale=x_sf, tile_idx_to_expert_idx=maps["j_expert"], tile_idx_to_mn_limit=maps["j_limit"],
        token_id_mapping=maps["perm2exp"][:pm], num_non_exiting_tiles=nx2, out=fc1, out_scale=fc1_sf,
        mma_tiler_mn=p["gemm1_mma_tiler_mn"], cluster_shape_mn=tuple(p["gemm1_cluster_shape_mn"]),
        mma_tiler=tuple(p["gemm1_mma_tiler"]), mma_inst_shape=tuple(p["gemm1_mma_inst_shape"]), k31_tile_offset=True, **g1)
    if stop_after == "K2":
        return out
    moe_output_memset_inplace(out)
    fin_stock(a=fc1, b=w["w2"], a_scale=fc1_sf, b_scale=w["w2_sf"], alpha=w["w2_alpha"], tile_idx_to_expert_idx=maps["j_expert"],
              num_non_exiting_tiles=nx2[0:1], tile_idx_to_mn_limit=maps["j_limit"], permuted_idx_to_expanded_idx=maps["perm2exp"][:pm],
              token_final_scales=wts, out=out, a_per_token_scale=None, a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn",
              sf_dtype="float8_e4m3fn", sf_vec_size=16, out_dtype="bfloat16", mma_tiler_mn=p["gemm2_mma_tiler_mn"],
              mma_tiler=tuple(p["gemm2_mma_tiler"]), mma_inst_shape=tuple(p["gemm2_mma_inst_shape"]),
              cluster_shape_mn=tuple(p["gemm2_cluster_shape_mn"]), enable_pdl=enable_pdl, use_fused_finalize=True)
    return out


def p2c_split_gemms(x, x_sf, wts, w, ws, out, p, tK1, enable_pdl=True, g2v=False, g2v_plant=0):
    """PMOE113.1 (DIELOC composition): the P2C GEMMs only, over maps p2c_maps already wrote into ws['maps'] / ws['nx2']: K1 (pairs) ->
    K2 (singles) -> GEMM2 (atomic finalize into out). No moe_sort, no map launch and no output memset: the DIELOC die path sorts both
    expert halves and clears the output once on the main stream, then runs each half's GEMMs on its own die's stream. p = extracted
    tactic params (tile 128, cta_group::1); tK1 as in p2c_moe. Same kernel calls and arguments as p2c_moe's K1 / K2 / GEMM2.
    g2v (PMOE114.1): GEMM2 = the vendored finalize with k31_visit over ws['maps']['j_limit2'] (limits + visit); g2v_plant is unit only."""
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
        blockscaled_contiguous_gather_grouped_gemm_act_fusion as act_stock)
    from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
        blockscaled_contiguous_grouped_gemm_finalize_fusion as fin_stock)
    VA = load_vendored()
    top_k = wts.shape[1]
    assert p["tile_size"] == 128 and tuple(p["gemm1_cluster_shape_mn"]) == (1, 1) and p["gemm1_mma_inst_shape"][0] == 128, ("p", p)
    k1_tiler, k1_inst, k1_cluster, k1_raster = tK1
    assert k1_inst[0] == 256 and tuple(k1_cluster) == (2, 1) and k1_tiler[0] == 256, ("tK1", tK1)
    assert not k1_raster and not p["gemm1_raster_along_m"] and not p["gemm2_raster_along_m"], ("raster", p, tK1)
    pm, nx2, maps, inter = ws["permuted"], ws["nx2"], ws["maps"], ws["inter"]
    fc1 = ws["fc1"][: pm * inter // 2].view(pm, inter // 2)
    cols = fc1_sf_cols(inter)
    fc1_sf = ws["fc1_sf"][: pm * cols].view(32, 4, pm // 128, 4, cols // 4, 1)
    g1 = gemm1_args(w, top_k, enable_pdl)
    act_stock(a=x, a_scale=x_sf, tile_idx_to_expert_idx=maps["p_expert"], tile_idx_to_mn_limit=maps["p_limit"],
              token_id_mapping=maps["perm2exp"][:pm], num_non_exiting_tiles=maps["num_pairs"], out=fc1, out_scale=fc1_sf,
              mma_tiler_mn=(k1_tiler[0], k1_tiler[1]), cluster_shape_mn=tuple(k1_cluster), mma_tiler=tuple(k1_tiler),
              mma_inst_shape=tuple(k1_inst), **g1)
    VA.blockscaled_contiguous_gather_grouped_gemm_act_fusion(
        a=x, a_scale=x_sf, tile_idx_to_expert_idx=maps["j_expert"], tile_idx_to_mn_limit=maps["j_limit"],
        token_id_mapping=maps["perm2exp"][:pm], num_non_exiting_tiles=nx2, out=fc1, out_scale=fc1_sf,
        mma_tiler_mn=p["gemm1_mma_tiler_mn"], cluster_shape_mn=tuple(p["gemm1_cluster_shape_mn"]),
        mma_tiler=tuple(p["gemm1_mma_tiler"]), mma_inst_shape=tuple(p["gemm1_mma_inst_shape"]), k31_tile_offset=True, **g1)
    g2 = dict(a=fc1, b=w["w2"], a_scale=fc1_sf, b_scale=w["w2_sf"], alpha=w["w2_alpha"], tile_idx_to_expert_idx=maps["j_expert"],
              num_non_exiting_tiles=nx2[0:1], tile_idx_to_mn_limit=maps["j_limit"], permuted_idx_to_expanded_idx=maps["perm2exp"][:pm],
              token_final_scales=wts, out=out, a_per_token_scale=None, a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn",
              sf_dtype="float8_e4m3fn", sf_vec_size=16, out_dtype="bfloat16", mma_tiler_mn=p["gemm2_mma_tiler_mn"],
              mma_tiler=tuple(p["gemm2_mma_tiler"]), mma_inst_shape=tuple(p["gemm2_mma_inst_shape"]),
              cluster_shape_mn=tuple(p["gemm2_cluster_shape_mn"]), enable_pdl=enable_pdl, use_fused_finalize=True)
    if g2v:  # G2V: vendored finalize visiting joint tiles in stock order through jl2 = [limits | visit] (p2c_maps wrote visit)
        g2["tile_idx_to_mn_limit"] = maps["j_limit2"]
        load_g2v().blockscaled_contiguous_grouped_gemm_finalize_fusion(**g2, k31_visit=True, k31_plant=g2v_plant)
    else:
        fin_stock(**g2)
    return out
