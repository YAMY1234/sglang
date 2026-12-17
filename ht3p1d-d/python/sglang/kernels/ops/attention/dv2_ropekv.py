"""dv2 DV2R129.22 ROPEKV (12-01; Claude Code; VR200 internal; RIG ONLY until its unit and an in-situ arm pass).

SGLANG_DV2_ROPEKV=1: the DFlash draft runner's FP8 MLA forward (trtllm_mla forward_extend, cos_sin_cache branch, draft runner
only) runs RoPE + FP8 quantize + the KV-row write in ONE flashinfer launch (rope_quantize_fp8_append_paged_kv_cache, MLA mode,
page_size 1 view of the token-major pool) instead of RopeQuantize (mla_quantize_and_rope_for_fp8) + set_mla_kv_buffer.
0 or unset changes nothing; any other value raises at import.

Same q bytes as RopeQuantize (both kernels share flashinfer's rope / cast device code, pos_enc.cuh) and the same pool bytes at
every slot except slot 0: the served scatter skips loc 0 (the reserved CUDA-graph padding slot), this kernel writes it, as the
served fused fp8 decode writer (_set_kv_and_concat_q_fp8_fused) already does. Engages only where the served write is a plain
scatter (MLATokenToKVPool exactly, fp8 store, no DSA store, loc DCP-resolved / replicated / DCP size 1); otherwise it declines
(one log line a reason) and the served pair runs.

The int64 -> int32 loc cast runs once a forward and is reused by the following draft layers (keyed on the ForwardBatch object,
the loc tensor object and a rising layer id). The page tables (indptr = arange, batch index = arange, in-page position = 0) are
static int32 buffers allocated on the first eager call; a call under CUDA-graph capture before that declines.
"""

import os

import torch

_WORD = os.environ.get("SGLANG_DV2_ROPEKV", "0").strip()
if _WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_DV2_ROPEKV must be 0 or 1, got {_WORD!r}")
ENABLED = _WORD == "1"

CAP_ROWS = 1 << 17
_FP8 = torch.float8_e4m3fn
_IDX = {}
_SEEN = set()


def say(tag: str, msg: str) -> None:
    """Path proof: one line per (tag, message head) and process."""
    key = (tag, msg.split(" ")[0])
    if key in _SEEN:
        return
    _SEEN.add(key)
    print(f"DV2_ROPEKV {tag} v1 {msg} pid={os.getpid()}", flush=True)


def decline_reason(pool, attn_dcp_size: int, data_type, loc) -> str | None:
    """None when the served write for this pool is a plain scatter of fp8 rows at loc (skip loc 0)."""
    if data_type != _FP8:
        return f"data_type={data_type}"
    if loc is None:
        return "no_out_cache_loc"
    if type(pool).__name__ != "MLATokenToKVPool":
        return f"pool={type(pool).__name__}"
    if getattr(pool, "dsa_kv_cache_store_fp8", False) or getattr(pool, "use_dsa", False):
        return "dsa_pool"
    if getattr(pool, "dtype", None) != _FP8:
        return f"pool_dtype={getattr(pool, 'dtype', None)}"
    if not (
        getattr(pool, "write_loc_is_dcp_resolved", False)
        or getattr(pool, "dcp_replicated", False)
        or int(attn_dcp_size) == 1
    ):
        return f"dcp_widened_loc size={attn_dcp_size}"
    return None


def covered(q_nope, q_rope, k_nope, k_rope, positions, cos_sin_cache, kv, loc, q_out) -> str | None:
    """None when the one-launch kernel takes these tensors as the served pair does; else the reason."""
    if q_nope.dim() != 3 or q_rope.dim() != 3 or k_nope.dim() != 2 or k_rope.dim() != 2:
        return "dims"
    rows, heads, rope = q_rope.shape
    nope = q_nope.shape[-1]
    if rows == 0 or rows > CAP_ROWS:
        return f"rows={rows}"
    if q_nope.shape[:2] != (rows, heads) or tuple(k_nope.shape) != (rows, nope) or tuple(k_rope.shape) != (rows, rope):
        return "shapes"
    if any(t.dtype != torch.bfloat16 for t in (q_nope, q_rope, k_nope, k_rope)):
        return "input_dtype"
    if any(t.stride(-1) != 1 for t in (q_nope, q_rope, k_nope, k_rope)):
        return "last_dim_stride"
    if positions is None or positions.dim() != 1 or positions.shape[0] != rows or not positions.is_contiguous():
        return "positions"
    if positions.dtype not in (torch.int32, torch.int64):
        return f"positions_dtype={positions.dtype}"
    if cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous() or cos_sin_cache.shape[-1] != rope:
        return "cos_sin_cache"
    if kv.dtype != _FP8 or kv.dim() != 3 or kv.shape[1] != 1 or kv.shape[2] != nope + rope or kv.stride(-1) != 1:
        return "kv_buffer"
    if loc.dim() != 1 or loc.shape[0] != rows or loc.dtype not in (torch.int32, torch.int64) or not loc.is_contiguous():
        return "loc"
    if q_out is not None and (
        q_out.dtype != _FP8 or tuple(q_out.shape) != (rows, heads, nope + rope) or q_out.stride(-1) != 1
    ):
        return "q_out"
    return None


def static_index(rows: int, device: torch.device):
    """(indptr [rows + 1], batch index [rows], in-page position [rows]) int32 views of static buffers, or None under
    capture before the first eager allocation. Buffers are never freed or reallocated (captured graphs keep pointers)."""
    ent = _IDX.get(device)
    if ent is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ar = torch.arange(CAP_ROWS + 1, dtype=torch.int32, device=device)
        z = torch.zeros(CAP_ROWS, dtype=torch.int32, device=device)
        ent = _IDX[device] = (ar, z)
    ar, z = ent
    return ar[: rows + 1], ar[:rows], z[:rows]


def loc_int32(owner, forward_batch, layer_id: int, loc: torch.Tensor) -> torch.Tensor:
    """loc as int32, cast once a forward: reused while the ForwardBatch and loc objects are the same and the layer id rises."""
    c = getattr(owner, "_dv2_ropekv_loc", None)
    if c is not None and c[0] is forward_batch and c[2] is loc and layer_id > c[1]:
        owner._dv2_ropekv_loc = (forward_batch, layer_id, loc, c[3])
        if getattr(owner, "_dv2_l0hoist_join", None) is not None:  # dv2 L0HOIST: loc32 came from the side stream
            from sglang.kernels.ops.attention import dv2_l0hoist as _l0h

            _l0h.join(owner, "loc")
        return c[3]
    loc32 = loc if loc.dtype == torch.int32 else loc.to(torch.int32)
    owner._dv2_ropekv_loc = (forward_batch, layer_id, loc, loc32)
    return loc32


def ropekv_append(
    *, q_nope, q_rope, k_nope, k_rope, positions, cos_sin_cache, is_neox, kv, loc32, index, q_out, enable_pdl
) -> torch.Tensor:
    """One launch: q -> fp8 [rows, heads, nope + rope] (q_out or a new tensor) and the fp8 K row of each token at kv[loc]."""
    import flashinfer.rope

    rows, heads, rope = q_rope.shape
    nope = q_nope.shape[-1]
    if q_out is None:
        q_out = q_rope.new_empty(rows, heads, nope + rope, dtype=_FP8)
    indptr, bidx, inpage = index
    flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
        q_rope=q_rope,
        k_rope=k_rope,
        q_nope=q_nope,
        k_nope=k_nope,
        v=None,
        cos_sin_cache=cos_sin_cache,
        pos_ids=positions,
        paged_kv_cache=(kv[..., :nope], kv[..., nope : nope + rope]),
        kv_indices=loc32,
        kv_indptr=indptr,
        batch_indices=bidx,
        positions=inpage,
        is_neox=is_neox,
        quantize_dtype=_FP8,
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
        page_size=1,
        kv_layout="NHD",
        q_rope_out=q_out[..., nope:],
        q_nope_out=q_out[..., :nope],
        enable_pdl=enable_pdl,
    )
    return q_out
