"""K3.1 prefill routed experts as NVFP4 W4A4 on FlashInfer's CuTe DSL fused MoE (SGLANG_K31_PREFILL_MOE_A4W4).

The checkpoint's MXFP4 experts are repacked at load without changing a value: the E2M1 nibbles are kept and each
UE8M0 group-32 scale 2^e becomes two E4M3 group-16 scales 2^(e - g), with one global 2^g per expert folded into the
GEMM alphas. Tokens and the FC1 output are quantized to NVFP4 with global scale 1.0 (NVIDIA's NVFP4 R3 recipe).
"""

from __future__ import annotations

import logging
import os

import msgspec
import torch

logger = logging.getLogger(__name__)

_SF_VEC = 16
# E4M3 holds 2^b exactly for b in [-9, 8]: normals down to 2^-6, subnormals 2^-7..2^-9.
_E4M3_POW2_MIN, _E4M3_POW2_MAX = -9, 8
# CuteDSL's fused gated GEMM1 reads [up, gate] in alternating 64-row groups.
_W13_INTERLEAVE_ROWS = 64


class CuteDslA4W4Weights(msgspec.Struct, frozen=True, kw_only=True):
    # [E, 2I, H/2] packed E2M1; rows [up, gate] interleaved in 64-row groups
    w13: torch.Tensor
    w13_sf: torch.Tensor  # E4M3 group-16 scales of w13 in CuteDSL's MMA layout
    w1_alpha: torch.Tensor  # [E] fp32: 2^g of w13 (token global scale is 1.0)
    w2: torch.Tensor  # [E, H, I/2] packed E2M1
    w2_sf: torch.Tensor  # E4M3 group-16 scales of w2 in the MMA layout
    w2_alpha: torch.Tensor  # [E] fp32: 2^g of w2 (FC1 output global scale is 1.0)
    unit_scale: torch.Tensor  # [1] fp32 1.0: token quant and FC2-input global scale
    hidden: int
    inter: int
    num_experts: int
    beta: float  # SiTU gate tanh scale (gemm1_alpha)
    lbeta: float  # SiTU up tanh scale (gemm1_clamp_limit)


def _e4m3_pow2(exp: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes of 2^exp, exp in [-9, 8]."""
    normal = (exp + 7) << 3
    subnormal = torch.bitwise_left_shift(
        torch.ones_like(exp), (exp + 9).clamp(min=0, max=2)
    )
    return torch.where(exp >= -6, normal, subnormal).to(torch.uint8)


def _nvfp4_scales(
    weight: torch.Tensor, scale_ue8m0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """UE8M0 [E, N, K/32] -> (E4M3 bytes [E, N, K/16], per-expert global exponent [E]), the same block values."""
    exp = scale_ue8m0.view(torch.uint8).to(torch.int16) - 127
    g = exp.flatten(1).amax(dim=1) - _E4M3_POW2_MAX
    block = exp - g[:, None, None]
    under = block < _E4M3_POW2_MIN
    if bool(under.any()):
        # A block below the E4M3 range is exact only if all its nibbles are +-0.
        nibbles = weight.view(torch.uint8).unflatten(-1, (-1, 16))
        nonzero = ((nibbles & 0x77) != 0).any(dim=-1)
        if bool((under & nonzero).any()):
            raise ValueError(
                "MXFP4 scale span exceeds E4M3: repacking to NVFP4 would change values"
            )
        block = block.clamp(min=_E4M3_POW2_MIN)
    return _e4m3_pow2(block).repeat_interleave(2, dim=-1), g


def _up_gate_interleave_rows(inter: int, device: torch.device) -> torch.Tensor:
    """Source row per output row: checkpoint [gate, up] -> [up, gate] in alternating 64-row groups."""
    group = torch.arange(2 * inter, device=device) // _W13_INTERLEAVE_ROWS
    offset = torch.arange(2 * inter, device=device) % _W13_INTERLEAVE_ROWS
    half_row = (group // 2) * _W13_INTERLEAVE_ROWS + offset
    return torch.where(group % 2 == 0, inter + half_row, half_row)


def _mma_sf(sf: torch.Tensor, num_experts: int, m: int, k: int) -> torch.Tensor:
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    swizzled = (
        swizzle_blockscale(sf.view(torch.float8_e4m3fn))
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
    )
    return convert_sf_to_mma_layout(
        swizzled, m=m, k=k, num_groups=num_experts, sf_vec_size=_SF_VEC
    )


def prepare_weights(
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    beta: float,
    lbeta: float,
) -> CuteDslA4W4Weights:
    """Checkpoint-order MXFP4 experts (w13 rows: gate [0, I), up [I, 2I)) -> this path's NVFP4 layout."""
    e, two_i, half_h = w13.shape
    inter, hidden = two_i // 2, half_h * 2
    if inter % _W13_INTERLEAVE_ROWS or tuple(w2.shape) != (e, hidden, inter // 2):
        raise ValueError(
            f"unsupported MoE shape: w13 {tuple(w13.shape)}, w2 {tuple(w2.shape)}"
        )
    sf13, g13 = _nvfp4_scales(w13, s13)
    sf2, g2 = _nvfp4_scales(w2, s2)
    rows = _up_gate_interleave_rows(inter, w13.device)
    weights = CuteDslA4W4Weights(
        w13=w13.view(torch.uint8).index_select(1, rows),
        w13_sf=_mma_sf(sf13.index_select(1, rows), e, two_i, hidden),
        w1_alpha=torch.exp2(g13.to(torch.float32)),
        w2=w2.view(torch.uint8).contiguous(),
        w2_sf=_mma_sf(sf2, e, hidden, inter),
        w2_alpha=torch.exp2(g2.to(torch.float32)),
        unit_scale=torch.ones(1, dtype=torch.float32, device=w13.device),
        hidden=hidden,
        inter=inter,
        num_experts=e,
        beta=float(beta),
        lbeta=float(lbeta),
    )
    return _dl_localize(weights) if _DL is not None else weights


class _TacticTable(msgspec.Struct, frozen=True, kw_only=True):
    max_tokens: int  # largest tuned bucket; larger calls take the tuner's own lookup
    tactics: dict  # tuning bucket -> (tile_size, gemm1 tactic, gemm2 tactic)


class _Workspace(msgspec.Struct, frozen=True, kw_only=True):
    # moe_sort outputs and the NVFP4 FC1 output, flat, sized for max_tokens at the largest tile; one per process
    tile_expert: torch.Tensor
    tile_limit: torch.Tensor
    expanded_to_permuted: torch.Tensor
    permuted_to_expanded: torch.Tensor
    total_padded: torch.Tensor
    non_exiting_tiles: torch.Tensor
    fc1: torch.Tensor
    fc1_sf: torch.Tensor


_table: _TacticTable | None = None
_workspace: _Workspace | None = None

# K31PF_A4W4_TACTIC (K3.1 prefill-moe): pin one FlashInfer Rubin MoE tactic for tuned buckets >= min rows: 'tile,n1,n2[@min rows]';
# unset / '0' = off (default). Applied to the tuned table before the workspaces and the die-path warm-up read it.
_PIN_ENV = "K31PF_A4W4_TACTIC"
_pin = None  # (tactic, min_rows) once ensure_tuned has applied the word
_pin_calls = 0


def _parse_pin(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return None
    body, _, rows = value.partition("@")
    tile, n1, n2 = (int(v) for v in body.split(","))
    tactic = (
        tile,
        ((tile, n1, 256), (128, n1, 128), (1, 1), False),
        ((tile, n2, 256), (128, n2, 128), (1, 1), False),
    )
    from flashinfer.fused_moe.cute_dsl.tuner import ALL_RUBIN_MOE_TACTICS

    if tactic not in ALL_RUBIN_MOE_TACTICS:
        raise ValueError(f"{_PIN_ENV}={value!r}: {tactic!r} is not a FlashInfer Rubin MoE tactic")
    return tactic, int(rows or 0)


def _pin_table(table, tactic, min_rows: int):
    return _TacticTable(
        max_tokens=table.max_tokens,
        tactics={b: (tactic if b >= min_rows else t) for b, t in table.tactics.items()},
    )


def _note_pin_call(num_tokens: int) -> None:
    global _pin_calls
    _pin_calls += 1
    if _pin_calls <= 3 or (_pin_calls & (_pin_calls - 1)) == 0:
        logger.info("K31PF_A4W4_TACTIC run tile=%d rows=%d calls=%d", _pin[0][0], num_tokens, _pin_calls)


# K31PF_A4W4_P2C (K3.1 prefill-moe, composed with K31PF_A4W4_DIELOC): same-expert 2-CTA pair tiles for GEMM1 inside the die path.
# '1' = on from 8,192 tokens, '1@<rows>' = on from <rows> tokens; unset / '0' = off (default). Only the tile-128 cta_group::1 tactic
# is split, and only on die-path calls; every other call runs unchanged. The P2C files sit next to this module.
_P2C_ENV = "K31PF_A4W4_P2C"
_P2C_MIN_ROWS_DEFAULT = 8192
_p2c_min_rows = None
_p2c_dl_ws = None  # [half 0, half 1] P2C map workspaces once the die path is on
_p2c_dl_calls = 0
# K31PF_A4W4_P2C_G2V (K3.1 prefill-moe PMOE114.1, needs K31PF_A4W4_P2C): '1' = P2C's GEMM2 visits the joint tiles in stock (expert)
# order (vendored finalize + p2c_maps visit map), so a split expert's w2 is read once (g2o: joint order 10.5-11.6 % slower GEMM2).
# Unset / other = off (default): P2C's GEMM2 is the stock finalize over the joint order.
_G2V_ENV = "K31PF_A4W4_P2C_G2V"
_g2v = False
# K31PF_A4W4_G2V_NPASS (12-13, needs K31PF_A4W4_P2C_G2V=1): an integer W >= 1 = G2V's finalize walks the output in column passes of
# W 256-column N-tiles (k31_npass in k31_g2v_finalize_kernel.py), so its BF16 atomic adds land in an L2-sized window (W 4: 67 MB at
# 32K rows) instead of the whole output. Same products and adds; only their order into an output element changes.
# Unset / "" / "0" = off (default): stock order, every path unchanged.
_G2V_NPASS_ENV = "K31PF_A4W4_G2V_NPASS"
_g2v_npass = 0
# K31PF_A4W4_G2V_EPF (12-13, needs K31PF_A4W4_P2C_G2V=1): '1' = G2V's finalize epilogue keeps each row's token and router weight in
# registers and loads the next unit's while the current unit's bulk reductions drain (k31_epf), instead of two dependent global
# loads after the accumulator wait and a third before the reduction. Same values and operations.
# Unset / other = off (default): stock epilogue, every path unchanged.
_G2V_EPF_ENV = "K31PF_A4W4_G2V_EPF"
_g2v_epf = False
# K31PF_A4W4_K1_SITU_FOLD (12-13, needs K31PF_A4W4_P2C): K1 (the P2C pairs GEMM1) runs through the vendored copy of the stock act
# kernel with its SiTU epilogue's exact folds (k31_situ_fold in k31_p2c_gather_kernel.py): '1' = the gate tanh step as one fused
# multiply-add (its product by 2 * beta is exact for beta 4); '2' = also the gate tanh exponent as one multiply (equal to the stock
# two whenever |g| >= 2^-124). Unset / "" / "0" = off (default): the stock act kernel, every path unchanged.
_K1_SITU_FOLD_ENV = "K31PF_A4W4_K1_SITU_FOLD"
_k1_situ_fold = 0
# K31PF_A4W4_K1_SPLIT_SYNC (12-14, needs K31PF_A4W4_P2C): '1' = K1 (the P2C pairs GEMM1) runs through the vendored act kernel with
# k31_split_sync: its epilogue C store meets on split full/free named barriers instead of two full-warpgroup barriers per subtile,
# and its gather-SFA warps read each row's token id once per tile instead of once per k-tile. Same loads, math, stores and store
# order (bitwise). Unset / "" / "0" = off (default): every path unchanged.
_K1_SPLIT_SYNC_ENV = "K31PF_A4W4_K1_SPLIT_SYNC"
_k1_split_sync = False
# K1 ingress diagnostic (12-15): set by a microbenchmark that assigns these module attributes; no environment word reads them one by
# one, so a served process reaches them only through K31PF_A4W4_K1_TMA_SPLIT=1 (below: the measured TMA form, all at once).
# _k1_a_path "tma" = K1 (the P2C pairs GEMM1) loads A with the vendored kernel's TMA gather4 path; _k1_epi_floor 1 = K1's epilogue
# only loads and releases the accumulator (fc1 is NOT written: every output of the call is invalid). Defaults "cpasync" / 0 = every
# path unchanged.
_k1_a_path = "cpasync"
_k1_epi_floor = 0
# K1 L2 multicast diagnostic (12-16): set only by a microbenchmark, like the two above. 2 = K1 runs at cluster (2, 2): the two
# N-tile CTA pairs of a cluster share their A rows through one TMA gather4 multicast load (needs _k1_a_path "tma"; p2c_core
# refuses any other A path). Default 1 = cluster (2, 1), every path unchanged.
_k1_cluster_n = 1
# Die partition co-scheduling for that diagnostic (12-16): set only by a microbenchmark, like the words above. The die green contexts
# are split with coscheduledSmCount _dl_cos: a green context co-schedules SMs only in groups of that size, so it can place clusters
# of at most _dl_cos CTAs (cluster (2, 2) needs 4). Above 2, each partition is also probed for clusters of 2 and _dl_cos CTAs
# (_dl_cluster_probe), the engage refuses when a die cannot hold one, and the persistent grids of those cluster sizes are the
# probed counts. Default 2 = every path unchanged.
_dl_cos = 2
# K1 accumulator decouple diagnostic (12-18): set only by a microbenchmark, like the words above. 1 = K1's accumulator pipeline
# has two barrier stages over its two overlapping TMEM slots: its MMA no longer waits for the previous tile's epilogue (the
# tensor pipe does not drain at tile boundaries), and K1's outputs are INVALID (needs _k1_a_path "tma"). Default 0 = unchanged.
_k1_acc_decouple = 0
# K1 A-issue split / token-id hoist diagnostic (12-19): set only by a microbenchmark, like the words above. _k1_a_split 1 = at cluster
# (2, 2) every CTA issues half of the A rows multicast to its N peer; _k1_tok_hoist D > 0 = the gather-A warps build the next tile's
# row ids one tile ahead (from k-tile k_tile_cnt - D). Outputs bitwise unchanged; both need _k1_a_path "tma". Default 0 = unchanged.
_k1_a_split = 0
_k1_tok_hoist = 0
# K1 SFA TMA / second epilogue warpgroup diagnostic (12-20): set only by a microbenchmark, like the words above. _k1_sfa_tma 1 = K1's
# A scale factors are gathered into the permuted order before the launch and loaded by TMA (no SFA gather or transform warps);
# _k1_epi_wg2 1 (needs _k1_sfa_tma) = a second epilogue warpgroup. Valid rows bitwise unchanged; need _k1_a_path "tma". Default 0.
_k1_sfa_tma = 0
_k1_epi_wg2 = 0
# K1 SFA producer write (12-20, diagnostic only, set by a microbenchmark like the words above; needs _k1_sfa_tma): 1 = the permuted
# atom-layout SFA K1 loads by TMA is written by one kernel over the P2C pair rows only (p2c_maps.p2c_sfa_atom, on the die stream
# before K1), instead of the act wrapper's torch pre-gather over every workspace row. Same bytes on every row K1 reads. Default 0.
_k1_sfa_producer = 0
# K31PF_A4W4_K1_TMA_SPLIT (12-20, needs K31PF_A4W4_DIELOC and K31PF_A4W4_P2C): '1' = K1 (the P2C pairs GEMM1) serves the TMA form
# the words above describe, all of them at once: A by TMA gather4 at cluster (2, 2) on die partitions co-scheduled in groups of 4
# (_dl_cos 4), each CTA issuing half of the A rows multicast to its N peer, the row ids built one tile ahead (4), A's scale factors
# written once over the pair rows by p2c_maps.p2c_sfa_atom and loaded by TMA, and a second epilogue warpgroup. The same scale
# factors, MMAs and per-subtile math: K1's valid rows are bitwise unchanged. It takes no K31PF_A4W4_K1_SITU_FOLD or
# K31PF_A4W4_K1_SPLIT_SYNC (the TMA form is the plain K1). Unset / "" / "0" = off (default): every path unchanged.
_K1_TMA_SPLIT_ENV = "K31PF_A4W4_K1_TMA_SPLIT"
_k1_tma_split = False
_k1_diag_logged = False
_k1_decouple_logged = False
_k1_diag_forms = set()


def _parse_g2v_npass(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return 0
    n = int(value)
    if n < 1:
        raise ValueError(f"{_G2V_NPASS_ENV}={value!r}: expected an integer >= 1 (N-tiles per pass) or unset")
    return n


def _parse_k1_situ_fold(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return 0
    if value not in ("1", "2"):
        raise ValueError(f"{_K1_SITU_FOLD_ENV}={value!r}: expected 1, 2 or unset")
    return int(value)


def _parse_k1_split_sync(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{_K1_SPLIT_SYNC_ENV}={value!r}: expected 1 or unset")
    return True


def _parse_k1_tma_split(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{_K1_TMA_SPLIT_ENV}={value!r}: expected 1 or unset")
    return True


def _k1_tma_split_engage() -> None:
    """K31PF_A4W4_K1_TMA_SPLIT=1: set K1's TMA-form words before the die path engages (the green contexts take _dl_cos)."""
    global _k1_tma_split, _k1_a_path, _k1_cluster_n, _dl_cos, _k1_a_split, _k1_tok_hoist, _k1_sfa_tma, _k1_epi_wg2, _k1_sfa_producer
    if _p2c_min_rows is None or _DL is None:
        logger.warning("K31PF_A4W4_K1_TMA_SPLIT=1 is inert: it needs K31PF_A4W4_DIELOC and K31PF_A4W4_P2C")
        return
    if _k1_situ_fold or _k1_split_sync:
        raise ValueError("K31PF_A4W4_K1_TMA_SPLIT=1 takes no K31PF_A4W4_K1_SITU_FOLD or K31PF_A4W4_K1_SPLIT_SYNC: the TMA form is "
                         "the plain K1")
    _k1_tma_split = True
    _k1_a_path, _k1_cluster_n, _dl_cos = "tma", 2, 4
    _k1_a_split, _k1_tok_hoist, _k1_sfa_tma, _k1_epi_wg2, _k1_sfa_producer = 1, 4, 1, 1, 1
    logger.info("K31PF_A4W4_K1_TMA_SPLIT on: a_path=%s cluster=(2,%d) cos=%d a_split=%d tok_hoist=%d sfa_tma=%d epi_wg2=%d "
                "sfa_producer=%d", _k1_a_path, _k1_cluster_n, _dl_cos, _k1_a_split, _k1_tok_hoist, _k1_sfa_tma, _k1_epi_wg2,
                _k1_sfa_producer)


def _k1_diag_note() -> None:
    """Once a process: the K1 ingress diagnostic is on (a microbenchmark set _k1_a_path / _k1_epi_floor / _k1_cluster_n); the
    accumulator decouple form (_k1_acc_decouple) logs once more, the first time it runs; with the A-issue split or the token-id
    hoist (_k1_a_split / _k1_tok_hoist), or the SFA TMA / second epilogue warpgroup (_k1_sfa_tma / _k1_epi_wg2) set, once for each
    distinct form."""
    global _k1_diag_logged, _k1_decouple_logged
    if _k1_sfa_tma or _k1_epi_wg2:
        form = (_k1_a_path, _k1_epi_floor, _k1_cluster_n, _k1_acc_decouple, _k1_a_split, _k1_tok_hoist, _k1_sfa_tma, _k1_epi_wg2)
        if _k1_sfa_producer:  # the SFA producer write: one more element, so the pre-gather and producer forms log apart
            form = form + (_k1_sfa_producer,)
        if form in _k1_diag_forms:
            return
        _k1_diag_forms.add(form)
        _k1_diag_logged = True
        logger.warning("K1 ingress diagnostic on: a_path=%s epi_floor=%d cluster=(2,%d) acc_decouple=%d a_split=%d tok_hoist=%d "
                       "sfa_tma=%d epi_wg2=%d%s%s", *form[:8], " sfa_producer=%d" % form[8] if len(form) > 8 else "",
                       " (fc1 not written: call outputs invalid)" if _k1_epi_floor else "")
        return
    if _k1_a_split or _k1_tok_hoist:
        form = (_k1_a_path, _k1_epi_floor, _k1_cluster_n, _k1_acc_decouple, _k1_a_split, _k1_tok_hoist)
        if form in _k1_diag_forms:
            return
        _k1_diag_forms.add(form)
        _k1_diag_logged = True
        logger.warning("K1 ingress diagnostic on: a_path=%s epi_floor=%d cluster=(2,%d) acc_decouple=%d a_split=%d tok_hoist=%d%s",
                       *form, " (fc1 not written: call outputs invalid)" if _k1_epi_floor else (
                           " (call outputs invalid)" if _k1_acc_decouple else ""))
        return
    if _k1_acc_decouple:
        if _k1_decouple_logged:
            return
        _k1_decouple_logged = True
    elif _k1_diag_logged or not (_k1_a_path != "cpasync" or _k1_epi_floor or _k1_cluster_n != 1):
        return
    else:
        _k1_diag_logged = True
    logger.warning("K1 ingress diagnostic on: a_path=%s epi_floor=%d cluster=(2,%d) acc_decouple=%d%s", _k1_a_path, _k1_epi_floor,
                   _k1_cluster_n, _k1_acc_decouple,
                   " (fc1 not written: call outputs invalid)" if _k1_epi_floor else (" (call outputs invalid)" if _k1_acc_decouple else ""))


def _parse_p2c(value):
    value = (value or "").strip()
    if value in ("", "0"):
        return None
    on, _, rows = value.partition("@")
    if on != "1":
        raise ValueError(f"{_P2C_ENV}={value!r}: expected '1' or '1@<min rows>'")
    return int(rows) if rows else _P2C_MIN_ROWS_DEFAULT


def _p2c_core():
    from . import p2c_core  # the P2C files sit next to this module

    return p2c_core


def _p2c_tactic_ok(p) -> bool:
    return p["tile_size"] == 128 and tuple(p["gemm1_cluster_shape_mn"]) == (1, 1) and p["gemm1_mma_inst_shape"][0] == 128


def _p2c_dl_ok(p, num_tokens, top_k, num_experts) -> bool:
    if _p2c_dl_ws is None or num_tokens < _p2c_min_rows or not _p2c_tactic_ok(p):
        return False
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

    return get_max_num_tiles(num_tokens, top_k, num_experts, 128) <= _p2c_dl_ws[0]["tiles"]


def _quantize_tokens(weights: CuteDslA4W4Weights, x: torch.Tensor):
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    num_tokens = x.shape[0]
    x_fp4, x_sf = fp4_quantize(
        x, weights.unit_scale, sf_vec_size=_SF_VEC, is_sf_swizzled_layout=False
    )
    return x_fp4.reshape(num_tokens, weights.hidden // 2), x_sf.view(
        torch.float8_e4m3fn
    ).reshape(num_tokens, weights.hidden // _SF_VEC)


def _run_tuned(
    weights: CuteDslA4W4Weights,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    output: torch.Tensor,
) -> torch.Tensor:
    """FlashInfer's functional API: per call it builds a runner, looks the tactic up and allocates its buffers."""
    from flashinfer import cute_dsl_fused_moe
    from flashinfer.tllm_enums import ActivationType

    x_fp4, x_sf = _quantize_tokens(weights, x)
    return cute_dsl_fused_moe(
        x_fp4,
        x_sf,
        topk_ids.to(torch.int32),
        topk_weights,
        weights.w13,
        weights.w13_sf,
        weights.w1_alpha,
        weights.unit_scale,
        weights.w2,
        weights.w2_sf,
        weights.w2_alpha,
        num_experts=weights.num_experts,
        top_k=topk_ids.shape[1],
        moe_output=output,
        activation_type=ActivationType.Swiglu.value,
        situ_beta=weights.beta,
        situ_linear_beta=weights.lbeta,
        quant_mode="w4a4",
    )


def _get_workspace(weights: CuteDslA4W4Weights, top_k: int) -> _Workspace:
    """Allocated by ensure_tuned at load, before the KV pool is sized, so the pool sizing accounts for it."""
    global _workspace
    if _workspace is None:
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            get_max_num_permuted_tokens,
            get_max_num_tiles,
        )

        assert _table is not None
        e, t = weights.num_experts, _table.max_tokens
        tiles = {s for s, _, _ in _table.tactics.values()}
        num_tiles = max(get_max_num_tiles(t, top_k, e, s) for s in tiles)
        permuted = max(get_max_num_permuted_tokens(t, top_k, e, s) for s in tiles)
        new = lambda n, dtype=torch.int32: torch.empty(
            n, dtype=dtype, device=weights.w13.device
        )
        _workspace = _Workspace(
            tile_expert=new(num_tiles),
            tile_limit=new(num_tiles),
            expanded_to_permuted=new(t * top_k),
            permuted_to_expanded=new(permuted),
            total_padded=new(1),
            non_exiting_tiles=new(1),
            fc1=new(permuted * weights.inter // 2, torch.uint8),
            fc1_sf=new(permuted * _fc1_sf_cols(weights.inter), torch.uint8),
        )
    return _workspace


def _fc1_sf_cols(inter: int) -> int:
    # FlashInfer's FC1 scale atom: 4 rows x 4 scales (64 columns) per 128-row tile column
    return 4 * ((inter + 4 * _SF_VEC - 1) // (4 * _SF_VEC))


# SGLANG_K31_PREFILL_A4W4_STAMPS=N (default 0 = off): CUDA events around every run() call outside graph
# capture, resolved by Event.query only (no sync), logged as p50/p90 ms with p50 rows every N calls.
_STAMPS_ENV = "SGLANG_K31_PREFILL_A4W4_STAMPS"
_stamps = None


class _A4W4Stamps:
    _MAX_PENDING = 512

    def __init__(self, every: int):
        self.every = every
        self.pending = []
        self.free = []
        self.ms = []
        self.rows = []
        self.skipped = 0
        logger.info("A4W4 prefill stamps ON: CUDA events per call, p50/p90 every %d calls", every)

    def begin(self):
        self._drain()
        if len(self.pending) >= self._MAX_PENDING:
            self.skipped += 1
            return None
        pair = self.free.pop() if self.free else (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        pair[0].record()
        return pair

    def end(self, pair, rows: int) -> None:
        pair[1].record()
        self.pending.append((pair, rows))

    def _drain(self) -> None:
        while self.pending and self.pending[0][0][1].query():
            (start, stop), rows = self.pending.pop(0)
            self.ms.append(start.elapsed_time(stop))
            self.rows.append(rows)
            self.free.append((start, stop))
            if len(self.ms) >= self.every:
                ms, rows_sorted = sorted(self.ms), sorted(self.rows)
                logger.info(
                    "A4W4 prefill stamps: calls=%d rows p50 %d: %.3f/%.3f ms p50/p90 (skipped %d)",
                    len(ms),
                    rows_sorted[len(rows_sorted) // 2],
                    ms[len(ms) // 2],
                    ms[min(len(ms) - 1, (len(ms) * 9) // 10)],
                    self.skipped,
                )
                self.ms, self.rows = [], []


def run(
    weights: CuteDslA4W4Weights,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    output: torch.Tensor,
) -> torch.Tensor:
    global _stamps
    if _stamps is None:
        every = int(os.environ.get(_STAMPS_ENV, "0") or "0")
        _stamps = _A4W4Stamps(every) if every > 0 and x.is_cuda else False
    if _stamps is False or torch.cuda.is_current_stream_capturing():
        return _run(weights, x, topk_ids, topk_weights, output=output)
    pair = _stamps.begin()
    out = _run(weights, x, topk_ids, topk_weights, output=output)
    if pair is not None:
        _stamps.end(pair, int(topk_ids.shape[0]))
    return out


def _run(
    weights: CuteDslA4W4Weights,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    output: torch.Tensor,
) -> torch.Tensor:
    """Routed experts for BF16 tokens x [T, H] into output [T, H] (BF16; the finalize adds with atomics).

    The same kernels and tactic as FlashInfer's functional API, minus its per-call host work: the tactic comes from
    the table resolved after tuning, and moe_sort / FC1 write into views of one persistent workspace."""
    from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
    )
    from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket
    from flashinfer.tllm_enums import ActivationType

    num_tokens, top_k = topk_ids.shape
    tactic = None
    if _table is not None and num_tokens <= _table.max_tokens:
        tactic = _table.tactics.get(map_to_hybrid_bucket(num_tokens, _table.max_tokens))
    if tactic is None:
        return _run_tuned(weights, x, topk_ids, topk_weights, output=output)
    if _pin is not None and tactic == _pin[0]:
        _note_pin_call(num_tokens)
    p = _extract_tactic_params(tactic)
    tile, e = p["tile_size"], weights.num_experts
    ws = _get_workspace(weights, top_k)
    if _DL is not None and _dl_split_ok(weights, num_tokens):
        return _dl_run(weights, x, topk_ids, topk_weights, output, p, ws, p2c=_p2c_dl_ok(p, num_tokens, top_k, e))
    num_tiles = get_max_num_tiles(num_tokens, top_k, e, tile)
    permuted = get_max_num_permuted_tokens(num_tokens, top_k, e, tile)
    x_fp4, x_sf = _quantize_tokens(weights, x)
    return _moe_core_impl(
        x=x_fp4,
        x_sf=x_sf,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        w1_weight=weights.w13,
        w1_weight_sf=weights.w13_sf,
        w1_alpha=weights.w1_alpha,
        fc2_input_scale=weights.unit_scale,
        w2_weight=weights.w2,
        w2_weight_sf=weights.w2_sf,
        w2_alpha=weights.w2_alpha,
        num_experts=e,
        top_k=top_k,
        num_local_experts=e,
        tile_size=tile,
        gemm1_mma_tiler_mn=p["gemm1_mma_tiler_mn"],
        gemm1_cluster_shape_mn=p["gemm1_cluster_shape_mn"],
        gemm2_mma_tiler_mn=p["gemm2_mma_tiler_mn"],
        gemm2_cluster_shape_mn=p["gemm2_cluster_shape_mn"],
        gemm1_mma_tiler=p["gemm1_mma_tiler"],
        gemm1_mma_inst_shape=p["gemm1_mma_inst_shape"],
        gemm2_mma_tiler=p["gemm2_mma_tiler"],
        gemm2_mma_inst_shape=p["gemm2_mma_inst_shape"],
        moe_sort_buffers=dict(
            out_tile_idx_to_expert_idx=ws.tile_expert[:num_tiles],
            out_tile_idx_to_mn_limit=ws.tile_limit[:num_tiles],
            out_expanded_idx_to_permuted_idx=ws.expanded_to_permuted[
                : num_tokens * top_k
            ].view(num_tokens, top_k),
            out_permuted_idx_to_expanded_idx=ws.permuted_to_expanded[:permuted],
            out_total_num_padded_tokens=ws.total_padded,
            out_num_non_exiting_tiles=ws.non_exiting_tiles,
        ),
        gemm1_out=ws.fc1[: permuted * weights.inter // 2].view(
            permuted, weights.inter // 2
        ),
        gemm1_out_scale=ws.fc1_sf[: permuted * _fc1_sf_cols(weights.inter)].view(
            32, 4, permuted // 128, 4, _fc1_sf_cols(weights.inter) // 4, 1
        ),
        moe_output=output,
        output_dtype=torch.bfloat16,
        # The output memset stays on this stream: FlashInfer's aux stream comes from torch's round-robin stream
        # pool, so in a server it can alias a busy stream whose queued work would then gate GEMM2.
        use_async_memset=False,
        use_fused_finalize=True,
        enable_pdl=True,
        activation_type=ActivationType.Swiglu.value,
        situ_beta=weights.beta,
        situ_linear_beta=weights.lbeta,
    )


def _resolve_tactics(op_name: str, max_tokens: int) -> _TacticTable:
    """The tuner's winners for this op, by token bucket (they are shared by every layer of the process)."""
    from flashinfer.autotuner import AutoTuner

    tactics = {
        key.nearest_profile[0][0]: value[0]
        for key, value in AutoTuner.get().profiling_cache.items()
        if key.custom_op == op_name and value[0] != -1
    }
    return _TacticTable(max_tokens=max(tactics, default=0), tactics=tactics)


_tuned_max_tokens = 0


def ensure_tuned(weights: CuteDslA4W4Weights, *, top_k: int, max_tokens: int) -> None:
    """Tune the kernel tactics for every token bucket up to max_tokens once per process (all layers share them);
    the default tactic is far slower at prefill sizes and the K3 model has no EXTEND autotune pass."""
    global _tuned_max_tokens, _table, _p2c_min_rows, _pin, _g2v, _g2v_npass, _g2v_epf, _k1_situ_fold, _k1_split_sync
    if max_tokens <= _tuned_max_tokens:
        return
    from flashinfer.autotuner import autotune as fi_autotune

    device = weights.w13.device
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(
        max_tokens, weights.hidden, device=device, dtype=torch.bfloat16, generator=gen
    )
    ids = (
        torch.rand(max_tokens, weights.num_experts, device=device, generator=gen)
        .topk(top_k, dim=1)
        .indices
    )
    w = torch.full((max_tokens, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
    out = torch.empty(max_tokens, weights.hidden, device=device, dtype=torch.bfloat16)
    with fi_autotune(True):
        _run_tuned(weights, x, ids, w, output=out)
    torch.cuda.synchronize(device)
    del x, ids, w, out
    _tuned_max_tokens = max_tokens
    _table = _resolve_tactics("CuteDslFusedMoE::run_moe_w4a4::Situ", max_tokens)
    _pin = _parse_pin(os.environ.get(_PIN_ENV))
    if _pin is not None:
        # before _get_workspace and the die-path engage below, so the workspaces and the warm-up use the pinned tile
        _table = _pin_table(_table, *_pin)
        logger.info(
            "K31PF_A4W4_TACTIC on tactic=%s min_rows=%d buckets=%s",
            _pin[0], _pin[1], sorted(b for b, t in _table.tactics.items() if t == _pin[0]),
        )
    _p2c_min_rows = _parse_p2c(os.environ.get(_P2C_ENV))
    _g2v = _p2c_min_rows is not None and os.environ.get(_G2V_ENV, "").strip() == "1"
    _g2v_npass = _parse_g2v_npass(os.environ.get(_G2V_NPASS_ENV))
    if _g2v_npass:
        if _g2v:
            logger.info("K31PF_A4W4_G2V_NPASS on n_tiles_per_pass=%d", _g2v_npass)
        else:
            logger.warning("K31PF_A4W4_G2V_NPASS=%d is inert: it needs K31PF_A4W4_P2C and K31PF_A4W4_P2C_G2V=1", _g2v_npass)
            _g2v_npass = 0
    _g2v_epf = os.environ.get(_G2V_EPF_ENV, "").strip() == "1"
    if _g2v_epf:
        if _g2v:
            logger.info("K31PF_A4W4_G2V_EPF on")
        else:
            logger.warning("K31PF_A4W4_G2V_EPF=1 is inert: it needs K31PF_A4W4_P2C and K31PF_A4W4_P2C_G2V=1")
            _g2v_epf = False
    _k1_situ_fold = _parse_k1_situ_fold(os.environ.get(_K1_SITU_FOLD_ENV))
    if _k1_situ_fold:
        if _p2c_min_rows is not None:
            logger.info("K31PF_A4W4_K1_SITU_FOLD on level=%d", _k1_situ_fold)
        else:
            logger.warning("K31PF_A4W4_K1_SITU_FOLD=%d is inert: it needs K31PF_A4W4_P2C", _k1_situ_fold)
            _k1_situ_fold = 0
    _k1_split_sync = _parse_k1_split_sync(os.environ.get(_K1_SPLIT_SYNC_ENV))
    if _k1_split_sync:
        if _p2c_min_rows is not None:
            logger.info("K31PF_A4W4_K1_SPLIT_SYNC on")
        else:
            logger.warning("K31PF_A4W4_K1_SPLIT_SYNC=1 is inert: it needs K31PF_A4W4_P2C")
            _k1_split_sync = False
    if _parse_k1_tma_split(os.environ.get(_K1_TMA_SPLIT_ENV)):
        _k1_tma_split_engage()
    workspace_bytes = 0
    if _table.tactics:
        ws = _get_workspace(weights, top_k)
        workspace_bytes = sum(
            getattr(ws, f).nbytes for f in _Workspace.__struct_fields__
        )
    logger.info(
        "SGLANG_K31_PREFILL_MOE_A4W4: tuned the CuTe DSL MoE up to %d tokens; "
        "%d bucket tactics up to %d tokens resolved for the direct path; "
        "workspace %.3f GB",
        max_tokens,
        len(_table.tactics),
        _table.max_tokens,
        workspace_bytes / 1e9,
    )
    if _DL is not None:
        _dl_engage(weights, top_k)
        _p2c_dl_engage(weights, top_k)


# ---------------------------------------------------------------------------------------------------------------------
# K31PF_A4W4_DIELOC: die-local expert weights for this path on a GPU with two locality domains (VR200).
# Word: unset, "" or "0" -> off: nothing below runs and the file behaves as before. "1" -> on for calls of >= 8192 tokens;
# an integer N >= 2 -> on for calls of >= N tokens.
# On:
# - prepare_weights homes experts [0, E/2) of w13 / w13_sf / w2 / w2_sf on locality domain 0 and [E/2, E) on domain 1. Each
#   tensor is one virtual range stitched from two localized cuMemCreate allocations, so the full tensors, the parameters the
#   caller keeps and every other path (autotune, untuned sizes) are unchanged.
# - Memory: one layer at a time. Before a layer's allocations the caching allocator's free blocks go back to the driver
#   (cuMemCreate cannot use them); when that frees memory, the next cuMemCreate waits _DL_SCRUB_WAIT_S, because freed
#   memory is not reusable by a localized allocation right away and one created at once left device memory held outside
#   torch for the life of the process. The copy checks read the bytes in 32 MiB chunks, so the word adds no transient
#   beyond the layer's own localized copy; the caller then drops the layer's ordinary copy.
# - ensure_tuned (once a process) creates one green context per domain (cuDevSmResourceSplit, LD flag + BACKFILL, half the SMs
#   each), checks the two partitions on their SM ids, adds a second sort / FC1 workspace and compiles the per-partition kernels.
# - run() splits a tuned call into two half-expert calls (FlashInfer's EP offset): token quantize, output memset and both halves'
#   moe_sort on the current stream (the routing kernel is a whole-GPU cooperative launch), then each half's GEMM1 + GEMM2 on its
#   own die's green stream with the persistent grid sized for the partition, adding atomically into the one output; events fork
#   and join the streams. Calls below the row threshold, untuned sizes, CUDA graph capture and declined setups take the code
#   above on the same weights.
# - Decline: the first failure frees what that layer's attempt allocated, returns that layer's ordinary weights and turns
#   the split off for the process (the second workspace is released). Layers localized before it keep their localized
#   copy (their ordinary copy is already gone) and take the code above on it.
# Basis (11-30, 1 GPU, real experts of two layers, 16,384 tokens, top-16, at the power cap): the contiguous-halves split
# ran at 0.939 x the served call's time; top-1 outputs bitwise equal to the served call.
# Needs nvcc (CUDA_HOME or PATH) at the first call: a small driver-API shim is compiled once into $K31PF_A4W4_DIELOC_CACHE
# (default <tmp>/k31pf_dieloc).
# Log lines: 'K31PF_A4W4_DIELOC weights' per layer (free GiB before and after, release waits so far), 'K31PF_A4W4_DIELOC on'
# once, 'K31PF_A4W4_DIELOC call' and 'K31PF_A4W4_DIELOC fallback' on counts 1-3 and then powers of 2,
# 'K31PF_A4W4_DIELOC DECLINED' once with the reason, the free GiB before and after the failed attempt and torch's reserved /
# allocated GiB, and on a declined rank 'K31PF_A4W4_DIELOC declined-rank memory' once at its first tuned setup (before the
# KV pool is sized).
# Sync: no new device-side synchronization; fork / join is stream and event ordering only (record + wait), and each half's
# sort / FC1 workspace is rewritten on the current stream only after that stream has waited on the half's previous join.
# ---------------------------------------------------------------------------------------------------------------------
_DL_ENV = "K31PF_A4W4_DIELOC"
_DL_DEFAULT_MIN_ROWS = 8192
_DL_FIELDS = ("w13", "w13_sf", "w2", "w2_sf")
_DL_HALF_FIELDS = ("w13", "w13_sf", "w1_alpha", "w2", "w2_sf", "w2_alpha")
_DL_CHUNK = 1 << 25  # bytes a chunk for the copy checks (its int64 cast is 256 MiB)
_DL_SCRUB_WAIT_S = 0.5  # seconds to wait after a cache release that freed memory, before the next localized cuMemCreate


def _dl_parse():
    value = os.environ.get(_DL_ENV, "").strip()
    if value in ("", "0"):
        return None
    rows = int(value)
    if rows < 1:
        raise ValueError(f"{_DL_ENV}={value!r}: expected 0, 1 or a minimum token count")
    return {"min_rows": _DL_DEFAULT_MIN_ROWS if rows == 1 else rows}


_DL = _dl_parse()
_DL_STATE = {
    "lib": None,
    "dev": None,
    "declined": None,
    "ready": False,
    "die": False,
    "calls": 0,
    "fallbacks": {},
    "layers": 0,
    "loc_bytes": 0,
    "misplaced": 0,
    "waits": 0,
    "halves": {},
    "rank": None,
}

_DL_SHIM_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>

static CUdevice g_dev;
static int g_ord = 0;
static CUgreenCtx g_g[2];
static CUcontext g_gc[2];
static CUstream g_s[2];

__global__ void k_smid(unsigned* bm) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    if (threadIdx.x == 0 && s < 2048) atomicOr(&bm[s / 32], 1u << (s % 32));
}

__global__ void k_cprobe(unsigned* c, unsigned total, unsigned long long limit_ns) {
    extern __shared__ unsigned char cprobe_smem[];
    if (threadIdx.x == 0) {
        cprobe_smem[0] = 1;
        atomicAdd(&c[0], 1u);
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (*(volatile unsigned*)&c[0] < total) {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 > limit_ns) {
                atomicAdd(&c[1], 1u);
                break;
            }
        }
    }
}

static void prop_ld(CUmemAllocationProp* p, int ld) {
    memset(p, 0, sizeof(*p));
    p->type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p->location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    p->location.localized.deviceId = (unsigned char)g_ord;
    p->location.localized.localityDomainId = (unsigned char)ld;
}

static void stitch_undo(CUdeviceptr va, size_t total, size_t cut, CUmemGenericAllocationHandle h0,
                        CUmemGenericAllocationHandle h1, int m0, int m1) {
    if (m1) cuMemUnmap(va + cut, total - cut);
    if (m0) cuMemUnmap(va, cut);
    if (h1) cuMemRelease(h1);
    if (h0) cuMemRelease(h0);
    if (va) cuMemAddressFree(va, total);
}

extern "C" {

int dl_init(int ordinal) {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) return 10000 + (int)r;
    g_ord = ordinal;
    return (int)cuDeviceGet(&g_dev, ordinal);
}

// One green context per locality domain: LD flag + BACKFILL to smcount SMs each; a non-blocking stream in each.
int dl_split(unsigned smcount, unsigned cos, unsigned* n_out, unsigned* dev_sm) {
    CUdevResource in;
    CUresult r = cuDeviceGetDevResource(g_dev, &in, CU_DEV_RESOURCE_TYPE_SM);
    if (r != CUDA_SUCCESS) return 1000 + (int)r;
    *dev_sm = in.sm.smCount;
    CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[2];
    memset(gp, 0, sizeof(gp));
    for (int d = 0; d < 2; d++) {
        gp[d].smCount = smcount;
        gp[d].coscheduledSmCount = cos;
        gp[d].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
        gp[d].localityDomainId = d;
    }
    CUdevResource res[2], rem;
    memset(res, 0, sizeof(res));
    memset(&rem, 0, sizeof(rem));
    r = cuDevSmResourceSplit(res, 2, &in, &rem, 0, gp);
    if (r != CUDA_SUCCESS) return 2000 + (int)r;
    for (int d = 0; d < 2; d++) {
        CUdevResourceDesc desc;
        r = cuDevResourceGenerateDesc(&desc, &res[d], 1);
        if (r != CUDA_SUCCESS) return 3000 + (int)r;
        r = cuGreenCtxCreate(&g_g[d], desc, g_dev, CU_GREEN_CTX_DEFAULT_STREAM);
        if (r != CUDA_SUCCESS) return 4000 + (int)r;
        r = cuGreenCtxStreamCreate(&g_s[d], g_g[d], CU_STREAM_NON_BLOCKING, 0);
        if (r != CUDA_SUCCESS) return 5000 + (int)r;
        r = cuCtxFromGreenCtx(&g_gc[d], g_g[d]);
        if (r != CUDA_SUCCESS) return 6000 + (int)r;
        n_out[d] = res[d].sm.smCount;
    }
    return 0;
}

unsigned long long dl_stream(int d) { return (unsigned long long)g_s[d]; }

// d = -1: event in the current context; d = 0 / 1: event created inside green context d.
int dl_event(int d, unsigned long long* ev) {
    CUresult r;
    if (d >= 0) {
        r = cuCtxPushCurrent(g_gc[d]);
        if (r != CUDA_SUCCESS) return 7000 + (int)r;
    }
    CUevent e = nullptr;
    r = cuEventCreate(&e, CU_EVENT_DISABLE_TIMING);
    if (d >= 0) {
        CUcontext c;
        cuCtxPopCurrent(&c);
    }
    *ev = (unsigned long long)e;
    return (int)r;
}

int dl_record(unsigned long long ev, unsigned long long s) { return (int)cuEventRecord((CUevent)ev, (CUstream)s); }

int dl_wait(unsigned long long s, unsigned long long ev) { return (int)cuStreamWaitEvent((CUstream)s, (CUevent)ev, 0); }

// One virtual range of round_up(bytes) whose first `cut` bytes (cut_hint rounded to the granularity) live on LD 0 and the
// rest on LD 1. ords: LD ordinal of the first byte, the last byte before the cut, the cut, and the last byte.
int dl_stitch(unsigned long long bytes, unsigned long long cut_hint, unsigned long long* va_out,
              unsigned long long* total_out, unsigned long long* cut_out, int* ords) {
    CUmemAllocationProp p0, p1;
    prop_ld(&p0, 0);
    prop_ld(&p1, 1);
    size_t g0 = 0, g1 = 0;
    CUresult r = cuMemGetAllocationGranularity(&g0, &p0, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (r != CUDA_SUCCESS || g0 == 0) return 8000 + (int)r;
    r = cuMemGetAllocationGranularity(&g1, &p1, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (r != CUDA_SUCCESS || g1 == 0) return 8050 + (int)r;
    size_t gr = g0 > g1 ? g0 : g1;
    size_t total = (size_t)((bytes + gr - 1) / gr * gr);
    if (total < 2 * gr) total = 2 * gr;
    size_t cut = (size_t)((cut_hint + gr / 2) / gr * gr);
    if (cut < gr) cut = gr;
    if (cut > total - gr) cut = total - gr;
    CUdeviceptr va = 0;
    r = cuMemAddressReserve(&va, total, 0, 0, 0);
    if (r != CUDA_SUCCESS) return 8100 + (int)r;
    CUmemGenericAllocationHandle h0 = 0, h1 = 0;
    r = cuMemCreate(&h0, cut, &p0, 0);
    if (r != CUDA_SUCCESS) { stitch_undo(va, total, cut, 0, 0, 0, 0); return 8200 + (int)r; }
    r = cuMemCreate(&h1, total - cut, &p1, 0);
    if (r != CUDA_SUCCESS) { stitch_undo(va, total, cut, h0, 0, 0, 0); return 8300 + (int)r; }
    r = cuMemMap(va, cut, 0, h0, 0);
    if (r != CUDA_SUCCESS) { stitch_undo(va, total, cut, h0, h1, 0, 0); return 8400 + (int)r; }
    r = cuMemMap(va + cut, total - cut, 0, h1, 0);
    if (r != CUDA_SUCCESS) { stitch_undo(va, total, cut, h0, h1, 1, 0); return 8500 + (int)r; }
    CUmemAccessDesc ad;
    memset(&ad, 0, sizeof(ad));
    ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad.location.id = g_ord;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess(va, total, &ad, 1);
    if (r != CUDA_SUCCESS) { stitch_undo(va, total, cut, h0, h1, 1, 1); return 8600 + (int)r; }
    // The mappings keep the memory alive; releasing the handles makes an unmap free it.
    cuMemRelease(h0);
    cuMemRelease(h1);
    CUdeviceptr at[4] = {va, va + cut - 1, va + cut, va + total - 1};
    for (int i = 0; i < 4; i++) {
        int o = -99;
        cuPointerGetAttribute(&o, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, at[i]);
        ords[i] = o;
    }
    *va_out = (unsigned long long)va;
    *total_out = (unsigned long long)total;
    *cut_out = (unsigned long long)cut;
    return 0;
}

int dl_unstitch(unsigned long long va, unsigned long long total, unsigned long long cut) {
    CUresult r0 = cuMemUnmap((CUdeviceptr)va, (size_t)cut);
    CUresult r1 = cuMemUnmap((CUdeviceptr)va + cut, (size_t)(total - cut));
    CUresult r2 = cuMemAddressFree((CUdeviceptr)va, (size_t)total);
    return (int)(r0 ? r0 : (r1 ? r1 : r2));
}

// bm: 64 x u32 zeroed by the caller (2048 SM bits). Launches on green stream d with green context d current, then syncs it.
int dl_smids(int d, unsigned long long bm) {
    CUresult r = cuCtxPushCurrent(g_gc[d]);
    if (r != CUDA_SUCCESS) return 9000 + (int)r;
    k_smid<<<8192, 32, 0, (cudaStream_t)g_s[d]>>>((unsigned*)bm);
    int e = (int)cudaGetLastError();
    CUresult rs = cuStreamSynchronize(g_s[d]);
    CUcontext c;
    cuCtxPopCurrent(&c);
    if (e != 0) return 9100 + e;
    return rs == CUDA_SUCCESS ? 0 : 9200 + (int)rs;
}

// Cluster placement on green partition d: cudaOccupancyMaxActiveClusters at cluster size cs for a one-CTA-per-SM kernel (all
// opt-in shared memory) on the partition's own stream, then one launch of that many clusters whose CTAs wait (at most 200 ms)
// until all have arrived. c: 2 x u32 zeroed by the caller; c[0] = CTAs that ran, c[1] = CTAs that gave up waiting (not
// co-resident). *max_clusters = the occupancy answer (0 on error).
int dl_cluster_probe(int d, int cs, int* max_clusters, unsigned long long c) {
    *max_clusters = 0;
    CUresult r = cuCtxPushCurrent(g_gc[d]);
    if (r != CUDA_SUCCESS) return 11000 + (int)r;
    int smem = 0, n = 0, rc = 0;
    cudaError_t e = cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, g_ord);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(k_cprobe, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchAttribute at[1];
    memset(at, 0, sizeof(at));
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned)cs;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDim = dim3((unsigned)cs, 1, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = (cudaStream_t)g_s[d];
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (e == cudaSuccess) e = cudaOccupancyMaxActiveClusters(&n, (void*)k_cprobe, &cfg);
    if (e != cudaSuccess) rc = 11100 + (int)e;
    *max_clusters = n;
    if (rc == 0 && n > 0) {
        unsigned* cp = (unsigned*)c;
        unsigned total = (unsigned)(n * cs);
        unsigned long long limit_ns = 200000000ull;
        void* args[] = {&cp, &total, &limit_ns};
        cfg.gridDim = dim3(total, 1, 1);
        e = cudaLaunchKernelExC(&cfg, (const void*)k_cprobe, args);
        if (e == cudaSuccess) e = cudaStreamSynchronize(cfg.stream);
        if (e != cudaSuccess) rc = 11200 + (int)e;
    }
    cudaGetLastError();
    CUcontext cc;
    cuCtxPopCurrent(&cc);
    return rc;
}

}  // extern "C"
"""


class _DlCai:
    """A raw device range as a uint8 array for torch.as_tensor (no copy; the range is never freed)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "strides": None,
            "version": 2,
        }


def _dl_rank() -> int:
    if _DL_STATE["rank"] is None:
        rank = -1
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
        except Exception:  # noqa: BLE001
            rank = -1
        _DL_STATE["rank"] = rank
    return _DL_STATE["rank"]


def _dl_mem_gb() -> tuple:
    try:
        return (torch.cuda.memory_reserved() / 2**30, torch.cuda.memory_allocated() / 2**30)
    except Exception:  # noqa: BLE001
        return (-1.0, -1.0)


def _dl_decline(reason: str, free_gb=(-1.0, -1.0)) -> None:
    st = _DL_STATE
    if st["declined"] is None:
        st["declined"] = reason
        st["ready"] = False
        st.pop("ws1", None)
        logger.warning(
            "K31PF_A4W4_DIELOC DECLINED rank=%d reason=%s free_gb_before=%.2f free_gb_after=%.2f layers_localized=%d "
            "torch_reserved_gb=%.2f torch_allocated_gb=%.2f (calls take the served path)",
            _dl_rank(),
            reason[:400],
            free_gb[0],
            free_gb[1],
            st["layers"],
            *_dl_mem_gb(),
        )


def _dl_ck(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"K31PF_A4W4_DIELOC {what}: CUDA driver rc {rc}")


def _dl_free_gb() -> float:
    try:
        return torch.cuda.mem_get_info()[0] / 2**30
    except Exception:  # noqa: BLE001
        return -1.0


def _dl_release_cache() -> None:
    """Hand the caching allocator's free blocks back to the driver: cuMemCreate cannot use memory torch keeps cached. When
    that frees memory, wait before the next localized cuMemCreate: one created right after a large free left device memory
    held outside torch for the life of the process, and a 0.5 s wait avoided it."""
    torch.cuda.synchronize()
    held = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    if _DL_SCRUB_WAIT_S > 0 and torch.cuda.memory_reserved() < held:
        import time

        time.sleep(_DL_SCRUB_WAIT_S)
        _DL_STATE["waits"] += 1


def _dl_bsum(u8: torch.Tensor) -> int:
    """Byte sum of a flat uint8 tensor in chunks. A whole-tensor sum(dtype=int64) first casts the whole tensor to int64
    (8 bytes a byte)."""
    acc = torch.zeros((), dtype=torch.int64, device=u8.device)
    for i in range(0, u8.numel(), _DL_CHUNK):
        acc += u8[i : i + _DL_CHUNK].sum(dtype=torch.int64)
    return int(acc)


def _dl_bequal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bytewise equality of two flat uint8 tensors in chunks (torch.equal makes a full-size bool tensor)."""
    if a.numel() != b.numel():
        return False
    bad = torch.zeros((), dtype=torch.bool, device=a.device)
    for i in range(0, a.numel(), _DL_CHUNK):
        bad |= torch.ne(a[i : i + _DL_CHUNK], b[i : i + _DL_CHUNK]).any()
    return not bool(bad)


def _dl_lib():
    """Build (once per shim source and arch, shared by the processes of a node) and load the driver-API shim."""
    st = _DL_STATE
    if st["lib"] is not None:
        return st["lib"]
    import ctypes
    import hashlib
    import shutil
    import subprocess
    import tempfile

    dev = torch.cuda.current_device()
    cc = torch.cuda.get_device_capability(dev)
    key = hashlib.md5(f"{_DL_SHIM_SRC}|{cc[0]}{cc[1]}".encode()).hexdigest()[:16]
    cache = os.environ.get("K31PF_A4W4_DIELOC_CACHE") or os.path.join(
        tempfile.gettempdir(), "k31pf_dieloc"
    )
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"dl_shim_{key}.so")
    if not os.path.exists(so):
        home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        nvcc = next(
            (
                c
                for c in (os.path.join(home, "bin", "nvcc"), shutil.which("nvcc") or "")
                if c and os.path.exists(c)
            ),
            None,
        )
        if nvcc is None:
            raise RuntimeError(f"no nvcc (CUDA_HOME={home}, PATH)")
        stubs = [
            d
            for d in (
                os.path.join(home, "lib64", "stubs"),
                os.path.join(home, "targets", "sbsa-linux", "lib", "stubs"),
                "/usr/local/cuda/lib64/stubs",
            )
            if os.path.isdir(d)
        ]
        src = os.path.join(cache, f"dl_shim_{key}.{os.getpid()}.cu")
        tmp = os.path.join(cache, f"dl_shim_{key}.{os.getpid()}.tmp.so")
        with open(src, "w") as f:
            f.write(_DL_SHIM_SRC)
        errors = []
        for gen in (
            f"arch=compute_{cc[0]}{cc[1]}a,code=sm_{cc[0]}{cc[1]}a",
            "arch=compute_100,code=compute_100",
        ):
            cmd = [nvcc, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", gen, "-o", tmp, src]
            cmd += sum((["-L", d] for d in stubs), []) + ["-lcuda"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                os.replace(tmp, so)
                break
            errors.append(r.stderr[-300:])
        else:
            raise RuntimeError(f"shim build failed: {errors}")
        try:
            os.remove(src)
        except OSError:
            pass
    lib = ctypes.CDLL(so)
    u64, cuint, cint = ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_int
    lib.dl_init.argtypes = [cint]
    lib.dl_split.argtypes = [cuint, cuint, ctypes.POINTER(cuint), ctypes.POINTER(cuint)]
    lib.dl_stream.argtypes = [cint]
    lib.dl_stream.restype = u64
    lib.dl_event.argtypes = [cint, ctypes.POINTER(u64)]
    lib.dl_record.argtypes = [u64, u64]
    lib.dl_wait.argtypes = [u64, u64]
    lib.dl_stitch.argtypes = [u64, u64, ctypes.POINTER(u64), ctypes.POINTER(u64), ctypes.POINTER(u64), ctypes.POINTER(cint)]
    lib.dl_unstitch.argtypes = [u64, u64, u64]
    lib.dl_smids.argtypes = [cint, u64]
    lib.dl_cluster_probe.argtypes = [cint, cint, ctypes.POINTER(cint), u64]
    _dl_ck(lib.dl_init(dev), "cuInit / cuDeviceGet")
    st["lib"], st["dev"] = lib, dev
    return lib


def _dl_stitch_copy(t: torch.Tensor, num_experts: int, tag: str):
    """Copy a dense expert-major tensor into a stitched range: experts [0, E/2) on LD 0, [E/2, E) on LD 1."""
    import ctypes

    lib = _dl_lib()
    if t.device.index != _DL_STATE["dev"]:
        raise RuntimeError(f"{tag}: tensor on cuda:{t.device.index}, shim on cuda:{_DL_STATE['dev']}")
    es = t.element_size()
    nb = t.untyped_storage().nbytes()
    if t.storage_offset() != 0 or t.numel() * es != nb or num_experts % 2 or nb % num_experts:
        raise RuntimeError(f"{tag}: not a dense expert-major tensor ({tuple(t.shape)}, {nb} B)")
    half_bytes = nb // num_experts * (num_experts // 2)
    va, total, cut = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    ords = (ctypes.c_int * 4)()
    args = (nb, half_bytes, ctypes.byref(va), ctypes.byref(total), ctypes.byref(cut), ords)
    rc = lib.dl_stitch(*args)
    if rc in (8202, 8302):  # cuMemCreate out of memory on either half: free the cache and try once more
        _dl_release_cache()
        rc = lib.dl_stitch(*args)
    _dl_ck(rc, f"dl_stitch {tag}")
    rec = {"tag": tag, "va": va.value, "total": total.value, "cut": cut.value, "nb": nb, "ords": list(ords)}
    try:
        base = torch.as_tensor(_DlCai(va.value, nb), device=t.device)
        if base.data_ptr() != va.value:
            raise RuntimeError(f"{tag}: as_tensor did not alias the stitched range")
        flat = torch.as_strided(t, (nb // es,), (1,), 0).view(torch.uint8)
        base.copy_(flat)
        rec["sum"] = _dl_bsum(flat)
        rec["copy_ok"] = _dl_bequal(base, flat) and _dl_bsum(base) == rec["sum"]
    except Exception:
        lib.dl_unstitch(va.value, total.value, cut.value)
        raise
    rec["base"] = base
    rec["misplaced"] = abs(cut.value - half_bytes)
    return torch.as_strided(base.view(t.dtype), t.size(), t.stride(), 0), rec


def _dl_localize(weights: CuteDslA4W4Weights) -> CuteDslA4W4Weights:
    st = _DL_STATE
    if st["declined"] is not None:
        return weights
    _dl_release_cache()
    free0 = _dl_free_gb()
    recs, new = [], {}
    try:
        for f in _DL_FIELDS:
            new[f], rec = _dl_stitch_copy(getattr(weights, f), weights.num_experts, f)
            recs.append(rec)
        bad = [r["tag"] for r in recs if not r["copy_ok"] or r["ords"] != [0, 0, 1, 1]]
        if bad:
            raise RuntimeError(f"placement or copy check failed: {[(r['tag'], r['ords'], r['copy_ok']) for r in recs]}")
    except Exception as e:  # noqa: BLE001
        for r in recs:
            st["lib"].dl_unstitch(r["va"], r["total"], r["cut"])
        recs = new = None  # views of the freed ranges
        _dl_release_cache()
        _dl_decline(f"localize: {type(e).__name__}: {e}", (free0, _dl_free_gb()))
        return weights
    out = msgspec.structs.replace(weights, **new)
    st["halves"][out.w13.data_ptr()] = {"recs": recs, "views": None}
    st["layers"] += 1
    st["loc_bytes"] += sum(r["nb"] for r in recs)
    st["misplaced"] += sum(r["misplaced"] for r in recs)
    frees = torch.cuda.memory_stats().get("num_device_free", -1)
    logger.info(
        "K31PF_A4W4_DIELOC weights rank=%d layer_index=%d experts=%d gb=%.3f lds=%s misplaced_bytes=%d copy_ok=1 "
        "torch_device_frees=%d free_gb_before=%.2f free_gb_after=%.2f scrub_waits=%d",
        _dl_rank(),
        st["layers"],
        weights.num_experts,
        sum(r["nb"] for r in recs) / 1e9,
        [r["ords"] for r in recs],
        sum(r["misplaced"] for r in recs),
        frees,
        free0,
        _dl_free_gb(),
        st["waits"],
    )
    return out


def _dl_narrow(t: torch.Tensor, num_experts: int, start: int, length: int) -> torch.Tensor:
    """Experts [start, start + length) of t: its expert dim is the dim of size E with the largest stride."""
    dims = [d for d in range(t.dim()) if t.size(d) == num_experts]
    if not dims:
        raise RuntimeError(f"no expert dim of size {num_experts} in {tuple(t.shape)}")
    dim = max(dims, key=lambda d: t.stride(d))
    return t.narrow(dim, start, length)


def _dl_halves(weights: CuteDslA4W4Weights):
    """Per-half views of a localized struct; on first use, the guard that the stitched bytes still sum as copied
    (a pending scrub of freed memory can zero a newly created localized allocation)."""
    ent = _DL_STATE["halves"].get(weights.w13.data_ptr())
    if ent is None:
        return None
    if ent["views"] is None:
        bad = [r["tag"] for r in ent["recs"] if _dl_bsum(r["base"]) != r["sum"]]
        if bad:
            raise RuntimeError(
                f"K31PF_A4W4_DIELOC: localized weight bytes changed after load ({bad}); refusing to serve them"
            )
        e, h = weights.num_experts, weights.num_experts // 2
        ent["views"] = [
            {f: _dl_narrow(getattr(weights, f), e, i * h, h) for f in _DL_HALF_FIELDS} for i in (0, 1)
        ]
    return ent["views"]


def _dl_check_all() -> list:
    """Tags of localized tensors whose byte sum changed since the copy (empty list = all unchanged)."""
    bad = []
    for ent in _DL_STATE["halves"].values():
        bad += [r["tag"] for r in ent["recs"] if _dl_bsum(r["base"]) != r["sum"]]
    return bad


def _dl_note(kind: str, count: int, fmt: str, *args) -> None:
    if count <= 3 or (count & (count - 1)) == 0:
        logger.info("K31PF_A4W4_DIELOC %s rank=%d " + fmt, kind, _dl_rank(), *args)


def _dl_split_ok(weights: CuteDslA4W4Weights, num_tokens: int) -> bool:
    st = _DL_STATE
    if st["declined"] is not None:
        reason = "declined"
    elif not st["ready"]:
        reason = "not_ready"
    elif num_tokens < _DL["min_rows"]:
        reason = "rows"
    elif torch.cuda.is_current_stream_capturing():
        reason = "capture"
    elif weights.w13.data_ptr() not in st["halves"]:
        reason = "not_localized"
    else:
        return True
    n = st["fallbacks"][reason] = st["fallbacks"].get(reason, 0) + 1
    _dl_note("fallback", n, "reason=%s rows=%d count=%d", reason, num_tokens, n)
    return False


def _dl_workspace(weights: CuteDslA4W4Weights, top_k: int) -> _Workspace:
    """A second workspace for half 1, sized as _get_workspace sizes this process's (half 0 uses that one)."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
    )

    assert _table is not None
    e, t = weights.num_experts, _table.max_tokens
    tiles = {s for s, _, _ in _table.tactics.values()}
    num_tiles = max(get_max_num_tiles(t, top_k, e, s) for s in tiles)
    permuted = max(get_max_num_permuted_tokens(t, top_k, e, s) for s in tiles)
    new = lambda n, dtype=torch.int32: torch.empty(n, dtype=dtype, device=weights.w13.device)
    return _Workspace(
        tile_expert=new(num_tiles),
        tile_limit=new(num_tiles),
        expanded_to_permuted=new(t * top_k),
        permuted_to_expanded=new(permuted),
        total_padded=new(1),
        non_exiting_tiles=new(1),
        fc1=new(permuted * weights.inter // 2, torch.uint8),
        fc1_sf=new(permuted * _fc1_sf_cols(weights.inter), torch.uint8),
    )


def _dl_partitions(lib, dev, nsm: int):
    """The two die green contexts (coscheduledSmCount _dl_cos, nsm // 2 SMs each, LD flag + BACKFILL) and the SM-id check that they
    are disjoint and as large as the driver says -> (parts, device SMs). Above cos 2, a split the driver refuses at nsm // 2 SMs is
    retried once at the largest multiple of _dl_cos below it (nothing exists yet when cuDevSmResourceSplit fails)."""
    import ctypes

    n, dev_sm = (ctypes.c_uint * 2)(), ctypes.c_uint()
    want = nsm // 2
    rc = lib.dl_split(want, _dl_cos, n, ctypes.byref(dev_sm))
    if rc != 0 and _dl_cos > 2 and 2000 <= rc < 3000 and want % _dl_cos:
        logger.warning("K31PF_A4W4_DIELOC split at %d SMs, cos %d: CUDA driver rc %d; retrying at %d SMs", want, _dl_cos, rc,
                       want - want % _dl_cos)
        want -= want % _dl_cos
        rc = lib.dl_split(want, _dl_cos, n, ctypes.byref(dev_sm))
    _dl_ck(rc, "green context split")
    parts = [int(n[0]), int(n[1])]
    bm = torch.zeros(64, dtype=torch.int32, device=dev)
    seen = []
    for d in (0, 1):
        bm.zero_()
        torch.cuda.synchronize(dev)
        _dl_ck(lib.dl_smids(d, bm.data_ptr()), f"SM id probe {d}")
        words = [w & 0xFFFFFFFF for w in bm.cpu().tolist()]
        seen.append({i * 32 + b for i in range(64) for b in range(32) if (words[i] >> b) & 1})
    if [len(s) for s in seen] != parts or seen[0] & seen[1] or min(parts) <= 0:
        raise RuntimeError(f"green partitions {parts}: SMs seen {[len(s) for s in seen]}, overlap {len(seen[0] & seen[1])}")
    return parts, int(dev_sm.value)


def _dl_cluster_probe(lib, dev, sizes) -> dict:
    """Per cluster size, per die partition: the clusters cudaOccupancyMaxActiveClusters places on the partition's own stream for a
    one-CTA-per-SM kernel, proven by one launch of that many clusters whose CTAs all meet (co-resident, one wave). Raises when a die
    cannot hold one cluster of a size, or the launch fails, loses a CTA or is not co-resident. -> {cluster size: [die 0, die 1]}."""
    import ctypes

    cnt = torch.zeros(2, dtype=torch.int32, device=dev)
    out = {}
    for cs in sizes:
        out[cs] = []
        for d in (0, 1):
            m = ctypes.c_int(0)
            cnt.zero_()
            torch.cuda.synchronize(dev)
            rc = lib.dl_cluster_probe(d, cs, ctypes.byref(m), cnt.data_ptr())
            ran, late = (int(v) for v in cnt.cpu().tolist())
            if rc != 0 or m.value < 1 or ran != m.value * cs or late:
                raise RuntimeError(
                    f"cluster probe: clusters of {cs} do not fit green partition {d} (cos {_dl_cos}): rc {rc}, max active clusters "
                    f"{m.value}, CTAs ran {ran} of {m.value * cs}, not co-resident {late}"
                )
            out[cs].append(m.value)
    logger.info("K31PF_A4W4_DIELOC cluster probe cos=%d clusters_per_part=%s", _dl_cos, out)
    return out


def _dl_grid(v: int, cluster_size: int, part: int, nsm: int) -> int:
    """Persistent grid (clusters) of a die call: the probed count of the smaller partition when this cluster size was probed, else
    the device's count v scaled to the partition."""
    probed = _DL_STATE.get("probe", {}).get(cluster_size)
    return min(probed) if probed else max(1, (v * part) // nsm)


def _dl_engage(weights: CuteDslA4W4Weights, top_k: int) -> None:
    """Once a process, after the tactic table exists: green contexts, placement check, grid hook, workspace, warm-up."""
    import ctypes

    st = _DL_STATE
    if st["declined"] is not None and not st.get("declined_noted"):
        st["declined_noted"] = True
        logger.warning(
            "K31PF_A4W4_DIELOC declined-rank memory rank=%d free_gb=%.2f torch_reserved_gb=%.2f torch_allocated_gb=%.2f "
            "layers_localized=%d (before the KV pool is sized; the server's KV cache line for this rank gives its size)",
            _dl_rank(),
            _dl_free_gb(),
            *_dl_mem_gb(),
            st["layers"],
        )
    if st["declined"] is not None or st["ready"]:
        return
    hooked = None
    try:
        if not _table or not _table.tactics:
            raise RuntimeError("no tuned tactics")
        if weights.w13.data_ptr() not in st["halves"]:
            raise RuntimeError("the tuned layer's weights are not localized")
        lib = _dl_lib()
        dev = torch.device("cuda", st["dev"])
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        parts, dev_sm = _dl_partitions(lib, dev, nsm)
        if _dl_cos > 2:
            st["probe"] = _dl_cluster_probe(lib, dev, (2, _dl_cos))
        ev = [ctypes.c_ulonglong() for _ in range(3)]
        _dl_ck(lib.dl_event(-1, ctypes.byref(ev[0])), "fork event")
        for d in (0, 1):
            _dl_ck(lib.dl_event(d, ctypes.byref(ev[1 + d])), f"join event {d}")
        streams = [int(lib.dl_stream(d)) for d in (0, 1)]

        import inspect

        import flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion as g1
        import flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion as g2
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl
        from flashinfer.fused_moe.cute_dsl.moe_utils import normalize_cute_dsl_moe_activation_type
        from flashinfer.tllm_enums import ActivationType

        # FlashInfer's persistent grid is get_max_active_clusters(cluster size), fixed when a kernel compiles and not in its
        # cache key: while a half runs, the hook scales it to the partition and the kernel caches are swapped for a
        # separate per-partition set.
        orig = g1.get_max_active_clusters
        part = min(parts)

        def _mac(cluster_size):
            v = orig(cluster_size)
            return _dl_grid(v, cluster_size, part, nsm) if st["die"] else v

        hooked = (g1, g2, orig, g2.get_max_active_clusters)
        g1.get_max_active_clusters = _mac
        g2.get_max_active_clusters = _mac
        act, gated = normalize_cute_dsl_moe_activation_type(ActivationType.Swiglu.value)
        sig = inspect.signature(_moe_core_impl).parameters
        st.update(
            g1=g1,
            g2=g2,
            gemm1=g1.blockscaled_contiguous_gather_grouped_gemm_act_fusion,
            gemm2=g2.blockscaled_contiguous_grouped_gemm_finalize_fusion,
            caches={"full": (g1._gather_kernel_cache, g2._finalize_kernel_cache), "die": ({}, {})},
            act=act.value,
            gated=gated,
            swiglu={k: sig[k].default for k in ("swiglu_alpha", "swiglu_beta", "swiglu_limit")},
            fork=ev[0].value,
            join=[ev[1].value, ev[2].value],
            streams=streams,
            tstreams=[torch.cuda.ExternalStream(s, device=dev) for s in streams],
            ws1=_dl_workspace(weights, top_k),
            parts=parts,
        )
        st["ready"] = True
        # Compile the per-partition kernels now (one split call per distinct tactic of the buckets it serves).
        from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params

        by_tactic = {}
        for bucket, tactic in _table.tactics.items():
            if bucket >= _DL["min_rows"]:
                by_tactic[str(tactic)] = (max(bucket, by_tactic.get(str(tactic), (0, None))[0]), tactic)
        gen = torch.Generator(device=dev).manual_seed(0)
        for rows, tactic in by_tactic.values():
            rows = min(rows, _table.max_tokens)
            x = torch.randn(rows, weights.hidden, device=dev, dtype=torch.bfloat16, generator=gen)
            ids = torch.rand(rows, weights.num_experts, device=dev, generator=gen).topk(top_k, dim=1).indices
            w = torch.full((rows, top_k), 1.0 / top_k, device=dev, dtype=torch.float32)
            out = torch.empty(rows, weights.hidden, device=dev, dtype=torch.bfloat16)
            _dl_run(weights, x, ids, w, out, _extract_tactic_params(tactic), _get_workspace(weights, top_k), warm=True)
        torch.cuda.synchronize(dev)
    except Exception as e:  # noqa: BLE001
        st["ready"] = False
        st["die"] = False
        if hooked is not None:
            hooked[0].get_max_active_clusters = hooked[2]
            hooked[1].get_max_active_clusters = hooked[3]
            if "caches" in st:
                hooked[0]._gather_kernel_cache, hooked[1]._finalize_kernel_cache = st["caches"]["full"]
        _dl_decline(f"engage: {type(e).__name__}: {e}")
        return
    ws1_bytes = sum(getattr(st["ws1"], f).nbytes for f in _Workspace.__struct_fields__)
    logger.info(
        "K31PF_A4W4_DIELOC on rank=%d sm_parts=%s dev_sm=%d min_rows=%d layers_localized=%d loc_gb=%.2f misplaced_bytes=%d "
        "ws1_gb=%.3f warm_tactics=%d grid_per_part=%d/%d",
        _dl_rank(),
        st["parts"],
        dev_sm,
        _DL["min_rows"],
        st["layers"],
        st["loc_bytes"] / 1e9,
        st["misplaced"],
        ws1_bytes / 1e9,
        len(by_tactic),
        part,
        nsm,
    )


def _dl_run(
    weights: CuteDslA4W4Weights,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    p: dict,
    ws0: _Workspace,
    *,
    warm: bool = False,
    p2c: bool = False,
) -> torch.Tensor:
    """The tuned call as two half-expert calls, each on its own die (see the block comment); with p2c, each half's GEMM1 runs as
    P2C pairs + singles over the half's joint map (K31PF_A4W4_P2C)."""
    global _p2c_dl_calls
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        get_max_num_permuted_tokens,
        get_max_num_tiles,
        moe_output_memset_inplace,
        moe_sort,
    )

    st = _DL_STATE
    lib = st["lib"]
    halves = _dl_halves(weights)
    num_tokens, top_k = topk_ids.shape
    tile, e = p["tile_size"], weights.num_experts
    half = e // 2
    num_tiles = get_max_num_tiles(num_tokens, top_k, e, tile)
    permuted = get_max_num_permuted_tokens(num_tokens, top_k, e, tile)
    cols = _fc1_sf_cols(weights.inter)
    workspaces = (ws0, st["ws1"])
    x_fp4, x_sf = _quantize_tokens(weights, x)
    ids = topk_ids.to(torch.int32)
    moe_output_memset_inplace(output)
    sorted_ = [
        moe_sort(
            token_selected_experts=ids,
            token_final_scales=topk_weights,
            num_experts=e,
            top_k=top_k,
            local_expert_offset=h * half,
            num_local_experts=half,
            tile_tokens_dim=tile,
            enable_pdl=True,
            out_tile_idx_to_expert_idx=ws.tile_expert[:num_tiles],
            out_tile_idx_to_mn_limit=ws.tile_limit[:num_tiles],
            out_expanded_idx_to_permuted_idx=ws.expanded_to_permuted[: num_tokens * top_k].view(num_tokens, top_k),
            out_permuted_idx_to_expanded_idx=ws.permuted_to_expanded[:permuted],
            out_total_num_padded_tokens=ws.total_padded,
            out_num_non_exiting_tiles=_p2c_dl_ws[h]["nx2"][0:1] if p2c else ws.non_exiting_tiles,
        )
        for h, ws in enumerate(workspaces)
    ]
    cws = None
    g2v = p2c and "g2v_vf" in st
    if p2c:
        core = _p2c_core()
        n1 = p["gemm1_mma_tiler"][1]
        k1_tactic = ((256, n1, 256), (256, n1, 128), (2, _k1_cluster_n), False)
        cws = []
        for h, ws in enumerate(workspaces):
            te, tl, _e2p, p2e, _tp, _nx = sorted_[h]
            m = _p2c_dl_ws[h]["maps"]
            c = {"max_tiles": num_tiles, "permuted": permuted, "inter": weights.inter, "nx2": _p2c_dl_ws[h]["nx2"],
                 "fc1": ws.fc1, "fc1_sf": ws.fc1_sf,
                 "maps": {"j_expert": m["j_expert"][:num_tiles], "j_limit": m["j_limit"][:num_tiles],
                          "p_expert": m["p_expert"][: num_tiles // 2 + 1], "p_limit": m["p_limit"][: num_tiles // 2 + 1],
                          "perm2exp": m["perm2exp"][:permuted], "num_pairs": m["num_pairs"], "s_start": m["s_start"]}}
            if g2v:  # [limits | visit] of this call: K2 reads jl2[:num_tiles], GEMM2 reads jl2[:2 num_tiles]
                c["maps"]["j_limit2"] = m["jl2"][: 2 * num_tiles]
                c["maps"]["visit"] = m["jl2"][num_tiles : 2 * num_tiles]
            core.PM.p2c_maps(te, tl, p2e, _p2c_dl_ws[h]["nx2"][0:1], c["maps"])
            cws.append(c)
    main = torch.cuda.current_stream().cuda_stream
    _dl_ck(lib.dl_record(st["fork"], main), "record fork")
    g1, g2 = st["g1"], st["g2"]
    g1._gather_kernel_cache, g2._finalize_kernel_cache = st["caches"]["die"]
    if p2c:
        st["p2c_va"]._gather_kernel_cache = st["p2c_caches"]["die"]
    if g2v:
        st["g2v_vf"]._finalize_kernel_cache = st["g2v_caches"]["die"]
    st["die"] = True
    if p2c:
        _k1_diag_note()
    try:
        for h, ws in enumerate(workspaces):
            te, tl, _e2p, p2e, _tp, nx = sorted_[h]
            w = halves[h]
            _dl_ck(lib.dl_wait(st["streams"][h], st["fork"]), "wait fork")
            with torch.cuda.stream(st["tstreams"][h]):
                if p2c:
                    hw = dict(w)
                    hw.update(unit_scale=weights.unit_scale, beta=weights.beta, lbeta=weights.lbeta)
                    core.p2c_split_gemms(x_fp4, x_sf, topk_weights, hw, cws[h], output, p, k1_tactic, g2v=g2v,
                                         g2v_npass=_g2v_npass if g2v else 0, g2v_epf=_g2v_epf and g2v,
                                         k1_situ_fold=_k1_situ_fold, k1_split_sync=_k1_split_sync,
                                         k1_a_path=_k1_a_path, k1_epi_floor=_k1_epi_floor, k1_acc_decouple=_k1_acc_decouple,
                                         k1_a_split=_k1_a_split, k1_tok_hoist=_k1_tok_hoist,
                                         k1_sfa_tma=_k1_sfa_tma, k1_epi_wg2=_k1_epi_wg2,
                                         k1_sfa_producer=_k1_sfa_producer)
                else:
                    inter, inter_sf = st["gemm1"](
                        a=x_fp4,
                        b=w["w13"],
                        a_scale=x_sf,
                        b_scale=w["w13_sf"],
                        alpha=w["w1_alpha"],
                        tile_idx_to_expert_idx=te,
                        tile_idx_to_mn_limit=tl,
                        token_id_mapping=p2e,
                        num_non_exiting_tiles=nx,
                        out=ws.fc1[: permuted * weights.inter // 2].view(permuted, weights.inter // 2),
                        out_scale=ws.fc1_sf[: permuted * cols].view(32, 4, permuted // 128, 4, cols // 4, 1),
                        global_scale=weights.unit_scale,
                        a_per_token_scale=None,
                        c_dtype="float4_e2m1fn",
                        a_dtype="float4_e2m1fn",
                        b_dtype="float4_e2m1fn",
                        sf_dtype="float8_e4m3fn",
                        sf_vec_size=_SF_VEC,
                        quantize_output=True,
                        topk=top_k,
                        mma_tiler_mn=p["gemm1_mma_tiler_mn"],
                        cluster_shape_mn=p["gemm1_cluster_shape_mn"],
                        mma_tiler=p["gemm1_mma_tiler"],
                        mma_inst_shape=p["gemm1_mma_inst_shape"],
                        enable_pdl=True,
                        activation_type=st["act"],
                        **st["swiglu"],
                        situ_beta=weights.beta,
                        situ_linear_beta=weights.lbeta,
                        gated=st["gated"],
                    )
                    st["gemm2"](
                        a=inter,
                        b=w["w2"],
                        a_scale=inter_sf,
                        b_scale=w["w2_sf"],
                        alpha=w["w2_alpha"],
                        tile_idx_to_expert_idx=te,
                        num_non_exiting_tiles=nx,
                        tile_idx_to_mn_limit=tl,
                        permuted_idx_to_expanded_idx=p2e,
                        token_final_scales=topk_weights,
                        out=output,
                        a_per_token_scale=None,
                        a_dtype="float4_e2m1fn",
                        b_dtype="float4_e2m1fn",
                        sf_dtype="float8_e4m3fn",
                        sf_vec_size=_SF_VEC,
                        out_dtype="bfloat16",
                        mma_tiler_mn=p["gemm2_mma_tiler_mn"],
                        mma_tiler=p["gemm2_mma_tiler"],
                        mma_inst_shape=p["gemm2_mma_inst_shape"],
                        cluster_shape_mn=p["gemm2_cluster_shape_mn"],
                        enable_pdl=True,
                        use_fused_finalize=True,
                    )
            _dl_ck(lib.dl_record(st["join"][h], st["streams"][h]), "record join")
        for h in (0, 1):
            _dl_ck(lib.dl_wait(main, st["join"][h]), "wait join")
    finally:
        st["die"] = False
        g1._gather_kernel_cache, g2._finalize_kernel_cache = st["caches"]["full"]
        if p2c:
            st["p2c_va"]._gather_kernel_cache = st["p2c_caches"]["full"]
        if g2v:
            st["g2v_vf"]._finalize_kernel_cache = st["g2v_caches"]["full"]
    if not warm:
        st["calls"] += 1
        if p2c:
            _p2c_dl_calls += 1
            if _p2c_dl_calls <= 3 or (_p2c_dl_calls & (_p2c_dl_calls - 1)) == 0:
                logger.info("K31PF_A4W4_P2C dl call rank=%d rows=%d calls=%d", _dl_rank(), num_tokens, _p2c_dl_calls)
        _dl_note("call", st["calls"], "rows=%d top_k=%d tile=%d calls=%d", num_tokens, top_k, tile, st["calls"])
    return output


def _p2c_dl_engage(weights: CuteDslA4W4Weights, top_k: int) -> None:
    """Once a process, after _dl_engage turned the die path on: P2C inside the die path (K31PF_A4W4_P2C)."""
    global _p2c_dl_ws
    st = _DL_STATE
    if _p2c_min_rows is None or not st["ready"] or _p2c_dl_ws is not None or st.get("p2c_declined"):
        return
    hooked = None
    try:
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles
        from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params

        core = _p2c_core()
        VA = core.load_vendored()
        dev = weights.w13.device
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        part = min(st["parts"])
        orig = VA.get_max_active_clusters

        def _mac(cluster_size):
            v = orig(cluster_size)
            return _dl_grid(v, cluster_size, part, nsm) if st["die"] else v

        VA.get_max_active_clusters = _mac
        hooked = (VA, orig)
        st["p2c_va"] = VA
        st["p2c_caches"] = {"full": VA._gather_kernel_cache, "die": {}}
        if _g2v:  # G2V: the vendored finalize gets the same partition grid hook and per-partition kernel cache as K2
            VF = core.load_g2v()
            origf = VF.get_max_active_clusters

            def _macf(cluster_size):
                v = origf(cluster_size)
                return _dl_grid(v, cluster_size, part, nsm) if st["die"] else v

            VF.get_max_active_clusters = _macf
            st["g2v_hook"] = (VF, origf)
            st["g2v_vf"] = VF
            st["g2v_caches"] = {"full": VF._finalize_kernel_cache, "die": {}}
        tiles = get_max_num_tiles(_table.max_tokens, top_k, weights.num_experts, 128)
        wsl = []
        for _ in (0, 1):
            nx2 = torch.empty(2, dtype=torch.int32, device=dev)  # [count (moe_sort), s_start (p2c_maps)]
            maps = core.PM.p2c_maps_alloc(tiles, dev, visit=_g2v)
            maps["s_start"] = nx2[1:2]
            wsl.append({"tiles": tiles, "nx2": nx2, "maps": maps})
        _p2c_dl_ws = wsl
        warm = {}
        for bucket, tactic in _table.tactics.items():
            pp = _extract_tactic_params(tactic)
            if bucket >= max(_p2c_min_rows, _DL["min_rows"]) and _p2c_tactic_ok(pp):
                warm[str(tactic)] = (max(bucket, warm.get(str(tactic), (0, None))[0]), pp)
        gen = torch.Generator(device=dev).manual_seed(0)
        for rows, pp in warm.values():
            rows = min(rows, _table.max_tokens)
            x = torch.randn(rows, weights.hidden, device=dev, dtype=torch.bfloat16, generator=gen)
            ids = torch.rand(rows, weights.num_experts, device=dev, generator=gen).topk(top_k, dim=1).indices
            w = torch.full((rows, top_k), 1.0 / top_k, device=dev, dtype=torch.float32)
            out = torch.empty(rows, weights.hidden, device=dev, dtype=torch.bfloat16)
            _dl_run(weights, x, ids, w, out, pp, _get_workspace(weights, top_k), warm=True, p2c=True)
        torch.cuda.synchronize(dev)
    except Exception as e:  # noqa: BLE001
        _p2c_dl_ws = None
        if hooked is not None:
            hooked[0].get_max_active_clusters = hooked[1]
            if "p2c_caches" in st:
                hooked[0]._gather_kernel_cache = st["p2c_caches"]["full"]
        if "g2v_hook" in st:
            st["g2v_hook"][0].get_max_active_clusters = st["g2v_hook"][1]
            st["g2v_hook"][0]._finalize_kernel_cache = st["g2v_caches"]["full"]
            st.pop("g2v_vf", None)
        st["p2c_declined"] = f"{type(e).__name__}: {e}"
        logger.warning("K31PF_A4W4_P2C dl DECLINED rank=%d reason=%s", _dl_rank(), st["p2c_declined"])
        return
    maps_bytes = sum(t.nbytes for w_ in _p2c_dl_ws for k, t in w_["maps"].items() if k != "s_start") + 16
    logger.info(
        "K31PF_A4W4_P2C dl on rank=%d min_rows=%d tiles=%d maps_mb=%.1f warm_tactics=%d grid_part=%d/%d g2v=%d g2v_npass=%d g2v_epf=%d k1_situ_fold=%d k1_split_sync=%d k1_tma_split=%d",
        _dl_rank(), _p2c_min_rows, _p2c_dl_ws[0]["tiles"], maps_bytes / 1e6, len(warm), part, nsm, int("g2v_vf" in st),
        _g2v_npass if "g2v_vf" in st else 0, int(_g2v_epf and "g2v_vf" in st), _k1_situ_fold, int(_k1_split_sync), int(_k1_tma_split),
    )
