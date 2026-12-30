# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only selection rules and per-SM overrides for the two projections."""

import dataclasses

#: K extent of one pipeline stage (one 128x128 FP8 weight block).
CTA_K = 128
#: Weight rows per CTA tile (UMMA M); equals the weight scale block height.
MMA_M = 128
#: MXFP8 scale vector length.
SF_VEC = 32
#: Both weights use full tiles, including the direct partial stores.
N_ALIGN = MMA_M
#: Supported token tiles (UMMA N) of the low-M kernel; public M is padded up to one of these.
SUPPORTED_MMA_N = (8, 16, 32, 64)
#: Largest public M served by the low-M kernel (in-kernel activation quantization).
LOW_M_MAX = 64
#: Largest public M the op accepts (larger M than the low-M kernel's runs the mid-M path).
MAX_M = 256

_SMEM_CAPACITY = 227 * 1024


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


@dataclasses.dataclass(frozen=True)
class LowMTactic:
    """One kernel specialization.

    ``mma_n`` is the padded token count, ``split_k`` the cluster size along K, and the
    stage counts size the weight ring (``a``), activation BF16 ring (``x``) and
    quantized activation ring (``b``).
    """

    mma_n: int
    split_k: int
    a_stages: int
    x_stages: int = 4
    b_stages: int = 4
    quant_warps: int = 4
    quant_groups: int = 4


def smem_bytes(n: int, k: int, tactic: LowMTactic) -> int:
    """Conservative host-side mirror of the low-M kernel's shared-memory footprint."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    a_st = min(tactic.a_stages, kt_max)
    x_st = min(tactic.x_stages, kt_max)
    b_st = min(tactic.b_stages, kt_max)
    mbox = (tactic.split_k - 1) * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16
    total = 8 * (2 * (a_st + x_st + b_st) + 4) + 4 + 4 * kt_max
    # The weight ring doubles as the staging buffer for outgoing split-K partials.
    staging = tactic.split_k * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16
    total = _align_up(total, 1024) + max(a_st * MMA_M * CTA_K, staging if tactic.split_k > 1 else 0)
    total = _align_up(total, 1024) + b_st * tactic.mma_n * CTA_K
    # The reduction mailbox aliases the activation ring (dead once quantization is done).
    total = _align_up(total, 128) + max(x_st * tactic.mma_n * CTA_K * 2, mbox)
    total = _align_up(total, 128) + 512
    total = _align_up(total, 128) + b_st * 512
    return total + 1024  # allocator slack


def validate_tactic(n: int, k: int, tactic: LowMTactic) -> None:
    if tactic.mma_n not in SUPPORTED_MMA_N:
        raise ValueError(f"mma_n must be one of {SUPPORTED_MMA_N}, got {tactic.mma_n}")
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    if not 1 <= tactic.split_k <= min(16, k // CTA_K):
        raise ValueError(f"split_k={tactic.split_k} invalid for K={k}")
    for name in ("a_stages", "x_stages", "b_stages"):
        if getattr(tactic, name) < 1:
            raise ValueError(f"{name} must be >= 1")
    groups, warps = tactic.quant_groups, tactic.quant_warps
    # The first four quantization warps also run the epilogue (32 TMEM lanes each).
    if warps < 4 or groups < 1 or warps % groups or (warps // groups) * 32 > tactic.mma_n * 4:
        raise ValueError(f"invalid quant_warps={warps} / quant_groups={groups}")
    if 32 * (4 + warps) > 1024:
        raise ValueError(f"quant_warps={warps} exceeds the CTA size limit")
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    for name in ("x_stages", "b_stages"):
        # Each quantization group must own its ring slots, or a group could wait on a
        # slot two phases ahead (mbarrier parity aliasing).
        stages = getattr(tactic, name)
        if stages < kt_max and stages % groups:
            raise ValueError(f"{name}={stages} must be a multiple of quant_groups={groups}")
    need = smem_bytes(n, k, tactic)
    if need > _SMEM_CAPACITY:
        raise ValueError(f"tactic {tactic} needs {need} B of SMEM > {_SMEM_CAPACITY} B")


def max_a_stages(n: int, k: int, tactic: LowMTactic) -> int:
    """Largest weight-ring depth that fits next to the other buffers."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    best = 1
    for a in range(1, kt_max + 1):
        if smem_bytes(n, k, dataclasses.replace(tactic, a_stages=a)) <= _SMEM_CAPACITY:
            best = a
    return best


#: Token tiles (UMMA N) of the mid-M GEMM: M rounds up to a multiple of 32 (the epilogue
#: drains TMEM in 32-column blocks); MMA time scales with the padded N.
SUPPORTED_MID_MMA_N = (64, 96, 128, 160, 192, 224, 256)
#: Leave room for the quantization kernel's CTAs (1 KB reserved SMEM each) next to a GEMM
#: CTA, so the GEMM can launch and stream weights while the quantization still runs.
_MID_SMEM_CAPACITY = _SMEM_CAPACITY - 2048


@dataclasses.dataclass(frozen=True)
class MidMTactic:
    """One specialization of :class:`Fp8BlockScaleMidMGemmKernel`: ``mma_n`` padded tokens,
    cluster ``split_k``, weight ring ``a_stages`` and activation ring ``b_stages``."""

    mma_n: int
    split_k: int
    a_stages: int
    b_stages: int = 3
    epi_groups: int = 0
    quant_items: int = 2


def _sf_blocks(mma_n: int) -> int:
    """128-row scale-factor atoms covering ``mma_n`` tokens."""
    return _ceil_div(mma_n, MMA_M)


def _mid_mailbox_bytes(tactic: MidMTactic) -> int:
    if tactic.split_k == 1:
        return 0
    return (tactic.split_k - 1) * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16


def mid_smem_bytes(n: int, k: int, tactic: MidMTactic) -> int:
    """Conservative host-side mirror of the TMA-fed kernel's shared-memory footprint."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    a_st = min(tactic.a_stages, kt_max)
    b_st = min(tactic.b_stages, kt_max)
    total = 8 * (2 * (a_st + b_st) + 5) + 4
    # The split-K mailbox reuses the weight ring once the mainloop is done.
    total = _align_up(total, 1024) + max(a_st * MMA_M * CTA_K, _mid_mailbox_bytes(tactic))
    # The activation ring also stages the BF16 output tile.
    total = _align_up(total, 1024) + max(b_st * tactic.mma_n * CTA_K, tactic.mma_n * MMA_M * 2)
    total = _align_up(total, 128) + kt_max * 512
    total = _align_up(total, 128) + b_st * _sf_blocks(tactic.mma_n) * 512
    return total + 1024  # allocator slack


def validate_mid_tactic(n: int, k: int, tactic: MidMTactic) -> None:
    supported = SUPPORTED_MID_MMA_N
    if tactic.mma_n not in supported:
        raise ValueError(f"mma_n must be one of {supported}, got {tactic.mma_n}")
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    if not 1 <= tactic.split_k <= min(16, k // CTA_K):
        raise ValueError(f"split_k={tactic.split_k} invalid for K={k}")
    if tactic.quant_items not in (1, 2):
        raise ValueError("expected one or two quantization items per thread")
    if not 0 <= tactic.epi_groups <= 7:
        raise ValueError("expected 0..7 epilogue warp groups")
    if tactic.a_stages < 1 or tactic.b_stages < 1:
        raise ValueError("a_stages and b_stages must be >= 1")
    need = mid_smem_bytes(n, k, tactic)
    capacity = _MID_SMEM_CAPACITY
    if need > capacity:
        raise ValueError(f"tactic {tactic} needs {need} B of SMEM > {capacity} B")


def max_mid_a_stages(n: int, k: int, tactic: MidMTactic) -> int:
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    capacity = _MID_SMEM_CAPACITY
    best = 1
    for a in range(1, kt_max + 1):
        if mid_smem_bytes(n, k, dataclasses.replace(tactic, a_stages=a)) <= capacity:
            best = a
    return best


def mma_n_for(m: int) -> int:
    """Token tile (UMMA N) of the low-M kernel for ``m`` tokens."""
    for mma_n in SUPPORTED_MMA_N:
        if m <= mma_n:
            return mma_n
    raise ValueError(f"M={m} exceeds {LOW_M_MAX}")


def mid_mma_n_for(m: int) -> int:
    """Token tile (UMMA N) of the mid-M kernel for ``m`` tokens."""
    for mma_n in SUPPORTED_MID_MMA_N:
        if m <= mma_n:
            return mma_n
    raise ValueError(f"M={m} exceeds {MAX_M}")


_MIN_A_STAGES = 6
#: Rule for the cluster split-K of shapes without measured tactics: the largest split whose
#: grid stays within this fraction of the SMs, with at least this many K tiles per CTA (low-M
#: kernel / mid-M kernel; the mid-M kernel's wider token tiles want longer K slices).
_LOW_M_GRID_FRACTION, _LOW_M_MIN_K_TILES = 0.8, 6
_MID_M_GRID_FRACTION, _MID_M_MIN_K_TILES = 0.75, 8

_LOW_M_FULL_RANGE_K_TILES = 12
SHAPES = {"q_b_proj": (16384, 2048), "o_proj": (6144, 16384)}
TILES = SUPPORTED_MID_MMA_N
# Set a slot to the printed tactic after measuring that GPU. None keeps the rule.
TACTICS = {
    sm: {shape: dict.fromkeys(TILES) for shape in SHAPES.values()}
    for sm in (103, 107)
}
# SM103 defaults.
TACTICS[103][(16384, 2048)][64] = MidMTactic(mma_n=64, split_k=1, a_stages=9, b_stages=4)
TACTICS[103][(6144, 16384)][64] = MidMTactic(mma_n=64, split_k=2, a_stages=9, b_stages=4)
TACTICS[103][(16384, 2048)][96] = MidMTactic(mma_n=96, split_k=1, a_stages=10, b_stages=4)
TACTICS[103][(6144, 16384)][96] = MidMTactic(mma_n=96, split_k=2, a_stages=8, b_stages=4)
TACTICS[103][(16384, 2048)][128] = MidMTactic(mma_n=128, split_k=1, a_stages=9, b_stages=4)
TACTICS[103][(6144, 16384)][128] = MidMTactic(mma_n=128, split_k=2, a_stages=7, b_stages=4)
TACTICS[103][(16384, 2048)][160] = MidMTactic(mma_n=160, split_k=1, a_stages=8, b_stages=4)
TACTICS[103][(6144, 16384)][160] = MidMTactic(mma_n=160, split_k=2, a_stages=6, b_stages=4)
TACTICS[103][(16384, 2048)][192] = MidMTactic(mma_n=192, split_k=1, a_stages=7, b_stages=4)
TACTICS[103][(6144, 16384)][192] = MidMTactic(mma_n=192, split_k=2, a_stages=7, b_stages=3)
TACTICS[103][(16384, 2048)][224] = MidMTactic(mma_n=224, split_k=1, a_stages=6, b_stages=4)
TACTICS[103][(6144, 16384)][224] = MidMTactic(mma_n=224, split_k=2, a_stages=6, b_stages=3)
TACTICS[103][(16384, 2048)][256] = MidMTactic(mma_n=256, split_k=1, a_stages=5, b_stages=4)
TACTICS[103][(6144, 16384)][256] = MidMTactic(mma_n=256, split_k=2, a_stages=5, b_stages=3)
# SM107 defaults for BF16 output.
TACTICS[107][(16384, 2048)][128] = MidMTactic(128, 1, 9, 4, 4)
TACTICS[107][(16384, 2048)][160] = MidMTactic(160, 1, 8, 4, 3)
TACTICS[107][(16384, 2048)][192] = MidMTactic(192, 1, 7, 4, 4)
TACTICS[107][(16384, 2048)][224] = MidMTactic(224, 1, 6, 4, 4)
TACTICS[107][(16384, 2048)][256] = MidMTactic(256, 1, 5, 4, 4)
TACTICS[107][(16384, 2048)][64] = MidMTactic(64, 1, 11, 4, 2)
TACTICS[107][(16384, 2048)][96] = MidMTactic(96, 1, 9, 5, 3)
TACTICS[107][(6144, 16384)][128] = MidMTactic(mma_n=128, split_k=3, a_stages=8, b_stages=4)
TACTICS[107][(6144, 16384)][160] = MidMTactic(mma_n=160, split_k=3, a_stages=7, b_stages=4)
TACTICS[107][(6144, 16384)][192] = MidMTactic(mma_n=192, split_k=3, a_stages=7, b_stages=3)
TACTICS[107][(6144, 16384)][224] = MidMTactic(mma_n=224, split_k=3, a_stages=7, b_stages=3)
TACTICS[107][(6144, 16384)][256] = MidMTactic(mma_n=256, split_k=3, a_stages=6, b_stages=3)
TACTICS[107][(6144, 16384)][64] = MidMTactic(mma_n=64, split_k=3, a_stages=10, b_stages=4)
TACTICS[107][(6144, 16384)][96] = MidMTactic(mma_n=96, split_k=3, a_stages=9, b_stages=4)


def rule_split(n, k, mid, sms, max_clusters):
    """Largest resident cluster within the grid and K-slice budgets."""
    kt_total = k // CTA_K
    n_tiles = _ceil_div(n, MMA_M)
    fraction, min_k_tiles = (
        (_MID_M_GRID_FRACTION, _MID_M_MIN_K_TILES)
        if mid
        else (_LOW_M_GRID_FRACTION, _LOW_M_MIN_K_TILES)
    )
    split = 1
    for s in range(2, min(16, kt_total) + 1):
        if n_tiles * s > fraction * sms or kt_total / s < min_k_tiles:
            continue
        if max_clusters(s) < n_tiles:
            continue
        split = s
    return split


def low_m_max_for(k, split):
    return LOW_M_MAX if _ceil_div(k // CTA_K, split) <= _LOW_M_FULL_RANGE_K_TILES else 32


def _low(m, n, k, split):
    mma_n = mma_n_for(m)
    kt_max = _ceil_div(k // CTA_K, split)
    quant_warps = 4 if mma_n <= 8 else 8
    tactic = None
    # The activation ring holds every K tile at 8 tokens, 8 tiles up to 32 tokens and 4 at 64
    # tokens (quantized by two groups of warps), if the weight ring stays deep enough;
    # shallower otherwise.
    first = kt_max if mma_n <= 8 else (8 if mma_n <= 32 else 4)
    for x_stages in [x for x in (kt_max, 8, 4) if x <= first]:
        base = LowMTactic(
            mma_n=mma_n,
            split_k=split,
            a_stages=1,
            x_stages=min(x_stages, kt_max),
            b_stages=min(4, kt_max),
            quant_warps=quant_warps,
            quant_groups=2 if mma_n == 64 else 4,
        )
        try:
            validate_tactic(n, k, base)
        except ValueError:
            continue
        tactic = dataclasses.replace(base, a_stages=max_a_stages(n, k, base))
        if tactic.a_stages >= min(_MIN_A_STAGES, kt_max):
            break
    if tactic is None:
        raise ValueError(f"no valid tactic for M={m}, N={n}, K={k}")
    return tactic


def _mid(m, n, k, split, b_stages=4):
    mma_n = mid_mma_n_for(m)
    base = MidMTactic(mma_n=mma_n, split_k=split, a_stages=1, b_stages=b_stages)
    tactic = dataclasses.replace(base, a_stages=max_mid_a_stages(n, k, base))
    # A per-shape default may not fit shared memory with the wider token tiles: drop
    # activation stages, then split-K ranks.
    while mid_smem_bytes(n, k, tactic) > _MID_SMEM_CAPACITY and (
        tactic.b_stages > 2 or tactic.split_k > 1
    ):
        if tactic.b_stages > 2:
            base = dataclasses.replace(base, b_stages=base.b_stages - 1)
        else:
            base = dataclasses.replace(base, split_k=base.split_k - 1)
        tactic = dataclasses.replace(base, a_stages=max_mid_a_stages(n, k, base))
    return tactic


# Independent partial writers need no cluster. The reduced output keeps its old tactic.
_PARTIALS_107 = {
    64: MidMTactic(64, 4, 10, 5, 2),
    96: MidMTactic(96, 4, 9, 5, 2),
    128: MidMTactic(128, 4, 8, 4, 3),
    160: MidMTactic(160, 4, 6, 5, 2, quant_items=1),
    192: MidMTactic(192, 4, 5, 5, 3, quant_items=1),
    224: MidMTactic(224, 4, 5, 4, 3),
    256: MidMTactic(256, 4, 6, 3, 2),
}


def select(m, n, k, sm, low_split, mid_split, partials=False):
    """None routes outside the decode tile range to the general projection."""
    if not 1 <= m <= MAX_M:
        return None
    if m <= low_m_max_for(k, low_split):
        return _low(m, n, k, low_split)
    tile = mid_mma_n_for(m)
    if partials and sm == 107 and (n, k) == (6144, 16384):
        return _PARTIALS_107[tile]
    tuned = TACTICS[sm][n, k][tile]
    return tuned or _mid(m, n, k, mid_split)


def candidates(m, n, k, default):
    """Sweep cluster size and both ring depths. Only emit tactics valid for reduction too."""
    yield default
    seen = {default}
    for split in ((1, 2) if k == 2048 else (1, 2, 3, 4)):
        if isinstance(default, LowMTactic):
            base = _low(m, n, k, split)
        else:
            base = _mid(m, n, k, split)
        for tactic in (base, dataclasses.replace(base, a_stages=max(1, base.a_stages - 2))):
            if tactic not in seen:
                seen.add(tactic)
                yield tactic
        if isinstance(base, MidMTactic) and base.b_stages > 2:
            tactic = _mid(m, n, k, split, base.b_stages - 1)
            if tactic not in seen:
                seen.add(tactic)
                yield tactic
