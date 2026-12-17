# K31 KPK v0.1 (wkda WKDAR154.4, 11-30 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
"""vLLM's decode MXFP8 GEMM with a pre-wait weight prologue ('pre': the vendored FlashInfer sm_107 CuTe DSL persistent
block-scaled kernel, launched with PDL; the TMA warp issues the first weight k-blocks before griddepcontrol.wait), for the
KDA packed in-projection (SGLANG_K31_KDA_KPK).

cutedsl/ is wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/{common/primitives.py,
gemm/sm107/*.py} as vendored by wcore's dgp1 kit (lanes/wcore/kit/dgp1/vsrc; md5s in VENDOR.tsv), unmodified except
prewait.py's raster pass-through (RSN v0.1);
cutedsl/common/sp_comm.py holds only positive_zero32 (verbatim) so push_epilogue imports without vLLM's SP comm stack.

PRE_TACTICS rows are vLLM's mxfp8.py PRE_TACTICS (GEMM-EX1 / D-GEMM VR200 picks). Our packed buffer is
[q,k,v,g | f_a | b_pad] = 12544 rows (every part a whole number of 128-row scale tiles, so the parts stay views of it);
vLLM packs b unpadded (12448 rows). Both have 98 x 128 / 49 x 256 weight-row tiles, so 12544 takes the 12448 rows.
Every column sums K in the same k-block order on every tactic: 'pre' is bitwise FlashInfer's CuTe DSL MXFP8 GEMM
(U-KPK0, 11-30, R 96-276)."""

import logging

import torch

logger = logging.getLogger(__name__)

PRE_MAX_ROWS = 512
# (first R, last R, (tile_mn, cluster_mn, swap_ab, inst_m), weight k-blocks issued before griddepcontrol.wait[, smem stage cap])
PRE_TACTICS: dict = {
    (12448, 7168): (
        (1, 128, ((128, 64), (1, 1), False, 128), 8),
        (129, 256, ((256, 128), (2, 1), False, 256), 4),
        (257, 384, ((256, 192), (2, 1), True, 256), 4, 6),
        (385, 512, ((256, 256), (2, 1), False, 256), 8),
    ),
    (7168, 3072): (
        (1, 128, ((128, 64), (1, 1), False, 128), 4),
        (129, 256, ((256, 128), (2, 1), False, 256), 4),
        (257, 512, ((128, 128), (1, 1), False, 128), 4),
    ),
}
PRE_TACTICS[(12544, 7168)] = PRE_TACTICS[(12448, 7168)]

# RSN v0.1 (wcore WCORER162.2, 12-02 PST, Claude Code; internal only, rule 25). Modified by NVIDIA.
# Row bands that run the tile scheduler in raster order 'n' under SGLANG_K31_KDA_PRE_RASTER_N (default off: raster 'm',
# the kernel default). In the swap row the two token-tile clusters of one weight tile then get adjacent cluster ids
# (raster 'm' puts them a weight-tile count apart). Only the tile -> cluster map changes, not any tile's K order.
PRE_RASTER_N: dict = {(12448, 7168): ((257, 384),)}
PRE_RASTER_N[(12544, 7168)] = PRE_RASTER_N[(12448, 7168)]
_RASTER_LOGGED: set = set()


def pre_raster(n: int, k: int, rows: int, on: bool) -> str:
    """Raster order of an R-row call of weight [n, k]: 'n' when the word is on and R is in a PRE_RASTER_N band, else 'm'."""
    if on:
        for lo, hi in PRE_RASTER_N.get((n, k), ()):
            if lo <= rows <= hi:
                return "n"
    return "m"


def pre_tactic(n: int, k: int, rows: int):
    """(tactic, prewait k-blocks, smem stage cap or 0) for an R-row call of weight [n, k], or None (no 'pre' row)."""
    for lo, hi, tactic, prewait, *cap in PRE_TACTICS.get((n, k), ()):
        if lo <= rows <= hi:
            return tactic, prewait, (cap or [0])[0]
    return None


class PreGemm:
    """out[R, N] = x @ W^T (MXFP8 W8A8, 128x4-swizzled E8M0 scales, FP32 accumulation, BF16 out) on 'pre' for each R
    with a PRE_TACTICS row; get(R) is None for any other R (the caller runs its own MXFP8 GEMM). warm() compiles every
    tactic of (N, K) and caches the launch constants eagerly, so a per-R wrapper built later (also under CUDA-graph
    capture) is Python only."""

    def __init__(self, n: int, k: int, device):
        self.n, self.k = n, k
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.by_rows: dict = {}
        from sglang.srt.environ import envs

        self.raster_n = bool(envs.SGLANG_K31_KDA_PRE_RASTER_N.get())  # RSN v0.1

    def warm(self) -> int:
        bands = PRE_TACTICS.get((self.n, self.k), ())
        for lo, *_ in bands:
            self.get(lo)
        return len(bands)

    def get(self, rows: int):
        if rows in self.by_rows:
            return self.by_rows[rows]
        gemm = None
        found = pre_tactic(self.n, self.k, rows) if 0 < rows <= PRE_MAX_ROWS else None
        if found is not None:
            from .cutedsl.gemm.sm107.prewait import Mxfp8PreGemm

            raster = pre_raster(self.n, self.k, rows, self.raster_n)  # RSN v0.1
            extra = {"raster": raster} if raster != "m" else {}
            gemm = Mxfp8PreGemm(
                self.n, self.k, rows, found[0], use_pdl=True, prewait=found[1], max_stages=found[2],
                device=self.device, **extra,
            )
            if extra and rows not in _RASTER_LOGGED:
                _RASTER_LOGGED.add(rows)
                logger.info("K31_KDA_PRE_RASTER_N ENGAGED [%d, %d] R %d raster %s", self.n, self.k, rows, raster)
        self.by_rows[rows] = gemm
        return gemm
