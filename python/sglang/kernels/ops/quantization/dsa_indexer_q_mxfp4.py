# MXFP4 index query for the Kimi-K3.1 DSA indexer (SGLANG_K31_IDX_MXFP4=1): BF16 query [T, 32, 128] -> MXFP4 per 32-element block with
# the same row math as the MXFP4 index-K store (DeepGEMM per_token_cast_to_fp4: amax.clamp_min(1e-4) / 6, ceil to UE8M0, x * (1 / sf),
# round-to-nearest-even E2M1), packed [T, 32, 64] int8 + int32 [T, 32] scale words; head gates folded WITHOUT a q scale:
# w = float(bf16(gate * heads**-0.5)) * softmax_scale (indexer_q_quant_head_gate's w with its q-scale factor removed; the MX block
# scales feed the MMA). Same argument contract and grid as indexer_q_quant_head_gate (32 (token, head) rows a program).
# MUT selects test-only faults for unit tests (1 strict thresholds, 2 sf = max(amax / 6, 1e-4), 3 nibble order, 4 gate without the BF16
# round); the default 0 runs none.
import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

HEADS, HEAD_DIM = 32, 128


def refuse(what: str):
    raise RuntimeError(
        f"SGLANG_K31_IDX_MXFP4=1 (MXFP4 index query): {what} is not supported (fail closed)"
    )


if triton is not None:

    @triton.jit(do_not_specialize=["ROWS"])
    def _k31_idx_mxq_kernel(
        Q,
        G,
        Q4,
        QSF,
        W,
        ROWS,
        HEADS_: tl.constexpr,
        GATE_STRIDE: tl.constexpr,
        GATE_SCALE: tl.constexpr,
        SOFTMAX_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        MUT: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = rows < ROWS
        r64 = rows.to(tl.int64)
        x = tl.load(
            Q + r64[:, None] * 128 + tl.arange(0, 128)[None, :],
            mask=rm[:, None],
            other=0.0,
        ).to(tl.float32)
        xb = tl.reshape(x, (BLOCK_M, 4, 32))
        am = tl.max(tl.abs(xb), axis=2)
        if MUT == 2:
            sf = tl.maximum(
                tl.math.div_rn(am, tl.full(am.shape, 6.0, tl.float32)), 1e-4
            )
        else:
            sf = tl.math.div_rn(
                tl.maximum(am, 1e-4), tl.full(am.shape, 6.0, tl.float32)
            )  # IEEE amax.clamp_min(1e-4) / 6
        bits = sf.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(
            tl.int32
        )  # ceil_to_ue8m0
        e = tl.minimum(tl.maximum(e, 1), 254)
        sfv = (e << 23).to(tl.float32, bitcast=True)
        inv = tl.math.div_rn(
            tl.full(sfv.shape, 1.0, tl.float32), sfv
        )  # a power of two: exact
        xs = xb * inv[:, :, None]
        ax = tl.abs(xs)
        if MUT == 1:
            code = (
                (ax > 0.25).to(tl.int32)
                + (ax > 0.75).to(tl.int32)
                + (ax > 1.25).to(tl.int32)
                + (ax > 1.75).to(tl.int32)
                + (ax > 2.5).to(tl.int32)
                + (ax > 3.5).to(tl.int32)
                + (ax > 5.0).to(tl.int32)
            )
        else:
            code = (
                (ax > 0.25).to(tl.int32)
                + (ax >= 0.75).to(tl.int32)
                + (ax > 1.25).to(tl.int32)
                + (ax >= 1.75).to(tl.int32)
                + (ax > 2.5).to(tl.int32)
                + (ax >= 3.5).to(tl.int32)
                + (ax > 5.0).to(tl.int32)
            )  # RTNE (DeepGEMM's edges)
        code = code | (((xs < 0.0) & (code != 0)).to(tl.int32) << 3)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_M, 64, 2)))
        if MUT == 3:
            pk = (hi & 0xF) | ((lo & 0xF) << 4)
        else:
            pk = (lo & 0xF) | ((hi & 0xF) << 4)
        tl.store(
            Q4 + r64[:, None] * 64 + tl.arange(0, 64)[None, :],
            pk.to(tl.int8),
            mask=rm[:, None],
        )
        sh = tl.arange(0, 4) * 8
        sw = tl.sum(e << sh[None, :], axis=1)
        tl.store(QSF + r64, sw, mask=rm)
        gate = tl.load(
            G + (rows // HEADS_) * GATE_STRIDE + rows % HEADS_, rm, other=0
        ).to(tl.float32)
        if MUT == 4:
            gate = gate * GATE_SCALE
        else:
            gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
        tl.store(W + rows, gate * SOFTMAX_SCALE, rm)


class Fp4Query:
    """The MXFP4 index query handed from the q kernel to the logits: q4 int8 [..., 32, 64] packed, sf int32 [..., 32]. Supports the
    tensor operations dsa_indexer applies to its FP8 query between the two (shape, device, dim-0 slices, view to [B, N, 32, 128],
    unsqueeze(1)); anything else raises AttributeError (fail closed)."""

    __slots__ = ("q4", "sf")

    def __init__(self, q4: torch.Tensor, sf: torch.Tensor):
        self.q4, self.sf = q4, sf

    @property
    def shape(self):
        return torch.Size((*self.q4.shape[:-1], self.q4.shape[-1] * 2))

    @property
    def device(self):
        return self.q4.device

    def dim(self) -> int:
        return self.q4.dim()

    def __getitem__(self, idx):
        if not isinstance(idx, slice):
            refuse(f"indexing the MXFP4 query with {type(idx).__name__}")
        return Fp4Query(self.q4[idx], self.sf[idx])

    def view(self, *dims):
        if len(dims) != 4 or dims[2] != HEADS or dims[3] != HEAD_DIM:
            refuse(f"view {dims} of the MXFP4 query")
        return Fp4Query(
            self.q4.view(dims[0], dims[1], HEADS, HEAD_DIM // 2),
            self.sf.view(dims[0], dims[1], HEADS),
        )

    def unsqueeze(self, d: int):
        if d != 1:
            refuse(f"unsqueeze({d}) of the MXFP4 query")
        return Fp4Query(self.q4.unsqueeze(1), self.sf.unsqueeze(1))

    def contiguous(self):
        return Fp4Query(self.q4.contiguous(), self.sf.contiguous())


def quantize_query(
    query: torch.Tensor, gate: torch.Tensor, softmax_scale: float, mutant: int = 0
):
    """query BF16 contiguous [T, 32, 128], gate BF16 [T, 32] (unit column stride) -> (Fp4Query, weights FP32 [T, 32, 1])."""
    if triton is None:
        refuse("the MXFP4 query without triton")
    if (
        query.dtype != torch.bfloat16
        or query.dim() != 3
        or tuple(query.shape[1:]) != (HEADS, HEAD_DIM)
        or not query.is_contiguous()
    ):
        refuse(
            f"index query {query.dtype} {tuple(query.shape)} contiguous={query.is_contiguous()} (need BF16 [T, 32, 128])"
        )
    t = query.shape[0]
    if (
        tuple(gate.shape) != (t, HEADS)
        or gate.stride(-1) != 1
        or gate.dtype != torch.bfloat16
    ):
        refuse(
            f"head gate {gate.dtype} {tuple(gate.shape)} (need BF16 [T, 32], unit column stride)"
        )
    q4 = torch.empty((t, HEADS, HEAD_DIM // 2), dtype=torch.int8, device=query.device)
    sf = torch.empty((t, HEADS), dtype=torch.int32, device=query.device)
    w = torch.empty((t, HEADS, 1), dtype=torch.float32, device=query.device)
    if t:
        _k31_idx_mxq_kernel[(triton.cdiv(t * HEADS, 32),)](
            query,
            gate,
            q4,
            sf,
            w,
            t * HEADS,
            HEADS,
            gate.stride(0),
            HEADS**-0.5,
            softmax_scale,
            32,
            int(mutant),
            num_warps=4,
        )
    return Fp4Query(q4, sf), w
