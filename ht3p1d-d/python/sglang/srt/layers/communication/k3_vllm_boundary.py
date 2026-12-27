"""K3 E16 decode: vLLM's fused SP layer boundaries behind SGLANG_K3_SP_VLLM_BOUNDARY (default 0).

Pre: SpAttnResGather = the pre-attention AttnRes of this rank's shard rows (pending add folded in) + the multicast all-gather
into SpComm.gather[parity], Lamport-polled in the same kernel; the in-projection reads the returned view plainly.
Post: SpReduceAttnRes (push) = this rank's o_proj partial pushed to each row owner's recv slot, the owner sum in FP32 rank
order, the post-attention AttnRes, then the re-arm of gather[parity] rows (the in-projection consumed them by stream order).

Host side only; the kernels and SpComm are vLLM's, vendored verbatim in k3_vllm_sp/ (wzhao18/vllm eafa84b50,
.../specialized_decode/cutedsl/attn_res/sp_fused.py and common/sp_comm.py; Apache-2.0, vLLM contributors). The two call
bodies below follow SpBoundary.gather / SpBoundary.reduce of that file (sp_fused.py:371-432) with the weights passed per
call instead of per SpBoundary object, because our bank sees a layer's pre and post weights in different calls.
Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/attn_res/sp_fused.py (host logic).

Rules (DESIGN_VPORT.md, lanes/wcore/tmp/fus1/vport/):
- parity: the reduce ordinal of this forward % 2 (AttnResidual counts); with 93 layers the last block of a step and the first
  of the next share parity 0, so the terminal read must stay on a stock path that waits for every rank (S2).
- side streams join the main stream before either kernel (S1): every kernel between the boundaries waits for its
  predecessor (vLLM sp_comm.py:36-38), and the grid must stay co-resident (checked at compile).
- n_max = rows_cap / tp: the co-residency bound vLLM compiles against (sp_fused.py:65-74).
wcore WCORER153.3-153.4, 11-30 PST, Claude Code; VR200 internal. Wired by tmp/fus1/vport/mk_vport_wire.py (hooks in
AttnResidual.forward_sp_all_gather / forward_sp_reduce_scatter); unit kit/vsp1.
v2 (wcore WCORER153.5, kit/vsp2/mk_vport_v2.py): ``mx`` = vLLM's gather_mx for the F2' MXFP8 layers (SpBoundary.gather /
.reduce gather_mx branches, sp_fused.py:394-400 / 418-421; SpComm.mx_addresses / mx_view).
v3 (wcore WCORER153.7, kit/vsp3/mk_vport_v3.py; 2c): a SplitDelta delta (vLLM SpBoundary.gather, sp_fused.py:383-389:
compile_gather parts, the shared output as the tail argument) and the host side of vLLM's latent-up partials
(runtime/sp_mlp.py:93-102 LATENT_UP_PARTS, :274-283, :424-431): split_up / split_stream / pending_split / clear_split /
materialize, below."""

from typing import Optional

import torch

_ROOT = "sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl"
_COMM = None
_WEIGHTS: dict = {}


def build(group, device, tp: int, rank: int, rows_cap: int):
    """Collective (every rank of the attention-TP group), eager, before any graph capture: the K3 SP symmetric-buffer init
    calls it when the word is on. rows_cap = the largest captured global row count, rounded up to a multiple of tp."""
    global _COMM
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.sp_comm import SpComm

    rows_cap = -(-rows_cap // tp) * tp
    _COMM = SpComm(group, device, tp, rank, rows_cap=rows_cap)
    _mx4_build(device)  # FLATW4 piece 1 v0.1 (word off: nothing)
    return _COMM


# ---------- FLATW4 piece 1 v0.1 (wcore WCORER330.9, 12-07; SGLANG_K31_FLATW4_PUB, default off; RIG ONLY) ----------
# The reduce's MXFP4 copy of the FFN input: two buffers (one per reduce parity, so the next layer's reduce never writes the
# buffer this layer's reader takes), allocated and zeroed once here (eager, before any capture: padding scale rows of the
# 128-row tile stay finite). mx4_of(t) returns (data uint8 [n, 3584], F8_128x4 scale bytes of n rows) only for the very
# tensor object the latest reduce of that parity wrote (identity, not address: a later tensor at a reused address never
# matches), else None.
_MX4_BUFS = None
_MX4_LAST: dict = {}
_MX4_LOGGED: set = set()


def _mx4_log(key, msg):
    if key not in _MX4_LOGGED:
        _MX4_LOGGED.add(key)
        import logging

        logging.getLogger(__name__).warning("K31_FLATW4_PUB v0.1 %s: %s", key, msg)


def _mx4_build(device):
    global _MX4_BUFS
    from sglang.srt.environ import envs

    if not envs.SGLANG_K31_FLATW4_PUB.get():
        return
    mx_rows = __import__(_ROOT + ".common.mx_rows", fromlist=["scale_bytes"])
    rows = int(envs.SGLANG_K31_FLATW4_PUB_MAXROWS.get())
    if rows <= 0:
        raise RuntimeError(f"K31_FLATW4_PUB: SGLANG_K31_FLATW4_PUB_MAXROWS {rows} must be > 0")
    sb = mx_rows.scale_bytes(rows, 7168)
    _MX4_BUFS = tuple(
        (torch.zeros(rows, 3584, dtype=torch.uint8, device=device), torch.zeros(sb, dtype=torch.uint8, device=device))
        for _ in range(2)
    )
    _mx4_log("ENGAGED", f"shard rows <= {rows}: 2 parity buffers of {rows * 3584 + sb} B")


def _mx4_take(n: int, parity: int):
    """The (data, scale) addresses of parity's buffer when n shard rows fit, else None."""
    if _MX4_BUFS is None or not 0 < n <= _MX4_BUFS[parity][0].shape[0]:
        return None
    data, scale = _MX4_BUFS[parity]
    return data.data_ptr(), scale.data_ptr()


def _mx4_record(out, parity: int, n: int) -> None:
    import weakref

    mx_rows = __import__(_ROOT + ".common.mx_rows", fromlist=["scale_bytes"])
    data, scale = _MX4_BUFS[parity]
    _MX4_LAST[parity] = (weakref.ref(out), data[:n], scale[: mx_rows.scale_bytes(n, 7168)])
    _mx4_log(f"STORE n{n}", f"the reduce stored the MXFP4 FFN input of {n} shard rows (parity {parity})")


def mx4_of(t):
    """(data uint8 [n, 3584], scale bytes) of the MXFP4 copy the latest reduce stored for exactly this tensor, else None.
    Valid until the reduce two layers later (same parity) runs."""
    for entry in _MX4_LAST.values():
        if entry is not None and entry[0]() is t:
            return entry[1], entry[2]
    return None


def comm():
    return _COMM


def _weight(t: torch.Tensor):
    """CuTe view of a BF16 [7168] weight, cached by storage (the tensor is kept alive with its view)."""
    from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host import to_cute

    key = (t.data_ptr(), t.numel(), t.dtype)
    hit = _WEIGHTS.get(key)
    if hit is None:
        flat = t.reshape(-1)
        hit = _WEIGHTS[key] = (flat, to_cute(flat))
    return hit[1]


def tp() -> int:
    return 0 if _COMM is None else _COMM.tp


def takes(rows: int) -> bool:
    """Whether the port takes a batch of ``rows`` global rows (every rank decides the same from the shape alone)."""
    c = _COMM
    return c is not None and 0 < rows <= c.rows_cap and rows % c.tp == 0


def _fits(rows: int) -> bool:
    c = _COMM
    return c is not None and 0 < rows * c.tp <= c.rows_cap


# ---------- SPPF v0.1.1 (wcore WCORER333.11), 12-07 PST, Claude Code; RIG ONLY; word SGLANG_K31_SPPF (read in kimi_k3.py) ----------
# A mode-4 (F2'-W4) gather can L2-prefetch the next in-projection's weights while it waits on the hop: kimi_k3 hands it
# SppfMode4(attn) (an int equal to 4) instead of 4; AttnResidual._vllm_gather reads its target ((W4 bytes, swizzled
# scales) of the layer's KPK W4 state; None before the first eager KPK merge) and passes it here as ``pf``.
# Stand-ins sppf1-3 (WCORER333.8, M): one slice a CTA after the publish, hidden by the poll's wait.
SPPF_STATS = {"calls": 0, "declined": 0}
_SPPF_ARGS: dict = {}  # (weight ptr, scale ptr, nbytes w, nbytes s, n) -> kernel args tuple, or False (declined)


class SppfMode4(int):
    """SPPF v0.1: F2'-W4's gather mode 4 (an int equal to 4) naming the KDA layer whose KPK W4 in-proj reads the
    gathered rows (``sppf_target`` -> (packed MXFP4 weight bytes, swizzled scale bytes) or None)."""

    def __new__(cls, attn):
        obj = int.__new__(cls, 4)
        obj.attn = attn
        return obj

    def sppf_target(self):
        st = getattr(self.attn, "_kpk", None)
        w4 = getattr(st, "w4", None) if st is not None else None
        return None if w4 is None else (w4.weight, w4.scale_swz)

    def __repr__(self):
        return "SppfMode4(4)"


def sppf_region(nbytes: int, ctas: int):
    """(full, chunk, tail) of one region of ``nbytes`` over ``ctas`` CTAs: chunk = ceil(ceil(nbytes / ctas) / 16) x 16,
    full = nbytes // chunk (<= ctas), tail = the rest rounded down to 16 (taken by CTA ``full`` when full < ctas)."""
    chunk = -(-(-(-nbytes // ctas)) // 16) * 16
    full = nbytes // chunk
    tail = (nbytes - full * chunk) // 16 * 16
    if full > ctas or (full == ctas and tail) or full * chunk + tail > nbytes or chunk >= 2 ** 31:
        raise ValueError(f"SPPF region {nbytes} bytes over {ctas} CTAs: full {full} chunk {chunk} tail {tail}")
    return full, chunk, tail


def _sppf_args(pf, n: int, what: str = "gather"):  # SPPF v0.2b (wcore WCORER334.2): what = "front" for the reduce's regions (log keys only)
    """The 8 kernel args of the two regions for a gather of n shard rows (7 n CTAs), or None (logged decline)."""
    import cutlass

    w, s = pf
    nw, ns = w.numel() * w.element_size(), s.numel() * s.element_size()
    key = (w.data_ptr(), s.data_ptr(), nw, ns, n)
    hit = _SPPF_ARGS.get(key)
    if hit is None:
        hit = False
        ok = all(t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (w, s)) and min(nw, ns) >= 16
        if ok:
            args = ()
            for t, nbytes in ((w, nw), (s, ns)):
                full, chunk, tail = sppf_region(nbytes, 7 * n)
                args += (cutlass.Int64(t.data_ptr()), cutlass.Int32(full), cutlass.Int32(chunk), cutlass.Int32(tail))
            hit = args
            if what == "gather":
                _sppf_log(f"PATH {n}", f"gather of {n} shard rows a rank ({7 * n} CTAs) prefetches the in-proj's W4 bytes "
                          f"({nw}) + scales ({ns}) into L2 during the hop, one slice a CTA")
            else:  # SPPF v0.2b (wcore WCORER334.2)
                _sppf_log(f"PATH {what} {n}", f"SP reduce of {n} shard rows a rank ({7 * n} CTAs) prefetches the next MoE front's W4 "
                          f"latent bytes ({nw}) + scales ({ns}) into L2 while it polls, one slice a CTA")
        else:
            _sppf_log(f"DECLINE {n}" if what == "gather" else f"DECLINE {what} {n}", f"prefetch target not contiguous / aligned / non-empty ({nw}, {ns} bytes): no prefetch")
        _SPPF_ARGS[key] = hit
    if hit is False:
        SPPF_STATS["declined"] += 1
        return None
    SPPF_STATS["calls"] += 1
    return hit


_SPPF_LOGGED: set = set()


def _sppf_log(key, msg):
    if key not in _SPPF_LOGGED:
        _SPPF_LOGGED.add(key)
        import logging

        logging.getLogger(__name__).warning("K31_SPPF v0.1 %s: %s", key, msg)


def gather(
    delta: Optional[torch.Tensor],
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    nb: int,
    write: int,
    weights: tuple,
    eps: tuple,
    parity: int,
    mx: bool = False,
    pf=None,  # SPPF v0.1.1: (W4 bytes, swizzled scales) of the next in-proj to L2-prefetch (mode 4, any parts), else None
):
    """SpAttnResGather (v2: ``mx`` = gather_mx: returns Mxfp8SwizzledInput(FP8 [R, 7168], F8_128x4 scales, 1D), the
    MXFP8 rows FlashInfer's mxfp8_quantize would make of the BF16 gather, -0-only data words stored as 0). delta [n, 7168] (None: no pending add), prefix [n, 7168] updated in place (prefix + delta), blocks
    [n, NB, 7168] (row ``write`` of a block-write layer gets the prefix), weights = (norm, query, out_norm) [7168] BF16,
    eps = (eps, out_eps). Returns gather[parity][:R] (complete when the kernel ends), or None when it does not take the
    batch (the caller runs its stock path)."""
    import cutlass

    sp_fused = __import__(_ROOT + ".attn_res.sp_fused", fromlist=["compile_gather"])
    host = __import__(_ROOT + ".common.host", fromlist=["dynamic_view", "stream"])
    n = prefix.shape[0]
    _prepush_gather_check()  # PREPUSH v1
    if not _fits(n):
        return None
    c = _COMM
    # v3 (2c): a SplitDelta = FP32 latent-up partials + the BF16 shared output (the kernel's sum_parts)
    parts = delta.parts if isinstance(delta, sp_fused.SplitDelta) else 0
    pbf16 = bool(parts) and delta.partials.dtype == torch.bfloat16  # MX2D3 rig overlay: one BF16 partial
    sppf = _sppf_args(pf, n) if (pf is not None and mx) else None  # SPPF v0.1.1: split-delta parts too; SPPF v0.2a (wcore WCORER334.1): MXFP8 too
    if sppf:  # SPPF v0.1.1: one line a delta form (R47: parts 1, one BF16 partial = the MXUP delta)
        _sppf_log(f"FORM {n} parts {parts} pbf16 {int(pbf16)}", "the prefetching gather's delta form "
                  "(parts 0: no delta or a BF16 delta; parts > 0: a SplitDelta folded in the kernel)")
    code = sp_fused.compile_gather(
        nb, delta is not None, write, c.tp, c.rows_cap, c.rows_cap // c.tp, c.device.index,
        4 if mx == 4 else bool(mx), parts,  # F2'-W4 v0.1: mode 4 = MXFP4 rows (mx_rows.publish4)
        *((True,) if pbf16 else ()),
        **({"sppf": True} if sppf else {}),  # SPPF v0.1 (word off: the pre-SPPF key)
    )
    source = prefix if delta is None else (delta.partials if parts else delta)
    tail = (host.dynamic_view(delta.residual),) if parts else ()
    src_v, pre_v, blk_v, dummy = map(host.dynamic_view, (source, prefix, blocks, prefix))
    if mx:
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        mc, smc, data, scale = c.mx_addresses(parity)
        code(
            src_v, pre_v, blk_v, *(_weight(w) for w in weights), dummy,
            *(cutlass.Float32(e) for e in eps), mc, smc, c._rank, data, scale, *(sppf or ()), *tail,  # SPPF v0.1: + regions
            host.stream(c.device),
        )  # fmt: skip
        if mx == 4:  # F2'-W4 v0.1: the MXFP4 rows this kernel published into the same box
            from sglang.srt.layers.quantization.mxfp8_input import Mxfp4SwizzledInput

            view4 = c.mx4_view(parity, n * c.tp)
            _prepush_arm(parity, n * c.tp)  # PREPUSH v1
            return Mxfp4SwizzledInput(*view4)
        view = c.mx_view(parity, n * c.tp)
        _prepush_arm(parity, n * c.tp)  # PREPUSH v1
        return Mxfp8SwizzledInput(view.data, view.scale)
    box, mc, _, _ = c.views(parity)
    code(
        src_v, pre_v, blk_v, *(_weight(w) for w in weights), dummy,
        *(cutlass.Float32(e) for e in eps), mc, c._rank, box, *tail, host.stream(c.device),
    )  # fmt: skip
    _prepush_arm(parity, n * c.tp)  # PREPUSH v1
    return c.gather[parity, : n * c.tp]


def reduce(
    partial: torch.Tensor,
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    out: torch.Tensor,
    nb: int,
    block_write: bool,
    weights: tuple,
    eps: tuple,
    parity: int,
    gather_mx: bool = False,
    mx4: bool = False,  # FLATW4 piece 1 v0.1: also store out's MXFP4 row (SGLANG_K31_FLATW4_PUB)
    pf=None,  # SPPF v0.2b (wcore WCORER334.2): (W4 latent bytes, swizzled scales) of the next MoE front to L2-prefetch while the reduce polls
) -> Optional[torch.Tensor]:
    """SpReduceAttnRes(push=True) (v2: ``gather_mx`` = this layer's gather was MXFP8: re-arm that layout). partial [R, 7168] = this rank's o_proj output (local memory), prefix [n, 7168] (in place:
    prefix + sum, or the sum itself on a block-write layer), out [n, 7168] = the FFN input. nb = the layer's
    prev_valid_blocks (the kernel is compiled for nb + 1 on a block-write layer, as SpBoundary does)."""
    import cutlass

    sp_fused = __import__(_ROOT + ".attn_res.sp_fused", fromlist=["compile_reduce"])
    host = __import__(_ROOT + ".common.host", fromlist=["dynamic_view", "stream"])
    n = prefix.shape[0]
    pushed = _prepush_take(partial, parity)  # PREPUSH v1: its o_proj GEMM pushed this partial
    chk = None
    if _V17_PEND:  # PREPUSH v1.7 check: the stock partial of this pushed placeholder (one pending at most)
        chk = _V17_PEND.pop(partial.data_ptr(), None) if pushed else None
        _V17_PEND.clear()
    if not _fits(n) or partial.shape[0] != n * _COMM.tp:
        if pushed:
            raise RuntimeError("K3 vLLM PREPUSH: a pushed o_proj partial's reduce does not take the batch")
        return None
    c = _COMM
    _MX4_LAST[parity] = None  # FLATW4 piece 1 v0.1: this parity's previous copy is overwritten or stale from here
    mx4_at = _mx4_take(n, parity) if mx4 else None
    sppf = _sppf_args(pf, n, "front") if pf is not None else None  # SPPF v0.2b (wcore WCORER334.2)
    if sppf:
        SPPF_STATS["front"] = SPPF_STATS.get("front", 0) + 1
    code = sp_fused.compile_reduce(
        nb + int(block_write), not block_write, not pushed, c.tp, c.rows_cap, c.rows_cap // c.tp, c.device.index,
        4 if gather_mx == 4 else bool(gather_mx),  # F2'-W4 v0.1: 4 = re-arm the MXFP4 layout (rearm4)
        *((4,) if mx4_at is not None else ()),  # FLATW4 piece 1 v0.1: out_mx 4 (word off: the original key)
        **({"sppf": True} if sppf else {}),  # SPPF v0.2b (wcore WCORER334.2) (word off: the pre-SPPF key)
    )
    box, _, recv, peers = c.views(parity)
    # v2: after an MXFP8 gather the re-arm covers that layout: (local data, local scales) (vLLM SpBoundary.reduce)
    gather = tuple(c.mx_addresses(parity)[2:]) if gather_mx else (box,)
    pre_v, blk_v, out_v, part_v = map(host.dynamic_view, (prefix, blocks, out, partial))
    tail = (cutlass.Int64(mx4_at[0]), cutlass.Int64(mx4_at[1])) if mx4_at is not None else ()  # FLATW4 piece 1 v0.1
    snap = tuple(t.clone() for t in (prefix, blocks, out)) if chk is not None else None  # PREPUSH v1.7 check
    code(
        recv, pre_v, blk_v, *(_weight(w) for w in weights), out_v,
        *(cutlass.Float32(e) for e in eps), part_v, peers, c._rank, *gather, *tail, *(sppf or ()),  # SPPF v0.2b (wcore WCORER334.2): regions last
        host.stream(c.device),
    )  # fmt: skip
    if chk is not None:  # PREPUSH v1.7 check: A's pair = the stock partial through this reduce with push=True
        ref_code = sp_fused.compile_reduce(
            nb + int(block_write), not block_write, True, c.tp, c.rows_cap, c.rows_cap // c.tp, c.device.index,
            4 if gather_mx == 4 else bool(gather_mx), *((4,) if mx4_at is not None else ()),
            **({"sppf": True} if sppf else {}),
        )
        def run(push, part, pre, blk, o):  # this reduce (push=False: code; push=True: ref_code) on any state tensors
            (ref_code if push else code)(
                recv, *map(host.dynamic_view, (pre, blk)), *(_weight(w) for w in weights), host.dynamic_view(o),
                *(cutlass.Float32(e) for e in eps), host.dynamic_view(part), peers, c._rank, *gather, *tail, *(sppf or ()),
                host.stream(c.device),
            )  # fmt: skip

        _v17_check(chk, snap, (prefix, blocks, out), run, mx4_at is None)
    if mx4_at is not None:
        _mx4_record(out, parity, n)
    return out


# ---------- v3 (VPORT 2c): vLLM's latent-up split-K partials, host side ----------
# vLLM LATENT_UP_PARTS {"*": "32:3,64:3,96:3,128:3,160:3,192:3"} (runtime/sp_mlp.py:102): shard rows -> K splits. Other rows
# keep the stock latent up (wide.supports needs rows % 32 == 0; n 224 has no legal split on 212 SMs).
SPLIT_PARTS = {32: 3, 64: 3, 96: 3, 128: 3, 160: 3, 192: 3}
_WIDE: dict = {}
_WIDE_FIRST = None
# data_ptr of a placeholder stream -> (placeholder, SplitDelta, base stream). At most two pending (two interleaved
# micro-batches); a third means a placeholder was never read, which raises.
_SPLIT: dict = {}
_LOGGED: set = set()


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        import logging

        logging.getLogger(__name__).warning("K3 vLLM split delta: %s", msg)


def _prepare_wide(weight):
    """PreparedWide(weight, {rows: split}, partials=True) for the rows this comm takes. The kernels (one compile per rows)
    and the state (exchange slots + stamp words; partials mode reads neither, CR wide.py:707-736) of the first instance are
    shared by every later layer's instance, so the 92 layers hold one set."""
    global _WIDE_FIRST
    wide = __import__(_ROOT + ".gemm.wide", fromlist=["PreparedWide"])
    rows = {r: s for r, s in SPLIT_PARTS.items() if _fits(r)}
    w = wide.PreparedWide(weight, rows, partials=True)
    first = _WIDE_FIRST
    if first is None or (first.n, first.k, tuple(first.policies)) != (w.n, w.k, tuple(w.policies)):
        _WIDE_FIRST = w.prepare()
        return w
    w.kernels, w.state = first.kernels, first.state
    w.w = wide.from_dlpack(w.weight.unsqueeze(-1), assumed_align=16).mark_layout_dynamic(leading_dim=1)
    return w


def split_up(latent: torch.Tensor, weight: torch.Tensor):
    """vLLM's wide 2-CTA GEMM in partials mode (gemm/wide.py) for the latent up at the rows of SPLIT_PARTS: returns
    (FP32 partials [split * n, N], split s in rows [s n, (s + 1) n), split), or None (the caller runs its stock up)."""
    n = latent.shape[0]
    split = SPLIT_PARTS.get(n)
    if (
        split is None
        or not takes(n * tp())
        or latent.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or latent.dim() != 2
    ):
        return None
    key = (weight.data_ptr(), tuple(weight.shape))
    wide = _WIDE.get(key)
    if wide is None:
        if torch.cuda.is_current_stream_capturing():
            _log_once("capture", f"latent up first seen inside a graph capture (rows {n}): stock latent up")
            return None
        wide = _WIDE[key] = _prepare_wide(weight)
    if n not in wide.kernels:
        return None
    partials = latent.new_empty((split * n, weight.shape[0]), dtype=torch.float32)
    wide.run(latent.contiguous(), partials)
    return partials, split


def split_stream(partials: torch.Tensor, shared: torch.Tensor, base: torch.Tensor, split: int) -> torch.Tensor:
    """The MoE's stream under 2c: a placeholder [n, 7168] BF16 that the next layer's port gather replaces by
    base + bf16(bf16(sum of the partials in split order) + shared) in its kernel (sum_parts); any other reader calls
    materialize() first. base is the stream the MoE read (prefix_sum); the gather updates it in place."""
    from sglang.srt.environ import envs

    sp_fused = __import__(_ROOT + ".attn_res.sp_fused", fromlist=["SplitDelta"])
    if len(_SPLIT) >= 2:
        raise RuntimeError("K3 vLLM split delta: a placeholder stream was never read")
    shared = shared if shared.is_contiguous() else shared.contiguous()
    out = torch.empty(base.shape, dtype=base.dtype, device=base.device)
    if envs.SGLANG_K3_SP_VLLM_SPLIT_DELTA_NANFILL.get():
        out.fill_(float("nan"))
    _SPLIT[out.data_ptr()] = (out, sp_fused.SplitDelta(partials, shared, split), base)
    return out


def _entry(t):
    if not _SPLIT or not isinstance(t, torch.Tensor):
        return None
    e = _SPLIT.get(t.data_ptr())
    return e if e is not None and t.shape == e[0].shape else None


def pending_split(t):
    """(SplitDelta, base stream) when t is a pending placeholder stream, else None."""
    e = _entry(t)
    return None if e is None else (e[1], e[2])


def clear_split(t) -> None:
    """The port gather formed t's stream (its updated base): t is no longer pending."""
    _SPLIT.pop(t.data_ptr(), None)


def peek(t):
    """K3.1 V41 fix (wcore WCORER161.6, 12-01, Claude Code): the stream a pending placeholder t stands for, as a NEW
    tensor with materialize()'s arithmetic (bitwise the stream the port gather forms), consuming nothing: the next
    layer's gather still forms t. None when t is not pending. For readers that need the value before that gather: the
    DFlash / DSpark bank capture (KimiK3LinearModel._dspark_capture_stream), which before this fix cloned the
    placeholder itself (torch.empty, or NaN under ..._NANFILL) into the draft's aux features at every BADD / 2c layer."""
    e = _entry(t)
    if e is None:
        return None
    _, d, base = e
    if isinstance(d, torch.Tensor):  # v4 / v4.1: BF16 delta, the gather's prefix + delta (one rounding)
        return torch.add(base, d)
    p = d.partials.view(d.parts, -1, d.partials.shape[1])
    s = p[0]
    for i in range(1, d.parts):
        s = s + p[i]
    return torch.add(s.to(torch.bfloat16) + d.residual, base)


def materialize(t):
    """t, formed in place when it is a pending placeholder: bf16(bf16(bf16(p_0 + p_1 + ...) + shared) + base), stock's
    beta-add + add3 rounding (one rounding per add, the partials summed in FP32 in split order, as sum_parts)."""
    e = _entry(t)
    if e is None:
        return t
    out, d, base = e
    _SPLIT.pop(t.data_ptr(), None)
    if isinstance(d, torch.Tensor):  # v4: a BF16 delta (beta-add tail): the gather's prefix + delta, one rounding
        torch.add(base, d, out=out)
        return t
    p = d.partials.view(d.parts, -1, d.partials.shape[1])
    s = p[0]
    for i in range(1, d.parts):
        s = s + p[i]
    torch.add(s.to(torch.bfloat16) + d.residual, base, out=out)
    return t


# ---------- v4 (VPORT, lowx map P5 remainder): vLLM's beta-add latent up, a BF16 delta for the next port gather ----------
# vLLM runtime/sp_mlp.py (wzhao18/vllm eafa84b50), rows outside LATENT_UP_PARTS: shared_out.addmm_(final, W^T) (cuBLAS, the
# shared output in the epilogue), then SpAttnResGather adds that delta to the stream. Registered in _SPLIT like 2c with a plain
# BF16 tensor as the delta, so _vllm_gather passes it to gather() as a parts-0 delta (the v1 delta + prefix path).
_BADD_ROWS: dict = {}


def _badd_ranges():
    from sglang.srt.environ import envs

    spec = envs.SGLANG_K3_SP_VLLM_BADD_DELTA_ROWS.get() or ""
    got = _BADD_ROWS.get(spec)
    if got is None:
        rr = []
        for part in spec.replace(" ", "").split(","):
            if not part:
                continue
            lo, _, hi = part.partition("-")
            rr.append((int(lo), int(hi or lo)))
        got = _BADD_ROWS[spec] = tuple(rr)
        _log_once("badd_rows", f"beta-add delta ON at shard rows {got}")
    return got


_INPLACE_ROWS: dict = {}


def _inplace_ranges():
    """v4.1: the shard rows of SGLANG_K3_SP_VLLM_BADD_INPLACE_ROWS (same 'lo-hi,lo-hi' form as the v4 rows word)."""
    from sglang.srt.environ import envs

    spec = envs.SGLANG_K3_SP_VLLM_BADD_INPLACE_ROWS.get() or ""
    got = _INPLACE_ROWS.get(spec)
    if got is None:
        rr = []
        for part in spec.replace(" ", "").split(","):
            if not part:
                continue
            lo, _, hi = part.partition("-")
            rr.append((int(lo), int(hi or lo)))
        got = _INPLACE_ROWS[spec] = tuple(rr)
        _log_once("badd_inplace_rows", f"beta-add delta in place at shard rows {got}")
    return got


def badd_rows(latent: torch.Tensor, weight: torch.Tensor) -> bool:
    """True when the v4 beta-add tail takes this latent up: word on, shard rows in SGLANG_K3_SP_VLLM_BADD_DELTA_ROWS, the
    next port gather takes the batch, BF16 2-D operands. The caller then skips its own up GEMM and calls badd_stream()."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_K3_SP_VLLM_BADD_DELTA.get():
        return False
    n = latent.shape[0]
    if not any(lo <= n <= hi for lo, hi in _badd_ranges()):
        return False
    return (
        takes(n * tp())
        and latent.dim() == 2
        and weight.dim() == 2
        and latent.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and latent.shape[1] == weight.shape[1]
    )


def badd_stream(latent: torch.Tensor, weight: torch.Tensor, shared: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """The MoE's stream under v4: delta = shared + latent W^T (cuBLAS beta-add), and a placeholder [n, 7168] BF16 that the
    next port gather replaces by bf16(base + delta) in its kernel; any other reader calls materialize() first. base is the
    stream the MoE read (prefix_sum); the gather updates it in place.
    v4.1: at the rows of SGLANG_K3_SP_VLLM_BADD_INPLACE_ROWS the delta is written into shared itself (vLLM's
    shared_out.addmm_): cuBLAS's in-place beta-add keeps the stock tile and rounds like stock mm + add3 (bitwise, bdt1).
    shared must then be the MoE's own shared output, written next only by work that depends on the next gather's output
    (the next layer's shared expert or GenPhase launch: GenPhase's session buffer qualifies), so the delta lives until
    that gather reads it. Other rows: out of place, bf16(shared + latent W^T) with one rounding (v4)."""
    from sglang.srt.environ import envs

    if len(_SPLIT) >= 2:
        raise RuntimeError("K3 vLLM split delta: a placeholder stream was never read")
    n = latent.shape[0]
    if (
        any(lo <= n <= hi for lo, hi in _inplace_ranges())
        and shared.is_contiguous()
        and shared.dtype == latent.dtype
        and tuple(shared.shape) == (n, weight.shape[0])
    ):
        delta = shared.addmm_(latent, weight.t())
    else:
        delta = torch.addmm(shared, latent, weight.t())
    out = torch.empty(base.shape, dtype=base.dtype, device=base.device)
    if envs.SGLANG_K3_SP_VLLM_SPLIT_DELTA_NANFILL.get():
        out.fill_(float("nan"))
    _SPLIT[out.data_ptr()] = (out, delta, base)
    return out


# ---------- v5 PREPUSH v1 (wcore WCORER161.8): vLLM's pre_push o_proj, SGLANG_K31_OPROJ_PREPUSH (default off) ----------
# vLLM's SP o-projection (wzhao18/vllm eafa84b50 gemm/sm107/prewait.py + push_epilogue.py, vendored in k3_vllm_sp/): the MXFP8
# o_proj GEMM's epilogue writes this rank's partial rows straight into their owners' recv[parity] slots (store mode 3, words
# sanitized as SpReduceAttnRes(push=True) pushes them), and the layer's reduce runs SpReduceAttnRes(push=False). The owner gets
# bit for bit the words of the cuBLAS + push-reduce pair (rig oprs1 / oprs1b / oprs1c, WCORER161.7: bitwise on 4 ranks).
# Engages only when this layer's gather was taken by the port (its reduce must then take the batch; AttnResidual raises
# otherwise), the rows are in SGLANG_K31_OPROJ_PREPUSH_ROWS and the tactic table, and the operands are the served MXFP8 forms.
# Any decline runs o_proj and the push reduce as before. Words are read once at import.
import os as _os

PREPUSH_ON = _os.environ.get("SGLANG_K31_OPROJ_PREPUSH", "0").strip() == "1"
# (lo, hi, tactic) on global rows R; tactic = (tile_mn, cluster_mn, swap_ab, inst_m) of Mxfp8PreGemm (push: 128 rows a CTA,
# one tile per CTA). Per served graph bucket, the tactic with the largest bitwise gain over cuBLAS + push reduce in the MXO-F
# form (rig oprs1d, WCORER161.8, M, us a KDA layer): R 64 / 128 P1 +0.70 / +0.92; 192 / 256 256x256 +1.34 / +1.55;
# 288-384 P1 +1.44..+1.72; 416-512 256x256 +1.51..+5.86; 544 / 576 128x256 +5.44 / +5.48. P1's push is refused above R 384.
PREPUSH_TACTICS = (
    (1, 128, ((128, 128), (1, 1), False, 128)),
    (129, 256, ((256, 256), (2, 1), False, 256)),
    (257, 384, ((128, 128), (1, 1), False, 128)),
    (385, 512, ((256, 256), (2, 1), False, 256)),
    (513, 576, ((128, 256), (1, 1), False, 128)),
)
# PREPUSH v1.3 (wcore WCORER161.14): R 1-128 -> 128x64 1x1 (12 stages, 112 CTAs), R 129-256 -> 256x128 2-CTA (12 stages,
# 56 pairs); bitwise and ahead of the v1 rows by 0.53-0.63 us a KDA layer (rig oprs1t, M). Rows above 256 keep v1.
# SGLANG_K31_OPROJ_PREPUSH_V13=0 restores the v1 table (A/B).
if _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V13", "1").strip() != "0":
    PREPUSH_TACTICS = (
        (1, 128, ((128, 64), (1, 1), False, 128)),
        (129, 256, ((256, 128), (2, 1), False, 256)),
    ) + PREPUSH_TACTICS[2:]
# PREPUSH v1.4 (wcore WCORER161.17): R 257-384 -> 256x128 2-CTA swap_ab (S2) through push_epilogue's swap path (push 3);
# bitwise and ahead of the v1 row (P1) by 0.41-0.50 us a KDA layer (rig opsp1, local owners, M). SGLANG_K31_OPROJ_PREPUSH_V14=0
# restores the v1.3 table (A/B).
if _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V14", "1").strip() != "0":
    PREPUSH_TACTICS = tuple(
        (lo, hi, ((256, 128), (2, 1), True, 256)) if (lo, hi) == (257, 384) else (lo, hi, tac)
        for lo, hi, tac in PREPUSH_TACTICS
    )
# PREPUSH v1.5 (wcore WCORER161.18): swap_ab rows push through push_epilogue's form C (push 4: one TMA tensor store per owner
# segment, host-built map tables in the push args) instead of form B (push 3); bitwise and 0.49-0.60 us a KDA layer ahead of
# form B at R 256-368 (rig opsp2, local owners, M); with it, rows R 1-384 move to swap tiles. SGLANG_K31_OPROJ_PREPUSH_V15=0
# restores the v1.4 table and push 3 (A/B).
PREPUSH_SWAP_PUSH = 4 if _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V15", "1").strip() != "0" else 3
if PREPUSH_SWAP_PUSH == 4:  # rows R 1-192 -> 256x64 2-CTA swap, 193-384 -> 256x128 2-CTA swap (rig opsp3 / opsp2, M)
    PREPUSH_TACTICS = (
        (1, 192, ((256, 64), (2, 1), True, 256)),
        (193, 384, ((256, 128), (2, 1), True, 256)),
    ) + tuple(r for r in PREPUSH_TACTICS if r[0] > 384)
# PREPUSH v1.6 (wcore WCORER161.22, rig prr1): swap rows push 6 = form C pipelined per 32-token round (maps per (round, owner)).
# SGLANG_K31_OPROJ_PREPUSH_V16=1 turns it on over v1.5; 0 (default) keeps push 4.
if PREPUSH_SWAP_PUSH == 4 and _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V16", "0").strip() == "1":
    PREPUSH_SWAP_PUSH = 6
_PTMAPS: dict = {}  # (parity, rows) -> uint8 tensor-map table of form C (kept alive: its address is in the push args)
# PREPUSH v1.7 (12-17, rig dsw2; default 0 = v1.6): R 577-768 (97-128 a DP at 6 verify rows) take tactics already compiled
# for the lower rows: =1 the 513-576 128x256 1x1 tile; =2 that tile up to R 640, the 385-512 256x256 2-CTA tile above.
# With it the default rows word is 64-768 (an explicit SGLANG_K31_OPROJ_PREPUSH_ROWS still wins).
PREPUSH_V17 = _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V17", "0").strip()
if PREPUSH_V17 not in ("0", "1", "2"):
    raise ValueError(f"SGLANG_K31_OPROJ_PREPUSH_V17={PREPUSH_V17!r}: want 0, 1 or 2")
_V17_ON = PREPUSH_V17 != "0"
_V17_TOP = 864  # V17 r864: top row of the V17 band and of its CHECK range (was 768)
if _V17_ON:
    _V17_T1, _V17_T2 = ((128, 256), (1, 1), False, 128), ((256, 256), (2, 1), False, 256)
    PREPUSH_TACTICS += ((577, 640, _V17_T1), (641, 768, _V17_T1 if PREPUSH_V17 == "1" else _V17_T2))
    # V17 r864 (12-20, D cap 129-144): R 769-864 take T1, the only compiled push tile that still fits one tile a CTA there
    # (7 x 28 = 196 <= 212 SMs; T2 needs 4 x 28 = 112 > 106 clusters, the swap tiles 196 > 106). Default rows word 64-864.
    PREPUSH_TACTICS += ((769, _V17_TOP, _V17_T1),)
# SGLANG_K31_OPROJ_PREPUSH_V17_CHECK=1 (rig only): each eager (warm-up) push at R 577-864 also runs A's pair (stock o_proj +
# push reduce) from the same state and compares out / prefix / blocks bit for bit; a group mismatch refuses that R for good.
_V17_CHECK = _V17_ON and _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_V17_CHECK", "0").strip() == "1"
_V17_STAT: dict = {}  # rows -> [checks, group-mismatched checks, maxabs, closed (captured), refused]
_V17_PEND: dict = {}  # data_ptr of a pushed placeholder -> (stock o_proj partial, rows, N, K, random-pair operands)
_PREPUSH_ROWS_SPEC = _os.environ.get("SGLANG_K31_OPROJ_PREPUSH_ROWS", f"64-{_V17_TOP}" if _V17_ON else "64-576")
PREPUSH_CALLS = {"push": 0, "reduce_nopush": 0}
_ARMED = None  # (parity, rows) of the port gather whose reduce has not run yet
_PUSHED: dict = {}  # data_ptr of a pushed placeholder partial -> (placeholder, parity)
_PRE: dict = {}  # (n, k, rows, tactic) -> Mxfp8PreGemm (None: the kernel refused that shape)
_PARGS: dict = {}  # (parity, rows) -> float32 push-argument buffer

# ---------- OPW4 v0.1 (wcore WCORER330.5, 12-07 PST, Claude Code; RIG ONLY): o_proj MXFP4 weights in the PREPUSH push GEMM ----------
# SGLANG_K31_OPROJ_W4=1 (default off; acts only under SGLANG_K31_OPROJ_PREPUSH): on PREPUSH's swap rows with push 4 / 6 (R 1-384
# under _V15 / _V16), the push GEMM runs with o_proj's weights in MXFP4 (gemm/sm107/prewait_w4.W4PreGemm: tile K 256, prewait 2,
# the same push form and push arguments): W4A8 on an MXFP8 input (MXO-F's Mxfp8SwizzledInput, or the BF16 input quantized as
# before), W4A4 on an Mxfp4SwizzledInput. A layer's MXFP4 weights are cast once, at its first eager call, from the exact BF16
# value of the served MXFP8 weight (E4M3 x 2^(e - 127); the scales are read back from the swizzled bytes the GEMM uses) with KPK
# W4's w4.mxfp4_cast (OCP floor rule, ties to even); a layer whose dequant is not exact in BF16 keeps MXFP8. They live beside
# the MXFP8 weight (the stock o_proj still serves every decline): about 11.7 MB a KDA o_proj [7168 x 3072], allocated after the
# KV pool is sized. Any decline runs the served MXFP8 push. Rule 7: MXFP4 weights on a dense layer (W4A4 allowed outright; W4A8
# keeps the activations wider). Rigs opw4b / opw4c / opw4d (wcore, M); unit kit/opw4v1 (opw4u).
OPW4_MODE = _os.environ.get("SGLANG_K31_OPROJ_W4", "0").strip()
OPW4_ON = OPW4_MODE in ("1", "2")
# OPW4 v0.2 (wcore WCORER330.7, 12-07 PST, Claude Code; RIG ONLY): SGLANG_K31_OPROJ_W4=2 also lets the KDA layer ask its producer
# (wkda KFMX4, SGLANG_K31_KDA_KFLOW_MX4=1) for an MXFP4 o_proj input whenever opw4_mx4_ready() says the W4A4 push takes the call.
OPW4_MX4 = OPW4_MODE == "2"
OPW4_CALLS = {"mxfp8": 0, "mxfp4": 0, "layers": 0, "inexact_layers": 0, "bytes": 0}
_W4PRE: dict = {}  # (act, n, k, rows, tactic) -> W4PreGemm (None: the kernel refused that shape)


def _prepush_ranges(spec):
    rr = []
    for part in spec.replace(" ", "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            rr.append((int(lo), int(hi or lo)))
    return tuple(rr)


_PREPUSH_ROWS = _prepush_ranges(_PREPUSH_ROWS_SPEC)


def prepush_tactic(rows: int):
    """The push tactic for ``rows`` global rows, or None (not in the rows word or the table)."""
    if not any(lo <= rows <= hi for lo, hi in _PREPUSH_ROWS):
        return None
    if _V17_CHECK and 576 < rows <= _V17_TOP and not _v17_gate(rows):  # PREPUSH v1.7: a refused R runs the stock pair
        return None
    for lo, hi, tac in PREPUSH_TACTICS:
        if lo <= rows <= hi:
            return tac
    return None


def _v17_log(msg: str) -> None:
    import logging

    logging.getLogger(__name__).warning("K3 vLLM split delta: %s", msg)


def _v17_gate(rows: int) -> bool:
    """PREPUSH v1.7 check: whether V17 may push at ``rows``. The first call inside a capture at ``rows`` closes its checks
    (the bucket's eager warm-up is over), logs the bucket's verdict, and refuses a bucket that was never checked."""
    st = _V17_STAT.setdefault(rows, [0, 0, 0.0, False, False])
    if not st[3] and torch.cuda.is_current_stream_capturing():
        st[3] = True
        st[4] = st[4] or st[0] == 0
        _v17_log(f"PREPUSH_V17_CHECK bucket={rows} equal={int(st[0] > 0 and st[1] == 0)} maxabs={st[2]:g} checks={st[0]} "
                 f"mismatched={st[1]} engaged={int(not st[4])} closed=capture")
    return not st[4]


def _v17_ref(o_proj, x):
    """PREPUSH v1.7 check: A's o_proj partial for this armed eager call (the stock GEMM, quant_method.apply, on the same
    input), or None when no check runs."""
    if not _V17_CHECK or _ARMED is None or torch.cuda.is_current_stream_capturing():
        return None
    rows = _ARMED[1]
    st = _V17_STAT.get(rows)
    if not 576 < rows <= _V17_TOP or (st is not None and (st[3] or st[4])) or prepush_tactic(rows) is None:
        return None
    ref = o_proj.quant_method.apply(o_proj, x, bias=None)
    if ref.dtype != torch.bfloat16 or ref.dim() != 2 or ref.shape[0] != rows or not ref.is_contiguous():
        _log_once(("pp_v17_ref", rows), f"PREPUSH_V17_CHECK bucket={rows}: stock partial {ref.dtype} {tuple(ref.shape)}: no check")
        return None
    return ref


def _v17_barrier() -> None:
    """Every rank of the SP group has finished its stream work so far (a group all-reduce the host waits for)."""
    t = torch.zeros(1, dtype=torch.int32, device=_COMM.device)
    torch.distributed.all_reduce(t, group=_COMM.group)
    t.item()


def _v17_cmp(got, want):
    """(differing words, max |difference| over them) of two tuples of same-shaped tensors, compared bit for bit."""
    words, mx = 0, 0.0
    for a, b in zip(got, want):
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        d = a.view(bits) != b.view(bits)
        c = int(d.sum())
        words += c
        if c and a.is_floating_point():
            mx = max(mx, float((a.float() - b.float())[d].abs().max()))
    return words, mx


def _v17_random_like(q, seed: int):
    """Seeded random E4M3 bytes shaped like q, without the NaN codes 0x7f / 0xff."""
    g = torch.Generator(device=q.device)
    g.manual_seed(seed)
    b = torch.randint(0, 256, tuple(q.shape), dtype=torch.uint8, device=q.device, generator=g)
    return torch.where((b & 0x7F) == 0x7F, b ^ 1, b).view(torch.float8_e4m3fn)


def _v17_check(chk, snap, live, run, random_ok: bool) -> None:
    """PREPUSH v1.7 check, eager only. ``live`` (prefix, blocks, out) hold the push pair's result (push GEMM + reduce
    push=False) on the warm-up's activations and ``snap`` the state before it. (1) Random MXFP8 activations (seeded bytes,
    the call's scales) through both pairs on the same weights, on scratch copies of ``snap``. (2) Last, so that every buffer
    this reduce writes ends with A's values: restore ``snap`` and run A's pair (stock partial + reduce push=True) in place.
    Each pair starts after every rank's slots are re-armed (group barrier). Bit-for-bit compares of prefix / blocks / out,
    agreed over the SP group (MAX); a group mismatch refuses ``rows`` for good."""
    ref, rows, n, k, rnd = chk
    got = tuple(t.clone() for t in live)
    st = _V17_STAT.setdefault(rows, [0, 0, 0.0, False, False])
    rwords, rmx = -1, 0.0
    o_proj, q, s, w, ws, gemm, pa = rnd
    if random_ok and gemm is not None and pa is not None:
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        qr = _v17_random_like(q, 1000003 * rows + st[0])
        pushed_state, ref_state = tuple(t.clone() for t in snap), tuple(t.clone() for t in snap)
        _v17_barrier()
        part = torch.empty((rows, w.shape[0]), dtype=torch.bfloat16, device=q.device)
        gemm(qr, s, w, ws, part, push_args=pa)  # the push GEMM's epilogue fills the owners' recv[parity] slots
        run(False, part, *pushed_state)
        _v17_barrier()
        run(True, o_proj.quant_method.apply(o_proj, Mxfp8SwizzledInput(qr, s), bias=None), *ref_state)
        rwords, rmx = _v17_cmp(pushed_state, ref_state)
    _v17_barrier()
    for t, s0 in zip(live, snap):
        t.copy_(s0)
    run(True, ref, *live)
    words, mx = _v17_cmp(got, live)
    nz = float((ref != 0).float().mean())  # share of nonzero words of the stock partial: a degenerate warm-up input reads ~0
    flag = torch.tensor([int(words > 0 or rwords > 0)], dtype=torch.int32, device=ref.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=_COMM.group)
    bad = int(flag.item())
    st[0] += 1
    st[1] += bad
    st[2] = max(st[2], mx, rmx)
    st[4] = st[4] or bool(bad)
    first = ("pp_v17_chk", rows, n, k) not in _LOGGED
    _LOGGED.add(("pp_v17_chk", rows, n, k))
    if first or words or rwords > 0 or (bad and st[1] <= 8):
        _v17_log(f"PREPUSH_V17_CHECK bucket={rows} equal={int(words == 0 and rwords <= 0)} maxabs={max(mx, rmx):g} "
                 f"group_equal={int(not bad)} warmup_words={words} warmup_nonzero={nz:.3f} random_words={rwords} N={n} K={k} "
                 f"check={st[0]}" + (" REFUSED" if bad else ""))


def _prepush_arm(parity: int, rows: int) -> None:
    """gather(): the port took this layer's read; its o_proj may push into recv[parity]."""
    global _ARMED
    _ARMED = (parity, rows) if PREPUSH_ON else None


def _prepush_gather_check() -> None:
    if _PUSHED:
        raise RuntimeError("K3 vLLM PREPUSH: a pushed o_proj partial reached no reduce before the next gather")


def _prepush_take(partial: torch.Tensor, parity: int) -> bool:
    """reduce(): True when ``partial`` is the placeholder of an o_proj whose GEMM pushed it into recv[parity]."""
    global _ARMED
    _ARMED = None
    if not _PUSHED:
        return False
    e = _PUSHED.pop(partial.data_ptr(), None)
    if e is None or tuple(e[0].shape) != tuple(partial.shape) or _PUSHED:
        _PUSHED.clear()
        raise RuntimeError("K3 vLLM PREPUSH: a pushed o_proj partial reached no reduce (its owners' slots hold it)")
    if e[1] != parity:
        raise RuntimeError("K3 vLLM PREPUSH: parity out of step")
    PREPUSH_CALLS["reduce_nopush"] += 1
    return True


def push_mx(q: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, wscale: torch.Tensor):
    """The pre_push GEMM on MXFP8 operands: q [R, K] E4M3 + s (F8_128x4 swizzled E8M0 bytes), weight [N, K] E4M3 + wscale
    (its 128x4 swizzled scales, as FlashInfer's block_scale_interleave makes them). Returns the placeholder partial [R, N]
    BF16 (never written: only the next reduce takes it, with push=False), or None (the caller runs its stock o_proj)."""
    global _ARMED
    armed = _ARMED
    if armed is None or _COMM is None:
        return None
    parity, rows = armed
    if (
        q.dim() != 2 or q.shape[0] != rows or q.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2 or weight.shape[1] != q.shape[1] or not weight.is_contiguous() or not q.is_contiguous()
    ):  # fmt: skip
        _log_once("pp_operands", f"PREPUSH DECLINED operands rows={rows} q={tuple(q.shape)} w={tuple(weight.shape)}")
        return None
    tac = prepush_tactic(rows)
    if tac is None:
        _log_once(("pp_rows", rows), f"PREPUSH DECLINED rows={rows} (rows word {_PREPUSH_ROWS_SPEC!r} / table)")
        return None
    c = _COMM
    n, k = weight.shape
    key = (n, k, rows, tac)
    gemm = _PRE.get(key, False)
    if gemm is False:
        if torch.cuda.is_current_stream_capturing():
            _log_once(("pp_capture", rows), f"PREPUSH DECLINED rows={rows}: first seen inside a graph capture")
            return None
        prewait = __import__(_ROOT + ".gemm.sm107.prewait", fromlist=["Mxfp8PreGemm"])
        try:
            gemm = prewait.Mxfp8PreGemm(  # PREPUSH v1.5: swap_ab rows take PREPUSH_SWAP_PUSH
                n, k, rows, tac, use_pdl=True, prewait=4, push=PREPUSH_SWAP_PUSH if tac[2] else 3, device=c.device
            )
        except ValueError as e:
            gemm = None
            _log_once(("pp_refused", rows), f"PREPUSH DECLINED rows={rows} tactic={tac}: {e}")
        _PRE[key] = gemm
    if gemm is None:
        return None
    pa = _PARGS.get((parity, rows))
    if pa is None:
        if torch.cuda.is_current_stream_capturing():
            _log_once(("pp_capture_args", rows), f"PREPUSH DECLINED rows={rows}: push args first needed inside a capture")
            return None
        prewait = __import__(_ROOT + ".gemm.sm107.prewait", fromlist=["Mxfp8PreGemm"])
        pa = prewait.Mxfp8PreGemm.push_args(
            c.peers[parity], c.rank, rows // c.tp, c.rows_cap // c.tp, rows
        )
        if getattr(gemm, "push", 3) in (4, 6):  # PREPUSH v1.5 / v1.6: form C's map table (this bucket and parity)
            try:
                pe = __import__(_ROOT + ".gemm.sm107.push_epilogue", fromlist=["swap_tmap_table"])
                if gemm.push == 6:  # v1.6: one map per (32-token round, owner)
                    tab = pe.swap_tmap_table_rounds(
                        [int(x) for x in c.peers[parity].tolist()], c.rank, rows // c.tp, c.rows_cap // c.tp, rows, c.device,
                    )
                else:
                    tab = pe.swap_tmap_table(
                        [int(x) for x in c.peers[parity].tolist()], c.rank, rows // c.tp, c.rows_cap // c.tp, rows,
                        tac[0][1], 4, c.device,
                    )
            except (RuntimeError, ValueError, AttributeError) as e:
                _log_once(("pp_tmap", rows), f"PREPUSH DECLINED rows={rows}: form C map table: {e}")
                return None
            _PTMAPS[(parity, rows)] = tab
            pa.view(torch.int64)[3] = tab.data_ptr()
        _PARGS[(parity, rows)] = pa
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=q.device)
    gemm(q, s, weight, wscale, out, push_args=pa)
    _ARMED = None
    _PUSHED[out.data_ptr()] = (out, parity)
    PREPUSH_CALLS["push"] += 1
    _log_once(("pp_engaged", rows, tac), f"PREPUSH ENGAGED rows={rows} tactic={tac} N={n} K={k}")
    if _V17_ON and rows > 576:  # PREPUSH v1.7: one line per bucket for its eager (warm-up) and its graph (capture) use
        cap = torch.cuda.is_current_stream_capturing()
        _log_once(("pp_v17", rows, cap), f"PREPUSH_V17 ENGAGED rows={rows} tactic={tac} graph={int(cap)} N={n} K={k}")
    return out


def _prepush_would_push(rows_x: int, k_x: int, weight: torch.Tensor, w4ok: bool = False) -> bool:  # OPW4 v0.3: + w4ok
    """PREPUSH v1.2 (wcore WCORER161.13): push_mx's declines that need no quantized input, checked before oproj_push quantizes a
    BF16 input, so a declined call adds no kernel. Same tests and log keys as push_mx; no state changes."""
    armed = _ARMED
    if armed is None or _COMM is None:
        return False
    parity, rows = armed
    if (
        rows_x != rows or weight.dtype != torch.float8_e4m3fn or weight.dim() != 2 or weight.shape[1] != k_x
        or not weight.is_contiguous()
    ):  # fmt: skip
        _log_once("pp_operands", f"PREPUSH DECLINED operands rows={rows} x_rows={rows_x} w={tuple(weight.shape)}")
        return False
    tac = prepush_tactic(rows)
    if tac is None:
        _log_once(("pp_rows", rows), f"PREPUSH DECLINED rows={rows} (rows word {_PREPUSH_ROWS_SPEC!r} / table)")
        return False
    n, k = weight.shape
    gemm = _PRE.get((n, k, rows, tac), False)
    if gemm is None:  # the kernel refused this shape before (logged then)
        return False
    if torch.cuda.is_current_stream_capturing() and (gemm is False or (parity, rows) not in _PARGS):
        # OPW4 v0.3 (wcore WCORER331.9): a built W4A8 push (push args, W4A8 gemm, this module's MXFP4 weights) also passes
        w4g = _W4PRE.get(("mxfp8", n, k, rows, tac)) if (w4ok and tac[2] and PREPUSH_SWAP_PUSH in (4, 6)) else None
        if w4g is None or w4g is False or (parity, rows) not in _PARGS:
            _log_once(("pp_capture", rows), f"PREPUSH DECLINED rows={rows}: first seen inside a graph capture")
            return False
        _log_once(("opw4v3_capture", rows), f"OPW4 v0.3 CAPTURE W4A8 rows={rows} N={n} K={k}: a BF16-input o_proj takes its built W4A8 push")
    return True


def _opw4_w4_ready(o_proj) -> bool:
    """OPW4 v0.3: this o_proj's MXFP4 weights exist (cast in an eager call), so its W4A8 push may run inside a capture."""
    if not OPW4_ON:
        return False
    w = getattr(o_proj, "_k31_opw4", None)
    return w is not None and w is not False


def oproj_push(o_proj, x):
    """PREPUSH for a served MXFP8 o_proj (RowParallelLinear, Fp8LinearMethod use_mxfp8 on a FlashInfer CUTLASS / CuTe DSL
    backend): x is MXO-F's Mxfp8SwizzledInput, or a BF16 [R, K] input quantized here by the served linear's own call
    (flashinfer_mxfp8_quantize, 128x4 swizzled scales, alignment 32). Returns push_mx's placeholder, or None."""
    if not PREPUSH_ON or _ARMED is None:
        return None
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput, accepts_mxfp8_swizzled_input

    weight = getattr(o_proj, "weight", None)
    wscale = getattr(o_proj, "weight_scale_inv_swizzled", None)
    if (
        weight is None or wscale is None or getattr(o_proj, "bias", None) is not None
        or not accepts_mxfp8_swizzled_input(o_proj)
    ):  # fmt: skip
        _log_once("pp_layer", "PREPUSH DECLINED: o_proj is not a served MXFP8 linear with swizzled weight scales")
        return None
    if OPW4_ON and _opw4_is_mxfp4(x):  # OPW4 v0.1: W4A4 on an MXFP4 input; no stock path takes MXFP4, so a decline raises
        out = _opw4_push(o_proj, weight.data, wscale, x.data, x.scales, "mxfp4")
        if out is None:
            raise RuntimeError("K3 vLLM OPW4: an MXFP4 o_proj input was declined (rows / tactic / weights); no stock path takes it")
        return out
    if isinstance(x, Mxfp8SwizzledInput):
        q, s = x.data, x.scales
    else:
        if x.dtype != torch.bfloat16 or x.dim() != 2:
            _log_once("pp_bf16", f"PREPUSH DECLINED: input {x.dtype} {tuple(x.shape)}")
            return None
        if not _prepush_would_push(x.shape[0], x.shape[1], weight.data, _opw4_w4_ready(o_proj)):  # PREPUSH v1.2 + OPW4 v0.3
            return None
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        q, s = flashinfer_mxfp8_quantize(x.view(-1, x.shape[-1]), is_sf_swizzled_layout=True, alignment=32)
    if OPW4_ON:  # OPW4 v0.1: W4A8 (MXFP4 weights x this MXFP8 input); a decline runs the served MXFP8 push below
        out = _opw4_push(o_proj, weight.data, wscale, q, s, "mxfp8")
        if out is not None:
            return out
    ref = _v17_ref(o_proj, x) if _V17_CHECK else None  # PREPUSH v1.7 check (word off: None)
    armed = _ARMED
    out = push_mx(q, s, weight.data, wscale)
    if ref is not None and out is not None:
        rows, (n, k) = out.shape[0], weight.shape
        rnd = (o_proj, q, s, weight.data, wscale, _PRE.get((n, k, rows, prepush_tactic(rows))), _PARGS.get((armed[0], rows)))
        _V17_PEND[out.data_ptr()] = (ref, rows, n, k, rnd)
    return out


def _opw4_is_mxfp4(x) -> bool:
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp4SwizzledInput

    return isinstance(x, Mxfp4SwizzledInput)


def _opw4_weights(o_proj, weight: torch.Tensor, wscale: torch.Tensor):
    """OPW4 v0.1: o_proj's MXFP4 weights (packed uint8 [N, K/2], 128x4 swizzled scales), cast once from the served MXFP8 weight's
    exact BF16 value; None when not available (first needed inside a capture, or the dequant is not exact in BF16)."""
    w = getattr(o_proj, "_k31_opw4", None)
    if w is not None:
        return w if w is not False else None
    if torch.cuda.is_current_stream_capturing():
        _log_once("opw4_capture_w", "OPW4 DECLINED: o_proj MXFP4 weights first needed inside a graph capture (MXFP8 push runs)")
        return None
    w4 = __import__("sglang.kernels.ops.gemm.k31_pre.w4", fromlist=["mxfp4_cast"])
    n, k = weight.shape
    s_lin = w4.unswizzle_scales(wscale.reshape(-1), n, k // 32)
    deq = (weight.float().view(n, k // 32, 32) * torch.exp2(s_lin.float() - 127.0).unsqueeze(-1)).view(n, k)
    bf = deq.to(torch.bfloat16)
    inexact = int((bf.float() != deq).sum().item())
    if inexact:
        o_proj._k31_opw4 = False
        OPW4_CALLS["inexact_layers"] += 1
        _log_once(("opw4_inexact", n, k), f"OPW4 DECLINED layer weights {n}x{k}: {inexact} MXFP8 values not exact in BF16 (keeps MXFP8)")
        return None
    q, s = w4.mxfp4_cast(bf, swizzle=True)
    del deq, bf, s_lin
    o_proj._k31_opw4 = (q, s)
    OPW4_CALLS["layers"] += 1
    OPW4_CALLS["bytes"] += q.numel() + s.numel()
    _log_once(("opw4_weights", n, k), f"OPW4 WEIGHTS o_proj {n}x{k} cast to MXFP4 from the served MXFP8 (exact BF16 dequant), "
              f"{q.numel() + s.numel()} bytes a layer, kept beside the MXFP8 weight")
    return (q, s)


def _opw4_pargs(parity: int, rows: int, push: int, tac):
    """push_mx's push arguments for (parity, rows), built the same way (shared cache: the swap rows' push form is the same)."""
    pa = _PARGS.get((parity, rows))
    if pa is not None:
        return pa
    if torch.cuda.is_current_stream_capturing():
        _log_once(("opw4_capture_args", rows), f"OPW4 DECLINED rows={rows}: push args first needed inside a capture")
        return None
    c = _COMM
    prewait = __import__(_ROOT + ".gemm.sm107.prewait", fromlist=["Mxfp8PreGemm"])
    pa = prewait.Mxfp8PreGemm.push_args(c.peers[parity], c.rank, rows // c.tp, c.rows_cap // c.tp, rows)
    try:
        pe = __import__(_ROOT + ".gemm.sm107.push_epilogue", fromlist=["swap_tmap_table"])
        peers = [int(x) for x in c.peers[parity].tolist()]
        if push == 6:
            tab = pe.swap_tmap_table_rounds(peers, c.rank, rows // c.tp, c.rows_cap // c.tp, rows, c.device)
        else:
            tab = pe.swap_tmap_table(peers, c.rank, rows // c.tp, c.rows_cap // c.tp, rows, tac[0][1], 4, c.device)
    except (RuntimeError, ValueError, AttributeError) as e:
        _log_once(("opw4_tmap", rows), f"OPW4 DECLINED rows={rows}: form C map table: {e}")
        return None
    _PTMAPS[(parity, rows)] = tab
    pa.view(torch.int64)[3] = tab.data_ptr()
    _PARGS[(parity, rows)] = pa
    return pa


def _opw4_push(o_proj, weight: torch.Tensor, wscale: torch.Tensor, xq: torch.Tensor, xs: torch.Tensor, act: str):
    """OPW4 v0.1: push_mx with o_proj's MXFP4 weights (act "mxfp8": W4A8 on E4M3 [R, K]; "mxfp4": W4A4 on packed E2M1 [R, K/2]).
    Returns push_mx's placeholder partial, or None (nothing launched, the gather stays armed)."""
    global _ARMED
    armed = _ARMED
    if armed is None or _COMM is None:
        return None
    _log_once("opw4_word", f"OPW4 v0.1 WORD SGLANG_K31_OPROJ_W4=1: W4A8 (tile K 256) on MXFP8 inputs, W4A4 on MXFP4 inputs, "
              f"swap rows, push {PREPUSH_SWAP_PUSH}")
    parity, rows = armed
    n, k = weight.shape
    xdt, xk = (torch.float8_e4m3fn, k) if act == "mxfp8" else (torch.uint8, k // 2)
    if (
        xq.dim() != 2 or xq.shape[0] != rows or xq.dtype != xdt or xq.shape[1] != xk or not xq.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
    ):  # fmt: skip
        _log_once(("opw4_operands", act), f"OPW4 DECLINED operands act={act} rows={rows} x={tuple(xq.shape)} {xq.dtype} w={tuple(weight.shape)}")
        return None
    tac = prepush_tactic(rows)
    if tac is None or not tac[2] or PREPUSH_SWAP_PUSH not in (4, 6):
        _log_once(("opw4_rows", rows), f"OPW4 DECLINED rows={rows}: tactic {tac} push {PREPUSH_SWAP_PUSH} (v0.1: swap rows, push 4 / 6)")
        return None
    w4 = _opw4_weights(o_proj, weight, wscale)
    if w4 is None:
        return None
    c = _COMM
    key = (act, n, k, rows, tac)
    gemm = _W4PRE.get(key, False)
    if gemm is False:
        if torch.cuda.is_current_stream_capturing():
            _log_once(("opw4_capture", act, rows), f"OPW4 DECLINED act={act} rows={rows}: first seen inside a graph capture")
            return None
        mod = __import__(_ROOT + ".gemm.sm107.prewait_w4", fromlist=["W4PreGemm"])
        try:
            gemm = mod.W4PreGemm(n, k, rows, tac, act=act, prewait=mod.W4_PREWAIT, push=PREPUSH_SWAP_PUSH, device=c.device)
        except ValueError as e:
            gemm = None
            _log_once(("opw4_refused", act, rows), f"OPW4 DECLINED act={act} rows={rows} tactic={tac}: {e}")
        _W4PRE[key] = gemm
    if gemm is None:
        return None
    pa = _opw4_pargs(parity, rows, gemm.push, tac)
    if pa is None:
        return None
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=xq.device)
    gemm(xq, xs, w4[0], w4[1], out, push_args=pa)
    _ARMED = None
    _PUSHED[out.data_ptr()] = (out, parity)
    PREPUSH_CALLS["push"] += 1
    OPW4_CALLS[act] += 1
    _log_once(("opw4_engaged", act, rows, tac), f"OPW4 ENGAGED act={act} rows={rows} tactic={tac} N={n} K={k}")
    return out


def opw4_mx4_ready(o_proj) -> bool:
    """OPW4 v0.2: whether oproj_push will take an Mxfp4SwizzledInput (W4A4) for the armed call, so the KDA layer may ask its
    producer for MXFP4. Outside a CUDA-graph capture it builds what the push needs (the layer's MXFP4 weights, the W4A4 GEMM, the
    push arguments) in the caches _opw4_push reads; inside a capture it only looks them up. False -> the layer asks for MXFP8 (W4A8
    or the served push), so no call ever holds an MXFP4 input that the push would decline."""
    if not (OPW4_MX4 and OPW4_ON and PREPUSH_ON) or _ARMED is None or _COMM is None:
        return False
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input

    weight = getattr(o_proj, "weight", None)
    wscale = getattr(o_proj, "weight_scale_inv_swizzled", None)
    if (
        weight is None or wscale is None or getattr(o_proj, "bias", None) is not None
        or not accepts_mxfp8_swizzled_input(o_proj) or weight.data.dtype != torch.float8_e4m3fn
    ):  # fmt: skip
        return False
    weight = weight.data
    parity, rows = _ARMED
    tac = prepush_tactic(rows)
    if tac is None or not tac[2] or PREPUSH_SWAP_PUSH not in (4, 6):
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    w4 = getattr(o_proj, "_k31_opw4", None)
    if w4 is None and not capturing:
        w4 = _opw4_weights(o_proj, weight, wscale)
    if not isinstance(w4, tuple):
        return False
    n, k = weight.shape
    key = ("mxfp4", n, k, rows, tac)
    gemm = _W4PRE.get(key, False)
    if gemm is False:
        if capturing:
            return False
        mod = __import__(_ROOT + ".gemm.sm107.prewait_w4", fromlist=["W4PreGemm"])
        try:
            gemm = mod.W4PreGemm(n, k, rows, tac, act="mxfp4", prewait=mod.W4_PREWAIT, push=PREPUSH_SWAP_PUSH, device=_COMM.device)
        except ValueError as e:
            gemm = None
            _log_once(("opw4_refused", "mxfp4", rows), f"OPW4 DECLINED act=mxfp4 rows={rows} tactic={tac}: {e}")
        _W4PRE[key] = gemm
    if gemm is None:
        return False
    if (parity, rows) not in _PARGS and (capturing or _opw4_pargs(parity, rows, gemm.push, tac) is None):
        return False
    _log_once(("opw4_mx4_ready", rows), f"OPW4 v0.2 MX4 READY rows={rows} tactic={tac}: the KDA layer asks for MXFP4")
    return True
