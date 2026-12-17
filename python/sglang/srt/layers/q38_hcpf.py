"""LLHC2 form c (SGLANG_Q38_HC_PFOLD=1): the TEP4 decode HC write-back folded into the all-reduce epilogues.

A layer's read (mix) arms its write-back with (R, the read's gate partials, the next read's module). The next
all-reduce of that kind (attention: the TP sum; FFN: the decode MoE finalize all-reduce) runs its folded form
(hcpf_kern), which writes combined, y_w = bf16(combined * (1 + w)) and per-warp sums of squares besides y. The
write-back then hands (combined, y_w) on, and the next read runs the split-K down' / up' (hcpf_splitk: rstd from the
sums, xn = y_w * rstd in fp32, next gate partials: 16 slots when the next write-back folds too, else the served
[rows, 8, 4] layout). Captured decode calls of 1..8 rows only (SGLANG_Q38_HC_PFOLD_ROWS; t4d: rows 9-16 take split_k 8,
where a gate warp would load a 1280-column span); anything else (eager, other rows, a site whose operands do not fit) keeps the served path, and the arm is
dropped at the write-back. qwen4_exp's _HCPF handle is the q38_ab toggle.

HCK2 ARD (SGLANG_Q38_HC_ARD=1, read per call, q38_ab key): at an attention fold site whose split-K GEMM already
published (AR1 SR), tp_sum launches nothing; the next read's down' (hcpf_ard, 16 slots, split_k 16) polls the peers'
slot rows itself, sums in rank order and writes y, combined and y_w (bitwise the TP-sum fold -> down'). A read that
cannot take it (8 slots: its write-back stays served) launches the reduce-only TP-sum fold late into the same tensors.

DRAFTS1 (qwen4_exp passes the reads; keys read per call, q38_ab): the next read may be a terminal mixer (no
block_inject_weight: down' gets zero inject columns and its partials go unused), and entry() runs a read with no folded
write-back before it (the MTP layer's first) as yw_ss + down' / up'.
"""
from __future__ import annotations

import os

import torch

from sglang.kernels.ops.gemm import hcpf_kern as K
# MOEC15 #6 probe (q38_ab key, timing only): SM-clock spin in hcpf_finred_w before its stores
_FINRED_DLY = int(os.environ.get("SGLANG_Q38_FINRED_DLY", "0") or 0)
# MOEC17 #6 rung 1 (q38_ab key, bitwise): finred_w counts its blocks into a per-site int32 and the down' polls it
# instead of the PDL grid wait; the up' zeroes it after its grid wait. Every captured site owns one counter (never
# shared across sites or graphs), so a site whose y_w reaches no down' only leaves its own counter growing, unread.
# Modes (rung 1b): 1 = finred fence + red.release, down' relaxed polls + fence; 2 = red.release alone, down' ld.acquire
# polls, no fence; 3 = the mode-1 producer only (down' keeps its grid wait; the counters grow unread).
_FINRED_FW = int(os.environ.get("SGLANG_Q38_FINRED_FW", "0") or 0)
_FW_N = 4096
_FW_BUF: dict = {}  # device -> int32 [_FW_N] zeros (allocated outside capture)
_FW_SEQ = [0]
_FW_PEND = None  # the counter of the finred_w whose y_w the next read's down' consumes
# MOEC18 #6 Lamport mock (mode 4): finred_w also writes y_w (-0.0 cleared) and ss into this site's own copies, which hold
# markers (bf16 0x8000 / -0.0f) until written; down' polls those words instead of a grid wait or a counter; up' writes
# the markers back after its grid wait (down' is their only reader). One pair of copies per captured site, carved from
# per-device pools built outside capture; a site whose copies reach no Lamport down' only rewrites its own, unread.
_LAM_ELEMS = 32 << 20  # bf16 elements (64 MB): rows * 4 * 2560 per site (2 q38_ab arms x graphs bs 1, 2 ~ 12 M)
_LAM_SSN = 1 << 18  # fp32 words: rows * 40 per site
_LAM_BUF: dict = {}  # device -> [lw pool, lss pool, lw offset, lss offset]
from sglang.kernels.ops.gemm import hcpf_splitk as FK

LO, HI = (int(v) for v in os.environ.get("SGLANG_Q38_HC_PFOLD_ROWS", "1:8").split(":"))
# 16: a folded read whose write-back is folded too writes one gate slot per down' split (640 columns) and the next
# P' sums 16; 8 keeps the served [rows, 8, 4] layout everywhere (down' then reads a 1280-column span per warp).
SLOTS = int(os.environ.get("SGLANG_Q38_HC_PFOLD_SLOTS", "16"))
assert SLOTS in K.NPINS, SLOTS
_arm = None  # (kind, rows, R, partials [rows, 32], next read's GatedResidual)
_out = None  # (y, combined, yw, ss, next read)
_pend = None  # (yw, ss, next read)
_seen: set = set()
_warm: set = set()
_ard_warm: set = set()  # (rows, npin, rank) with hcpf_ard compiled
_ARD_CNT: dict = {}  # device -> hcpf_ard reader counters (int32 [16], allocated outside capture)


def _ard_on() -> bool:
    return SLOTS == 16 and os.environ.get("SGLANG_Q38_HC_ARD", "0") == "1"


def _ard_maybe() -> bool:
    return SLOTS == 16 and (os.environ.get("SGLANG_Q38_HC_ARD", "0") == "1"
                            or "SGLANG_Q38_HC_ARD" in os.environ.get("SGLANG_Q38_AB_ARMS", ""))


def _ard_ok(hc, rows) -> bool:
    if SLOTS != 16 or not 1 <= rows <= 8:
        return False
    td, _ = _tactics(hc, rows)
    return td.mma_m == 64 and td.mma_n == 8 and td.split_k == 16


class _Ard:
    """An attention fold site left to the next read's down' (y / combined / y_w allocated, not yet written)."""

    __slots__ = ("op", "x", "slot", "R", "part", "normw", "y", "comb")

    def __init__(self, op, x, slot, R, part, normw, y, comb):
        self.op, self.x, self.slot, self.R, self.part, self.normw, self.y, self.comb = (
            op, x, slot, R, part, normw, y, comb)

    def late(self, yw):
        """The served reduce-only TP-sum fold into this site's tensors; returns its ss."""
        rows, op = self.x.shape[0], self.op
        ss = torch.empty((rows, K.NPP * K.HC), dtype=torch.float32, device=yw.device)
        K._tp_fold_fn(op.rank, self.part.shape[1] // K.HC, True, os.environ.get("SGLANG_Q38_HC_GE", "0") == "1")(
            self.x.data_ptr(), self.x.stride(0) * 2, self.y.data_ptr(), op.peers[0], op.peers[1], op.peers[2],
            op.peers[3], int(self.slot), self.R.data_ptr(), self.part.data_ptr(), self.normw.data_ptr(),
            self.comb.data_ptr(), yw.data_ptr(), ss.data_ptr(), op.state, int(rows), K.TA._stream())
        _say("ard-late", rows)
        return ss


def _say(site, rows):
    if (site, rows) not in _seen:
        _seen.add((site, rows))
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(f"HCPF_ENGAGED rank={rank} site={site} rows={rows}", flush=True)


def _tactics(hc, rows):
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_tactic, permute_pad_up_weight

    if hc._mix_up_weight_padded is None:
        hc._mix_up_weight_padded = permute_pad_up_weight(hc.input_mix_weight_up.weight.data, hc.hc_count)
    k = hc.hc_count * hc.hidden_size
    low = hc.input_mix_weight_down.weight.shape[0]
    td = _get_tactic(rows, low, k)
    tu = _get_tactic(rows, k, hc._mix_up_weight_padded.shape[1])
    return (FK.SplitKTactic(td.mma_m, td.mma_n, td.split_k, td.ab_stages),
            FK.SplitKTactic(tu.mma_m, tu.mma_n, tu.split_k, tu.ab_stages))


def _next_ok(hc, rows) -> bool:
    inj = hc._modules.get("block_inject_weight")  # None: a terminal mixer (DRAFTS1), zero inject columns
    if not (getattr(hc, "_jit_mix_ok", False) and hc.hc_count == K.HC and hc.hidden_size == K.H
            and rows <= hc._splitk_mix_max_rows and hc.config.hc_per_branch_norm
            and (inj is None or inj.weight.dtype == torch.bfloat16)
            and hc.hc_norm.weight.dtype == torch.bfloat16 and hc.params_dtype == torch.bfloat16):
        return False
    td, _ = _tactics(hc, rows)
    return td.mma_n == 8 and td.split_k in (8, 16)


_ZINJ: dict = {}  # device -> zero inject [4, 4 * H] for terminal mixers (allocated outside capture)


def _inject(hc):
    inj = hc._modules.get("block_inject_weight")
    if inj is not None:
        return inj.weight.data
    dev = hc.hc_norm.weight.device
    if dev not in _ZINJ:
        assert not torch.cuda.is_current_stream_capturing(), "HCPF terminal mixer: zero inject first built in capture"
        _ZINJ[dev] = torch.zeros((K.HC, K.HC * K.H), dtype=torch.bfloat16, device=dev)
    return _ZINJ[dev]


def _fw_drop(rows):
    """A finred_w counter whose y_w reached no FW down': it is this site's own, so it only grows, unread."""
    from sglang.kernels.ops.q38_engaged import log_captured
    log_captured("SGLANG_Q38_FINRED_FW_DROP", rows, "rows=%d", rows)


def _fw_maybe() -> bool:
    return _FINRED_FW != 0 or "SGLANG_Q38_FINRED_FW" in os.environ.get("SGLANG_Q38_AB_ARMS", "")


def _fw_modes() -> set:
    import re
    return ({_FINRED_FW} | {int(m) for m in re.findall(r'SGLANG_Q38_FINRED_FW"\s*:\s*"(\d)"',
                                                         os.environ.get("SGLANG_Q38_AB_ARMS", ""))}) - {0}


def _lam_pools(dev):
    if dev not in _LAM_BUF:
        lw = torch.empty(_LAM_ELEMS, dtype=torch.bfloat16, device=dev)
        lw.view(torch.int16).fill_(-32768)  # 0x8000
        lss = torch.empty(_LAM_SSN, dtype=torch.float32, device=dev)
        lss.view(torch.int32).fill_(-2147483648)  # 0x80000000
        _LAM_BUF[dev] = [lw, lss, 0, 0]
    return _LAM_BUF[dev]


def _run_mix(yw, ss, hc, slots=K.NPIN, fw=None, compile_only=False, fw_acq=False, lam=None):
    rows = yw.shape[0]
    td, tu = _tactics(hc, rows)
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, yw.dtype, yw.device)
    rstd = torch.empty((rows, K.HC), dtype=torch.float32, device=yw.device)
    part = torch.empty((rows, slots * K.HC), dtype=torch.float32, device=yw.device)
    # lam (MOEC18): down' reads the site's Lamport copies (lw as y_w, lss as ss); up' re-marks them
    FK.run_splitk_dense_silu_fold(yw if lam is None else lam[0], w_down.T, t_pad[:rows, :low], True, td,
                                  1.0 / hc.hc_count, ss if lam is None else lam[1], rstd, _inject(hc), part, npp=K.NPP,
                                  eps=hc.hc_norm.variance_epsilon, slots=slots, fw=fw, compile_only=compile_only,
                                  fw_acq=fw_acq, lam=lam is not None)
    mixed = torch.empty((rows, hc.hidden_size), dtype=yw.dtype, device=yw.device)
    FK.run_splitk_dense_gate_fold(t_pad[:rows], hc._mix_up_weight_padded.T, yw, mixed, True, tu, 1.0 / hc.hc_count,
                                  hc.hc_count, rstd, k_real=low, fw=fw, compile_only=compile_only, lam=lam)
    if (fw is not None or lam is not None) and not compile_only:
        from sglang.kernels.ops.q38_engaged import log_captured
        log_captured("SGLANG_Q38_FINRED_FW_HCD", (rows, slots, fw_acq, lam is not None), "acq=%d lam=%d rows=%d slots=%d",
                     int(fw_acq), int(lam is not None), rows, slots)
    return mixed, part


def _run_mix_ard(yw, ard, hc):
    """hcpf_ard down' (the TP sum + fold of `ard`'s site, then the served down') and the served up'."""
    from sglang.kernels.ops.gemm import hcpf_ard as A
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    rows = yw.shape[0]
    td, tu = _tactics(hc, rows)
    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, yw.dtype, yw.device)
    rstd = torch.empty((rows, K.HC), dtype=torch.float32, device=yw.device)
    part = torch.empty((rows, 16 * K.HC), dtype=torch.float32, device=yw.device)
    A.run_splitk_dense_silu_ard(ard.x, ard.op.buffer[ard.slot], ard.R, ard.part, ard.normw, w_down.T,
                                t_pad[:rows, :low], td, 1.0 / hc.hc_count, rstd, hc.block_inject_weight.weight.data,
                                part, yw, ard.comb, ard.y, _ARD_CNT[yw.device], rank=ard.op.rank,
                                eps=hc.hc_norm.variance_epsilon, slots=16)
    mixed = torch.empty((rows, hc.hidden_size), dtype=yw.dtype, device=yw.device)
    FK.run_splitk_dense_gate_fold(t_pad[:rows], hc._mix_up_weight_padded.T, yw, mixed, True, tu, 1.0 / hc.hc_count,
                                  hc.hc_count, rstd, k_real=low)
    return mixed, part


def _ard_compile(R, hc):
    """Eager warmup: compile hcpf_ard for this row count (no launch: it would wait for a publish)."""
    from sglang.kernels.ops.gemm import hcpf_ard as A
    from sglang.kernels.ops.gemm.hc_mix_splitk import _get_scratch

    rows, dev = R.shape[0], R.device
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if dev not in _ARD_CNT:
        _ARD_CNT[dev] = A.ard_counter(dev)
    td, _ = _tactics(hc, rows)
    w_down = hc.input_mix_weight_down.weight.data
    low = w_down.shape[0]
    t_pad = _get_scratch(low, torch.bfloat16, dev)
    bf, f32 = torch.bfloat16, torch.float32
    for npin in sorted({K.NPIN, SLOTS}):
        A.run_splitk_dense_silu_ard(
            torch.zeros((rows, K.H), dtype=bf, device=dev), torch.zeros((4, 32 * K.H), dtype=bf, device=dev),
            torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev), torch.zeros((rows, npin * K.HC), dtype=f32, device=dev),
            hc.hc_norm.weight.data, w_down.T, t_pad[:rows, :low], td, 1.0 / hc.hc_count,
            torch.zeros((rows, K.HC), dtype=f32, device=dev), hc.block_inject_weight.weight.data,
            torch.zeros((rows, 16 * K.HC), dtype=f32, device=dev), torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev),
            torch.zeros((rows, K.HC * K.H), dtype=bf, device=dev), torch.zeros((rows, K.H), dtype=bf, device=dev),
            _ARD_CNT[dev], rank=rank, eps=hc.hc_norm.variance_epsilon, slots=16, compile_only=True)
        _ard_warm.add((rows, npin, rank))


def _slots(hc, rows) -> int:
    """SLOTS where down' has a split per slot (split_k 16 at rows <= 8 on the TEP tactic); else the served 8."""
    return SLOTS if SLOTS != K.NPIN and _tactics(hc, rows)[0].split_k % SLOTS == 0 else K.NPIN


def _will_arm(rows, next_hc) -> bool:
    return (LO <= rows <= HI and next_hc is not None and torch.cuda.is_current_stream_capturing()
            and _next_ok(next_hc, rows))


def arm(kind, R, part, next_hc):
    """Arm the write-back that follows this read; eager calls only compile the next read's kernels."""
    global _arm
    _arm = None
    rows = R.shape[0]
    if not (LO <= rows <= HI) or next_hc is None or not _next_ok(next_hc, rows):
        return
    if not torch.cuda.is_current_stream_capturing():
        _inject(next_hc)
        if rows not in _warm:  # eager warmup: compile down' / up' outside any capture
            _warm.add(rows)
            yw = torch.zeros((rows, K.HC * K.H), dtype=torch.bfloat16, device=R.device)
            for slots in {K.NPIN, _slots(next_hc, rows)}:
                _run_mix(yw, torch.ones((rows, K.NPP * K.HC), dtype=torch.float32, device=R.device), next_hc, slots)
            if _fw_maybe():  # MOEC17 FW: counters and the FW down' / up' / finred_w builds, outside capture
                if R.device not in _FW_BUF:
                    _FW_BUF[R.device] = torch.zeros(_FW_N, dtype=torch.int32, device=R.device)
                from sglang.kernels.ops.gemm import hcpf_finred as FR
                modes = _fw_modes()
                for acq in {m == 2 for m in modes if m in (1, 2)}:
                    for slots in {K.NPIN, _slots(next_hc, rows)}:
                        _run_mix(yw, torch.ones((rows, K.NPP * K.HC), dtype=torch.float32, device=R.device), next_hc,
                                 slots, fw=_FW_BUF[R.device][:1], compile_only=True, fw_acq=acq)
                if 4 in modes:  # MOEC18 Lamport: pools, and the Lamport down' / up' builds
                    _lam_pools(R.device)
                    lw = torch.zeros((rows, K.HC * K.H), dtype=torch.bfloat16, device=R.device)
                    lss = torch.zeros((rows, K.NPP * K.HC), dtype=torch.float32, device=R.device)
                    for slots in {K.NPIN, _slots(next_hc, rows)}:
                        _run_mix(yw, torch.ones((rows, K.NPP * K.HC), dtype=torch.float32, device=R.device), next_hc,
                                 slots, compile_only=True, lam=(lw, lss))
                for m in {m if m in (2, 4) else 1 for m in modes}:
                    for npin in {K.NPIN, SLOTS}:
                        FR._module_w(npin, fw=m)
        if kind == "attn" and _ard_maybe() and _ard_ok(next_hc, rows) and not any(k[0] == rows for k in _ard_warm):
            _ard_compile(R, next_hc)
        return
    wide = part is not None and part.numel() == rows * 16 * K.HC
    if (part is None or part.dtype != torch.float32 or part.numel() not in (rows * K.NPIN * K.HC, rows * 16 * K.HC)
            or not part.is_contiguous() or R.dtype != torch.bfloat16 or tuple(R.shape) != (rows, K.HC * K.H)
            or not R.is_contiguous()):
        if wide:
            raise RuntimeError("LLHC2 HC fold: 16-slot partials for a write-back that cannot fold")
        return
    _arm = (kind, rows, R, part.view(rows, -1), next_hc)


def wants(kind, rows) -> bool:
    return _arm is not None and _arm[0] == kind and _arm[1] == rows


def warm_finalize(comm, top_k, wdtype):
    for npin in {K.NPIN, SLOTS}:
        for ge in K.ge_variants():
            K._finalize_module(comm.world_size, top_k, wdtype, npin, ge)


def tp_sum(op, x, slot, pub=False):
    """pub (AR1 SR): the split-K GEMM already published x to the peers' slot; the folded TP sum runs reduce-only."""
    global _arm, _out
    (_, rows, R, part, nxt), _arm = _arm, None
    if pub and _ard_on() and (rows, part.shape[1] // K.HC, op.rank) in _ard_warm and _ard_ok(nxt, rows):
        assert op.takes(x) and 0 <= slot < K.TA.SLOTS and op.early and op.use_pdl and x.is_contiguous()
        y = torch.empty((rows, K.H), dtype=torch.bfloat16, device=x.device)
        comb = torch.empty((rows, K.HC * K.H), dtype=torch.bfloat16, device=x.device)
        yw = torch.empty_like(comb)
        _out = (y, comb, yw, _Ard(op, x, slot, R, part, nxt.hc_norm.weight.data, y, comb), nxt)
        _say("attn-ard", rows)
        return y
    y, comb, yw, ss = K.tp_sum_fold(op, x, slot, R, part, nxt.hc_norm.weight.data, pub)
    _out = (y, comb, yw, ss, nxt)
    _say("attn", rows)
    return y


def finalize(gemm2_out, idx, weights, shared, gate, comm):
    global _arm, _out
    (_, rows, R, part, nxt), _arm = _arm, None
    y, comb, yw, ss = K.finalize_fold(gemm2_out, idx, weights, shared, gate, comm, R, part, nxt.hc_norm.weight.data)
    _out = (y, comb, yw, ss, nxt)
    _say("ffn", rows)
    return y


def finalize_f(fin, weights, gate):
    """MOEC8 F form: the engine published its rows into the rings (q38_fin_f); the folded finalize is reduce-only."""
    global _arm, _out
    from sglang.kernels.ops.gemm import hcpf_finred as FR

    (_, rows, R, part, nxt), _arm = _arm, None
    ring, slot, tids = fin
    global _FW_PEND
    fw = lam = None
    if _FINRED_FW == 4:  # MOEC18 Lamport mock: this site's own copies
        if _FW_PEND is not None:
            _fw_drop(rows)
        if R.device not in _LAM_BUF:
            raise RuntimeError("MOEC18 LAM: Lamport pools not built outside capture")
        b = _LAM_BUF[R.device]
        n1, n2 = rows * K.HC * K.H, rows * K.NPP * K.HC
        if b[2] + n1 > _LAM_ELEMS or b[3] + n2 > _LAM_SSN:
            raise RuntimeError("MOEC18 LAM: more captured finred_w sites than Lamport copies")
        lam = (b[0][b[2]:b[2] + n1].view(rows, K.HC * K.H), b[1][b[3]:b[3] + n2].view(rows, K.NPP * K.HC))
        b[2] += n1
        b[3] += n2
    elif _FINRED_FW:
        if _FW_PEND is not None:
            _fw_drop(rows)
        if R.device not in _FW_BUF:
            raise RuntimeError("MOEC17 FW: counters not built outside capture")
        i = _FW_SEQ[0]
        _FW_SEQ[0] += 1
        if i >= _FW_N:
            raise RuntimeError("MOEC17 FW: more captured finred_w sites than counters")
        fw = _FW_BUF[R.device][i:i + 1]
    y, comb, yw, ss = FR.finred(ring.buffer, slot, tids, weights, gate, R, part, nxt.hc_norm.weight.data,
                                dly_clk=_FINRED_DLY, fw=fw, fw_mode=2 if _FINRED_FW == 2 else 1, lam=lam)
    _FW_PEND = lam if lam is not None else (None if _FINRED_FW == 3 else fw)
    if _FINRED_DLY:
        from sglang.kernels.ops.q38_engaged import log_captured
        log_captured("SGLANG_Q38_FINRED_DLY", (rows, _FINRED_DLY), "clk=%d rows=%d", _FINRED_DLY, rows)
    if fw is not None or lam is not None:
        from sglang.kernels.ops.q38_engaged import log_captured
        log_captured("SGLANG_Q38_FINRED_FW", (rows, part.shape[1], _FINRED_FW), "mode=%d rows=%d npin=%d", _FINRED_FW, rows,
                     part.shape[1] // K.HC)
    _out = (y, comb, yw, ss, nxt)
    _say("ffn-f", rows)
    return y


def combine(block):
    """(combined, y_w) when `block` is the folded all-reduce's output; None otherwise (any arm is dropped)."""
    global _arm, _out, _pend
    out, _out, dropped, _arm = _out, None, _arm, None
    if out is None:
        if dropped is not None:
            if dropped[3].shape[1] != K.NPIN * K.HC:  # the served combine reads the [rows, 8, 4] layout only
                raise RuntimeError("LLHC2 HC fold: an armed write-back with 16-slot partials was not folded")
            _say("dropped-" + dropped[0], dropped[1])
        return None
    y = out[0]
    if block.data_ptr() != y.data_ptr() or block.shape != y.shape:
        raise RuntimeError("LLHC2 HC fold: the write-back's block output is not the folded all-reduce's output")
    _pend = (out[2], out[3], out[4])
    return out[1], out[2]


_ENTRY_WARM: set = set()


def entry(c, hc, next_hc):
    """DRAFTS1 site A: a read with no folded write-back before it (normalized_input None) as yw_ss + down' / up'.
    Returns (mixed, y_w, next gate partials [rows, slots, 4]) in capture; None otherwise (eager compiles)."""
    rows = c.shape[0]
    if not (LO <= rows <= HI and c.dim() == 2 and c.dtype == torch.bfloat16 and c.is_contiguous()
            and c.shape[1] == K.HC * K.H and _next_ok(hc, rows)):
        return None
    if not torch.cuda.is_current_stream_capturing():
        if rows not in _ENTRY_WARM:
            _ENTRY_WARM.add(rows)
            yw, ss = K.yw_ss(c, hc.hc_norm.weight.data)
            for slots in {K.NPIN, _slots(hc, rows)}:
                _run_mix(yw, ss, hc, slots)
        return None
    yw, ss = K.yw_ss(c, hc.hc_norm.weight.data)
    slots = _slots(hc, rows) if _will_arm(rows, next_hc) else K.NPIN
    mixed, part = _run_mix(yw, ss, hc, slots)
    _say("entry", rows)
    return mixed, yw, part.view(rows, slots, K.HC)


def mix(normed, hc, next_hc=None):
    """(mixed, next gate partials [rows, slots, 4]) when `normed` is a fold's y_w; None otherwise. `next_hc`: the
    read after this read's write-back (None: that write-back stays served), which picks the slot count."""
    global _pend, _FW_PEND
    pend, _pend = _pend, None  # a pend is for the very next read only; anything else leaves it stale
    fw, _FW_PEND = _FW_PEND, None
    if pend is None:
        if fw is not None:
            _fw_drop(-1)
        return None
    yw, ss, nxt = pend
    ard = ss if isinstance(ss, _Ard) else None
    if normed is None or normed.data_ptr() != yw.data_ptr():
        if ard is not None:  # ARD: y / combined / y_w are still unwritten and the slot unread
            ard.late(yw)
        if fw is not None:
            _fw_drop(yw.shape[0])
        return None
    if nxt is not hc:
        raise RuntimeError("LLHC2 HC fold: y_w reached a read other than the one its write-back was armed for")
    slots = _slots(hc, yw.shape[0]) if _will_arm(yw.shape[0], next_hc) else K.NPIN
    if ard is not None and slots == 16:
        mixed, part = _run_mix_ard(yw, ard, hc)
    else:
        lam = fw if isinstance(fw, tuple) else None  # MOEC18 Lamport: (lw, lss) of the site that wrote y_w
        mixed, part = _run_mix(yw, ard.late(yw) if ard is not None else ss, hc, slots, fw=None if lam else fw,
                               fw_acq=_FINRED_FW == 2, lam=lam)
    _say("mix", yw.shape[0])
    # [rows, slots, 4]: a served write-back reads 2-D partials as extend gate totals and recomputes the gate from
    # residuals[1], which here is y_w, not xn (pf4/pf5 G1c and AL failure before PLE layers and the last layer)
    return mixed, part.view(part.shape[0], slots, K.HC)
