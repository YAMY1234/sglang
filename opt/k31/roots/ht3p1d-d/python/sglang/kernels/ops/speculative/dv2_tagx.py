# dv2 TAGX v0.3 (DV2R138.20, 12-03 PST, Claude Code; VR200 internal; plain ASCII; RIG ONLY until a bundle arm reads it).
# v0.3 = v0.1 + EPCHK (the epoch cross-check, DESIGN_RSRFOLD_1203 s12; LEAD_ANSWER 12-03 16:41:42 R3). v0.2 was TAGEPI's (parked).
"""FOLD-T transport for RSR16W's fused slot gather: a push kernel that never waits and a poll kernel that writes the served recv layout.

Kernels = kit rfpt v2's _k_tpush / _k_tpoll (priced in gpool dlc 20261203-111602-dv2-rfpt2-cfb1: bit-equal to NCCL's gather on every
arm / size / rank, plant 200 us late equal 6 / 6, TEST twins nopoll / anytag caught), unchanged except names, the deadline argument and
the plant helper copy. Design and edges T1-T6: lanes/dv2/DESIGN_RSRFOLD_1203.md section 6.

Protocol (one call = push then poll on the caller's stream; both grids fixed per instance, every CTA runs every call):
  push (NBW CTAs x 1024 threads, never waits): each thread takes one 8-byte pair (2 x 32-bit words) of this rank's slot and stores it to
    EVERY rank p (remote ranks first, own last) as two 64-bit tagged words (ep mod 2^32) << 32 | word with ONE st.relaxed.sys.global.v2.b64
    through rank p's unicast symmetric-memory address (IPC / fabric alias inside one NVLink domain, ruling R2), half ep & 1, at
    [half][RANK][2 x pair]. PTX 8.2.4: a vector access is a set of scalar accesses of at most 64 bits, so each 64-bit element carries its
    own tag; the poll checks both elements' tags.
  poll (NBP CTAs x 1024 threads): each thread re-reads one pair of its OWN buffer with ld.relaxed.sys.global.v2.b64 until both tags equal
    ep mod 2^32 (signed 32-bit difference 0). A newer tag (difference > 0) or the deadline -> trap (fail closed: nothing after it is
    written, the epoch does not advance). The data words go straight to the recv rows (picks [world x c, S] int64, q [world x c, S, K] FP32).
  Epochs: device int64 per CTA (start 1, +1 a call by thread 0 after bar.sync); graph replays read and advance device memory.
  Reuse (T2): a rank pushes half h at call e + 2 only after its poll of e + 1 completed (stream order), which saw every rank's e + 1 words,
    each pushed after that rank's poll of e completed; a read that saw a later call's word sees a newer tag and traps (loud, never silent).
  Forward progress: the push never waits; the poll waits only on other GPUs' push kernels; no CTA waits on a CTA of its own GPU.
  EPCHK (v0.3; DESIGN_RSRFOLD_1203 s12): a stale epoch read can no longer pass silently on its own. Each poll CTA p checks its epoch n
    against ep_w[p % NBW], written by the push grid launched IMMEDIATELY before it on the same stream (both normal launches: visible by
    stream order, PG 3.1.4), which must read n + 1; each push CTA j checks its epoch against ep_r[j % NBP] (poll of the previous call),
    which must read n. A mismatch traps before the CTA stores anything (the stores' predicates depend on the check). A stale poll epoch
    (it would read the previous call's half and return the previous call's gather: SILENT) now traps; a stale push epoch (it would
    overwrite the half a slower peer may still be reading, under the old tag: SILENT for that peer) now traps before its first store.
    Only the case in which this rank's push AND poll epochs are both stale by the same amount still passes the local checks; then this
    rank's words for call n never carry tag n, so every peer's poll of call n traps at its deadline (DESIGN_RSRFOLD_1203 s12).
Construction is COLLECTIVE (every rank of the group, eager, outside graph capture, same arguments): (1) MIN / MAX vote of grid, deadline,
slot bytes, mutant code, world and a host-name hash (one host only) before any symmetric allocation; (2) buffer zeroed and synced before
the rendezvous (tag 0 never matches: epochs start at 1); (3) `ok` = MIN vote of: buffer_ptrs complete, ptrs[rank] == own buffer, handle
rank == rank. Any decline keeps the caller's other path on every rank. TEST ONLY: mutants ('nopoll', 'anytag'), the push plant, deadlines
under 30 s, the 'nochk' twin (EPCHK off) and the stale-epoch / poll-delay plants (SGLANG_TEST_DV2_TAG=1).
"""
import os
import socket
import zlib

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (  # the stock helpers, unmodified
    _get_flat_tid,
    _sync_threads,
)

TAGX_VERSION = "0.3"
_MUTS = {"": 0, "nopoll": 1, "anytag": 2, "nochk": 3}


@triton.jit
def _tag_delay(ns, pred):  # TEST ONLY plant: spin on %globaltimer for ns (= dv2_mmx v0.59 _mmx_delay)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p<2>;
            .reg .u64 %t<2>;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $2, 1;
            @!%p0 bra tag_delay_end;
            mov.u64 %t0, %globaltimer;
            tag_delay_spin:
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p1, %t1, $1;
            @%p1 bra tag_delay_spin;
            tag_delay_end:
        }
        """,
        "=r,l,r", args=[ns, pred.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _tg_trap_if(bad):  # EPCHK: trap in every thread whose bad != 0; returns 0 (the callers' store predicates depend on it)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            setp.ne.s32 %p, $1, 0;
            @%p trap;
            mov.u32 $0, 0;
        }
        """,
        "=r,r", args=[bad], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _tg_st2(addr, w0, w1, ep32, pred):  # one st.relaxed.sys.global.v2.b64 of {ep32:w0, ep32:w1}
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            .reg .b64 %a, %b;
            setp.ne.s32 %p, $5, 0;
            mov.b64 %a, {$2, $4};
            mov.b64 %b, {$3, $4};
            @%p st.relaxed.sys.global.v2.b64 [$1], {%a, %b};
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r,r,r,r", args=[addr, w0, w1, ep32, pred], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _tg_ld64(addr, pred):  # one plain 8-byte load in EVERY thread (a scalar tl.load / tl.store is not per-thread in Triton)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            mov.b64 $0, 0;
            setp.ne.s32 %p, $2, 0;
            @%p ld.global.b64 $0, [$1];
        }
        """,
        "=l,l,r", args=[addr, pred], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _tg_st64(addr, v, pred):  # one plain 8-byte store in EVERY thread
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            setp.ne.s32 %p, $3, 0;
            @%p st.global.b64 [$1], $2;
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l,r", args=[addr, v, pred], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _tg_poll(addr, ep32, pred, deadline_ns):  # spin until both tags == ep32; newer tag or deadline -> trap; returns {w1:w0}
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %pm, %pk, %pa, %pd;
            .reg .b64 %a, %b;
            .reg .b32 %d0, %h0, %d1, %h1;
            .reg .u64 %t0, %t1;
            mov.b64 $0, 0;
            setp.ne.s32 %pm, $3, 0;
            @!%pm bra tgp_end;
            mov.u64 %t0, %globaltimer;
            tgp_spin:
            ld.relaxed.sys.global.v2.b64 {%a, %b}, [$1];
            mov.b64 {%d0, %h0}, %a;
            mov.b64 {%d1, %h1}, %b;
            sub.s32 %h0, %h0, $2;
            sub.s32 %h1, %h1, $2;
            setp.gt.s32 %pa, %h0, 0;
            setp.gt.or.s32 %pa, %h1, 0, %pa;
            @%pa trap;
            setp.eq.s32 %pk, %h0, 0;
            setp.eq.and.s32 %pk, %h1, 0, %pk;
            @%pk bra tgp_got;
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %pd, %t1, $4;
            @%pd bra tgp_spin;
            trap;
            tgp_got:
            mov.b64 $0, {%d0, %d1};
            tgp_end:
        }
        """,
        "=l,l,r,r,l", args=[addr, ep32, pred, deadline_ns], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _tg_poll_nopoll(addr, ep32, pred, deadline_ns):  # TEST ONLY twin: one read, data taken whatever the tags say
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %pm;
            .reg .b64 %a, %b;
            .reg .b32 %d0, %h0, %d1, %h1;
            mov.b64 $0, 0;
            setp.ne.s32 %pm, $3, 0;
            @!%pm bra tgn_end;
            ld.relaxed.sys.global.v2.b64 {%a, %b}, [$1];
            mov.b64 {%d0, %h0}, %a;
            mov.b64 {%d1, %h1}, %b;
            mov.b64 $0, {%d0, %d1};
            tgn_end:
        }
        """,
        "=l,l,r,r,l", args=[addr, ep32, pred, deadline_ns], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _tg_poll_anytag(addr, ep32, pred, deadline_ns):  # TEST ONLY twin: any nonzero tag accepted (the stale-Lamport bug)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %pm, %pk, %pd;
            .reg .b64 %a, %b;
            .reg .b32 %d0, %h0, %d1, %h1;
            .reg .u64 %t0, %t1;
            mov.b64 $0, 0;
            setp.ne.s32 %pm, $3, 0;
            @!%pm bra tga_end;
            mov.u64 %t0, %globaltimer;
            tga_spin:
            ld.relaxed.sys.global.v2.b64 {%a, %b}, [$1];
            mov.b64 {%d0, %h0}, %a;
            mov.b64 {%d1, %h1}, %b;
            setp.ne.s32 %pk, %h0, 0;
            setp.ne.and.s32 %pk, %h1, 0, %pk;
            @%pk bra tga_got;
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %pd, %t1, $4;
            @%pd bra tga_spin;
            trap;
            tga_got:
            mov.b64 $0, {%d0, %d1};
            tga_end:
        }
        """,
        "=l,l,r,r,l", args=[addr, ep32, pred, deadline_ns], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit(do_not_specialize=["npair", "maxw", "plant_ns", "stale"])
def _tagx_push(src_ptr, ptrs_ptr, ep_ptr, epr_ptr, npair, maxw, plant_ns, stale, RANK: tl.constexpr, WORLD: tl.constexpr,
               NBK: tl.constexpr, NBP: tl.constexpr, BLOCK: tl.constexpr, PLANT: tl.constexpr, CHK: tl.constexpr):
    # src_ptr: this rank's slot as int64 pairs (npair of them); never waits
    pid = tl.program_id(axis=0)
    tid = _get_flat_tid().to(tl.int32)
    ep = tl.load(ep_ptr + pid) - stale  # int64, >= 1; stale = 0 except the TEST ONLY 'stalepush' plant (emulates a stale read)
    ok = tid >= 0
    if CHK:  # EPCHK: the poll of the previous call left ep_r = this call's epoch
        epr = tl.load(epr_ptr + (pid % NBP))
        ok = _tg_trap_if(((tid >= 0) & (epr != ep)).to(tl.int32)) == 0
    ep32 = (ep & 0xFFFFFFFF).to(tl.int32)
    hoff = (ep & 1) * WORLD * maxw  # half, in 64-bit words
    if PLANT:  # TEST ONLY: this rank's stores start plant_ns late (0 on the other ranks)
        _tag_delay(plant_ns.to(tl.int64), tid >= 0)
    start = pid * BLOCK
    while start < npair:
        q = start + tid
        m = (q < npair) & ok
        v = _tg_ld64(src_ptr + q, m.to(tl.int32))
        w0 = (v & 0xFFFFFFFF).to(tl.int32)
        w1 = (v >> 32).to(tl.int32)
        for k in tl.static_range(WORLD):
            base = tl.load(ptrs_ptr + (RANK + 1 + k) % WORLD)  # remote ranks first, own buffer last
            _tg_st2(base + (hoff + RANK * maxw + 2 * q.to(tl.int64)) * 8, w0, w1, ep32, m.to(tl.int32))
        start += NBK * BLOCK
    _sync_threads()  # every thread read ep before it advances
    tl.store(ep_ptr + pid + 0 * tid, ep + 1, mask=tid == 0)


@triton.jit(do_not_specialize=["npair", "ppair", "maxw", "deadline_ns", "stale", "pdelay_ns"])
def _tagx_poll(buf_ptr, op_ptr, oq_ptr, ep_ptr, epw_ptr, npair, ppair, maxw, deadline_ns, stale, pdelay_ns, WORLD: tl.constexpr,
               NBK: tl.constexpr, NBW: tl.constexpr, BLOCK: tl.constexpr, MUT: tl.constexpr, CHK: tl.constexpr, PDELAY: tl.constexpr):
    # every rank's pairs from the own buffer, half ep & 1 -> picks [world x ppair] int64 / q [world x (npair - ppair)] int64 pairs
    pid = tl.program_id(axis=0)
    tid = _get_flat_tid().to(tl.int32)
    ep = tl.load(ep_ptr + pid) - stale  # stale = 0 except the TEST ONLY 'stalepoll' plant (emulates a stale read)
    ok = tid >= 0
    if CHK:  # EPCHK: the push launched just before this grid (stream order) advanced ep_w to this call's epoch + 1
        epw = tl.load(epw_ptr + (pid % NBW))
        ok = _tg_trap_if(((tid >= 0) & (epw != ep + 1)).to(tl.int32)) == 0
    if PDELAY:  # TEST ONLY 'polldelay' plant: this rank's poll starts pdelay_ns late on the planted call
        _tag_delay(pdelay_ns.to(tl.int64), tid >= 0)
    ep32 = (ep & 0xFFFFFFFF).to(tl.int32)
    hoff = (ep & 1) * WORLD * maxw
    tot = WORLD * npair
    qpair = npair - ppair
    start = pid * BLOCK
    while start < tot:
        u = start + tid
        m = (u < tot) & ok
        uc = tl.where(m, u, 0)
        r = uc // npair
        j = uc - r * npair
        a = buf_ptr + hoff + r.to(tl.int64) * maxw + 2 * j.to(tl.int64)
        if MUT == 1:
            v = _tg_poll_nopoll(a, ep32, m.to(tl.int32), deadline_ns)
        elif MUT == 2:
            v = _tg_poll_anytag(a, ep32, m.to(tl.int32), deadline_ns)
        else:
            v = _tg_poll(a, ep32, m.to(tl.int32), deadline_ns)
        isp = j < ppair
        _tg_st64(tl.where(isp, op_ptr + r.to(tl.int64) * ppair + j, oq_ptr + r.to(tl.int64) * qpair + (j - ppair)), v,
                 (m & isp).to(tl.int32) | (m & (j >= ppair)).to(tl.int32))
        start += NBK * BLOCK
    _sync_threads()
    tl.store(ep_ptr + pid + 0 * tid, ep + 1, mask=tid == 0)


def tag_env_params():
    """(push CTAs, poll CTAs, deadline in ns) from this rank's env. Defaults: 64 / 128 (rfpt2's best arm at c 9 and 14) and 120 s."""
    nbw = int(os.environ.get("SGLANG_DV2_TAG_NBW", "64") or 64)
    nbp = int(os.environ.get("SGLANG_DV2_TAG_NBP", "128") or 128)
    dl = float(os.environ.get("SGLANG_DV2_TAG_DEADLINE_S", "120") or 120)
    return nbw, nbp, int(dl * 1e9)


class Dv2Tag:
    """FOLD-T gather state on one rank: symmetric buffer (2 halves x world x maxw tagged 64-bit words), per-CTA epochs (local).
    Construction is COLLECTIVE on `group` (see the module docstring); `ok` False = declined (`decline` says why)."""

    def __init__(self, group, rank: int, world: int, max_slot_bytes: int, device, mut: str = "", plant=None):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        test = os.environ.get("SGLANG_TEST_DV2_TAG", "0") == "1"
        if (mut or plant) and not test:
            raise RuntimeError("dv2 TAG: mutants / plants are TEST ONLY (SGLANG_TEST_DV2_TAG=1)")
        if mut not in _MUTS:
            raise RuntimeError(f"dv2 TAG: unknown mutant {mut!r}")
        if max_slot_bytes % 16 or max_slot_bytes <= 0:
            raise RuntimeError("dv2 TAG: the slot must be a positive multiple of 16 bytes")
        self.nbw, self.nbp, self.deadline_ns = tag_env_params()
        if self.deadline_ns < 30_000_000_000 and not test:
            raise RuntimeError("dv2 TAG: a deadline under 30 s is TEST ONLY (SGLANG_TEST_DV2_TAG=1)")
        self.rank, self.world, self.dev = int(rank), int(world), device
        self.mut = _MUTS[mut]
        plants = [] if not plant else ([plant] if isinstance(plant[0], str) else list(plant))
        for p in plants:
            if p[0] not in ("push", "stalepush", "stalepoll", "polldelay"):
                raise RuntimeError(f"dv2 TAG: unknown plant {p!r}")
        pp = [p for p in plants if p[0] == "push"]
        self.plant_on = bool(pp)
        self.plant_ns = int(pp[0][2]) if (pp and pp[0][1] == self.rank) else 0
        # TEST ONLY: {call number (1-based gather on this instance): stale amount} for this rank; poll delays {call: ns}
        self.stale_push = {int(p[2]): 1 for p in plants if p[0] == "stalepush" and p[1] == self.rank}
        self.stale_poll = {int(p[2]): 1 for p in plants if p[0] == "stalepoll" and p[1] == self.rank}
        self.pdelay = {int(p[2]): int(p[3]) for p in plants if p[0] == "polldelay" and p[1] == self.rank}
        self.chk = self.mut != _MUTS["nochk"]
        self.max_slot = int(max_slot_bytes)
        self.maxw = 2 * (self.max_slot // 8)  # tagged 64-bit words a rank's slot can take
        self.calls = 0
        self.ok, self.decline, self.k_push, self.k_poll = False, "", None, None
        host = zlib.crc32(socket.gethostname().encode()) & 0x7FFFFFFF
        pv = torch.tensor([self.nbw, self.nbp, self.deadline_ns, self.max_slot, self.mut, self.world, host], dtype=torch.int64,
                          device=device)
        lo, hi = pv.clone(), pv.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
        if not torch.equal(lo, hi):  # the same two vectors on every rank: every rank declines here, before any collective allocation
            self.decline = "grid / deadline / slot / mutant / world / host differ across ranks"
            return
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty((2 * self.world * self.maxw,), dtype=torch.int64, device=device)
        self.buf.zero_()
        torch.cuda.synchronize(device)  # zeroed (tag 0 never matches an epoch >= 1) before this rank enters the rendezvous
        hb = symm_mem.rendezvous(self.buf, group=group)
        ptrs = [int(x) for x in hb.buffer_ptrs]
        self.ptrs = torch.tensor(ptrs if len(ptrs) == self.world else [0] * self.world, dtype=torch.int64, device=device)
        mine = bool(len(ptrs) == self.world and all(ptrs) and ptrs[self.rank] == int(self.buf.data_ptr()) and int(hb.rank) == self.rank)
        self._hdl = hb
        self.ep_w = torch.ones((self.nbw,), dtype=torch.int64, device=device)
        self.ep_r = torch.ones((self.nbp,), dtype=torch.int64, device=device)
        v = torch.tensor([1 if mine else 0], dtype=torch.int32, device=device)
        dist.all_reduce(v, op=dist.ReduceOp.MIN, group=group)
        self.ok = int(v.item()) == 1
        if not self.ok:
            self.decline = "buffer pointers incomplete or not this rank's here" if not mine else "another rank declined the mapping"
        torch.cuda.synchronize(device)

    def gather_rows(self, send_u8: torch.Tensor, *, op: torch.Tensor, oq: torch.Tensor, pb: int, qb: int) -> None:
        """Gather every rank's slot (pb bytes of int64 picks, then qb bytes of FP32 q) into op (world x pb / 8 int64, row order) and oq
        (world x qb / 4 FP32, row order). Every rank calls it with the same pb / qb (process-uniform)."""
        npair, ppair = (pb + qb) // 8, pb // 8
        if (not self.ok or pb % 8 or qb % 8 or 2 * npair > self.maxw or send_u8.dtype != torch.uint8 or not send_u8.is_contiguous()
                or send_u8.numel() < pb + qb or send_u8.data_ptr() % 8 or op.dtype != torch.int64 or oq.dtype != torch.float32
                or not op.is_contiguous() or not oq.is_contiguous() or op.numel() != self.world * ppair
                or oq.numel() != self.world * (qb // 4)):
            raise RuntimeError(f"dv2 TAG gather: ok {self.ok} pb {pb} qb {qb} slot {send_u8.numel()} max {self.max_slot} "
                               f"op {tuple(op.shape)} oq {tuple(oq.shape)} ({self.decline})")
        n = self.calls + 1  # TEST plants key on the host call count (eager only; served: every plant dict is empty)
        self.k_push = _tagx_push[(self.nbw,)](send_u8.view(torch.int64), self.ptrs, self.ep_w, self.ep_r, npair, self.maxw, self.plant_ns,
                                              self.stale_push.get(n, 0), RANK=self.rank, WORLD=self.world, NBK=self.nbw, NBP=self.nbp,
                                              BLOCK=1024, PLANT=self.plant_on, CHK=self.chk, num_warps=32)
        self.k_poll = _tagx_poll[(self.nbp,)](self.buf, op.view(-1), oq.view(-1).view(torch.int64), self.ep_r, self.ep_w, npair, ppair,
                                              self.maxw, self.deadline_ns, self.stale_poll.get(n, 0), self.pdelay.get(n, 0),
                                              WORLD=self.world, NBK=self.nbp, NBW=self.nbw, BLOCK=1024, MUT=self.mut, CHK=self.chk,
                                              PDELAY=bool(self.pdelay), num_warps=32)
        self.calls += 1

    def epochs(self):
        """(push epoch of CTA 0, poll epoch of CTA 0) = calls this rank ran + 1 (captured replays included); one host sync."""
        return int(self.ep_w[0].item()), int(self.ep_r[0].item())
