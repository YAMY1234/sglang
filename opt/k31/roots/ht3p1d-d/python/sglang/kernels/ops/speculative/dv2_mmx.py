# SPDX-License-Identifier: Apache-2.0
"""dv2 v0.57 (SGLANG_DV2_RSR_MMX=1, with SGLANG_DV2_RSR and the fused gather): a one-hop all-gather for
RSR's fused slot (picks + q (+ pool ids) of each rank's chunk), in place of the stock multimem all-gather (all_gather_inner: entry blockwise
barrier, multimem stores, exit blockwise barrier).

Protocol (one call; every rank issues the same calls in the same order with the same grid; grid size SGLANG_DV2_MMX_NB):
  - each CTA b reads its epoch ep_b (device memory, one int a CTA) and the parity p = ep_b & 1;
  - CTA b multimem-stores its share of this rank's slot into half p of the symmetric receive buffer, at offset rank x slot (rank-major, the
    NCCL all_gather_into_tensor layout), through the multicast mapping;
  - bar.sync; arrival on counter b of every rank, then thread 0 polls its LOCAL counter b until it reaches (ep_b + 1) x world (every rank's
    CTA b arrived for this call; v0.59: compared as the signed 32-bit difference counter - target >= 0, so the u32 counter and the int32
    epoch may wrap: the difference stays within [-world, world) while a rank waits); past SGLANG_DV2_MMX_DEADLINE_S of polling it executes trap (fail closed: the epoch does not advance).
    Arrival / wait forms (SGLANG_DV2_MMX_FLAG; checked with Dat3M 4.4.1, ptx-v7.5.cat, eager):
      uc   (default): threads t < world each run fence.proxy.alias then red.release.sys add 1 on rank t's counter b through its UNICAST
           mapping; the poll is ld.acquire.sys, then fence.proxy.alias (the stock torch barrier's flag path, plus the writer-side alias
           fence). Message passing and the parity-reuse (WAR) edge: forbidden; twins without alias fences or with relaxed flags: reachable.
      mcff : thread 0 runs fence.proxy.alias, fence.sc.sys, then ONE multimem.red.relaxed add (multicast); the poll is ld.relaxed.sys, then
           fence.proxy.alias and fence.sc.sys. Both edges forbidden; twins (no writer alias fence / reader fence narrowed): reachable.
      mcrel: TEST ONLY timing reference (v0.57 as first written): multimem.red.release + ld.acquire with alias fences. Both edges REACHABLE
           under the model (release and acquire on different aliases do not synchronize): not for served use.
  - bar.sync; thread 0 stores ep_b + 1.
  CTA b covers the same 16-byte units of every rank's slot (same slot size and grid on every rank), so once every CTA of this rank has passed
  its wait, every rank's whole slot has landed. The kernel takes no PDL edge.
Reads: the received bytes are read by a LATER kernel on the same stream (glue() / copy_to()), which reads ep_0 on the device and picks the
half the last call wrote ((ep_0 + 1) & 1): the parity is device state, so a captured graph and eager calls in any mix read the right half.
WAR edge without an entry barrier: rank A writes half p again only at call e + 2, after its CTA b passed call e + 1's wait, i.e. after every
rank's CTA-b arrival for call e + 1, which each rank issues after its reads of call e completed (stream order: the reading kernel precedes the
next gather kernel on that stream). Memory model: our own protocol (a variant of the stock multimem store + barrier); hand-over notes list the
must-fail twins run on hardware and the review. TEST ONLY (SGLANG_TEST_DV2_MMX=1, refused otherwise): mut 'nowait' (no wait)
and 'onebuf' (parity forced 0), 'wrapcmp' (v0.57d's unsigned compare: fails open at the counter wrap), and delay plants ('store', rank,
ns) before this rank's stores / ('consumer', rank, ns) before its reads.

v0.59 (review conditions for served use, cost 0): E9 wrap (signed difference compare; parity ep & 1 in the gather, glue and copy); D1 the
construction is self-contained (the rank-uniform check of grid / flag / deadline / slot by MIN and MAX over the group inside __init__, zero + sync
before the rendezvous, cptrs[rank] == the counter pointer, a MIN vote on the mapping); D2 MmxSlot readers raise on another stream or after a
newer gather; default deadline 120 s; mcff is TEST ONLY (rig timing), like mcrel.
Reader rules (W2): read the LAST gather's half, on the gather's stream, before the next gather on this instance; gathers on one instance
form one total order on every rank; a peer rewrites a half at the call AFTER next. Every rank's call-c stores and arrivals precede any
pass of call c's wait (a call-c+1 arrival may stand in for a count). PDL (E11): no gather, glue or copy kernel takes a PDL edge; a PDL
grid launched between a reader and the next gather must not let the gather start before the reader completed (none does today).
Forward progress (Q6): CTA b waits only on counter b; with uc, threads 0..world-1 of warp 0 issue the arrivals (thread RANK's on this
rank's own counter) before thread 0 polls."""
import os

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (  # the stock helpers, unmodified
    _get_flat_tid,
    _local_ld_128,
    _multimem_st_128,
    _sync_threads,
)

_MUTS = {"": 0, "nowait": 1, "onebuf": 2, "wrapcmp": 3}
_GLUE_QB, _GLUE_NW = 1024, 4  # v0.57d glue: q units a program, warps (measured)
_FLAGS = {"mcrel": 0, "uc": 1, "mcff": 2}


@triton.jit
def _mmx_arrive(ptr, pred):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $2, 1;
            @!%p0 bra mmx_arrive_end;
            fence.proxy.alias;
            multimem.red.release.sys.global.add.u32 [$1], 1;
            mmx_arrive_end:
        }
        """,
        "=r,l,r", args=[ptr, pred.to(tl.int32)], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _mmx_arrive_uc(ptr, pred):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $2, 1;
            @!%p0 bra mmx_arrive_uc_end;
            fence.proxy.alias;
            red.release.sys.global.add.u32 [$1], 1;
            mmx_arrive_uc_end:
        }
        """,
        "=r,l,r", args=[ptr, pred.to(tl.int32)], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _mmx_arrive_mcff(ptr, pred):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $2, 1;
            @!%p0 bra mmx_arrive_ff_end;
            fence.proxy.alias;
            fence.sc.sys;
            multimem.red.relaxed.sys.global.add.u32 [$1], 1;
            mmx_arrive_ff_end:
        }
        """,
        "=r,l,r", args=[ptr, pred.to(tl.int32)], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _mmx_wait_ff(ptr, target, pred, deadline_ns):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p<3>;
            .reg .b32 %v, %d;
            .reg .u64 %t<2>;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $3, 1;
            @!%p0 bra mmx_waitff_end;
            mov.u64 %t0, %globaltimer;
            mmx_waitff_spin:
            ld.relaxed.sys.global.u32 %v, [$1];
            sub.u32 %d, %v, $2;
            setp.ge.s32 %p1, %d, 0;
            @%p1 bra mmx_waitff_ok;
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p2, %t1, $4;
            @%p2 bra mmx_waitff_spin;
            trap;
            mmx_waitff_ok:
            fence.proxy.alias;
            fence.sc.sys;
            mmx_waitff_end:
        }
        """,
        "=r,l,r,r,l", args=[ptr, target, pred.to(tl.int32), deadline_ns], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _mmx_wait(ptr, target, pred, deadline_ns):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p<3>;
            .reg .b32 %v, %d;
            .reg .u64 %t<2>;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $3, 1;
            @!%p0 bra mmx_wait_end;
            mov.u64 %t0, %globaltimer;
            mmx_wait_spin:
            ld.acquire.sys.global.u32 %v, [$1];
            sub.u32 %d, %v, $2;
            setp.ge.s32 %p1, %d, 0;
            @%p1 bra mmx_wait_ok;
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p2, %t1, $4;
            @%p2 bra mmx_wait_spin;
            trap;
            mmx_wait_ok:
            fence.proxy.alias;
            mmx_wait_end:
        }
        """,
        "=r,l,r,r,l", args=[ptr, target, pred.to(tl.int32), deadline_ns], dtype=tl.int32, is_pure=False, pack=1)


# TEST ONLY (mut 'wrapcmp'): v0.57d's unsigned compare, the must-fail twin of the E9 wrap fix
@triton.jit
def _mmx_wait_oldcmp(ptr, target, pred, deadline_ns):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p<3>;
            .reg .b32 %v;
            .reg .u64 %t<2>;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $3, 1;
            @!%p0 bra mmx_waito_end;
            mov.u64 %t0, %globaltimer;
            mmx_waito_spin:
            ld.acquire.sys.global.u32 %v, [$1];
            setp.ge.u32 %p1, %v, $2;
            @%p1 bra mmx_waito_ok;
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p2, %t1, $4;
            @%p2 bra mmx_waito_spin;
            trap;
            mmx_waito_ok:
            fence.proxy.alias;
            mmx_waito_end:
        }
        """,
        "=r,l,r,r,l", args=[ptr, target, pred.to(tl.int32), deadline_ns], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _mmx_delay(ns, pred):  # TEST ONLY plants: spin on %globaltimer for ns
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p<2>;
            .reg .u64 %t<2>;
            mov.u32 $0, 0;
            setp.eq.s32 %p0, $2, 1;
            @!%p0 bra mmx_delay_end;
            mov.u64 %t0, %globaltimer;
            mmx_delay_spin:
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p1, %t1, $1;
            @%p1 bra mmx_delay_spin;
            mmx_delay_end:
        }
        """,
        "=r,l,r", args=[ns, pred.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit(do_not_specialize=["nq", "slot_u32", "deadline_us", "plant_ns"])
def _mmx_gather_kernel(src_ptr, mc_ptr, cmc_ptr, cloc_ptr, cptrs_ptr, ep_ptr, nq, slot_u32, half_u32, deadline_us, plant_ns,
                       RANK: tl.constexpr, WORLD: tl.constexpr, NB: tl.constexpr, BLOCK_SIZE: tl.constexpr, MUT: tl.constexpr,
                       PLANT: tl.constexpr, FLAG: tl.constexpr):
    pid = tl.program_id(axis=0)
    tid = _get_flat_tid().to(tl.int32)
    ep = tl.load(ep_ptr + pid)
    if MUT == 2:  # TEST ONLY onebuf: one half for every call
        par = (ep * 0).to(tl.int64)
    else:
        par = (ep & 1).to(tl.int64)  # v0.59 (E9): the remainder form is -1 for a negative odd epoch
    if PLANT:  # TEST ONLY: this rank's stores start plant_ns late (0 on the other ranks)
        _mmx_delay(plant_ns.to(tl.int64), tid >= 0)
    src = src_ptr.to(tl.pointer_type(tl.uint32))
    mc = mc_ptr.to(tl.int64).to(tl.pointer_type(tl.uint32))
    base = par * half_u32 + RANK * slot_u32
    block_start = pid * BLOCK_SIZE
    while block_start < nq:
        q = block_start + tid
        m = q < nq
        x, y, z, w = _local_ld_128(src + q.to(tl.int64) * 4, m)
        _multimem_st_128(mc + base + q.to(tl.int64) * 4, x, y, z, w, m)
        block_start += NB * BLOCK_SIZE
    _sync_threads()
    if FLAG == 1:  # uc: thread t < WORLD releases on rank t's counter b through its unicast mapping
        live = tid < WORLD
        peer = tl.load(cptrs_ptr + tl.where(live, tid, 0)).to(tl.pointer_type(tl.uint32))
        _mmx_arrive_uc(peer + pid, live)
    else:
        cmc = cmc_ptr.to(tl.int64).to(tl.pointer_type(tl.uint32))
        if FLAG == 2:
            _mmx_arrive_mcff(cmc + pid, tid == 0)
        else:
            _mmx_arrive(cmc + pid, tid == 0)
    if MUT != 1:  # TEST ONLY nowait skips the wait
        if FLAG == 2:
            _mmx_wait_ff(cloc_ptr + pid, (ep + 1) * WORLD, tid == 0, deadline_us.to(tl.int64) * 1000)
        elif MUT == 3:  # TEST ONLY wrapcmp
            _mmx_wait_oldcmp(cloc_ptr + pid, (ep + 1) * WORLD, tid == 0, deadline_us.to(tl.int64) * 1000)
        else:
            _mmx_wait(cloc_ptr + pid, (ep + 1) * WORLD, tid == 0, deadline_us.to(tl.int64) * 1000)
    _sync_threads()
    tl.store(ep_ptr + pid + 0 * tid, ep + 1, mask=tid == 0)


@triton.jit(do_not_specialize=["st64", "pb64", "qb64", "chunk", "plant_ns"])
def _mmx_glue_kernel(buf_ptr, ep_ptr, half64, st64, pb64, qb64, chunk, op_ptr, oq_ptr, oc_ptr, plant_ns, S: tl.constexpr, SP: tl.constexpr,
                     K: tl.constexpr, QB: tl.constexpr, CB: tl.constexpr, HAS_C: tl.constexpr, MUT: tl.constexpr, PLANT: tl.constexpr):
    # the RSR_GLUE copies of dv2_rsr_rollout as one kernel, in 8-byte units: picks [tp, chunk, S] int64, q [tp, chunk, S, K] FP32 (as pairs),
    # with HAS_C the pool ids [tp, chunk, K] int64 expanded over S into [tp x chunk, S, K]; rank r's slot starts at r x st64 in the half.
    # v0.57d: one program per (gathered row g, part); rank r = g // chunk and row j of r's chunk are per-program scalars, so no
    # per-element division (v0.57c divided int64 indices per element). Row g's q is one contiguous run of S x K / 2 units (part p copies
    # units [p x QB, (p + 1) x QB)); part 0 copies its S picks; with HAS_C part p reads ids [p x CB, (p + 1) x CB) once and writes them S times.
    if PLANT:  # TEST ONLY: this rank's reads start plant_ns late
        _mmx_delay(plant_ns.to(tl.int64), tl.program_id(0) >= 0)
    g = tl.program_id(0)
    part = tl.program_id(1)
    ep = tl.load(ep_ptr)
    if MUT == 2:
        par = (ep * 0).to(tl.int64)
    else:
        par = ((ep + 1) & 1).to(tl.int64)  # the half the last call wrote (v0.59: & 1, E9)
    r = g // chunk
    j = (g - r * chunk).to(tl.int64)
    g64 = g.to(tl.int64)
    base = buf_ptr + par * half64 + r.to(tl.int64) * st64
    NQ: tl.constexpr = S * K // 2
    offs = part * QB + tl.arange(0, QB)
    mq = offs < NQ
    v = tl.load(base + pb64 + j * NQ + offs, mask=mq)
    tl.store(oq_ptr + g64 * NQ + offs, v, mask=mq)
    if part == 0:
        so = tl.arange(0, SP)
        ms = so < S
        vp = tl.load(base + j * S + so, mask=ms)
        tl.store(op_ptr + g64 * S + so, vp, mask=ms)
    if HAS_C:
        co = part * CB + tl.arange(0, CB)
        mc = co < K
        vc = tl.load(base + pb64 + qb64 + j * K + co, mask=mc)
        for s in tl.static_range(S):
            tl.store(oc_ptr + (g64 * S + s) * K + co, vc, mask=mc)


@triton.jit(do_not_specialize=["n", "plant_ns"])
def _mmx_copy_kernel(buf_ptr, ep_ptr, half64, out_ptr, n, plant_ns, BLOCK: tl.constexpr, MUT: tl.constexpr, PLANT: tl.constexpr):
    # the gathered [tp, st] bytes (rank-major) into a fixed buffer, for the readers that take a tensor (the non-glue RSR paths)
    if PLANT:  # TEST ONLY: this rank's reads start plant_ns late
        _mmx_delay(plant_ns.to(tl.int64), tl.program_id(0) >= 0)
    ep = tl.load(ep_ptr)
    if MUT == 2:
        par = (ep * 0).to(tl.int64)
    else:
        par = ((ep + 1) & 1).to(tl.int64)  # v0.59: & 1 (E9)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = i < n
    tl.store(out_ptr + i, tl.load(buf_ptr + par * half64 + i, mask=m), mask=m)


class MmxSlot:
    """What Dv2Mmx.gather returns: the call's slot size; glue() / copy_to() read the half the call wrote (chosen on the device). Enqueue
    its readers on the gather's stream BEFORE the next gather call (a peer rewrites this half once every rank arrived at the next call).
    v0.59 (review D2): the slot records its stream and the instance's call count at creation; a reader raises when it runs on another
    stream or after a newer gather on this instance (one check at capture for graphs; replays keep the captured order). TEST ONLY twin:
    SGLANG_TEST_DV2_MMX_NOGUARD=1 (with SGLANG_TEST_DV2_MMX=1) at construction skips the check."""

    dv2_mmx = True

    def __init__(self, mmx: "Dv2Mmx", sb: int):
        self.mmx, self.sb = mmx, sb
        self.calls = mmx.calls
        self.stream = torch.cuda.current_stream(mmx.dev).cuda_stream

    def _check(self, what: str) -> None:
        m = self.mmx
        if not m.guard:
            return
        if m.calls != self.calls:
            raise RuntimeError(f"dv2 MMX {what}: a newer gather ran on this instance ({m.calls} calls vs {self.calls}); read a slot before the next gather")
        if torch.cuda.current_stream(m.dev).cuda_stream != self.stream:
            raise RuntimeError(f"dv2 MMX {what}: read on another stream than its gather's")

    def copy_to(self, out_u8: torch.Tensor) -> torch.Tensor:
        self._check("copy_to")
        m = self.mmx
        n = m.world * self.sb
        if out_u8.dtype != torch.uint8 or out_u8.numel() < n or not out_u8.is_contiguous() or out_u8.data_ptr() % 8:
            raise RuntimeError("dv2 MMX copy_to: out must be contiguous uint8, 8-byte aligned, >= world x slot bytes")
        n64 = n // 8
        m.k_copy = _mmx_copy_kernel[(triton.cdiv(n64, 1024),)](m.buf64, m.ep, m.half // 8, out_u8[:n].view(torch.int64), n64, m.plant_c,
                                                   BLOCK=1024, MUT=m.mut, PLANT=m.plant_c_on, num_warps=4)
        m.reads += 1
        return out_u8[:n]

    def glue(self, *, op: torch.Tensor, oq: torch.Tensor, oc, chunk: int, S: int, K: int, pb: int, qb: int) -> None:
        self._check("glue")
        m = self.mmx
        R = m.world * chunk
        if pb % 8 or qb % 8 or self.sb % 8 or op.dtype != torch.int64 or oq.dtype != torch.float32 or K % 2:
            raise RuntimeError("dv2 MMX glue: slot regions must be 8-byte units (int64 picks, FP32 q with an even pool)")
        n_p, n_q = R * S, R * S * K // 2
        n_c = R * S * K if oc is not None else 0
        opv = op.view(-1)[:n_p]
        oqv = oq[:R].reshape(-1).view(torch.int64)
        if oqv.numel() != n_q or not oq.is_contiguous() or not op.is_contiguous():
            raise RuntimeError("dv2 MMX glue: outputs not contiguous or q rows mismatch")
        ocv = oc[:R].reshape(-1) if oc is not None else opv
        if oc is not None and (oc.dtype != torch.int64 or not oc.is_contiguous() or ocv.numel() != n_c):
            raise RuntimeError("dv2 MMX glue: candidate outputs mismatch")
        npart = triton.cdiv(S * K // 2, _GLUE_QB)
        cb = triton.next_power_of_2(triton.cdiv(K, npart))
        m.k_glue = _mmx_glue_kernel[(R, npart)](m.buf64, m.ep, m.half // 8, self.sb // 8, pb // 8, qb // 8, chunk, opv, oqv, ocv, m.plant_c, S=S,
                                     SP=triton.next_power_of_2(S), K=K, QB=_GLUE_QB, CB=cb, HAS_C=oc is not None, MUT=m.mut,
                                     PLANT=m.plant_c_on, num_warps=_GLUE_NW)
        m.reads += 1


def mmx_env_params():
    """(grid, flag form, deadline in us) from this rank's env, parsed as Dv2Mmx parses them; the sampler checks them equal on every rank
    before the collective construction, and Dv2Mmx checks them again inside it (v0.59, rank-uniform: the counting argument needs one grid and form
    on all ranks). Default deadline 120 s (review D7: the reviewer's number; TP16 cold-start skew is unmeasured)."""
    flag = os.environ.get("SGLANG_DV2_MMX_FLAG", "uc") or "uc"
    nb = int(os.environ.get("SGLANG_DV2_MMX_NB", "4") or 4)
    dl = float(os.environ.get("SGLANG_DV2_MMX_DEADLINE_S", "120") or 120)
    return nb, flag, int(dl * 1e6)


class Dv2Mmx:
    """The one-hop gather's state on one rank: symmetric receive buffer (2 halves x world x max_slot_bytes), counters (one a CTA, symmetric),
    epochs (one a CTA, local). Construction is COLLECTIVE (symmetric allocation + rendezvous on `group`): every rank, eagerly (outside graph
    capture), same arguments. v0.59 (review D1): self-contained, no caller collective needed: (1) grid, flag code, deadline and slot
    bytes are checked equal on every rank by MIN and MAX over `group` (same result on every rank) before any symmetric allocation; (2) the
    buffer and counters are zeroed and synced BEFORE the rendezvous, and a rank leaves the rendezvous only after every rank entered it, so no
    peer's first arrival can reach a counter before its owner zeroed it; (3) `ok` is a MIN vote over `group` of: multicast mappings present,
    handle ranks equal, every peer counter pointer known and cptrs[rank] == this rank's counter pointer. `ok` False (decline the form) also
    when (1) fails; `decline` says why. TEST ONLY twin SGLANG_TEST_DV2_MMX_NOPVOTE=1 skips (1)."""

    def __init__(self, group, rank: int, world: int, max_slot_bytes: int, device, nb: int = 0, mut: str = "", plant=None, flag: str = ""):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        test = os.environ.get("SGLANG_TEST_DV2_MMX", "0") == "1"
        if (mut or plant) and not test:
            raise RuntimeError("dv2 MMX: mutants / plants are TEST ONLY (SGLANG_TEST_DV2_MMX=1)")
        if mut not in _MUTS:
            raise RuntimeError(f"dv2 MMX: unknown mutant {mut!r}")
        env_nb, env_flag, env_dl_us = mmx_env_params()
        flag = flag or env_flag
        if flag not in _FLAGS or (flag in ("mcrel", "mcff") and not test):
            raise RuntimeError(f"dv2 MMX: flag form {flag!r} (uc; mcff and mcrel are TEST ONLY rig timing forms, REVIEW_MMX)")
        self.flag, self.flag_code = flag, _FLAGS[flag]
        if max_slot_bytes % 16 or max_slot_bytes <= 0:
            raise RuntimeError("dv2 MMX: the slot must be a positive multiple of 16 bytes")
        self.rank, self.world, self.dev = int(rank), int(world), device
        self.nb = int(nb or env_nb)
        if env_dl_us < 1_000_000 and not test:
            raise RuntimeError("dv2 MMX: a deadline under 1 s is TEST ONLY (SGLANG_TEST_DV2_MMX=1)")
        self.deadline_us = env_dl_us  # passed in us (an int32 for every deadline used): one compiled variant
        self.mut = _MUTS[mut]
        kind, prank, pns = plant if plant else ("", -1, 0)
        self.plant_s_on, self.plant_c_on = kind == "store", kind == "consumer"
        self.plant_s = int(pns) if (self.plant_s_on and prank == self.rank) else 0
        self.plant_c = int(pns) if (self.plant_c_on and prank == self.rank) else 0
        self.max_slot = int(max_slot_bytes)
        self.half = self.world * self.max_slot
        self.calls, self.reads = 0, 0
        self.guard = not (test and os.environ.get("SGLANG_TEST_DV2_MMX_NOGUARD", "0") == "1")
        self.ok, self.decline, self.k_gather, self.k_copy, self.k_glue = False, "", None, None, None
        pv = torch.tensor([self.nb, self.flag_code, self.deadline_us, self.max_slot], dtype=torch.int64, device=device)
        if not (test and os.environ.get("SGLANG_TEST_DV2_MMX_NOPVOTE", "0") == "1"):
            lo, hi = pv.clone(), pv.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
            if not torch.equal(lo, hi):  # the same two vectors on every rank: every rank declines here, before any collective allocation
                self.decline = "grid / flag / deadline / slot differ across ranks"
                return
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty((2 * self.half,), dtype=torch.uint8, device=device)
            self.cnt = symm_mem.empty((self.nb,), dtype=torch.int32, device=device)
        self.cnt.zero_()
        self.buf.zero_()
        torch.cuda.synchronize(device)  # D1: zeroed before this rank enters the rendezvous
        hb = symm_mem.rendezvous(self.buf, group=group)
        hc = symm_mem.rendezvous(self.cnt, group=group)
        self.mc, self.cmc = int(hb.multicast_ptr or 0), int(hc.multicast_ptr or 0)
        cp = [int(x) for x in hc.buffer_ptrs]
        self.cptrs = torch.tensor(cp if len(cp) == self.world else [0] * self.world, dtype=torch.int64, device=device)
        mine = bool(self.mc and self.cmc and int(hb.rank) == self.rank and int(hc.rank) == self.rank and len(cp) == self.world and all(cp)
                    and cp[self.rank] == int(self.cnt.data_ptr()))
        self._hdl = (hb, hc)
        self.buf64 = self.buf.view(torch.int64)
        self.ep = torch.zeros((self.nb,), dtype=torch.int32, device=device)
        v = torch.tensor([1 if mine else 0], dtype=torch.int32, device=device)
        dist.all_reduce(v, op=dist.ReduceOp.MIN, group=group)
        self.ok = int(v.item()) == 1
        if not self.ok:
            self.decline = "no multicast mapping or counter pointer mismatch here" if not mine else "another rank declined the mapping"
        torch.cuda.synchronize(device)

    def gather(self, send_u8: torch.Tensor) -> MmxSlot:
        sb = int(send_u8.numel())
        if send_u8.dtype != torch.uint8 or sb % 16 or sb > self.max_slot or send_u8.data_ptr() % 16 or not send_u8.is_contiguous():
            raise RuntimeError(f"dv2 MMX gather: slot of {sb} bytes (max {self.max_slot}, 16-byte units, contiguous uint8)")
        if not self.ok:
            raise RuntimeError(f"dv2 MMX gather on a declined instance ({self.decline})")
        self.k_gather = _mmx_gather_kernel[(self.nb, 1, 1)](send_u8, self.mc, self.cmc, self.cnt, self.cptrs, self.ep, sb // 16, sb // 4, self.half // 4,
                                            self.deadline_us, self.plant_s, RANK=self.rank, WORLD=self.world, NB=self.nb,
                                            BLOCK_SIZE=1024, MUT=self.mut, PLANT=self.plant_s_on, FLAG=self.flag_code, num_warps=32)
        self.calls += 1
        return MmxSlot(self, sb)

    def epoch(self) -> int:
        """Device epoch of CTA 0 = gather calls this rank ran (captured replays included); one host sync."""
        return int(self.ep[0].item())
