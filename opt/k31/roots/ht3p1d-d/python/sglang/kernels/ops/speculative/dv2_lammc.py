# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 LAMMC v0.2 (v0.2 = this docstring only, per REVIEW_DPLAM R3 / N1-N3: the code is v0.1's byte for byte; v0.1 = default grid
128; dv2 DV2R233.19 / DV2R233.23, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until the LEAD's served-use word). Multi-CTA form of dv2 SVLAM v0.1 (dv2_svlam.py fd478357, imported unchanged: its four inline-asm
helpers and its collective build are reused as is). Target: DPOOL2's candidate all-gather in the draft graph
(domino_utils _dv2_dpool2_fused, send = [bs, 2048] int32 a rank, TP 4: 80 KB a rank at bs 10), where one CTA costs
1.9 us + 3.24 us per 1000 words (LAMSZ, M) and loses to NCCL.

Protocol: v0.1's per-word tagged Lamport, run independently by each CTA on a FIXED slice of the slots.
  - CH = BLOCK // WORLD words make a chunk; chunk k = words [k*CH, (k+1)*CH). Chunk k always belongs to CTA k mod G, where G
    (the instance's grid cap, constant for the instance) never changes; a call launches min(G, nchunks) CTAs. So the set of
    receive slots a CTA writes or takes (all ranks' words of its chunks, both halves) is the same in every call, and no two
    CTAs of one rank ever write or take the same slot (masked tail lanes poll slot 0 of their source row and discard it);
  - each CTA g keeps its OWN device epoch ep[g] (int64, starts at 1, +1 at the end of every call in which CTA g runs). Tag,
    half h = ep[g] & 1 and the trap rules are v0.1's, per CTA: push every owned word to every rank p as
    (ep[g] mod 2^32) << 32 | word with st.relaxed.sys.global.b64 at buf_p[h][RANK][w]; poll own buf[h][r][w] with
    ld.relaxed.sys.global.b64 until hi == ep[g] mod 2^32; d > 0 or the deadline traps; bar.sync; ep[g] += 1;
  - thread t of a CTA serves rank / peer t // CH and word t % CH of each owned chunk (one 64-bit store and one poll a chunk).
Why per-CTA epochs are enough: CTA g on rank A and CTA g on rank B run in the same calls (the call sequence and every call's
shape are rank-uniform, as v0.1 and NCCL require), so ep[g] counts the same calls on every rank and the tag of a slot of
chunk k always comes from CTA k mod G's epoch. Reuse (WAR on CTA g's half-h slots), as v0.1 per CTA: rank A's CTA g stores
half h again only in its run e + 2, after its run e + 1 poll saw every rank's CTA g run e + 1 stores; rank B's CTA g issues
those after B's kernel holding its run e (all its reads of half h) completed (one stream). A read that still saw a later
write would see tag e + 2: d > 0 traps (never a silent wrong word). No CTA waits on another CTA of its own grid.
Forward progress: each CTA pushes before it polls and spins only on the same-index CTA of other GPUs, never on its own grid.
Grid <= G (<= 256, default 128 since v0.1), a normal (non-cooperative) launch. Precedent for the launch / progress class
ONLY: FlashInfer's oneshot Lamport all-reduce (include/flashinfer/comm/trtllm_allreduce_fusion.cuh) also spins a multi-CTA
grid on peer pushes without a cooperative launch, but its launch (cluster + PDL, l.1839-1850) and accesses (weak 128-bit
pushes, volatile poll, -0.0 sentinel, l.1541-1570) differ; it is no precedent for these accesses. Not compliant by the letter
of checklist N: progress rests on no kernel on another stream that spins across GPUs overlapping the gather (REVIEW_DPLAM R2;
the served MID trace R33 PROFs11 shows none).
Compliance basis of every access: v0.1's (64-bit single-copy atomicity through the IPC / fabric alias, ruling R2; the payload
is the polled word, so no payload read follows a relaxed poll). Failure: v0.1's (fails closed: trap, no epoch advance) for a
rank that STOPS. The deadline restarts per chunk (t0 at each chunk's first poll), so the worst-case trap latency is (chunks
per CTA) x deadline.
Preconditions (the caller's, as NCCL's): one call in flight per instance per rank (one stream, or an event join between
calls), and the same call sequence with the same shapes on every rank. NOT caught (silent, no trap): a rank that SKIPS a call
and continues, or a call whose chunk count differs across ranks. Either leaves the per-CTA epochs offset for good (CTA g's
ep[g] counts different calls on different ranks), and the affected chunks are then mispaired on every later call (a peer's
words from another call are taken as this call's). v0.1's single epoch trapped or stayed correct on a shape-only divergence;
this form does not. Detectors (DPLAM call site v0.2): the epochs() vector dump on every rank at a quiet point (must be
identical) and the NCCL shadow compare (SGLANG_DV2_DPLAM_SHADOW=1).
epochs() returns every CTA's runs; the base class's epoch() returns ep[0] only (meaningless here).
TEST ONLY (SGLANG_TEST_DV2_SVLAM=1): MUT 'nopoll' / 'anytag' as v0.1; MUT 'ep0only' = only CTA 0 advances its epoch (the
other CTAs reuse one tag: a stale read must show); plants as v0.1.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative import dv2_svlam as _sv
from sglang.kernels.ops.speculative.dv2_svlam import _lam_delay, _lam_gtimer, _lam_ld64, _lam_st64, _lam_trap

_MUTS_MC = {"": 0, "nopoll": 1, "anytag": 2, "ep0only": 3}
_BLOCKS = (128, 256, 512, 1024)
_DEF_BLOCK = 1024
_DEF_GRID = 128  # v0.1: 64 -> 128 (lammc TIME, M: 5.4 vs 5.8-6.1 us at bs 10-12, 7.7 vs 8.7-9.1 at bs 48)
_MAX_GRID = 256


@triton.jit
def _lammc_kernel(src_ptr, out_ptr, ptrs_ptr, ep_ptr, nwords, nchunks, max_words, deadline_ns, plant_s_ns, plant_c_ns,
                  RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr, G: tl.constexpr, MUT: tl.constexpr,
                  PLANT_S: tl.constexpr, PLANT_C: tl.constexpr):
    CH = BLOCK // WORLD  # constexpr (both operands are)
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    pr = offs // CH  # push: destination rank; poll: source rank
    j = offs - pr * CH  # word within the chunk
    ep = tl.load(ep_ptr + pid, volatile=True)  # this CTA's epoch, int64, >= 1
    ep32 = (ep & 0xFFFFFFFF).to(tl.int32)
    hoff = (ep & 1) * WORLD * max_words  # half, in 8-byte words
    tag = (ep & 0xFFFFFFFF) << 32
    pbase = tl.load(ptrs_ptr + pr)  # destination rank's buffer (unicast alias), per thread
    if PLANT_S:
        _lam_delay(offs.to(tl.int64), plant_s_ns)
    for k in range(pid, nchunks, G):
        w = k * CH + j
        m = w < nwords
        d = tl.load(src_ptr + w, mask=m, other=0)
        v = tag | (d.to(tl.uint32, bitcast=True).to(tl.int64))
        _lam_st64(pbase + (hoff + RANK * max_words + w.to(tl.int64)) * 8, v, m.to(tl.int32))
    if PLANT_C:
        _lam_delay(offs.to(tl.int64), plant_c_ns)
    lbase = tl.load(ptrs_ptr + RANK)
    for k in range(pid, nchunks, G):
        w = k * CH + j
        m = w < nwords
        wc = tl.where(m, w, 0)  # in-range address for the (unpredicated) poll of masked lanes
        addr = lbase + (hoff + pr.to(tl.int64) * max_words + wc.to(tl.int64)) * 8
        got = tl.where(m, 0, 1)
        res = tl.zeros([BLOCK], dtype=tl.int32)
        if MUT == 1:
            lo, dd = _lam_ld64(addr, ep32)
            res = lo
        else:
            t0 = _lam_gtimer(addr)
            while tl.min(got, axis=0) == 0:
                lo, dd = _lam_ld64(addr, ep32)
                if MUT == 2:
                    ok = (dd + ep32) != 0
                    ahead = tl.zeros([BLOCK], dtype=tl.int32)
                else:
                    ok = dd == 0
                    ahead = tl.where(dd > 0, 1, 0)
                open_ = got == 0
                take = ok & open_
                res = tl.where(take, lo, res)
                late = tl.where((_lam_gtimer(addr) - t0) > deadline_ns, 1, 0)
                _lam_trap(tl.where(open_, ahead | late, 0) * tl.where(take, 0, 1))
                got = tl.where(take, 1, got)
        tl.store(out_ptr + pr * nwords + w, res, mask=m)
    tl.debug_barrier()
    if MUT == 3:
        tl.store(ep_ptr + pid, ep + 1, mask=pid == 0)
    else:
        tl.store(ep_ptr + pid, ep + 1)


def lammc_env():
    blk = int(os.environ.get("SGLANG_DV2_LAMMC_BLOCK", str(_DEF_BLOCK)) or _DEF_BLOCK)
    grid = int(os.environ.get("SGLANG_DV2_LAMMC_GRID", str(_DEF_GRID)) or _DEF_GRID)
    return blk, grid


class Dv2LamMC(_sv.Dv2SvLam):
    """v0.1's collective build (buffer [2][world][max_words] int64, unicast pointers, votes), then a second vote on
    (block, grid, mutant) and a per-CTA epoch vector ep[grid]. `ok` / `decline` are rank-uniform; callers use NCCL when
    not ok or when fits() is False (shape-only, so rank-uniform for a same-shape call)."""

    def __init__(self, group, rank: int, world: int, device, max_words: int = 0, mut: str = "", plant=None,
                 block: int = 0, grid: int = 0):
        import torch.distributed as dist

        test = os.environ.get("SGLANG_TEST_DV2_SVLAM", "0") == "1"
        if mut not in _MUTS_MC:
            raise RuntimeError(f"dv2 LAMMC: unknown mutant {mut!r}")
        if mut and not test:
            raise RuntimeError("dv2 LAMMC: mutants are TEST ONLY (SGLANG_TEST_DV2_SVLAM=1)")
        super().__init__(group, rank, world, device, max_words=max_words,
                         mut=(mut if mut in ("nopoll", "anytag") else ""), plant=plant)
        eb, eg = lammc_env()
        self.block = int(block or eb)
        self.grid = int(grid or eg)
        self.mut = _MUTS_MC[mut]
        bad = int(self.block not in _BLOCKS or self.block % max(self.world, 1) != 0 or not (1 <= self.grid <= _MAX_GRID))
        pv = torch.tensor([self.block, self.grid, self.mut, bad], dtype=torch.int64, device=device)
        lo, hi = pv.clone(), pv.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)  # every rank votes, whatever v0.1's build said
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
        self.ep = torch.ones((self.grid,), dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        if self.ok and (not torch.equal(lo, hi) or int(hi[3].item()) != 0):
            self.ok = False
            self.decline = ("block / grid / mutant differ across ranks" if not torch.equal(lo, hi) else
                            "block %d grid %d world %d not allowed" % (self.block, self.grid, self.world))
        self.ch = self.block // max(self.world, 1)

    def gather_into(self, out: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """out (contiguous, world x t's bytes) = rank-major concatenation of every rank's t, like
        all_gather_into_tensor(out, t). Callers check fits(t) first."""
        if not self.fits(t):
            raise RuntimeError(f"dv2 LAMMC gather: {tuple(t.shape)} {t.dtype} does not fit (ok={self.ok} {self.decline})")
        src = t.contiguous().reshape(-1).view(torch.int32)
        nw = int(src.numel())
        if not out.is_contiguous() or out.numel() * out.element_size() != 4 * self.world * nw:
            raise RuntimeError(f"dv2 LAMMC gather: out {tuple(out.shape)} {out.dtype} is not world x input bytes")
        if nw == 0:
            return out
        o = out.reshape(-1).view(torch.int32)
        nch = (nw + self.ch - 1) // self.ch
        _lammc_kernel[(min(self.grid, nch),)](
            src, o, self.ptrs, self.ep, nw, nch, self.max_words, self.deadline_ns, self.plant_s, self.plant_c,
            RANK=self.rank, WORLD=self.world, BLOCK=self.block, G=self.grid, MUT=self.mut, PLANT_S=self.plant_s_on,
            PLANT_C=self.plant_c_on, num_warps=self.block // 32)
        self.calls += 1
        return out

    def gather(self, t: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.world,) + tuple(t.shape), dtype=t.dtype, device=t.device)
        return self.gather_into(out, t)

    def epochs(self):
        """Per-CTA device epochs - 1 (runs of each CTA); one host sync."""
        return [int(x) - 1 for x in self.ep.tolist()]
