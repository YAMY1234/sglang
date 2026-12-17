# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 SVLAM v0.1 (dv2 DV2R136.1, 12-02 PST, Claude Code, from v0 a225b2cd; VR200 internal; default-off word
SGLANG_DV2_SVPORT_LAM). v0.1 changes the host-side build and this text only; the kernel source is v0's, byte for byte.
v0.1 = REVIEW_SVLAM (kit/svlamw) REQUIRED R2 / R3, V-2 and nits N1 / N3:
  - topology (R2): the build votes a hash of the host name; ranks on more than one host decline together ('ranks on more
    than one host'). The wire (v7.1) also declines any group whose world is not 4. Tested form: 4 ranks of one host;
  - a deadline under 30 s needs SGLANG_TEST_DV2_SVLAM=1 (N1; default 120 s);
  - a failed allocation on any rank declines on every rank before the rendezvous; a rendezvous that raises on a rank
    declines through the mapping vote (N3).

A one-kernel all-gather for the svport (SVF) accept's three small exchanges on the attention-TP group, in place of
dist.all_gather_into_tensor (NCCL). Same output layout and bytes as all_gather_into_tensor: out[r] = rank r's input.

Protocol: per-word tagged Lamport (data and flag in ONE 64-bit access; no data sentinel, so no payload canonicalization):
  - one CTA per rank (grid 1, BLOCK = 1024 threads). Each thread reads the device epoch ep (int64, starts at 1, +1 per
    gather call on this rank) and uses half h = ep & 1 of a symmetric int64 receive buffer [2][WORLD][MAX_WORDS];
  - push: every 32-bit word w of this rank's input is stored to EVERY rank p (itself included) as the 64-bit value
    (ep mod 2^32) << 32 | word, at buf_p[h][RANK][w], with st.relaxed.sys.global.b64 through rank p's unicast address
    (symm_mem buffer_ptrs; an IPC / fabric alias inside one NVLink domain);
  - poll: every thread then reads words of its own buffer buf[h][r][w] (all r, w) with ld.relaxed.sys.global.b64 until
    the high half equals ep mod 2^32 (signed 32-bit difference d = hi - ep == 0), and writes the low half to out[r][w];
    d > 0 (a newer epoch in this half) or a wait past the deadline -> trap (nothing after it runs, the epoch does not
    advance, the process dies loudly; peers then trap at their own deadline);
  - bar.sync; ep <- ep + 1 (device memory: a captured graph and eager calls in any mix use the right half and tag).
Why one read returns one write's tag and data together (compliance basis, REVIEW_SVLAM R3 / V-3): PTX 8.10.3 single-copy
atomicity of a 64-bit aligned scalar access, applied through 8.7 (morally strong: same proxy, complete overlap; 8.2.1 defines
overlap on virtual addresses). By the letter, 8.6 makes accesses to one location through distinct virtual addresses (the
peer's IPC / fabric alias vs the owner's own address) behave as distinct proxies, and 8.5 scopes .sys to one program while
the ranks are 4 processes. Akhil's ruling R2 supplies both: an IPC / fabric alias inside one NVLink domain is the same
location for .sys strong operations (.relaxed included), and the processes of one server count as one program. 8.2.4
(a b64 is one scalar memory operation) supports this. No location is read on the strength of a relaxed poll: the payload
IS the polled word (out is built only from the polled low halves), so checklist B and R2's 'payload reads after an acquire'
clause do not apply (LEAD reading [L], 12-02 14:37:17; if Akhil overrules it, L1 is bucket 2).
Failure behaviour (V-2): fails closed when a rank stops (peers trap at the deadline, no output). Calls pair by count, so a
rank-divergent call sequence is undefined, as with NCCL on one communicator: a rank that skips one gather and continues can
give its peers one call of mispaired words before they trap. The wire's call sequence is rank-uniform by code read.
Uptime bound (N2): a slot whose last same-parity write is more than 2^31 calls old traps spuriously (loud); one exactly
k x 2^32 calls old (or never written, at ep = 2^32) would match a stale word. Both need >= 2^31 gather calls on one instance
(about 83 days at 300 calls a second).
Reuse (WAR on half h): rank A stores half h again only at its gather e + 2, after its gather e + 1 poll saw every rank's
e + 1 stores, which each rank issues after its gather e kernel (all its reads of half h) completed (same stream). If a read
ever saw a later write anyway, its tag is e + 2 != e: d > 0 traps (never a silent wrong word).
Init: buffer zeroed (tag 0 never matches: ep >= 1) and synced BEFORE the rendezvous; every peer's first store follows its
own exit from the rendezvous, which follows every rank's entry. Construction is COLLECTIVE and eager (never during graph
capture); params and the host hash are voted MIN / MAX over the group; the allocation and the mapping (WORLD unicast
pointers, own pointer == own buffer) are voted MIN, so every rank declines together.
Forward progress: one CTA; every thread pushes before it polls (program order); it spins only on other GPUs' pushes (the
same class as NCCL's own kernels). No PDL edge, no multimem, no async proxy, no fences needed (all accesses .sys strong).
TEST ONLY (SGLANG_TEST_DV2_SVLAM=1): MUT 1 'nopoll' (one read, no wait), 2 'anytag' (any nonzero tag accepted: the
classic stale-Lamport twin), plants ('store', rank, ns) = delay before this rank's pushes, ('consumer', rank, ns) = delay
before its polls; deadlines under 30 s.
"""

from __future__ import annotations

import hashlib
import os
import socket

import torch
import triton
import triton.language as tl

_MUTS = {"": 0, "nopoll": 1, "anytag": 2}
_DEF_DEADLINE_S = 120.0
_MIN_DEADLINE_S = 30.0  # v0.1 (N1): shorter deadlines are TEST ONLY


@triton.jit
def _lam_st64(addr, v, pred):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            setp.ne.s32 %p, $3, 0;
            @%p st.relaxed.sys.global.b64 [$1], $2;
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l,r", args=[addr, v, pred], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _lam_ld64(addr, ep32):
    # one relaxed.sys 64-bit read: returns (low 32 bits, hi - ep32 as a signed 32-bit difference)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b64 %v;
            .reg .b32 %hi;
            ld.relaxed.sys.global.b64 %v, [$2];
            mov.b64 {$0, %hi}, %v;
            sub.s32 $1, %hi, $3;
        }
        """,
        "=r,=r,l,r", args=[addr, ep32], dtype=(tl.int32, tl.int32), is_pure=False, pack=1)


@triton.jit
def _lam_gtimer(x):
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", args=[x], dtype=tl.int64, is_pure=False,
                                     pack=1)


@triton.jit
def _lam_trap(flag):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            setp.ne.s32 %p, $1, 0;
            @%p trap;
            mov.u32 $0, 0;
        }
        """,
        "=r,r", args=[flag], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _lam_delay(x, ns):  # TEST ONLY plants
    t0 = _lam_gtimer(x)
    t = t0
    while tl.min(t - t0, axis=0) < ns:
        t = _lam_gtimer(x)


@triton.jit
def _svlam_kernel(src_ptr, out_ptr, ptrs_ptr, ep_ptr, nwords, max_words, deadline_ns, plant_s_ns, plant_c_ns,
                  RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr, MUT: tl.constexpr,
                  PLANT_S: tl.constexpr, PLANT_C: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    ep = tl.load(ep_ptr, volatile=True)  # int64, >= 1
    ep32 = (ep & 0xFFFFFFFF).to(tl.int32)  # wraps; compared by signed difference
    hoff = (ep & 1) * WORLD * max_words  # half, in 8-byte words
    tag = (ep & 0xFFFFFFFF) << 32
    if PLANT_S:
        _lam_delay(offs.to(tl.int64), plant_s_ns)
    # push: this rank's words to every rank's buf[h][RANK][w]
    for i in range(0, nwords, BLOCK):
        o = i + offs
        m = o < nwords
        d = tl.load(src_ptr + o, mask=m, other=0)
        v = tag | (d.to(tl.uint32, bitcast=True).to(tl.int64))
        for p in tl.static_range(WORLD):
            base = tl.load(ptrs_ptr + p)
            _lam_st64(base + (hoff + RANK * max_words + o.to(tl.int64)) * 8, v, m.to(tl.int32))
    if PLANT_C:
        _lam_delay(offs.to(tl.int64), plant_c_ns)
    # poll: every rank's words from this rank's own buffer
    lbase = tl.load(ptrs_ptr + RANK)
    tot = WORLD * nwords
    for i in range(0, tot, BLOCK):
        o = i + offs
        m = o < tot
        oc = tl.where(m, o, 0)
        r = oc // nwords
        w = oc - r * nwords
        addr = lbase + (hoff + r.to(tl.int64) * max_words + w.to(tl.int64)) * 8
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
        tl.store(out_ptr + o, res, mask=m)
    tl.debug_barrier()
    tl.store(ep_ptr, ep + 1)


def svlam_env():
    test = os.environ.get("SGLANG_TEST_DV2_SVLAM", "0") == "1"
    dl_s = float(os.environ.get("SGLANG_DV2_SVLAM_DEADLINE_S", str(_DEF_DEADLINE_S)) or _DEF_DEADLINE_S)
    max_words = int(os.environ.get("SGLANG_DV2_SVLAM_MAX_WORDS", "16384") or 16384)
    return test, dl_s, max_words


class Dv2SvLam:
    """Per-rank state: symmetric int64 buffer [2][world][max_words], the unicast pointers of every rank's buffer, and the
    device epoch. Construction is collective on `group` (a torch ProcessGroup); call it eagerly on every rank, never
    while a CUDA graph is being captured. `ok` is the same on every rank; when False, `decline` says why and callers use
    their NCCL path."""

    BLOCK = 1024

    def __init__(self, group, rank: int, world: int, device, max_words: int = 0, mut: str = "", plant=None):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        test, dl_s, env_mw = svlam_env()
        if (mut or plant) and not test:
            raise RuntimeError("dv2 SVLAM: mutants / plants are TEST ONLY (SGLANG_TEST_DV2_SVLAM=1)")
        if mut not in _MUTS:
            raise RuntimeError(f"dv2 SVLAM: unknown mutant {mut!r}")
        if dl_s < _MIN_DEADLINE_S and not test:
            raise RuntimeError("dv2 SVLAM: a deadline under %.0f s is TEST ONLY" % _MIN_DEADLINE_S)
        self.rank, self.world, self.dev = int(rank), int(world), device
        self.max_words = int(max_words or env_mw)
        self.deadline_ns = int(dl_s * 1e9)
        self.mut = _MUTS[mut]
        kind, prank, pns = plant if plant else ("", -1, 0)
        self.plant_s_on, self.plant_c_on = kind == "store", kind == "consumer"
        self.plant_s = int(pns) if (self.plant_s_on and prank == self.rank) else 0
        self.plant_c = int(pns) if (self.plant_c_on and prank == self.rank) else 0
        self.calls = 0
        self.ok, self.decline = False, ""
        self.buf, self._hdl = None, None
        host = int.from_bytes(hashlib.md5(socket.gethostname().encode()).digest()[:7], "little")  # v0.1 (R2)
        pv = torch.tensor([self.max_words, self.deadline_ns, self.mut, self.world, host], dtype=torch.int64, device=device)
        lo, hi = pv.clone(), pv.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
        if not torch.equal(lo, hi):
            diff = (lo != hi).tolist()
            self.decline = ("max_words / deadline / mutant / world differ across ranks" if any(diff[:4]) else
                            "ranks on more than one host (tested topology: one host; ruling R2 covers one NVLink domain)")
            return
        err = ""
        try:  # v0.1 (N3): a local allocation failure is voted before the rendezvous, so every rank declines together
            en = getattr(symm_mem, "enable_symm_mem_for_group", None)
            if en is not None and hasattr(group, "group_name"):
                try:
                    en(group.group_name)
                except Exception:  # noqa: BLE001  (newer torch needs no enable call)
                    pass
            with torch.inference_mode(False), torch.no_grad():
                self.buf = symm_mem.empty((2 * self.world * self.max_words,), dtype=torch.int64, device=device)
            self.buf.zero_()
            torch.cuda.synchronize(device)  # zeroed before this rank enters the rendezvous
        except Exception as e:  # noqa: BLE001
            err = ("alloc: %s: %s" % (type(e).__name__, e))[:200]
        a = torch.tensor([0 if err else 1], dtype=torch.int32, device=device)
        dist.all_reduce(a, op=dist.ReduceOp.MIN, group=group)
        if int(a.item()) != 1:
            self.decline = err or "another rank failed to allocate"
            self.buf = None
            return
        ptrs, hrank = [], -1
        try:
            hb = symm_mem.rendezvous(self.buf, group=group)
            ptrs = [int(x) for x in hb.buffer_ptrs]
            hrank = int(hb.rank)
            self._hdl = hb
        except Exception as e:  # noqa: BLE001  (declines through the mapping vote below)
            err = ("rendezvous: %s: %s" % (type(e).__name__, e))[:200]
        mine = bool(not err and len(ptrs) == self.world and all(ptrs) and hrank == self.rank
                    and ptrs[self.rank] == int(self.buf.data_ptr()))
        self.ptrs = torch.tensor(ptrs if len(ptrs) == self.world else [0] * self.world, dtype=torch.int64, device=device)
        self.ep = torch.ones((1,), dtype=torch.int64, device=device)
        v = torch.tensor([1 if mine else 0], dtype=torch.int32, device=device)
        dist.all_reduce(v, op=dist.ReduceOp.MIN, group=group)
        self.ok = int(v.item()) == 1
        if not self.ok:
            self.decline = (err or "unicast pointer mismatch here") if not mine else "another rank declined the mapping"
        torch.cuda.synchronize(device)

    def fits(self, t: torch.Tensor) -> bool:
        nb = t.numel() * t.element_size()
        return self.ok and nb % 4 == 0 and nb // 4 <= self.max_words

    def gather(self, t: torch.Tensor) -> torch.Tensor:
        """[world, *t.shape] with out[r] = rank r's t (bytes), like all_gather_into_tensor. Callers check fits() first;
        fits() depends only on the shape and dtype, so every rank of a same-shape call takes the same path."""
        if not self.fits(t):
            raise RuntimeError(f"dv2 SVLAM gather: {tuple(t.shape)} {t.dtype} does not fit (ok={self.ok} {self.decline})")
        src = t.contiguous().reshape(-1).view(torch.int32)
        out = torch.empty((self.world,) + tuple(t.shape), dtype=t.dtype, device=t.device)
        nw = int(src.numel())
        _svlam_kernel[(1,)](src, out.reshape(-1).view(torch.int32), self.ptrs, self.ep, nw, self.max_words,
                            self.deadline_ns, self.plant_s, self.plant_c, RANK=self.rank, WORLD=self.world,
                            BLOCK=self.BLOCK, MUT=self.mut, PLANT_S=self.plant_s_on, PLANT_C=self.plant_c_on,
                            num_warps=self.BLOCK // 32)
        self.calls += 1
        return out

    def epoch(self) -> int:
        """Device epoch - 1 = gather calls this rank ran (captured replays included); one host sync."""
        return int(self.ep[0].item()) - 1
