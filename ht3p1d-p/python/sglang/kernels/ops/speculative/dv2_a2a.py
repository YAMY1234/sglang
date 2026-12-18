# SPDX-License-Identifier: Apache-2.0
"""dv2 V2PORT v0.41 (SGLANG_DV2_D2RS_PUSH=1, with SGLANG_DV2_D2RS; RIG ONLY): the request-sharded pool's all-to-all as a symmetric-memory PUSH.

D2RS (v0.40) sends each request's local top-2048 list (RB bytes a request) only to the rank that rolls the request out under RSR; v0 used NCCL
all_to_all_single, which measured 20.2 us a call at TP4 B 16 (RSRX smoke trace, CUPTI on), more than the multimem all-gather it replaced. Here every
rank stores its rows straight into the owner's symmetric receive buffer over NVLink (st.relaxed.sys.global.v4 to the peer's buffer pointer), between
the stock symmetric-memory barriers of device_communicators/triton_symm_mem_ag.py (_blockwise_barrier: atom release.sys CAS 0 -> 1 on every peer's
signal pad, atom acquire.sys CAS 1 -> 0 on its own + fence.proxy.alias; bar.sync before / after), called the way the stock all-gather calls them:
an entry barrier (no rank stores call i + 1 rows before every rank has launched call i + 1, i.e. finished reading call i's buffer on its stream:
the WAR edge), the stores, bar.sync, the exit barrier (the release orders this CTA's stores before the peers' acquire; every CTA of every rank
passes it before any rank's kernel ends, so the owner's next kernel (global_c) reads complete rows). The only change from the stock all-gather is
the store target: one peer's buffer (unicast) instead of the multicast address. kernel-sync-audit: the stock barrier and stores of the same
.relaxed.sys strength (bucket 2 by the R3 precedent of the stock kernel); a 12b review is needed before served use (rig only until then).
Receive layout on the owner o: [source rank][n_o rows][RB] with n_o = min(chunk, B - o chunk), i.e. the gathered layout global_c reads with B = n_o.
v0.43: TEST-ONLY constexprs SKIP_EXIT_SYNC / STORE_DELAY_NS for REVIEW_A2A's M1 must-fail twin (default 0: the served kernel's code is unchanged)."""
import hashlib
import os

import torch
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

import sglang.srt.distributed.device_communicators.triton_symm_mem_ag as _agmod
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (  # the stock helpers, unmodified
    _MAX_BLOCKS,
    _blockwise_barrier,
    _get_flat_tid,
    _local_ld_128,
    _sync_threads,
)

# v0.42 (REVIEW_A2A C3): the R3 precedent covers the STOCK barrier module only; A2APush refuses (-> the init vote declines on every rank) unless
# the imported module's md5 equals the reviewed copy (_AG_MD5_PIN below). An edited module is our variant and needs its own review.
_AG_MD5_PIN = "d7ac1aa405a86f86af36ed77a29db0e2"
_BLOCK_THREADS = 1024
_BLOCKS = 8  # <= _MAX_BLOCKS: the signal pad holds _MAX_BLOCKS * world slots
_TEST_DELAY_NS = 200000  # v0.43 REVIEW_A2A M1 (TEST ONLY): the one store delay the twin kit uses (baked into _spin_test_delay's PTX)


@triton.jit
def _st_peer_128(ptr, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            st.relaxed.sys.global.v4.b32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[ptr, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ld_u64(ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $2, 1;
            mov.u64 $0, 0;
            @!%p0 bra end;
            ld.global.b64 $0, [$1];
            end:
        }
        """,
        "=l,l,r",
        args=[ptr, mask.to(tl.int32)],
        dtype=(tl.uint64),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _spin_test_delay():
    """v0.43 TEST ONLY (REVIEW_A2A M1 twin): every thread spins on %globaltimer for 200 us (= _TEST_DELAY_NS). Compiled only when the
    STORE_DELAY_NS constexpr is non-zero, which push() allows only under SGLANG_TEST_DV2_A2A_TWIN=1."""
    tl.inline_asm_elementwise(
        """
        {
            .reg .u64 %dlt<2>;
            .reg .pred %dlp<1>;
            mov.u64 %dlt0, %globaltimer;
            dlspin:
            mov.u64 %dlt1, %globaltimer;
            sub.u64 %dlt1, %dlt1, %dlt0;
            setp.lt.u64 %dlp0, %dlt1, 200000;
            @%dlp0 bra dlspin;
            mov.u32 $0, 0;
        }
        """,
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _a2a_push_kernel(
    input_ptr,
    buffer_ptrs,
    signal_pad_ptr,
    B,
    chunk,
    CPR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
    MUT_OWNER: tl.constexpr,
    SKIP_EXIT_SYNC: tl.constexpr = 0,  # v0.43 TEST ONLY (REVIEW_A2A M1 twin): drop the bar.sync + exit barrier
    STORE_DELAY_NS: tl.constexpr = 0,  # v0.43 TEST ONLY (M1): 0 or _TEST_DELAY_NS, a spin before this rank's stores
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")
        _sync_threads()
    if STORE_DELAY_NS != 0:
        _spin_test_delay()

    total = B * CPR
    pid = tl.program_id(axis=0)
    tid = _get_flat_tid().to(tl.int32)  # v0.41b: %tid is uint32; B / chunk are signed (Triton refuses mixed-signedness division)
    block_start = pid * BLOCK_SIZE
    bptrs = buffer_ptrs.to(tl.pointer_type(tl.uint64))
    while block_start < total:
        c = block_start + tid
        mask = c < total
        cc = tl.where(mask, c, 0)
        b = cc // CPR
        k = cc % CPR
        o = b // chunk
        row = b - o * chunk
        n_o = tl.minimum(chunk, B - o * chunk)
        owner = (o + MUT_OWNER) % WORLD_SIZE  # MUT_OWNER: TEST ONLY (the rows go to the next rank)
        base = _ld_u64(bptrs + owner, mask)
        off = ((RANK * n_o + row) * CPR + k).to(tl.int64) * 16
        dst = (base.to(tl.int64) + off).to(tl.pointer_type(tl.uint64))
        in_ptr = input_ptr.to(tl.pointer_type(tl.uint64)) + cc * 2
        x, y, z, w = _local_ld_128(in_ptr, mask)
        _st_peer_128(dst, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    if SKIP_EXIT_SYNC == 0:
        _sync_threads()
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


class A2APush:
    """One symmetric receive buffer of max_recv_bytes on every rank (collective at construction: call on every rank, eagerly, outside capture)."""

    def __init__(self, device_group, rank: int, world: int, max_recv_bytes: int, device):
        assert world <= 64 and _BLOCKS <= _MAX_BLOCKS
        self.ag_file = os.path.realpath(_agmod.__file__)
        with open(self.ag_file, "rb") as f:
            self.ag_md5 = hashlib.md5(f.read()).hexdigest()
        if self.ag_md5 != _AG_MD5_PIN:  # REVIEW_A2A C3: fail closed (the caller's vote declines the push on every rank)
            raise RuntimeError(f"A2APush: {self.ag_file} md5 {self.ag_md5} != reviewed {_AG_MD5_PIN} (REVIEW_A2A C3)")
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), _MAX_BLOCKS * world * 4))
        with torch.inference_mode(False), torch.no_grad():
            self.buf = symm_mem.empty((int(max_recv_bytes),), dtype=torch.uint8, device=device)
        self.hdl = symm_mem.rendezvous(self.buf, group=device_group)
        if int(self.hdl.rank) != rank or int(self.hdl.world_size) != world:
            raise RuntimeError(f"A2APush: symm_mem rank / world {self.hdl.rank} / {self.hdl.world_size} != {rank} / {world}")
        bp = getattr(self.hdl, "buffer_ptrs_dev", None)
        if bp is None or (isinstance(bp, int) and bp == 0):  # older handles: build the pointer table once
            self._bp = torch.tensor([int(p) for p in self.hdl.buffer_ptrs], dtype=torch.int64, device=device)
            bp = self._bp.data_ptr()
        self.bptrs = bp
        self.rank, self.world, self.calls = rank, world, 0

    def push(self, lb: torch.Tensor, B: int, chunk: int, n_me: int, RB: int, skip_entry: bool = False, mut_owner: int = 0,
             skip_exit: bool = False, store_delay_ns: int = 0) -> torch.Tensor:
        """lb: this rank's [B][RB] local lists (uint8, contiguous, 16-byte aligned). Returns the owner's [world][n_me][RB] view of its buffer
        (valid until the next push). skip_entry / skip_exit / store_delay_ns / mut_owner are TEST ONLY (REVIEW_A2A must-fail twins M1 / M2);
        skip_entry and skip_exit must be equal on every rank of a call (the signal-pad slots stay balanced only then)."""
        if skip_entry and os.environ.get("SGLANG_TEST_DV2_A2A_SKIP_ENTRY", "0") != "1":  # v0.42 REVIEW_A2A C4: TEST ONLY (the M2 twin)
            raise ValueError("A2APush.push: skip_entry is TEST ONLY: the owner's global_c __ldg reads are safe only while the entry barrier "
                             "keeps peers from storing call i + 1 rows (REVIEW_A2A E7 / C4)")
        if (skip_exit or store_delay_ns) and os.environ.get("SGLANG_TEST_DV2_A2A_TWIN", "0") != "1":  # v0.43: TEST ONLY (the M1 twin)
            raise ValueError("A2APush.push: skip_exit / store_delay_ns are TEST ONLY (REVIEW_A2A M1; SGLANG_TEST_DV2_A2A_TWIN=1)")
        if store_delay_ns not in (0, _TEST_DELAY_NS):
            raise ValueError(f"A2APush.push: store_delay_ns must be 0 or {_TEST_DELAY_NS}")
        assert RB % 16 == 0 and lb.is_contiguous() and lb.data_ptr() % 16 == 0 and lb.numel() >= B * RB
        assert self.world * chunk * RB <= self.buf.numel() and chunk * self.world >= B
        _a2a_push_kernel[(_BLOCKS, 1, 1)](
            lb, self.bptrs, self.hdl.signal_pad_ptrs_dev, B, chunk,
            CPR=RB // 16, BLOCK_SIZE=_BLOCK_THREADS, RANK=self.rank, WORLD_SIZE=self.world,
            SKIP_ENTRY_SYNC=1 if skip_entry else 0, MUT_OWNER=int(mut_owner), SKIP_EXIT_SYNC=1 if skip_exit else 0,
            STORE_DELAY_NS=int(store_delay_ns), num_warps=_BLOCK_THREADS // 32,
        )
        self.calls += 1
        return self.buf[: self.world * n_me * RB]
