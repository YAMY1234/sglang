# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/src_gp/sources/kernel_src/rubin/inference/mega/genphase_tail.py (vllm.* imports rewritten to sglang.srt.layers.moe.k31_genphase.vk; code otherwise unchanged)
"""Generation-phase kernel tail: one arrival counter, one cross-rank barrier.

The tail has to guarantee three things before the next call can touch this rank:

  1. every CTA of this rank has finished (its counters are no longer read),
  2. the tail-reset span is zero again,
  3. every peer has finished its FC2 stores into this rank's pre-reduced plane
     (the top-k reduce reads it) and has itself finished 1 and 2 (the next
     call's communication writes into its counters).

Instead of two grid-wide syncs around a CTA-parallel reset, every CTA arrives
once on a local counter and leaves; the CTA whose arrival completes the count
(it has acquired every other arrival) resets the small tail span itself and then
runs the sense-reversing all-rank barrier alone. The barrier alternates between
two signal slots and between counting up and down, keyed by a per-call epoch that
lives in the workspace like the baseline's phase counter, so its signals never
need resetting.

With a standalone top-k reduce that acquires the mega kernel's producer_done count (wexp EF1),
that count's add is the one arrival and elects the last arriver; ``arrive`` and its done
counter are not used on that path. The reset and the barrier below are unchanged.
"""

from typing import ClassVar
import os as _wexp_l3ap_os  # wexp l3ap
_WEXP_TAILAP = _wexp_l3ap_os.environ.get("SGLANG_K31_WEXP_TAILAP", "0") == "1"  # wexp l3ap
if _wexp_l3ap_os.environ.get("SGLANG_K31_WEXP_L3", "0") == "1":  # wexp l3ap
    raise RuntimeError("wexp L3 (SGLANG_K31_WEXP_L3) is not built in apply_l3ap v0.1")  # wexp l3ap
if _WEXP_TAILAP:  # wexp l3ap
    print("WEXP_L3AP_ENV TAILAP", flush=True)  # wexp l3ap

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from .....helpers.device_workspace import DeviceWorkspace
from ......common.ptx_helpers import red_add_relaxed_sys_s32
from ......common.spin_guard import globaltimer_ns, spin_guard


class GenphaseTail:
    done_counter_region: ClassVar[str] = "rubin.genphase_tail.done_counter"
    epoch_region: ClassVar[str] = "rubin.genphase_tail.epoch"
    signal_region: ClassVar[str] = "rubin.genphase_tail.signal"
    # Device-accessible address of this session's served EP-balance ring (megamoe_rubin/ep_balance.py), written once
    # by the host after the workspace is carved; 0 = no logging.
    epbal_region: ClassVar[str] = "rubin.genphase_tail.epbal_ring_addr"
    # wexp A+: 0 until the first call's housekeeper ran (span 1 unused before it); then 1 for good.  # wexp l3ap
    started_region: ClassVar[str] = "wexp.genphase_tail.tailap_started"

    def __init__(self, *, world_size: int) -> None:
        self.world_size = world_size

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        workspace.register(
            self.done_counter_region, cutlass.Int32, (1,), buffer_space="local", byte_alignment=16, reset="tail_reset"
        )
        workspace.register(
            self.epoch_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        workspace.register(
            self.epbal_region, cutlass.Int64, (1,), buffer_space="local", byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        workspace.register(
            self.signal_region,
            cutlass.Int32,
            (4,) if _WEXP_TAILAP else (2,),  # wexp l3ap: 4-slot ring under A+
            buffer_space="shared",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        if _WEXP_TAILAP:  # wexp l3ap
            workspace.register(
                self.started_region, cutlass.Int32, (1,), buffer_space="local", byte_alignment=16,
                reset="zero_on_first_allocate",
            )

    @cute.jit
    def read_epoch(self, workspace: DeviceWorkspace) -> Int32:
        """This call's epoch. Only the last arriver advances it, after every CTA has arrived."""
        return cute.arch.load(workspace.ptr(self.epoch_region), Int32, sem="relaxed", scope="gpu")

    @cute.jit
    def arrive(self, workspace: DeviceWorkspace, cta_count: Int32) -> cutlass.Boolean:
        """One thread per CTA. Returns True on the CTA whose arrival completes the count."""
        old = cute.arch.atomic_add(workspace.ptr(self.done_counter_region), Int32(1), sem="acq_rel", scope="gpu")
        return old == cta_count - Int32(1)

    @cute.jit
    def reset_tail_space(self, workspace: DeviceWorkspace, lane_idx: Int32, lane_count: int) -> None:
        workspace.reset_tail_space("shared", lane_idx, lane_count)
        workspace.reset_tail_space("local", lane_idx, lane_count)

    @cute.jit
    def cross_rank_barrier(self, workspace: DeviceWorkspace, peer_rank_ptr_mapper, epoch: Int32) -> None:
        """Single thread: release everything this rank did, signal every rank, wait for every rank."""
        status = epoch & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int32(1)
        signal_target = Int32(self.world_size)
        if (status >> Int32(1)) != Int32(0):
            signal_delta = Int32(-1)
            signal_target = Int32(0)
        cute.arch.fence_acq_rel_sys()
        signal_address = workspace.ptr(self.signal_region).toint()
        for destination_rank in cutlass.range_constexpr(self.world_size):
            red_add_relaxed_sys_s32(
                peer_rank_ptr_mapper.map(signal_address, Int32(destination_rank), Int64(signal_phase * Int32(4))),
                signal_delta,
            )
        cute.arch.store(workspace.ptr(self.epoch_region), epoch + Int32(1), sem="relaxed", scope="gpu")
        local_signal = workspace.ptr(self.signal_region) + signal_phase
        spin_start_ns = globaltimer_ns()
        while cute.arch.load(local_signal, Int32, sem="acquire", scope="sys") != signal_target:
            spin_guard(spin_start_ns, 50, local_signal, signal_target)

    @cute.jit
    def signal_done(self, workspace: DeviceWorkspace, peer_rank_ptr_mapper, epoch: Int32) -> None:
        """Single thread: the barrier's arrival half only. Tells every rank that this
        rank has reset its tail span for call ``epoch``; the next call's communication
        kernel waits for it (``wait_previous_done``) before it adds into a peer's
        tail-reset counters.

        System fence: the peer that acquires the signal (sys scope) then adds into this
        rank's tail-reset counters, so the reset has to be released at the scope of that
        observer; a gpu-scope fence is only morally strong against gpu-scope readers. The
        FC2 stores still in flight to peers carry their own arrival through the
        self-validating combine plane and are not what this fence is for.
        """
        status = epoch & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int32(1)
        if (status >> Int32(1)) != Int32(0):
            signal_delta = Int32(-1)
        # The epoch first, behind a gpu-scope release: the next call's communication kernel reads it at entry
        # (the standalone reduce waits on producer_done, not on the epoch: wexp TFX doc fix),
        # so it must not sit behind the system fence that the peer-facing signals need.
        cute.arch.fence_acq_rel_gpu()
        cute.arch.store(workspace.ptr(self.epoch_region), epoch + Int32(1), sem="relaxed", scope="gpu")
        cute.arch.fence_acq_rel_sys()
        signal_address = workspace.ptr(self.signal_region).toint()
        for destination_rank in cutlass.range_constexpr(self.world_size):
            red_add_relaxed_sys_s32(
                peer_rank_ptr_mapper.map(signal_address, Int32(destination_rank), Int64(signal_phase * Int32(4))),
                signal_delta,
            )

    @cute.jit
    def signal_reset(self, workspace: DeviceWorkspace, peer_rank_ptr_mapper, epoch: Int32) -> None:  # wexp l3ap
        """wexp A+ H4, single thread, early in call ``epoch``: span (epoch + 1) & 1 is zero again, tell every rank (their
        call epoch + 1 pushers add into it after wait_previous_done). Slot epoch & 3; +1 while (epoch >> 2) & 1 is 0, else
        -1. Same release pattern as signal_done (fence.acq_rel.sys, then relaxed sys reds), without the epoch store."""
        signal_phase = epoch & Int32(3)
        signal_delta = Int32(1)
        if ((epoch >> Int32(2)) & Int32(1)) != Int32(0):
            signal_delta = Int32(-1)
        cute.arch.fence_acq_rel_sys()
        signal_address = workspace.ptr(self.signal_region).toint()
        for destination_rank in cutlass.range_constexpr(self.world_size):
            red_add_relaxed_sys_s32(
                peer_rank_ptr_mapper.map(signal_address, Int32(destination_rank), Int64(signal_phase * Int32(4))),
                signal_delta,
            )

    @cute.jit
    def advance_epoch(self, workspace: DeviceWorkspace, epoch: Int32) -> None:  # wexp l3ap
        """wexp A+ last arriver, single thread: gpu-scope release of the whole call (the arrivals it acquired), then
        epoch + 1 (the next comm kernel's entry acquire and the next housekeeper's H1 pair with it)."""
        cute.arch.fence_acq_rel_gpu()
        cute.arch.store(workspace.ptr(self.epoch_region), epoch + Int32(1), sem="relaxed", scope="gpu")

    @cute.jit
    def previous_done_observation(self, workspace: DeviceWorkspace) -> Int32:
        """An early, unordered read of the slot the previous call's done signals count
        into, to be confirmed by ``wait_previous_done`` right before it matters."""
        previous = self.read_epoch(workspace) - Int32(1)
        signal_phase = previous & Int32(1)
        if cutlass.const_expr(_WEXP_TAILAP):  # wexp l3ap: 4-slot ring
            signal_phase = previous & Int32(3)
        # Acquire, so that when this early value already meets the target (the usual case) the
        # adds into the peer's tail-reset counters are ordered after the peer's reset without
        # another load; the latency is overlapped either way.
        return cute.arch.load(workspace.ptr(self.signal_region) + signal_phase, Int32, sem="acquire", scope="sys")

    @cute.jit
    def wait_previous_done(self, workspace: DeviceWorkspace, observed: Int32) -> None:
        """Spin until every rank has signaled the previous call.

        On the first call (epoch 0) the previous slot is phase 1 counting down to 0, and
        the zero-initialized slot already reads 0, so no guard is needed; the same
        formula also covers the epoch's 32-bit wrap, which a guard on ``epoch != 0``
        would have skipped.
        """
        epoch = self.read_epoch(workspace)
        previous = epoch - Int32(1)
        status = previous & Int32(3)
        signal_phase = status & Int32(1)
        signal_target = Int32(self.world_size)
        if cutlass.const_expr(_WEXP_TAILAP):  # wexp l3ap: 4-slot ring, sense flips every 4 calls
            signal_phase = status
            if ((previous >> Int32(2)) & Int32(1)) != Int32(0):
                signal_target = Int32(0)
        else:  # wexp l3ap
            if (status >> Int32(1)) != Int32(0):
                signal_target = Int32(0)
        local_signal = workspace.ptr(self.signal_region) + signal_phase
        spin_start_ns = globaltimer_ns()
        while observed != signal_target:
            observed = cute.arch.load(local_signal, Int32, sem="acquire", scope="sys")
            spin_guard(spin_start_ns, 51, local_signal, signal_target)
