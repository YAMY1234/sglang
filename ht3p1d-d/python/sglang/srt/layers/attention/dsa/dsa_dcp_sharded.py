# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""DSA indexer top-k under decode context parallelism (DCP).

The index-K cache is sharded by token: global position p of a request lives on
rank p % N at local position p // N. Each rank selects the top-k of its own
keys, the ranks all-gather (score, global position) candidates, and every rank
selects the global top-k from them. A key in the global top-k ranks within the
top-k of its own shard, so the merge is exact.

Both selections run the v2 top-k kernel, which orders by score descending,
then column ascending. Local columns are in global position order, and the
merge scatters candidates into a row indexed by global position, so ties
resolve by global position at both steps. With 8 or 16 ranks and multicast,
decode rows instead merge in one kernel (``DcpTopKMerge``).
"""

from collections import OrderedDict
from functools import partial
from itertools import accumulate
import os
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dcp_kernels import _gather_candidate_prefix_kernel
from sglang.kernels.ops.attention.dsa import k31ht_select as _k31ht_select
# wcore DSAMETA Form H (SGLANG_K31_DSAMETA_HOIST=1, default 0: nothing imported): the first DSA layer's step ops made at forward start
_DSAMETA = None
if os.environ.get("SGLANG_K31_DSAMETA_HOIST", "0") == "1":
    from sglang.kernels.ops.attention.dsa.k31ht_idxmx import dsameta as _DSAMETA
from sglang.kernels.ops.attention.dsa.dcp_topk_merge import (
    DCP_TOPK_MERGE_NUM_STATS,
    dcp_topk_fused,
    dcp_topk_merge,
    dcp_topk_split,
    dcp_topk_merge_buffer_numel,
    dcp_topk_merge_row_slot,
    dcp_topk_merge_pushed,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    candidates_cluster_max_rows,
    candidates_cluster_size,
    topk_lpt_row_map,
    topk_transform_candidates_dcp_push,
    topk_transform_candidates_v2,
    topk_transform_packed_v2,
    topk_transform_paged_v2,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    is_one_nvlink_clique,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
from sglang.srt.layers.dcp.comm import all_gather_kv_cache_for_dcp
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import print_info_once

_ZEROS: dict[torch.device, torch.Tensor] = {}
_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = _SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


class DcpCandidateAllGather:
    """All-gather of the top-k candidates over the DCP group through torch
    symmetric memory (NVLS multimem, as TorchSymmMemCommunicator does for
    all-reduce): every rank writes its candidates into one symmetric output
    buffer, rendezvoused once at init. Falls back to the group all-gather when
    multicast is unavailable or the payload does not fit. Only the first
    min(local_lens[row], topk) pairs in each row are valid.
    """

    def __init__(self, group, max_rows: int, topk: int):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.max_rows = max_rows
        self.topk = topk
        self.merge_buffer: Optional[torch.Tensor] = None
        self.out: Optional[torch.Tensor] = None
        self.prefix_handle = None
        self.group_name = group.device_group.group_name
        if not all(in_the_same_node_as(group.cpu_group)) and not is_one_nvlink_clique(
            group.cpu_group, group.device
        ):
            return
        prefix = group.world_size == 8 and topk == 2048 and get_platform().is_sm100
        if prefix:
            symm_mem.set_signal_pad_size(
                max(symm_mem.get_signal_pad_size(), 32 * group.world_size * 4)
            )
        per_rank = max_rows * topk * 2  # int32 (score bits, position) pairs
        out = symm_mem.empty(
            group.world_size * per_rank, dtype=torch.int32, device=group.device
        )
        handle = symm_mem.rendezvous(out, self.group_name)
        if handle.multicast_ptr != 0:
            self.out = out
            if prefix:
                self.prefix_handle = handle

    def __call__(
        self,
        t: torch.Tensor,
        *,
        local_lens: torch.Tensor,
        compact_prefix: bool = False,
    ) -> torch.Tensor:
        n = t.numel()
        if (
            self.out is None
            or t.shape[1] != self.topk
            or n * self.group.world_size > self.out.numel()
        ):
            return self.group.all_gather(t, dim=0)
        out = self.out[: self.group.world_size * n]
        if self.prefix_handle is None:
            torch.ops.symm_mem.multimem_all_gather_out(t.view(-1), self.group_name, out)
        else:
            handle = self.prefix_handle
            _gather_candidate_prefix_kernel[(8 if t.shape[0] <= 512 else 32,)](
                t,
                local_lens,
                handle.multicast_ptr,
                handle.signal_pad_ptrs_dev,
                t.shape[0],
                COMPACT_PREFIX=compact_prefix,
                TOPK=t.shape[1],
                RANK=handle.rank,
                WORLD=handle.world_size,
                BLOCK=512,
                num_warps=16,
            )
        return out.view(self.group.world_size * t.shape[0], *t.shape[1:])

    def merge_scores(self, rows: int, width: int) -> torch.Tensor:
        # Like the candidate buffer, this scratch is consumed before the next
        # merge. Reserve it during eager warmup and reuse it across graph batch
        # sizes: a context-sized allocation per capture can exhaust VRAM.
        # Never replace storage that a captured graph may still reference.
        if (
            self.merge_buffer is None
            and 0 < rows <= self.max_rows
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.merge_buffer = torch.empty(
                (self.max_rows, width), dtype=torch.float32, device=self.group.device
            )
        if (
            self.merge_buffer is not None
            and rows <= self.max_rows
            and width <= self.merge_buffer.shape[1]
        ):
            return self.merge_buffer[:rows, :width]
        return torch.empty((rows, width), dtype=torch.float32, device=self.group.device)


_CANDIDATE_ALL_GATHER: Optional[DcpCandidateAllGather] = None


def init_dcp_candidate_all_gather(max_rows: int, topk: int) -> None:
    """Collective over the DCP group; call on every rank before CUDA graph
    capture."""
    global _CANDIDATE_ALL_GATHER
    if _CANDIDATE_ALL_GATHER is not None:  # one buffer per process
        return
    _CANDIDATE_ALL_GATHER = DcpCandidateAllGather(
        get_parallel().dcp_group, max_rows, topk
    )


_CANDIDATE_CLUSTER_FLOOR = 16384

# Candidates per rank in the merge. Over 109824 decode rows of six real
# workloads (32K and 100K contexts, all 24 DSA layers), a rank held at most 339
# of a row's global top-2048 keys under DCP8, so 384 needs no fallback there.
_DCP_MERGE_CAND_K = 384
# DCP4 (push mode only): SGLANG_DCP4_PUSH_CAND_K, default 768, which keeps the
# union at 3072 >= 2048 keys, as 8 x 384, so no rank can certify fewer than the
# global top-2048 it holds.


def _merge_cand_k(world: int, topk: int) -> int:
    if world != 4:
        return _DCP_MERGE_CAND_K
    cand_k = envs.SGLANG_DCP4_PUSH_CAND_K.get()
    if cand_k % 32 or not (topk <= world * cand_k and cand_k <= topk):
        raise ValueError(
            f"SGLANG_DCP4_PUSH_CAND_K must be a multiple of 32 in "
            f"[{topk // world}, {topk}], got {cand_k}"
        )
    return cand_k


class DcpTopKMerge:
    """Exact global top-k merge of decode rows in one kernel; see
    jit/csrc/dsa/dcp_topk_merge.cuh. Needs 8 or 16 ranks (one warp each), top-k
    2048 and multicast; ``usable`` is False otherwise. ``split``: candidates come
    from the context-split verify indexer. ``push`` (token interleave only): the
    local top-k selects only the candidates and pushes them (``merge_pushed``)."""

    cand_k = _DCP_MERGE_CAND_K
    merge_warps = 0
    owner_merge = False
    owner_all_rows = False  # ow1 word (default off)
    owner_queue: Optional[torch.Tensor] = None  # SGLANG_K31_DCP_OWNER_QUEUE (default off): the merge's row ticket
    owner_queue_grid = 0
    fused_queue: Optional[torch.Tensor] = None  # SGLANG_K31_DCP_TOPK_FUSED (default off): the fused kernel's row ticket
    fused_version = 0  # 1 = one fused kernel, 2 = split select + merge, 3 = 2 with select3, 4 = 3 with select4
    fused_threads = 0
    fused_grid = 0
    fused_trace: Optional[torch.Tensor] = None  # bench only (SGLANG_K31_DCP_TOPK_FUSED_TRACE): per-row phase stamps
    _owner_fallback_logged = False
    _cw = None  # K31 COLDW: the dry launch's private state (built once, outside graph capture)
    _cw_kw = None  # K31 COLDW: rows -> the real push's instantiation flags (recorded by merge_pushed)
    _cw_pending = False  # K31 COLDW: a dry launch forked and not yet joined
    c16 = None  # K31 C16 (SGLANG_K31_DCP_C16, default off): k31_c16.C16 when built
    c16_calls = 0  # host-side count of calls that took C16 (eager calls and captures)

    def __init__(
        self,
        group,
        max_rows: int,
        topk: int,
        split: bool = False,
        push: bool = False,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank = group.rank_in_group
        self.world = group.world_size
        self.max_rows = max_rows
        self.split = split
        self.push = push and not split
        self.buffer: Optional[torch.Tensor] = None
        self.multicast_ptr = 0
        self.peer_ptrs: Optional[torch.Tensor] = None
        self.counters: Optional[torch.Tensor] = None
        # 1 where a row's candidates could not certify the result (for tests)
        self.fallback: Optional[torch.Tensor] = None
        # running totals of the kernels (DCP_TOPK_MERGE_NUM_STATS), reported by
        # log_line from a copy one report old, so reading them never syncs
        self.stats: Optional[torch.Tensor] = None
        self._stats_host: Optional[torch.Tensor] = None
        self._stats_copied: Optional[torch.cuda.Event] = None
        self._stats_reported = [0] * DCP_TOPK_MERGE_NUM_STATS
        self._report_index = 0
        self.union_scratch: Optional[torch.Tensor] = None
        # push only: the local top-k's sampled single pass, and the rows it redid exactly
        self.sampled = self.push and envs.SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED.get()
        self.sampled_min_len = envs.SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED_MIN_LEN.get()
        # sampled only: blocks launched longest row first (when the rows take two waves)
        self.lpt = self.sampled and envs.SGLANG_DSA_DCP_TOPK_PUSH_LPT.get()
        self.lpt_row_map: Optional[torch.Tensor] = None
        self._lpt_layer: Optional[int] = None  # the first DSA layer of a step (prepare_step)
        self.sampled_fallbacks: Optional[torch.Tensor] = None
        self._fallbacks_host: Optional[torch.Tensor] = None
        self._fallbacks_reported = 0

        world = group.world_size
        # 16 ranks only on megakernel paths; stock DCP16 keeps the all-gather.
        worlds = (8, 16) if split or megakernel_enabled() else (8,)
        if self.push:
            worlds += (4,)
        self.cand_k = _merge_cand_k(world, topk)
        self.merge_warps = envs.SGLANG_DCP4_PUSH_MERGE_WARPS.get() if world == 4 and self.cand_k == topk else 0
        if self.merge_warps:
            print_info_once(f"DSA DCP4 push merge: {self.merge_warps} warps per rank (cand_k {self.cand_k} == top-k)")
        self.owner_merge = bool(self.merge_warps) and envs.SGLANG_DCP4_PUSH_OWNER_MERGE.get()
        # owner merge blocks one GPU holds at once (512 threads, 64 registers): with fewer rows waiting for another
        # rank's t* than this, an owner's block always has a place, whatever order the blocks are dispatched in
        self.owner_slots = 2 * torch.cuda.get_device_properties(group.device).multi_processor_count
        self.owner_cluster_rows = 0  # owner mode needs the plain launch: more rows than this (owner_call)
        if self.owner_merge:
            print_info_once(
                f"DSA DCP4 push merge: owner mode, each row's candidates only to rank row % {world} "
                f"(up to {self.owner_slots + self.owner_slots // (world - 1)} rows; SGLANG_DCP4_PUSH_OWNER_MERGE)"
            )
        # owner merge v2 (default off): page-table slots gathered off the t* path and a tight t* poll; same outputs
        self.owner_v2 = self.owner_merge and os.environ.get("SGLANG_DCP4_PUSH_OWNER_MERGE_V2", "0") == "1"
        if self.owner_v2:
            print_info_once("DSA DCP4 push merge: owner merge v2 on (SGLANG_DCP4_PUSH_OWNER_MERGE_V2=1)")
        # owner merge v4 (default off, on top of v2): the owner block's page-table gather shared by all of its threads after
        # the t* publish; same outputs
        self.owner_v4 = self.owner_v2 and os.environ.get("SGLANG_DCP4_PUSH_OWNER_MERGE_V4", "0") == "1"
        if self.owner_v4:
            print_info_once("DSA DCP4 push merge: owner merge v4 on (SGLANG_DCP4_PUSH_OWNER_MERGE_V4=1)")
        # owner queue (default off): the owner merge on a persistent grid whose blocks take rows by ticket, own rows first,
        # so no wait for t* can block (merge_pushed_owner_q_kernel) and owner mode drops the resident-slot bound (owner_call).
        # Same outputs. SGLANG_K31_DCP_OWNER_QUEUE_GRID (tests only): at most that many blocks.
        if self.owner_merge and os.environ.get("SGLANG_K31_DCP_OWNER_QUEUE", "0") == "1":
            self.owner_queue = torch.zeros(1, dtype=torch.int32, device=group.device)
            self.owner_queue_grid = int(os.environ.get("SGLANG_K31_DCP_OWNER_QUEUE_GRID", "0"))
            print_info_once(f"DSA DCP4 push merge: owner queue at every row count (SGLANG_K31_DCP_OWNER_QUEUE=1, grid cap {self.owner_queue_grid})")
        # owner mode at every row count (default off): below the cluster-launch limit too, with the plain-launch push; same
        # outputs (the same kernels as above the limit). Read here, applied after the group agrees on the limits.
        self.owner_all_rows = os.environ.get("SGLANG_DCP4_PUSH_OWNER_ALL_ROWS", "0") == "1"
        # sampled push rows trigger the merge launch after their selection, not after their threshold (default off; pair it
        # with SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED_MIN_LEN 16384 on the E16 D; wattn pmd1 / lt1, 11-30)
        self.sampled_late_trigger = self.sampled and os.environ.get("SGLANG_K31_DCP_PUSH_SAMPLED_LATE_TRIGGER", "0") == "1"
        if self.sampled_late_trigger:
            print_info_once("DSA DCP push: sampled rows trigger the merge after their selection (SGLANG_K31_DCP_PUSH_SAMPLED_LATE_TRIGGER=1)")
        # one push wave up to 2 x num_SMs rows (default off; wattn pw1, 11-30): on a GPU whose SM holds one 1024-thread CTA, a call of
        # (num_SMs, 2 x num_SMs] rows takes the 512-thread push module (two CTAs an SM) instead of two waves; same outputs
        _props = torch.cuda.get_device_properties(group.device)
        self.push_sms = _props.multi_processor_count
        self.half_block = (
            self.push
            and os.environ.get("SGLANG_K31_DCP_PUSH_HALF_BLOCK", "0") == "1"
            and _props.max_threads_per_multi_processor <= 1024
        )
        self.half_block_calls = 0  # host-side count of calls that took the 512-thread module (eager calls and captures)
        if self.half_block:
            print_info_once(f"DSA DCP push: calls of ({self.push_sms}, {2 * self.push_sms}] rows take the 512-thread push module (SGLANG_K31_DCP_PUSH_HALF_BLOCK=1)")
        # S2' (default off; wattn WATTNR172.19, 12-02): 1 = the calls that take the 512-thread push module run its sampled collect in
        # the masked form (collect_masked4); same candidate slots, same selected sets. Acts only with SGLANG_K31_DCP_PUSH_HALF_BLOCK=1.
        self.select_mask512 = self.half_block and os.environ.get("SGLANG_K31_DCP_PUSH_SELECT_MASK512", "0") == "1"
        self.select_mask512_calls = 0  # host-side count of calls that took the masked-collect 512-thread module
        if self.select_mask512:
            print_info_once("DSA DCP push: the 512-thread push module's sampled collect takes the masked form (SGLANG_K31_DCP_PUSH_SELECT_MASK512=1)")
        # row-resident sampled select (default off; wattn sel3, 11-30): 1 = wherever the 1024-thread push module runs, its sampled rows load
        # the row once (the sample and the compares read registers); 2 = also on the (num_SMs, 2 x num_SMs] calls that
        # SGLANG_K31_DCP_PUSH_HALF_BLOCK gives the 512-thread module (two 1024 waves instead); same outputs
        _rr = os.environ.get("SGLANG_K31_DCP_PUSH_SELECT_RR", "0")
        self.select_rr = (
            int(_rr) if self.push and self.sampled and _rr in ("1", "2") and _props.max_threads_per_multi_processor <= 1024 else 0
        )
        self.select_rr_calls = 0  # host-side count of calls that took the row-resident module (eager calls and captures)
        if self.select_rr:
            print_info_once(f"DSA DCP push: row-resident sampled select on (SGLANG_K31_DCP_PUSH_SELECT_RR={self.select_rr})")
        # linear-bin select half (default off; wattn sel4, 11-30): bit 0 (value 1 or 3) = the 1024-thread push modules (served and
        # SELECT_RR's), bit 1 (value 2 or 3) = the 512-thread module SGLANG_K31_DCP_PUSH_HALF_BLOCK gives (num_SMs, 2 x num_SMs] rows;
        # same selected sets
        _fine = os.environ.get("SGLANG_K31_DCP_PUSH_SELECT_FINE", "0")
        self.select_fine = int(_fine) if self.push and self.sampled and _fine in ("1", "2", "3") else 0
        self.select_fine_calls = 0  # host-side count of calls that took a linear-bin select module (eager calls and captures)
        if self.select_fine:
            print_info_once(f"DSA DCP push: linear-bin select half on (SGLANG_K31_DCP_PUSH_SELECT_FINE={self.select_fine})")
        # S4a CLIP (default off; wattn WATTNR172.23, 12-02): 1 = wherever the linear-bin select half runs, its loops stop after the last
        # round that holds a candidate; same output slots. Acts only with SGLANG_K31_DCP_PUSH_SELECT_FINE.
        self.fine_clip = 1 if self.select_fine and os.environ.get("SGLANG_K31_DCP_PUSH_FINE_CLIP", "0") == "1" else 0
        self.fine_clip_calls = 0  # host-side count of calls that took a clipped linear-bin select module
        if self.fine_clip:
            print_info_once("DSA DCP push: the linear-bin select half stops at the last round that holds a candidate (SGLANG_K31_DCP_PUSH_FINE_CLIP=1)")
        # constant radix digits of BF16 keys (default off; wattn M4, 12-02): bit 0 (value 1 or 3) = the owner merge's select_kth on
        # squeezed keys (M4m), bit 1 (value 2 or 3) = the push's exact tie select skips the rounds every tie shares (M4p); bit 2 with
        # bit 0 (value 5 or 7; wattn M4.1, 12-02) = the owner merge's squeezed select in the M4.1 form (keys squeezed once, threshold
        # bin compacted into shared memory); bit 4 with bits 2 and 0 (value 21 or 23; wattn M4.4, 12-02) = that select with the keys'
        # offsets in one shared array and the threshold bin compacted once (select_kth_sq44); BF16 logits only, same selected sets
        _sq = os.environ.get("SGLANG_K31_DCP_SEL_SQUEEZE", "0")
        self.sel_squeeze = int(_sq) if self.push and _sq in ("1", "2", "3", "5", "7", "21", "23") else 0
        if self.sel_squeeze:
            print_info_once(f"DSA DCP push: constant-digit skips on BF16 keys (SGLANG_K31_DCP_SEL_SQUEEZE={self.sel_squeeze})")
        # NSF (default off; wattn WATTNR218.5): calls that take the linear-bin select fill a one-score threshold bin in buffer order
        # (value-exact top-k, the tie subset is not fixed: serving only; rigs that compare outputs bitwise keep it off).
        # Q4 (default off; wattn WATTNR218.3): the sampled push select samples 8 positions of every 32 instead of 64.
        self.push_nsf = 1 if self.push and self.select_fine and os.environ.get("SGLANG_K31_DCP_PUSH_NSF", "0") == "1" else 0
        self.push_q4 = 1 if self.push and self.sampled and os.environ.get("SGLANG_K31_DCP_PUSH_SAMPLE_Q4", "0") == "1" else 0
        self.push_nsf_calls = 0  # host-side counts of calls that took the NSF / Q4 modules (eager calls and captures)
        self.push_q4_calls = 0
        if self.push_nsf or self.push_q4:
            print_info_once(f"DSA DCP push: NSF {self.push_nsf} (SGLANG_K31_DCP_PUSH_NSF), Q4 {self.push_q4} (SGLANG_K31_DCP_PUSH_SAMPLE_Q4)")
        # one-wave merge on 1024-thread CTAs (default off; wattn mw8, 11-30): with SGLANG_K31_DCP_MERGE_W8=1 and the served 4 merge warps,
        # calls of at most num_SMs rows run the DCP4 merge with 8 warps a source rank (1024 threads, 1 CTA an SM; the .cuh allows 1 an SM
        # at 1024 threads); every block of such a call is resident at once, so owner mode's bound (rows waiting for t* < resident merge
        # blocks, owner_call) holds; larger calls keep 4 warps (owner_slots counts 2 CTAs an SM). Same outputs.
        self.merge_w8 = self.merge_warps == 4 and os.environ.get("SGLANG_K31_DCP_MERGE_W8", "0") == "1"
        self.merge_w8_calls = 0  # host-side count of calls that took the 8-warp merge (eager calls and captures)
        if self.merge_w8:
            from sglang.kernels.ops.attention.dsa.dcp_topk_merge import _jit_dcp_topk_merge_pushed_wide_module

            _jit_dcp_topk_merge_pushed_wide_module(world, topk, 8)  # build / load before any capture
            print_info_once(f"DSA DCP4 push merge: calls of at most {self.push_sms} rows take 8 warps a rank (SGLANG_K31_DCP_MERGE_W8=1)")
        if world not in worlds or topk != 2048:
            print_info_once(
                "DSA DCP top-k merge off: it needs 8 or 16 ranks and top-k 2048"
                if 16 in worlds
                else "DSA DCP top-k merge off: it needs 8 ranks and top-k 2048"
            )
            return
        if not all(in_the_same_node_as(group.cpu_group)) and not is_one_nvlink_clique(
            group.cpu_group, group.device
        ):
            return
        buffer = symm_mem.empty(
            dcp_topk_merge_buffer_numel(world, max_rows, topk, self.cand_k, self.push),
            dtype=torch.int64,
            device=group.device,
        )
        # Zero before the rendezvous: a peer pushes into this buffer as soon as
        # its own rendezvous returns.
        buffer.zero_()
        torch.cuda.synchronize(group.device)
        handle = symm_mem.rendezvous(buffer, group.device_group.group_name)
        if handle.multicast_ptr == 0:
            print_info_once("DSA DCP top-k merge off: no multicast")
            return
        self.buffer = buffer
        self.multicast_ptr = handle.multicast_ptr
        self.peer_ptrs = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=group.device
        )
        if self.owner_merge:
            # per-GPU limits (cluster capacity follows each chip's GPCs); the push and the merge of a call must take the
            # same mode on every rank, so the group decides on the most cluster rows and the fewest slots
            lim = torch.tensor([candidates_cluster_max_rows(), -self.owner_slots], dtype=torch.int64)
            torch.distributed.all_reduce(lim, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group)
            self.owner_cluster_rows, self.owner_slots = int(lim[0]), -int(lim[1])
            if self.owner_all_rows:  # every rank reads the same word, so the group still decides alike
                self.owner_cluster_rows = 0
                print_info_once("DSA DCP4 push merge: owner mode at every row count (SGLANG_DCP4_PUSH_OWNER_ALL_ROWS=1)")
        self.counters = torch.zeros(max_rows, dtype=torch.int64, device=group.device)
        self.fallback = torch.zeros(max_rows, dtype=torch.int32, device=group.device)
        self.stats = torch.zeros(
            DCP_TOPK_MERGE_NUM_STATS, dtype=torch.int64, device=group.device
        )
        self._stats_host = torch.zeros_like(self.stats, device="cpu").pin_memory()
        if self.push:
            # the pushed merge's fallback reads the failed ranks' slots directly
            print_info_once(
                f"DSA DCP top-k merge: the local top-k pushes its best "
                f"{self.cand_k} keys per row to the merge, no local "
                f"top-{topk} (SGLANG_DSA_DCP_TOPK_PUSH)"
            )
            if self.sampled:
                self.sampled_fallbacks = torch.zeros(1, dtype=torch.int32, device=group.device)
                self._fallbacks_host = torch.zeros(1, dtype=torch.int32).pin_memory()
                print_info_once(
                    f"DSA DCP top-k merge: local rows over {max(self.sampled_min_len, 16384)} "
                    "keys select their candidates in one sampled-threshold pass "
                    "(SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED, SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED_MIN_LEN)"
                )
                if self.lpt:
                    # this step's row map, written at its first DSA layer (prepare_step)
                    # [0] = the row count it was built for (0: none yet, so no launch trusts it)
                    self.lpt_row_map = torch.zeros(1 + max_rows, dtype=torch.int32, device=group.device)
                    print_info_once(
                        "DSA DCP top-k merge: local top-k blocks launch longest row first, from a "
                        "row map built once per step (SGLANG_DSA_DCP_TOPK_PUSH_LPT)"
                    )
            # fused (default off): one value-exact kernel for the local select and the merge that exchanges per-row
            # histograms, not candidates (dcp_topk_fused.cuh; BF16, DCP4 top-2048). Every call takes it, so the buffer
            # never mixes its words with the pair's. _THREADS 512 or 256; _GRID caps the blocks (tests only).
            # 2: the same exchange as a streaming select and a merge holding every row at once (dcp_topk_split.cuh).
            # 3: 2 with select3 (separate count and stage floors, two vectors a thread a step).
            # 4: 3 with select4 (four vectors a thread a step, a branch-light hit loop, the floor sample loaded first).
            _fused = os.environ.get("SGLANG_K31_DCP_TOPK_FUSED", "0")
            if _fused in ("1", "2", "3", "4") and world == 4 and topk == 2048:
                self.fused_version = int(_fused)
                self.fused_queue = torch.zeros(min(self.fused_version, 2), dtype=torch.int32, device=group.device)
                self.fused_threads = int(os.environ.get("SGLANG_K31_DCP_TOPK_FUSED_THREADS", "512"))
                self.fused_grid = int(os.environ.get("SGLANG_K31_DCP_TOPK_FUSED_GRID", "0"))
                if self.fused_threads not in (256, 512):
                    raise ValueError(f"SGLANG_K31_DCP_TOPK_FUSED_THREADS must be 256 or 512, got {self.fused_threads}")
                print_info_once(
                    f"DSA DCP4 top-k: split select + merge kernels (SGLANG_K31_DCP_TOPK_FUSED={self.fused_version})"
                    if self.fused_version >= 2
                    else f"DSA DCP4 top-k: fused histogram-exchange kernel, {self.fused_threads} threads (SGLANG_K31_DCP_TOPK_FUSED=1)"
                )
                if os.environ.get("SGLANG_K31_DCP_TOPK_FUSED_TRACE", "0") == "1":
                    self.fused_trace = torch.zeros(max_rows, 8 * self.fused_version, dtype=torch.int64, device=group.device)
            # C16 (default off; wattn WATTNR218.8): one-kernel exact DCP4 top-k (k31_c16.py) for the calls that fit; others keep the pair
            if os.environ.get("SGLANG_K31_DCP_C16", "0") == "1":
                from sglang.srt.layers.attention.dsa import k31_c16

                self.c16 = k31_c16.C16.create(group, topk)
            return
        self.union_scratch = torch.empty(
            (max_rows, world * topk), dtype=torch.int64, device=group.device
        )

    def usable(self, rows: int) -> bool:
        return self.buffer is not None and rows <= self.max_rows

    def lpt_map_for(self, local_lens: torch.Tensor) -> Optional[torch.Tensor]:
        """The row map this call launches by (None: plain order). With
        SGLANG_DSA_DCP_TOPK_LPT_CHECK (tests; syncs) it must be the LPT order of these lengths."""
        rows = local_lens.shape[0]
        if self.lpt_row_map is None or rows > 1024:
            return None
        if envs.SGLANG_DSA_DCP_TOPK_LPT_CHECK.get() and not torch.cuda.is_current_stream_capturing():
            want = torch.sort(-local_lens.long(), stable=True).indices.to(torch.int32)
            got = self.lpt_row_map[: 1 + rows]
            if int(got[0]) != rows or not torch.equal(got[1:], want):
                raise RuntimeError(
                    f"DSA DCP top-k LPT: the row map (built for {int(got[0])} rows) is not this "
                    f"call's longest-first order of {rows} rows"
                )
        return self.lpt_row_map

    def prepare_step(self, local_lens: torch.Tensor, layer_id: int) -> None:
        """LPT (SGLANG_DSA_DCP_TOPK_PUSH_LPT): at the first DSA layer of each step, before its
        indexer logits, the row map every layer's local top-k of the step launches by (the
        lengths are the step's, the same in every layer). Captured in the decode graph, so a
        replay maps the replay's lengths."""
        rows = local_lens.shape[0]
        if self.lpt_row_map is None or not 1 <= rows <= min(1024, self.max_rows):
            return
        # the lowest DSA layer id seen is every forward's first; a forward that skipped it
        # would launch on the previous forward's map: right rows (a permutation of them,
        # since the map carries its row count) or the plain order, never a wrong result
        if self._lpt_layer is None or layer_id < self._lpt_layer:
            self._lpt_layer = layer_id
        if layer_id == self._lpt_layer:
            if _DSAMETA is not None and _DSAMETA.take_lpt(local_lens, layer_id, self.lpt_row_map):  # wcore DSAMETA (default off)
                return
            topk_lpt_row_map(local_lens, self.lpt_row_map)

    def __call__(
        self,
        candidates: torch.Tensor,
        global_lens: torch.Tensor,
        page_table: torch.Tensor,
        out: torch.Tensor,
        span: int,
    ) -> None:
        dcp_topk_merge(
            candidates,
            global_lens,
            page_table,
            buffer=self.buffer,
            multicast_ptr=self.multicast_ptr,
            peer_ptrs=self.peer_ptrs,
            counters=self.counters,
            union_scratch=self.union_scratch,
            out_slots=out,
            out_fallback=self.fallback[: out.shape[0]],
            rank=self.rank,
            span=span,
            cand_k=self.cand_k,
            split=self.split,
            stats=self.stats,
        )

    def owner_call(self, rows: int) -> bool:
        """Owner mode for a call of ``rows`` rows: the plain launch on every rank, and per rank fewer rows waiting for t*
        than resident merge blocks unless the owner queue takes rows in order. Group-agreed limits, so all ranks decide alike."""
        return (
            self.owner_merge
            and self.owner_cluster_rows < rows
            and (self.owner_queue is not None or rows - rows // self.world < self.owner_slots)
        )

    def merge_pushed(
        self,
        logits: torch.Tensor,
        local_lens: torch.Tensor,
        global_lens: torch.Tensor,
        page_table: torch.Tensor,
        out: torch.Tensor,
        span: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Push mode: this rank's top-``cand_k`` candidates straight
        into every rank's buffer, then the merge. Fills ``out`` (as ``__call__``)
        and returns the same keys localized, as ``dcp_localize_compact(out)``."""
        rows = out.shape[0]
        if self.fused_queue is not None:
            local = torch.empty_like(out)
            lengths = torch.empty(rows, dtype=torch.int32, device=out.device)
            kw = dict(
                buffer=self.buffer,
                multicast_ptr=self.multicast_ptr,
                counters=self.counters,
                out_slots=out,
                out_local=local,
                out_lengths=lengths,
                out_fallback=self.fallback[:rows],
                queue=self.fused_queue,
                rank=self.rank,
                span=span,
                slot=dcp_topk_merge_row_slot(self.world, out.shape[1], self.cand_k, push=True),
                num_ranks=self.world,
                stats=self.stats,
                grid=self.fused_grid,
                trace=self.fused_trace,
            )
            if self.fused_version >= 2:
                dcp_topk_split(
                    logits, local_lens, global_lens, page_table, row_map=self.lpt_map_for(local_lens), version=self.fused_version, **kw
                )
            else:
                dcp_topk_fused(logits, local_lens, global_lens, page_table, threads=self.fused_threads, **kw)
            return local, lengths
        if self.c16 is not None:  # K31 C16 (SGLANG_K31_DCP_C16): one kernel, one cross-GPU hop; None = this call keeps the pair
            res = self.c16.try_select(logits, local_lens, page_table, out, span, global_lens=global_lens)  # v0.10 (C16x2)
            if res is not None:
                self.c16_calls += 1
                if self.c16_calls in (1, 10, 100, 1000) or self.c16_calls % 10000 == 0:  # per-call proof (K-3)
                    print_info_once(
                        f"K31 DCP C16 x{self.c16_calls} (rows {rows}, width {int(logits.shape[1])}, "
                        f"capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
                    )
                return res
        cluster_size = candidates_cluster_size(rows)
        owner = self.owner_call(rows)
        if owner and self.owner_all_rows:
            cluster_size = 0  # owner mode needs the plain launch
        if self.owner_merge and not owner and not self._owner_fallback_logged:
            self._owner_fallback_logged = True
            print_info_once(
                f"DSA DCP4 push merge: a call of {rows} rows takes the multicast push "
                f"({'cluster launch' if rows <= self.owner_cluster_rows else f'over {self.owner_slots} rows wait for t*'}); "
                "logged once"
            )
        half = self.half_block and cluster_size == 0 and self.push_sms < rows <= 2 * self.push_sms
        rr = self.select_rr > 0 and cluster_size == 0 and (self.select_rr == 2 or not half)
        half = half and not rr
        fine = cluster_size == 0 and bool(self.select_fine & (2 if half else 1))
        self.half_block_calls += int(half)
        w8 = self.merge_w8 and rows <= self.push_sms  # mw8: one wave of 1024-thread merge CTAs
        self.merge_w8_calls += int(w8)
        self.select_rr_calls += int(rr)
        self.select_fine_calls += int(fine)
        fc = self.fine_clip if fine else 0  # S4a
        self.fine_clip_calls += int(fc > 0)
        if fc and (self.fine_clip_calls in (1, 10, 100, 1000) or self.fine_clip_calls % 10000 == 0):  # S4a v1.2: per-call proof (K-3)
            print_info_once(
                f"K31 DCP FINE_CLIP x{self.fine_clip_calls} (clipped calls {self.fine_clip_calls}, fine calls {self.select_fine_calls}, "
                f"rows {rows}, half {int(half)}, capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
            )
        cm4 = 1 if half and self.select_mask512 else 0  # S2'
        self.select_mask512_calls += cm4
        if cm4 and (self.select_mask512_calls in (1, 10, 100, 1000) or self.select_mask512_calls % 10000 == 0):  # S2' v1.3: per-call proof
            print_info_once(
                f"K31 DCP MASK512 x{self.select_mask512_calls} (masked calls {self.select_mask512_calls}, half calls {self.half_block_calls}, "
                f"rows {rows}, capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
            )
        nsf = self.push_nsf if fine else 0  # NSF: linear-bin select calls only
        self.push_nsf_calls += nsf
        self.push_q4_calls += self.push_q4
        if nsf and (self.push_nsf_calls in (1, 10, 100, 1000) or self.push_nsf_calls % 10000 == 0):  # NSF v0.2: per-call proof
            print_info_once(
                f"K31 DCP NSF x{self.push_nsf_calls} (rows {rows}, half {int(half)}, fine {int(fine)}, q4 {self.push_q4}, "
                f"capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
            )
        if self.push_q4 and (self.push_q4_calls in (1, 10, 100, 1000) or self.push_q4_calls % 10000 == 0):  # Q4 v0.2: per-call proof
            print_info_once(
                f"K31 DCP Q4 x{self.push_q4_calls} (rows {rows}, half {int(half)}, nsf {nsf}, "
                f"capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
            )
        if COLDW[0]:  # K31 COLDW: this call's instantiation, for the dry launch of later calls with the same row count
            if self._cw_kw is None:
                self._cw_kw = {}
            self._cw_kw[rows] = dict(
                slot=dcp_topk_merge_row_slot(self.world, out.shape[1], self.cand_k, push=True),
                cluster_size=cluster_size, owner=bool(owner), sampled=bool(self.sampled), sampled_min_len=self.sampled_min_len,
                late_trigger=self.sampled_late_trigger, half_block=half, select_rr=rr, select_fine=fine, fine_clip=fc,
                tie_skip=1 if self.sel_squeeze & 2 and logits.dtype == torch.bfloat16 else 0, collect_mask4=cm4,
                nsf=nsf, sample_q4=self.push_q4,
                dtype=logits.dtype, stride=int(logits.stride(0)), device=logits.device,
            )
        topk_transform_candidates_dcp_push(
            logits,
            local_lens,
            push_mc=self.multicast_ptr,
            counters=self.counters,
            world=self.world,
            rank=self.rank,
            cand_k=self.cand_k,
            slot=dcp_topk_merge_row_slot(self.world, out.shape[1], self.cand_k, push=True),
            cluster_size=cluster_size,
            cluster_floor=_CANDIDATE_CLUSTER_FLOOR,
            sampled=self.sampled,
            sampled_min_len=self.sampled_min_len,
            fallback_rows=self.sampled_fallbacks,
            lpt_row_map=self.lpt_map_for(local_lens),
            owner_peers=self.peer_ptrs if owner else None,
            late_trigger=self.sampled_late_trigger,
            half_block=half,
            select_rr=rr,
            select_fine=fine,
            fine_clip=fc,
            tie_skip=1 if self.sel_squeeze & 2 and logits.dtype == torch.bfloat16 else 0,
            collect_mask4=cm4,
            nsf=nsf,
            sample_q4=self.push_q4,
        )
        local = torch.empty_like(out)
        lengths = torch.empty(rows, dtype=torch.int32, device=out.device)
        dcp_topk_merge_pushed(
            logits,
            local_lens,
            global_lens,
            page_table,
            buffer=self.buffer,
            peer_ptrs=self.peer_ptrs,
            counters=self.counters,
            out_slots=out,
            out_local=local,
            out_lengths=lengths,
            out_fallback=self.fallback[:rows],
            rank=self.rank,
            span=span,
            cand_k=self.cand_k,
            stats=self.stats,
            warps_per_rank=8 if w8 else self.merge_warps,
            owner_mc=self.multicast_ptr if owner else None,
            owner_v2=self.owner_v2,
            owner_v4=self.owner_v4,
            sel_squeeze=((11 if self.sel_squeeze & 16 else 3) if self.sel_squeeze & 4 else 1) if self.sel_squeeze & 1 else 0,
            owner_queue=self.owner_queue if owner else None,
            owner_queue_grid=self.owner_queue_grid,
        )
        return local, lengths

    def coldw_fork(self, rows: int) -> bool:
        """K31 COLDW: one launch of the push kernel on the static private row, on the private side stream forked from the current
        stream (see apply_coldw_v01.py); False = declined (no launch)."""
        kw = (self._cw_kw or {}).get(rows)
        if kw is None or not kw["owner"] or not kw["sampled"] or COLDW_DRYH <= kw["sampled_min_len"]:
            COLDW_STATS["declines"] += 1
            return False
        if self._cw is None:
            if torch.cuda.is_current_stream_capturing():
                COLDW_STATS["declines"] += 1
                return False
            dev = kw["device"]
            width = max(kw["stride"], -(-COLDW_DRYH // 512) * 512)
            g = torch.Generator(device=dev)
            g.manual_seed(20261203)
            buf = torch.zeros(2 * kw["slot"] + self.world * self.cand_k + 64, dtype=torch.int64, device=dev)
            self._cw = dict(
                scores=torch.randn((1, width), generator=g, dtype=torch.float32, device=dev).to(kw["dtype"]),
                lens=torch.full((1,), COLDW_DRYH, dtype=torch.int32, device=dev),
                buf=buf, counters=torch.zeros(1, dtype=torch.int64, device=dev),
                fallback=torch.zeros(1, dtype=torch.int32, device=dev),
                rowmap=torch.tensor([1, 0], dtype=torch.int32, device=dev),
                peers=torch.full((self.world,), buf.data_ptr(), dtype=torch.int64, device=dev),
                stream=torch.cuda.Stream(device=dev),
            )
        cw = self._cw
        if kw["dtype"] != cw["scores"].dtype:
            COLDW_STATS["declines"] += 1
            return False
        if self._cw_pending:
            self.coldw_join()
        cw["stream"].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cw["stream"]):
            topk_transform_candidates_dcp_push(
                cw["scores"],
                cw["lens"],
                push_mc=cw["buf"].data_ptr(),
                counters=cw["counters"],
                world=self.world,
                rank=self.rank,
                cand_k=self.cand_k,
                slot=kw["slot"],
                cluster_size=kw["cluster_size"],
                cluster_floor=_CANDIDATE_CLUSTER_FLOOR,
                sampled=True,
                sampled_min_len=kw["sampled_min_len"],
                fallback_rows=cw["fallback"],
                lpt_row_map=cw["rowmap"],
                owner_peers=cw["peers"],
                late_trigger=kw["late_trigger"],
                half_block=kw["half_block"],
                select_rr=kw["select_rr"],
                select_fine=kw["select_fine"],
                fine_clip=kw["fine_clip"],
                tie_skip=kw["tie_skip"],
                collect_mask4=kw["collect_mask4"],
                nsf=kw.get("nsf", 0),
                sample_q4=kw.get("sample_q4", 0),
            )
        self._cw_pending = True
        COLDW_STATS["forks"] += 1
        n = COLDW_STATS["forks"]
        if n in (1, 10, 100, 1000) or n % 10000 == 0:
            print_info_once(
                f"K31 COLDW fork x{n} (rows {rows}, dry keys {COLDW_DRYH}, half {int(kw['half_block'])}, fine {int(kw['select_fine'])}, "
                f"declines {COLDW_STATS['declines']}, capture {int(torch.cuda.is_current_stream_capturing())}, dcp {self.rank}/{self.world})"
            )
        return True

    def coldw_join(self) -> None:
        """K31 COLDW: the current stream waits for the dry launch (called right after merge_pushed)."""
        if self._cw_pending:
            torch.cuda.current_stream().wait_stream(self._cw["stream"])
            self._cw_pending = False
            COLDW_STATS["joins"] += 1

    def log_line(self, decode_step: int) -> Optional[str]:
        """Fallback counts since the previous line, every
        SGLANG_DSA_DCP_TOPK_MERGE_LOG_INTERVAL decode steps (0: never)."""
        interval = envs.SGLANG_DSA_DCP_TOPK_MERGE_LOG_INTERVAL.get()
        if self.stats is None or interval <= 0 or decode_step // interval == self._report_index:
            return None
        self._report_index = decode_step // interval
        line = None
        if self._stats_copied is not None and self._stats_copied.query():
            now = self._stats_host.tolist()
            fallback, published, selected, rows = (
                a - b for a, b in zip(now, self._stats_reported)
            )
            self._stats_reported = now
            line = (
                f"DSA DCP top-k merge (DCP{self.world}, {self.cand_k} candidates): "
                f"certificate failed on {fallback} of {rows} merged rows "
                f"({100 * fallback / max(rows, 1):.4f}%); this rank published "
                f"{published} of them, {selected} needing a top-k select"
            )
            if self._fallbacks_host is not None:
                redone = int(self._fallbacks_host[0]) - self._fallbacks_reported
                self._fallbacks_reported += redone
                line += f"; its sampled local top-k redid {redone} rows exactly"
            if self.c16 is not None and getattr(self.c16, "rare", None) is not None:  # K31 C16 RARE (wattn WATTNR301.20, mk_rareds.py)
                line += self.c16.rare_text()
        self._stats_host.copy_(self.stats, non_blocking=True)
        if self._fallbacks_host is not None:
            self._fallbacks_host.copy_(self.sampled_fallbacks, non_blocking=True)
        if self.c16 is not None and getattr(self.c16, "rare", None) is not None:  # K31 C16 RARE: copied beside the stats, before the same event
            self.c16.rare_copy_async()
        self._stats_copied = torch.cuda.Event()
        self._stats_copied.record()
        return line


_TOPK_MERGE: Optional[DcpTopKMerge] = None
# K31 COLDW (wattn, apply_coldw_v01.py): word SGLANG_K31_COLDW (default 0); a list so rigs can toggle it at run time
COLDW = [os.environ.get("SGLANG_K31_COLDW", "0") == "1"]
COLDW_DRYH = int(os.environ.get("SGLANG_K31_COLDW_DRYH", "16448") or "16448")
COLDW_STATS = {"forks": 0, "joins": 0, "declines": 0}
# v02: the fork site (SGLANG_K31_COLDW_SITE, default 1): 1 = right after the wq_b GEMM, 2 = right before the varlen index logits launch
COLDW_SITE = [int(os.environ.get("SGLANG_K31_COLDW_SITE", "1") or "1")]


def dcp_coldw_fork(rows: int, site: int = 1) -> bool:
    """K31 COLDW: the dry push launch on the side stream at fork site ``site`` (False: word off, another site, or declined)."""
    if not COLDW[0] or COLDW_SITE[0] != site or _TOPK_MERGE is None or not _TOPK_MERGE.push:
        return False
    return _TOPK_MERGE.coldw_fork(int(rows))


def topk_merge_log_line(decode_step: int) -> Optional[str]:
    return None if _TOPK_MERGE is None else _TOPK_MERGE.log_line(decode_step)

# (slots, localized rows, counts) of the last pushed merge: dcp_localize_compact
# returns the last two for that very slots tensor instead of recomputing them
_PUSHED_LOCALIZED: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None


def init_dcp_topk_merge(max_rows: int, topk: int) -> None:
    """Collective over the DCP group; call on every rank before CUDA graph
    capture."""
    global _TOPK_MERGE
    if _TOPK_MERGE is not None:  # one buffer per process
        return
    parallel = get_parallel()
    group = parallel.dcp_group
    # the kernel's rank must be the one the local candidates encode positions with
    assert (group.world_size, group.rank_in_group) == (
        parallel.attn_dcp_size,
        parallel.attn_dcp_rank,
    )
    _TOPK_MERGE = DcpTopKMerge(
        group, max_rows, topk, push=envs.SGLANG_DSA_DCP_TOPK_PUSH.get()
    )


def _zeros_i32(n: int, device: torch.device) -> torch.Tensor:
    """A read-only int32 zero vector of length n from a shared buffer (grown
    outside CUDA graph capture only, so captured graphs never see it move)."""
    buf = _ZEROS.get(device)
    if buf is None or buf.numel() < n:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(n, dtype=torch.int32, device=device)
        buf = _ZEROS[device] = torch.zeros(
            max(n, 4096), dtype=torch.int32, device=device
        )
    return buf[:n]


@triton.jit
def _fill_visible_kernel(dense, dense_stride, lens, BLOCK: tl.constexpr):
    # -inf over [0, lens[row]), the only columns the top-k reads; a fixed
    # number of programs per row strides over it
    row = tl.program_id(0)
    n = tl.load(lens + row)
    base = dense + row.to(tl.int64) * dense_stride
    for start in range(tl.program_id(1) * BLOCK, n, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(base + offs, float("-inf"), mask=offs < n)


@triton.jit
def _scatter_candidates_kernel(
    gathered,
    num_rows,
    global_lens,
    dense,
    dense_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT_PREFIX: tl.constexpr = False,
):
    # one program per (rank, row) block of candidates
    src_row = tl.program_id(0)
    row = src_row % num_rows
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Prefix-only gathers leave the padding undefined, including on graph
    # replays with shorter lengths. Never read it or scatter stale positions.
    n = (tl.load(global_lens + row) + WORLD - 1 - src_row // num_rows) // WORLD
    mask = offs < tl.minimum(n, TOPK)
    base = gathered + src_row.to(tl.int64) * TOPK * 2
    if COMPACT_PREFIX and n <= TOPK:
        score = tl.load(base + offs, mask=mask, other=0).to(tl.float32, bitcast=True)
        pos = offs * WORLD + src_row // num_rows
    else:
        score = tl.load(base + offs * 2, mask=mask, other=0).to(
            tl.float32, bitcast=True
        )
        pos = tl.load(base + offs * 2 + 1, mask=mask, other=-1)
    tl.store(
        dense + row.to(tl.int64) * dense_stride + pos,
        score,
        mask=mask & (pos >= 0),
    )


@triton.jit
def _localize_compact_kernel(
    slots,
    slots_stride,
    out,
    out_stride,
    lengths,
    dcp_size,
    dcp_rank,
    TOPK: tl.constexpr,
):
    # owned slots (slot % N == rank) -> local rows slot // N at the front, in
    # order, -1 after them; lengths[row] = number of owned slots
    row = tl.program_id(0)
    offs = tl.arange(0, TOPK)
    x = tl.load(slots + row.to(tl.int64) * slots_stride + offs)
    own = (x >= 0) & (x % dcp_size == dcp_rank)
    own_i = own.to(tl.int32)
    n = tl.sum(own_i, axis=0)
    dst = tl.where(
        own, tl.cumsum(own_i, axis=0) - 1, n + tl.cumsum(1 - own_i, axis=0) - 1
    )
    tl.store(
        out + row.to(tl.int64) * out_stride + dst, tl.where(own, x // dcp_size, -1)
    )
    tl.store(lengths + row, n)


def dcp_localize_compact(slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Global top-k slots [rows, topk] -> (this rank's rows compacted to the
    front, -1 after; [rows] counts) for FlashMLA's ``topk_length``."""
    if _PUSHED_LOCALIZED is not None and _PUSHED_LOCALIZED[0] is slots:
        return _PUSHED_LOCALIZED[1], _PUSHED_LOCALIZED[2]
    parallel = get_parallel()
    rows, topk = slots.shape
    out = torch.empty_like(slots)
    lengths = torch.empty(rows, dtype=torch.int32, device=slots.device)
    if rows:
        _localize_compact_kernel[(rows,)](
            slots,
            slots.stride(0),
            out,
            out.stride(0),
            lengths,
            parallel.attn_dcp_size,
            parallel.attn_dcp_rank,
            TOPK=topk,
        )
    return out, lengths


def _local_candidates(
    logits: torch.Tensor, local_lens: torch.Tensor, topk: int
) -> torch.Tensor:
    # [rows, topk, 2] int32 (fp32 score bits, global position or -1); row i of
    # logits scores its request's local positions 0 .. local_lens[i]-1
    parallel = get_parallel()
    rows = local_lens.shape[0]
    out = torch.empty((rows, topk, 2), dtype=torch.int32, device=local_lens.device)
    if rows == 0:
        return out
    if logits.shape[1] == 0:
        out[..., 1] = -1
        return out
    if _k31ht_select.ENABLED:  # K31HT_DSA_SELECT=gvrm (default off): same value-exact set, not tie-stable
        return _k31ht_select.local_candidates(
            logits, local_lens, out, parallel.attn_dcp_size, parallel.attn_dcp_rank, topk
        )
    # v2 ragged top-k with the candidate epilogue: local positions ascend
    # with global ones, so its tie order matches the merge's
    topk_transform_candidates_v2(
        logits,
        local_lens,
        out_candidates=out,
        world=parallel.attn_dcp_size,
        rank=parallel.attn_dcp_rank,
        stable_ties=True,
        cluster_size=candidates_cluster_size(rows),
        cluster_floor=_CANDIDATE_CLUSTER_FLOOR,
    )
    return out


def dcp_topk_prepare_step(local_lens: torch.Tensor, layer_id: int) -> None:
    """Per-step setup of the pushed DCP top-k merge (today the LPT row map); the indexer calls it
    in every DSA layer before its logits, and the merge acts at the step's first DSA layer."""
    if _TOPK_MERGE is not None and _TOPK_MERGE.push and _TOPK_MERGE.usable(local_lens.shape[0]):
        _TOPK_MERGE.prepare_step(local_lens, layer_id)


def dcp_global_topk(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    topk: int,
    page_size: int,
    plan: torch.Tensor,
    *,
    all_gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Decode / target verify: global top-k over the DCP group as widened KV
    slots, -1 padded.

    Row i is a query row (decode: request i; target verify: request i // n,
    draft step i % n). ``local_lens`` / ``global_lens``: [rows] visible keys
    of this rank / of the whole sequence for that row. ``page_table``: [rows,
    pages] this rank's physical page ids, which are the widened page ids of the
    row's request:
    global position p maps to slot ``page_table[p // span] * span + p % span``
    with span ``page_size * dcp_size``. ``plan``: the v2 top-k plan of
    ``global_lens``. ``all_gather`` replaces the group all-gather (tests run
    every rank in one process). Every rank must call this with the same number
    of rows, also when it has no local keys.

    With ``DcpTopKMerge`` the result holds only this rank's slots, which is all
    ``dcp_localize_compact`` keeps.
    """
    parallel = get_parallel()
    rows = local_lens.shape[0]
    span = page_size * parallel.attn_dcp_size
    global_lens = global_lens.to(torch.int32)
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return out
    if logits.dtype == torch.bfloat16 and not (
        all_gather is None and _TOPK_MERGE is not None and _TOPK_MERGE.usable(rows) and _TOPK_MERGE.push
    ):  # K31_IDXK4_VARLEN (wattn vl1): only the push top-k and its merge read BF16; other forms get the exact FP32 widen
        logits = logits.float()
    if all_gather is None and _TOPK_MERGE is not None and _TOPK_MERGE.usable(rows):
        if _TOPK_MERGE.push:
            global _PUSHED_LOCALIZED
            local, lengths = _TOPK_MERGE.merge_pushed(
                logits, local_lens, global_lens, page_table, out, span
            )
            _TOPK_MERGE.coldw_join()  # K31 COLDW: no-op unless a dry launch is pending
            _PUSHED_LOCALIZED = (out, local, lengths)
            return out
        candidates = _local_candidates(logits, local_lens, topk)
        _TOPK_MERGE(candidates, global_lens, page_table, out, span)
        return out
    workspace = _CANDIDATE_ALL_GATHER if all_gather is None else None
    compact_prefix = (
        workspace is not None
        and workspace.prefix_handle is not None
        and rows <= workspace.max_rows
        and topk == workspace.topk
    )
    if all_gather is None and workspace is not None:
        all_gather = partial(
            workspace, local_lens=local_lens, compact_prefix=compact_prefix
        )
    if all_gather is None:
        all_gather = partial(parallel.dcp_group.all_gather, dim=0)

    # Row i of `dense` holds the candidate scores at their global positions.
    # Its -inf fill depends on the lengths only, so it overlaps the local top-k
    # and the all-gather, which run on a side stream. The fill is captured
    # first so that a CUDA graph continues on this stream after the join.
    width = triton.cdiv(page_table.shape[1] * span, 4) * 4
    dense = (
        workspace.merge_scores(rows, width)
        if workspace is not None
        else torch.empty((rows, width), dtype=torch.float32, device=logits.device)
    )
    stream = torch.cuda.current_stream()
    side = _side_stream(logits.device)
    side.wait_stream(stream)
    _fill_visible_kernel[(rows, 16)](dense, dense.stride(0), global_lens, BLOCK=2048)
    with torch.cuda.stream(side):
        candidates = _local_candidates(logits, local_lens, topk)
        gathered = all_gather(candidates)
    stream.wait_stream(side)
    block = 1024
    _scatter_candidates_kernel[(gathered.shape[0], triton.cdiv(topk, block))](
        gathered,
        rows,
        global_lens,
        dense,
        dense.stride(0),
        WORLD=parallel.attn_dcp_size,
        COMPACT_PREFIX=compact_prefix,
        TOPK=topk,
        BLOCK=block,
    )
    topk_transform_paged_v2(
        dense, global_lens, page_table, out, span, plan, stable_ties=True
    )
    return out


def dcp_all_visible(
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    topk: int,
    page_size: int,
) -> torch.Tensor:
    """Decode / target verify: every visible position as widened KV slots, for
    rows that see at most ``topk`` keys (the indexer's k-only path), -1 padded."""
    span = page_size * get_parallel().attn_dcp_size
    rows = global_lens.shape[0]
    scores = torch.zeros((rows, topk), dtype=torch.float32, device=global_lens.device)
    out = torch.empty((rows, topk), dtype=torch.int32, device=global_lens.device)
    if rows == 0:
        return out
    topk_transform_packed_v2(
        scores,
        global_lens.to(torch.int32),
        page_table,
        out,
        span,
        row_starts=_zeros_i32(rows, global_lens.device),
        stable_ties=True,
    )
    return out


def dcp_gather_request_rows(
    local_rows: torch.Tensor, seq_lens_cpu: torch.Tensor
) -> torch.Tensor:
    """Prefill: every request's cache rows from all ranks, in position order.

    ``local_rows``: [sum of this rank's shares, W] uint8, request by request
    in local position order. Returns [sum(seq_lens), W]: request after
    request, the rows of positions 0..seq_len-1 (the layout of the ragged
    top-k indices).
    """
    return all_gather_kv_cache_for_dcp(local_rows, local_rows[:, :0], seq_lens_cpu)


# Fused prefill gather (SGLANG_DSA_DCP_PREFILL_FUSED_GATHER): one gather kernel
# packs this rank's rows straight from their source into the all-gather send
# buffer, and one writes the request-ordered result from the rank-major receive
# buffer. It replaces dcp_gather_request_rows' cat / per-request pad copies,
# the transpose reorder, the per-request cat, and the caller's pad or split.
@triton.jit
def _gather_rows_kernel(
    src,
    src_pitch,
    idx,
    idx2,
    dst,
    dst_pitch,
    n_rows,
    n_idx,
    WIDTH: tl.constexpr,
    HAS_IDX2: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # dst[row, :WIDTH] = src[idx2[idx[row]] if HAS_IDX2 else idx[row], :WIDTH];
    # rows past n_idx or with a negative index become zeros. Pointers and
    # pitches are in 32-bit words.
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_range = rows < n_rows
    src_rows = tl.load(idx + rows, mask=rows < n_idx, other=-1).to(tl.int64)
    if HAS_IDX2:
        src_rows = tl.load(idx2 + src_rows, mask=src_rows >= 0, other=-1).to(tl.int64)
    valid = src_rows >= 0
    src_base = src + src_rows * src_pitch
    dst_base = dst + rows.to(tl.int64) * dst_pitch
    for col in tl.static_range(0, WIDTH, BLOCK_W):
        cols = col + tl.arange(0, BLOCK_W)
        col_ok = cols < WIDTH
        value = tl.load(
            src_base[:, None] + cols[None, :],
            mask=valid[:, None] & col_ok[None, :],
            other=0,
        )
        tl.store(
            dst_base[:, None] + cols[None, :],
            value,
            mask=in_range[:, None] & col_ok[None, :],
        )


def _gather_rows(
    src: torch.Tensor,
    idx: torch.Tensor,
    dst: torch.Tensor,
    idx2: Optional[torch.Tensor] = None,
) -> None:
    """``dst[i] = src[idx2[idx[i]]]`` (or ``src[idx[i]]``) for 2D int32 views
    whose rows may be strided; rows past ``idx`` or with a negative index
    become zeros."""
    rows, width = dst.shape
    if rows == 0:
        return
    assert src.dtype == dst.dtype == torch.int32 and src.shape[1] == width
    assert src.stride(1) == 1 and dst.stride(1) == 1 and idx.numel() <= rows
    block_w = min(triton.next_power_of_2(width), 64)
    block_r = max(1, 2048 // block_w)
    _gather_rows_kernel[(triton.cdiv(rows, block_r),)](
        src,
        src.stride(0),
        idx,
        idx if idx2 is None else idx2,
        dst,
        dst.stride(0),
        rows,
        idx.numel(),
        WIDTH=width,
        HAS_IDX2=idx2 is not None,
        BLOCK_R=block_r,
        BLOCK_W=block_w,
        num_warps=4,
    )


class DcpRowGatherPlan:
    """Row maps of a fused DCP prefill gather; they depend only on the request
    lengths and the group, so a forward's layers (KV and index-K) share one.

    Global position p of a request lives on rank p % N at local position
    p // N. Rank r sends ceil(len / N) rows per request (its rows, then zero
    padding), so the all-gather output is [N, rows_per_rank] rank-major.
    """

    def __init__(
        self,
        seq_lens: list[int],
        world: int,
        rank: int,
        device: torch.device,
    ):
        padded = [(n + world - 1) // world for n in seq_lens]
        local = [max(0, (n - rank + world - 1) // world) for n in seq_lens]
        p_starts = [0, *accumulate(padded)]
        l_starts = [0, *accumulate(local)]
        s_starts = [0, *accumulate(seq_lens)]
        self.rows_per_rank = p_starts[-1]
        self.num_local = l_starts[-1]
        self.total = s_starts[-1]
        table = torch.tensor(
            [padded, local, p_starts[:-1], l_starts[:-1], s_starts[:-1], seq_lens],
            dtype=torch.int64,
            pin_memory=device.type == "cuda",
        ).to(device, non_blocking=True)
        padded_t, local_t, p_t, l_t, s_t, lens_t = table.unbind(0)
        reqs = torch.arange(len(seq_lens), device=device)

        # send row -> this rank's local row (or -1 for padding)
        req = torch.repeat_interleave(reqs, padded_t, output_size=self.rows_per_rank)
        j = torch.arange(self.rows_per_rank, device=device) - p_t[req]
        self.send_local = torch.where(j < local_t[req], l_t[req] + j, -1).to(
            torch.int32
        )
        # output row -> all-gather row
        req = torch.repeat_interleave(reqs, lens_t, output_size=self.total)
        p = torch.arange(self.total, device=device) - s_t[req]
        self.out_src = (
            (p % world) * self.rows_per_rank + p_t[req] + p // world
        ).to(torch.int32)


_ROW_GATHER_PLANS: "OrderedDict[tuple, DcpRowGatherPlan]" = OrderedDict()


def dcp_row_gather_plan(
    seq_lens_cpu: torch.Tensor, device: torch.device
) -> DcpRowGatherPlan:
    parallel = get_parallel()
    key = (
        tuple(seq_lens_cpu.tolist()),
        parallel.dcp_size,
        parallel.dcp_rank,
        device,
    )
    plan = _ROW_GATHER_PLANS.get(key)
    if plan is None:
        plan = DcpRowGatherPlan(list(key[0]), *key[1:])
        _ROW_GATHER_PLANS[key] = plan
        while len(_ROW_GATHER_PLANS) > 4:
            _ROW_GATHER_PLANS.popitem(last=False)
    return plan


def dcp_fused_gather_supported(*widths_bytes: int) -> bool:
    return (
        envs.SGLANG_DSA_DCP_PREFILL_FUSED_GATHER.get()
        and all(w % 4 == 0 for w in widths_bytes)
        and not torch.cuda.is_current_stream_capturing()
    )


def dcp_fused_gather_rows(
    sources: list[tuple[torch.Tensor, Optional[torch.Tensor]]],
    plan: DcpRowGatherPlan,
    outputs: list[torch.Tensor],
) -> None:
    """Prefill: ``dcp_gather_request_rows`` without its pack / reorder copies.

    ``sources``: (rows, index) pairs, each [*, W_i] byte rows of this rank; the
    send row of local row l is ``rows[index[l]]`` (``rows[l]`` without an
    index). ``outputs``: [>= plan.total, W_i] byte tensors that receive the
    request-ordered rows (zeros past plan.total).
    """
    print_info_once(
        "DSA DCP prefill: fused KV / index-K gather "
        "(SGLANG_DSA_DCP_PREFILL_FUSED_GATHER)"
    )
    parallel = get_parallel()
    device = outputs[0].device
    widths = [out.shape[1] // 4 for out in outputs]
    width = sum(widths)
    send = torch.empty((plan.rows_per_rank, width), dtype=torch.int32, device=device)
    col = 0
    for (rows, index), w in zip(sources, widths):
        _gather_rows(
            rows.view(torch.int32), plan.send_local, send[:, col : col + w], index
        )
        col += w
    recv = torch.empty(
        (parallel.dcp_size * plan.rows_per_rank, width),
        dtype=torch.int32,
        device=device,
    )
    parallel.dcp_group.all_gather_into_tensor(
        recv.view(torch.uint8), send.view(torch.uint8)
    )
    col = 0
    for out, w in zip(outputs, widths):
        _gather_rows(recv[:, col : col + w], plan.out_src, out.view(torch.int32))
        col += w
