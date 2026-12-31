# Copyright 2023-2024 SGLang Team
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
"""A scheduler that manages a tensor parallel GPU worker."""

import dataclasses
import faulthandler
import logging
import math
import os
import signal
import sys
import time
from array import array
from collections import OrderedDict, deque
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Set, Tuple, Union

from sglang.srt.runtime_context import (
    SpawnRanks,
    attention_backends,
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
    publish,
    spawn_world_rank,
)

from sglang.srt.utils.common import suppress_noisy_warnings  # isort: skip

suppress_noisy_warnings()

import psutil  # isort: skip
import setproctitle
import torch
import torch.distributed
from torch.distributed import barrier

if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

try:
    from sglang.kernels.ops.mamba.triton_ops import (
        initialize_mamba_selective_state_update_backend,
    )
except ImportError:
    initialize_mamba_selective_state_update_backend = None
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.configs.model_config import (
    ModelConfig,
    ModelImpl,
    is_deepseek_v4,
    is_minimax_sparse,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.debug_utils.pr_fix_toggle import maybe_revert_pr_fix
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.checksum import KvChecksumComputer
from sglang.srt.disaggregation.common.headroom import admission_tokens, credit_spend
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.kv_events import uses_dynamo_format
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
    maybe_release_metadata_buffer,
    request_inflight_diag,
)
from sglang.srt.disaggregation.utils import (
    FAKE_BOOTSTRAP_HOST,
    DisaggregationMode,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    expand_decode_prompt,
    get_dsa_seed_metadata_dim,
    prepare_abort,
    unified_memory_disagg_move_gate,
)
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.parallel_state import (
    abort_distributed_environment,
)
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.environ import envs
from sglang.srt.managers import pp_bubble_diag
from sglang.srt.managers.pp_bubble_diag import PREFILL_SKIP_FULL_REASON, PrefillSkipLog
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.managers.deferred_output import ResponseCompletion
from sglang.srt.managers.disagg_service import maybe_create_ascend_config_store
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    AttachHiCacheStorageReqInput,
    AttachHiCacheStorageReqOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BeginWeightUpdateReqInput,
    CheckWeightsReqInput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    CloseSessionReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    DecodeHeadroomReq,
    DestroyWeightsUpdateGroupReqInput,
    DetachHiCacheStorageReqInput,
    DetachHiCacheStorageReqOutput,
    DumperControlReqInput,
    DumperControlReqOutput,
    EndWeightUpdateReqInput,
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
    FinishReasonDict,
    FlushCacheReqInput,
    FreezeGCReq,
    GetHiCacheL3LayoutReq,
    GetHiCacheL3LayoutReqOutput,
    GetInternalStateReq,
    GetWeightsByNameReqInput,
    HealthCheckOutput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsSendGroupForRemoteInstanceReqOutput,
    InitWeightsUpdateGroupReqInput,
    ListExternalCorporaReqInput,
    ListExternalCorporaReqOutput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterFromTensorsReqOutput,
    LoadLoRAAdapterReqInput,
    LoadLoRAAdapterReqOutput,
    MMInputsProcessError,
    OpenSessionReqInput,
    PauseGenerationReqInput,
    PdRoleSwitchReqInput,
    PPAdmitPlanReq,
    PPLoadVerdictReq,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    RemoveExternalCorpusReqInput,
    RemoveExternalCorpusReqOutput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    RpcReqOutput,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SendWeightsToRemoteInstanceReqInput,
    SendWeightsToRemoteInstanceReqOutput,
    SetInternalStateReq,
    ShutdownReq,
    SlowDownReqInput,
    SlowDownReqOutput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightVersionReqInput,
    UpdateWeightVersionReqOutput,
    sock_send,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_writer
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.overlap_utils import (
    RelayPayload,
    decide_needs_confidence_relay,
    decide_needs_cpu_seq_lens,
    resolve_forward_inputs,
)
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    MultimodalInputs,
    MultimodalProcessorOutput,
    NextBatchPlan,
    Req,
    ScheduleBatch,
    retract_all,
)
from sglang.srt.managers.schedule_policy import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
    mamba_prefill_chunk_grid,
    note_prefill_fill,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.managers.scheduler_components.dynamic_chunk_sizer import (
    DynamicChunkSizer,
)
from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper
from sglang.srt.managers.scheduler_components.idle_sleeper import (
    IdleSleeper,
    RustServerIdleSleeper,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
    create_scheduler_watchdog,
)
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.srt.managers.scheduler_components.kv_events_publisher import (
    SchedulerKvEventsPublisher,
)
from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer
from sglang.srt.managers.scheduler_components.load_publisher import (
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_components.memory_usage import (
    combine_graph_memory_usage,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    RECORD_STEP_TIME,
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.managers.scheduler_components.recv_skipper import (
    SchedulerRecvSkipper,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import (
    EmbeddingBatchResult,
    GenerationBatchResult,
    allocate_distinct_stream,
    is_health_check_generate_req,
    validate_input_length,
)
from sglang.srt.mem_cache import kv_cache_builder, pmicro_hoststats
from sglang.srt.mem_cache.allocation import paged_extend_num_tokens, reclaim_mamba_slots
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import (
    _req_radix_key,
    checkpoint_kv_cache,
    discard_kv_cache_backup,
    peek_uncached_tokens,
    release_kv_cache,
    retraction_needs_rebootstrap,
)
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    forks_at_extend,
    state_slots_needed,
)
from sglang.srt.mem_cache.prefill_budget import park_chunked_prefill_enabled
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner_utils.pool import prewarm_graph_pool_borrow
from sglang.srt.model_loader.utils import get_resolved_model_impl
from sglang.srt.multiplex.multiplexing_mixin import SchedulerMultiplexMixin
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.observability.req_time_stats import (
    flush_trace_batch,
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_IDLE,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_RUN_BATCH,
    SCHEDULER_STAGE_SANITY_CHECK_CACHE,
    scheduler_stage_method,
)
from sglang.srt.observability.startup_time import build_scheduler_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.rust_server.server import RustServer
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_draft_ring import draft_kv_ring_active
from sglang.srt.speculative.dflash_utils import validate_dflash_request
from sglang.srt.speculative.eagle_utils import (
    get_draft_recurrent_hidden_state_spec_from_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    validate_spec_sampling_mask_request,
)
from sglang.srt.speculative.uno_validation import validate_uno_request
from sglang.srt.state_capturer.indexer_topk import destroy_global_indexer_capturer
from sglang.srt.state_capturer.routed_experts import destroy_global_experts_capturer
from sglang.srt.utils import (
    DynamicGradMode,
    configure_gc_logger,
    configure_logger,
    freeze_gc,
    get_available_gpu_memory,
    get_bool_env_var,
    get_int_env_var,
    is_cuda,
    is_hip,
    is_mps,
    kill_itself_when_parent_died,
    rank_consensus_checker,
    require_mlp_sync,
    set_gpu_proc_affinity,
    set_random_seed,
    suppress_other_loggers,
    triton_load_watch,
)
from sglang.srt.utils.common import (
    BatchCountGCFreezer,
    is_confidential_compute,
    is_npu,
    print_info_once,
)
from sglang.srt.utils.hf_transformers_utils import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
    resolve_image_processor_backend,
)
from sglang.srt.utils.numa_utils import get_numa_node_if_available, numa_bind_to_node
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.weight_versions import (
    compute_weight_version_spans,
    record_weight_version_events,
)
from sglang.utils import TypeBasedDispatcher, get_exception_traceback

if is_mps():
    CudaStreamContext = nullcontext
    from sglang.srt.hardware_backend.mlx.scheduler_mixin import SchedulerMlxOverlapMixin
else:
    from torch.cuda import StreamContext as CudaStreamContext

    class SchedulerMlxOverlapMixin:
        pass


logger = logging.getLogger(__name__)

# Victim L3 (SGLANG_K31_VICTIM_L3=1, default off): decode-node DRAM victim tier; prefetch anchor.
_K31_VICTIM_L3 = os.environ.get("SGLANG_K31_VICTIM_L3", "0") == "1"
# Victim-L3 rev13: L3 holds only what left the host tier, so lookups anchor past host KV too.
_K31_VICTIM_L3_TREE_ANCHOR = (
    _K31_VICTIM_L3 and os.environ.get("SGLANG_K31_VICTIM_L3_REV", "") == "13"
)
# Victim-L3 lookup gate (SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1, rev13, default off): see
# unified_radix_cache.py _K31_L3_LOOKUP_GATE.
_K31_L3_LOOKUP_GATE = (
    _K31_VICTIM_L3_TREE_ANCHOR
    and os.environ.get("SGLANG_K31_VICTIM_L3_LOOKUP_GATE", "0") == "1"
)
# SGLANG_K31_VICTIM_L3_STATE_REQUERY=1 (rev13, default off): re-query a resident node's KDA
# state from L3 (the rev13 A-165 node-start lookup) when the lookup past the node finds
# nothing. The arrival lookup gate declines that lookup without a miss, so the armed
# node-start query never ran (unified_radix_cache.py k31_l3_a165_requery_on_absent); it is now
# issued at once, and every node-start lookup is held under best_effort until its query
# drains, as a gate-issued one.
_K31_L3_STATE_REQUERY = (
    _K31_VICTIM_L3_TREE_ANCHOR
    and os.environ.get("SGLANG_K31_VICTIM_L3_STATE_REQUERY", "0") == "1"
)
_K31_L3_STATE_REQUERY_LOG_S = 60.0
# SGLANG_SPF_RESERVE_SKIP_PREFETCHING=1 (default off): the shortest-prefill-first chunk
# limit reserves budget only for waiters that the last admission pass did not skip on a
# pending storage prefetch (check_prefetch_progress False). A skipped waiter cannot use
# its reservation, so without this the continuing chunk is cut for nothing.
_SPF_RESERVE_SKIP_PREFETCHING = (
    os.environ.get("SGLANG_SPF_RESERVE_SKIP_PREFETCHING", "0") == "1"
)
# SGLANG_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS=1 (default off): a queued request whose
# device/host prefix match shrank before admission re-issues its storage lookup once,
# even past --hicache-storage-prefetch-retry-max-attempts (0 included). Only this path
# gets the extra attempt; paced miss polls and immediate re-issues keep the cap.
_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS = (
    os.environ.get("SGLANG_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS", "0") == "1"
)
_HIT_LOSS_REISSUE_LOG_EVERY = 50


class _HitLossReissueStats:
    """Counters for SGLANG_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS; rank-local."""

    # Re-issued requests not yet back at admission (aborted ones age out).
    _PENDING_CAP = 4096

    def __init__(self):
        self.reissued = 0
        self.issued = 0  # re-issues that created a storage operation
        self.landed = 0
        self.with_storage_hit = 0
        self.storage_tokens = 0
        self.recovered_tokens = 0
        # The re-issued lookup's query hold (the victim-L3 gate's admission wait).
        self.query_held = 0  # held at least one admission poll
        self.query_hits = 0  # held, then drained with an L3 hit (staging set)
        self.query_waits = 0  # admission polls spent holding
        self.query_cut = 0  # cut at the poll bound (a deadline, the request recomputes)
        self._pending: "OrderedDict[str, list]" = OrderedDict()

    def note_reissue(
        self, rid: str, current_match_len: int, prior_hit=(0, None)
    ) -> None:
        # prior_hit: the request's (storage_hit_length, storage_hit_start) at re-issue,
        # left by its arrival load; only a change after it counts as this lookup's load.
        self.reissued += 1
        self._pending[rid] = [current_match_len, None, tuple(prior_hit)]
        self._pending.move_to_end(rid)
        while len(self._pending) > self._PENDING_CAP:
            self._pending.popitem(last=False)

    def note_operation(self, rid: str, operation) -> None:
        if rid in self._pending:
            self._pending[rid][1] = operation
            self.issued += 1

    def note_result(
        self,
        rid: str,
        match_len: int,
        storage_hit_len: int,
        storage_hit_start=None,
    ) -> int:
        """Returns the tokens this re-issue's own load brought (0 if none or not pending)."""
        pending = self._pending.pop(rid, None)
        if pending is None:
            return 0
        shrunk_to, operation, prior_hit = pending
        if (storage_hit_len, storage_hit_start) == prior_hit:
            storage_hit_len = 0  # still the arrival load's value, not a new load
        self.landed += 1
        waits = getattr(operation, "k31_gate_query_waits", 0)
        if waits:
            self.query_held += 1
            self.query_waits += waits
            if operation.host_indices is not None:
                self.query_hits += 1
            elif operation.deadline_expired:
                self.query_cut += 1
        if storage_hit_len > 0:
            self.with_storage_hit += 1
            self.storage_tokens += storage_hit_len
        self.recovered_tokens += max(0, match_len - shrunk_to)
        return storage_hit_len

    def summary(self) -> str:
        return (
            f"{self.reissued} storage lookups re-issued ({self.issued} created an "
            f"operation), {self.landed} back at "
            f"admission, {self.with_storage_hit} with an L3 hit "
            f"({self.storage_tokens} tokens loaded, {self.recovered_tokens} tokens "
            f"of match recovered); query hold: {self.query_held} held, "
            f"{self.query_hits} drained with an L3 hit, {self.query_waits} polls, "
            f"{self.query_cut} at the bound (SGLANG_K31_VICTIM_L3_ADMISSION_WAIT_POLLS)"
        )


def _prewarm_hccl_group(device, group, device_module):
    warmup_tensor = torch.zeros(1, dtype=torch.int32, device=device)
    torch.distributed.all_reduce(warmup_tensor, group=group)
    device_module.synchronize()


# Test retract decode for debugging purposes
TEST_RETRACT = envs.SGLANG_TEST_RETRACT.get()
TEST_RETRACT_INTERVAL = envs.SGLANG_TEST_RETRACT_INTERVAL.get()
TEST_RETRACT_NO_PREFILL_BS = envs.SGLANG_TEST_RETRACT_NO_PREFILL_BS.get()


STEP_MAX_US = 2_000_000
# Pause windows kept for prefill busy accounting.
PAUSE_WINDOWS_MAX = 1024

# Min wall-clock between load publishes on the stalled no-batch path, which
# spins on_idle without sleeping. Bounds the O(queue) get_loads for both the
# DP-balancing writer and the router-facing socket.
LOAD_STALL_REFRESH_S = 0.05


@dataclasses.dataclass(frozen=True)
class _MultimodalInputBroadcast:
    inputs: Optional[MultimodalInputs] = None
    error: Optional[str] = None


class _MultimodalInputProcessingError(RuntimeError):
    pass


def _accumulate_decode_moment(
    totals: list[float],
    batch_size: int,
    step_us: int,
    generated: int,
) -> None:
    if batch_size <= 0 or step_us <= 0:
        return
    b = float(batch_size)
    t = float(step_us)
    g = float(generated)
    totals[0] += 1.0
    totals[1] += b
    totals[2] += t
    totals[3] += b * b
    totals[4] += b * t
    totals[5] += g


_is_npu = is_npu()
_is_hip = is_hip()


# Load-sized PP chunks shrink only after this many sizing steps per stage of
# lower load (see Scheduler._pp_hold_chunk).
_PP_DIP_STEPS_PER_STAGE = 4


class Scheduler(
    SchedulerDisaggregationDecodeMixin,
    SchedulerDisaggregationPrefillMixin,
    SchedulerMultiplexMixin,
    SchedulerPPMixin,
    SchedulerDllmMixin,
    SchedulerMlxOverlapMixin,
):
    """A scheduler that manages a tensor parallel GPU worker."""

    # Logical-to-physical KV capacity ratio; defaults to 1 before pool init.
    kv_shard_widening: int = 1
    # K3.1 P: True from the Triton preload until the first real request.
    _k31_p_armed: bool = False

    # Class-level default so on_idle's stall gate works even if a fork
    # overrides init_load_publisher (which would otherwise not set it).
    _last_stall_publish_ts: float = float("-inf")
    kv_checksum_computer: Optional[KvChecksumComputer] = None
    # Allocate per instance only when a consumer first defers a response.
    _deferred_responses: Optional[Dict[str, Tuple[Req, ResponseCompletion]]] = None
    # Victim-L3 lookup gate: (request, gate) while that request's arrival is queued.
    _k31_l3_gate_now: Optional[tuple] = None
    # SGLANG_SPF_RESERVE_SKIP_PREFETCHING: rids the last admission pass skipped on a
    # pending storage prefetch, and [passes, waiters left out] for the stats line.
    _spf_prefetch_held: Optional[Set[str]] = None
    _spf_reserve_skip_stats: Optional[List[int]] = None
    # SGLANG_LOG_PREFILL_SKIPS: why admission passed over waiting requests (None: off).
    _prefill_skip_log: Optional[PrefillSkipLog] = None

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # NOTE: KEEP THE FOLLOWING CODE STYLE for this function:
        # Keep __init__ as an orchestrator: sequence init_* and maybe_init_* calls
        # with minimal glue. Move substantial component-specific logic into
        # dedicated methods instead of adding inline blocks here.
        self.init_startup_timing_begin()
        self.is_initializing = True
        # init_soft_watchdog starts a daemon thread that reads these on its first tick.
        self.forward_ct: int = 0
        # Prefill tokens processed so far; used as the aging axis for the HRRN scheduling policy. Reqs snapshot this at waiting_queue entry.
        self.processed_tokens_counter: int = 0
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        self.init_soft_watchdog()

        # Parse args
        self.server_args = server_args
        self.nccl_port = port_args.nccl_port
        self.schedule_policy = get_schedule().schedule_policy
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        self.abort_on_priority_when_disabled = (
            get_schedule().abort_on_priority_when_disabled
        )
        self.schedule_low_priority_values_first = (
            get_schedule().schedule_low_priority_values_first
        )
        self.priority_scheduling_preemption_threshold = (
            get_schedule().priority_scheduling_preemption_threshold
        )
        self.enable_lora = get_lora().enable_lora
        self.enable_lora_overlap_loading = get_lora().enable_lora_overlap_loading
        self.max_loras_per_batch = get_lora().max_loras_per_batch
        self.enable_overlap = (
            not get_schedule().disable_overlap_schedule and not use_mlx()
        )
        self.enable_overlap_mlx = (
            not get_schedule().disable_overlap_schedule and use_mlx()
        )
        self.enable_pdmux = get_disagg().enable_pdmux
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        self.stream_interval = get_serving().stream_interval
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.page_size = get_schedule().page_size
        self.enable_hierarchical_cache = get_memory().enable_hierarchical_cache
        self.enable_lmcache = get_memory().enable_lmcache
        self.enable_session_radix_cache = get_memory().enable_session_radix_cache
        self.enable_hicache_storage = get_memory().hicache_storage_backend is not None
        self.enable_unified_cache_external_linker = (
            get_memory().enable_unified_cache_external_linker
        )
        self.enable_decode_hicache = (
            get_disagg().disaggregation_decode_enable_radix_cache
            and self.enable_hierarchical_cache
        )
        self.max_recv_per_poll = envs.SGLANG_SCHEDULER_MAX_RECV_PER_POLL.get()
        self.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        self.enable_hisparse = get_memory().enable_hisparse
        self.attn_dp_enabled = get_parallel().attn_dp_enabled
        self.enable_unified_memory = get_memory().enable_unified_memory

        # Init model configs
        self.init_model_config()

        # Init ZBAL, switch allocator should before any torch alloc action
        self.init_zbal_on_npu()

        bootstrap.init_parallel_runtime(
            server_args=server_args,
            device=get_device().device,
            dist_port=self.nccl_port,
        )
        bootstrap.init_layer_runtime(model_config=self.model_config)

        # Init metrics stats
        self.init_metrics_collector()

        # Init inter-process communication
        self.init_ipc_channels(port_args)
        self.init_idle_sleeper()

        # Init PD-multiplexing context
        if self.enable_pdmux:
            self.init_pdmux()

        # Init tokenizer
        self.init_tokenizer()

        # Init moe config and GEMM config (FP8 GEMM, etc.)
        self.init_moe_gemm_config()

        # Init mamba backend
        self.init_mamba_backend()

        # Must precede init_model_worker: revert targets like _init_pools run during it,
        # so patching them afterwards is a no-op.
        maybe_revert_pr_fix()

        # Launch a model worker and draft model worker if using speculative decoding
        self.init_model_worker()

        if (t := envs.SGLANG_TEST_STUCK_SCHEDULER_INIT.get()) > 0:
            time.sleep(t)

        # Init cache and memory pool
        self.init_kv_event_lora_names()
        result = kv_cache_builder.build_kv_cache(
            server_args=self.server_args,
            model_config=self.model_config,
            tp_worker=self.tp_worker,
            page_size=self.page_size,
            spec_algorithm=self.spec_algorithm,
            enable_metrics=get_observability().enable_metrics,
            enable_kv_cache_events=bool(
                get_observability().kv_events_config
                and get_parallel().pp_rank == 0
                and get_parallel().attn_tp_rank == 0
                and get_parallel().attn_cp_rank == 0
            ),
            dynamo_kv_event_format=uses_dynamo_format(
                get_observability().kv_events_config
            ),
            kv_event_lora_names=self.kv_event_lora_names,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
            hicache_draft_plan=(
                self.draft_worker.hicache_draft_plan
                if self.draft_worker is not None
                else None
            ),
            draft_swa_window=(
                self.draft_worker.draft_swa_window
                if self.draft_worker is not None
                else 0
            ),
        )
        self.is_hybrid_swa = result.is_hybrid_swa
        self.is_hybrid_ssm = result.is_hybrid_ssm
        self.sliding_window_size = result.sliding_window_size
        self.full_tokens_per_layer = result.full_tokens_per_layer
        self.swa_tokens_per_layer = result.swa_tokens_per_layer
        self.req_to_token_pool = result.req_to_token_pool
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        self.kv_shard_widening = page_interleave_shard_size(
            self.token_to_kv_pool_allocator
        )
        self.disable_radix_cache = result.disable_radix_cache
        self.tree_cache = result.tree_cache
        # Told about forward launches and WAR barriers (write-back eviction fences).
        self._hicache_fence_controller = None
        if self.enable_hierarchical_cache:
            cache_controller = self.tree_cache.cache_controller
            if cache_controller is not None:
                if envs.SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE.get():
                    self._hicache_fence_controller = cache_controller
                cache_controller.load_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                cache_controller.write_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                if self.enable_unified_memory:
                    # Keep device rows stable until host transfers are acknowledged.
                    # Queue reads and relocation both run on the scheduler thread.
                    self.token_to_kv_pool_allocator.set_host_transfer_move_gate(
                        lambda c=cache_controller: not c.has_inflight_device_transfers()
                    )
        self.emit_metrics_constants()
        self.maybe_init_hccl_dp_prewarm()

        if (c := self.tp_worker.model_runner.canary_manager) is not None:
            c.attach_radix_cache(self.tree_cache)

        self.init_hisparse_coordinator()

        if (
            get_disagg().disaggregation_mode == "decode"
            and get_disagg().disaggregation_decode_enable_offload_kvcache
        ):
            self.decode_offload_manager = DecodeKVCacheOffloadManager(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tp_group=self.dp_tp_cpu_group,
                tree_cache=self.tree_cache,
            )
        else:
            self.decode_offload_manager = None

        # Init running status
        self.init_running_status()

        # Init chunked prefill
        self.init_chunked_prefill()
        self.maybe_init_dynamic_chunk_sizer()
        self.maybe_init_prefill_skip_log()

        # Init diffusion LLM
        self.init_diffusion_llm()

        self.init_metrics_reporter()
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics

        # The Rust frontend snapshots local KV-event discovery metadata while it
        # builds its typed server info, so the publisher must exist before the
        # frontend starts.
        self.init_kv_events_publisher()

        # Init schedule policy and new token estimation
        self.init_schedule_policy()

        # Init watchdog, memory saver, input blocker and recv skipper
        self.init_watch_dog_memory_saver_input_blocker()

        # Init profiler
        self.init_profiler()

        # Start the embedded Rust frontend (rank 0). Must precede
        # init_disaggregation: on PD prefill the rust api listener also serves
        # the KV bootstrap registry, and the KVManagers built there register to
        # it synchronously. (The listener is bound synchronously inside launch,
        # so the registry is accepting once this returns.) Must also precede
        # the request receiver, which reads self.recv_from_tokenizer to pick
        # its ingress transport.
        self.maybe_init_rust_server()

        # Init prefill-decodedisaggregation
        self.init_disaggregation()

        # Init overlap schedule
        self.init_overlap()

        # Init Ngram Embedding
        self.maybe_init_ngram_embedding()

        # Init prefill kv split size when deterministic inference is enabled with various attention backends
        self.init_deterministic_inference_config()
        self.init_dsa_kpool_truncation_align()
        self.init_mamba_truncation_align()
        self.check_truncation_align_fits_chunk()

        self.init_weight_updater()

        # Init request dispatcher
        self.init_request_dispatcher()

        # Init LoRA drainer for fair scheduling
        self.init_lora_drainer()

        # Init LoRA overlap loader
        self.init_lora_overlap_loader()

        # Init the grammar backend for constrained generation
        self.init_grammar_manager()

        self.maybe_init_scripted_scheduler_hook()

        self.init_request_receiver()

        self.init_dp_attn_adapter()

        self.init_pool_stats_observer()

        self.init_invariant_checker()

        self.init_load_publisher()

        self.init_load_inquirer()

        self.init_output_streamer()

        self.init_batch_result_processor()

        self.init_internal_state()

        self.init_rank_consensus_checker()

        self.is_initializing = False
        self.init_startup_timing_summary()

    def init_startup_timing_begin(self) -> None:
        self.scheduler_startup_begin = time.perf_counter()

    def init_startup_timing_summary(self) -> None:
        self.startup_time = build_scheduler_startup_time(
            target_load_weight=self.tp_worker.weight_load_time,
            draft_load_weight=(
                0.0 if self.draft_worker is None else self.draft_worker.weight_load_time
            ),
            kv_cache_allocation=self.kv_cache_allocation_time,
            scheduler_e2e=time.perf_counter() - self.scheduler_startup_begin,
            target_cuda_graph=self.tp_worker.graph_time_usage,
            draft_cuda_graph=(
                None
                if self.draft_worker is None
                else self.draft_worker.graph_time_usage
            ),
        )
        if self.rust_server is not None:
            self.rust_server.set_startup_time(self.startup_time)

    def maybe_init_hccl_dp_prewarm(self) -> None:
        if not (
            _is_npu
            and is_deepseek_v4(self.tp_worker.model_runner.model_config.hf_config)
        ):
            return

        parallel = get_parallel()
        tp_group = parallel.tp_group
        rank = (
            parallel.dp_rank if parallel.dp_rank is not None else tp_group.rank_in_group
        )
        logger.info("HCCL DP prewarm start: rank=%s", rank)
        _prewarm_hccl_group(
            device=tp_group.device,
            group=tp_group.device_group,
            device_module=tp_group.device_module,
        )
        logger.info("HCCL DP prewarm done: rank=%s", rank)

    def init_zbal_on_npu(self):
        if _is_npu:
            from sglang.srt.hardware_backend.npu.utils import init_zbal

            if get_parallel().pp_size > 1:
                logger.error("only zbal mix mode support pp_size > 1!")
            init_zbal(
                get_parallel().tp_size, get_device().gpu_id, get_parallel().tp_rank
            )  # only switch allocator if is mix mode

    def init_model_config(self):
        self.model_config = ModelConfig.from_server_args(self.server_args)
        if _is_npu:
            # make sure the page size is not larger than block_size and chunked_prefill_size on NPU backend
            # the npu backend request the defined page size to be no larger than block_size and chunked_prefill_size
            from sglang.srt.dllm.config import DllmConfig

            self.dllm_config = (  # For diffusion LLM
                DllmConfig.from_server_args(self.server_args)
                if get_exec().dllm.dllm_algorithm is not None
                else None
            )

    def init_metrics_collector(self) -> None:
        self.metrics_collector_context = SchedulerMetricsCollector.init_new(
            server_args=self.server_args,
            enable_priority_scheduling=self.enable_priority_scheduling,
            enable_lora=self.enable_lora,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
        )
        self.metrics_collector = self.metrics_collector_context.collector

    def init_ipc_channels(self, port_args: PortArgs):
        is_rank_zero = (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )
        self.ipc_channels = SchedulerIpcChannels.create(
            port_args=port_args,
            is_rank_zero=is_rank_zero,
            # The snapshot taken at construction, not a second bag read: this
            # scheduler gates its tokenizer init on the same value, and the two
            # must not be able to disagree.
            skip_tokenizer_init=self.skip_tokenizer_init,
            metrics_enabled=get_observability().enable_metrics
            and (
                get_parallel().attn_tp_rank == 0
                or get_observability().enable_metrics_for_all_schedulers
            ),
            enable_scripted_runtime=envs.SGLANG_TEST_SCRIPTED_RUNTIME.get(),
        )

        self.load_snapshot_writer = None
        self.recv_from_tokenizer = None

        if not is_rank_zero:
            return

        self.recv_from_tokenizer = self.ipc_channels.recv_from_tokenizer
        dp_rank = get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
        try:
            self.load_snapshot_writer = create_load_snapshot_writer(
                port_args,
                get_parallel().num_dp_ranks,
                dp_rank,
                publish_interval=get_observability().load_snapshot_publish_interval,
            )
        except Exception as e:
            logger.warning("load snapshot writer init failed: %s", e)

    def init_idle_sleeper(self) -> None:
        if (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
            and get_device().sleep_on_idle
        ):
            self.idle_sleeper = IdleSleeper(
                sockets=[
                    self.ipc_channels.recv_from_tokenizer,
                    self.ipc_channels.recv_from_rpc,
                ],
                can_empty_cache=lambda: not self._engine_paused,
            )
        else:
            self.idle_sleeper = None

    def publish_load_snapshot(self, force: bool = False):
        """Returns the LoadSnapshot it published, or None when disabled,
        throttled, or failed — so co-located sinks (the router-facing load
        publisher) can reuse it instead of walking the queues again."""
        writer = self.load_snapshot_writer
        if writer is None:
            return None
        if not force:
            writer.publish_counter += 1
            if writer.publish_counter < writer.publish_interval:
                return None
        writer.publish_counter = 0
        try:
            load = self.load_inquirer.get_loads()
            writer.write(load)
            return load
        except Exception as e:
            logger.warning("load snapshot publish failed: %s", e)
            return None

    def init_tokenizer(self):
        server_args = self.server_args
        self.is_generation = self.model_config.is_generation

        if self.skip_tokenizer_init:
            self.tokenizer = self.processor = None
        else:
            if self.model_config.is_multimodal:
                self.processor = get_processor(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    image_processor_backend=resolve_image_processor_backend(get_mm()),
                    tokenizer_backend=get_serving().tokenizer_backend,
                    model_name=get_model().model_path,
                )
                self.tokenizer = get_tokenizer_from_processor(self.processor)
            else:
                self.tokenizer = get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # Load multimodal processor for M-RoPE fallback computation.
        self._mm_processor = None
        if (
            self.model_config.is_multimodal
            and self.processor is not None
            and not get_disagg().language_model_only
        ):
            try:
                import_processors("sglang.srt.multimodal.processors")
                self._mm_processor = get_mm_processor(
                    self.model_config.hf_config,
                    server_args,
                    self.processor,
                    "default",
                    skip_mm_pool=True,
                )
            except Exception:
                logger.warning(
                    "Failed to load multimodal processor in scheduler; "
                    "M-RoPE fallback will not be available."
                )

        if get_serving().reasoning_parser and self.tokenizer:
            reasoning_parser = ReasoningParser(
                model_type=get_serving().reasoning_parser,
                stream_reasoning=False,
                tokenizer=self.tokenizer,
            )
            think_end_ids = reasoning_parser.detector.get_think_end_token_ids(
                self.tokenizer
            )
            if think_end_ids:
                self.model_config.think_end_ids = think_end_ids
                self.model_config.self_opened_think_start_ids = (
                    reasoning_parser.detector.get_self_opened_think_start_token_ids(
                        self.tokenizer
                    )
                )
            else:
                logger.warning(
                    "Reasoning parser think_end_token %r could not be encoded; "
                    "grammar-gated reasoning is disabled.",
                    reasoning_parser.detector.think_end_token,
                )

            selectable_tokens = getattr(
                reasoning_parser.detector,
                "request_selectable_think_end_tokens",
                (),
            )
            if selectable_tokens:
                selectable_sequences = []
                for end_token in selectable_tokens:
                    token_ids = self.tokenizer.encode(
                        end_token, add_special_tokens=False
                    )
                    if not token_ids:
                        raise ValueError(
                            f"Request-selectable reasoning terminator {end_token!r} "
                            "could not be encoded"
                        )
                    selectable_sequences.append(token_ids)
                self.model_config.request_selectable_think_end_id_sequences = [
                    list(sequence)
                    for sequence in dict.fromkeys(
                        tuple(sequence) for sequence in selectable_sequences
                    )
                ]

    def init_mamba_backend(self) -> None:
        if initialize_mamba_selective_state_update_backend is not None:
            initialize_mamba_selective_state_update_backend(self.server_args)

    def init_moe_gemm_config(self):
        # Use the language config already normalized by ModelConfig. Multimodal
        # wrappers expose it under different attributes (for example,
        # ``text_config`` or ``llm_config``).
        config_to_check = self.model_config.hf_text_config

        # Different MoE architectures expose the per-token expert count under
        # different attribute names (e.g. Gemma4 uses ``top_k_experts``,
        # LongCat-2.0 uses ``moe_topk``).
        moe_topk_attrs = (
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
            "moe_top_k",
            "moe_topk",
        )
        if any(hasattr(config_to_check, attr) for attr in moe_topk_attrs):
            initialize_moe_config()

        # Initialize GEMM-related configuration for FP8 and FP4 backends.
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        # This must be called after initialize_moe_config
        self.require_mlp_sync = require_mlp_sync()

    def init_tp_model_worker(self):
        worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
        )

        # FIXME: move tp worker's init logic outside of the scheduler.
        if use_mlx():
            from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker

            self.tp_worker = MlxTpModelWorker(**worker_kwargs)
        else:
            from sglang.srt.managers.tp_worker import TpModelWorker

            self.tp_worker = TpModelWorker(**worker_kwargs)

    def maybe_init_draft_worker(self):
        if self.spec_algorithm.is_none():
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        if (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and get_parallel().pp_size > 1
            and get_parallel().pp_rank != get_parallel().pp_size - 1
        ):
            # PP+spec: the draft model (MTP layer) needs final hidden states and
            # the lm_head, both of which live on the last PP stage only.
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        # Launch a draft worker for speculative decoding. It builds its draft
        # from this process's own config: what differs for the draft — the
        # target's context length, the draft load format, its attention backend
        # — is resolved per runner, not on a config copy.
        draft_worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
            target_worker=self.tp_worker,
        )

        DraftWorkerClass = self.spec_algorithm.create_worker(self.server_args)
        self.draft_worker = DraftWorkerClass(**draft_worker_kwargs)

        if self.spec_algorithm.is_ngram():
            from sglang.srt.speculative.external_corpus_manager import (
                ExternalCorpusManager,
            )

            self.external_corpus_manager = ExternalCorpusManager(
                self.draft_worker,
                self.ipc_channels.send_to_tokenizer.send_output,
            )
        else:
            self.external_corpus_manager = None

    def init_target_memory_pool(self):
        """Allocate target KV cache pools if they have not been allocated yet."""
        if (
            self.tp_worker.model_runner.memory_pool_config is not None
            and self.tp_worker.model_runner.req_to_token_pool is not None
            and self.tp_worker.model_runner.token_to_kv_pool_allocator is not None
        ):
            return
        preloaded_weights_bytes = self.tp_worker.preloaded_weights_bytes
        if self.draft_worker is not None:
            preloaded_weights_bytes += self.draft_worker.preloaded_weights_bytes
        self.tp_worker.model_runner.account_preloaded_weights(preloaded_weights_bytes)
        self.tp_worker.alloc_memory_pool(
            draft_parallel_layout=(
                self.draft_worker.draft_parallel_layout
                if self.draft_worker is not None
                else None
            )
        )

    def init_memory_pools(self):
        """Allocate KV cache pools for target and draft workers."""
        self.init_target_memory_pool()
        # Lands the retraction backend on the disagg bag before the draft
        # worker's HiCache plan reads it.
        kv_cache_builder.resolve_decode_retraction_backup(tp_worker=self.tp_worker)
        if self.draft_worker is not None:
            pool, allocator = self.tp_worker.get_memory_pool()
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=self.tp_worker.model_runner.memory_pool_config,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
            )
            self.draft_worker.init_hicache_draft_plan()

    def init_all_attention_backends(self):
        """Initialize attention backends for all workers."""
        self.tp_worker.init_attention_backends()
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()

    # Not DynamicGradMode: tensors created under inference mode here could not
    # be written in place by the no_grad disagg event loops.
    @torch.no_grad()
    def init_all_cuda_graphs(self):
        """Capture cuda graphs for all workers."""
        self.tp_worker.init_cuda_graphs()
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()

    def init_model_worker(self):
        # Load model weights.
        self.init_tp_model_worker()
        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.start_startup_weight_load()
        self.maybe_init_draft_worker()

        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
        self.kv_cache_allocation_time = time.perf_counter() - tic
        if self.enable_unified_memory:
            # The first compaction move must not happen while serving with a
            # full pool (see MultiEndedAllocator.prewarm_compaction); prewarm it
            # before graph capture and KV sizing account for its memory.
            self.tp_worker.model_runner.token_to_kv_pool_allocator.prewarm_compaction()

        self.init_all_attention_backends()
        self.init_all_cuda_graphs()

        model_runner = self.tp_worker.model_runner
        if model_runner.token_to_kv_pool.post_capture_active:
            kv_cache_builder.prepare_hicache_staging(
                tp_worker=self.tp_worker,
                draft_plan=(
                    self.draft_worker.hicache_draft_plan
                    if self.draft_worker is not None
                    else None
                ),
            )
        device_module = torch.get_device_module(model_runner.device)
        self.schedule_stream = None if use_mlx() else device_module.Stream(priority=0)
        # Match run_batch / _pp_launch_batch so warmup allocations stay reusable.
        forward_stream = (
            model_runner.forward_stream
            if self.enable_overlap or get_parallel().pp_size > 1 or use_mlx()
            else self.schedule_stream
        )
        with device_module.stream(forward_stream):
            prewarm_graph_pool_borrow()
            if self.draft_worker is None:
                model_runner.prewarm_sampling()
            else:
                self.draft_worker.prewarm_sampling()
        if model_runner.token_to_kv_pool.post_capture_active:
            tic = time.perf_counter()
            model_runner.post_capture_resize_kv_pool(
                draft_runners=(
                    self.draft_worker._draft_model_runners()
                    if self.draft_worker is not None
                    else ()
                )
            )
            self.kv_cache_allocation_time += time.perf_counter() - tic

        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.finalize_startup_weight_load()

        # Adaptive/speculative graphs and post-capture KV sizing can consume
        # the headroom seen by the initial DeepGEMM layout budget. Refresh it
        # after these allocations, before elastic EP rejoins healthy ranks
        # that do not participate in this startup collective.
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            refresh_deep_gemm_layout_memory_budget,
        )

        refresh_deep_gemm_layout_memory_budget(model_runner, only_if_initialized=True)

        if (
            get_exec().moe.elastic_ep_backend is not None
            and get_exec().moe.ep_join_mode == "recover"
        ):
            model_runner.post_capture_elastic_ep_recover()

        # Dispatch the model worker
        if self.spec_algorithm.is_none() or self.draft_worker is None:
            # PP+spec: non-last stages have no draft worker; they run the
            # verify-shaped target forward through the plain tp_worker.
            self.model_worker = self.tp_worker
        else:
            self.model_worker = self.draft_worker

        # Get token and memory info from the model worker
        (
            self.max_total_num_tokens,
            self.max_prefill_tokens,
            self.max_running_requests,
            self.max_queued_requests,
            self.max_req_len,
            self.max_req_input_len,
            self.random_seed,
            self.device,
            self.forward_stream,
            _,
            _,
            _,
        ) = self.tp_worker.get_worker_info()
        # DFlash auto-enables the legacy formula; other workloads opt in via
        # --min-free-slots-delay. Built independently of the prefill delayer.
        self.min_free_slots_delayer: Optional[MinFreeSlotsDelayer] = None
        min_free_slots = resolve_min_free_slots(
            get_schedule().min_free_slots_delay,
            self.max_running_requests,
            is_dflash_family=self.spec_algorithm.is_dflash_family(),
        )
        if min_free_slots is not None:
            self.min_free_slots_delayer = MinFreeSlotsDelayer(
                min_free_slots=min_free_slots
            )
        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // get_parallel().pp_size, 1
                ),
            )

        self.tp_group = get_parallel().tp_group
        self.tp_cpu_group = self.tp_group.cpu_group
        self.attn_tp_group = get_parallel().attn_tp_group
        self.attn_tp_cpu_group = self.attn_tp_group.cpu_group
        self.attn_cp_group = get_parallel().attn_cp_group
        self.attn_cp_cpu_group = self.attn_cp_group.cpu_group
        self.pp_group = get_parallel().pp_group
        self.world_group = get_parallel().world_group

        # NOTE: dp_tp_* are request/data-plane coordination groups (not tensor collectives).
        # Entry rank is the local rank 0 in that group. Use the CPU (gloo) group to
        # broadcast VLM Python objects and avoid CUDA stream/device coupling (#11910).
        self.dp_tp_group = get_dp_tp_group()
        self.dp_tp_cpu_group = self.dp_tp_group.cpu_group

        self.pad_input_ids_func = self.tp_worker.get_pad_input_ids_func()
        set_random_seed(self.random_seed)

        # Print debug info
        self.startup_available_gpu_memory_gb = get_available_gpu_memory(
            self.device, get_device().gpu_id, empty_cache=False
        )
        if get_parallel().tp_rank == 0:
            logger.info(
                f"max_total_num_tokens={self.max_total_num_tokens}, "
                f"chunked_prefill_size={get_schedule().chunked_prefill_size}, "
                f"max_prefill_tokens={self.max_prefill_tokens}, "
                f"max_running_requests={self.max_running_requests}, "
                f"context_len={self.model_config.context_len}, "
                f"{'available_cpu_mem' if self.device == 'cpu' else 'available_gpu_mem'}="
                f"{self.startup_available_gpu_memory_gb:.2f} GB"
            )

    def emit_metrics_constants(self) -> None:
        if not get_observability().enable_metrics:
            return

        self.metrics_collector.emit_constants(
            max_total_num_tokens=self.max_total_num_tokens,
            max_total_num_tokens_swa=self.swa_tokens_per_layer,
            weight_memory_usage_gb=self.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_memory_usage_gb=(
                self.token_to_kv_pool_allocator.get_kvcache().mem_usage
            ),
            graph_memory_usage_gb=combine_graph_memory_usage(
                self.tp_worker.graph_memory_usage,
                (
                    None
                    if self.draft_worker is None
                    else self.draft_worker.graph_memory_usage
                ),
            ),
            # TODO: max_running_requests_under_SLO has no setter — dead chain.
            max_running_requests_under_SLO=None,
            page_size=self.page_size,
            num_pages=self.max_total_num_tokens
            // self.token_to_kv_pool_allocator.page_size,
            context_len=self.model_config.context_len,
            startup_available_gpu_memory_gb=self.startup_available_gpu_memory_gb,
        )

    def init_hisparse_coordinator(self) -> None:
        self.hisparse_coordinator: Optional[HiSparseCoordinator] = None
        if not self.enable_hisparse:
            return

        # Coordinator was created inside ModelRunner.initialize() before CUDA graph capture.
        self.hisparse_coordinator = self.tp_worker.model_runner.hisparse_coordinator
        self.hisparse_coordinator.set_decode_producer_stream(self.forward_stream)

    def init_running_status(self):
        self.tp_size = get_parallel().tp_size
        # Set by a runtime PD role switch to break out of the current event loop.
        self._event_loop_should_restart = False
        # Guards against concurrent/re-entrant PD role switches.
        self._pd_role_switch_in_progress = False
        # Set if a role switch tore down the old role but failed to rebuild
        # either the new or the old role; the instance can no longer serve.
        self._pd_role_switch_unhealthy = False
        # Set by the ShutdownReq handler to break the event loop for graceful shutdown.
        self.gracefully_exit = False
        self.waiting_queue: List[Req] = []
        # The running decoding batch for continuous batching
        self.running_batch: ScheduleBatch = ScheduleBatch(reqs=[], batch_is_full=False)
        # The current forward batch
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        # The last forward batch
        self.last_batch: Optional[ScheduleBatch] = None
        self.result_queue: deque[
            tuple[ScheduleBatch, GenerationBatchResult | EmbeddingBatchResult]
        ] = deque()
        self.enable_continuous_input_polling = False
        self.enable_skip_finishing_decode = False
        self.forward_ct = 0
        self.gc_freezer = None
        if envs.SGLANG_SCHED_GC_FREEZE_AFTER.get():
            threshold = envs.SGLANG_SCHED_GC_THRESHOLD.get()
            self.gc_freezer = BatchCountGCFreezer(
                "Scheduler",
                envs.SGLANG_SCHED_GC_FREEZE_AFTER.get(),
                envs.SGLANG_SCHED_GC_FREEZE_EVERY.get(),
                [int(x) for x in threshold.split(",")] if threshold else None,
                log_frozen=envs.SGLANG_PP_BUBBLE_DIAG.get(),
            )
        self.return_health_check_ipcs: Deque[Optional[str]] = deque()
        self.flush_wrapper = SchedulerFlushWrapper(
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            send_output=self.send_control_output,
        )
        self._last_logged_elastic_radix_namespace: Optional[str] = None
        self.session_controller = SessionController(self.tree_cache)
        self.forward_sleep_time = None
        self._engine_paused = False
        self._deferred_input_requests: List = []

    def init_chunked_prefill(self):
        self.chunked_prefill_size = get_schedule().chunked_prefill_size
        self.prefill_decode_interval = get_schedule().prefill_decode_interval or 0
        self._prefill_decode_interval_remaining = 0
        self.prefill_decode_interval_min_bs = (
            get_schedule().prefill_decode_interval_min_bs
        )
        uses_transformers_backend = (
            get_resolved_model_impl(self.model_config) == ModelImpl.TRANSFORMERS
        )
        if (
            self.chunked_prefill_size is not None
            and self.chunked_prefill_size > 0
            and self.model_config.is_multimodal
            and uses_transformers_backend
        ):
            logger.warning(
                "Chunked prefill is disabled for multimodal models with the "
                "Transformers backend to avoid partial multimodal chunk mismatches."
            )
            self.chunked_prefill_size = None
        elif self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        self.chunked_req = None
        self._pending_chunked_abort_req = None
        # Built PD prefill batches undone for lack of KV pages.
        self.prefill_kv_deferrals = 0
        # Admissions undone because the Mamba state pool could not place them.
        self.prefill_mamba_deferrals = 0
        # Fork states of requests that run anyway, skipped for lack of a slot.
        self.fork_skipped_no_slot = 0
        self.is_mixed_chunk = (
            self.chunked_prefill_size is not None and get_schedule().enable_mixed_chunk
        )
        self.pp_min_chunked_prefill_size = None
        if (
            get_schedule().pp_min_chunked_prefill_size is not None
            and get_parallel().pp_size > 1
            and self.chunked_prefill_size is not None
        ):
            self.pp_min_chunked_prefill_size = min(
                get_schedule().pp_min_chunked_prefill_size, self.chunked_prefill_size
            )
        self.pp_chunk_overhead_tokens = (
            get_schedule().pp_chunk_overhead_tokens
            if self.pp_min_chunked_prefill_size is not None
            else None
        )
        # Uncached tokens pending when this step's chunk was sized (load rule).
        self._pp_pending_tokens = 0
        # Load rule: the size held through a dip, and the steps the dip has lasted.
        self._pp_held_chunk = 0
        self._pp_dip_steps = 0

    def maybe_init_dynamic_chunk_sizer(self) -> None:
        """Profile a PP prefill latency model that sizes chunks per stage."""
        self.dynamic_chunk_sizer: Optional[DynamicChunkSizer] = None
        if not (get_schedule().enable_dynamic_chunking and get_parallel().pp_size > 1):
            return
        sizer = DynamicChunkSizer(
            model_runner=self.tp_worker.model_runner,
            model_config=self.model_config,
            tree_cache=self.tree_cache,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            chunked_prefill_size=self.chunked_prefill_size,
            max_prefill_tokens=self.max_prefill_tokens,
            page_size=self.page_size,
            device=self.device,
        )
        if sizer.profile_and_fit():
            self.dynamic_chunk_sizer = sizer

    def maybe_init_prefill_skip_log(self) -> None:
        parallel = get_parallel()
        if not (
            envs.SGLANG_LOG_PREFILL_SKIPS.get()
            and parallel.pp_rank == 0
            and parallel.attn_tp_rank == 0
        ):
            return
        self._prefill_skip_log = PrefillSkipLog(
            pp_rank=parallel.pp_rank,
            budget=self.chunked_prefill_size or self.max_prefill_tokens,
            interval_s=envs.SGLANG_LOG_PREFILL_SKIPS_INTERVAL_S.get(),
            work=SchedulePolicy._shortest_prefill_work,
        )

    def _prefill_skip_begin(self, skips: PrefillSkipLog) -> None:
        queue = self.disagg_prefill_bootstrap_queue
        skips.begin_pass(
            self.waiting_queue,
            self.chunked_req,
            rows_free=self.req_to_token_pool.available_size(),
            inflight=len(self.disagg_prefill_inflight_queue or ()),
            bootstrap=0 if queue is None else len(queue.queue),
            meta_free=(
                None
                if queue is None
                else self.req_to_metadata_buffer_idx_allocator.available_size()
            ),
        )

    def _pp_chunk_size_for_pending(self, chunk: int) -> int:
        """Use the small prefill chunk unless a pending request has at least a
        full chunk of uncached tokens. Small chunks keep a batch with few new
        tokens spread over every pipeline stage, while a long prefill keeps the
        full chunk: every chunk rereads its whole prefix in the indexer.

        Waiting requests are read from their pp_uncached_hint, so a request is
        probed about once while it waits instead of on every step. Only a
        request without a hint, or a hint of a full chunk (its prefix may have
        been cached since), is probed again. The probe is read-only: it never
        splits a node or refreshes LRU. The admission loop refreshes the hints
        and restores the full chunk if a stale hint hid a long request (see
        _pp_restore_full_chunk). Every PP rank sees the same queue and tree, so
        all ranks pick the same size.

        With --pp-chunk-overhead-tokens the size follows the total pending
        uncached tokens instead (see _pp_chunk_size_for_load)."""
        if self.pp_chunk_overhead_tokens is not None:
            return self._pp_chunk_size_for_load(chunk)
        req = self.chunked_req
        if req is not None and req.seqlen - req.prefix_len >= chunk:
            return chunk
        # The policy matched every waiting request this step: read those results.
        matched = self.policy.waiting_queue_prefix_matched(self.waiting_queue)
        for req in self.waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]:
            uncached = req.pp_uncached_hint
            if matched:
                uncached = self._pp_record_uncached(req)
            elif uncached is None or uncached >= chunk:
                # Sizing a chunk must not change cache state.
                uncached = peek_uncached_tokens(req, self.tree_cache)
                if uncached is None:
                    return chunk
                req.pp_uncached_hint = uncached
            if uncached >= chunk:
                return chunk
        return self.pp_min_chunked_prefill_size

    def _pp_chunk_size_for_load(self, full_chunk: int) -> int:
        """Size the chunk from U, the uncached tokens of the chunked request and
        the waiting requests. Chunk C costs about overhead + C, so U takes
        (U / C + pp - 1) * (overhead + C) through the pipeline: a light load
        wants small chunks to fill every stage, a heavy one larger chunks to
        pay the per-chunk overhead (MoE weights reread, launches) less often.
        The pipeline fills and drains at the pace of its largest chunk, so a
        request keeps the size its whole prefill was given: the chunked
        request counts the uncached tokens it was admitted with, not just its
        rest. Hints are read as in the binary rule; the sum stops once it
        reaches the full chunk."""
        cap = self._pp_min_pending_for(full_chunk)
        pending = 0
        req = self.chunked_req
        if req is not None:
            pending = max(req.seqlen - req.prefix_len, req.pp_uncached_hint or 0)
        matched = self.policy.waiting_queue_prefix_matched(self.waiting_queue)
        for req in self.waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]:
            if pending >= cap:
                break
            uncached = req.pp_uncached_hint
            if matched:
                uncached = self._pp_record_uncached(req)
            elif uncached is None or uncached >= self.pp_min_chunked_prefill_size:
                # Sizing a chunk must not change cache state.
                uncached = peek_uncached_tokens(req, self.tree_cache)
                if uncached is None:
                    return full_chunk
                req.pp_uncached_hint = uncached
            pending += uncached
        self._pp_pending_tokens = pending
        return self._pp_hold_chunk(self._pp_load_chunk(pending, full_chunk), full_chunk)

    def _pp_hold_chunk(self, chunk: int, full_chunk: int) -> int:
        """Grow at once, shrink only after the load stayed lower for
        _PP_DIP_STEPS_PER_STAGE * pp_size sizing steps. A steady concurrent
        load dips whenever one prefill ends before the client's next request
        arrives; switching sizes there mixes chunks, and a pipeline runs at
        the pace of its largest chunk while paying the overhead of every
        small one. Steps, unlike time, advance alike on every PP rank."""
        if chunk >= self._pp_held_chunk:
            self._pp_held_chunk, self._pp_dip_steps = chunk, 0
        else:
            self._pp_dip_steps += 1
            if self._pp_dip_steps > _PP_DIP_STEPS_PER_STAGE * get_parallel().pp_size:
                self._pp_held_chunk, self._pp_dip_steps = chunk, 0
        return min(self._pp_held_chunk, full_chunk)

    def _pp_load_chunk(self, pending: int, full_chunk: int) -> int:
        """Double the small chunk while the doubled one gets pending through
        the pipeline faster, i.e. pending * overhead >= 2 * (pp - 1) * C^2."""
        chunk = self.pp_min_chunked_prefill_size
        while chunk * 2 <= full_chunk and pending >= self._pp_min_pending_for(
            chunk * 2
        ):
            chunk *= 2
        return chunk

    def _pp_min_pending_for(self, chunk: int) -> int:
        """Pending uncached tokens from which chunk beats chunk / 2."""
        half = chunk // 2
        stages = get_parallel().pp_size - 1
        return -(-2 * stages * half * half // self.pp_chunk_overhead_tokens)

    @staticmethod
    def _pp_record_uncached(req: Req) -> int:
        """Store the uncached tokens of req's latest prefix match as its hint."""
        req.pp_uncached_hint = max(1, req.seqlen - req.num_matched_prefix_tokens)
        return req.pp_uncached_hint

    def _pp_restore_full_chunk(
        self, req: Req, adder: PrefillAdder, chunk: int, full_chunk: int
    ) -> int:
        """Called after the admission loop matched req. Refresh its hint and,
        if it needs a full chunk that a stale hint shrank away, give the rest
        of this batch the full chunk, as a fresh match would have. Return the
        batch's chunk size. Under the load rule, a hint that undercounted adds
        the difference to the pending load and the chunk is resized from it."""
        hint = req.pp_uncached_hint
        uncached = self._pp_record_uncached(req)
        if self.pp_chunk_overhead_tokens is None:
            target = full_chunk if uncached >= full_chunk else chunk
        else:
            self._pp_pending_tokens += max(0, uncached - (hint or 0))
            target = self._pp_load_chunk(self._pp_pending_tokens, full_chunk)
            if target > chunk:
                self._pp_held_chunk, self._pp_dip_steps = target, 0
        if target > chunk and adder.rem_chunk_tokens is not None:
            adder.rem_chunk_tokens += target - chunk
            return target
        return chunk

    def _should_defer_prefill(self, running_batch: ScheduleBatch) -> bool:
        if self._prefill_decode_interval_remaining == 0:
            return False

        # A small running batch admits prefill every round so it can grow;
        # the interval only protects decode once the batch is large enough.
        if running_batch.batch_size() < self.prefill_decode_interval_min_bs:
            self._prefill_decode_interval_remaining = 0
            return False

        self._prefill_decode_interval_remaining -= 1
        return True

    def _arm_prefill_decode_interval(self, batch: Optional[ScheduleBatch]) -> None:
        if self.prefill_decode_interval == 0 or batch is None:
            return

        # DP attention synchronizes this flag across ranks. This keeps every
        # rank on the same prefill/decode cadence even when only one rank has
        # local prefill work. Non-DP scheduling can use the local mode directly.
        is_extend = (
            batch.is_extend_in_batch
            if self.require_mlp_sync
            else batch.forward_mode.is_extend()
        )
        if is_extend:
            self._prefill_decode_interval_remaining = self.prefill_decode_interval

    def init_metrics_reporter(self) -> None:
        # Override point for deployments that need a specialized reporter.
        self.metrics_reporter = SchedulerMetricsReporter(
            scheduler=self,
            metrics_collector_context=self.metrics_collector_context,
            metrics_collector=self.metrics_collector,
        )

    def init_schedule_policy(self):
        # Init schedule policy and new token estimation
        self.policy = SchedulePolicy(
            self.schedule_policy,
            self.tree_cache,
            self.enable_hierarchical_cache,
            self.enable_priority_scheduling,
            self.schedule_low_priority_values_first,
        )
        self.prefill_delayer: Optional[PrefillDelayer] = None
        self.prefill_bs_tracker = RecentPrefillBatchSizeTracker(
            window_size=envs.SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE.get()
        )
        self.max_prefill_bs: int = 0
        if get_schedule().enable_prefill_delayer:
            if get_disagg().disaggregation_mode == "decode":
                logger.info(
                    "Ignoring --enable-prefill-delayer on decode engine "
                    "(no prefill scheduling path; delayer would be a no-op)."
                )
            else:
                self.prefill_delayer = PrefillDelayer(
                    metrics_collector=(
                        self.metrics_collector
                        if self.metrics_reporter.enable_metrics
                        else None
                    ),
                    max_delay_passes=get_schedule().prefill_delayer_max_delay_passes,
                    token_usage_low_watermark=get_schedule().prefill_delayer_token_usage_low_watermark,
                    debug_log_enabled=get_parallel().attn_tp_rank == 0,
                )

        # NOTE: preemption is enabled by default for priority scheduling.
        self.enable_priority_preemption = (
            self.enable_priority_scheduling
            and not get_schedule().disable_priority_preemption
        )

        self.new_token_ratio_tracker = NewTokenRatioTracker.from_config()

    def init_soft_watchdog(self):
        if (x := get_device().soft_watchdog_timeout) is not None:
            self.soft_watchdog = create_scheduler_watchdog(
                self, watchdog_timeout=x, soft=True
            )

    def init_watch_dog_memory_saver_input_blocker(self):
        # Start watchdog thread
        self.watchdog = create_scheduler_watchdog(
            self, watchdog_timeout=get_device().watchdog_timeout
        )

        # Init memory saver, profiler and metric stats
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        # Init recv skipper and input blocker
        self.recv_skipper = SchedulerRecvSkipper.maybe_create()
        self.input_blocker = (
            SchedulerInputBlocker(noop=get_parallel().attn_tp_rank != 0)
            if get_bool_env_var("SGLANG_ENABLE_COLOCATED_BATCH_GEN")
            else None
        )

        # Configure GC logger
        if envs.SGLANG_LOG_GC.get():
            configure_gc_logger()

    def init_disaggregation(self):
        self.mm_receiver = None
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_inflight_queue = None
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None

        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)
        self.transfer_backend = TransferBackend(
            get_disagg().disaggregation_transfer_backend
        )

        # In rust-server mode the KV bootstrap server is already up before the
        # PrefillBootstrapQueue's KVManager below registers to it (synchronously;
        # a failed registration only retries ~60s then logs, leaving every PD
        # request unroutable): either the rust api listener serves the HTTP
        # registry (maybe_init_rust_server runs before this method), or, for a
        # transfer backend with its own bootstrap server, the main process has
        # started that server (start_disagg_service_for_rust_server). Only the
        # ascend config store, which start_disagg_service would otherwise
        # create, is left to do here.
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and self._hosts_rust_server()
        ):
            maybe_create_ascend_config_store(
                transfer_backend=self.transfer_backend,
            )

        draft_token_to_kv_pool = (
            self.draft_worker.primary_draft_kv_pool
            if self.draft_worker is not None
            and not draft_kv_ring_active(self.spec_algorithm)
            else None
        )

        if self.spec_algorithm.carries_draft_hidden_states():
            # Derive the rank-uniform PD wire schema from config because only the
            # last prefill PP stage owns a draft runner.
            draft_model_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=get_spec().speculative_draft_model_path,
                model_revision=get_spec().speculative_draft_model_revision,
                is_draft_model=True,
            )
            disagg_hidden_size, disagg_hidden_states_dtype = (
                get_draft_recurrent_hidden_state_spec_from_config(
                    draft_model_config, self.spec_algorithm
                )
            )
        else:
            disagg_hidden_size = 16  # minimal padding size for RDMA
            disagg_hidden_states_dtype = torch.float32

        # The PD metadata wire schema must match on P and D even when only D
        # enables spec decoding; a seedless prefill writes the invalid sentinel.
        output_dsa_topk_indices_dim = get_dsa_seed_metadata_dim(
            self.model_config.hf_config
        )

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
        ):  # *8 headroom for MiniMax-M3; *2 for other models.
            buffer_multiplier = (
                8 if is_minimax_sparse(self.model_config.hf_config) else 2
            )
            buffer_size = (self.req_to_token_pool.size) * buffer_multiplier
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            # The decode requests polling kv cache
            self.disagg_decode_transfer_queue = DecodeTransferQueue(
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                tree_cache=self.tree_cache,
            )

            # The decode requests pending for pre-allocation
            self.disagg_decode_prealloc_queue = DecodePreallocQueue(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                transfer_queue=self.disagg_decode_transfer_queue,
                tree_cache=self.tree_cache,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                num_reserved_decode_tokens=get_disagg().num_reserved_decode_tokens,
                transfer_backend=self.transfer_backend,
            )

        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            # *2 for the headroom.
            buffer_size = self.max_running_requests * 2
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            self.disagg_prefill_bootstrap_queue = PrefillBootstrapQueue(
                token_to_kv_pool=self.token_to_kv_pool_allocator.get_kvcache(),
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                scheduler=self,
                scheduler_stage_metrics=self.scheduler_stage_metrics,
                transfer_backend=self.transfer_backend,
            )
            # The prefill requests that are in the middle of kv sending
            self.disagg_prefill_inflight_queue: List[Req] = []
            # Requests with a sent chunk that are not yet on the inflight queue.
            self.disagg_prefill_pending_chunk_rids: Set[str] = set()

            self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()

        if (
            self.enable_unified_memory
            and self.disaggregation_mode != DisaggregationMode.NULL
        ):
            self.token_to_kv_pool_allocator.set_disagg_move_gate(
                unified_memory_disagg_move_gate(self)
            )

        # Init mm receiver for EPD disaggregation mode
        if get_disagg().language_only and get_disagg().encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ]:
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                scheduler=self,
            )

    def init_overlap(self):
        self.device_module = torch.get_device_module(self.device)

        # FutureMap is always-on: input_ids relay used in both modes.
        # Workers without the spec_v2_attn_backends override fall back to
        # target-only so the helper still produces a safe decision (no
        # accidental opt-out for unaudited shapes).
        if self.draft_worker is not None:
            attn_backends = getattr(
                self.draft_worker,
                "spec_v2_attn_backends",
                (self.tp_worker.model_runner.attn_backend,),
            )
        else:
            attn_backends = (self.tp_worker.model_runner.attn_backend,)
        needs_cpu_seq_lens = decide_needs_cpu_seq_lens(attn_backends)
        needs_confidence_relay = decide_needs_confidence_relay()
        self.future_map = self.spec_algorithm.create_future_map(
            self.device,
            self.req_to_token_pool,
            needs_cpu_seq_lens=needs_cpu_seq_lens,
            needs_confidence_relay=needs_confidence_relay,
        )

        self._confidence_budget_prepare = None
        if (
            needs_confidence_relay
            and self.enable_overlap
            and self.draft_worker is not None
        ):
            self._confidence_budget_prepare = (
                self.draft_worker.get_confidence_budget_prepare()
            )

        # If enable async D2H copy when overlap is enabled
        # Currently used by NVIDIA Confidential Computing (CC) only
        self.enable_async_d2h_copy = False
        self.async_d2h_worker = None

        if use_mlx():
            # MLX uses its own overlap loop and does not create CUDA streams,
            # but the normal non-overlap scheduler path still relays decode
            # input IDs through FutureMap.
            self.result_queue: Deque = deque()
            return

        # forward_stream_ctx / copy_stream are also used by PP (non-overlap)
        # via scheduler_pp_mixin; init unconditionally to match main.
        self.forward_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.forward_stream
        )
        self.copy_stream: CudaStream = self.device_module.Stream()
        self.copy_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.copy_stream
        )

        if not self.enable_overlap:
            return

        # KDA pending fold: commits run on forward_stream, so slot resets and
        # flushes from the scheduler are ordered there.
        if isinstance(self.req_to_token_pool, HybridReqToTokenPool):
            self.req_to_token_pool.mamba_pool.kda_flush_stream = self.forward_stream

        # Under NVIDIA Confidential Computing (CC) the per-step D2H result readback is
        # forced synchronous and blocks the scheduler thread at issue, serializing the
        # overlap pipeline. Offload it to a worker thread (AsyncD2HCopyWorker).
        self.enable_async_d2h_copy = is_confidential_compute()
        if self.enable_async_d2h_copy:
            from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker

            self.async_d2h_worker = AsyncD2HCopyWorker(self.device_module)
            logger.info(
                "NVIDIA Confidential Computing (CC) detected: "
                "using async D2H copy worker to preserve overlap scheduling."
            )

        self.batch_record_buf = [None] * 2
        self.batch_record_ct = 0

    def maybe_init_ngram_embedding(self):
        self.ngram_embedding_manager = (
            self.tp_worker.model_runner.ngram_embedding_manager
        )
        self.use_ngram_embedding = self.tp_worker.model_config.use_ngram_embedding

    def init_deterministic_inference_config(self):
        """Initialize deterministic inference configuration for different attention backends."""
        if not get_exec().deterministic.enable_deterministic_inference:
            self.truncation_align_size = None
            return

        # Only flashinfer needs chunks on its prefill split tiles; triton tiles
        # keys at absolute positions (align_window_kv_to_tiles).
        backend_sizes = {
            "flashinfer": ("SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE", 4096),
        }
        prefill_backend, _ = attention_backends()
        env_var, default_size = backend_sizes.get(prefill_backend, (None, None))
        self.truncation_align_size = (
            get_int_env_var(env_var, default_size) if env_var else None
        )

    def init_dsa_kpool_truncation_align(self):
        """Kpool compress-write asserts chunked extends start on pool boundaries.
        Use the LCM to preserve any existing deterministic-inference alignment."""
        from sglang.srt.configs.model_config import (
            get_dsa_index_kpool,
            is_deepseek_dsa,
        )

        if not is_deepseek_dsa(self.model_config.hf_config):
            return

        dsa_index_kpool = get_dsa_index_kpool(self.model_config.hf_config)
        if dsa_index_kpool <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = dsa_index_kpool
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, dsa_index_kpool
            )

    def init_mamba_truncation_align(self):
        """Under DCP a mamba checkpoint may only be donated where the cached
        prefix sits on the kernel chunk grid, so a chunk that stops anywhere
        else costs the request every donation it would have made after that.
        Without DCP the prefix-relative rule already donates, so leave the
        existing alignment alone. Use the LCM to preserve any alignment that
        is already set."""
        chunk_size = mamba_prefill_chunk_grid()
        if chunk_size <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = chunk_size
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, chunk_size
            )

    def check_truncation_align_fits_chunk(self):
        """A chunk shorter than the alignment truncates to zero tokens, so a prompt
        longer than the chunk would wait in the queue forever."""
        align = self.truncation_align_size
        chunk = self.chunked_prefill_size
        if align is None or chunk is None or chunk >= align:
            return
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # A decode server never prefills a prompt.
            return
        attn_dp_size = get_parallel().attn_dp_size
        dp_note = (
            f" (--chunked-prefill-size is split across {attn_dp_size} DP attention ranks)"
            if attn_dp_size > 1
            else ""
        )
        raise ValueError(
            f"Chunked prefill is aligned to {align} tokens, but each rank's "
            f"chunked prefill size is {chunk}{dp_note}; a prompt longer than "
            f"{chunk} tokens could never be scheduled. Raise --chunked-prefill-size "
            f"to at least {align * attn_dp_size}, or, with the flashinfer backend "
            f"under deterministic inference, lower "
            f"SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE."
        )

    def init_request_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.handle_generate_request),
                (TokenizedEmbeddingReqInput, self.handle_embedding_request),
                (BatchTokenizedGenerateReqInput, self.handle_batch_generate_request),
                (BatchTokenizedEmbeddingReqInput, self.handle_batch_embedding_request),
                (FlushCacheReqInput, self.flush_wrapper.handle),
                (ClearHiCacheReqInput, self.clear_hicache_storage_wrapped),
                (AttachHiCacheStorageReqInput, self.attach_hicache_storage_wrapped),
                (DetachHiCacheStorageReqInput, self.detach_hicache_storage_wrapped),
                (AbortReq, self.abort_request),
                (DecodeHeadroomReq, self.handle_decode_headroom),
                (PPLoadVerdictReq, self.handle_pp_load_verdict),
                (PPAdmitPlanReq, self.handle_pp_admit_plan),
                (OpenSessionReqInput, self.open_session),
                (CloseSessionReqInput, self.close_session),
                (
                    UpdateWeightFromDiskReqInput,
                    self.weight_updater.update_weights_from_disk,
                ),
                (
                    InitWeightsUpdateGroupReqInput,
                    self.weight_updater.init_weights_update_group,
                ),
                (
                    DestroyWeightsUpdateGroupReqInput,
                    self.weight_updater.destroy_weights_update_group,
                ),
                (
                    InitWeightsSendGroupForRemoteInstanceReqInput,
                    self.init_weights_send_group_for_remote_instance,
                ),
                (
                    SendWeightsToRemoteInstanceReqInput,
                    self.send_weights_to_remote_instance,
                ),
                (
                    BeginWeightUpdateReqInput,
                    self.weight_updater.begin_weight_update,
                ),
                (
                    EndWeightUpdateReqInput,
                    self.weight_updater.end_weight_update,
                ),
                (
                    UpdateWeightsFromDistributedReqInput,
                    self.weight_updater.update_weights_from_distributed,
                ),
                (
                    UpdateWeightsFromTensorReqInput,
                    self.weight_updater.update_weights_from_tensor,
                ),
                (
                    UpdateWeightsFromIPCReqInput,
                    self.weight_updater.update_weights_from_ipc,
                ),
                (
                    UpdateWeightVersionReqInput,
                    self.handle_update_weight_version,
                ),
                (
                    GetWeightsByNameReqInput,
                    self.weight_updater.get_weights_by_name,
                ),
                (
                    ReleaseMemoryOccupationReqInput,
                    self.weight_updater.release_memory_occupation,
                ),
                (
                    ResumeMemoryOccupationReqInput,
                    self.weight_updater.resume_memory_occupation,
                ),
                (
                    CheckWeightsReqInput,
                    self.weight_updater.check_weights,
                ),
                (SlowDownReqInput, self.slow_down),
                (PdRoleSwitchReqInput, self.handle_pd_role_switch),
                (
                    ProfileReq,
                    lambda req: self.profiler_manager._profile(req),
                ),
                (FreezeGCReq, self.handle_freeze_gc),
                (ShutdownReq, self.handle_shutdown),
                (GetInternalStateReq, self.get_internal_state),
                (SetInternalStateReq, self.set_internal_state),
                (GetHiCacheL3LayoutReq, self.get_hicache_l3_cache_layout),
                (RpcReqInput, self.handle_rpc_request),
                (ExpertDistributionReq, self.expert_distribution_handle),
                (LoadLoRAAdapterReqInput, self.load_lora_adapter),
                (
                    LoadLoRAAdapterFromTensorsReqInput,
                    self.load_lora_adapter_from_tensors,
                ),
                (UnloadLoRAAdapterReqInput, self.unload_lora_adapter),
                (PauseGenerationReqInput, self.pause_generation),
                (ContinueGenerationReqInput, self.continue_generation),
                (ConfigureLoggingReq, self.configure_logging),
                (ScaleElasticEPReqInput, self.handle_scale_elastic_ep),
                (DumperControlReqInput, self.handle_dumper_control),
                (AddExternalCorpusReqInput, self.add_external_corpus),
                (
                    RemoveExternalCorpusReqInput,
                    self.remove_external_corpus,
                ),
                (
                    ListExternalCorporaReqInput,
                    self.list_external_corpora,
                ),
            ]
        )

    def get_init_info(self) -> Dict[str, Any]:
        """Return scheduler initialization info for handshake.

        This method provides the initialization info needed by the tokenizer manager
        and other components to verify the scheduler is ready.
        """
        result_dict = {
            "status": "ready",
            "max_total_num_tokens": self.max_total_num_tokens,
            "max_req_input_len": self.max_req_input_len,
            "startup_time": self.startup_time,
        }

        result_dict["hicache_object_layout"] = self._hicache_l3_layout()

        if get_serving().grpc_port is not None and not (
            get_serving().smg_grpc_mode or get_serving().grpc_mode
        ):
            result_dict["kv_event_sources"] = (
                self.kv_events_publisher.local_kv_event_sources(
                    self.page_size * get_parallel().dcp_size
                )
            )
        return result_dict

    def release_host_resources(self) -> None:
        # Release pinned host buffers in userspace on graceful shutdown; see
        # HostKVCache.destroy. Called from run_scheduler_process's finally.
        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.destroy()
        self.tree_cache.release_host_resources()
        if self.decode_offload_manager is not None:
            self.decode_offload_manager.release_host_resources()
        destroy_global_experts_capturer()
        destroy_global_indexer_capturer()

        rank_consensus_checker.shutdown()

    def _k31_p_preload_triton(self) -> bool:
        """Prefill only: load every Triton kernel variant serving can launch before
        READY, so no module load (cuModuleLoadData) runs while serving. A load
        while serving can wait on the GPU while a spinning kernel waits on this
        thread (R37 18553 PP3 hang, 12-17). Keys come from the serving code: each
        call site below goes through the serving wrapper or object over the batch
        classes Triton keys on; _k31_p_triton_keys() then replays every key an
        earlier P process first loaded after READY. SGLANG_K31_P_TRITON_PRELOAD=0
        skips both."""
        if (
            self.disaggregation_mode != DisaggregationMode.PREFILL
            or not is_cuda()
            or os.environ.get("SGLANG_K31_P_TRITON_PRELOAD", "1") == "0"
        ):
            return False
        import sglang.kernels.ops.memory.small_copy as small_copy
        from sglang.kernels.ops.attention.kv_indices import (
            create_flashinfer_kv_indices_triton,
        )
        from sglang.kernels.ops.memory.allocator import alloc_extend_kernel
        from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4

        t0 = time.perf_counter()
        r2t = self.req_to_token_pool.req_to_token
        dev = r2t.device
        free0 = torch.cuda.mem_get_info(dev)[0]
        i32, i64 = torch.int32, torch.int64

        def z(*shape, dtype=i64):
            return torch.zeros(shape, dtype=dtype, device=dev)

        counts = dict.fromkeys(("idxk", "alloc", "p2c", "kvidx", "mla", "pack", "paged", "cvfe", "qb8"), 0)
        import triton.knobs

        loads = [0]

        def _count_load(*_):
            loads[0] += 1

        triton.knobs.runtime.kernel_load_start_hook.add(_count_load)
        # Batch-size constexprs are next_power_of_2(bs) with bs <= the request cap.
        cap = max(self.max_running_requests, self.req_to_token_pool.size)
        pows = [1 << i for i in range((cap - 1).bit_length() + 1)]
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        mods = list(self.tp_worker.model_runner.model.modules())

        # DSA index-K gather: seq pow2 x page-table width class (Triton int keys:
        # == 1, % 16 == 0, other). All seq_lens 0, so every program returns at once.
        full_ids = getattr(pool, "full_attention_layer_id_mapping", None)
        if getattr(pool, "use_dsa", False) and full_ids:
            lid = next(iter(full_ids))
            for p in pows:
                for width in (1, 16, 17):
                    pool.get_index_k_scale_buffer(lid, z(p), z(p, width, dtype=i32), 1, 1)
                    counts["idxk"] += 1

        # Extend allocation: bs_upper = next_power_of_2(bs); prefix = seq = 0 is a no-op.
        for p in pows:
            alloc_extend_kernel[(1,)](z(1), z(1), z(1), z(1), z(1), p, self.page_size)
            counts["alloc"] += 1

        # P2C joint maps: BT = next_pow2(num_tiles) and the G2V visit pointer
        # (jl2[nt:], 16 B aligned iff nt % 4 == 0) over every row count the die
        # path takes. count = 0, so the kernel only writes num_pairs / s_start.
        if a4._p2c_dl_ws is not None:
            from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

            moe = next(m for m in mods if getattr(m, "a4w4_prefill_moe", None) is not None)
            top_k, n_exp = moe.top_k, moe.a4w4_prefill_moe.num_experts
            g2v = "g2v_vf" in a4._DL_STATE
            keys = {}
            lo = max(a4._p2c_min_rows, a4._DL["min_rows"])
            # Rows per MoE call <= the largest prefill forward; a larger BT is never launched, and
            # BT 8192 alone reserves ~1.3 GiB of local memory (5.5 KB stack spill per thread).
            hi = max(self.chunked_prefill_size or 0, self.max_prefill_tokens)
            for rows in range(lo, min(a4._table.max_tokens, hi) + 1):
                nt = get_max_num_tiles(rows, top_k, n_exp, 128)
                if nt <= a4._p2c_dl_ws[0]["tiles"]:
                    keys.setdefault(((max(nt, 2) - 1).bit_length(), g2v and nt % 4 == 0), nt)
            pm = a4._p2c_core().PM
            for nt in keys.values():
                nx2, jl2 = z(2, dtype=i32), z(2 * nt if g2v else nt, dtype=i32)
                maps = {
                    "j_expert": z(nt, dtype=i32),
                    "j_limit": jl2[:nt],
                    "p_expert": z(nt // 2 + 1, dtype=i32),
                    "p_limit": z(nt // 2 + 1, dtype=i32),
                    "perm2exp": z(nt * 128, dtype=i32),
                    "num_pairs": z(1, dtype=i32),
                    "s_start": nx2[1:2],
                }
                if g2v:
                    maps["visit"] = jl2[nt:]
                te, tl_, p2e = z(nt, dtype=i32), z(nt, dtype=i32), z(nt * 128, dtype=i32)
                pm.p2c_maps(te, tl_, p2e, nx2[0:1], maps)
                counts["p2c"] += 1

        # MHA prefix read ids (one variant); seq_lens 0 = no-op.
        create_flashinfer_kv_indices_triton[(1,)](
            r2t, z(1), z(1), z(2, dtype=i32), None, z(1, dtype=i32), r2t.shape[1]
        )
        counts["kvidx"] += 1

        # MHA prefix KV read of slot 0 (the padding slot) into scratch; an empty
        # loc takes the no-rope kernel, so load both.
        attn = next((m.attn_mha for m in mods if hasattr(m, "attn_mha")), None)
        if attn is not None and getattr(pool, "use_mla", False):
            for n in (0, 1):
                pool.get_mla_kv_buffer(attn, z(n, dtype=i32), self.model_config.dtype)
                counts["mla"] += 1

        # PD DCP pack gather (transfer thread), through dcp_pack's own wrapper into a
        # real StagingBuffer: the pointer dtype is part of the key, and an int8
        # scratch loaded 12 variants serving never used while the uint8 ones it
        # does use loaded after READY (R37 18605 / 18622). pack_dcp_row_segments
        # sets a segment's row / pack 16 B alignment from the rows and bytes before
        # it, so a lead segment of (rows, row bytes) picks each class; num_rows is
        # 1, % 16 == 0 or other. Reads and writes the scratch only.
        import numpy as np

        from sglang.srt.disaggregation.common.dcp_pack import PagedSegment, pack_dcp_row_segments
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

        sb = StagingBuffer(4096, str(dev), dev.index)
        src = z(1024, dtype=torch.uint8).data_ptr()
        for n in (1, 16, 17):
            for lead in ((2, 8), (1, 16), (2, 1), (1, 1)):  # (D, D) (N, D) (D, N) (N, N)
                segs = [([src], np.arange(lead[0]), [lead[1]]), ([src], np.arange(n), [8])]
                if pack_dcp_row_segments(sb, segs) is None:
                    raise RuntimeError("K31 P Triton preload: pack_dcp_row_segments declined")
                counts["pack"] += 1
        # DSA index-K rows in decode's page layout (copy_paged_rows_into_pack, same wrapper and
        # buffer): PAGE_ROWS is this pool's page size; num_rows is 1, % 16 == 0 or other, and the
        # int64 src_rows / out_rows views start at row offsets r and r + n of one tensor, so their
        # 16 B alignment is the parity of r and r + n. r in (1, 2) x n in (1, 16, 17, 18) loads all 8.
        page_rows = pool.page_size
        page_nbytes = 8 * page_rows
        for n in (1, 16, 17, 18):
            rows = np.arange(n, dtype=np.int64)
            region = page_nbytes * -(-n // page_rows)
            psb = sb if sb.fits(2 * 8 + region) else StagingBuffer(2 * 8 + region, str(dev), dev.index)
            for r in (1, 2):
                paged = PagedSegment([src], rows, rows, region, page_rows, page_nbytes, [(0, 8)])
                if pack_dcp_row_segments(psb, [([src], np.arange(r), [8])], paged) is None:
                    raise RuntimeError("K31 P Triton preload: paged pack_dcp_row_segments declined")
                counts["paged"] += 1

        # Paths the P warmup batch never takes. KDA conv front-end track rows
        # (>= K31PF_CONVFE_MIN_ROWS with a track mask): one key (k31_convfe v0.4
        # keeps every region 16 B aligned and n / base unspecialized); the module
        # comes from kda_backend's own loader, the JITFunction serving launches.
        from sglang.srt.layers.attention.linear import kda_backend

        cv = kda_backend._k31pf_convfe_mod() if kda_backend._K31PF_CONVFE else None
        if cv is not None:
            cv._cvfe_track_kernel[(1,)](z(16), z(16, dtype=i32), z(16, dtype=i32), 0, 0, BLOCK=256)
            counts["cvfe"] += 1
        # QB8 born-FP8 q (absorbed MLA on an extend with a prefix): its serving
        # entry with the real w_kc builds the descriptors and applies the gates
        # (toggle, graph, sm 10.7, TMA alignment); M = 1 of zeros into scratch.
        from sglang.srt.layers.attention import k31_pf_qb8 as q8

        w_kc = next((m.w_kc for m in mods if getattr(m, "w_kc", None) is not None), None)
        if q8._ON and w_kc is not None:
            q = z(1, w_kc.shape[0], q8.NOPE + q8.ROPE, dtype=torch.bfloat16)  # the q_b output
            if q8.fused_pair(q[..., : q8.NOPE], q[..., q8.NOPE :], w_kc, None, "k31-preload") is not None:
                counts["qb8"] += 1

        # _small_copy_kernel keys on every tuple value (Triton 3.9 ignores
        # do_not_specialize on tuples), so it cannot be preloaded: P fills graph
        # inputs with the grouped torch._foreach_copy_ fallback instead.
        small_copy.try_small_copy = lambda dsts, srcs: False

        eager = self._k31_p_eager_init(mods, src)
        replay = self._k31_p_triton_keys()
        triton.knobs.runtime.kernel_load_start_hook.remove(_count_load)
        torch.cuda.synchronize(dev)
        logger.info(
            "K31 P Triton preload: %s, eager %s, replay %s, %d module loads in %.1f s, free %.2f -> %.2f GiB",
            counts,
            eager,
            replay,
            loads[0],
            time.perf_counter() - t0,
            free0 / 2**30,
            torch.cuda.mem_get_info(dev)[0] / 2**30,
        )
        return True

    def _k31_p_eager_init(self, mods, src) -> dict:
        """Before READY, build what serving otherwise builds on first use, each a
        driver call on the serving path (cuMemMap / cudaMalloc, cudaHostAlloc, a
        CuTe module load): the KDA conv front-end's buffers, per-layer state and
        GEMM, at the config's worst case so serving never grows them; one block
        per pack gather stream (the pack buffers come from MooncakeKVManager)."""
        import numpy as np

        from sglang.srt.disaggregation.common.dcp_pack import pack_dcp_row_segments
        from sglang.srt.layers.attention.linear import kda_backend
        from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

        dev = self.req_to_token_pool.req_to_token.device
        out = {}

        def cost(name, fn):
            torch.cuda.synchronize(dev)
            f0, t0 = torch.cuda.mem_get_info(dev)[0], time.perf_counter()
            h0 = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)
            note = fn()
            torch.cuda.synchronize(dev)
            out[name] = "%.2f s, HBM %.1f MiB, pinned %.2f MiB%s" % (
                time.perf_counter() - t0,
                (f0 - torch.cuda.mem_get_info(dev)[0]) / 2**20,
                (torch.cuda.host_memory_stats().get("allocated_bytes.current", 0) - h0) / 2**20,
                note,
            )

        cv = kda_backend._k31pf_convfe_mod() if kda_backend._K31PF_CONVFE else None
        if cv is not None and cv.ON:

            def convfe():
                # _plan_pass at T tokens and S requests saves <= 6 rows a tile
                # boundary, 6 a request, plus 3 track rows a request; pieces <=
                # fix tokens (3 a boundary, 3 a request).
                T = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
                S = min(self.max_running_requests, T)
                tiles = -(-T // cv.TILE)
                cv._ensure(dev, tiles * cv.TILE, 3 * cv._a4(3 * tiles + 3 * S) + 2 * cv._a4(S),
                           6 * tiles + 9 * S)
                sts = [cv._layer_state(m) for m in mods if hasattr(m, "fused_qkvg_proj")]
                ok = [st for st in sts if st.ok]
                if ok and cv._gemm(dev, ok[0]) is not None:
                    for st in ok:
                        cv._pb_refresh(st)
                return " (T %d S %d: side %d rows, pk %d, %d/%d layers, gemm %s)" % (
                    T, S, cv._G.side_rows, cv._G.pk_cap, len(ok), len(sts), "ok" if cv._G.gemm else cv._G.gemm_err)

            cost("convfe", convfe)

        kvm = getattr(self.disagg_prefill_bootstrap_queue, "kv_manager", None)
        bufs = getattr(kvm, "_dcp_pack_buffers", None) or []
        if bufs:

            def pack():
                # The row-index block of a full pack, on each buffer's gather stream.
                n = min(kvm._dcp_pack_max_tokens, bufs[0].get_size() // 8)
                for buf in bufs:
                    if pack_dcp_row_segments(buf, [([src], np.zeros(n, dtype=np.int64), [8])]) is None:
                        raise RuntimeError("K31 P eager init: pack of %d rows declined" % n)
                return " (%d buffers x %.0f MiB, %d rows)" % (len(bufs), bufs[0].get_size() / 2**20, n)

            cost("pack", pack)
        return out

    def _k31_p_mark_ready(self) -> None:
        """READY is the first request with a real bootstrap host: dynamo serves P's
        generate endpoint only after the fake-bootstrap warmup returns (ai-dynamo
        1.6.0 init_llm.init_prefill), so earlier loads are warmup, not serving.
        From here on, log the driver-level work serving does; each count should
        stay 0."""
        import threading

        import triton.knobs

        self._k31_p_armed = False
        triton_load_watch.mark_serving_started()
        dev = self.req_to_token_pool.req_to_token.device
        n = {"streams": 0, "loads": 0}
        stream_new = torch.cuda.Stream.__new__

        def _stream_new(cls, *args, **kwargs):
            if "stream_id" not in kwargs:  # not a wrapper of an existing stream
                n["streams"] += 1
            return stream_new(cls, *args, **kwargs)

        def _load(*_):
            n["loads"] += 1

        def stats():
            d, h = torch.cuda.memory_stats(dev), torch.cuda.host_memory_stats()
            return d.get("num_device_alloc", 0), d.get("num_device_free", 0), h.get("num_host_alloc", 0)

        torch.cuda.Stream.__new__ = staticmethod(_stream_new)
        triton.knobs.runtime.kernel_load_start_hook.add(_load)
        base, t0 = stats(), time.monotonic()

        def report():
            i = 0
            while True:
                i += 1
                time.sleep(60 if i <= 10 else 600)
                cur = stats()
                logger.info(
                    "K31 P after READY %d s: device allocs %d, device frees %d, pinned host allocs %d, "
                    "new torch.cuda.Stream %d, Triton module loads %d (each should be 0)",
                    time.monotonic() - t0, cur[0] - base[0], cur[1] - base[1], cur[2] - base[2],
                    n["streams"], n["loads"],
                )

        threading.Thread(target=report, name="k31-p-after-ready", daemon=True).start()

    def _k31_p_triton_keys(self) -> dict:
        """Safety net under _k31_p_preload_triton. Replays, before READY, every key
        an earlier P process recorded in the keys dir (Triton's own serialized
        specialization, JITFunction.preload + module load), then records each
        variant this process first loads after READY there for the next boot,
        with a warning naming the key. Only this PP stage's records are replayed
        (stages hold different layers); keys from another GPU arch or an older
        kernel signature are skipped. Dir: SGLANG_K31_P_TRITON_KEYS_DIR, default
        <TRITON_CACHE_DIR>/k31-p-keys."""
        import glob
        import importlib
        import json
        import socket
        import threading

        import triton.knobs
        from triton.runtime.driver import driver
        from triton.runtime.jit import JITFunction

        kdir = os.environ.get("SGLANG_K31_P_TRITON_KEYS_DIR") or os.path.join(
            triton.knobs.cache.dir, "k31-p-keys"
        )
        os.makedirs(kdir, exist_ok=True)
        device = driver.active.get_current_device()
        target = driver.active.get_current_target().__dict__
        pp = get_parallel().pp_rank
        n = dict.fromkeys(("replayed", "present", "other_stage", "other_arch", "stale", "unresolved", "torn"), 0)
        seen = set()
        for path in sorted(glob.glob(os.path.join(kdir, "*.jsonl"))):
            with open(path) as f:
                lines = [line for line in f if line.strip()]
            for line in lines:
                try:  # a process killed mid-append leaves a torn last line
                    rec = json.loads(line)
                    spec = json.loads(rec["spec"])
                except ValueError:
                    n["torn"] += 1
                    continue
                if rec.get("pp", pp) != pp:
                    n["other_stage"] += 1
                    continue
                if (rec["fn"], spec["key"]) in seen:
                    continue
                seen.add((rec["fn"], spec["key"]))
                if spec["target"] != target:
                    n["other_arch"] += 1
                    continue
                modname, qualname = rec["fn"].split(":", 1)
                try:  # never from a file path: a second module copy is a second JITFunction
                    obj = sys.modules.get(modname) or importlib.import_module(modname)
                    for part in qualname.split("."):
                        obj = getattr(obj, part)
                except (ImportError, AttributeError):
                    n["unresolved"] += 1
                    logger.warning("K31 P Triton keys: cannot resolve %s (from %s)", rec["fn"], path)
                    continue
                while not isinstance(obj, JITFunction) and hasattr(obj, "fn"):
                    obj = obj.fn  # autotuner / heuristics wrappers
                if not isinstance(obj, JITFunction) or list(spec["signature"]) != obj.arg_names:
                    n["stale"] += 1
                    continue
                if spec["key"] in obj.device_caches[device][0]:
                    n["present"] += 1
                    continue
                try:
                    obj.preload(rec["spec"])._init_handles()
                except Exception as e:
                    raise RuntimeError("K31 P Triton keys: replay of %s from %s failed" % (rec["fn"], path)) from e
                n["replayed"] += 1

        prev = triton.knobs.runtime.jit_post_compile_hook
        out = os.path.join(kdir, "%s-%d.jsonl" % (socket.gethostname(), os.getpid()))

        def _record(*, key, repr, fn, compile, is_manual_warmup, already_compiled):
            if prev is not None:
                prev(key=key, repr=repr, fn=fn, compile=compile,
                     is_manual_warmup=is_manual_warmup, already_compiled=already_compiled)
            if not triton_load_watch._serving_started:
                return
            thread = threading.current_thread().name
            line = json.dumps({"fn": "%s:%s" % (fn.module, fn.name), "pp": pp, "thread": thread,
                               "spec": compile["specialization_data"]})
            fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, (line + "\n").encode())
            finally:
                os.close(fd)
            logger.warning("K31 P Triton variant first loaded after READY, recorded in %s: %s %s thread=%s",
                           out, fn.name, key, thread)

        triton.knobs.runtime.jit_post_compile_hook = _record
        return n

    def run_event_loop(self) -> None:
        """Run the scheduler's event loop.

        The event loop blocks until shutdown.
        """
        # Engine init (graph capture, warmups) is done; from here on any
        # Triton kernel device-load is a lazy first-use at serving time.
        triton_load_watch.install()
        # On P, READY waits for the first real request (_k31_p_mark_ready).
        self._k31_p_armed = self._k31_p_preload_triton()
        if not self._k31_p_armed:
            triton_load_watch.mark_serving_started()

        if use_mlx():
            # MLX overlap uses mx.async_eval for CPU/GPU overlap,
            # not PyTorch MPS streams.
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)
            return

        if self.device == "cpu":
            self.schedule_stream.synchronize = lambda: None  # No-op for CPU
        elif (is_cuda() or _is_hip) and (
            self.enable_overlap or get_parallel().pp_size > 1
        ):
            # CUDA/HIP streams come from a fixed round-robin pool. Redraw if this
            # stream aliases forward_stream, which would eliminate scheduler
            # overlap. Only CUDA/HIP streams expose a ``cuda_stream`` handle;
            # other accelerators (e.g. NPU/XPU) skip the alias check.
            if self.schedule_stream.cuda_stream == self.forward_stream.cuda_stream:
                self.schedule_stream = allocate_distinct_stream(
                    self.device_module, (self.forward_stream,)
                )
        # The global WAR barrier fences the scheduler's next shared-buffer write
        # on the previous forward's read of the unified memory pool.
        self._war_barrier_enabled = is_cuda() or envs.SGLANG_ENABLE_WAR_BARRIER.get()
        self._k31_arm_wb_async_ack()
        with self.device_module.StreamContext(self.schedule_stream):
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)

    def _k31_arm_wb_async_ack(self) -> None:
        """K31 SGLANG_K31_WB_ASYNC_ACK=1 (default off): let the HiCache cache order
        write_back acks on the schedule stream instead of host-syncing them.
        Must run after the alias redraw; acks on other streams or threads stay
        host-synced (UnifiedRadixCache._k31_wb_async_stream)."""
        if os.environ.get("SGLANG_K31_WB_ASYNC_ACK", "0") != "1":
            return
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        reason = None
        if not is_cuda():
            reason = "not CUDA"
        elif not (
            self.enable_hierarchical_cache
            and isinstance(self.tree_cache, UnifiedRadixCache)
            and self.tree_cache.cache_controller is not None
        ):
            reason = "no unified HiCache controller"
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            reason = "PD decode (offload and retraction use the host pool)"
        elif get_disagg().enable_pd_role_switch:
            reason = "PD role switch (a prefill can become a decode)"
        elif get_exec().features.enable_memory_saver:
            reason = "memory saver (KV release precedes the flush quiesce)"
        elif self.enable_unified_memory:
            reason = "unified memory (host-transfer move gate)"
        if reason is not None:
            logger.warning(
                "K31 wb-async-ack: not armed (%s); write_back acks stay host-synced",
                reason,
            )
            return
        self.tree_cache.k31_arm_wb_async(self.schedule_stream)
        logger.info(
            "K31 wb-async-ack: armed on the schedule stream (overlap=%s, pp=%d)",
            self.enable_overlap,
            get_parallel().pp_size,
        )

    def _apply_war_barrier(self):
        # WAR: keep later schedule_stream writes behind this forward's shared reads.
        # Clearing matters: a phase that skips the publish then falls back to coarse.
        if not self._war_barrier_enabled:
            return
        runner = self.model_worker.last_shared_read_runner
        ev = runner.shared_read_done_event
        runner.shared_read_done_event = None
        if self._hicache_fence_controller is not None:
            # Recorded before the wait: covers queued scheduler work, not the forward.
            self._hicache_fence_controller.record_war_barrier(
                self.schedule_stream.record_event()
            )
        if ev is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
            self.schedule_stream.wait_event(ev)
        else:
            self.schedule_stream.wait_stream(self.forward_stream)

    @DynamicGradMode()
    def event_loop_normal(self):
        """A normal scheduler loop."""
        while True:
            if self.gracefully_exit:
                break

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states.
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.invariant_checker.self_check_during_busy()

    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True
        self.result_queue: Deque[
            Tuple[ScheduleBatch, Union[GenerationBatchResult, EmbeddingBatchResult]]
        ] = deque()

        def pop_and_process():
            # Process the results of the last batch
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)

        while True:
            if self.gracefully_exit:
                break

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch
            disable_overlap_for_batch = self.is_disable_overlap_for_batch(
                batch, last_batch=self.last_batch
            )

            # If we do not need to overlap the current batch with the last batch,
            # we can process the last batch immediately.
            if disable_overlap_for_batch:
                pop_and_process()
                # Opportunistic flush at the disable_overlap sync boundary:
                # forward_stream is idle (prev forward drained, next not launched),
                # so `_flush`'s non-urgent guard compacts freely. Sync-free, best-effort.
                if self.enable_unified_memory:
                    try:
                        self.token_to_kv_pool_allocator.flush_opportunistic()
                    except Exception:
                        pass

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                # Fence result processing behind this forward's shared reads.
                self._apply_war_barrier()
                self.result_queue.append((batch.copy(), batch_result))
            else:
                batch_result = None
                self._sched_idled = True

            # Process the last batch
            if self.last_batch:
                if not disable_overlap_for_batch:
                    pop_and_process()
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            if self.is_generation:
                self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch
            self.last_batch = batch

            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.invariant_checker.self_check_during_busy()

    def is_disable_overlap_for_batch(
        self, batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> bool:
        # For two consecutive prefill batches, we disable overlap to improve the TTFT of the first batch.
        # This might slightly hurt the throughput, so we use an environment variable to control it.
        # In DP attention mode, use the globally synchronized is_extend_in_batch
        # so all DP ranks make the same overlap decision (avoiding deadlock).
        # In non-DP mode, use the local forward_mode directly.
        if self.require_mlp_sync:
            is_extend = lambda b: b and b.is_extend_in_batch
        else:
            is_extend = lambda b: b and b.forward_mode.is_extend()

        batch_is_extend = is_extend(batch)
        last_batch_is_extend = is_extend(last_batch)

        disable_overlap_for_batch = (
            envs.SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP.get()
            and batch_is_extend
            and last_batch_is_extend
        )

        # Sync so the FSM advance lands before the next batch's bitmask. Permanent
        # path for host-draft algorithms, not a pending migration.
        need_grammar_sync = (
            batch
            and not batch.spec_algorithm.is_none()
            and batch.grammar_needs_sync()
            and batch.forward_mode.is_decode()
            and len(self.result_queue) > 0
        )

        # Algorithms that support grammar overlap advance the FSM inside verify()
        # via the grammar barrier (overlapping the target forward), which resolves
        # whatever result is still pending in the queue — including the
        # extend->decode boundary — so no grammar-specific overlap disable is needed.
        return disable_overlap_for_batch or need_grammar_sync

    def _advance_pending_grammar(self):
        """Grammar barrier (spec-v2 overlap): advance the FSM over any not-yet
        -processed decode result still in the queue, so a following verify()'s
        bitmask sees the previous batch's committed tokens. Invoked mid-worker
        (before generate_token_bitmask) so the CPU advance overlaps the target
        verify forward. Idempotent; no-op when the queue is empty or has no grammar.
        """
        for prev_batch, prev_result in self.result_queue:
            self.batch_result_processor.advance_grammar_fsm(prev_result, prev_batch)

    def ingest_requests(self, stop_at_pause: bool = False) -> List:
        """Receive and broadcast input, then dispatch queued requests in order.

        With stop_at_pause, retain the first pause and all following inputs
        until the caller reaches a scheduling boundary. Receiving and broadcasting
        continue each pass; all ranks retain the same suffix.

        The one place a new per-iteration input source belongs; the return
        value exists for the pipeline stages that relay requests onward.
        """
        local_reqs = []
        # Avoid re-enqueuing timeout aborts while dispatch is stopped at a pause.
        if (
            not self._deferred_input_requests
            and get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            local_reqs = self._poll_timeout_aborts()
            if self._pp_cancelled_rooms:
                local_reqs += self._pp_pd_cancel_aborts()
            if self._pp_headroom_gate:
                local_reqs += self._pp_pd_headroom_snapshot()
        recv_start_ns = time.monotonic_ns()
        self._deferred_input_requests.extend(
            self.request_receiver.recv_requests(local_reqs=local_reqs)
        )

        num_requests_to_process = len(self._deferred_input_requests)
        if stop_at_pause:
            for index, req in enumerate(self._deferred_input_requests):
                if isinstance(req, PauseGenerationReqInput):
                    num_requests_to_process = index
                    break
        recv_reqs = self._deferred_input_requests[:num_requests_to_process]
        del self._deferred_input_requests[:num_requests_to_process]

        if recv_reqs:
            # Count successful receive/broadcast time as active; empty polls stay idle.
            self.metrics_reporter.record_scheduler_active(recv_start_ns)
        self.process_input_requests(recv_reqs)
        return recv_reqs

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_REQUESTS)
    def process_input_requests(self, recv_reqs: List):
        now = time.monotonic()
        self.session_controller.maybe_reap(now)

        for recv_req in recv_reqs:
            # Before any early exit, so every request releases its CUDA IPC pool slot.
            for tokenized_req in self._tokenized_requests(recv_req):
                if tokenized_req.positional_embed_overrides is not None:
                    tokenized_req.positional_embed_overrides.reconstruct(
                        get_device().gpu_id
                    )

            vmm_errors = None
            if get_mm().mm_feature_transport == "cuda_vmm":
                vmm_errors = self._materialize_cuda_vmm_inputs(recv_req)

            # Skip health check when server is busy — ongoing requests already carry health info.
            if is_health_check_generate_req(recv_req) and not self.is_fully_idle(
                for_health_check=True
            ):
                self.return_health_check_ipcs.append(
                    getattr(recv_req, "http_worker_ipc", None)
                )
                continue

            if vmm_errors is not None and any(vmm_errors):
                self._dispatch_tokenized_mm_requests(recv_req, vmm_errors)
                continue

            output = self._request_dispatcher(recv_req)
            if output is not None:
                if self.rust_server is None and isinstance(output, RpcReqOutput):
                    if self.ipc_channels.recv_from_rpc is not None:
                        sock_send(self.ipc_channels.recv_from_rpc, output)
                else:
                    self.send_control_output(output, recv_req)

        self.flush_wrapper.check_pending()
        if self.external_corpus_manager is not None:
            self.external_corpus_manager.check_pending_load()

        # A runtime PD role switch rebuilt the disaggregation structures for a new
        # role. The response has already been sent above; now break out of the
        # current (old-role) event loop so the supervisor can re-dispatch.
        if get_disagg().enable_pd_role_switch and self._event_loop_should_restart:
            self._event_loop_should_restart = False
            raise role_switch.PdRoleSwitchRestart()

    def send_abort_output(self, abort_req: AbortReq, req: Req) -> None:
        """Report a request the scheduler ends outside the output stream
        (aborted while queued, preempted, retracted or rejected)."""
        if self.rust_server is not None:
            # The zmq tokenizer socket is not consumed in Rust mode.
            self.rust_server.push_abort(abort_req, req)
        else:
            self.ipc_channels.send_to_tokenizer.send_output(abort_req, req)

    def send_control_output(self, output, recv_req) -> None:
        """Answer a control request, at dispatch or later (a deferred flush)."""
        if self.rust_server is not None:
            # Embedded Rust server: every control-request response goes
            # back through the egress ring (the zmq tokenizer socket is
            # not consumed); the Rust api_server shapes it per-endpoint.
            self.rust_server.push_control_output(recv_req, output)
        else:
            self.ipc_channels.send_to_tokenizer.send_output(output, recv_req)

    @staticmethod
    def _tokenized_requests(recv_req):
        if isinstance(
            recv_req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ):
            return (recv_req,)
        if isinstance(
            recv_req,
            (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
        ):
            return tuple(recv_req)
        return ()

    def _gather_vmm_materialization_errors(
        self, local_error: Optional[str]
    ) -> List[Optional[str]]:
        if not (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and self.dp_tp_cpu_group is not None
        ):
            return [local_error]

        world_size = torch.distributed.get_world_size(group=self.dp_tp_cpu_group)
        errors = [None] * world_size
        torch.distributed.all_gather_object(
            errors,
            local_error,
            group=self.dp_tp_cpu_group,
        )
        return errors

    def _materialize_cuda_vmm_inputs(self, recv_req) -> Optional[List[Optional[str]]]:
        """Materialize each request and agree on failures across TP ranks."""
        tokenized_reqs = self._tokenized_requests(recv_req)
        if not tokenized_reqs:
            return None

        request_errors = []
        for tokenized_req in tokenized_reqs:
            # The request broadcast makes this skip consistent across ranks.
            if tokenized_req.mm_inputs is None:
                request_errors.append(None)
                continue

            local_error = None
            try:
                if not isinstance(tokenized_req.mm_inputs, MultimodalInputs):
                    tokenized_req.mm_inputs = MultimodalInputs.from_processor_output(
                        tokenized_req.mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"

            rank_errors = self._gather_vmm_materialization_errors(local_error)
            failed_ranks = [
                rank for rank, error in enumerate(rank_errors) if error is not None
            ]
            if failed_ranks:
                details = "; ".join(
                    f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                )
                error_msg = f"Multimodal feature reconstruction failed ({details})"
                logger.error(error_msg)
                if isinstance(
                    tokenized_req.mm_inputs,
                    (MultimodalInputs, MultimodalProcessorOutput),
                ):
                    for item in tokenized_req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                tokenized_req.mm_inputs = None
                request_errors.append(error_msg)
            else:
                request_errors.append(None)
        return request_errors

    def _dispatch_tokenized_mm_requests(
        self, recv_req, errors: List[Optional[str]]
    ) -> None:
        tokenized_reqs = self._tokenized_requests(recv_req)
        if len(tokenized_reqs) != len(errors):
            raise RuntimeError("VMM materialization results do not match requests")
        for tokenized_req, error in zip(tokenized_reqs, errors, strict=True):
            if isinstance(tokenized_req, TokenizedGenerateReqInput):
                self.handle_generate_request(tokenized_req, mm_input_error=error)
            elif isinstance(tokenized_req, TokenizedEmbeddingReqInput):
                self.handle_embedding_request(tokenized_req, mm_input_error=error)
            else:
                raise TypeError(
                    f"Unsupported tokenized request type: {type(tokenized_req).__name__}"
                )

    def init_profiler(self) -> None:
        self.profiler_manager = SchedulerProfilerManager(
            get_forward_ct=lambda: self.forward_ct,
        )

    def init_weight_updater(self) -> None:
        self.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            memory_saver_adapter=self.memory_saver_adapter,
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            scheduler=self,
            metrics_collector=self.metrics_collector,
        )

    def init_lora_drainer(self) -> None:
        if get_lora().lora_drain_wait_threshold > 0.0:
            self.lora_drainer = LoRADrainer(
                get_lora().max_loras_per_batch,
                get_lora().lora_drain_wait_threshold,
            )
        else:
            self.lora_drainer = None

    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )

    def init_grammar_manager(self) -> None:
        self.grammar_manager = GrammarManager(self)

    def maybe_init_scripted_scheduler_hook(self) -> None:
        if envs.SGLANG_TEST_SCRIPTED_RUNTIME.get():
            from sglang.test.scripted_runtime.scheduler_hook import (
                ScriptedSchedulerHook,
            )

            self.scripted_scheduler_hook = ScriptedSchedulerHook(
                scheduler=self,
                tokenizer_recv_proxy=self.ipc_channels.recv_from_tokenizer,
            )
        else:
            self.scripted_scheduler_hook = None

    def _hosts_rust_server(self) -> bool:
        """Whether this scheduler rank embeds the Rust server (rank 0 only) —
        and with it the server-process duties a Python ``TokenizerManager``
        would otherwise own (e.g. serving the PD KV bootstrap registry)."""
        return envs.SGLANG_RUST_SERVER.get() and (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )

    def maybe_init_rust_server(self) -> None:
        """Start the embedded Rust server (rank 0) if ``SGLANG_RUST_SERVER`` is
        set, and point the ingress receiver at it. All the plumbing lives in
        ``RustServer`` (scheduler_components/rust_scheduler.py)."""

        if not self._hosts_rust_server():
            # Always define the attribute: init_output_streamer and the
            # process_input_requests hook read self.rust_server unconditionally.
            self.rust_server = None
            return

        rust_server = self.get_rust_server_class().launch(self)
        self.rust_server = rust_server
        # The rust server *is* the ingress source: SchedulerRequestReceiver
        # drains its request ring (rust_server_mode) instead of a zmq socket.
        self.recv_from_tokenizer = rust_server
        # Park the idle loop on the request ring within the rank-0 rust-server
        self.idle_sleeper = RustServerIdleSleeper(
            rust_server, can_empty_cache=lambda: not self._engine_paused
        )

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return PrefillAdder

    def get_rust_server_class(self) -> type[RustServer]:
        return RustServer

    def rust_server_tokenizer_path(self) -> str:
        return get_serving().tokenizer_path

    def init_request_receiver(self) -> None:
        self.request_receiver = SchedulerRequestReceiver(
            recv_from_tokenizer=self.recv_from_tokenizer,
            recv_from_rpc=self.ipc_channels.recv_from_rpc,
            recv_skipper=self.recv_skipper,
            input_blocker=self.input_blocker,
            mm_receiver=self.mm_receiver,
            server_args=self.server_args,
            model_config=self.model_config,
            max_recv_per_poll=self.max_recv_per_poll,
            stream_output=lambda *a, **kw: self.output_streamer.stream_output(*a, **kw),
            get_last_batch=lambda: self.last_batch,
            scripted_scheduler_hook=self.scripted_scheduler_hook,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_dp_attn_adapter(self) -> None:
        # Spec workers have no .model_runner of their own; the prefill graph
        # runner that votes belongs to the target model.
        target_worker = (
            self.tp_worker.target_worker
            if isinstance(self.tp_worker, BaseSpecWorker)
            else self.tp_worker
        )
        self.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=target_worker.model_runner,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            offload_tags=self.weight_updater.offload_tags,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
            get_require_mlp_sync=lambda: self.require_mlp_sync,
        )

    def init_pool_stats_observer(self) -> None:
        self.pool_stats_observer = SchedulerPoolStatsObserver(
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            session_controller=self.session_controller,
            hisparse_coordinator=self.hisparse_coordinator,
            is_hybrid_swa=self.is_hybrid_swa,
            is_hybrid_ssm=self.is_hybrid_ssm,
            enable_hisparse=self.enable_hisparse,
            full_tokens_per_layer=self.full_tokens_per_layer,
            swa_tokens_per_layer=self.swa_tokens_per_layer,
            # Match the allocator and radix counters' logical units.
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
        )

    def init_invariant_checker(self) -> None:
        self.invariant_checker = SchedulerInvariantChecker(
            is_hybrid_swa=self.is_hybrid_swa,
            is_hybrid_ssm=self.is_hybrid_ssm,
            disaggregation_mode=self.disaggregation_mode,
            page_size=self.page_size,
            full_tokens_per_layer=self.full_tokens_per_layer,
            swa_tokens_per_layer=self.swa_tokens_per_layer,
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            pool_stats_observer=self.pool_stats_observer,
            get_last_batch=lambda: self.last_batch,
            get_running_batch=lambda: self.running_batch,
            get_chunked_req=lambda: self.chunked_req,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_rank_consensus_checker(self) -> None:
        groups = []
        if self.attn_cp_group is not None and self.attn_tp_group is not None:
            groups += [self.attn_cp_group, self.attn_tp_group]
        else:
            groups += [self.tp_group]
        if self.pp_group is not None:
            groups += [self.pp_group]
        rank_consensus_checker.configure(groups)

    def init_kv_event_lora_names(self) -> None:
        """Init the table that maps lora_id to adapter name for KV events."""
        self.kv_event_lora_names = KvEventLoraNames.from_lora_refs(
            get_lora().lora_paths
        )

    def init_kv_events_publisher(self) -> None:
        self.kv_events_publisher = SchedulerKvEventsPublisher(
            kv_events_config=get_observability().kv_events_config,
            tree_cache=self.tree_cache,
            send_metrics_from_scheduler=self.ipc_channels.send_metrics_from_scheduler,
            max_running_requests=self.max_running_requests,
            max_total_num_tokens=self.max_total_num_tokens,
            get_stats=lambda: self.metrics_reporter.stats,
        )

    def init_load_publisher(self) -> None:
        # Router-facing load reporting; rank gating and no-op fallback live
        # inside the component. Same interval as the DP-balancing writer so
        # the two fire in phase and the load sink always reuses that snapshot
        # instead of walking the queues itself.
        self.load_publisher = SchedulerLoadPublisher(
            kv_events_config=get_observability().kv_events_config,
            load_publish_endpoint=get_observability().load_publish_endpoint,
            publish_interval=get_observability().load_snapshot_publish_interval,
        )

    def init_load_inquirer(self) -> None:
        self.total_prefill_uncached_tokens = 0
        self.total_prefill_busy_us = 0
        self.decode_moment_totals: list[float] = [0.0] * 6
        self._prev_step: Optional[Tuple[int, float, bool]] = None
        self._prev_prefill_end_ts: Optional[float] = None
        self._sched_idled = False
        # Closed pause windows a later prefill step may still overlap; not busy time.
        self._pause_intervals: Deque[Tuple[float, float]] = deque(
            maxlen=PAUSE_WINDOWS_MAX
        )
        self._pause_started_at: Optional[float] = None
        self.load_inquirer = SchedulerLoadInquirer(
            disaggregation_mode=self.disaggregation_mode,
            server_args=self.server_args,
            # The worker reports logical DCP capacity; add KV shard widening.
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
            max_running_requests=self.max_running_requests,
            pool_stats_observer=self.pool_stats_observer,
            tp_worker=self.tp_worker,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
            waiting_queue_prefix_matched=lambda: (
                self.policy.waiting_queue_prefix_matched(self.waiting_queue)
            ),
            get_recent_cache_hit_rate=lambda: (
                self.metrics_reporter.recent_cache_hit_rate
            ),
            get_stats=lambda: self.metrics_reporter.stats,
            get_chunked_req=lambda: self.chunked_req,
            get_disagg_prefill_bootstrap_queue=lambda: (
                self.disagg_prefill_bootstrap_queue
            ),
            get_disagg_prefill_inflight_queue=lambda: (
                self.disagg_prefill_inflight_queue
            ),
            get_disagg_decode_prealloc_queue=lambda: self.disagg_decode_prealloc_queue,
            get_disagg_decode_transfer_queue=lambda: self.disagg_decode_transfer_queue,
            get_spec_total_num_accept_tokens=lambda: (
                self.metrics_reporter.spec_total_num_accept_tokens
            ),
            get_spec_total_num_forward_ct=lambda: (
                self.metrics_reporter.spec_total_num_forward_ct
            ),
            get_total_prefill_uncached_tokens=lambda: (
                self.total_prefill_uncached_tokens
            ),
            get_total_prefill_busy_us=lambda: self.total_prefill_busy_us,
            get_decode_moment_totals=lambda: self.decode_moment_totals,
            get_waiting_storage_span=self.tree_cache.waiting_storage_span,
        )

    def init_output_streamer(self) -> None:
        self.output_streamer = self.get_output_streamer_class()(
            send_to_detokenizer=self.ipc_channels.send_to_detokenizer,
            tree_cache=self.tree_cache,
            server_args=self.server_args,
            is_generation=self.is_generation,
            spec_algorithm=self.spec_algorithm,
            disaggregation_mode=self.disaggregation_mode,
            enable_hicache_storage=lambda: (
                self.enable_hicache_storage or self.enable_lmcache
            ),
            rust_server=self.rust_server,
        )

    def get_output_streamer_class(self) -> type[SchedulerOutputStreamer]:
        return SchedulerOutputStreamer

    def defer_response(self, req: Req, completion: ResponseCompletion) -> None:
        """Hold a finished response until completion; see deferred_output."""
        if self.disaggregation_mode != DisaggregationMode.NULL:
            raise ValueError("deferred responses do not support PD disaggregation")
        if not req.finished() or req.finished_output:
            raise ValueError("only finished, unstreamed responses can be deferred")
        if self._deferred_responses is None:
            self._deferred_responses = {}
        if req.rid in self._deferred_responses:
            raise ValueError(f"response {req.rid!r} is already deferred")
        self._deferred_responses[req.rid] = (req, completion)
        req.defer_output = True
        self.output_streamer.defer_outputs = True

    def stream_released_deferred_outputs(self) -> None:
        ready = []
        for rid, (req, completion) in list((self._deferred_responses or {}).items()):
            if not completion.done():
                continue
            del self._deferred_responses[rid]
            req.defer_output = False
            try:
                completion.result()
            except Exception as exc:
                logger.exception("Deferred response failed for %s", rid)
                self._abort_deferred_response(
                    req, FINISH_ABORT(str(exc), status_code=500).to_json()
                )
            else:
                ready.append(req)
        if ready:
            self.output_streamer.stream_output(
                ready, any(req.return_logprob for req in ready)
            )

    def has_pending_deferred_outputs(self) -> bool:
        return bool(self._deferred_responses)

    def _abort_deferred_response(
        self, req: Req, finished_reason: Optional[FinishReasonDict]
    ) -> None:
        req.defer_output = False
        req.finished_output = True
        self.send_abort_output(
            _make_abort_req(req, finished_reason=finished_reason), req
        )

    def _abort_deferred_responses(self, recv_req: AbortReq) -> None:
        for rid, (req, completion) in list((self._deferred_responses or {}).items()):
            if recv_req.abort_all or rid.startswith(recv_req.rid):
                del self._deferred_responses[rid]
                try:
                    completion.cancel()
                except Exception:
                    logger.exception("Failed to cancel deferred work for %s", rid)
                self._abort_deferred_response(req, recv_req.finished_reason)

    def init_beam_coordinator(self) -> None:
        self.beam_coordinator = BeamCoordinator(
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            dllm_enabled=self.dllm_config is not None,
            max_req_len=self.max_req_len,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            future_map=self.future_map,
        )

    def init_batch_result_processor(self) -> None:
        self.init_beam_coordinator()
        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=self.is_generation,
            disaggregation_mode=self.disaggregation_mode,
            enable_overlap=self.enable_overlap,
            enable_overlap_mlx=self.enable_overlap_mlx,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=self.metrics_collector,
            metrics_reporter=self.metrics_reporter,
            draft_worker=self.draft_worker,
            model_worker=self.model_worker,
            logprob_result_processor=SchedulerLogprobResultProcessor(
                model_config=self.model_config
            ),
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            abort_request=self.abort_request,
        )

    def init_internal_state(self) -> None:
        self.internal_state = SchedulerInternalStateController(
            scheduler=self,
            record_step_time=RECORD_STEP_TIME,
        )

    def init_req_max_new_tokens(self, req):
        input_len = len(req.origin_input_ids)
        max_new_tokens = (
            req.sampling_params.max_new_tokens
            if req.sampling_params.max_new_tokens is not None
            else 1 << 30
        )
        if self.max_new_tokens_limit is not None and self.max_new_tokens_limit > 0:
            if max_new_tokens > self.max_new_tokens_limit:
                logger.warning(
                    f"Capping max_new_tokens of request {req.rid} to "
                    f"SGLANG_MAX_NEW_TOKENS_LIMIT={self.max_new_tokens_limit} "
                    f"(requested: {req.sampling_params.max_new_tokens})."
                )
            max_new_tokens = min(max_new_tokens, self.max_new_tokens_limit)

        # Keep this bound consistent with PrefillAdder's admission budget.
        max_new_tokens = max(
            0,
            min(
                max_new_tokens,
                self.max_req_len - input_len - 1,
            ),
        )
        # PrefillAdder reserves one page per shard; the allocator reserves one.
        # Subtract the other N - 1 pages to keep queue admission schedulable.
        token_capacity = (
            self.max_total_num_tokens * self.kv_shard_widening
            - self.page_size * (self.kv_shard_widening - 1)
        )
        max_new_tokens = self.token_to_kv_pool_allocator.max_new_tokens_for_memory(
            input_len,
            max_new_tokens,
            token_capacity=token_capacity,
            sliding_window_size=self.sliding_window_size,
            chunk_size=self.chunked_prefill_size,
        )
        if max_new_tokens is None:
            req.set_finish_with_abort(
                f"Request prompt exceeds the KV memory budget: input_len={input_len}."
            )
            max_new_tokens = 0

        req.sampling_params.max_new_tokens = max(0, max_new_tokens)
        # Clipping above can push max_new_tokens below min_new_tokens, which
        # would suppress EOS for the whole generation. Restore the invariant.
        if req.sampling_params.min_new_tokens > req.sampling_params.max_new_tokens:
            req.sampling_params.min_new_tokens = req.sampling_params.max_new_tokens

    def _process_and_broadcast_mm_inputs(
        self,
        raw_mm_inputs,
    ):
        """Materialize MultimodalInputs once on the entry rank and broadcast to others.

        Entry rank:
        - constructs MultimodalInputs.from_processor_output() once
        - broadcasts to other ranks in self.cpu_group (if world_size > 1)

        Non-entry ranks:
        - receive the object via broadcast (if world_size > 1)
        - otherwise (single-rank / no group) fall back to local from_processor_output

        Returns:
            MultimodalInputs | None

        Raises:
            _MultimodalInputProcessingError: The entry rank could not build the
                request's multimodal inputs. The same error is broadcast to all
                ranks before it is raised.
        """
        if raw_mm_inputs is None:
            return None

        group_world_size = 1
        try:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and self.dp_tp_cpu_group is not None
            ):
                group_world_size = torch.distributed.get_world_size(
                    group=self.dp_tp_cpu_group
                )
        except Exception as e:
            logger.warning(
                f"Failed to get world size in mm_inputs handling with {e}, fallback to 1."
            )

        # In case tp size > 1, all the Scheduler TP ranks runs the duplicated computing
        # process in CPU which occupies the main thread CPU cycle. This computing logic
        # merely needs to be run on TP0 and be broadcast to other TP ranks.
        # Since the Scheduler is single-threaded, any large CPU cost will impact
        # handling of other messages. For example, CPU hits 99.9% can significantly
        # increase the CUDA kernel launch time.
        result = None
        if self.dp_tp_group.rank_in_group == 0:
            try:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )
            except Exception as error:
                result = _MultimodalInputBroadcast(
                    error=(
                        "Multimodal input processing failed on the TP entry rank: "
                        f"{type(error).__name__}: {error}"
                    )
                )

            # Broadcast either the prepared inputs or the request-local error.
            if group_world_size > 1:
                obj_list = [result]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
        else:
            # Non-entry ranks: receive if group size > 1; otherwise materialize locally.
            if group_world_size > 1:
                obj_list = [None]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
            else:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )

        if result.error is not None:
            raise _MultimodalInputProcessingError(result.error)
        return result.inputs

    def _get_multimodal_inputs(self, mm_inputs):
        if isinstance(mm_inputs, MMInputsProcessError):
            raise _MultimodalInputProcessingError(mm_inputs.message)
        if isinstance(mm_inputs, MultimodalInputs):
            return mm_inputs

        if get_mm().enable_broadcast_mm_inputs_process:
            return self._process_and_broadcast_mm_inputs(mm_inputs)
        return MultimodalInputs.from_processor_output(
            mm_inputs,
            requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
        )

    @staticmethod
    def _try_apply_padded_mm_input_ids(recv_req, req, image_inputs) -> bool:
        """setup origin_input_ids with trying to reuse existing MultimodalInputs.padded_input_ids first,
        if absent, call pad_input_ids_func"""
        padded_input_ids = image_inputs.padded_input_ids
        if padded_input_ids is None or recv_req.input_ids is None:
            return False

        recv_input_len = len(recv_req.input_ids)
        if len(padded_input_ids) != recv_input_len:
            return False

        prefix_len = len(req.origin_input_ids) - recv_input_len
        if prefix_len < 0:
            return False

        padded_input_ids = array("q", padded_input_ids)
        if prefix_len == 0:
            req.origin_input_ids = padded_input_ids
        else:
            req.origin_input_ids = req.origin_input_ids[:prefix_len] + padded_input_ids
        return True

    def _maybe_compute_mrope_positions(self, req) -> None:
        """Compute M-RoPE positions when they are missing (e.g. gRPC preprocessed path)."""
        if self._mm_processor is None:
            return
        mm = req.multimodal_inputs
        if mm is None or mm.mrope_positions is not None:
            return

        mrope_positions, mrope_position_delta = (
            self._mm_processor.compute_mrope_positions(
                req.origin_input_ids, mm.mm_items
            )
        )
        if mrope_positions is not None:
            mm.mrope_positions = mrope_positions
            mm.mrope_position_delta = mrope_position_delta

    def _record_kv_event_lora_name(self, req: Req, lora_name: Optional[str]) -> None:
        # Keyed by the final extra_key, so it must run after elastic namespacing.
        # Only a cache whose events are taken prunes the table.
        if (
            self.kv_events_publisher.enable_kv_cache_events
            and self.tree_cache.supports_prefix_sharing()
        ):
            self.kv_event_lora_names.register(req, lora_name)

    def _maybe_namespace_elastic_radix_cache(self, req: Req) -> None:
        if (
            get_exec().moe.elastic_ep_backend is None
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        inst = ElasticEPStateManager.instance()
        if inst is None:
            return

        namespace = f"elastic_ep_size={ElasticEPStateManager.get_effective_ep_size()}"
        if req.extra_key:
            req.extra_key = f"{req.extra_key}|{namespace}"
        else:
            req.extra_key = namespace

        if self._last_logged_elastic_radix_namespace != namespace:
            self._last_logged_elastic_radix_namespace = namespace
            logger.debug(
                "[Elastic EP][scale] radix cache namespace is now %s",
                namespace,
            )

    def _maybe_clear_mm_inputs(self, batch: ScheduleBatch) -> None:
        for req in batch.reqs:
            if not req.finished() or not (mm_inputs := req.multimodal_inputs):
                continue
            # For session requests, keep mm_inputs for the next request
            if req.session:
                if isinstance(req.finished_reason, FINISH_ABORT):
                    req.release_mm_inputs_on_abort()
                continue
            # For non-session requests, clear features and mm_inputs
            mm_inputs.release_features()
            req.multimodal_inputs = None

    def _create_generation_req(
        self, recv_req: TokenizedGenerateReqInput, *args, **kwargs
    ) -> Req:
        """Extension point for request-local state, including session requests."""
        return Req(*args, **kwargs)

    def handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_generate_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        if self._k31_p_armed and recv_req.bootstrap_host != FAKE_BOOTSTRAP_HOST:
            self._k31_p_mark_ready()
        # Route: normal request / session request / session-not-found
        session_id = (
            recv_req.session_params.id if recv_req.session_params is not None else None
        )
        if recv_req.bootstrap_port is None:
            recv_req.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        # Radix-native sessions use only the top-level session_id.
        radix_native_session = (
            recv_req.session_id is not None and self.enable_session_radix_cache
        )

        if recv_req.decode_prompt_len is not None:
            recv_req.input_ids = expand_decode_prompt(
                recv_req.input_ids, recv_req.decode_prompt_len
            )

        if session_id is None or radix_native_session:
            # Normal non-session request, or a radix-native session request
            if recv_req.input_embeds is not None:
                # Generate fake input_ids based on the length of input_embeds
                seq_length = len(recv_req.input_embeds)
                recv_req.input_ids = array("q", [1]) * seq_length

            is_beam = BeamCoordinator.request_beam_width(recv_req) > 1
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                return_logprob=recv_req.return_logprob,
                top_logprobs_num=recv_req.top_logprobs_num,
                token_ids_logprob=recv_req.token_ids_logprob,
                return_sampling_mask=recv_req.return_sampling_mask,
                sampling_logprobs_mode=recv_req.sampling_logprobs_mode,
                return_flat_raw_top_logprobs=recv_req.return_flat_raw_top_logprobs,
                stream=recv_req.stream,
                lora_id=recv_req.lora_id,
                session_id=recv_req.session_id,
                parent_session_id=recv_req.parent_session_id,
                input_embeds=recv_req.input_embeds,
                positional_embed_overrides=recv_req.positional_embed_overrides,
                token_type_ids=recv_req.token_type_ids,
                custom_logit_processor=recv_req.custom_logit_processor,
                require_reasoning=recv_req.require_reasoning,
                return_hidden_states=recv_req.return_hidden_states,
                return_routed_experts=recv_req.return_routed_experts,
                routed_experts_start_len=recv_req.routed_experts_start_len,
                return_indexer_topk=recv_req.return_indexer_topk,
                eos_token_ids=self.model_config.hf_eos_token_id,
                bootstrap_host=recv_req.bootstrap_host,
                bootstrap_port=recv_req.bootstrap_port,
                bootstrap_room=recv_req.bootstrap_room,
                disagg_mode=self.disaggregation_mode,
                routed_dp_rank=recv_req.routed_dp_rank,
                disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
                kv_hints=recv_req.kv_hints,
                vocab_size=self.model_config.vocab_size,
                priority=recv_req.priority,
                metrics_collector=(
                    self.metrics_collector
                    if self.metrics_reporter.enable_metrics
                    else None
                ),
                routing_key=recv_req.routing_key,
                extra_key=recv_req.extra_key,
                cache_salt=recv_req.cache_salt,
                http_worker_ipc=recv_req.http_worker_ipc,
                dllm_config=self.dllm_config,
                time_stats=recv_req.time_stats,
                multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
                token_indices_to_pool=recv_req.token_indices_to_pool,
            )
            req.tokenizer = self.tokenizer

            if radix_native_session:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    recv_req.session_id
                )

            if is_beam:
                error_msg = self.beam_coordinator.validate_and_init(req, recv_req)
                if error_msg:
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.output_streamer.stream_output([req], req.return_logprob)
                    return

            if self.disaggregation_mode != DisaggregationMode.NULL:
                # Invalid request for disaggregated mode
                if (
                    recv_req.bootstrap_room is None
                    and self.transfer_backend != TransferBackend.FAKE
                ):
                    error_msg = (
                        f"Invalid request: Disaggregated request received without "
                        f"bootstrap room id. {req.rid=}"
                    )
                    logger.error(error_msg)
                    if not envs.SGLANG_RUST_SERVER.get():
                        recv_req.time_stats.trace_ctx.abort(
                            abort_info={"reason": error_msg}
                        )
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.output_streamer.stream_output([req], req.return_logprob)
                    return

        elif (
            session_id in self.session_controller
            and not self.session_controller.get(session_id).close_on_finish
        ):
            # Session exists and is not closing: create request from session
            session = self.session_controller.get(session_id)
            req = session.create_req(
                recv_req,
                self.tokenizer,
                self.model_config.vocab_size,
                eos_token_ids=self.model_config.hf_eos_token_id,
                disagg_mode=self.disaggregation_mode,
                req_factory=partial(self._create_generation_req, recv_req),
            )
            if self.enable_session_radix_cache:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    session_id
                )
            # TODO: set trace context
            if self.metrics_reporter.enable_metrics:
                req.time_stats.set_metrics_collector(self.metrics_collector)
            if isinstance(req.finished_reason, FINISH_ABORT):
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        else:
            # Session not found, or session is closing
            if session_id in self.session_controller:
                error_msg = (
                    f"Invalid request: close was requested for session {session_id}"
                )
            else:
                error_msg = f"Invalid request: session id {session_id} does not exist"
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                vocab_size=self.model_config.vocab_size,
                http_worker_ipc=recv_req.http_worker_ipc,
            )
            req.tokenizer = self.tokenizer
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if recv_req.pp_prefetch_ticketed is True:
            self.tree_cache.bind_prefetch_ticket(req.rid)
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if recv_req.decode_prompt_len is not None:
            req.decode_compact_prompt = True
            if error_msg := self._decode_compact_prompt_error():
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return
            print_info_once(
                "SGLANG_PD_DECODE_COMPACT_PROMPT: decode prompts arrive compact"
            )

        if error_msg := self.validate_dllm_request(req):
            abort_req = _make_abort_req(
                req,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.BAD_REQUEST,
                    "message": error_msg,
                },
            )
            req.time_stats.trace_ctx.abort(abort_info=abort_req.finished_reason)
            self.send_abort_output(abort_req, req)
            return

        if self.spec_algorithm.is_dflash_family():
            error_msg = validate_dflash_request(req, self.enable_overlap)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if self.spec_algorithm.is_uno():
            error_msg = validate_uno_request(req)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if req.return_sampling_mask:
            if (
                self.disaggregation_mode != DisaggregationMode.NULL
                and not self.disagg_metadata_buffers.enable_sampling_mask
            ):
                self._reject_sampling_mask_request(
                    req,
                    "return_sampling_mask requires "
                    "SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on both prefill and "
                    "decode servers when using disaggregated serving.",
                )
                return
            top_k = req.sampling_params.top_k
            sampling_mask_cap = self.server_args.sampling_mask_max_tokens
            if top_k != 1 and not (1 < top_k <= sampling_mask_cap):
                error_msg = (
                    "return_sampling_mask requires top_k=1 for greedy sampling "
                    f"or finite 1 < top_k <= {sampling_mask_cap}; got top_k="
                    f"{top_k}. Lower top_k or increase "
                    "--sampling-mask-max-tokens."
                )
                self._reject_sampling_mask_request(req, error_msg)
                return

        if req.return_sampling_mask and not self.spec_algorithm.is_none():
            error_msg = validate_spec_sampling_mask_request(req, self.spec_algorithm)
            if error_msg is not None:
                self._reject_sampling_mask_request(req, error_msg)
                return

        if req.return_sampling_mask and get_exec().kernel.sampling_backend == "ascend":
            # The ascend backend samples from logits directly and never builds the
            # top-k/top-p support, so it cannot produce a sampling mask.
            error_msg = (
                "return_sampling_mask is not supported with the ascend "
                "sampling backend."
            )
            self._reject_sampling_mask_request(req, error_msg)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

            SessionController.adjust_mm_offsets(recv_req, req, image_inputs)

            # The following steps are already fast, execute locally on each rank.
            # Expand a single image token into multiple dummy tokens for receiving image embeddings.
            # The pad function is model-specific and can be None for some backends.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )
            req.extend_image_inputs(image_inputs)
            # the request now owns cleanup, including rejection after padding
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        # initialize before returning
        self.init_req_max_new_tokens(req)

        # Validate prompt length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if not recv_req.return_logprob and recv_req.logprob_start_len != -1:
            # When return_logprob is False, logprob_start_len should be ignored
            recv_req.logprob_start_len = -1

        if recv_req.logprob_start_len == -1:
            if recv_req.return_logprob and recv_req.token_ids_logprob is None:
                # If logprob is required but neither token_ids_logprob nor logprob_start_len is
                # set, return the logprobs for output tokens by default
                req.logprob_start_len = len(req.origin_input_ids)
            elif req.is_prefill_only:
                # For prefill-only requests with logprob_start_len == -1, set logprob_start_len
                # beyond input sequence to skip input logprob computation entirely
                req.logprob_start_len = len(req.origin_input_ids)
            else:
                # If return_logprob is False, only the last token requires logprob computation
                req.logprob_start_len = -1
        else:
            req.logprob_start_len = recv_req.logprob_start_len

        if req.logprob_start_len > len(req.origin_input_ids):
            error_msg = f"{req.logprob_start_len=} is higher than the number of input tokens {len(req.origin_input_ids)=}. Please use a smaller logprob_start_len."
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if (
            get_device().mlx_enable_sampling
            and req.return_logprob
            and 0 <= req.logprob_start_len < len(req.origin_input_ids)
        ):
            # The MLX sampling path computes output logprobs only; the
            # prefill result carries no input_token_logprobs, so letting
            # this through would crash output processing.
            error_msg = (
                "Prompt input logprobs (logprob_start_len) are not supported "
                "on the MLX sampling path; omit logprob_start_len to get "
                "output logprobs."
            )
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if recv_req.return_routed_experts:
            error_msg = None
            if recv_req.routed_experts_start_len < 0:
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is lower than 0. "
                    "Please use a non-negative routed_experts_start_len."
                )

            if recv_req.routed_experts_start_len > len(req.origin_input_ids):
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is higher than the "
                    f"number of input tokens {len(req.origin_input_ids)=}. Please "
                    f"use a smaller routed_experts_start_len."
                )

            if error_msg is not None:
                req.routed_experts_start_len = 0
                req.set_finish_with_abort(error_msg)
                self._add_request_to_queue(req)
                return

        if get_parallel().pp_rank == 0 and getattr(
            self.tree_cache.cache_controller, "pp_prefetch_command_group", None
        ):
            recv_req.pp_prefetch_ticketed = bool(self._prefetch_kvcache(req))
            self.tree_cache.bind_prefetch_ticket(req.rid, recv_req.pp_prefetch_ticketed)

        if _K31_L3_LOOKUP_GATE:
            self._k31_l3_queue_arrival(req, recv_req)
            return

        added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)
        if not added_to_grammar_queue:
            self._add_request_to_queue(req)

    def handle_batch_generate_request(
        self,
        recv_req: BatchTokenizedGenerateReqInput,
    ):
        """Handle optimized batch generate request."""
        logger.debug(f"Processing batch generate request with {len(recv_req)} requests")

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_generate_request(tokenized_req)

    def _k31_l3_queue_arrival(self, req: Req, recv_req) -> None:
        """handle_generate_request's queueing under the victim-L3 lookup gate. The gate is armed
        only for this arrival's own _add_request_to_queue: a grammar-queued request, a retry or
        a re-query takes the normal path on every stage. PP0's verdict is written into the
        request, which ingest_requests then relays to the next stage."""
        l3_gate = self._k31_l3_lookup_gate(recv_req)
        self._k31_l3_gate_now = None if l3_gate is None else (req, l3_gate)
        try:
            added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)
            if not added_to_grammar_queue:
                self._add_request_to_queue(req)
        finally:
            self._k31_l3_gate_now = None
        if l3_gate is not None and l3_gate.decide:
            recv_req.l3_first_page_absent = l3_gate.absent

    def _k31_l3_take_gate(self, req: Req):
        """The armed gate if this call is req's arrival lookup (taken once), else None."""
        gate_now = self._k31_l3_gate_now
        if gate_now is None or gate_now[0] is not req:
            return None
        self._k31_l3_gate_now = None
        return gate_now[1]

    def _k31_l3_lookup_gate(self, recv_req):
        """SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1: PP0 decides an arrival lookup from its own L3 index;
        a later stage follows the verdict PP0 relayed with the request. A stage forwards
        requests from its attention TP/CP rank 0 only, so with attention TP or CP above 1 the
        other ranks of PP0 would decide alone: the gate stays off there."""
        parallel = get_parallel()
        on = parallel.attn_tp_size == 1 and parallel.attn_cp_size == 1
        if not getattr(self, "_k31_l3_gate_logged", False):
            self._k31_l3_gate_logged = True
            logger.info(
                "K31 victim-L3 lookup gate: %s (SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1) PP%d %s",
                "on" if on else "OFF",
                parallel.pp_rank,
                (
                    "decides from its own L3 index"
                    if parallel.pp_rank == 0
                    else "follows PP0's relayed verdict"
                )
                if on
                else f"attn_tp={parallel.attn_tp_size} attn_cp={parallel.attn_cp_size} (needs 1)",
            )
        if not on:
            return None
        from sglang.srt.mem_cache.unified_radix_cache import K31L3LookupGate

        if parallel.pp_rank == 0:
            return K31L3LookupGate(decide=True)
        return K31L3LookupGate(decide=False, absent=recv_req.l3_first_page_absent)

    def _prefetch_kvcache(
        self,
        req: Req,
        storage_hit_end: Optional[int] = None,
        *,
        within_tree_done: bool = False,
    ):
        l3_gate = self._k31_l3_take_gate(req) if _K31_L3_LOOKUP_GATE else None
        if self.enable_hicache_storage or self.enable_lmcache:
            req.init_next_round_input(self.tree_cache, cow_mamba=False)
            tree_cache = self.tree_cache
            buffer_mode = get_memory().hicache_host_memory_mode == "buffer_only"
            matched_len = req.prefix_len + req.host_hit_length
            within_tree = (
                envs.SGLANG_HICACHE_L3_READ_WITHIN_TREE_KV.get()
                and not buffer_mode
                and tree_cache.supports_mamba()
            )
            if within_tree:
                state_query_tokens = req.full_untruncated_fill_ids[
                    : req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
                ]
                matched_len = tree_cache.mamba_storage_match_length(
                    state_query_tokens, extra_key=req.extra_key, cache_salt=req.cache_salt
                )
            if (
                not within_tree_done
                and within_tree
                and tree_cache.prefetch_mamba_state_within_tree(
                    req.cache_request_handle,
                    state_query_tokens,
                    matched_len,
                    req.full_kv_hit_length,
                    req.full_kv_end_node,
                    req.last_host_node,
                    lambda: self._prefetch_kvcache(
                        req, storage_hit_end, within_tree_done=True
                    ),
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                )
            ):
                return
            last_host_node = req.last_host_node
            # Buffer mode host-backups nothing, so match_prefix anchors at
            # root; re-anchor on the deepest device node. The anchor is only
            # read for hash/extra-key context here (never locked), so a device
            # node serves. Cache mode keeps the is_backuped gate below: its
            # write-through prefix is contiguous from root, so an unbacked
            # anchor means a guaranteed storage miss.
            if (
                buffer_mode
                and tree_cache.is_root(last_host_node)
                and not tree_cache.is_root(req.last_node)
            ):
                last_host_node = req.last_node

            req.storage_prefetch_last_match_len = matched_len
            # The tree may hold KV past the deepest state; L3 then has to continue from
            # that KV's end, where the pages the tree lacks start.
            tree_kv_tokens = 0
            if (
                envs.SGLANG_HICACHE_L3_READ_PAST_TREE_KV.get()
                and not _K31_VICTIM_L3
                and not buffer_mode
                and req.full_kv_end_node is not None
                and req.full_kv_hit_length >= matched_len + tree_cache.page_size
                and tree_cache.supports_mamba()
            ):
                tree_kv_tokens = req.full_kv_hit_length - matched_len
                last_host_node = req.full_kv_end_node
                matched_len = req.full_kv_hit_length

            # Write-back keeps hot nodes device-only (never host-backed), and L3 written
            # on host eviction can hold the suffix below such an anchor, as buffer mode.
            anchor_ok = (
                tree_cache.is_backuped(last_host_node)
                or tree_cache.is_root(last_host_node)
                or (
                    (buffer_mode or tree_cache.is_write_back)
                    and tree_cache.get_last_hash_value(last_host_node) is not None
                )
            )
            saved_from = {}
            if _K31_VICTIM_L3 and not buffer_mode:
                last_host_node, matched_len, anchor_ok = self._k31_victim_anchor(
                    req, last_host_node, matched_len, anchor_ok
                )
                if _K31_VICTIM_L3_TREE_ANCHOR and getattr(
                    tree_cache, "k31_l3_takes_saved_from", lambda: False
                )():
                    saved_from["saved_from"] = min(
                        matched_len, getattr(req, "k31_l3_saved_from", matched_len)
                    )
            if anchor_ok:
                match_end = req._compute_max_prefix_len(
                    len(req.full_untruncated_fill_ids)
                )
                new_input_tokens = req.full_untruncated_fill_ids[matched_len:match_end]
                prefix_keys = (
                    tree_cache.get_prefix_hash_values(last_host_node)
                    if tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                decision = tree_cache.prefetch_from_storage(
                    req.cache_request_handle,
                    last_host_node,
                    new_input_tokens,
                    tree_cache.get_last_hash_value(last_host_node),
                    prefix_keys,
                    matched_prefix_tokens=req.full_untruncated_fill_ids[:matched_len],
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    storage_hit_end=storage_hit_end,
                    **({"tree_kv_tokens": tree_kv_tokens} if tree_kv_tokens else {}),
                    **saved_from,
                    **({"l3_gate": l3_gate} if l3_gate is not None and saved_from else {}),
                )
                if _K31_L3_STATE_REQUERY and saved_from:
                    return self._k31_l3_state_requery(
                        req, l3_gate, decision, storage_hit_end
                    )
                return decision

    def _k31_l3_state_requery(self, req: Req, l3_gate, decision, storage_hit_end):
        """SGLANG_K31_VICTIM_L3_STATE_REQUERY, after a rev13 lookup was offered.
        - A node-start lookup (req.k31_l3_node_start_anchor) that created an operation is
          marked gate-issued, so under best_effort the urc query hold keeps it for up to
          ADMISSION_WAIT_POLLS admission polls until its exists query drains (the read hold
          then keeps a hit); without the mark best_effort cuts it at its first poll.
        - An arrival lookup past an A-165 candidate node that the gate declined as absent
          (no lookup, so no miss) makes the armed node-start query due and issues it at once,
          ungated (the gate is taken once per arrival). Every stage takes the same branch: the
          gate verdict is PP0's, relayed with the request, and the A-165 state follows the
          rank-identical tree."""
        tree_cache = self.tree_cache
        if getattr(req, "k31_l3_node_start_anchor", False):
            ongoing = getattr(tree_cache, "ongoing_prefetch", None) or {}
            info = ongoing.get(req.cache_request_handle)
            operation = getattr(info, "operation", None)
            if operation is not None and not getattr(operation, "k31_gate_issued", False):
                operation.k31_gate_issued = True
                tree_cache.k31_l3_requery_count("a165_requery_held")
            self._k31_l3_state_requery_log()
            return decision
        if (
            l3_gate is not None
            and l3_gate.absent
            and tree_cache.k31_l3_a165_requery_on_absent(req.rid)
        ):
            # The gate is taken: this call goes ungated; the node-start anchor is due.
            decision = self._prefetch_kvcache(
                req, storage_hit_end, within_tree_done=True
            )
        self._k31_l3_state_requery_log()
        return decision

    def _k31_l3_state_requery_log(self) -> None:
        """Once a minute: the hit-loss re-issue summary (H1708 fix B; its own line prints only
        at the 1st and every 50th re-issue) beside the re-query's counters, which the rev13
        window line carries in sched= (a165_requery_*)."""
        now = time.monotonic()
        nxt = getattr(self, "_k31_l3_requery_next_log", None)
        if nxt is None:
            self._k31_l3_requery_next_log = now + _K31_L3_STATE_REQUERY_LOG_S
            return
        if now < nxt:
            return
        self._k31_l3_requery_next_log = now + _K31_L3_STATE_REQUERY_LOG_S
        stats = getattr(self, "_hit_loss_reissue_stats", None)
        logger.info(
            "K31 victim-L3 state re-query window: %s; hit-loss re-issue: %s",
            self.tree_cache.k31_l3_requery_summary(),
            stats.summary() if stats is not None else "none",
        )

    def _k31_victim_anchor(self, req: Req, anchor, matched_len: int, anchor_ok: bool):
        """Victim L3 (SGLANG_K31_VICTIM_L3=1): the victim tier holds what left
        the host tier, so its lookup starts where the tree's KV ends, not at the
        last node with every component (a KDA state) or a host backup. Anchor at
        the deepest device FULL-KV node when it is deeper and ends on a node
        boundary; a non-backed anchor is allowed when it carries page hashes.
        Pages before the anchor stay in the tree; L3 must hold the rest plus
        the trailing KDA state, or the lookup reads a miss. Rev13 also sets
        req.k31_l3_saved_from, the prefix the request reuses without L3 (its
        state-usable match S), so a lookup loads the deepest resumable point."""
        tree_cache = self.tree_cache
        stats = getattr(self, "_k31_victim_anchor_stats", None)
        if stats is None:
            import collections

            stats = self._k31_victim_anchor_stats = collections.Counter()
            logger.info(
                "K31 victim-L3 anchor: engaged (SGLANG_K31_VICTIM_L3=1): arrival "
                "lookups anchor at the deepest %s FULL-KV node",
                "device or host" if _K31_VICTIM_L3_TREE_ANCHOR else "device",
            )
            if _K31_L3_STATE_REQUERY:
                logger.info(
                    "K31 victim-L3 state re-query: on (SGLANG_K31_VICTIM_L3_STATE_REQUERY=1, "
                    "PP%d): a gate-declined lookup past a resident node without a KDA state "
                    "issues its node-start query at once; node-start queries are held up to "
                    "%d admission polls",
                    get_parallel().pp_rank,
                    tree_cache.k31_l3_admission_polls(),
                )
            if _K31_VICTIM_L3_TREE_ANCHOR and hasattr(tree_cache, "k31_l3_outcome"):
                logger.info(
                    "K31 victim-L3 anchor: L3 reads load %s (load_deepest_resumable=%d "
                    "prefetch_threshold=%d admission_wait_polls=%d policy=%s)",
                    "the deepest resumable point, no threshold"
                    if tree_cache.k31_l3_load_resumable()
                    else "past the loaded-span thresholds",
                    int(tree_cache.k31_l3_load_resumable()),
                    tree_cache.prefetch_threshold,
                    tree_cache.k31_l3_admission_polls(),
                    getattr(tree_cache, "prefetch_stop_policy", None),
                )
                tree_cache.k31_l3_outcome()
        out = getattr(tree_cache, "_k31_l3_out", None) if _K31_VICTIM_L3_TREE_ANCHOR else None
        req.k31_l3_saved_from = matched_len
        if _K31_L3_STATE_REQUERY:
            req.k31_l3_node_start_anchor = False
        stats["calls"] += 1
        if stats["calls"] % 2000 == 0:
            logger.info("K31 victim-L3 anchor: %s", dict(stats))
        match_end = req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
        try:
            key = _req_radix_key(
                tree_cache,
                req,
                req.full_untruncated_fill_ids,
                match_end,
            )
            if _K31_VICTIM_L3_TREE_ANCHOR:
                # rev13: the deepest Full node on device or in host; L3 holds what follows.
                dev_len, dev_node, pinned_len = (
                    tree_cache.tree_core.match_full_tree_prefix(key)
                )
            else:
                dev_len, dev_node, pinned_len = (
                    tree_cache.tree_core.match_full_device_prefix(key)
                )
        except Exception:  # noqa: BLE001  (fail-soft: keep the stock anchor)
            stats["errors"] += 1
            if out is not None:
                out.lookup(req.rid, q=matched_len, s=matched_len, k=None, anchor="error")
            return anchor, matched_len, anchor_ok
        if (
            dev_len > matched_len
            and pinned_len == dev_len
            and dev_len % tree_cache.page_size == 0
            and not tree_cache.is_root(dev_node)
            and tree_cache.get_last_hash_value(dev_node) is not None
        ):
            stats["advanced"] += 1
            stats["advanced_tokens"] += dev_len - matched_len
            if _K31_VICTIM_L3_TREE_ANCHOR:
                saved_from = tree_cache.k31_l3_saved_from(dev_node, matched_len)
                req.k31_l3_saved_from = saved_from
                node_start = self._k31_victim_node_start(
                    req, dev_node, dev_len, matched_len, match_end, saved_from
                )
                if node_start is not None:
                    stats[node_start[2]] += 1
                    if _K31_L3_STATE_REQUERY:
                        req.k31_l3_node_start_anchor = True
                    if out is not None:
                        out.lookup(req.rid, q=node_start[1], s=saved_from, k=dev_len,
                                   anchor=node_start[2])
                    return node_start[0], node_start[1], True
                if out is not None:
                    out.lookup(req.rid, q=dev_len, s=saved_from, k=dev_len, anchor="tree")
            return dev_node, dev_len, True
        if _K31_VICTIM_L3_TREE_ANCHOR:
            tree_cache.k31_l3_a165_drop(req.rid)
        if out is not None:
            out.lookup(req.rid, q=matched_len, s=matched_len, k=dev_len, anchor="stock")
        if not anchor_ok and tree_cache.get_last_hash_value(anchor) is not None:
            stats["unbacked_anchor"] += 1
            return anchor, matched_len, True
        stats["stock"] += 1
        return anchor, matched_len, anchor_ok

    def _k31_victim_node_start(
        self,
        req: Req,
        node,
        node_end: int,
        matched_len: int,
        match_end: int,
        saved_from: Optional[int] = None,
    ):
        """Victim-L3 rev13 A-165 lookup: (parent of `node`, `node`'s start, "node_start") when it
        is due. With SGLANG_K31_VICTIM_L3_STATE_RESTORE=1 a node longer than one page is split
        one page before its end and the lookup starts there: (upper half, node end - page,
        "node_tip"); L3 then needs only the node's last page and its state, not every page.

        When `node`'s KDA state left host first while its KV stayed, the lookup past `node`
        misses, but L3 holds `node`'s whole op (pages and state). A lookup from its start
        finds it; the insert dedupes the pages and attaches the state to `node`. Due after the
        lookup past `node` missed, or at once when the page-aligned span past it is under the
        prefetch threshold (that lookup is never issued); otherwise armed for the miss. Never
        for a node whose restore brings nothing past the request's state-usable match
        (node_end - saved_from; with LOAD_DEEPEST_RESUMABLE=0, a node under the loaded-span
        minimum) or after a node-start query for it missed for this request (paced polls do
        not repeat it).
        """
        tree_cache = self.tree_cache
        rid = req.rid
        if tree_cache.k31_l3_a165_pending(rid, getattr(req, "cache_request_handle", None)):
            return None
        if not tree_cache.k31_l3_a165_candidate(node):
            tree_cache.k31_l3_a165_drop(rid)
            return None
        page_size = tree_cache.page_size
        try:
            node_len = len(tree_cache.tree_core.get_hash_values(node)) * page_size
        except Exception:  # noqa: BLE001  (fail-soft: keep the anchor past the node)
            tree_cache.k31_l3_a165_drop(rid, no_start=True)
            return None
        saved = None if saved_from is None else node_end - saved_from
        if tree_cache.k31_l3_a165_skip(rid, node, node_end, node_len, saved):
            return None
        due = tree_cache.k31_l3_a165_due(rid, node, node_end)
        # prefetch_from_storage page-aligns the span before its threshold test; loading the
        # deepest resumable point it looks up any span, so only an empty one is never issued.
        span = (match_end - node_end) // page_size * page_size
        if saved is not None and tree_cache.k31_l3_load_resumable():
            direct = span <= 0
        else:
            direct = span < tree_cache.prefetch_threshold
        if not (due or direct):
            tree_cache.k31_l3_a165_arm(rid, node, node_end)
            return None
        start = node_end - node_len
        parent = None
        try:
            if node_len > 0 and start >= matched_len:
                parent_key = _req_radix_key(
                    tree_cache, req, req.full_untruncated_fill_ids, start
                )
                p_len, parent, p_end = tree_cache.tree_core.match_full_tree_prefix(
                    parent_key
                )
                if p_len != start or p_end != start:
                    parent = None
        except Exception:  # noqa: BLE001  (fail-soft: keep the anchor past the node)
            parent = None
        if parent is None or not (
            tree_cache.is_root(parent)
            or tree_cache.get_last_hash_value(parent) is not None
        ):
            tree_cache.k31_l3_a165_drop(rid, no_start=True)
            return None
        tree_cache.k31_l3_a165_issued(rid, node, node_end, direct=not due)
        if node_len > page_size and getattr(
            tree_cache, "k31_l3_state_restore_on", lambda: False
        )():
            tip = node_end - page_size
            try:
                upper = tree_cache.k31_l3_tip_anchor(
                    parent,
                    node,
                    req.full_untruncated_fill_ids[start:tip],
                    req.extra_key,
                    req.cache_salt,
                )
            except Exception:  # noqa: BLE001  (fail-soft: the node-start lookup)
                logger.exception("K31 L3 rev13 state restore: tip anchor failed")
                upper = None
            if upper is not None:
                return upper, tip, "node_tip"
        return parent, start, "node_start"

    def _process_storage_prefetch_retries(self):
        """Issue due L3 attempts in the current waiting-queue order."""
        retries = self.tree_cache.storage_prefetch_retries
        if retries is None:
            return
        memory = get_memory()
        for req, storage_hit_end in retries.pop_ready(
            self.waiting_queue,
            memory.hicache_storage_prefetch_retry_poll_interval,
            memory.hicache_storage_prefetch_retry_max_attempts,
        ):
            self._retry_storage_prefetch(req, storage_hit_end)

    def _retry_storage_prefetch(
        self, req: Req, storage_hit_end: Optional[int] = None
    ) -> None:
        req.storage_prefetch_retry_attempts += 1
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            logger.warning(
                "HiCache storage prefetch reissue cap reached req=%s attempts=%d; "
                "the request is admitted without further L3 lookups",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        else:
            logger.debug(
                "HiCache storage prefetch re-issue req=%s attempt=%d",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        self._prefetch_kvcache(req, storage_hit_end)

    def _k31_note_chunk_park(self, parked: bool, adder) -> None:
        """Log each park episode of a chunked continuation once, and its end."""
        state = getattr(self, "_k31_chunk_park_state", None)
        req = self.chunked_req
        if parked:
            if state is not None and state[0] is req:
                state[2] += 1
                return
            self._k31_chunk_park_state = [req, time.perf_counter(), 1]
            logger.info(
                "K31 park-chunked-prefill: parked rid=%s prefix_len=%d "
                "input_len=%d remaining_total=%d available=%d",
                req.rid,
                req.prefix_len,
                len(req.origin_input_ids),
                int(adder.memory_budget.remaining_total),
                self.token_to_kv_pool_allocator.available_size(),
            )
        elif state is not None:
            # Resumed: the parked request runs a chunk (its last one included).
            if any(r is state[0] for r in adder.can_run_list):
                logger.info(
                    "K31 park-chunked-prefill: resumed rid=%s after %d passes, "
                    "%.3f s parked",
                    state[0].rid,
                    state[2],
                    time.perf_counter() - state[1],
                )
            self._k31_chunk_park_state = None

    def _note_prefill_kv_deferral(self) -> None:
        self.prefill_kv_deferrals += 1
        n = self.prefill_kv_deferrals
        if n & (n - 1) == 0:  # 1, 2, 4, ...: bounded logs
            logger.warning(
                "Prefill KV shortfall: deferred a built batch (%d so far); it "
                "retries once transfers release KV.",
                n,
            )

    def _spf_reserve_queue(self) -> List[Req]:
        """The waiters shortest_prefill_chunk_limit may reserve budget for. Under
        SGLANG_SPF_RESERVE_SKIP_PREFETCHING=1, the waiting queue less the requests the
        last admission pass skipped on a pending storage prefetch; else the queue itself.
        The skips are check_prefetch_progress verdicts (rank-consensus) taken in queue
        order, so every TP and PP rank leaves out the same waiters. A request whose
        prefetch lands in this pass was left out once: it may wait one more pass."""
        held = self._spf_prefetch_held
        if not held:
            return self.waiting_queue
        queue = [r for r in self.waiting_queue if r.rid not in held]
        left_out = len(self.waiting_queue) - len(queue)
        if not left_out:
            return self.waiting_queue
        stats = self._spf_reserve_skip_stats
        if stats is None:
            stats = self._spf_reserve_skip_stats = [0, 0]
            logger.info(
                "SPF chunk limit: reserving only for waiters not held by a storage "
                "prefetch (SGLANG_SPF_RESERVE_SKIP_PREFETCHING=1); first pass leaves "
                "out %d of %d waiters",
                left_out,
                len(self.waiting_queue),
            )
        stats[0] += 1
        stats[1] += left_out
        if stats[0] % 2000 == 0:
            logger.info(
                "SPF chunk limit reserve skip: %d passes, %d waiters left out",
                stats[0],
                stats[1],
            )
        return queue

    def _prefill_kv_shortfall(self, reqs: List[Req], chunked_req: Optional[Req]) -> int:
        """Tokens the batch's paged KV extend lacks after evicting all it can.

        PD prefill on a plain paged pool only (0 elsewhere). It reads what
        admission read, so every TP and PP rank reaches the same verdict.
        """
        if not (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and envs.SGLANG_PREFILL_DEFER_ON_KV_SHORTFALL.get()
        ):
            return 0
        allocator = self.token_to_kv_pool_allocator
        if (
            not isinstance(
                allocator, (PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator)
            )
            or page_interleave_shard_size(allocator) > 1
            or self.dllm_config is not None
            or self.enable_unified_cache_external_linker
            # A held row (other than the chunk) carries locks the undo cannot restore.
            or any(r.kv.holds_kv and r is not chunked_req for r in reqs)
        ):
            return 0
        demand = paged_extend_num_tokens(
            [r.prefix_len for r in reqs],
            [r.extend_end for r in reqs],
            allocator.page_size,
        )
        evictable = (
            self.tree_cache.full_evictable_size()
            if self.tree_cache.supports_mamba()
            else self.tree_cache.evictable_size()
        )
        return demand - (allocator.available_size() + evictable)

    def _defer_unallocatable_prefill(
        self,
        adder: PrefillAdder,
        chunked_req: Optional[Req],
        chunk_end: Optional[int],
    ) -> None:
        """Undo an admission whose KV cannot be allocated; it retries next step.

        Nothing is allocated yet: the new requests never left the waiting
        queue, and the chunked request keeps its row and its next chunk.
        """
        controller = (
            self.tree_cache.cache_controller if self.enable_hierarchical_cache else None
        )
        if controller is not None:
            # A queued load-back may target rows freed below; land it first.
            producer = self.tree_cache.ready_to_load_host_cache()
            if producer >= 0:
                controller.layer_done_counter.events[
                    producer
                ].finish_event.synchronize()
        for req in adder.can_run_list:
            if req is chunked_req:
                req.extend_end = chunk_end
                continue
            self.tree_cache.unlock(req.lock)
            req.lock = None
            req.extend_end = None
            req.host_loaded_length = 0
            self._revert_unadmitted_mamba(req)
        self.chunked_req = chunked_req
        for req in adder.preempt_list:
            self._add_request_to_queue(req)
        self._note_prefill_kv_deferral()

    def _defer_mamba_short_prefill(self, adder: PrefillAdder) -> bool:
        """Undo the admissions the Mamba state pool cannot place; True if none is left.

        Every slot held outside the request rows (disagg_held_mamba, detached
        store holds, fork states) is out of the allocator already, so what it
        can hand out now bounds the batch. Unlike the KV check this runs with an
        external linker too. The others are undone newest first and stay queued,
        as the KV check does. A request with a row or a planned load runs: all it
        can still lack is its fork slot (a continuing chunk holds its state and
        ping-pong slots; a load took them, PrefillAdder._take_load_slots), and a
        fork state is cache, not work, so its fork is skipped (adder.fork_skipped,
        relayed in PP0's word). The batch this leaves always fits.
        """
        pool = self.req_to_token_pool
        if not isinstance(pool, HybridReqToTokenPool):
            return False
        reqs = adder.can_run_list
        if len(reqs) * (2 + pool.mamba_track_slots) <= pool.mamba_allocator.takeable_size():
            # At most what alloc() takes (a fork slot included) fits: not short.
            # alloc() sums the need once.
            return False
        need = pool.mamba_slots_needed(reqs)
        if reclaim_mamba_slots(pool, self.tree_cache, need):  # (a tree's states go first)
            return False
        short = need - pool.mamba_allocator.takeable_size()
        kept, n = [], 0
        for req in reversed(reqs):
            if short <= 0 or req.kv.holds_kv or req.host_loaded_length:
                kept.append(req)
                continue
            short -= pool.mamba_slots_needed([req])
            self.tree_cache.unlock(req.lock)
            req.lock = None
            req.extend_end = None
            self._revert_unadmitted_mamba(req)
            if req is adder.new_chunked_req:
                adder.new_chunked_req = None
            n += 1
        for req in kept:
            if short <= 0:
                break
            k = forks_at_extend(req)
            if k:
                req.kv_fork_at, req.kv_fork_more = None, ()
                adder.fork_skipped.append(req.rid)
                short -= k
        reqs[:] = kept[::-1]
        before = self.prefill_mamba_deferrals + self.fork_skipped_no_slot
        self.prefill_mamba_deferrals += n
        self.fork_skipped_no_slot += len(adder.fork_skipped)
        if before.bit_length() < (
            self.prefill_mamba_deferrals + self.fork_skipped_no_slot
        ).bit_length():  # 1, 2, 4, ...: bounded logs
            logger.warning(
                "Prefill Mamba shortfall: deferred %d admission(s), skipped %d fork "
                "state(s), mamba_deferred=%d, fork_skipped_no_slot=%d; the deferred "
                "retry once held state slots come back.",
                n,
                len(adder.fork_skipped),
                self.prefill_mamba_deferrals,
                self.fork_skipped_no_slot,
            )
        if reqs:
            return False
        for req in adder.preempt_list:
            self._add_request_to_queue(req)
        return True

    def _undo_prefill_admission(self, adder: PrefillAdder, req: Req) -> None:
        """PP stages 1..n-1: _defer_mamba_short_prefill's undo of one admission PP0 undid."""
        self.tree_cache.unlock(req.lock)
        req.lock = None
        req.extend_end = None
        self._revert_unadmitted_mamba(req)
        if req is adder.new_chunked_req:
            adder.new_chunked_req = None

    def _revert_unadmitted_mamba(self, req: Req) -> None:
        # init_next_round_input() may stage a deferred Mamba COW/clear and take a
        # slot before the request is left unadmitted. Drop both, so a later pass
        # matches afresh instead of copying from a source evicted in between.
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False
        # A session holds its slot across requests; freeing it here double-frees.
        if req.kv.holds_mamba and not getattr(req, "session", None):
            self.tree_cache.req_to_token_pool.mamba_allocator.free(
                req.kv.mamba_pool_idx.unsqueeze(-1)
            )
            req.kv.mamba_pool_idx = None
        buf = req.kv.mamba_ping_pong_track_buffer
        if buf is not None and req.kv.req_pool_idx is None:
            # A load's ping-pong slots, taken at its admission (_take_load_slots); no row maps them.
            pool = self.tree_cache.req_to_token_pool
            pool.mamba_allocator.free(buf[: pool.mamba_initial_tracking_slots])
            req.kv.mamba_ping_pong_track_buffer = req.kv.mamba_ping_pong_empty = None

    def _prefetch_after_device_hit_loss(self, req: Req) -> bool:
        """Re-query an L3 range newly exposed by queue-time device eviction."""
        if _HICACHE_STORAGE_REISSUE_ON_HIT_LOSS:
            self._note_hit_loss_reissue_result(req)
        previous_match_len = req.storage_prefetch_last_match_len
        buffer_pipeline = self.tree_cache.buffer_pipeline
        if not previous_match_len or (
            buffer_pipeline is not None
            and buffer_pipeline.has_staged(req.cache_request_handle)
        ):
            return False
        current_match_len = req.prefix_len + req.host_hit_length
        if current_match_len >= previous_match_len:
            return False
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            if (
                _HICACHE_STORAGE_REISSUE_ON_HIT_LOSS
                and req.storage_prefetch_retry_attempts == max_attempts
            ):
                return self._reissue_after_hit_loss(
                    req, previous_match_len, current_match_len
                )
            # Past the re-issue cap the shorter live match is admitted as is.
            req.storage_prefetch_last_match_len = current_match_len
            return False
        logger.warning(
            "HiCache device prefix shrank before admission req=%s "
            "lookup_match=%d current_match=%d; reissuing storage lookup",
            req.rid,
            previous_match_len,
            current_match_len,
        )
        self._retry_storage_prefetch(req)
        return True

    def _hit_loss_reissue_state(self) -> "_HitLossReissueStats":
        stats = getattr(self, "_hit_loss_reissue_stats", None)
        if stats is None:
            stats = self._hit_loss_reissue_stats = _HitLossReissueStats()
        return stats

    def _reissue_after_hit_loss(
        self, req: Req, previous_match_len: int, current_match_len: int
    ) -> bool:
        """SGLANG_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS: the one storage re-issue past the
        cap. The attempt count ends above the cap, so paced polls and immediate
        re-issues stay cancelled and a second hit loss is admitted as is."""
        req.storage_prefetch_retry_attempts += 1
        stats = self._hit_loss_reissue_state()
        stats.note_reissue(
            req.rid,
            current_match_len,
            (req.storage_hit_length, getattr(req, "storage_hit_start", None)),
        )
        if stats.reissued == 1 or stats.reissued % _HIT_LOSS_REISSUE_LOG_EVERY == 0:
            logger.info(
                "HiCache device prefix shrank before admission: %s "
                "(SGLANG_HICACHE_STORAGE_REISSUE_ON_HIT_LOSS=1, one re-issue past the "
                "retry cap); last req=%s lookup_match=%d current_match=%d",
                stats.summary(),
                req.rid,
                previous_match_len,
                current_match_len,
            )
        self._prefetch_kvcache(req)
        ongoing = getattr(self.tree_cache, "ongoing_prefetch", None) or {}
        operation = getattr(ongoing.get(req.cache_request_handle), "operation", None)
        if operation is not None:
            # best_effort would cut this lookup at its first admission poll, before its
            # read; the gate-issued query hold keeps it for up to ADMISSION_WAIT_POLLS,
            # then cuts it with a deadline. Set on every rank: the re-issue is rank-agreed.
            operation.k31_gate_issued = True
            stats.note_operation(req.rid, operation)
        return True

    def _note_hit_loss_reissue_result(self, req: Req) -> None:
        """Count what a hit-loss re-issue brought back, at the request's next admission
        pass (its prefetch has ended; storage_hit_length holds the loaded span)."""
        stats = getattr(self, "_hit_loss_reissue_stats", None)
        if stats is not None:
            gained = stats.with_storage_hit + stats.recovered_tokens
            loaded = stats.note_result(
                req.rid,
                req.prefix_len + req.host_hit_length,
                req.storage_hit_length,
                getattr(req, "storage_hit_start", None),
            )
            # A read that restores only a state (its KV still in the tree) loads 0 new
            # tokens but lengthens the match: either counts as the first gain.
            if gained == 0 and stats.with_storage_hit + stats.recovered_tokens > 0:
                logger.info(
                    "HiCache device prefix shrank before admission: first re-issued "
                    "lookup back with a longer match (req=%s, %d tokens loaded); %s",
                    req.rid,
                    loaded,
                    stats.summary(),
                )

    def retire_unadmitted_request(self, req: Req) -> None:
        """Finish an intake rejection before it enters an admission queue."""
        # `create_req` marks a streaming session in-flight, and the pre-abort
        # detach lives in `StreamingSession.find_active_slot`, which only runs
        # while scheduling; a session left in-flight rejects every later request.
        if req.session is not None and req.session.streaming:
            req.release_mm_inputs_on_abort()
            req.session.abort_req()
            req.session = None
        # `beam_coordinator.validate_and_init` counts the group in ahead of the
        # checks that reject; no-op when the request has no group.
        self.beam_coordinator.retire_group(req)
        # PREFILL runs `_prefetch_kvcache` before its door, so even the
        # one-token stub is registered with the cache by now:
        # `prefetch_from_storage` arms the paced-retry set for this attempt's
        # cache handle. Only a `finish`/ABORT and a `waiting_queue` sweep clear
        # that, and a retired request reaches neither.
        self._release_aborted_request(req)
        # `update_finish_state` returns early once `finished()`, so an already
        # set `finished_reason` is what the client receives; report the same.
        reason = req.finished_reason or req.to_finish
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.update_finish_state()
        self.output_streamer.stream_output([req], req.return_logprob)

    def _decode_compact_prompt_error(self) -> Optional[str]:
        """A compact decode prompt (SGLANG_PD_DECODE_COMPACT_PROMPT) holds zeros before
        its last tokens: refuse it where this server reads the whole prompt."""
        if self.disaggregation_mode != DisaggregationMode.DECODE:
            reason = "this is not a decode server"
        elif get_disagg().disaggregation_decode_enable_radix_cache:
            reason = "the decode radix cache matches the whole prompt"
        elif get_disagg().disaggregation_decode_enable_offload_kvcache:
            reason = "decode KV offload stores the whole prompt"
        elif self.enable_hisparse or retraction_needs_rebootstrap(
            self.token_to_kv_pool_allocator
        ):
            reason = "a retraction would resend the whole prompt to prefill"
        elif self.spec_algorithm.is_ngram():
            reason = "n-gram speculation matches the whole prompt"
        else:
            return None
        return f"SGLANG_PD_DECODE_COMPACT_PROMPT is not supported: {reason}"

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False):
        if not self._set_or_validate_priority(req):
            self._release_aborted_request(req)
            return
        if is_retracted:
            req.storage_prefetch_retry_attempts = 0
            req.storage_prefetch_last_match_len = None
            req.staged_prefetch_plan = None
        if self.disaggregation_mode == DisaggregationMode.NULL:
            if self._abort_on_queued_limit(req):
                self._release_aborted_request(req)
                return
            self._prefetch_kvcache(req)
            self.waiting_queue.append(req)
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefetch_kvcache(req)
            self.disagg_prefill_bootstrap_queue.add(
                req, self.model_config.num_key_value_heads
            )
            req.time_stats.set_prefill_bootstrap_queue_entry_time()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.disagg_decode_prealloc_queue.add(req, is_retracted=is_retracted)
            if not is_retracted:
                req.time_stats.set_decode_prealloc_queue_entry_time()
            else:
                # Restart the queue wait here;
                # resume_retracted_reqs() re-queues the request without stamping it.
                req.time_stats.set_wait_queue_entry_time()
        else:
            raise ValueError(f"Invalid {self.disaggregation_mode=}")

    def _reject_sampling_mask_request(self, req: Req, error_msg: str) -> None:
        """Return a sampling-mask validation error without running the model."""
        logger.error(f"{error_msg}, {req.rid=}")
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
        self.output_streamer.stream_output([req], req.return_logprob)

    def _set_or_validate_priority(self, req: Req) -> bool:
        """Set the default priority value, or abort the request based on the priority scheduling mode."""
        if self.enable_priority_scheduling and req.priority is None:
            if self.schedule_low_priority_values_first:
                req.priority = sys.maxsize
            else:
                req.priority = -sys.maxsize - 1
        elif (
            not self.enable_priority_scheduling
            and req.priority is not None
            and self.abort_on_priority_when_disabled
        ):
            abort_req = _make_abort_req(
                req,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": "Using priority is disabled for this server. Please send a new request without a priority.",
                },
            )
            req.time_stats.trace_ctx.abort(abort_info=abort_req.finished_reason)
            self.send_abort_output(abort_req, req)
            return False
        return True

    def _release_aborted_request(self, req: Req) -> None:
        """Drop the cache-side state an aborted request left behind."""
        req.release_mm_inputs_on_abort()
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        if req.session is not None and req.session.streaming:
            req.session.abort_req()

    def _abort_on_queued_limit(self, recv_req: Req) -> bool:
        """Abort an incoming or existing request if the waiting queue is full. Returns True if the incoming request is aborted."""
        if (
            self.max_queued_requests is None
            or len(self.waiting_queue) + 1 <= self.max_queued_requests
        ):
            return False

        # Reject the incoming request by default.
        req_to_abort = recv_req
        message = "The request queue is full."
        if self.enable_priority_scheduling:
            # With priority scheduling, consider aboritng an existing request based on the priority.
            # direction = 1  => smaller number = higher priority; -1 => larger number = higher priority.
            # max(...) + (direction * priority, queue_time_start) picks the least-preferred request.
            # Tie: later queue_time_start (newer) is evicted first. Preempt only if strictly better.
            direction = 1 if self.schedule_low_priority_values_first else -1
            key_fn = lambda item: (
                direction * item[1].priority,
                item[1].time_stats.wait_queue_entry_time,
            )
            idx, candidate_req = max(enumerate(self.waiting_queue), key=key_fn)
            abort_existing_req = (
                direction * recv_req.priority < direction * candidate_req.priority
            )
            if abort_existing_req:
                self._release_aborted_request(candidate_req)
                self.waiting_queue.pop(idx)
                self.beam_coordinator.retire_group(candidate_req)
                req_to_abort = candidate_req
                message = "The request is aborted by a higher priority request."

        self.send_abort_output(
            _make_abort_req(
                req_to_abort,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": message,
                },
            ),
            req_to_abort,
        )
        req_to_abort.time_stats.trace_ctx.abort(abort_info={"reason": message})
        return req_to_abort.rid == recv_req.rid

    def _poll_timeout_aborts(self) -> List[AbortReq]:
        """Emit aborts only; every rank must drop the same requests in the
        same iteration, or the extend-vs-decode decision splits and the
        collectives hang.
        """
        aborts: List[AbortReq] = []

        if (timeout_s := envs.SGLANG_REQ_WAITING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            for req in self.waiting_queue:
                entry_time = req.time_stats.wait_queue_entry_time
                if 0 < entry_time < deadline:
                    aborts.append(
                        AbortReq(
                            rid=req.rid,
                            abort_message="Request waiting timeout reached.",
                            finished_reason={
                                "type": "abort",
                                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                "message": "Request waiting timeout reached.",
                            },
                        )
                    )

        if (timeout_s := envs.SGLANG_REQ_RUNNING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            inflight_batches = self._collect_inflight_batches()
            seen_rids = set()
            for batch in inflight_batches:
                if batch is None:
                    continue
                for req in batch.reqs:
                    # Polling must not re-emit an abort awaiting result processing.
                    if (
                        req.rid in seen_rids
                        or req.finished()
                        or req.to_finish is not None
                    ):
                        continue
                    seen_rids.add(req.rid)
                    if 0 < req.time_stats.forward_entry_time < deadline:
                        aborts.append(
                            AbortReq(
                                rid=req.rid,
                                abort_message="Request running timeout reached.",
                                finished_reason={
                                    "type": "abort",
                                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                    "message": "Request running timeout reached.",
                                },
                            )
                        )

        return aborts

    def handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_embedding_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            positional_embed_overrides=recv_req.positional_embed_overrides,
            token_type_ids=recv_req.token_type_ids,
            routed_dp_rank=recv_req.routed_dp_rank,
            priority=recv_req.priority,
            dimensions=recv_req.dimensions,
            lora_id=recv_req.lora_id,
            http_worker_ipc=recv_req.http_worker_ipc,
            time_stats=recv_req.time_stats,
            return_pooled_hidden_states=recv_req.return_pooled_hidden_states,
            multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
            token_indices_to_pool=recv_req.token_indices_to_pool,
            decision_layout=recv_req.decision_layout,
        )
        req.tokenizer = self.tokenizer
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self._add_request_to_queue(req)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self._add_request_to_queue(req)
                return
            # Expand a single image token into multiple dummy tokens for receiving image embeddings
            # The `pad_input_ids_func` is model-specific and may be None for
            # embedding models or models not requiring special padding.
            # If None, `req.origin_input_ids` is expected to be correctly populated already.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )

            req.extend_image_inputs(image_inputs)
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self._add_request_to_queue(req)
                return

        # Validate prompts length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            self._add_request_to_queue(req)
            return

        # Copy more attributes
        req.logprob_start_len = -1
        self._add_request_to_queue(req)

    def handle_batch_embedding_request(
        self,
        recv_req: BatchTokenizedEmbeddingReqInput,
    ):
        """Handle optimized batch embedding request."""
        logger.debug(
            f"Processing batch embedding request with {len(recv_req)} requests"
        )

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_embedding_request(tokenized_req)

    def stash_chunked_request(self, req: Req):
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.checkpoint_disagg_prefill(req)
        else:
            checkpoint_kv_cache(req, self.tree_cache)

    def process_pending_chunked_abort(self) -> None:
        """Abort an in-flight chunked-prefill request once it is safe to do so.

        ``abort_request`` only records the target in ``_pending_chunked_abort_req``
        (tearing it down mid-iteration is unsafe). Clearing ``chunked_req`` here at
        the top of the scheduling step stops the next chunk from launching; the
        chunk already launched is drained when its result is resolved. Under overlap
        the result lands a step later, so the batch-result processors keep
        ``inflight_middle_chunks`` accounting intact and skip the aborted chunk:
        ``process_batch_result_disagg_prefill`` via its ``is_aborted`` drop, and
        ``process_batch_result_prefill`` via its chunked branch (the finished req
        is excluded from streaming and its logprob offset is still accounted).
        Mirrors ``handle_bootstrap_failure``.
        """
        req = self._pending_chunked_abort_req
        if req is None:
            return
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.
            self._pending_chunked_abort_req = None
            self.abort_request(AbortReq(rid=req.rid))
            return

        reason = req.discard_output_reason or FINISH_ABORT("Aborted")
        prepare_abort(req, reason.message, reason.status_code)
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.to_finish = None
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.clear_pending_chunk_send(req)
            req.disagg_kv_sender.abort()
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            req.pending_bootstrap = False
        self._release_aborted_request(req)
        release_kv_cache(req, self.tree_cache, checkpoint=False)

        self.chunked_req = None
        self._pending_chunked_abort_req = None
        # A client abort leaves the message to the tokenizer.
        finished_reason = req.discard_output_reason and reason.to_json()
        self.send_abort_output(
            _make_abort_req(req, finished_reason=finished_reason), req
        )
        logger.debug(f"Abort chunked prefill request. {req.rid=}")

    def _build_hisparse_decode_batch(self, reqs):
        """Build a ScheduleBatch for hisparse requests transitioning from staging to decode."""
        device = self.device

        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
        )

        req_pool_indices = [r.kv.req_pool_idx for r in reqs]
        batch.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=device
        )
        batch.req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        batch.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        # Stash last token into relay; resolve_forward_inputs will gather.
        last_tokens = torch.tensor(
            [r.output_ids[-1] for r in reqs], dtype=torch.int64, device=device
        )
        self.future_map.stash(
            batch.req_pool_indices, RelayPayload(bonus_tokens=last_tokens)
        )
        batch.input_ids = None

        if not batch.spec_algorithm.is_none():
            batch.spec_info = self.future_map.make_staged_spec_input(
                batch.req_pool_indices
            )

        if batch.return_logprob:
            batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            batch.token_ids_logprobs = [list(r.origin_input_ids) for r in reqs]

        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
            batch, self.model_config.vocab_size
        )
        # todo hisparse, maybe other info to contain for the new batch
        return batch

    def _process_hicache_events(
        self, should_retry_storage_prefetch: bool = True
    ) -> None:
        # The HiCache drain is TP-wide consensus; run it before rank-local
        # decisions (_should_defer_prefill) or ranks enter different collectives.
        if (
            self.enable_hierarchical_cache
            or get_memory().enable_flexkv
            or self.enable_unified_cache_external_linker
            or self.enable_lmcache
        ):
            self.tree_cache.check_hicache_events()
            if self.enable_hicache_storage and should_retry_storage_prefetch:
                self._process_storage_prefetch_retries()

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_batch_to_run(
        self, running_batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events()

        if self.dllm_config is not None:
            self.dllm_manager.filter_finished_reqs()

        # Merge the prefill batch into the running batch
        reqs_to_exclude = set()

        if self.dllm_config is not None and self.dllm_manager.any_staging_reqs():
            reqs_to_exclude.update(self.dllm_manager.staging_queue)
            for req in self.dllm_manager.staging_queue:
                self.finish_dllm_forward(req)

        if self.chunked_req is not None:
            # Move the chunked request out of the batch so that we can merge
            # only finished requests to running_batch.
            reqs_to_exclude.add(self.chunked_req)

            # A parked chunk (add_chunked_req hybrid-SWA early-return) leaves
            # extend_end at prefix_len: it computed no new KV, so nothing to stash.
            if self.chunked_req.extend_end > self.chunked_req.prefix_len:
                self.stash_chunked_request(self.chunked_req)

        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
            ready_reqs = self.hisparse_coordinator.collect_ready_reqs()
            if len(ready_reqs) > 0:
                new_batch = self._build_hisparse_decode_batch(ready_reqs)
                if running_batch.is_empty():
                    running_batch = new_batch
                else:
                    running_batch.merge_batch(new_batch)
                running_batch.hisparse_coordinator = self.hisparse_coordinator
            # Reset batch_is_full so the scheduler can schedule more prefills.
            running_batch.batch_is_full = False

        if (
            not self.enable_hisparse
            and last_batch
            and last_batch.forward_mode.is_extend()
        ):
            if last_batch.chunked_req is not None:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            if self.dllm_config is not None and last_batch.reqs:
                reqs_to_exclude.update(last_batch.reqs)

            # Filter batch
            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

            # Merge the new batch into the running batch. A running batch that
            # DP attention converted to extend is last_batch itself: filtered
            # in place above, nothing to merge.
            if not last_batch.is_empty() and last_batch is not running_batch:
                if running_batch.is_empty():
                    running_batch = last_batch
                else:
                    # Merge running_batch with prefill batch
                    running_batch.merge_batch(last_batch)

        # Every step, not only after a merge: overlap merges a prefill's requests
        # before its result finishes them, and update_running_batch may never run.
        running_bs = running_batch.batch_size()
        running_batch.filter_batch()
        if running_batch.batch_size() < running_bs:
            running_batch.batch_is_full = False

        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch)
        elif self._should_defer_prefill(running_batch):
            new_batch = None
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
            new_batch = prefill_plan.batch_to_run
            running_batch = prefill_plan.running_batch

        need_mlp_sync = self.require_mlp_sync
        if (
            need_mlp_sync
            and not self.spec_algorithm.is_none()
            and not envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        ):
            # NOTE: This branch makes sure prefill and decode batches will not be mixed when spec and dp-attn is enabled.
            # Before merging the new batch into running batch:
            # 1. All new batches are none -> need_mlp_sync remains true (sync is needed for decode batch).
            # 2. All new batches are some (prefill / idle) -> we do not need prepare mlp sync one more time.
            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)
            need_mlp_sync = new_batch is None

        if new_batch is not None:
            # Run prefill first if possible
            ret = new_batch
        else:
            # Run decode (skip for prefill-only batches)
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                decode_batch = self.update_running_batch(running_batch)
                ret = (
                    decode_batch
                    if decode_batch is not None and not decode_batch.is_empty()
                    else None
                )
            else:
                ret = None

        # Handle DP attention and log stats
        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
            ret, need_sync=need_mlp_sync
        )
        # Decode->extend conversion keeps a heterogeneous dp step replayable.
        # A converted running batch stays the running batch; next step it comes
        # back as last_batch and is filtered in place, not merged with itself.
        ret = self.dp_attn_adapter.maybe_convert_decode_to_extend(ret)
        self._arm_prefill_decode_interval(ret)

        # Handle ngram embedding
        ret = self.ngram_embedding_manager.prepare_for_forward(
            ret, chunked_req=self.chunked_req
        )

        if ret:
            set_schedule_time_batch(ret)

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _admit_full_reason(
        self,
        num_admitted: int,
        running_bs: int,
        beam_width: Optional[int],
        running_batch: ScheduleBatch,
        num_held_rows: int = 0,
    ) -> str:
        """pp_bubble_diag: what filled the batch. full_seq: the pp_max_micro_batch_size
        cap is the smaller budget (ties included); full_rows: the req_to_token rows are;
        full_flag: the batch was marked full before this count."""
        num = self.get_num_allocatable_reqs(
            running_bs,
            beam_width,
            running_batch=running_batch,
            num_held_rows=num_held_rows,
        )
        if num_admitted < num:
            return "full_flag"
        if get_parallel().pp_max_micro_batch_size - running_bs <= num:
            return "full_seq"
        return "full_rows"

    def _admit_add_reason(self, res: AddReqResult, added: bool, adder) -> str:
        """pp_bubble_diag: the add_one_req verdict that ended the loop. added: the
        candidate went in, and the verdict is the budget left after it."""
        if res == AddReqResult.NO_TOKEN:
            return "kv_after" if added else "kv"
        if added:
            return "budget"
        if adder.new_chunked_req is not None:
            return "chunk_second"
        if self.chunked_req is not None:
            return "chunk_one"
        return "other"

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: Optional[int] = None,
        running_batch: Optional[ScheduleBatch] = None,
        num_held_rows: int = 0,
    ) -> int:
        pp_budget = get_parallel().pp_max_micro_batch_size - running_bs
        # Rows the counted requests may occupy: the free rows, plus the rows that
        # counted requests already hold (a continuing chunk, a session borrow),
        # minus the rows promised to beam members.
        active_batch = running_batch or self.running_batch
        row_budget = max(
            self.req_to_token_pool.available_size()
            + num_held_rows
            - self.beam_coordinator.pending_member_rows(active_batch),
            0,
        )
        res = min(pp_budget, row_budget)
        if beam_width is not None:
            # A beam candidate owns beam_width rows once decoding.
            res = min(res, row_budget // beam_width)

        return res

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        prefill_delayer_single_pass = None
        if self.prefill_delayer:
            # Get max usage across all pools for prefill delay decision
            max_pool_usage = (
                self.pool_stats_observer.get_pool_stats().get_max_pool_usage()
            )
            prefill_delayer_single_pass = PrefillDelayerSinglePassExecutor(
                self.prefill_delayer, token_usage=max_pool_usage
            )

        skips = self._prefill_skip_log
        if skips is not None:
            self._prefill_skip_begin(skips)
        ret, running_batch = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            running_batch=running_batch,
        )
        if skips is not None:
            skips.end_pass(ret)

        if self.prefill_delayer:
            observed_prefill_bs = prefill_delayer_single_pass.finalize(
                actual_prefill_bs=ret.batch_size() if ret is not None else 0
            )
            if observed_prefill_bs > 0:
                self.max_prefill_bs = self.prefill_bs_tracker.observe_attempt(
                    observed_prefill_bs
                )

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _new_prefill_adder(
        self,
        running_batch: ScheduleBatch,
        chunked_prefill_size: Optional[int],
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
    ) -> PrefillAdder:
        # Get BLOCK_M from the backend for tile-budget admission logic
        attn_backend = self.tp_worker.model_runner.attn_backend
        if hasattr(attn_backend, "extend_attention_block_m"):
            prefill_tile_block_m = attn_backend.extend_attention_block_m
        else:
            prefill_tile_block_m = 64  # Fallback for non-Triton backends
        return self.get_prefill_adder_class()(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            chunked_prefill_size,
            len(running_batch.reqs) if self.is_mixed_chunk else 0,
            self.priority_scheduling_preemption_threshold,
            max_prefill_bs=int(self.max_prefill_bs),
            max_running_requests=self.max_running_requests,
            prefill_max_requests=get_schedule().prefill_max_requests,
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            dllm_config=self.dllm_config,
            waiting_queue_len=len(self.waiting_queue),
            prefill_tile_block_m=prefill_tile_block_m,
        )

    def _get_new_batch_prefill_raw(
        self,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
        running_batch: ScheduleBatch,
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        diag = pp_bubble_diag.get()
        skips = self._prefill_skip_log
        # Check if the grammar is ready in the grammar queue
        if self.grammar_manager.has_waiting_grammars():
            ready_grammar_requests = self.grammar_manager.get_ready_grammar_requests()
            for req in ready_grammar_requests:
                self._add_request_to_queue(req)

        if self._pp_admit_replaying:
            return self._pp_admit_replay(running_batch)

        if self.enable_priority_preemption or self.is_hybrid_swa:
            # Reset batch_is_full to try preemption with a prefill adder.
            running_batch.batch_is_full = False
        if running_batch.is_empty():
            # An empty batch has no request left to leave, and only a leaving
            # request clears the flag elsewhere, so admission would stay shut.
            running_batch.batch_is_full = False

        if (
            running_batch.batch_is_full or len(self.waiting_queue) == 0
        ) and self.chunked_req is None:
            if diag is not None:
                diag.note_admit_stop(
                    "pre_full" if running_batch.batch_is_full else "pre_empty", 0
                )
            if skips is not None:
                skips.stop(self.waiting_queue, "batch_full", 0)
            return None, running_batch

        running_bs = len(running_batch.reqs)
        # Skipped during a chunked prefill: that pass must proceed regardless.
        if (
            self.min_free_slots_delayer is not None
            and self.chunked_req is None
            and self.min_free_slots_delayer.should_delay(
                running_bs=running_bs,
                num_allocatable_reqs=self.get_num_allocatable_reqs(
                    running_bs, running_batch=running_batch
                ),
            )
        ):
            if diag is not None:
                diag.note_admit_stop("pre_delay", 0)
            if skips is not None:
                skips.stop(self.waiting_queue, "delay", 0)
            return None, running_batch

        # A chunked request skips this check: it keeps its req_to_token row across
        # chunks, and under PP it (or a dllm request) may finish in another
        # microbatch, so holding it back here would leak its memory.
        if (
            self.get_num_allocatable_reqs(running_bs, running_batch=running_batch) <= 0
            and self.chunked_req is None
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            if diag is not None:
                # Rows never go below 0, so a spent seq cap is the smaller budget.
                diag.note_admit_stop(
                    "pre_full_seq"
                    if get_parallel().pp_max_micro_batch_size <= running_bs
                    else "pre_full_rows",
                    0,
                )
            if skips is not None:
                skips.stop(
                    self.waiting_queue,
                    (
                        "micro_batch"
                        if get_parallel().pp_max_micro_batch_size <= running_bs
                        else "req_rows"
                    ),
                    0,
                )
            return None, running_batch

        # Get priority queue
        with pp_bubble_diag.admit_sub("admit_priority"):
            self.policy.calc_priority(
                self.waiting_queue,
                running_batch,
                processed_tokens=self.processed_tokens_counter,
                bootstrap_queue=(
                    self.disagg_prefill_bootstrap_queue.queue
                    if self.disagg_prefill_bootstrap_queue is not None
                    else []
                ),
                chunked_req=self.chunked_req,
            )

        if TEST_RETRACT and running_bs > TEST_RETRACT_NO_PREFILL_BS:
            # If we are testing retraction and the running batch size exceeds
            # TEST_RETRACT_NO_PREFILL_BS, we skip the prefill to keep the requests
            # in the waiting queue.
            if skips is not None:
                skips.stop(self.waiting_queue, "test_retract", 0)
            return None, running_batch

        # Determine chunked_prefill_size for this batch
        chunked_prefill_size = self.chunked_prefill_size
        if self.chunked_req is not None and self.dynamic_chunk_sizer is not None:
            history_len = self.chunked_req.prefix_len
            dynamic_size = self.dynamic_chunk_sizer.predict(history_len)
            if dynamic_size is not None:
                chunked_prefill_size = dynamic_size
        pp_full_chunk = None
        if self.pp_min_chunked_prefill_size is not None:
            pp_full_chunk = chunked_prefill_size
            chunked_prefill_size = self._pp_chunk_size_for_pending(chunked_prefill_size)

        if self._pp_admit_rec:
            self._pp_admit_cap0 = self._pp_admit_caps()
        with pp_bubble_diag.admit_sub("admit_adder"):
            adder = self._new_prefill_adder(
                running_batch, chunked_prefill_size, prefill_delayer_single_pass
            )

        # Restored if the built batch turns out not to fit (see below).
        prior_chunked_req = self.chunked_req
        prior_chunk_end = None
        if self.chunked_req is not None:
            with pp_bubble_diag.admit_sub("admit_chunk"):
                prior_chunk_end = self.chunked_req.extend_end
                self.chunked_req.init_next_round_input()
                adder.chunked_req_limit = self.policy.shortest_prefill_chunk_limit(
                    self.chunked_req,
                    self._spf_reserve_queue(),
                    adder.rem_chunk_tokens or 0,
                    self.page_size,
                    adder=adder,
                )
                self.chunked_req = adder.add_chunked_req(self.chunked_req)

        if self.enable_lora:
            running_loras = {
                req.lora_id for req in running_batch.reqs if not req.finished()
            }
            # Account for LoRAs that are already loaded in the adder, such as chunked requests
            running_loras.update(req.lora_id for req in adder.can_run_list)

            if self.lora_drainer:
                self.lora_drainer.update_draining_state(
                    self.waiting_queue,
                    running_batch.reqs,
                )

        mamba_allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
        if mamba_allocator is not None:
            mamba_allocator.alloc_group_begin(len(self.waiting_queue))
        # SGLANG_PD_PREFILL_STATE_SLOT_GATE: the match takes a hit's state slot, so the
        # static pool's slot budget gates the match and pays for that slot.
        state_gate = (
            envs.SGLANG_PD_PREFILL_STATE_SLOT_GATE.get()
            and adder.rem_state_slots is not None
        )
        buffer_pipeline = self.tree_cache.buffer_pipeline
        # #44823 (gated): a parked chunk found no budget in this pass. Admit no
        # one ahead of it, so no batch carries a chunked request it does not run.
        chunk_parked = False
        if park_chunked_prefill_enabled():
            chunk_parked = (
                self.chunked_req is not None
                and self.chunked_req not in adder.can_run_list
            )
            self._k31_note_chunk_park(chunk_parked, adder)
        spf_held_now = (
            set()
            if _SPF_RESERVE_SKIP_PREFETCHING
            and (self.enable_hicache_storage or self.enable_lmcache)
            else None
        )
        decode_left = decode_real = None
        if self._decode_credits is not None:
            decode_left = self._pp_pd_decode_left()
            if self._pp_ready_on_room:
                decode_real = self._pp_pd_decode_real(decode_left)
        # Only budget slots here. PP reserves them for the final batch in
        # _pp_pd_note_admitted, after all admission rollbacks.
        metadata_left = (
            self.req_to_metadata_buffer_idx_allocator.available_size()
            if self._pp_ready_at_admit
            else None
        )
        # PP0 of a replayed PP loop: every request matched below, for the relay.
        matched = [] if self._pp_admit_rec else None
        fill_stop = "exhausted"  # what ended the scan (note_prefill_fill)
        # Get requests from the waiting queue to a new prefill batch
        for req in self.waiting_queue:
            # A spent pass budget admits no one, even before the first
            # candidate: the resumed chunk or mixed decode rows can spend it.
            if chunk_parked or adder.budget_state() == AddReqResult.OTHER:
                fill_stop = "parked" if chunk_parked else "budget"
                if diag is not None:
                    # The stop's queue position, read only with the diag on.
                    diag.note_admit_stop(
                        "parked" if chunk_parked else "budget",
                        self.waiting_queue.index(req) + 1,
                    )
                if skips is not None:
                    skips.stop(
                        self.waiting_queue,
                        "chunk_parked" if chunk_parked else "budget_spent",
                        self.waiting_queue.index(req),
                    )
                break
            decode_room = None
            if decode_real is not None and not req.disagg_admit_noted:
                req.disagg_ready_now = False
            if (
                decode_left is not None
                and req.pending_bootstrap
                and not req.disagg_admit_noted
            ):
                # SGLANG_PD_DECODE_HEADROOM: decode allocates this request on its DP when
                # it is admitted; one that does not fit waits here, holding nothing.
                decode_room = self._pp_pd_decode_room(req, decode_left)
                if decode_room is None:
                    if diag is not None:
                        diag.admit_skip["headroom"] += 1
                    if skips is not None:
                        skips.decode_skip(req, self._decode_credits)
                    continue
            needs_metadata = metadata_left is not None and req.metadata_buffer_index < 0
            if needs_metadata and metadata_left == 0:
                # Later waiters may already own a slot, e.g. a bound sender.
                self._pp_meta_skips += 1
                if diag is not None:
                    diag.admit_skip["metadata"] += 1
                if skips is not None:
                    skips.skip_req(req, "p_meta_slots")
                continue
            if self.enable_lora and not self.can_schedule_lora_req(req, running_loras):
                if diag is not None:
                    diag.admit_skip["lora"] += 1
                if skips is not None:
                    skips.skip_req(req, "lora")
                continue

            # A forward batch runs one pooling mode, so setwise readout requests
            # (token_indices_to_pool) cannot share a batch with last-token ones.
            # Admit only the first request's mode; the other stays queued.
            if adder.can_run_list and (
                (req.token_indices_to_pool is not None)
                != (adder.can_run_list[0].token_indices_to_pool is not None)
            ):
                if diag is not None:
                    diag.admit_skip["pool_mode"] += 1
                if skips is not None:
                    skips.skip_req(req, "pool_mode")
                continue

            running_bs = len(running_batch.reqs)
            candidate_beam_width = (
                req.beam_group.beam_width if req.beam_group is not None else None
            )
            num_held_rows = sum(r.kv.holds_kv for r in adder.can_run_list)
            if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                running_bs,
                candidate_beam_width,
                running_batch=running_batch,
                num_held_rows=num_held_rows,
            ):
                running_batch.batch_is_full = True

            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req
                ):
                    fill_stop = "rows"
                    if diag is not None:
                        diag.note_admit_stop(
                            self._admit_full_reason(
                                len(adder.can_run_list),
                                running_bs,
                                candidate_beam_width,
                                running_batch,
                                num_held_rows,
                            ),
                            self.waiting_queue.index(req) + 1,
                        )
                    if skips is not None:
                        skips.stop(
                            self.waiting_queue,
                            PREFILL_SKIP_FULL_REASON[
                                self._admit_full_reason(
                                    len(adder.can_run_list),
                                    running_bs,
                                    candidate_beam_width,
                                    running_batch,
                                    num_held_rows,
                                )
                            ],
                            self.waiting_queue.index(req),
                        )
                    break

            # An external cache linker (a plugin's) answers here too: a request
            # waits for its linker's plan before its prefix is matched.
            if (
                self.enable_hicache_storage
                or self.enable_lmcache
                or self.enable_unified_cache_external_linker
            ):
                with pp_bubble_diag.admit_sub("admit_prefetch"):
                    prefetch_done = self.tree_cache.check_prefetch_progress(
                        req.cache_request_handle
                    )
                req.time_stats.observe_storage_prefetch_ready(prefetch_done)
                if not prefetch_done:
                    if spf_held_now is not None:
                        spf_held_now.add(req.rid)
                    if diag is not None:
                        diag.admit_skip["prefetch"] += 1
                        if self.enable_hicache_storage:
                            diag.note_skip(
                                self.tree_cache.prefetch_skip_reason(
                                    req.cache_request_handle
                                )
                            )
                    if skips is not None:
                        skips.skip_req(req, "prefetch")
                    # skip staging requests that are ongoing prefetch
                    continue
                # Pop the L3-loaded span. Unified cache exposes its absolute
                # start so cache-mode L2/L3 attribution survives L3-tail eviction.
                with pp_bubble_diag.admit_sub("admit_prefetch"):
                    loaded_tokens, loaded_start = (
                        self.tree_cache.pop_prefetch_loaded_span(
                            req.cache_request_handle
                        )
                    )
                if loaded_tokens > 0:
                    req.storage_hit_length = loaded_tokens
                    req.storage_hit_start = loaded_start
                    # Cache-mode host memory is a resident L2 tier. Buffer mode
                    # marks the staged span below once it is surfaced.
                    req.host_hit_is_storage = False

            cow_taken = held = False
            if state_gate:
                if adder.rem_state_slots < state_slots_needed(req, adder._state_track_slots, 0):
                    fill_stop = "state"
                    if diag is not None:
                        diag.note_admit_stop("state", self.waiting_queue.index(req) + 1)
                    if skips is not None:
                        skips.stop(self.waiting_queue, "p_mamba_full", self.waiting_queue.index(req))
                    break
                held = req.kv.holds_mamba
            with pp_bubble_diag.admit_sub("admit_match"):
                req.init_next_round_input(self.tree_cache)
            if state_gate and not held and req.kv.holds_mamba:
                # add_one_req reads holds_mamba after the match and counts only the rest.
                cow_taken = True
                adder.rem_state_slots -= 1
            if matched is not None:
                matched.append(req)
            if pp_full_chunk is not None:
                chunked_prefill_size = self._pp_restore_full_chunk(
                    req, adder, chunked_prefill_size, pp_full_chunk
                )
            if self.enable_hicache_storage:
                with pp_bubble_diag.admit_sub("admit_reissue"):
                    reissued = self._prefetch_after_device_hit_loss(req)
                if reissued:
                    self._revert_unadmitted_mamba(req)
                    if cow_taken:
                        adder.rem_state_slots += 1
                    if diag is not None:
                        diag.admit_skip["reissue"] += 1
                    if skips is not None:
                        skips.skip_req(req, "reissue")
                    continue
            if self.enable_hicache_storage and buffer_pipeline is not None:
                staging_ready = buffer_pipeline.prepare_staged_prefetch(req)
                req.time_stats.observe_storage_staging_ready(staging_ready)
                if not staging_ready:
                    self._revert_unadmitted_mamba(req)
                    if cow_taken:
                        adder.rem_state_slots += 1
                    if diag is not None:
                        diag.admit_skip["staging"] += 1
                    if skips is not None:
                        skips.skip_req(req, "staging")
                    continue
            with pp_bubble_diag.admit_sub("admit_add"):
                res = adder.add_one_req(
                    req,
                    has_chunked_req=(self.chunked_req is not None),
                    truncation_align_size=self.truncation_align_size,
                )

            if self.enable_lora:
                running_loras.add(req.lora_id)

            added = bool(adder.can_run_list) and req is adder.can_run_list[-1]
            if needs_metadata and added:
                metadata_left -= 1
            if decode_room is not None:
                self._pp_pd_note_charge(req, decode_room)
                if decode_real is not None:
                    req.disagg_ready_now = self._pp_pd_ready_now(
                        req, decode_room, decode_real
                    )
                credit_spend(decode_room, req.bootstrap_room, admission_tokens(req))
            if res != AddReqResult.CONTINUE:
                if res == AddReqResult.NO_TOKEN:
                    # Set batch_is_full after making sure there are requests that can be served
                    running_batch.batch_is_full = len(adder.can_run_list) > 0 or (
                        not running_batch.is_empty()
                    )
                # revert matched mamba idx to avoid memory leak, if req is not added.
                # Only free if the slot was freshly allocated in this batch (not
                # pre-existing from a session). Session-held slots have their own
                # lifecycle and freeing them here causes double-free.
                if not added:
                    self._revert_unadmitted_mamba(req)
                fill_stop = self._admit_add_reason(res, added, adder)
                if diag is not None:
                    diag.note_admit_stop(
                        self._admit_add_reason(res, added, adder),
                        self.waiting_queue.index(req) + 1,
                    )
                if skips is not None:
                    skips.refused(
                        self.waiting_queue, req, added, res == AddReqResult.NO_TOKEN, adder
                    )
                break
        else:
            # The queue ran out.
            if diag is not None:
                diag.note_admit_stop("exhausted", len(self.waiting_queue))

        if mamba_allocator is not None:
            mamba_allocator.alloc_group_end()
        # Before the PP admit word and the KV shortfall check read the chunk's end.
        if self.chunked_req is not None and envs.SGLANG_K31_PF_SPF_TOPUP.get():
            self.chunked_req = adder.top_up_chunked_req(self.chunked_req)
        if envs.SGLANG_K31_PF_SPF_TOPUP.get() or envs.SGLANG_K31_PF_BRANCH_CUT_KEPT.get():
            note_prefill_fill(
                adder,
                fill_stop,
                self.chunked_prefill_size,
                len(self.waiting_queue)
                - sum(r is not prior_chunked_req for r in adder.can_run_list),
            )
        if spf_held_now is not None:
            self._spf_prefetch_held = spf_held_now
        word = (
            None
            if matched is None
            else self._pp_admit_note(adder, matched, prior_chunked_req)
        )

        # Update waiting queue
        can_run_list: List[Req] = adder.can_run_list
        if len(can_run_list) == 0:
            if diag is not None:
                diag.admit_nobatch["empty"] += 1
            # Preemption already released these requests; requeue them even
            # though the request they made room for was not admitted.
            for req in adder.preempt_list:
                self._add_request_to_queue(req)
            return None, running_batch

        admitted = (
            list(can_run_list) if word is not None or skips is not None else None
        )
        with pp_bubble_diag.admit_sub("admit_shortfall"):
            kv_shortfall = self._prefill_kv_shortfall(can_run_list, prior_chunked_req)
            if kv_shortfall > 0:
                self._defer_unallocatable_prefill(
                    adder, prior_chunked_req, prior_chunk_end
                )
            mamba_none_left = kv_shortfall <= 0 and self._defer_mamba_short_prefill(adder)
        if skips is not None:
            kept = () if kv_shortfall > 0 else set(can_run_list)
            skips.defer(
                [r for r in admitted if r not in kept],
                "p_kv_shortfall" if kv_shortfall > 0 else "p_mamba_short",
            )
        if word is not None:
            word.kv_deferred = kv_shortfall > 0
            kept = set(can_run_list)
            word.deferred = [r.rid for r in admitted if r not in kept]
            word.fork_skip = adder.fork_skipped
        if kv_shortfall > 0:
            if diag is not None:
                diag.admit_nobatch["kv_shortfall"] += 1
            return None, running_batch
        if mamba_none_left:
            if diag is not None:
                diag.admit_nobatch["mamba_short"] += 1
            return None, running_batch
        if word is not None:
            word.cap1 = self._pp_admit_caps()
        return self._commit_new_batch_prefill(adder, running_batch)

    def _commit_new_batch_prefill(
        self, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        """The admitted requests leave the queue and become the new prefill batch."""
        can_run_list: List[Req] = adder.can_run_list
        can_run_set = set(can_run_list)
        retries = self.tree_cache.storage_prefetch_retries
        if self.enable_hicache_storage and retries is not None:
            for req in can_run_list:
                retries.cancel(req.rid)
            l3_outcome = getattr(self.tree_cache, "_k31_l3_out", None)
            if l3_outcome is not None:
                for req in can_run_list:
                    l3_outcome.safe_admit(req)
        self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]
        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

        if adder.new_chunked_req is not None:
            # Update chunked prefill
            assert self.chunked_req is None
            self.chunked_req = adder.new_chunked_req

        if self.chunked_req is not None:
            self.chunked_req.inflight_middle_chunks += 1

        set_time_batch(can_run_list, "set_forward_entry_time")

        # Create a new batch
        with pp_bubble_diag.admit_sub("admit_init"):
            new_batch = ScheduleBatch.init_new(
                can_run_list,
                self.req_to_token_pool,
                self.token_to_kv_pool_allocator,
                self.tree_cache,
                self.model_config,
                self.enable_overlap,
                self.spec_algorithm,
                chunked_req=self.chunked_req,
            )

        new_batch.contains_last_prefill_chunk = (
            self.chunked_req is None or len(can_run_list) != 1
        )
        new_batch.hisparse_coordinator = self.hisparse_coordinator

        if self.enable_hierarchical_cache or self.enable_unified_cache_external_linker:
            # todo (zhiqiang): disable cuda graph execution if hicache loading triggered
            with pp_bubble_diag.admit_sub("admit_load_issue"):
                new_batch.hicache_consumer_index = (
                    self.tree_cache.ready_to_load_host_cache()
                )

        with pp_bubble_diag.admit_sub("admit_alloc"):
            new_batch.prepare_for_extend()

        if self.tp_worker.model_runner.prefill_aware_swa:
            for req in can_run_list:
                req.kv.swa_evict_floor = req.extend_end

        # Record prefill stats for logging after forward.
        with pp_bubble_diag.admit_sub("admit_stats"):
            new_batch.prefill_stats = PrefillStats.from_adder(
                adder,
                running_batch.reqs,
                self.enable_priority_scheduling,
                num_pending_tokens=self.load_inquirer._get_num_pending_tokens(
                    chunk_deduct=(
                        self.chunked_req.extend_len if self.chunked_req is not None else 0
                    ),
                ),
            )

        # Mixed-style chunked prefill
        if (
            self.is_mixed_chunk
            and not running_batch.is_empty()
            and not (new_batch.return_logprob or running_batch.return_logprob)
            # mix_with_running cats input_ids but not input_embeds — shapes would mismatch
            and new_batch.input_embeds is None
            # Beam member rows are not supported inside a mixed extend batch.
            and all(r.beam_group is None for r in running_batch.reqs)
        ):
            # TODO (lianmin): support return_logprob + mixed chunked prefill
            finishing_reqs = self._reqs_finishing_inflight(running_batch)
            running_batch.filter_batch(reqs_to_exclude=finishing_reqs)
            if finishing_reqs:
                running_batch.batch_is_full = False
            # The prefill admitted above may leave no KV room for the decode
            # rows. They then sit out this step and decode on the next decode
            # step, which fits them; a mixed step does not retract them.
            if not running_batch.is_empty() and running_batch.check_decode_mem():
                running_batch.prepare_for_decode()
                new_batch.mix_with_running(running_batch)
                new_batch.decoding_reqs = running_batch.reqs
                if not self.enable_overlap and not self.spec_algorithm.is_none():
                    # Non-overlap spec never writes the relay; stash the
                    # tails' pending tokens for the mixed input resolve.
                    last_tokens = torch.tensor(
                        [r.output_ids[-1] for r in running_batch.reqs],
                        dtype=torch.int64,
                        device=self.device,
                    )
                    self.future_map.stash_bonus_tokens(
                        running_batch.req_pool_indices, last_tokens
                    )
                running_batch = ScheduleBatch(
                    reqs=[], batch_is_full=running_batch.batch_is_full
                )
        else:
            new_batch.decoding_reqs = None

        return new_batch, running_batch

    def can_schedule_lora_req(
        self, req: Req, running_loras: set[Optional[str]]
    ) -> bool:
        """
        Check if a LoRA request can be scheduled.

        This method checks two conditions:
        1. The drainer allows scheduling (based on draining state)
        2. The LoRA adapter can be loaded (either already running or can be added)
        """
        if self.lora_drainer and not self.lora_drainer.can_schedule(req):
            return False

        if req.lora_id in running_loras:
            return True

        if self.enable_lora_overlap_loading:
            # For overlapping loading of LoRA weights with computation, we will load each
            # adapter one at a time, as opposed to loading them in one batch
            return self.lora_overlap_loader.try_overlap_load_lora(
                req.lora_id, running_loras
            )
        else:
            new_lora_set = {req.lora_id} | running_loras
            return self.tp_worker.model_runner.lora_manager.validate_lora_batch(
                new_lora_set
            )

    def _reqs_finishing_inflight(self, batch: ScheduleBatch) -> List[Req]:
        """Requests whose queued result commits their last output by length."""
        if not self.enable_skip_finishing_decode or not self.result_queue:
            return []
        # At scheduling time the overlap loop has processed every result but the last.
        assert len(self.result_queue) == 1
        queued_reqs = set(self.result_queue[0][0].reqs)
        return [
            req
            for req in batch.reqs
            if req in queued_reqs
            and req.beam_group is None
            and req.next_output_finishes_by_length()
        ]

    def update_running_batch(self, batch: ScheduleBatch) -> Optional[ScheduleBatch]:
        """Update the running decoding batch in place; None skips decode this step."""
        initial_bs = batch.batch_size()

        finishing_reqs = self._reqs_finishing_inflight(batch)
        batch.filter_batch(reqs_to_exclude=finishing_reqs)
        if batch.is_empty():
            batch.batch_is_full = False
            return batch

        kv_full_retract_flag = not batch.check_decode_mem()
        if kv_full_retract_flag and finishing_reqs:
            # The queued result frees the finishing requests' KV at the end of
            # this step; decode the rest next step instead of retracting them.
            batch.batch_is_full = False
            return None

        # Check if decode out of memory
        if kv_full_retract_flag or (
            TEST_RETRACT and self.forward_ct % TEST_RETRACT_INTERVAL == 0
        ):
            if self.decode_offload_manager is not None:
                # Pending offload copies may still read the device KV that retraction frees.
                self.decode_offload_manager.drain_before_retraction()
            old_available_tokens = self.token_to_kv_pool_allocator.available_size()
            old_ratio = self.new_token_ratio_tracker.current
            mamba_allocator = getattr(
                self.tree_cache.req_to_token_pool, "mamba_allocator", None
            )
            old_mamba_available = (
                mamba_allocator.available_size()
                if mamba_allocator is not None
                else None
            )
            retracted_reqs, new_token_ratio, reqs_to_abort = batch.retract_decode()
            new_available_tokens = self.token_to_kv_pool_allocator.available_size()
            new_token_gained = new_available_tokens - old_available_tokens
            mamba_num_gained = (
                mamba_allocator.available_size() - old_mamba_available
                if mamba_allocator is not None
                else None
            )

            self.metrics_reporter.num_retracted_reqs = len(retracted_reqs)
            if self.metrics_reporter.enable_metrics and len(retracted_reqs) > 0:
                self.metrics_reporter.metrics_collector.increment_retracted_reqs(
                    num_retracted_reqs=len(retracted_reqs),
                    num_retracted_input_tokens=sum(
                        len(r.origin_input_ids) for r in retracted_reqs
                    ),
                    num_retracted_output_tokens=sum(
                        len(r.output_ids) for r in retracted_reqs
                    ),
                )
            self.new_token_ratio_tracker.current = new_token_ratio
            for req in reqs_to_abort:
                abort_reason: FINISH_ABORT = req.to_finish
                self.send_abort_output(
                    _make_abort_req(req, finished_reason=abort_reason.to_json()),
                    req,
                )
            for req in reqs_to_abort:
                # Member rows were freed inside retract_decode; the group only
                # has to leave the live set.
                self.beam_coordinator.retire_group(req)

            msg_prefix = (
                "KV cache pool is full. Retract requests. "
                if kv_full_retract_flag
                else "Testing retraction. "
            )
            msg_details = f"#retracted_reqs: {len(retracted_reqs)}, #new_tokens_gained: {new_token_gained}"
            if mamba_num_gained is not None:
                msg_details += f", #mamba_num_gained: {mamba_num_gained}"
            if kv_full_retract_flag:
                msg_details += (
                    f", #new_token_ratio: {old_ratio:.4f} -> {new_token_ratio:.4f}"
                )
            logger.warning(msg_prefix + msg_details)

            for req in retracted_reqs:
                self._add_request_to_queue(req, is_retracted=True)
        else:
            self.new_token_ratio_tracker.decay_step()

        if batch.batch_size() < initial_bs:
            batch.batch_is_full = False

        if batch.is_empty():
            return batch

        # Update batch tensors
        batch.prepare_for_decode()
        return batch

    def record_batch_in_overlap(self, batch: ScheduleBatch):
        # FIXME(lsyin): hacky way to keep a reference to avoid GPU tensors being freed by torch GC
        # NOTE: More Reliable: record all tensors into the forward stream
        # NOTE: - for all future tensors, we shall always read from future map
        #       - for all non-future tensors (produced only by schedule stream),
        #       we shall keep its reference not being release during all the forwarding pass
        # Snapshot all fields: spec V2 rebinds seq_lens / spec_info mid-forward.
        attr_snapshot = [
            getattr(batch, f.name, None) for f in dataclasses.fields(batch)
        ]
        self.batch_record_ct = (self.batch_record_ct + 1) % 2
        # List (not tuple) so that workers can register additional refs via
        # GenerationBatchResult.extra_keep_alive_refs after forward returns.
        self.batch_record_buf[self.batch_record_ct] = [batch, attr_snapshot]

    @contextmanager
    def _forward_isolation(self, batch: ScheduleBatch, *, overlap: bool):
        """Make SB transactional across one forward (overlap and non-overlap).

        1. Snapshot SB fields so V2's mid-forward mutations (forward_mode /
           input_ids / seq_lens / spec_info / ...) can be undone. V1 / non-spec
           only need sampling_info restored - V1 carries spec_info forward as
           next-iter draft input.
        2. Substitute sampling_info with a forward-only copy (orchestrator=None,
           shares the pre-accumulated penalty buffer) so V2's multiple init_new
           calls don't double-accumulate penalties.
        3. (overlap=True only) Pin (batch, snapshot) into batch_record_buf
           for 2 iters so GPU tensors in the snapshot survive the caching
           allocator past the forward stream. Must run AFTER the sampling_info
           swap so the forward-only copy gets pinned. The non-overlap (sync) path
           runs on a single stream and doesn't allocate batch_record_buf, so it
           passes overlap=False.
        """
        # 1. snapshot
        snapshot_v2_full = not batch.spec_algorithm.is_none()
        sched_snapshot = (
            {f.name: getattr(batch, f.name) for f in dataclasses.fields(batch)}
            if snapshot_v2_full
            else None
        )
        sched_sampling_info = batch.sampling_info

        # 2. sampling_info substitute
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()

        # 3. pin for 2-iter tensor lifetime (overlap path only)
        if overlap:
            self.record_batch_in_overlap(batch)

        try:
            yield
        finally:
            if snapshot_v2_full:
                for name, value in sched_snapshot.items():
                    setattr(batch, name, value)
            else:
                batch.sampling_info = sched_sampling_info

    def _pmicro_hoststat(self, batch: ScheduleBatch) -> None:
        """p-micro rig: counters since the previous launch; per-op timings every 60 s."""
        pmicro_hoststats.poll_d2h()
        logger.info(
            pmicro_hoststats.take_launch_line(
                batch.forward_iter,
                self.tree_cache.cache_controller.mem_pool_host.available_size(),
            )
        )
        ops_line = pmicro_hoststats.take_ops_line(time.perf_counter())
        if ops_line is not None:
            logger.info(ops_line)

    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
    def run_batch(
        self,
        batch: ScheduleBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:
        """Run a batch."""
        self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        if self.gc_freezer is not None:
            self.gc_freezer.on_batch(self.forward_ct)
        if pmicro_hoststats.ON and self.enable_hierarchical_cache:
            self._pmicro_hoststat(batch)
        batch.launch_ts = time.monotonic()
        is_split_prefill = batch.forward_mode.is_split_prefill()
        if not is_split_prefill or batch.split_index == 0:
            batch.after_idle_gap = self._sched_idled
            if is_split_prefill:
                batch.split_prefill_start = (batch.forward_iter, batch.launch_ts)
        self._sched_idled = False

        # Accumulate the prefill-token counter used by the HRRN scheduling policy. Decode / prebuilt batches contribute 0.
        if batch.extend_num_tokens:
            self.processed_tokens_counter += batch.extend_num_tokens

        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.on_run_batch(batch)

        # Whether to run the profiler
        self.profiler_manager._profile_batch_predicate(batch)
        if self.forward_sleep_time is not None:
            logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
            time.sleep(self.forward_sleep_time)

        # Place holder handling for pd-disagg decode event loop
        if batch.forward_mode.is_prebuilt():
            return self._run_batch_prebuilt(batch)

        # PD prefill: early-send cached prefix KV, overlapping the suffix forward.
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # A load-back submitted in this build may still be writing pages that a
            # later request matched as device prefix; don't early-send them (#44070).
            load_pending = batch.hicache_consumer_index >= 0
            for req in batch.reqs:
                self.maybe_send_cached_prefix_chunk(req, allow_send=not load_pending)

        # Run forward
        if self.is_generation:
            if self.enable_overlap:
                # Self-gates on batch.spec_info.future_indices; non-spec_v2
                # no-ops (ForwardBatch.init_new lazily computes the sum).
                gpu_only_lens = (
                    _is_hip
                    and self._confidence_budget_prepare is None
                    and not getattr(self.future_map, "needs_cpu_seq_lens", True)
                )
                if not gpu_only_lens:
                    self.future_map.resolve_seq_lens_cpu(batch)
                if self._confidence_budget_prepare is not None:
                    self._confidence_budget_prepare(batch, self.future_map)

                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    if self._hicache_fence_controller is not None:
                        self._hicache_fence_controller.record_forward_start(
                            self.forward_stream.record_event()
                        )
                    if gpu_only_lens:
                        # publish_ready was recorded on forward_stream: stream order
                        # fences the gather, no host sync / event wait needed.
                        self.future_map.resolve_seq_lens_cpu(batch, stream_ordered=True)
                    # resolve consumes SB staging (prefill_input_ids_cpu /
                    # mix_running_indices). Run OUTSIDE isolation so the
                    # snapshot captures the post-consume state — restoring
                    # post-forward must not un-consume staging.
                    resolve_forward_inputs(batch, self.future_map)

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices

                        # Spec_v2 fires on_publish mid-worker (between verify and
                        # draft_extend) so schedule prep can overlap with draft_extend.
                        # Non-spec has no later work — scheduler publishes after return.
                        fwd_kwargs = {}
                        if not batch.spec_algorithm.is_none():
                            fwd_kwargs["on_publish"] = partial(
                                self.future_map.publish, future_indices
                            )
                            # Grammar-overlap-capable workers advance the grammar FSM
                            # inside verify() before building the bitmask; hand them the
                            # barrier that resolves the previous batch's committed
                            # tokens (overlapping the target forward).
                            if batch.spec_algorithm.supports_grammar_overlap():
                                fwd_kwargs["grammar_barrier"] = (
                                    self._advance_pending_grammar
                                )

                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        if batch.spec_algorithm.is_none():
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
                        # Park any refs the worker wants kept alive 2 iters
                        # (cross-stream tensor lifetime; pinned in the same
                        # ring slot as the SB attr snapshot).
                        if batch_result.extra_keep_alive_refs:
                            self.batch_record_buf[self.batch_record_ct].extend(
                                batch_result.extra_keep_alive_refs
                            )
                        if self.enable_unified_memory:
                            # Record a `forward_done` event after the forward (before
                            # copy_to_cpu); lazy-compaction `_flush` gates src reuse on
                            # it. Only the unified pool's allocator exposes these hooks.
                            allocator = self.token_to_kv_pool_allocator
                            forward_done = self.device_module.Event()
                            forward_done.record(stream=self.forward_stream)
                            allocator.set_latest_forward_done_event(forward_done)
                            # Write-set classification: hand the allocator this
                            # forward's virtual out_cache_loc as a tensor ref (no GPU work).
                            allocator.set_inflight_forward(
                                forward_done,
                                batch.out_cache_loc,
                            )
                        # FIXME(lsyin): maybe move this to forward_batch_generation
                        batch_result.copy_done = self.device_module.Event()
                        if batch_result.delay_sample_func is None:
                            self._relay_forward_payload(
                                batch, future_indices, batch_result
                            )
                            if _is_hip:
                                # Cross-stream sync costs more than the tiny D2H it
                                # overlaps.
                                batch_result.copy_to_cpu(
                                    return_logprob=batch.return_logprob,
                                    return_hidden_states=batch.return_hidden_states,
                                )
                            else:
                                self._copy_result_to_cpu(batch_result, batch)
                        else:
                            batch_result.future_indices = future_indices

                # Next-iter input_ids relayed via future_map.
                batch.input_ids = None

                if not batch.spec_algorithm.is_none():
                    batch.spec_info = batch_result.next_draft_input
                    batch.spec_info.future_dsa_topk_indices_available = (
                        batch.spec_info.dsa_topk_indices is not None
                    )
                    batch.spec_info.future_indices = future_indices
            elif self.enable_pdmux and batch.forward_mode.is_split_prefill():
                resolve_forward_inputs(batch, self.future_map)
                batch_result = self.tp_worker.forward_batch_split_prefill(batch)
                self._relay_forward_payload(batch, batch.req_pool_indices, batch_result)
                batch.input_ids = None
                self._copy_auxiliary_output_to_cpu(batch, batch_result)
            elif not batch.spec_algorithm.is_none():
                is_verify_round = get_parallel().pp_size > 1 and not (
                    batch.forward_mode.is_extend() or batch.is_extend_in_batch
                )
                # The relayed tree is what the requests carry between rounds;
                # the rebuild below swaps it for this round's verify input, so
                # hold on to it and put it back once the forward is done.
                relay_input = batch.spec_info if is_verify_round else None
                if is_verify_round:
                    # PP+spec decode: every stage rebuilds the same verify
                    # input from relayed per-req state (draft lives on the
                    # last stage only).
                    self._pp_spec_rebuild_verify_input(batch)
                if not self.pp_group.is_last_rank:
                    # PP+spec: non-last stages run only their model chunk on
                    # the verify-shaped batch; sampling, accept and draft all
                    # live on the last stage. The plain tp_worker path already
                    # returns pp_hidden_states_proxy_tensors for relay.
                    resolve_forward_inputs(batch, self.future_map)
                    if is_verify_round:
                        from sglang.srt.speculative.eagle_utils import (
                            eagle_prepare_for_verify,
                        )

                        # Isolation is load-bearing: eagle_prepare_for_verify
                        # mutates SB fields (forward_mode -> TARGET_VERIFY,
                        # input_ids, out_cache_loc); without the restore the
                        # next get_next_batch_to_run treats this decode batch
                        # as extend and re-merges it (duplicate reqs).
                        with self._forward_isolation(batch, overlap=False):
                            verify_forward_batch, can_run_cuda_graph = (
                                eagle_prepare_for_verify(
                                    batch.spec_info,
                                    self.req_to_token_pool,
                                    batch,
                                    self.tp_worker,
                                )
                            )
                            batch_result = self.tp_worker.forward_batch_generation(
                                batch=None,
                                forward_batch=verify_forward_batch,
                                pp_proxy_tensors=pp_proxy_tensors,
                                is_verify=True,
                            )
                        batch_result.can_run_cuda_graph = can_run_cuda_graph
                        # The isolation above restores batch.out_cache_loc, but
                        # this stage still has to compact its own accepted-path
                        # KV once the last stage relays which nodes it kept, so
                        # the verify slots have to outlive the forward.
                        batch_result.spec_verify_out_cache_loc = (
                            verify_forward_batch.out_cache_loc
                        )
                    else:
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    batch.input_ids = None
                    # The verify input is per-round; between iterations
                    # spec_info carries the relayed tree, which is
                    # merge/filter-safe.
                    batch.spec_info = relay_input
                else:
                    # Non-overlap: drive the V2 worker synchronously (no
                    # future_map relay / on_publish).
                    resolve_forward_inputs(batch, self.future_map)
                    with self._forward_isolation(batch, overlap=False):
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    # The isolation restore reverted the worker's in-forward SB edits;
                    # re-apply what must carry to the next iter. Under PP the
                    # tail draft already consumed the draft input in-round, and
                    # the next round's tree comes from the relay, so the last
                    # stage carries the same relayed tree as the others.
                    batch.spec_info = (
                        relay_input
                        if is_verify_round
                        else batch_result.next_draft_input
                    )
                    new_seq_lens = batch_result.new_seq_lens
                    # Extend rounds return batch.seq_lens itself; copying it back
                    # would block the scheduler until the whole forward has run.
                    if new_seq_lens is not None and new_seq_lens is not batch.seq_lens:
                        batch.seq_lens = new_seq_lens
                        if batch.seq_lens_cpu is not None:
                            batch.seq_lens_cpu = new_seq_lens.to("cpu")
                            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                    batch.input_ids = None  # rebuilt next iter from draft_token
                    self.update_cache_from_scheduler(batch, batch_result)
                    # Only the last PP rank owns real results requiring D2H; other ranks
                    # consume device tensors rebuilt from the output ring.
                    batch_result.copy_done = self.device_module.Event()
                    if (
                        batch_result.has_sampled_token_ids
                        and get_parallel().pp_size == 1
                    ):
                        batch_result.copy_to_cpu(
                            return_logprob=batch.return_logprob,
                            return_hidden_states=batch.return_hidden_states,
                        )
            else:
                kwargs = (
                    {"pp_proxy_tensors": pp_proxy_tensors}
                    if self.spec_algorithm.is_none()
                    else {}
                )
                resolve_forward_inputs(batch, self.future_map)
                batch_result = self.model_worker.forward_batch_generation(
                    batch, **kwargs
                )
                if batch_result.has_sampled_token_ids:
                    # Non-spec: relay via future_map, gathered next iter.
                    self._relay_forward_payload(
                        batch, batch.req_pool_indices, batch_result
                    )
                    batch.input_ids = None
                self.update_cache_from_scheduler(batch, batch_result)
                self._copy_auxiliary_output_to_cpu(batch, batch_result)

            # These 2 values are needed for processing the output, but the values can be
            # modified by overlap schedule. So we have to copy them here so that
            # we can use the correct values in output processing.
            if batch.return_logprob or batch.return_hidden_states:
                batch_result.extend_input_len_per_req = (
                    list(batch.extend_lens) if batch.forward_mode.is_extend() else None
                )
            else:
                batch_result.extend_input_len_per_req = None

            if batch.return_logprob:
                batch_result.extend_logprob_start_len_per_req = (
                    batch.extend_logprob_start_lens
                )
            else:
                batch_result.extend_logprob_start_len_per_req = None

            ret = batch_result
        else:  # embedding or reward model
            if self.enable_overlap:
                self.record_batch_in_overlap(batch)
                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    resolve_forward_inputs(batch, self.future_map)
                    pooler_output, can_run_cuda_graph = (
                        self.tp_worker.forward_batch_embedding(batch)
                    )
                    ret = EmbeddingBatchResult(
                        embeddings=pooler_output.embeddings,
                        pooled_hidden_states=pooler_output.pooled_hidden_states,
                        can_run_cuda_graph=can_run_cuda_graph,
                    )
                    ret.copy_to_cpu()
            else:
                resolve_forward_inputs(batch, self.future_map)
                pooler_output, can_run_cuda_graph = (
                    self.tp_worker.forward_batch_embedding(batch)
                )
                ret = EmbeddingBatchResult(
                    embeddings=pooler_output.embeddings,
                    pooled_hidden_states=pooler_output.pooled_hidden_states,
                    can_run_cuda_graph=can_run_cuda_graph,
                )

        if self._wd_on:
            # PP PD prefill: judged once the forward passed the layer waits, settled
            # across the stages (prefill.py _wd_*).
            self._wd_on_launch(batch)
        elif self.enable_unified_cache_external_linker:
            failed = self.tree_cache.finish_external_linker_loads(batch.reqs)
            if self.chunked_req in failed:
                # Result processing finishes the others; a chunked one is
                # released like a client abort so its next chunk never runs.
                self._pending_chunked_abort_req = self.chunked_req

        self._maybe_report_active_ranks()

        return ret

    def _maybe_report_active_ranks(self) -> None:
        if not (self.attn_dp_enabled and get_exec().moe.elastic_ep_backend is not None):
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.elastic_ep.topology import (
            attn_replica_size,
            collapse_physical_rank_status,
        )

        inst = ElasticEPStateManager.instance()
        if inst is not None and inst.active_ranks_cpu is not None:
            dp_status = collapse_physical_rank_status(
                inst.active_ranks_cpu.tolist(),
                attn_replica_size(),
            )
            self.ipc_channels.send_to_tokenizer.send_output(
                ActiveRanksOutput(status=dp_status)
            )
        else:
            logger.debug("[Elastic EP] active rank state is unavailable")
            return

        model_runner = self.tp_worker.model_runner
        pending = model_runner._pending_elastic_scale_update
        if pending is not None:
            self.ipc_channels.send_to_tokenizer.send_output(pending)
            model_runner._pending_elastic_scale_update = None

    def _relay_forward_payload(
        self,
        batch: ScheduleBatch,
        future_indices: torch.Tensor,
        batch_result: GenerationBatchResult,
    ) -> None:
        """Stash this iter's relay payload for next iter's resolve_forward_inputs."""
        if self.spec_algorithm.is_ngram():
            if batch_result.next_draft_input is not None:
                payload = RelayPayload.from_ngram(batch_result.next_draft_input)
                self.future_map.stash(future_indices, payload)
            return
        if batch_result.next_draft_input is not None:
            payload = RelayPayload.from_draft_input(batch_result.next_draft_input)
        elif batch_result.has_sampled_token_ids:
            payload = RelayPayload(bonus_tokens=batch_result.next_token_ids)
        else:
            return
        if batch.beam_tail is not None:
            # The worker sliced the tail off before sampling, so sampled tokens
            # cover only the reqs-aligned rows; the coordinator relays the rest.
            future_indices = future_indices[: batch.beam_tail.num_base_rows]
        self.future_map.stash(future_indices, payload)
        self.beam_coordinator.maybe_select_and_relay(
            batch, batch_result, chunked_req=self.chunked_req
        )

    def _copy_auxiliary_output_to_cpu(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        logits_output = result.logits_output
        if (
            logits_output is None
            or (
                logits_output.auxiliary_device_output is None
                and result.forward_auxiliary_output is None
            )
            or result.auxiliary_host_output is not None
        ):
            return
        # PP transports the device output to the first rank before copying it.
        if get_parallel().pp_size > 1:
            return
        if result.copy_done is not None:
            raise RuntimeError(
                "generation result has an uncopied auxiliary output after its "
                "device-to-host copy was scheduled"
            )
        result.copy_done = self.device_module.Event()
        result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )

    def _copy_result_to_cpu(
        self, batch_result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Issue the result readback on copy_stream so it overlaps the next forward.

        copy_stream is a leaf gated by copy_done that forward_stream never waits
        for. Under Confidential Computing the copy would block this thread until
        the forward is done, so the worker issues it from its own thread instead.
        """
        copy_fn = partial(
            batch_result.copy_to_cpu,
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        self.copy_stream.wait_stream(self.forward_stream)
        if batch_result.side_stream_done is not None:
            self.copy_stream.wait_event(batch_result.side_stream_done)
        with self.copy_stream_ctx:
            if not self.enable_async_d2h_copy:
                copy_fn()
            elif batch.return_hidden_states or batch.spec_algorithm.is_dspark():
                # Hidden states and the DSpark accept lengths are views of CUDA
                # graph buffers that the next replay rewrites; only a copy queued
                # right behind this forward reads them in time.
                copy_fn()
            else:
                batch_result.copy_done = self.async_d2h_worker.submit(copy_fn)

    def launch_batch_sample_if_needed(
        self, batch_result: GenerationBatchResult, cur_batch: ScheduleBatch
    ) -> Union[GenerationBatchResult]:
        # TODO(lsyin): make the delayed sample a default behavior after
        # unifying the forward_batch_generation interface (related to spec V2).
        if batch_result is None or batch_result.delay_sample_func is None:
            return

        with self.forward_stream_ctx:
            self.forward_stream.wait_stream(self.schedule_stream)
            _batch_result = batch_result.delay_sample_func()
            assert _batch_result is batch_result
            # Delay-sample is non-spec only; relays the sampled bonus tokens.
            self._relay_forward_payload(
                cur_batch, batch_result.future_indices, batch_result
            )

        self._copy_result_to_cpu(batch_result, cur_batch)

        # Release the closure and large GPU tensors that are no longer needed.
        # The delay_sample_func closure captures forward_batch (which holds
        # sampling_info with vocab_mask) and logits_output (which holds
        # next_token_logits). Without clearing these, they stay alive via
        # batch_result in result_queue and batch_record_buf until the next
        # iteration, causing a steady VRAM leak with structured output.
        batch_result.delay_sample_func = None
        if batch_result.logits_output is not None:
            batch_result.logits_output.next_token_logits = None

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)
    def process_batch_result(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        if self._deferred_responses:
            self.stream_released_deferred_outputs()
        # Flush async trace ops here: in overlap mode this CPU work runs while
        # the next batch's GPU forward is in flight, giving free overlap.
        flush_trace_batch(batch.reqs)
        snapshot = self.publish_load_snapshot(force=batch.forward_mode.is_extend())
        # Router-facing gauge on the dedicated PUB socket, reusing the
        # snapshot above rather than walking the queues again.
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads,
            force=batch.forward_mode.is_extend(),
            snapshot=snapshot,
        )

        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
        elif batch.forward_mode.is_extend():
            if batch.is_dllm():
                self.process_batch_result_dllm(batch, result)
            elif self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.process_batch_result_disagg_prefill(batch, result)
            else:
                self.batch_result_processor.process_batch_result_prefill(batch, result)
        elif batch.forward_mode.is_prebuilt():
            self.batch_result_processor.process_batch_result_prebuilt(batch)
        elif batch.forward_mode.is_idle():
            self.batch_result_processor.process_batch_result_idle(batch, result)

        # Submit this batch's queued host backups before the next scheduler step.
        self.tree_cache.flush_pending_backups()

        self._record_step_counters(batch, result)

        self.metrics_reporter.log_batch_result_stats(batch, result)

        # Emit forward pass metrics (every iteration when enabled)
        if self.enable_fpm:
            self.metrics_reporter._emit_forward_pass_metrics(batch, result)

        self._maybe_clear_mm_inputs(batch)
        self.maybe_send_health_check_signal()
        self.metrics_reporter.update_device_timer()

    def _record_step_counters(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        mode = batch.forward_mode
        is_prefill = mode.is_extend_without_speculative()
        if not (is_prefill or mode.is_decode() or mode.is_target_verify()):
            return
        if all(is_health_check_generate_req(req) for req in batch.reqs):
            return
        if is_prefill and mode.is_split_prefill():
            start_iter, start_ts = batch.split_prefill_start
        else:
            start_iter, start_ts = batch.forward_iter, batch.launch_ts
        prev = self._prev_step
        self._prev_step = (batch.forward_iter, batch.launch_ts, is_prefill)
        # An idle pass keeps forward_iter contiguous (forward_ct advances in run_batch).
        contiguous = False
        if prev is not None:
            prev_iter, prev_launch_ts, prev_is_prefill = prev
            contiguous = (
                not batch.after_idle_gap
                and prev_iter + 1 == start_iter
                and prev_is_prefill == is_prefill
            )
        if is_prefill:
            # Completion boundaries include the burst tail and scheduling overhead
            # without double-counting overlapping launch-to-result spans.
            end_ts = time.monotonic()
            prev_end_ts = self._prev_prefill_end_ts
            self._prev_prefill_end_ts = end_ts
            if prev_end_ts is not None:
                # A new burst or mode can still overlap an earlier prefill.
                start_ts = prev_end_ts if contiguous else max(start_ts, prev_end_ts)
            pauses = list(self._pause_intervals)
            if self._pause_started_at is not None:
                # A result processed while still paused excludes the pause so far.
                pauses.append((self._pause_started_at, end_ts))
            paused = sum(max(0.0, min(end_ts, b) - max(start_ts, a)) for a, b in pauses)
            step_us = int((end_ts - start_ts - paused) * 1e6)
            # Later prefill steps start at or after this end.
            while self._pause_intervals and self._pause_intervals[0][1] <= end_ts:
                self._pause_intervals.popleft()
        else:
            # Decode regression uses launch cadence and skips boundaries.
            if not contiguous:
                return
            step_us = int((batch.launch_ts - prev_launch_ts) * 1e6)
        # Only decode cadence is capped; a long prefill chunk is real busy time.
        if step_us <= 0 or (not is_prefill and step_us >= STEP_MAX_US):
            return
        if is_prefill:
            self.total_prefill_busy_us += step_us
            self.total_prefill_uncached_tokens += batch.extend_num_tokens
        else:
            batch_size = len(batch.reqs)
            _accumulate_decode_moment(
                self.decode_moment_totals,
                batch_size,
                step_us,
                result.get_num_generated_tokens(batch_size),
            )

    def maybe_send_health_check_signal(self):
        if self.return_health_check_ipcs:
            # Return some signal for the health check.
            # This is used to prevent the health check signal being blocked by long context prefill.
            # However, one minor issue is that this code path does not check the status of detokenizer manager.
            if self.rust_server is not None:
                # The zmq tokenizer socket is not consumed in Rust mode. Rust
                # probes share one heartbeat, so one acknowledgement answers
                # every probe skipped so far.
                self.return_health_check_ipcs.clear()
                self.rust_server.push_health_ack()
            else:
                self.ipc_channels.send_to_tokenizer.send_output(
                    HealthCheckOutput(
                        http_worker_ipc=self.return_health_check_ipcs.popleft()
                    )
                )

    def add_external_corpus(
        self, recv_req: AddExternalCorpusReqInput
    ) -> Optional[AddExternalCorpusReqOutput]:
        if self.external_corpus_manager is None:
            return AddExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.add(recv_req)

    def remove_external_corpus(
        self, recv_req: RemoveExternalCorpusReqInput
    ) -> RemoveExternalCorpusReqOutput:
        if self.external_corpus_manager is None:
            return RemoveExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.remove(recv_req)

    def list_external_corpora(
        self, recv_req: ListExternalCorporaReqInput
    ) -> ListExternalCorporaReqOutput:
        if self.external_corpus_manager is None:
            return ListExternalCorporaReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.list(recv_req)

    def clear_hicache_storage_wrapped(self, recv_req: ClearHiCacheReqInput):
        if self.enable_hierarchical_cache or self.enable_lmcache:
            self.tree_cache.clear_storage_backend()
            logger.info("Hierarchical cache or LMCache cleared successfully!")
            if_success = True
        else:
            logging.warning("Hierarchical cache or LMCache is not enabled.")
            if_success = False
        return ClearHiCacheReqOutput(success=if_success)

    @scheduler_stage_method(SCHEDULER_STAGE_IDLE)
    def on_idle(self):
        """Idle housekeeping: guard, check, metrics, reset, sleep."""
        self.dp_attn_adapter.drop_sync_wait_carry()
        if self._deferred_responses:
            self.stream_released_deferred_outputs()
        # Flush any health-check signal deferred while the engine was busy.
        self.maybe_send_health_check_signal()

        # Publish before the fully-idle gate: a no-batch-but-not-idle stall
        # (queues parked under KV pressure / disagg transfer) has no
        # process_batch_result to publish the growing gauge, and gating here
        # froze /get_loads, DP balancing, and the LoadStat for the stall. This
        # path is polled repeatedly, so a wall-clock floor bounds the
        # O(queue) get_loads for both sinks; the fully-idle publish runs
        # post-flush below.
        fully_idle = self.is_fully_idle()
        if not fully_idle:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
            now = time.monotonic()
            if now - self._last_stall_publish_ts >= LOAD_STALL_REFRESH_S:
                self._last_stall_publish_ts = now
                snapshot = self.publish_load_snapshot(force=True)
                self.load_publisher.publish_load_stat(
                    self.load_inquirer.get_loads, force=True, snapshot=snapshot
                )
            if (
                self.enable_hicache_storage
                or self.disaggregation_mode != DisaggregationMode.NULL
                or self.enable_lmcache
                or self._deferred_responses
            ):
                # Storage, transfer, and deferred-output workers need the GIL
                # between I/O calls. Singleton PD polls no longer yield through
                # a collective.
                time.sleep(0)
            return
        self.metrics_reporter.record_scheduler_idle()

        if self.enable_unified_memory:
            try:
                self.token_to_kv_pool_allocator.flush_opportunistic()
            except Exception:
                pass

        # memory leak check (skipped for hisparse — pool counters intentionally
        # diverge during host-backup, see _get_swa_token_info clamp).
        # Also skipped while deferred KV releases are pending: they hold pages out
        # of the allocator by design, so the pool is transiently below `total` and
        # would trip the idle leak invariant. Resumes once the holds resolve.
        deferred_pending = (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_transfer_queue.has_pending_deferred_releases()
        )
        with self.scheduler_stage_metrics.record(SCHEDULER_STAGE_SANITY_CHECK_CACHE):
            if not self.enable_hisparse and not deferred_pending:
                has_leak, messages = self.invariant_checker._check_all_pools(
                    self.pool_stats_observer.get_pool_stats(),
                )
                if has_leak:
                    self.invariant_checker._report_leak("pool", "\n".join(messages))
                self.invariant_checker._check_req_pool()
                # Byte-conservation diagnostic (allocator-owned; static pools
                # return [] — the token identity above can't see byte leaks).
                byte_violations = (
                    self.token_to_kv_pool_allocator.verify_byte_accounting()
                )
                if byte_violations:
                    self.invariant_checker._report_leak(
                        "pool-bytes", "\n".join(byte_violations)
                    )

            # tree cache sanity check
            self.invariant_checker._check_tree_cache()

        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and envs.SGLANG_PP_PD_DEFER_EARLY_SETTLE.get()
        ):
            self._log_pool_at_idle()

        # metrics every 30s
        self.metrics_reporter._maybe_log_idle_metrics()

        # kv event publishing
        self.kv_events_publisher.publish_kv_events()

        # reset token ratio
        self.new_token_ratio_tracker.reset()

        # Fully-idle publish, post-flush so the gauge reflects compacted KV.
        # Forced (immediate) so the busy->idle transition is never delayed.
        snapshot = self.publish_load_snapshot(force=True)
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads, force=True, snapshot=snapshot
        )

        if self.has_pending_deferred_outputs():
            # Held responses are released by polling, not by a socket event:
            # keep polling, and yield the GIL to the completion's worker.
            time.sleep(0)
        else:
            # sleep until next event
            self.maybe_sleep_on_idle()
        self.metrics_reporter.record_scheduler_idle()

    def _record_scheduler_state_for_paused_engine(self) -> None:
        if self._deferred_responses:
            self.stream_released_deferred_outputs()
            time.sleep(0)
        if self.is_fully_idle():
            self.metrics_reporter.record_scheduler_idle()
        else:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())

    def is_fully_idle(self, for_health_check=False, ignore_waiting=False) -> bool:
        # Health check piggybacks on running requests in process_output.
        # Only running_batch + waiting_queue guarantee active GPU processing;
        # disagg queues (bootstrap/prealloc/transfer) may have items without
        # any request actually running on GPU — e.g. stuck handshake, full
        # KV cache, or stalled transfer — so they can't carry health info.
        # Batch running status
        idle = (
            self.running_batch.is_empty()
            and self.chunked_req is None
            and not self.dllm_manager.any_staging_reqs()
            and (self.last_batch is None or self.last_batch.is_empty())
            and (not self.enable_overlap or len(self.result_queue) == 0)
            and self._pp_microbatches_drained()
        )

        # Waiting queues: waiting + bootstrapping + preallocation + kv transfer (decode)
        if not ignore_waiting:
            idle &= len(self.waiting_queue) == 0
        else:
            # A PD-decode request waiting with its transferred KV still owns
            # its request row; a flush would free it.
            idle &= not any(r.kv.holds_kv for r in self.waiting_queue)

        if (
            for_health_check
            and not self._engine_paused
            and self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            idle &= len(self.disagg_decode_prealloc_queue.retracted_queue) == 0

        if not for_health_check:
            # Grammar queue and prefill inflight queue may not produce batch
            # results instantly, but they still indicate the server is not idle.
            idle &= len(self.grammar_manager.grammar_queue) == 0
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                idle &= len(self.disagg_prefill_inflight_queue) == 0
                idle &= len(self.disagg_prefill_bootstrap_queue.queue) == 0

            if self.disaggregation_mode == DisaggregationMode.DECODE:
                idle &= len(self.disagg_decode_prealloc_queue.queue) == 0
                idle &= len(self.disagg_decode_prealloc_queue.retracted_queue) == 0
                idle &= not self.disagg_decode_prealloc_queue.rebootstraps_waiting_close
                idle &= len(self.disagg_decode_transfer_queue.queue) == 0
                idle &= not self.disagg_decode_transfer_queue.has_pending_deferred_releases()
                if self.decode_offload_manager is not None:
                    idle &= len(self.decode_offload_manager.ongoing_offload) == 0

            # HiSparse: staging requests transitioning prefill -> decode
            if self.enable_hisparse:
                idle &= not self.hisparse_coordinator.has_ongoing_staging()

            # HiCache: in-flight async ops (GPU↔Host↔L3) must drain before
            # destructive operations like attach/detach/flush_cache.
            if self.enable_hierarchical_cache:
                tc = self.tree_cache
                idle &= len(tc.ongoing_write_through) == 0
                idle &= len(tc.ongoing_load_back) == 0
                if tc.enable_storage:
                    idle &= len(tc.ongoing_prefetch) == 0
                    idle &= len(tc.ongoing_backup) == 0
                    if get_memory().hicache_host_memory_mode == "buffer_only":
                        # Queued writes, staged prefetches, and in-flight
                        # storage writes still hold host staging
                        # (buffer-mode unified tree only).
                        idle &= tc.buffer_pipeline.is_idle()
            elif self.enable_lmcache:
                idle &= not self.tree_cache.has_pending_cache_operations()

        return idle

    def _pp_microbatches_drained(self) -> bool:
        if get_parallel().pp_size == 1:
            return True
        return all(x.is_empty() for x in self.running_mbs) and all(
            mb is None or mb.is_empty() for mb in self.mbs
        )

    def attach_hicache_storage_wrapped(
        self, recv_req: AttachHiCacheStorageReqInput
    ) -> AttachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return AttachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return AttachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject attach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "attach_storage_backend"):
            return AttachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic attach.",
            )

        try:
            ok, msg = self.tree_cache.attach_storage_backend(
                storage_backend=recv_req.hicache_storage_backend,
                storage_backend_extra_config_json=recv_req.hicache_storage_backend_extra_config_json,
                served_model_name=get_serving().served_model_name,
                hicache_storage_prefetch_policy=recv_req.hicache_storage_prefetch_policy,
                hicache_write_policy=recv_req.hicache_write_policy,
            )
        except Exception as e:
            logger.exception("Attach HiCache storage backend failed with exception.")
            return AttachHiCacheStorageReqOutput(success=False, message=str(e))
        if ok:
            self.enable_hicache_storage = True
            hicache_fields = {
                "hicache_storage_backend": recv_req.hicache_storage_backend
            }
            if recv_req.hicache_storage_backend_extra_config_json is not None:
                hicache_fields["hicache_storage_backend_extra_config"] = (
                    recv_req.hicache_storage_backend_extra_config_json
                )
            if recv_req.hicache_storage_prefetch_policy is not None:
                hicache_fields["hicache_storage_prefetch_policy"] = (
                    recv_req.hicache_storage_prefetch_policy
                )
            if recv_req.hicache_write_policy is not None:
                hicache_fields["hicache_write_policy"] = recv_req.hicache_write_policy
            get_context().override("scheduler.attach_hicache", **hicache_fields)
            logger.info(
                f"Attached HiCache storage backend: {recv_req.hicache_storage_backend}"
            )
        return AttachHiCacheStorageReqOutput(success=ok, message=msg)

    def detach_hicache_storage_wrapped(
        self, recv_req: DetachHiCacheStorageReqInput
    ) -> DetachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return DetachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return DetachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject detach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "detach_storage_backend"):
            return DetachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic detach.",
            )

        # Idempotent detach: even if scheduler thinks storage is disabled, we still
        # attempt best-effort cleanup in tree_cache (it may have leftover state).
        try:
            ok, msg = self.tree_cache.detach_storage_backend()
        except Exception as e:
            logger.exception("Detach HiCache storage backend failed with exception.")
            return DetachHiCacheStorageReqOutput(success=False, message=str(e))

        if ok or (not self.enable_hicache_storage):
            # Treat "already disabled / nothing to do" as success for idempotence.
            self.enable_hicache_storage = False
            get_context().override(
                "scheduler.detach_hicache",
                hicache_storage_backend=None,
                hicache_storage_backend_extra_config=None,
            )
            logger.info("Detached HiCache storage backend.")
            return DetachHiCacheStorageReqOutput(
                success=True, message=msg or "HiCache storage backend is detached."
            )

        return DetachHiCacheStorageReqOutput(success=False, message=msg)

    def flush_cache(self, empty_cache: bool = True):
        """Flush memory pools (e.g., KV cache, Mamba cache) and optionally empty device allocator cache."""
        # A late DMA must not land in an allocator that has been reset.
        if (
            self.is_fully_idle(ignore_waiting=self._engine_paused)
            and not self.tree_cache.quarantined_tokens
            and not getattr(self.req_to_token_pool, "_mq_pending", 0)
        ):
            self.cur_batch_for_debug = None
            self.last_batch = None
            self.tree_cache.reset()
            self.req_to_token_pool.clear()
            self.token_to_kv_pool_allocator.clear()
            self.req_to_token_pool.reset_aux_cache_allocator()
            self.grammar_manager.clear()
            self.metrics_reporter.reset_metrics()

            if self.draft_worker:
                self.draft_worker.clear_cache_pool()

            if empty_cache:
                current_platform.empty_cache()
            # Per-DP-group leader logs once: ranks within a DP group are
            # state-synchronous, but DP groups may diverge.
            if self.metrics_reporter.is_stats_logging_rank:
                logger.info("Cache flushed successfully!")
            success = True
        else:
            logging.warning(
                f"Cache not flushed because there are pending requests. "
                f"#queue-req: {len(self.waiting_queue)}, "
                f"#running-req: {len(self.running_batch.reqs)}"
            )
            success = False
        return success

    def get_internal_state(self, recv_req: GetInternalStateReq):
        return self.internal_state.get_internal_state(recv_req)

    def _hicache_l3_layout(self) -> dict:
        from sglang.srt.mem_cache.hicache_storage import disabled_l3_layout

        if not self.enable_hierarchical_cache:
            return disabled_l3_layout(
                "Hierarchical cache is disabled", page_size=self.page_size
            )

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree_cache = self.tree_cache
        controller = tree_cache.cache_controller
        if controller is None:
            return disabled_l3_layout(
                "HiCache controller is not attached", page_size=self.page_size
            )
        storage_backend = controller.storage_backend
        if not isinstance(storage_backend, MooncakeStore):
            return disabled_l3_layout(
                "Mooncake storage is not attached",
                backend=controller.storage_backend_type,
                page_size=self.page_size,
            )

        sidecar_pool_specs = ()
        swa = None
        if isinstance(tree_cache, UnifiedRadixCache):
            sidecar_pool_specs = tree_cache.sidecar_pool_specs
            swa = tree_cache.components.get(ComponentType.SWA)
        return storage_backend.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            swa_trailing_pages=swa.full_window_pages if swa is not None else None,
            page_size=self.page_size,
        )

    def get_hicache_l3_cache_layout(self, recv_req: GetHiCacheL3LayoutReq):
        """Reply with the same external L3 layout used by the startup handshake."""
        from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

        return GetHiCacheL3LayoutReqOutput(
            layout=msgspec_to_builtins(self._hicache_l3_layout())
        )

    def set_internal_state(self, recv_req: SetInternalStateReq):
        return self.internal_state.set_internal_state(recv_req)

    def save_remote_model(self, **kwargs):
        self.weight_updater.save_remote_model(kwargs)

    def save_sharded_model(self, **kwargs):
        self.weight_updater.save_sharded_model(kwargs)

    def handle_rpc_request(self, recv_req: RpcReqInput):
        # Handle RPC requests
        logger.info(
            f"handle_rpc_request: {recv_req.method}, param: {recv_req.parameters}"
        )

        success = True
        exec = None
        try:
            func = getattr(self, recv_req.method)
            if recv_req.parameters is not None:
                func(**recv_req.parameters)
            else:
                func()
        except Exception as e:
            success = False
            exec = e
            logger.error(f"Failed to call rpc {recv_req.method}: {str(e)}")

        barrier(group=self.tp_group.cpu_group)
        return RpcReqOutput(success=success, message="" if not exec else str(exec))

    def handle_update_weight_version(
        self, recv_req: UpdateWeightVersionReqInput
    ) -> UpdateWeightVersionReqOutput:
        self.record_weight_version_change(new_version=recv_req.new_version)
        return UpdateWeightVersionReqOutput()

    def record_weight_version_change(self, new_version: Optional[str]) -> None:
        if new_version is None or new_version == get_serving().weight_version:
            return

        old_version = get_serving().weight_version
        get_context().override("scheduler.weight_version", weight_version=new_version)

        live_reqs = {
            *self.collect_inflight_reqs(),
            *self.waiting_queue,
            *([self.chunked_req] if self.chunked_req is not None else []),
            *(req for req, _ in (self._deferred_responses or {}).values()),
        }
        if self.hisparse_coordinator is not None:
            live_reqs.update(
                act.req for act in self.hisparse_coordinator.ack_staging_queue
            )
        num_recorded = record_weight_version_events(live_reqs, old_version=old_version)
        logger.info(
            f"Weight version changed. {old_version=} {new_version=} {num_recorded=}"
        )

    def collect_inflight_reqs(self) -> Set[Req]:
        return {
            req
            for batch in self._collect_inflight_batches()
            if batch is not None
            for req in batch.reqs
        }

    def _collect_inflight_batches(self) -> list[ScheduleBatch | None]:
        if get_parallel().pp_size == 1:
            inflight_batches = [self.running_batch, self.last_batch]
        else:
            inflight_batches = [*self.running_mbs, *self.mbs]
        if self.enable_continuous_input_polling and self.result_queue:
            # Polling can run intake before the newest queued batch becomes last_batch.
            inflight_batches.extend(batch for batch, _ in self.result_queue)
        return inflight_batches

    def abort_request(self, recv_req: AbortReq):
        if self._deferred_responses:
            self._abort_deferred_responses(recv_req)
        if (chunked_req := self.chunked_req) is not None:
            if recv_req.abort_all or chunked_req.rid.startswith(recv_req.rid):
                self._pending_chunked_abort_req = chunked_req

        # todo hisparse, release resources for abort requests in hisparse coordinator
        # Abort requests still waiting for encoder embeddings (EPD language-only)
        if self.mm_receiver is not None:
            self.mm_receiver.abort_waiting_requests(recv_req)

        # Delete requests in the waiting queue
        to_del = []
        for i, req in enumerate(self.waiting_queue):
            if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                to_del.append(i)

        # Sort in reverse order to avoid index issues when deleting
        for i in reversed(to_del):
            # Abort method 1: directly pop from the queue
            # This only works for requests that have not started anything.
            # We still need to send something back to TokenizerManager to clean up the state.
            req = self.waiting_queue.pop(i)
            self._release_aborted_request(req)
            self.beam_coordinator.retire_group(req)
            # Without the initiator's reason the tokenizer falls back to a
            # generic abort message.
            self.send_abort_output(
                _make_abort_req(req, finished_reason=recv_req.finished_reason), req
            )
            # For disaggregation decode mode, the request in the waiting queue has KV cache allocated.
            if self.disaggregation_mode == DisaggregationMode.DECODE:
                if get_disagg().disaggregation_decode_host_receive_threshold < 1:
                    discard_kv_cache_backup(req, self.tree_cache, "host_pool")
                if self.enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                if req.finished_reason is None:
                    req.finished_reason = FINISH_ABORT()
                release_kv_cache(req, self.tree_cache, checkpoint=True)
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.release_aborted_prefill_waiting_req(req)

            # For mamba radix cache
            if req.kv.holds_mamba and self.disaggregation_mode not in (
                DisaggregationMode.PREFILL,
                DisaggregationMode.DECODE,
            ):
                release_kv_cache(req, self.tree_cache, checkpoint=False)
            logger.debug(f"Abort queued request. {req.rid=}")

        if self.dllm_config is not None:
            for req in self.dllm_manager.pop_aborted_reqs(
                recv_req.abort_all, recv_req.rid
            ):
                self._release_aborted_request(req)
                self.send_abort_output(_make_abort_req(req), req)
                if req.kv.holds_kv or req.kv.holds_mamba:
                    release_kv_cache(req, self.tree_cache, checkpoint=False)
                logger.debug(f"Abort dLLM queued request. {req.rid=}")

        # Delete the requests in the grammar queue
        # Abort method 2: call `set_finish_with_abort`
        # The request will still run one prefill forward pass.
        # In this case, we change the input_ids to be only one token to make this prefill cheap.
        self.grammar_manager.abort_requests(recv_req)

        # Delete requests not in the waiting queue when PD disaggregation is enabled
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # Abort requests that have not yet been bootstrapped
            for req in self.disagg_prefill_bootstrap_queue.queue:
                if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort bootstrap queue request. {req.rid=}")
                    self._release_aborted_request(req)

                    if hasattr(req.disagg_kv_sender, "abort"):
                        req.disagg_kv_sender.abort()
                    if get_parallel().pp_size > 1:
                        prepare_abort(req, "Aborted by AbortReq.")

            # Abort in-flight requests
            for req in self.disagg_prefill_inflight_queue:
                if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort inflight queue request. {req.rid=}")
                    if not req.disagg_abort_due and self._pp_pd_may_have_sent(
                        req,
                        this_round=not req.pending_bootstrap
                        or self._pp_pd_send_on_arrival,
                    ):
                        # A stage may still read its KV or state: freed once PP0 names it.
                        self._pp_pd_abort_inflight(req)
                        self._pp_pd_conclude_failed(req, "transfer")
                    elif not req.disagg_abort_sent and hasattr(
                        req.disagg_kv_sender, "abort"
                    ):
                        req.disagg_kv_sender.abort()

        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            # Abort requests that have not yet finished preallocation
            for decode_req in self.disagg_decode_prealloc_queue.queue:
                if recv_req.abort_all or decode_req.req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort prealloc queue request. {decode_req.req.rid=}")
                    decode_req.kv_receiver.abort()
                    if get_parallel().pp_size > 1:
                        prepare_abort(decode_req.req, "Aborted by AbortReq.")

            # Abort requests waiting for kvcache to release tree cache
            for decode_req in self.disagg_decode_transfer_queue.queue:
                if recv_req.abort_all or decode_req.req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort transfer queue request. {decode_req.req.rid=}")
                    if decode_req.host_staged:
                        # Keep the host destination alive until prefill stops writing.
                        prepare_abort(decode_req.req, "Aborted by AbortReq.")
                        continue
                    # The receiver arms drain-ack accounting before sending the
                    # ABORT (see CommonKVReceiver._send_abort_notification), so
                    # an ack racing back is never dropped.
                    decode_req.kv_receiver.abort()

            # Abort requests whose KV is already backed up for retraction.
            if self.disagg_decode_prealloc_queue.retracted_queue:
                remaining_retracted = []
                for decode_req in self.disagg_decode_prealloc_queue.retracted_queue:
                    if recv_req.abort_all or decode_req.rid.startswith(recv_req.rid):
                        discard_kv_cache_backup(
                            decode_req,
                            self.tree_cache,
                            get_disagg().disaggregation_decode_retraction_backup,
                        )
                        self.send_abort_output(_make_abort_req(decode_req), decode_req)
                    else:
                        remaining_retracted.append(decode_req)
                self.disagg_decode_prealloc_queue.retracted_queue = remaining_retracted

        # Delete requests in the running batch
        for req in self.collect_inflight_reqs():
            if not req.finished() and (
                recv_req.abort_all or req.rid.startswith(recv_req.rid)
            ):
                # Abort method 3: set `to_finish`
                # The request will still run one decode forward pass.
                # Then we reuse all existing code to clean up the KV cache allocation.
                logger.debug(f"Abort running request. {req.rid=}")
                if recv_req.abort_message:
                    # Timeout aborts carry an SLA message + 503 for the client.
                    req.to_finish = FINISH_ABORT(
                        recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE
                    )
                else:
                    req.to_finish = FINISH_ABORT()

    def _pause_engine(self) -> Tuple[List[Req], int]:
        raise NotImplementedError()

    def pause_generation(self, recv_req: PauseGenerationReqInput):
        assert recv_req.mode in ("in_place", "retract")
        self._engine_paused = True

        if recv_req.mode == "in_place":
            # In-place pause: just set the flag and return immediately.
            # All scheduler state (running_batch, last_batch, chunked_req,
            # result_queue) is left untouched. On resume, the normal event
            # loop (get_next_batch_to_run) handles last_batch merge,
            # chunked_req cleanup, and overlap result processing through
            # the standard code paths. This avoids duplicating batch
            # manipulation logic and the accounting bugs that come with it.
            if self._pause_started_at is None:
                self._pause_started_at = time.monotonic()
            return

        if self.enable_overlap and self.last_batch:
            if (
                self.disaggregation_mode == DisaggregationMode.PREFILL
                and (req := self.chunked_req) is not None
            ):
                # Retract skips the chunk step that sets this result's KV send boundary.
                req.tmp_end_idx = min(req.extend_end, len(req.origin_input_ids))
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)
        elif self.enable_overlap_mlx:
            self._drain_mlx_pending_jobs()
        # A first retract starts the pause once the in-flight result has drained.
        if self._pause_started_at is None:
            self._pause_started_at = time.monotonic()

        retract_reqs = [r for r in self.running_batch.reqs if not r.finished()]
        if (
            self.last_batch is not None
            and self.last_batch.forward_mode.is_extend()
            # A running batch that DP attention converted to extend is
            # last_batch itself; its requests are already listed above.
            and self.last_batch is not self.running_batch
            # Skip merge for disagg prefill: completed prefill requests are
            # already in disagg_prefill_inflight_queue. Merging them into
            # running_batch leaks them, since the prefill event loop never
            # calls update_running_batch to clean them up.
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs += [r for r in self.last_batch.reqs if not r.finished()]

        if (
            self.chunked_req is not None
            and not self.chunked_req.finished()
            and self.chunked_req not in retract_reqs
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs.append(self.chunked_req)

        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # Transferred requests wait for a slot holding their row and KV;
            # retract them too, so their KV is rebuilt under the new weights.
            staged = [r for r in self.waiting_queue if r.kv.holds_kv]
            if staged:
                self.waiting_queue = [
                    r for r in self.waiting_queue if not r.kv.holds_kv
                ]
                retract_reqs += staged

        self.last_batch = None
        self.cur_batch_for_debug = None

        if self.decode_offload_manager is not None:
            # Pending offload copies may still read the device KV that retraction frees,
            # and the paused decode loop never drains them.
            self.decode_offload_manager.drain_before_retraction()
        if retract_reqs:
            # Decode-side retract always rebootstraps (recomputes the KV from
            # the prefill), so skip the device->host KV offload that release_req
            # would otherwise do; the offloaded copy would be immediately
            # discarded. Non-decode modes ignore offload_kv (they never offload).
            retract_all(
                reqs=retract_reqs,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tree_cache=self.tree_cache,
                hisparse_coordinator=self.hisparse_coordinator,
                offload_kv=False,
            )
        self.running_batch.reqs = []
        for req in retract_reqs:
            if self.disaggregation_mode == DisaggregationMode.DECODE:
                if req.output_ids:
                    req.pd_rebootstrap_forced_output_id = req.output_ids.pop()
                req.pd_rebootstrap_in_progress = True
                req.time_stats.set_retract_time()
                self.disagg_decode_prealloc_queue.hold_rebootstrap(req)
            else:
                self._add_request_to_queue(req)
        self.running_batch.batch_is_full = False
        # In disagg-PREFILL, keep a live mid-chunk chunked_req rather than retract it:
        # freeing its KV under a live disagg KV-sender crashes pop_bootstrapped or
        # sends freed/reused KV to decode. Kept, it resumes prefill after the pause.
        # TODO(disagg-prefill-retract): tear the sender down (abort + release metadata
        # buffer + reset pending_bootstrap) before freeing KV, then retract for real.
        # Until then a weight-update pause leaves stale-weight prefix KV (off-policy).
        if self.disaggregation_mode != DisaggregationMode.PREFILL:
            self.chunked_req = None

        # Surface the paused state to dashboards immediately. The scheduler
        # event loop short-circuits before reaching ``on_idle`` while paused,
        # so without this hop ``gen_throughput`` retains its last non-zero
        # value and KV events are not flushed for the entire pause window
        # (e.g. across a weight update). Zero the gauge, force a one-shot
        # idle log by resetting the rate-limit timestamp, and flush pending
        # KV events.
        self.metrics_reporter.last_gen_throughput = 0.0
        if self.metrics_reporter.current_scheduler_metrics_enabled:
            self.metrics_reporter.metrics_collector.last_log_time = 0.0
            self.metrics_reporter._maybe_log_idle_metrics()
        self.kv_events_publisher.publish_kv_events()

    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            torch.cuda.empty_cache()
            after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            logger.info(
                f"[continue_generation] torch.cuda.empty_cache() called: "
                f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                f"(freed {before_mb - after_mb:.1f} MB)"
            )
        # Enqueue any rebootstrap requests that were staged during a
        # retract-mode pause. Deferring until resume keeps the preallocation
        # queue empty during the pause window (so an intervening weight update
        # can flush the cache) and recomputes the prefix KV under the updated
        # weights.
        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            self.disagg_decode_prealloc_queue.enqueue_held_rebootstrap()
        self._engine_paused = False
        if self._pause_started_at is not None:
            self._pause_intervals.append((self._pause_started_at, time.monotonic()))
            self._pause_started_at = None

    def handle_scale_elastic_ep(
        self, recv_req: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Begin a pending elastic EP scale-up request."""
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        old_ep_size = ElasticEPStateManager.get_effective_ep_size()
        new_ep_size = recv_req.new_ep_size
        max_ep_size = get_parallel().max_world_size

        logger.debug(
            "[Elastic EP][scale] request received: new_ep_size=%d "
            "old_ep_size=%d max_ep_size=%d",
            new_ep_size,
            old_ep_size,
            max_ep_size,
        )

        if new_ep_size <= old_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) must be greater than current "
                    f"effective_ep_size ({old_ep_size})."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if new_ep_size > max_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) exceeds --max-ep-size "
                    f"({max_ep_size}). Restart with a larger --max-ep-size."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        from sglang.srt.elastic_ep.topology import attn_replica_size

        replica_size = attn_replica_size()
        if new_ep_size % replica_size != 0:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) would admit an incomplete "
                    f"attention replica with size {replica_size}."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if ElasticEPStateManager.is_scaling():
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "A previous scale operation has not completed yet. Wait until "
                    "all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )

        if not ElasticEPStateManager.request_scale(new_ep_size):
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "Failed to queue elastic EP scale: no elastic state or "
                    "scale already pending."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )
        if (eplb_manager := self.tp_worker.model_runner.eplb_manager) is not None:
            eplb_manager.disable_rebalance("elastic EP scale-up is pending")
        logger.debug(
            "[Elastic EP][scale] scale requested: target_ep_size=%d; "
            "waiting for a joining cohort",
            new_ep_size,
        )

        return ScaleElasticEPReqOutput(
            success=True,
            message=f"Scaling initiated from {old_ep_size} to {new_ep_size}",
            old_ep_size=old_ep_size,
            new_ep_size=new_ep_size,
            pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
            scale_phase=ElasticEPStateManager.get_scale_phase(),
        )

    def load_lora_adapter(
        self, recv_req: LoadLoRAAdapterReqInput
    ) -> LoadLoRAAdapterReqOutput:
        """In-place loading a new lora adapter from disk or huggingface."""

        result = self.tp_worker.load_lora_adapter(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def load_lora_adapter_from_tensors(
        self, recv_req: LoadLoRAAdapterFromTensorsReqInput
    ) -> LoadLoRAAdapterFromTensorsReqOutput:
        """In-place loading a new lora adapter from serialized tensors."""

        result = self.tp_worker.load_lora_adapter_from_tensors(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def unload_lora_adapter(
        self, recv_req: UnloadLoRAAdapterReqInput
    ) -> UnloadLoRAAdapterReqOutput:
        """Unload the lora adapter."""

        result = self.tp_worker.unload_lora_adapter(recv_req)
        return result

    def init_weights_send_group_for_remote_instance(
        self, recv_req: InitWeightsSendGroupForRemoteInstanceReqInput
    ):
        """Init the seed and client instance communication group."""
        success, message = self.tp_worker.init_weights_send_group_for_remote_instance(
            recv_req
        )
        return InitWeightsSendGroupForRemoteInstanceReqOutput(
            success=success, message=message
        )

    def send_weights_to_remote_instance(
        self, recv_req: SendWeightsToRemoteInstanceReqInput
    ):
        """Send the seed instance weights to the destination instance."""
        success, message = self.tp_worker.send_weights_to_remote_instance(recv_req)
        return SendWeightsToRemoteInstanceReqOutput(success=success, message=message)

    def slow_down(self, recv_req: SlowDownReqInput):
        t = recv_req.forward_sleep_time
        if t is not None and t <= 0:
            t = None
        self.forward_sleep_time = t
        return SlowDownReqOutput()

    def handle_pd_role_switch(self, recv_req: PdRoleSwitchReqInput):
        return role_switch.handle_pd_role_switch(self, recv_req)

    def _sync_disaggregation_mode_to_subcomponents(self):
        # Push the (possibly flipped) mode into sub-components that cache it.
        # object.__setattr__ because some are frozen dataclasses.
        for name in (
            "invariant_checker",
            "load_inquirer",
            "output_streamer",
            "batch_result_processor",
        ):
            comp = getattr(self, name, None)
            if comp is not None and hasattr(comp, "disaggregation_mode"):
                object.__setattr__(
                    comp, "disaggregation_mode", self.disaggregation_mode
                )

    def expert_distribution_handle(self, recv_req: ExpertDistributionReq):
        action = recv_req.action
        if action == ExpertDistributionReqType.START_RECORD:
            get_global_expert_distribution_recorder().start_record()
        elif action == ExpertDistributionReqType.STOP_RECORD:
            get_global_expert_distribution_recorder().stop_record()
        elif action == ExpertDistributionReqType.DUMP_RECORD:
            get_global_expert_distribution_recorder().dump_record()
        else:
            raise ValueError(f"Unrecognized ExpertDistributionReq value: {recv_req=}")
        return ExpertDistributionReqOutput()

    def open_session(self, recv_req: OpenSessionReqInput):
        output = self.session_controller.open(recv_req)
        if output.success and self.enable_session_radix_cache:
            self.tree_cache.open_radix_session(recv_req.session_id)
        if (
            get_parallel().pp_rank == 0
            and get_parallel().tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            return output
        return None

    def close_session(self, recv_req: CloseSessionReqInput):
        if self.enable_session_radix_cache:
            self.tree_cache.release_radix_session(recv_req.session_id)
        if (
            recv_req.session_id in self.session_controller
            or not self.enable_session_radix_cache
        ):
            self.session_controller.close(recv_req)

    def maybe_sleep_on_idle(self):
        if self.idle_sleeper is not None:
            self.idle_sleeper.maybe_sleep()

    def handle_freeze_gc(self, recv_req: FreezeGCReq):
        """Handle freeze_gc request: freeze scheduler's GC and forward to detokenizer."""
        freeze_gc("Scheduler", recv_req.gc_threshold)
        self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)
        return None

    def handle_shutdown(self, recv_req: ShutdownReq):
        # Break the event loop; the finally in run_scheduler_process releases resources.
        self.gracefully_exit = True
        return None

    def configure_logging(self, recv_req: ConfigureLoggingReq):
        if recv_req.log_level is not None:
            logging.getLogger().setLevel(recv_req.log_level.upper())
        self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)

    def handle_dumper_control(self, recv_req: DumperControlReqInput):
        from sglang.srt.debug_utils.dumper import dumper

        try:
            response: list = []
            if (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                response = dumper._http_manager.handle_request(
                    method=recv_req.method, body=recv_req.body
                )
            self.ipc_channels.send_to_tokenizer.send_output(
                DumperControlReqOutput(success=True, response=response), recv_req
            )
        except Exception as e:
            print(f"[Scheduler] handle_dumper_control error: {e}", flush=True)
            self.ipc_channels.send_to_tokenizer.send_output(
                DumperControlReqOutput(success=False, response=[], error=str(e)),
                recv_req,
            )

    # placeholder for override
    def update_cache_from_scheduler(
        self, schedule_batch: ScheduleBatch, batch_result: GenerationBatchResult
    ):
        pass


def dispatch_event_loop(scheduler: Scheduler):
    if scheduler.server_args.enable_pd_role_switch:
        return role_switch.run_event_loop_supervisor(
            scheduler,
            _dispatch_event_loop_once,
        )
    return _dispatch_event_loop_once(scheduler)


def _dispatch_event_loop_once(scheduler: Scheduler):
    # A PD role switch can select a different loop on the same scheduler.
    scheduler.enable_continuous_input_polling = False
    scheduler.enable_skip_finishing_decode = False
    disaggregation_mode: DisaggregationMode = scheduler.disaggregation_mode
    if disaggregation_mode == DisaggregationMode.NULL:
        if scheduler.enable_pdmux:
            scheduler.event_loop_pdmux()
        elif get_parallel().pp_size > 1:
            scheduler.event_loop_pp()
        elif scheduler.enable_overlap_mlx:
            scheduler.event_loop_overlap_mlx()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap()
        else:
            scheduler.event_loop_normal()
    elif disaggregation_mode == DisaggregationMode.PREFILL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_prefill()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            scheduler.event_loop_normal_disagg_prefill()
    elif disaggregation_mode == DisaggregationMode.DECODE:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_decode()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_decode()
        else:
            scheduler.event_loop_normal_disagg_decode()


def resolve_spawn_dp_rank(dp_rank: Optional[int]) -> Optional[int]:
    """Resolve the launcher DP rank, falling back to ``SGLANG_DP_RANK``."""
    if dp_rank is None and "SGLANG_DP_RANK" in os.environ:
        return int(os.environ["SGLANG_DP_RANK"])
    return dp_rank


def configure_scheduler_process(
    server_args: ServerArgs,
    gpu_id: int,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
) -> None:
    """Configure scheduler worker logging and process title.

    Runs after `publish`, so every rank it labels the process with comes from
    the context. display_* ranks are cosmetic; runtime ranks stay local.
    """
    kill_itself_when_parent_died()

    # Generate the logger prefix
    parallel = get_parallel()
    shown_dp = display_dp_rank if display_dp_rank is not None else parallel.dp_rank
    shown_tp = display_tp_rank if display_tp_rank is not None else parallel.tp_rank
    shown_moe_ep = (
        display_moe_ep_rank if display_moe_ep_rank is not None else parallel.moe_ep_rank
    )

    prefix = ""
    if shown_dp is not None:
        prefix += f" DP{shown_dp}"
    if parallel.pp_size > 1:
        prefix += f" PP{parallel.pp_rank}"
    if parallel.attn_cp_size > 1:
        prefix += f" ATTN_CP{parallel.attn_cp_rank}"
    if parallel.moe_dp_size > 1:
        prefix += f" MOE_DP{parallel.moe_dp_rank}"
    if parallel.tp_size > 1:
        prefix += f" TP{shown_tp}"
    if parallel.ep_size > 1:
        prefix += f" EP{shown_moe_ep}"

    # Config the process
    setproctitle.setproctitle(f"sglang::scheduler{prefix.replace(' ', '_')}")
    faulthandler.enable()

    # Configure the logger
    configure_logger(server_args, prefix=prefix)
    suppress_other_loggers()
    if envs.SGLANG_PD_INFLIGHT_DIAG.get():
        # The event loop logs every inflight room's state at its next pass.
        signal.signal(signal.SIGUSR2, request_inflight_diag)
        logger.info("PD inflight diag: SIGUSR2 logs every inflight room's transfer state")
    if envs.SGLANG_FAULTHANDLER_SIGUSR2.get():
        # For a hang watcher: every thread's stack (KV transfer workers too) to stderr.
        faulthandler.register(
            signal.SIGUSR2, all_threads=True, chain=envs.SGLANG_PD_INFLIGHT_DIAG.get()
        )
        logger.info("faulthandler: SIGUSR2 dumps all thread stacks to stderr")

    # Set cpu affinity to this gpu process
    if envs.SGLANG_SET_CPU_AFFINITY.get():
        set_gpu_proc_affinity(gpu_id)
    if not envs.SGLANG_NUMA_BIND_V2.get():
        numa_node = get_numa_node_if_available(server_args, gpu_id)
        if numa_node is not None:
            numa_bind_to_node(numa_node)


def run_scheduler_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: Optional[int],
    pipe_writer,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
):
    # Load plugins so hooks can override Scheduler and its dependencies.
    load_plugins()
    dp_rank = resolve_spawn_dp_rank(dp_rank)
    # Placement is needed before publish(): TP/PP select a WORLD rank;
    # ordinary DP replicas have separate WORLDs and need an explicit DP rank.
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
            dp_rank=dp_rank,
            gpu_id=gpu_id,
        ),
    )
    configure_scheduler_process(
        server_args,
        gpu_id,
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )
    parent_process = psutil.Process().parent()

    # Set up tracing
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "Scheduler"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill Scheduler"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode Scheduler"
        trace_set_thread_info(thread_label, tp_rank, dp_rank, pp_rank)

    # Create a scheduler and run the event loop
    scheduler = None
    try:
        scheduler = Scheduler(server_args, port_args)

        # Send initialization info back to the parent process
        pipe_writer.send(scheduler.get_init_info())

        # Run the event loop (blocks until a ShutdownReq sets gracefully_exit)
        scheduler.run_event_loop()

    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"Scheduler hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)
        # Opt-in: SIGKILL the pgroup so sibling ranks don't spew thousands
        # of NCCL/TCPStore tracebacks before they finally die.
        if envs.SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION.get():
            try:
                os.killpg(os.getpgrp(), signal.SIGKILL)
            except Exception:
                pass
    finally:
        if scheduler is not None:
            # FPM has a background ZMQ publisher thread that needs explicit
            # teardown to flush queued metrics and close the socket cleanly.
            scheduler.metrics_reporter._shutdown_fpm()
            # Stop the async D2H copy worker thread if any.
            if scheduler.async_d2h_worker is not None:
                scheduler.async_d2h_worker.shutdown()
                scheduler.async_d2h_worker = None
            # Graceful path only: on the exception path the GPU may be wedged
            # and the synchronize() in destroy() could itself hang.
            if scheduler.gracefully_exit:
                scheduler.release_host_resources()
                # Last: anything above may still need a working communicator.
                abort_distributed_environment()


def _make_abort_req(
    req: Req, finished_reason: Optional[FinishReasonDict] = None
) -> AbortReq:
    return AbortReq(
        rid=req.rid,
        finished_reason=finished_reason,
        weight_versions=compute_weight_version_spans(
            req.weight_version_events,
            current_version=get_serving().weight_version,
            num_output_tokens=len(req.output_ids),
        ),
    )
