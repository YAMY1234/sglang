"""Skip the target prefill forward for one-token warmup primers on Muse Spark PP.

For throughput and mechanism screening only. The scheduler still allocates the
batch, runs the usual cache hooks, materializes draft KV and transfers KV to D.
PP0 admits fills between ARM and OFF. Its decision travels in the existing PP
proxy so all stages agree even if a chunk is in flight when OFF arrives.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

FILL_KEY = "__warmup_fill__"
_END_KEY = "__warmup_fill_end__"
_GENERATE_TYPES = (TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput)


class WarmupFillCtl(msgspec.Struct):
    kind: str
    reason: str


def _wrap(obj, name, replacement):
    """Keep class-level hooks installed later, including Atrium's run_batch hook."""
    if name in vars(obj):
        original = vars(obj)[name]
    else:

        def original(*args, **kwargs):
            return getattr(type(obj), name)(obj, *args, **kwargs)

        original.from_class = True
    setattr(obj, name, replacement)
    return original


def _unwrap(obj, name, original):
    if getattr(original, "from_class", False):
        delattr(obj, name)
    else:
        setattr(obj, name, original)


class _Template:
    """T and B are symbolic. Integer dimensions stay constant at any batch size."""

    def __init__(self, specs):
        self.specs = specs

    def full(self, key, num_tokens, bs, device, fill_value=0):
        spec, dtype = self.specs[key]
        shape = tuple(num_tokens if d == "T" else bs if d == "B" else d for d in spec)
        return torch.full(shape, fill_value, dtype=dtype, device=device)


class WarmupFill:
    def __init__(
        self,
        scheduler: Scheduler,
        off_file: str,
        token: int,
        arm_file: str = "",
        max_reqs: int = 0,
        poll_s: float = 1.0,
    ):
        self.sched = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.pp_group = scheduler.pp_group
        self.token = token
        self.arm_file = arm_file
        self.off_file = off_file
        self.max_reqs = max_reqs
        self.poll_s = poll_s
        self.armed = not arm_file
        self.off = False
        self.armed_at = time.time() if self.armed else None
        self.off_at = None
        self.off_reason = None
        self.reqs_after_arm = 0
        self.skipped_batches = 0
        self.skipped_tokens = 0
        self.in_flight_after_off = 0
        self._arm_ctl = None
        self._off_ctl = None

    def install(self):
        runner = self.runner
        if (
            runner.hisparse_coordinator is not None
            or runner.req_to_token_pool.holds_state_slots
        ):
            raise RuntimeError(
                "Warmup fill requires attention-only Muse Spark KV pools"
            )
        if not 0 <= self.token < runner.model_config.vocab_size:
            raise ValueError(
                f"SGLANG_WARMUP_FILL_TOKEN={self.token} outside the vocabulary"
            )
        self._kv_rows = self._kv_zero_rows()
        provider = getattr(runner.model, "get_warmup_fill_output_specs", None)
        if provider is None:
            raise RuntimeError(
                "Warmup fill: model has no exact output layout declaration"
            )
        self._templates = {
            mode: _Template(provider(runner.dtype, mode)) for mode in CaptureHiddenMode
        }
        logger.info(
            "Warmup fill: output template PP%d source=%s %s; KV buffers full=%d swa=%d",
            self.pp_group.rank_in_group,
            provider.__qualname__,
            {mode.name: t.specs for mode, t in self._templates.items()},
            len(self._kv_rows[0]),
            len(self._kv_rows[1]),
        )

        sched = self.sched
        self._orig_run = _wrap(sched, "run_batch", self.run_batch)
        if self.pp_group.is_first_rank:
            self._orig_budget = _wrap(
                sched, "init_req_max_new_tokens", self.init_req_max_new_tokens
            )
        dispatcher = sched._request_dispatcher
        dispatcher._mapping[WarmupFillCtl] = self.on_ctl
        self._orig_gen = {}
        if self.max_reqs > 0:
            for typ in _GENERATE_TYPES:
                if typ in dispatcher._mapping:
                    handler = dispatcher._mapping[typ]
                    self._orig_gen[typ] = handler
                    dispatcher._mapping[typ] = self._counting(handler)
        dispatcher._mro_cache.clear()
        self._polls = self.pp_group.is_first_rank and bool(
            self.arm_file or self.off_file
        )
        if self._polls:
            self._orig_poll = _wrap(
                sched, "_poll_timeout_aborts", self.poll_timeout_aborts
            )
        if self.arm_file or self.off_file or self.max_reqs > 0:
            threading.Thread(
                target=self._monitor_controls,
                name="warmup-fill-control",
                daemon=True,
            ).start()
        internal = getattr(sched, "internal_state", None)
        if internal is not None:
            original = internal.get_internal_state

            def get_internal_state(req):
                out = original(req)
                out.internal_state["warmup_fill"] = self.stats()
                return out

            internal.get_internal_state = get_internal_state

    @property
    def active(self):
        return self.armed and not self.off

    def stats(self):
        """Expose live counters through the scheduler's existing internal-state RPC."""
        return {
            "active": self.active,
            "armed_at_unix": self.armed_at,
            "off_at_unix": self.off_at,
            "off_reason": self.off_reason,
            "reqs_after_arm": self.reqs_after_arm,
            "warmup_fill_skipped_batches": self.skipped_batches,
            "warmup_fill_skipped_tokens": self.skipped_tokens,
            "in_flight_after_off": self.in_flight_after_off,
        }

    def _poll_control_files(self):
        # Only the watcher does filesystem I/O. A published control lives until
        # its dispatch (a paused scheduler can postpone delivery).
        if self.arm_file and self._arm_ctl is None and os.path.exists(self.arm_file):
            self._arm_ctl = WarmupFillCtl("arm", self.arm_file)
        if self.off_file and self._off_ctl is None and os.path.exists(self.off_file):
            self._off_ctl = WarmupFillCtl("off", self.off_file)

    def _monitor_controls(self):
        # Each stage reports its own transitions. Only PP0 touches the files.
        # File operations and logging can block, so keep both off the scheduler.
        rank = self.pp_group.rank_in_group
        report_arm = bool(self.arm_file)
        next_stats = time.monotonic() + 30
        while True:
            if self._polls:
                self._poll_control_files()
            if report_arm and self.armed_at is not None:
                logger.info(
                    "Warmup fill ARMED (%s) PP%d: %s", self.arm_file, rank, self.stats()
                )
                report_arm = False
            if self.off_reason is not None:
                logger.info(
                    "Warmup fill OFF (%s) PP%d: %s", self.off_reason, rank, self.stats()
                )
                return
            now = time.monotonic()
            if self.active and now >= next_stats:
                logger.info("Warmup fill stats PP%d: %s", rank, self.stats())
                next_stats = now + 30
            time.sleep(self.poll_s)

    def poll_timeout_aborts(self):
        reqs = self._orig_poll()
        if self._arm_ctl is not None and not self.armed:
            reqs = [*reqs, self._arm_ctl]
        if self._off_ctl is not None and not self.off:
            reqs = [*reqs, self._off_ctl]
        return reqs

    def init_req_max_new_tokens(self, req):
        # The native P scheduler caps every PD handoff at one token. Preserve
        # the requested budget on the Req so chunking does not lose its identity.
        req._warmup_fill_one_token = req.sampling_params.max_new_tokens == 1
        return self._orig_budget(req)

    def _counting(self, handler):
        def handle(recv_req):
            if self.active:
                reqs = (
                    recv_req.batch
                    if isinstance(recv_req, BatchTokenizedGenerateReqInput)
                    else (recv_req,)
                )
                # Busy ranks can drop health checks locally; they never count.
                self.reqs_after_arm += sum(
                    not is_health_check_generate_req(r) for r in reqs
                )
                if self.reqs_after_arm > self.max_reqs:
                    self._latch_off(
                        f"generate request {self.reqs_after_arm} > SGLANG_WARMUP_FILL_MAX_REQS"
                    )
            return handler(recv_req)

        return handle

    def on_ctl(self, ctl):
        if ctl.kind == "arm" and not self.armed and not self.off:
            self.armed = True
            self.armed_at = time.time()
        elif ctl.kind == "off":
            self._latch_off(ctl.reason)

    def _latch_off(self, reason):
        if self.off:
            return
        self.off = True
        self.off_at = time.time()
        self.off_reason = reason
        if self.pp_group.is_first_rank:
            _unwrap(self.sched, "init_req_max_new_tokens", self._orig_budget)
        if self._polls:
            _unwrap(self.sched, "_poll_timeout_aborts", self._orig_poll)
        dispatcher = self.sched._request_dispatcher
        dispatcher._mapping.update(self._orig_gen)
        dispatcher._mro_cache.clear()

    @staticmethod
    def eligible(batch):
        return (
            batch.forward_mode == ForwardMode.EXTEND
            and not batch.return_logprob
            and all(getattr(req, "_warmup_fill_one_token", False) for req in batch.reqs)
        )

    def run_batch(self, batch, pp_proxy_tensors=None):
        if self.pp_group.is_first_rank:
            skip = self.active and self.eligible(batch)
            end = self.off
        else:
            # The tag belongs to this microbatch. Locally receiving OFF can
            # overlap an earlier fill already traveling down the pipeline.
            tensors = pp_proxy_tensors.tensors
            skip = tensors.pop(FILL_KEY, None) is not None
            end = tensors.pop(_END_KEY, None) is not None

        if skip:
            original = _wrap(self.runner, "_forward_raw", self.fake_forward_raw)
            try:
                result = self._orig_run(batch, pp_proxy_tensors)
            finally:
                _unwrap(self.runner, "_forward_raw", original)
            self.skipped_batches += 1
            self.skipped_tokens += int(batch.extend_num_tokens or 0)
            self.in_flight_after_off += int(self.off)
        else:
            result = self._orig_run(batch, pp_proxy_tensors)

        if (skip or end) and not self.pp_group.is_last_rank:
            result.pp_hidden_states_proxy_tensors.tensors[
                FILL_KEY if skip else _END_KEY
            ] = 1
        if end:
            # The first ordinary proxy after OFF follows every earlier fill on
            # the same PP channel. No fill wrapper remains on subsequent batches.
            _unwrap(self.sched, "run_batch", self._orig_run)
        return result

    def fake_forward_raw(self, forward_batch, pp_proxy_tensors=None):
        from sglang.srt.model_executor.model_runner import ModelRunnerOutput

        # Preserve the real forward's stream ordering against incoming cache
        # reads. The transfer counter can be installed by Atrium after boot.
        counter = self.runner.token_to_kv_pool.layer_transfer_counter
        if counter is not None:
            for layer in range(counter.num_layers):
                counter.wait_until(layer)
        self._zero_fill(forward_batch)
        tmpl = self._templates[forward_batch.capture_hidden_mode]
        num_tokens = forward_batch.input_ids.shape[0]
        bs = forward_batch.batch_size
        device = forward_batch.input_ids.device
        fields = {
            key: tmpl.full(
                key, num_tokens, bs, device, -1e4 if key == "next_token_logits" else 0
            )
            for key in tmpl.specs
        }
        if self.pp_group.is_last_rank:
            fields["next_token_logits"][:, self.token] = 0
            output = LogitsProcessorOutput(
                **fields, mm_input_embeds=forward_batch.mm_input_embeds
            )
        else:
            output = PPProxyTensors(fields)
        return ModelRunnerOutput(logits_output=output, can_run_graph=False)

    def _kv_zero_rows(self):
        """Declare transferred K/V byte rows separately in each physical ID space."""
        pool = self.runner.token_to_kv_pool
        groups = []
        for side, info in (
            (pool.full_kv_pool, pool.get_contiguous_buf_infos()),
            (pool.swa_kv_pool, pool.get_state_buf_infos()),
        ):
            if hasattr(side, "get_kv_scale_buf_infos"):
                raise RuntimeError(
                    "Warmup fill: separate KV scales have no zero-fill rule"
                )
            rows = []
            for buf, desc in zip(
                side._pd_registerable_tensors(), side._kv_buffer_descs, strict=True
            ):
                # Zero only newly written tokens. Other tokens on a partially
                # occupied page can belong to a live or a cached prefix.
                if desc.tokens_per_row != 1:
                    raise RuntimeError(
                        "Warmup fill requires token-major KV transfer buffers"
                    )
                rows.append(buf.view(torch.uint8).view(-1, desc.row_bytes))
            ptrs, lengths, _ = info
            declared = {row.data_ptr() for row in rows}
            if any(
                ptr not in declared
                for ptr, length in zip(ptrs, lengths, strict=True)
                if length
            ):
                raise RuntimeError(
                    f"Warmup fill: transferred buffers of {type(side).__name__} have no zero-fill rule"
                )
            groups.append(tuple(rows))
        return tuple(groups)

    def _zero_fill(self, forward_batch):
        # IterationIds.bind supplies full physical slots. TRTLLM MHA indexes
        # window KV with this same runner's planned SWA write IDs (including
        # its sink for tokens outside the window).
        full_rows, swa_rows = self._kv_rows
        full_ids = forward_batch.out_cache_loc.to(torch.int64)
        swa_ids = self.runner.runner_ids.write_ids(
            forward_batch, IdSpaceKind.SLIDING_WINDOW
        ).to(torch.int64)
        for rows in full_rows:
            rows.index_fill_(0, full_ids, 0)
        for rows in swa_rows:
            rows.index_fill_(0, swa_ids, 0)


def install(scheduler: Scheduler):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        return None
    parallel = get_parallel()
    if parallel.tp_size != 1 or parallel.pp_size != 4 or parallel.attn_dp_enabled:
        raise RuntimeError("Warmup fill requires Muse Spark PP4 TP1 prefill")
    fill = WarmupFill(
        scheduler,
        off_file=envs.SGLANG_WARMUP_FILL_OFF_FILE.get() or "",
        arm_file=envs.SGLANG_WARMUP_FILL_ARM_FILE.get() or "",
        max_reqs=envs.SGLANG_WARMUP_FILL_MAX_REQS.get(),
        token=envs.SGLANG_WARMUP_FILL_TOKEN.get(),
    )
    fill.install()
    return fill
