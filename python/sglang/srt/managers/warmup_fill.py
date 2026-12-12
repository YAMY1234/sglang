"""Synthetic GLM PD prefill for throughput experiments.

Only PP0 decides which microbatches skip the target model. Its decision rides
the existing PP proxy. ARM/OFF ride the ordered request relay so a stage
can restore its native methods as soon as it has consumed every tagged proxy.
Only PP0 counts incoming user requests, irrespective of prefill chunking.
"""

import logging
import os
import time
from dataclasses import dataclass

from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)

FILL_KEY = "__warmup_fill__"


@dataclass(frozen=True)
class WarmupFillCtl:
    kind: str
    reason: str
    requests: int = 0
    skipped_batches: int = 0


class WarmupFill:
    def __init__(self, scheduler, kv, output, arm_file, off_file, max_reqs):
        self.scheduler = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.group = scheduler.pp_group
        self.kv = kv
        self.output = output
        self.arm_file = arm_file
        self.off_file = off_file
        self.max_reqs = max_reqs
        self.armed = not arm_file
        self.off = False
        self.off_reason = None
        self.requests = 0
        self.skipped_batches = 0
        self.skipped_tokens = 0
        self.decision_mismatch = 0
        self.skip_now = False
        self.next_poll = 0.0
        self.overrides = []
        self.cutoff = None

    def _wrap(self, obj, name, wrapper):
        # Preserve existing instance hooks; follow class hooks installed later
        # (e.g. by the Atrium Scheduler.__init__ AFTER hook).
        had_override = name in vars(obj)
        original = vars(obj).get(name)
        self.overrides.append((obj, name, had_override, original))
        setattr(obj, name, wrapper)
        if had_override:
            return original

        def call_class(*args, **kwargs):
            return getattr(type(obj), name)(obj, *args, **kwargs)

        return call_class

    def install(self):
        sched = self.scheduler
        self.run_native = self._wrap(sched, "run_batch", self.run_batch)
        self.forward_native = self._wrap(self.runner, "_forward_raw", self.forward_raw)
        dispatcher = sched._request_dispatcher
        dispatcher._mapping[WarmupFillCtl] = self.on_control
        dispatcher._mro_cache.clear()
        if self.group.is_first_rank and (
            self.arm_file or self.off_file or self.max_reqs
        ):
            self.recv_native = self._wrap(
                sched.request_receiver, "recv_requests", self.recv_requests
            )
        # The native internal-state endpoint is outside batch processing.
        native_state = sched.internal_state.get_internal_state

        def get_internal_state(req):
            result = native_state(req)
            result.internal_state["warmup_fill"] = self.stats()
            return result

        sched.internal_state.get_internal_state = get_internal_state
        self._log("installed")

    def stats(self):
        return {
            "pp_rank": self.group.rank_in_group,
            "armed": self.armed,
            "off": self.off,
            "off_reason": self.off_reason,
            "reqs_after_arm": self.requests,
            "warmup_fill_skipped_batches": self.skipped_batches,
            "warmup_fill_skipped_tokens": self.skipped_tokens,
            "decision_mismatch": self.decision_mismatch,
        }

    def _log(self, event):
        logger.info(
            "Warmup fill %s PP%d: %s", event, self.group.rank_in_group, self.stats()
        )

    def recv_requests(self, *args, **kwargs):
        # PP0 only. These controls are ordinary Python objects on the existing
        # PP request relay. No extra message or collective is required.
        reqs = self.recv_native(*args, **kwargs)
        arm = False
        off_reason = None
        now = time.monotonic()
        if now >= self.next_poll:
            self.next_poll = now + 1
            arm = not self.armed and self.arm_file and os.path.exists(self.arm_file)
            if self.off_file and os.path.exists(self.off_file):
                off_reason = self.off_file
        if self.max_reqs and (arm or self.armed) and off_reason is None:
            for req in reqs:
                if isinstance(req, TokenizedGenerateReqInput):
                    self.requests += int(not is_health_check_generate_req(req))
                elif isinstance(req, BatchTokenizedGenerateReqInput):
                    self.requests += sum(
                        not is_health_check_generate_req(r) for r in req.batch
                    )
            if self.requests > self.max_reqs:
                off_reason = "SGLANG_WARMUP_FILL_MAX_REQS"
        if off_reason is not None:
            # No new microbatch has launched since this count was taken. A
            # follower can receive OFF before its last tagged proxy arrives.
            ctl = WarmupFillCtl("off", off_reason, self.requests, self.skipped_batches)
            return [ctl, *reqs]
        if arm:
            return [WarmupFillCtl("arm", self.arm_file), *reqs]
        return reqs

    def on_control(self, ctl):
        if ctl.kind == "arm" and not self.armed and self.cutoff is None:
            self.armed = True
            self._log("ARM")
        elif ctl.kind == "off" and self.cutoff is None:
            self.requests = ctl.requests
            self.cutoff = ctl.skipped_batches
            self.off_reason = ctl.reason
            self._finish_if_drained()

    def _finish_if_drained(self):
        if self.skipped_batches < self.cutoff:
            return
        if self.skipped_batches != self.cutoff:
            self.decision_mismatch += 1
            self._log("OFF count mismatch")
        self.off = True
        for obj, name, had_override, original in self.overrides:
            if had_override:
                setattr(obj, name, original)
            else:
                delattr(obj, name)
        self._log("OFF")

    @staticmethod
    def eligible(batch):
        # On this pin is_extend() also covers verify, mixed and dLLM batches.
        return (
            batch.forward_mode == ForwardMode.EXTEND
            and not batch.return_logprob
            and bool(batch.reqs)
            and all(req.sampling_params.max_new_tokens == 1 for req in batch.reqs)
        )

    def run_batch(self, batch, pp_proxy_tensors=None):
        eligible = self.armed and self.eligible(batch)
        if self.group.is_first_rank:
            skip = eligible
        else:
            skip = (
                pp_proxy_tensors is not None
                and pp_proxy_tensors.tensors.pop(FILL_KEY, None) is not None
            )
            if skip != eligible and (skip or self.cutoff is None):
                self.decision_mismatch += 1
                self._log("decision mismatch")

        self.skip_now = skip
        before = self.skipped_batches
        try:
            result = self.run_native(batch, pp_proxy_tensors)
        finally:
            self.skip_now = False
        if self.skipped_batches - before != int(skip):
            self.decision_mismatch += 1
            self._log("target call count mismatch")
            raise RuntimeError("Warmup fill expected exactly one skipped target forward")
        if skip and not self.group.is_last_rank:
            result.pp_hidden_states_proxy_tensors.tensors[FILL_KEY] = 1
        if self.cutoff is not None:
            self._finish_if_drained()
        return result

    def forward_raw(self, forward_batch, pp_proxy_tensors, *args, **kwargs):
        if not self.skip_now:
            return self.forward_native(forward_batch, pp_proxy_tensors, *args, **kwargs)
        self.kv.zero(forward_batch)
        output = self.output.make(forward_batch)
        self.skipped_batches += 1
        self.skipped_tokens += forward_batch.input_ids.shape[0]
        return output


def install(scheduler):
    from sglang.srt.managers.warmup_fill_kv import GLMWarmupKV
    from sglang.srt.managers.warmup_fill_output import GLMWarmupOutput

    runner = scheduler.tp_worker.model_runner
    max_reqs = int(os.environ.get("SGLANG_WARMUP_FILL_MAX_REQS", "0"))
    if max_reqs < 0:
        raise ValueError("SGLANG_WARMUP_FILL_MAX_REQS must be nonnegative")
    # AgentX rejects empty completions. Use an ordinary printable token from
    # the mounted tokenizer (the checkpoint declares token zero as BOS).
    (token,) = scheduler.tokenizer.encode("A", add_special_tokens=False)
    fill = WarmupFill(
        scheduler,
        GLMWarmupKV(runner),
        GLMWarmupOutput(runner, token=token),
        os.environ.get("SGLANG_WARMUP_FILL_ARM_FILE", ""),
        os.environ.get("SGLANG_WARMUP_FILL_OFF_FILE", ""),
        max_reqs,
    )
    fill.install()
