"""Warmup fill (SGLANG_WARMUP_FILL=1; mechanism tests only, never scored or accuracy runs).

On a PD prefill server, a prefill batch made only of max_new_tokens == 1 requests skips the target
model forward on every PP stage while fill is active. Under Dynamo every prefill request carries
max_tokens = 1 (its prefill router overrides it), so the real warmup boundary is the control below. Everything around the forward runs as normal:
page allocation, radix insert, the HiCache / Atrium layer waits, the P->D KV transfer and the DFlash
draft-KV materialization (which then projects zero hidden states). The new KV rows and the batch's
recurrent-state slots are zero-filled, the last stage samples a fixed token.

PP: PP0 decides per batch and tags its zero-valued proxy with FILL_KEY; later stages follow the tag.
Control is in-band, so every stage changes state at the same point of the relayed request stream:
- arm: SGLANG_WARMUP_FILL_ARM_FILE appears (PP0 polls it and injects a WarmupFillCtl into the
  timeout-abort channel); without an arm file fill is active from boot.
- off: SGLANG_WARMUP_FILL_OFF_FILE appears (same path), or the generate request number
  SGLANG_WARMUP_FILL_MAX_REQS + 1 after arming is received (counted identically on every stage).
Off is final: the fake forward is uninstalled and nothing re-arms it. Installed at scheduler init
only when SGLANG_WARMUP_FILL is on; nothing changes otherwise.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import BatchTokenizedGenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

FILL_KEY = "__warmup_fill__"
_STATS_LOG_S = 30.0
_GENERATE_TYPES = (TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput)


class WarmupFillCtl(msgspec.Struct):
    kind: str  # "arm" or "off"
    reason: str


def _shape_spec(t: torch.Tensor, num_tokens: int, bs: int) -> Optional[Tuple]:
    if num_tokens == bs:
        return None
    return tuple("T" if d == num_tokens else "B" if d == bs else d for d in t.shape)


def _merge_spec(a: Tuple, b: Tuple) -> Optional[Tuple]:
    """Two captures from batches with different sizes: a dim is symbolic only if both say so."""
    if len(a) != len(b):
        return None
    out = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        else:
            return None
    return tuple(out)


def _wrap(obj, name: str, wrapper):
    """Install an instance-level wrapper; the original is looked up on the class per call, so a
    class-level hook installed later (an Atrium plugin hook) still runs underneath."""
    if name in vars(obj):
        orig = vars(obj)[name]
    else:
        def orig(*args, **kwargs):
            return getattr(type(obj), name)(obj, *args, **kwargs)

        orig.from_class = True
    setattr(obj, name, wrapper)
    return orig


def _unwrap(obj, name: str, orig) -> None:
    if getattr(orig, "from_class", False):
        delattr(obj, name)
    else:
        setattr(obj, name, orig)


class _Template:
    """Per-stage output layout of the real forward, learned from two real extend batches of different size."""

    def __init__(self):
        self.specs: Optional[Dict[str, Tuple[Tuple, torch.dtype]]] = None
        self.extras: Dict[str, Any] = {}
        self._first: Optional[Tuple[Dict, int, int]] = None

    @property
    def ready(self) -> bool:
        return self.specs is not None

    def observe(self, ret, num_tokens: int, bs: int) -> None:
        if self.ready:
            return
        specs, extras = {}, {}
        if isinstance(ret, PPProxyTensors):
            items = ret.tensors.items()
        else:
            items = ((f.name, getattr(ret, f.name)) for f in dataclasses.fields(ret))
        for key, value in items:
            if isinstance(value, torch.Tensor):
                spec = _shape_spec(value, num_tokens, bs)
                if spec is None:
                    return
                specs[key] = (spec, value.dtype)
            elif value is not None:
                extras[key] = value
        # A fixed dim equal to T or B in one batch must differ from it in the other, so both must change.
        if self._first is None or self._first[1] == num_tokens or self._first[2] == bs:
            self._first = (specs, num_tokens, bs)
            return
        prev = self._first[0]
        if prev.keys() != specs.keys():
            self._first = (specs, num_tokens, bs)
            return
        merged = {}
        for key, (spec, dtype) in specs.items():
            m = _merge_spec(prev[key][0], spec)
            if m is None or prev[key][1] != dtype:
                self._first = (specs, num_tokens, bs)
                return
            merged[key] = (m, dtype)
        self.specs, self.extras = merged, extras
        logger.info(
            "Warmup fill: output template %s%s",
            {k: (s, str(d)) for k, (s, d) in merged.items()},
            f", non-tensor fields left unset: {sorted(extras)}" if extras else "",
        )

    def zeros(self, key: str, num_tokens: int, bs: int, device) -> torch.Tensor:
        spec, dtype = self.specs[key]
        shape = [num_tokens if d == "T" else bs if d == "B" else d for d in spec]
        return torch.zeros(shape, dtype=dtype, device=device)


class WarmupFill:
    def __init__(
        self,
        scheduler: "Scheduler",
        off_file: str,
        token: int,
        arm_file: str = "",
        max_reqs: int = 0,
        poll_s: float = 1.0,
    ):
        self.sched = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.pp_group = scheduler.pp_group
        self.off_file = off_file
        self.arm_file = arm_file
        self.max_reqs = max_reqs
        self.token = token
        self.poll_s = poll_s
        self.armed = not arm_file
        self.off = False
        self.armed_at: Optional[float] = time.time() if self.armed else None
        self.off_at: Optional[float] = None
        self.off_reason: Optional[str] = None
        self.reqs_after_arm = 0
        self.skipped_batches = 0
        self.skipped_tokens = 0
        self.after_off_skips = 0
        self.decision_mismatch = 0
        self.no_template = 0
        self._skip_now = False
        self._template = _Template()
        self._poll_at = 0.0
        self._log_at = time.monotonic() + _STATS_LOG_S
        self._kv_rows: Optional[List[Tuple[torch.Tensor, int]]] = None

    # ---- install / uninstall -------------------------------------------------------------------
    def _check_supported(self) -> None:
        """Fail at boot, before any GPU time is spent on a warmup, where the zero-fill has no exact rule."""
        runner = self.runner
        if runner.kv_index_translator.is_translating or runner.hisparse_coordinator is not None:
            raise RuntimeError("Warmup fill: out_cache_loc must index the KV pool directly (no unified pool / hisparse)")
        if getattr(runner.req_to_token_pool, "mamba_ckpt_pool", None) is not None:
            raise RuntimeError("Warmup fill: Mamba checkpoint pools are not zero-filled")
        inner = getattr(runner.token_to_kv_pool, "full_kv_pool", None) or runner.token_to_kv_pool
        if any(t.numel() for t in getattr(inner, "_compress_tail_k", None) or ()):
            raise RuntimeError("Warmup fill: DSA compress-tail buffers are not zero-filled")
        vocab = runner.model_config.vocab_size
        if not 0 <= self.token < vocab:
            raise ValueError(f"SGLANG_WARMUP_FILL_TOKEN={self.token} outside the vocabulary [0, {vocab})")
        self._kv_zero_rows()

    def install(self) -> None:
        self._check_supported()
        sched = self.sched
        self._orig_run_batch = _wrap(sched, "run_batch", self.run_batch)
        self._orig_forward_raw = _wrap(self.runner, "_forward_raw", self.forward_raw)
        dispatcher = sched._request_dispatcher
        dispatcher._mapping[WarmupFillCtl] = self.on_ctl
        self._orig_gen = {t: dispatcher._mapping[t] for t in _GENERATE_TYPES if t in dispatcher._mapping}
        if self.max_reqs > 0:
            for t, fn in self._orig_gen.items():
                dispatcher._mapping[t] = self._counting(fn)
        dispatcher._mro_cache.clear()
        self._polls = self.pp_group.is_first_rank and bool(self.off_file or self.arm_file)
        if self._polls:
            self._orig_poll = _wrap(sched, "_poll_timeout_aborts", self.poll_timeout_aborts)
        internal = getattr(sched, "internal_state", None)
        if internal is not None:
            orig_state = internal.get_internal_state

            def get_internal_state(recv_req):
                out = orig_state(recv_req)
                out.internal_state["warmup_fill"] = self.stats()
                return out

            internal.get_internal_state = get_internal_state
        logger.info(
            "Warmup fill installed (mechanism tests only) on PP%d: %s; off at file %s or after %s generate "
            "requests; fixed first token %d.",
            self.pp_group.rank_in_group,
            "armed" if self.armed else f"arms at {self.arm_file}",
            self.off_file or "<none>",
            self.max_reqs or "<no cap>",
            self.token,
        )

    @property
    def active(self) -> bool:
        return self.armed and not self.off

    def stats(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "armed_at_unix": self.armed_at,
            "off_reason": self.off_reason,
            "reqs_after_arm": self.reqs_after_arm,
            "warmup_fill_skipped_batches": self.skipped_batches,
            "warmup_fill_skipped_tokens": self.skipped_tokens,
            "after_off_skips": self.after_off_skips,
            "decision_mismatch": self.decision_mismatch,
            "no_template_batches": self.no_template,
            "off_at_unix": self.off_at,
        }

    def _log_stats(self, why: str) -> None:
        logger.info("Warmup fill %s PP%d: %s", why, self.pp_group.rank_in_group, self.stats())

    # ---- control -----------------------------------------------------------------------------
    def poll_timeout_aborts(self):
        reqs = self._orig_poll()
        now = time.monotonic()
        if now < self._poll_at:
            return reqs
        self._poll_at = now + self.poll_s
        # Re-sent each poll until this rank's own state shows it (a skipped receive drops local_reqs).
        for kind, path, done in (("arm", self.arm_file, self.armed), ("off", self.off_file, self.off)):
            if path and not done and os.path.exists(path):
                reqs = [*reqs, WarmupFillCtl(kind=kind, reason=path)]
        return reqs

    def _counting(self, handler):
        def handle(recv_req):
            if self.active:
                # Health checks are dispatched or dropped by each stage's own idleness: never counted.
                reqs = recv_req.batch if isinstance(recv_req, BatchTokenizedGenerateReqInput) else [recv_req]
                self.reqs_after_arm += sum(not is_health_check_generate_req(r) for r in reqs)
                if self.reqs_after_arm > self.max_reqs:
                    self._latch_off(f"generate request {self.reqs_after_arm} > SGLANG_WARMUP_FILL_MAX_REQS")
            return handler(recv_req)

        return handle

    def on_ctl(self, ctl: WarmupFillCtl) -> None:
        if ctl.kind == "arm" and not self.armed and not self.off:
            self.armed = True
            self.armed_at = time.time()
            self._log_stats(f"ARMED ({ctl.reason})")
        elif ctl.kind == "off":
            self._latch_off(ctl.reason)
        return None

    def _latch_off(self, reason: str) -> None:
        if self.off:
            return
        self.off = True
        self.off_at = time.time()
        self.off_reason = reason
        # The fake forward can no longer be reached; keep only the run_batch check that counts violations.
        _unwrap(self.runner, "_forward_raw", self._orig_forward_raw)
        dispatcher = self.sched._request_dispatcher
        for t, fn in self._orig_gen.items():
            dispatcher._mapping[t] = fn
        dispatcher._mro_cache.clear()
        if self._polls:
            _unwrap(self.sched, "_poll_timeout_aborts", self._orig_poll)
        self._log_stats(f"OFF ({reason})")

    # ---- per batch -----------------------------------------------------------------------------
    @staticmethod
    def eligible(batch) -> bool:
        mode = batch.forward_mode
        if not mode.is_extend() or mode.is_split_prefill() or batch.return_logprob:
            return False
        return all(req.sampling_params.max_new_tokens == 1 for req in batch.reqs)

    def run_batch(self, batch, pp_proxy_tensors=None):
        marker = None
        if pp_proxy_tensors is not None:
            marker = pp_proxy_tensors.tensors.pop(FILL_KEY, None)
        eligible = self.active and self.eligible(batch)
        ready = self._template.ready
        if self.pp_group.is_first_rank:
            skip = eligible and ready
        else:
            if marker is not None and not eligible:
                self.decision_mismatch += 1
                logger.error("Warmup fill: PP0 skipped a batch PP%d holds ineligible", self.pp_group.rank_in_group)
            # After this stage latched off its fake forward is gone: a late tag runs the real forward on the
            # zero proxy, which keeps the protocol and is counted below.
            skip = marker is not None and ready and not self.off
        if (marker is not None or skip) and self.off:
            self.after_off_skips += 1
        if (eligible or marker is not None) and not ready:
            self.no_template += 1
        self._skip_now = skip
        try:
            result = self._orig_run_batch(batch, pp_proxy_tensors)
        finally:
            self._skip_now = False
        if skip:
            self.skipped_batches += 1
            self.skipped_tokens += int(batch.extend_num_tokens or 0)
            if not self.pp_group.is_last_rank:
                result.pp_hidden_states_proxy_tensors.tensors[FILL_KEY] = 1
        elif marker is not None and not self.pp_group.is_last_rank:
            # This stage ran the real forward (no template yet); later stages still follow PP0.
            result.pp_hidden_states_proxy_tensors.tensors[FILL_KEY] = 1
        if self.active and time.monotonic() >= self._log_at:
            self._log_at = time.monotonic() + _STATS_LOG_S
            self._log_stats("stats")
        return result

    def forward_raw(self, forward_batch, pp_proxy_tensors, *args, **kwargs):
        if not self._skip_now:
            ret = self._orig_forward_raw(forward_batch, pp_proxy_tensors, *args, **kwargs)
            if not self._template.ready and forward_batch.forward_mode.is_extend():
                self._template.observe(
                    ret.logits_output, forward_batch.input_ids.shape[0], forward_batch.batch_size
                )
            return ret
        return self.fake_forward_raw(forward_batch)

    # ---- the skipped forward -------------------------------------------------------------------
    def fake_forward_raw(self, forward_batch):
        from sglang.srt.model_executor.model_runner import ModelRunnerOutput

        runner = self.runner
        # Same deferred Mamba COW / clear and the same layer waits the forward would make, so the
        # forward-end event still orders the KV transfer after every load and read it depended on.
        runner._maybe_execute_deferred_mamba_cow_and_clear(forward_batch)
        req_pool = runner.req_to_token_pool
        if hasattr(req_pool, "flush_pending_cow"):
            req_pool.flush_pending_cow()
        self._wait_layers()
        self._zero_fill(forward_batch)
        num_tokens, bs = forward_batch.input_ids.shape[0], forward_batch.batch_size
        device = forward_batch.input_ids.device
        tmpl = self._template
        if not self.pp_group.is_last_rank:
            ret = PPProxyTensors({k: tmpl.zeros(k, num_tokens, bs, device) for k in tmpl.specs})
        else:
            fields = {k: tmpl.zeros(k, num_tokens, bs, device) for k in tmpl.specs}
            logits = fields["next_token_logits"]
            logits.fill_(-1e4)
            logits[:, self.token] = 0
            ret = LogitsProcessorOutput(**fields)
        return ModelRunnerOutput(logits_output=ret, can_run_graph=False)

    def _wait_layers(self) -> None:
        seen = set()
        for pool in (self.runner.token_to_kv_pool, self.runner.req_to_token_pool):
            counter = getattr(pool, "layer_transfer_counter", None)
            # The pools call wait_until unconditionally; each counter gates on its own consumer.
            if counter is None or id(counter) in seen:
                continue
            seen.add(id(counter))
            for layer in range(counter.num_layers):
                counter.wait_until(layer)

    def _kv_zero_rows(self) -> List[Tuple[torch.Tensor, int]]:
        """(uint8 row view, 1 = token rows / page_size = page rows) for every KV buffer the transfer sends."""
        if self._kv_rows is not None:
            return self._kv_rows
        kv_pool = self.runner.token_to_kv_pool
        page_size = self.runner.page_size
        inner = getattr(kv_pool, "full_kv_pool", None) or kv_pool
        rows, ptrs = [], set()
        for pool in {id(kv_pool): kv_pool, id(inner): inner}.values():
            for name in ("kv_buffer", "k_buffer", "v_buffer"):
                for buf in getattr(pool, name, None) or ():
                    rows.append((buf.view(torch.uint8).view(buf.shape[0], -1), 1))
                    ptrs.add(buf.data_ptr())
            # DSA index keys: [num_pages, page bytes]; layers without an indexer hold no pages.
            for buf in getattr(pool, "index_k_with_scale_buffer", None) or ():
                if buf.numel():
                    rows.append((buf.view(torch.uint8).view(buf.shape[0], -1), page_size))
                    ptrs.add(buf.data_ptr())
        infos = [kv_pool.get_contiguous_buf_infos()]
        if inner is not kv_pool or "get_state_buf_infos" in type(inner).__dict__:
            infos.append(inner.get_state_buf_infos())
        missing = [
            ptr for data_ptrs, data_lens, _ in infos for i, ptr in enumerate(data_ptrs)
            if ptr not in ptrs and (data_lens is None or data_lens[i])
        ]
        if missing:
            raise RuntimeError(
                f"Warmup fill: {len(missing)} transferred KV buffers of {type(kv_pool).__name__} have no zero-fill rule"
            )
        self._kv_rows = rows
        return rows

    def _zero_fill(self, forward_batch) -> None:
        loc = forward_batch.out_cache_loc.to(torch.int64)
        page_loc = None
        for rows, unit in self._kv_zero_rows():
            if unit == 1:
                rows.index_fill_(0, loc, 0)
            else:
                if page_loc is None:
                    page_loc = torch.div(loc, unit, rounding_mode="floor")
                rows.index_fill_(0, page_loc, 0)
        req_pool = self.runner.req_to_token_pool
        mamba_pool = getattr(req_pool, "mamba_pool", None)
        if mamba_pool is None:
            return
        slots = req_pool.get_mamba_indices(forward_batch.req_pool_indices)
        track = forward_batch.mamba_track_indices
        if track is not None and forward_batch.mamba_track_mask is not None:
            slots = torch.cat([slots, torch.where(forward_batch.mamba_track_mask, track, slots)])
        mamba_pool.clear_slots(req_pool.translate_mamba_indices(slots))
        if hasattr(req_pool, "translate_mamba_write_indices"):
            mamba_pool.clear_slots(req_pool.translate_mamba_write_indices(slots))


def install(scheduler: "Scheduler") -> Optional[WarmupFill]:
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.environ import envs

    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        logger.warning("SGLANG_WARMUP_FILL is only for a PD prefill server; ignored here.")
        return None
    fill = WarmupFill(
        scheduler,
        off_file=envs.SGLANG_WARMUP_FILL_OFF_FILE.get() or "",
        token=envs.SGLANG_WARMUP_FILL_TOKEN.get(),
        arm_file=envs.SGLANG_WARMUP_FILL_ARM_FILE.get() or "",
        max_reqs=envs.SGLANG_WARMUP_FILL_MAX_REQS.get(),
    )
    fill.install()
    return fill
