"""Warmup fill for the Ergo PD prefill (SGLANG_WARMUP_FILL=1; A/B screening on throughput and hit only, never
scored hours, accuracy, TTFT claims or merge runs).

Port of the K3.1 warmup fill (sglang facd5ad106..0629889f5f) to the f27 engine, single stage (no PP). While fill is
active, a prefill batch made only of requests the client sent with max_new_tokens == 1 (recorded by rid on arrival,
before P rewrites every request's max_new_tokens to 1) skips the target model forward. Everything around
it runs as normal: page allocation, radix insert, the HiCache / Atrium layer waits, the Atrium run_batch /
process_batch_result hooks, the DSPARK draft extend (on zero hidden states) and the P->D KV transfer. The batch's new
rows of every KV buffer the transfer sends are zero-filled, full-attention rows at out_cache_loc and sliding-window
rows at the window write ids the attention backend uses; the first token is a fixed token. With attention TP > 1, one
attention-TP all-reduce of a scalar allocated at install, after the layer waits, keeps the skipped forward's
cross-member order: no member's result completes before every member has passed its own layer waits.

Its own cache namespace: every request the fill may skip carries the cache_salt FILL_SALT from the moment this rank
receives it (process_input_requests, before the engine and its class-level hooks read it), so the zero KV it leaves
behind rests only under keys no real request has. SGLang's radix keys (RadixKey) and Atrium's block keys
(chain_keys under the request's cache_salt; decode claims by request, under the prefill's keys) both include the
salt. The pages still take cache room and are evicted like any other, but no real request can match them; a real
request with the same tokens computes them. On a PD decode server SGLANG_WARMUP_FILL=1 installs only this salting
(DecodeFillNamespace, from boot until SGLANG_WARMUP_FILL_OFF_FILE), for a decode-side index that keys on the
decode request's own salt (Atrium ATRIUM_D_LAND).

Control is in-band, so every TP rank changes state at the same point of the broadcast request stream:
- arm: SGLANG_WARMUP_FILL_ARM_FILE appears (TP0 polls it and injects a WarmupFillCtl into the timeout-abort channel,
  which is broadcast to all TP ranks); without an arm file fill is active from boot.
- off: SGLANG_WARMUP_FILL_OFF_FILE appears (same path), or the generate request number SGLANG_WARMUP_FILL_MAX_REQS + 1
  after arming is received (counted identically on every rank).
Off is final: the fake forward and the salting are uninstalled and nothing re-arms them. Installed at scheduler init
only when SGLANG_WARMUP_FILL is on; nothing changes otherwise.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.dp_attention import attn_tp_all_reduce
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import BatchTokenizedGenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

_STATS_LOG_S = 30.0
_GENERATE_TYPES = (TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput)
#: The cache namespace of the fill's warm-up requests (a cache_salt no real request has).
FILL_SALT = "sglang-warmup-fill"


def _tokenized(recv_req) -> list:
    return recv_req.batch if isinstance(recv_req, BatchTokenizedGenerateReqInput) else [recv_req]


def _salt_warmup(reqs) -> list:
    """The warm-up requests of ``reqs`` (the client's max_new_tokens == 1), each moved into the fill's namespace
    (a client salt stays part of the key). Idempotent."""
    warm = [r for r in reqs if r.sampling_params.max_new_tokens == 1]
    for r in warm:
        salt = r.cache_salt
        if salt != FILL_SALT and not (salt or "").startswith(FILL_SALT + "|"):
            r.cache_salt = f"{FILL_SALT}|{salt}" if salt else FILL_SALT
    return warm


@dataclasses.dataclass
class WarmupFillCtl:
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
    """Output layout of the real forward for one capture mode, learned from two real extend batches of different size."""

    def __init__(self, mode, rank: int):
        self.mode, self.rank = mode, rank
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
        for f in dataclasses.fields(ret):
            value = getattr(ret, f.name)
            if isinstance(value, torch.Tensor):
                spec = _shape_spec(value, num_tokens, bs)
                # Index tensors (CP / encoder-replay token indices) have no zero stand-in: never skip such a layout.
                if spec is None or not value.is_floating_point():
                    return
                specs[f.name] = (spec, value.dtype)
            elif value is not None:
                extras[f.name] = value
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
        if "next_token_logits" not in merged:
            self._first = (specs, num_tokens, bs)
            return
        self.specs, self.extras = merged, extras
        logger.info(
            "Warmup fill: output template TP%d capture=%s %s%s",
            self.rank,
            getattr(self.mode, "name", self.mode),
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
        rank: int = 0,
        poll_s: float = 1.0,
        attn_tp_size: int = 1,
    ):
        self.sched = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.off_file = off_file
        self.arm_file = arm_file
        self.max_reqs = max_reqs
        self.token = token
        self.rank = rank
        self.poll_s = poll_s
        self.attn_tp_size = attn_tp_size
        self._fence: Optional[torch.Tensor] = None
        self.armed = not arm_file
        self.off = False
        self.armed_at: Optional[float] = time.time() if self.armed else None
        self.off_at: Optional[float] = None
        self.off_reason: Optional[str] = None
        self.reqs_after_arm = 0
        self.skipped_batches = 0
        self.skipped_tokens = 0
        self.no_template = 0
        self._warm_rids = set()
        self.salted = 0
        self._eligible_now = False
        self._skipped_now = False
        self._templates: Dict[Any, _Template] = {}
        self._poll_at = 0.0
        self._log_at = time.monotonic() + _STATS_LOG_S
        self._kv_rows: Optional[List[Tuple[torch.Tensor, int, IdSpaceKind]]] = None

    # ---- install / uninstall -------------------------------------------------------------------
    def _check_supported(self) -> None:
        """Fail at boot, before any GPU time is spent on a warmup, where the zero-fill has no exact rule."""
        runner = self.runner
        if runner.hisparse_coordinator is not None:
            raise RuntimeError("Warmup fill: hisparse pools are not zero-filled")
        if runner.req_to_token_pool.holds_state_slots:
            raise RuntimeError("Warmup fill: recurrent-state slots are not zero-filled")
        vocab = runner.model_config.vocab_size
        if not 0 <= self.token < vocab:
            raise ValueError(f"SGLANG_WARMUP_FILL_TOKEN={self.token} outside the vocabulary [0, {vocab})")
        self._kv_zero_rows()
        if self.attn_tp_size > 1:
            self._fence = torch.zeros(1, dtype=torch.float32, device=runner.device)

    def install(self) -> None:
        self._check_supported()
        sched = self.sched
        self._orig_run_batch = _wrap(sched, "run_batch", self.run_batch)
        self._orig_forward_raw = _wrap(self.runner, "_forward_raw", self.forward_raw)
        self._orig_process = _wrap(sched, "process_input_requests", self.process_input_requests)
        dispatcher = sched._request_dispatcher
        dispatcher._mapping[WarmupFillCtl] = self.on_ctl
        self._orig_gen = {t: dispatcher._mapping[t] for t in _GENERATE_TYPES if t in dispatcher._mapping}
        for t, fn in self._orig_gen.items():
            dispatcher._mapping[t] = self._on_generate(fn)
        dispatcher._mro_cache.clear()
        # Only TP0 calls _poll_timeout_aborts; its list rides the request broadcast to every rank.
        self._polls = bool(self.off_file or self.arm_file)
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
            "Warmup fill installed (A/B screening only) on TP%d: %s; off at file %s or after %s generate "
            "requests; fixed first token %d; zero-fill buffers %d; attention-TP fence %s; warm-up requests keyed "
            "under cache_salt %r.",
            self.rank,
            "armed" if self.armed else f"arms at {self.arm_file}",
            self.off_file or "<none>",
            self.max_reqs or "<no cap>",
            self.token,
            len(self._kv_rows),
            f"on (size {self.attn_tp_size})" if self._fence is not None else "off (size 1)",
            FILL_SALT,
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
            "warm_rids": len(self._warm_rids),
            "salted_reqs": self.salted,
            "warmup_fill_skipped_batches": self.skipped_batches,
            "warmup_fill_skipped_tokens": self.skipped_tokens,
            "no_template_batches": self.no_template,
            "templates": sorted(getattr(m, "name", str(m)) for m, t in self._templates.items() if t.ready),
            "off_at_unix": self.off_at,
        }

    def _log_stats(self, why: str) -> None:
        logger.info("Warmup fill %s TP%d: %s", why, self.rank, self.stats())

    # ---- control -----------------------------------------------------------------------------
    def poll_timeout_aborts(self):
        reqs = self._orig_poll()
        now = time.monotonic()
        if now < self._poll_at:
            return reqs
        self._poll_at = now + self.poll_s
        # Re-sent each poll until this rank's own state shows it (a paused receive keeps local_reqs back).
        for kind, path, done in (("arm", self.arm_file, self.armed), ("off", self.off_file, self.off)):
            if path and not done and os.path.exists(path):
                reqs = [*reqs, WarmupFillCtl(kind=kind, reason=path)]
        return reqs

    def process_input_requests(self, recv_reqs, *args, **kwargs):
        # Before the engine and its class-level hooks (Atrium's admission) read a request: every rank, same requests.
        for recv_req in recv_reqs:
            if isinstance(recv_req, _GENERATE_TYPES):
                self.salted += len(_salt_warmup(_tokenized(recv_req)))
        return self._orig_process(recv_reqs, *args, **kwargs)

    def _on_generate(self, handler):
        def handle(recv_req):
            reqs = _tokenized(recv_req)
            # The handler sets max_new_tokens = 1 on every request with a decode peer: keep the client's value first.
            # A request the fill may skip is always in the fill's namespace (already, when it came through
            # process_input_requests).
            self._warm_rids.update(r.rid for r in _salt_warmup(reqs))
            if self.active and self.max_reqs > 0:
                # Health checks are dispatched or dropped by each rank's own idleness: never counted.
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
        # The fake forward can no longer be reached; the run_batch wrapper only sees inactive from here on.
        _unwrap(self.runner, "_forward_raw", self._orig_forward_raw)
        _unwrap(self.sched, "process_input_requests", self._orig_process)
        dispatcher = self.sched._request_dispatcher
        for t, fn in self._orig_gen.items():
            dispatcher._mapping[t] = fn
        dispatcher._mro_cache.clear()
        self._warm_rids.clear()
        if self._polls:
            _unwrap(self.sched, "_poll_timeout_aborts", self._orig_poll)
        self._log_stats(f"OFF ({reason})")

    # ---- per batch -----------------------------------------------------------------------------
    def eligible(self, batch) -> bool:
        if batch.forward_mode != ForwardMode.EXTEND or batch.return_logprob:
            return False
        return all(req.rid in self._warm_rids for req in batch.reqs)

    def run_batch(self, batch, *args, **kwargs):
        self._eligible_now = self.active and self.eligible(batch)
        try:
            result = self._orig_run_batch(batch, *args, **kwargs)
        finally:
            self._eligible_now = False
        if self._skipped_now:
            self._skipped_now = False
            self.skipped_batches += 1
            self.skipped_tokens += int(batch.extend_num_tokens or 0)
        if self.active and time.monotonic() >= self._log_at:
            self._log_at = time.monotonic() + _STATS_LOG_S
            self._log_stats("stats")
        return result

    def forward_raw(self, forward_batch, pp_proxy_tensors, *args, **kwargs):
        # Only the target runner is wrapped; the draft runner's own forward always runs.
        mode = forward_batch.capture_hidden_mode
        tmpl = self._templates.get(mode)
        if self._eligible_now and tmpl is not None and tmpl.ready:
            self._skipped_now = True
            return self.fake_forward_raw(forward_batch, tmpl)
        if self._eligible_now:
            self.no_template += 1
        ret = self._orig_forward_raw(forward_batch, pp_proxy_tensors, *args, **kwargs)
        if (tmpl is None or not tmpl.ready) and forward_batch.forward_mode == ForwardMode.EXTEND:
            tmpl = self._templates.setdefault(mode, _Template(mode, self.rank))
            tmpl.observe(ret.logits_output, forward_batch.input_ids.shape[0], forward_batch.batch_size)
        return ret

    # ---- the skipped forward -------------------------------------------------------------------
    def fake_forward_raw(self, forward_batch, tmpl: _Template):
        from sglang.srt.model_executor.model_runner import ModelRunnerOutput

        # The same layer waits the forward would make, so the forward-end event still orders the KV transfer
        # after every HiCache load and Atrium read it depended on.
        self._wait_layers()
        if self._fence is not None:
            # The skipped target's attention-TP collective: every member's result follows every member's layer
            # waits, so the outcomes each member published before its last required flag precede every result.
            attn_tp_all_reduce(self._fence)
        self._zero_fill(forward_batch)
        num_tokens, bs = forward_batch.input_ids.shape[0], forward_batch.batch_size
        device = forward_batch.input_ids.device
        fields = {k: tmpl.zeros(k, num_tokens, bs, device) for k in tmpl.specs}
        logits = fields["next_token_logits"]
        logits.fill_(-1e4)
        logits[:, self.token] = 0
        return ModelRunnerOutput(logits_output=LogitsProcessorOutput(**fields), can_run_graph=False)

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

    def _kv_zero_rows(self) -> List[Tuple[torch.Tensor, int, IdSpaceKind]]:
        """(uint8 row view, tokens per row, id space) for every KV buffer the transfer sends: the full side at
        out_cache_loc, the sliding-window side at the backend's window write ids."""
        if self._kv_rows is not None:
            return self._kv_rows
        kv_pool = self.runner.token_to_kv_pool
        swa = getattr(kv_pool, "swa_kv_pool", None)
        sides = [(getattr(kv_pool, "full_kv_pool", kv_pool), IdSpaceKind.FULL)]
        infos = [kv_pool.get_contiguous_buf_infos()]
        if swa is not None:
            sides.append((swa, IdSpaceKind.SLIDING_WINDOW))
            infos.append(kv_pool.get_state_buf_infos())
        rows, ptrs = [], set()
        for pool, kind in sides:
            if hasattr(pool, "get_kv_scale_buf_infos"):
                raise RuntimeError(f"Warmup fill: KV scale buffers of {type(pool).__name__} have no zero-fill rule")
            for buf, desc in zip(pool._pd_registerable_tensors(), pool._kv_buffer_descs):
                rows.append((buf.view(torch.uint8).view(-1, desc.row_bytes), desc.tokens_per_row, kind))
                ptrs.add(buf.data_ptr())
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
        locs = {}
        for rows, unit, kind in self._kv_zero_rows():
            loc = locs.get((kind, unit))
            if loc is None:
                if kind == IdSpaceKind.FULL:
                    ids = forward_batch.out_cache_loc
                else:
                    # Tokens with no window slot carry the sink id 0, which the real write also targets.
                    ids = self.runner.runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
                loc = ids.to(torch.int64)
                if unit != 1:
                    loc = torch.div(loc, unit, rounding_mode="floor")
                locs[(kind, unit)] = loc
            rows.index_fill_(0, loc, 0)


class DecodeFillNamespace:
    """SGLANG_WARMUP_FILL on a PD decode server: the same warm-up requests (the client's max_new_tokens == 1, which
    decode keeps) take the fill's namespace here too, for a decode-side index keyed on the decode request's own salt.
    Decode sees no arm or count of its prefill server, so it keys a superset of what the prefill may skip: from boot
    until SGLANG_WARMUP_FILL_OFF_FILE, which the run's fill control writes only after every prefill rank latched off
    and the client's warm-up completed (without an off file: the whole run). Off is in-band, as on the prefill, and
    removes every wrapper."""

    def __init__(self, scheduler: "Scheduler", off_file: str = "", rank: int = 0, poll_s: float = 1.0):
        self.sched, self.off_file, self.rank, self.poll_s = scheduler, off_file, rank, poll_s
        self.salted = 0
        self.off = False
        self._poll_at = 0.0

    def install(self) -> None:
        self._orig_process = _wrap(self.sched, "process_input_requests", self.process_input_requests)
        if self.off_file:
            dispatcher = self.sched._request_dispatcher
            dispatcher._mapping[WarmupFillCtl] = self.on_ctl
            dispatcher._mro_cache.clear()
            self._orig_poll = _wrap(self.sched, "_poll_timeout_aborts", self.poll_timeout_aborts)
        logger.info("Warmup fill namespace on decode TP%d: warm-up requests keyed under cache_salt %r until %s.",
                    self.rank, FILL_SALT, self.off_file or "<the end of the run>")

    def process_input_requests(self, recv_reqs, *args, **kwargs):
        for recv_req in recv_reqs:
            if isinstance(recv_req, _GENERATE_TYPES):
                self.salted += len(_salt_warmup(_tokenized(recv_req)))
        return self._orig_process(recv_reqs, *args, **kwargs)

    def poll_timeout_aborts(self):
        reqs = self._orig_poll()
        now = time.monotonic()
        if now >= self._poll_at:
            self._poll_at = now + self.poll_s
            if os.path.exists(self.off_file):
                reqs = [*reqs, WarmupFillCtl(kind="off", reason=self.off_file)]
        return reqs

    def on_ctl(self, ctl: WarmupFillCtl) -> None:
        if ctl.kind == "off" and not self.off:
            self.off = True
            _unwrap(self.sched, "process_input_requests", self._orig_process)
            _unwrap(self.sched, "_poll_timeout_aborts", self._orig_poll)
            logger.info("Warmup fill namespace on decode TP%d OFF (%s): %d requests keyed.", self.rank, ctl.reason,
                        self.salted)
        return None


def install(scheduler: "Scheduler"):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.runtime_context import get_exec, get_parallel

    if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        ns = DecodeFillNamespace(
            scheduler, off_file=os.environ.get("SGLANG_WARMUP_FILL_OFF_FILE", ""), rank=get_parallel().tp_rank
        )
        ns.install()
        return ns
    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        logger.warning("SGLANG_WARMUP_FILL is only for a PD prefill or decode server; ignored here.")
        return None
    parallel = get_parallel()
    if parallel.pp_size > 1 or parallel.attn_dp_enabled:
        raise RuntimeError("Warmup fill (Ergo port): single-stage TP prefill only (no PP, no DP attention)")
    if get_exec().features.enable_encoder_swa_bounded_replay:
        raise RuntimeError("Warmup fill: the encoder SWA replay forward would be skipped too")
    env = os.environ
    fill = WarmupFill(
        scheduler,
        off_file=env.get("SGLANG_WARMUP_FILL_OFF_FILE", ""),
        token=int(env.get("SGLANG_WARMUP_FILL_TOKEN", "0")),
        arm_file=env.get("SGLANG_WARMUP_FILL_ARM_FILE", ""),
        max_reqs=int(env.get("SGLANG_WARMUP_FILL_MAX_REQS", "0")),
        rank=parallel.tp_rank,
        attn_tp_size=parallel.attn_tp_size,
    )
    fill.install()
    return fill
