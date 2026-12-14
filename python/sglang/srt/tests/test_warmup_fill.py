"""CPU tests for the Ergo warmup fill overlay (managers/warmup_fill.py + the scheduler hook), with a fake scheduler.

Ported from the K3.1 TestWarmupFill (sglang 0629889f5f, test_pp_decouple.py); the PP-only tests are dropped. The
engine classes the module touches (LogitsProcessorOutput, ModelRunnerOutput, TypeBasedDispatcher, ForwardMode,
IdSpaceKind, DisaggregationMode, is_health_check_generate_req) are loaded from the explicitly supplied f27 source
(ERGO_F27_SRT), without importing its heavy packages. ERGO_IMAGE_SRT supplies the exact image files below;
ERGO_BASE_SCHEDULER supplies the normal seam scheduler whose exact identity the hook-only test verifies.

Run: python -m pytest -q tests/test_warmup_fill.py   (from the overlay's srt directory: managers/warmup_fill.py and
the fill scheduler at managers/scheduler.py, export ergo-s3-fill-05db82d9251c)
"""

import ast
import difflib
import enum
import itertools
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
OVERLAY = HERE.parent
BASE_SCHEDULER = Path(os.environ["ERGO_BASE_SCHEDULER"])
SRT = Path(os.environ["ERGO_F27_SRT"])
# Explicit copies from the production image; their identities are verified by TestImageContract.
IMAGE_SRT = Path(os.environ["ERGO_IMAGE_SRT"])
IMAGE_FILES = {
    "model_executor/model_runner.py": "822a533d",
    "managers/tp_worker.py": "1c151a04",
    "mem_cache/swa_memory_pool.py": "2236afce",
    "mem_cache/memory_pool.py": "07785485",
    "mem_cache/kv/alloc/runner_ids.py": "a21ea0ef",
    "speculative/dspark_components/dspark_worker_v2.py": "0260479f",
    "layers/attention/trtllm_mha_backend.py": "39768871",
}


def _src(rel: str) -> Path:
    return IMAGE_SRT / rel if rel in IMAGE_FILES else SRT / rel


def _source_defs(path: Path, names, prelude: str = "", ns=None):
    """Exec only the named top-level defs of an engine file (its heavy imports are not run)."""
    text = path.read_text()
    lines = text.splitlines()
    tree = ast.parse(text)
    ns = {} if ns is None else ns
    code = [prelude]
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            code.append("\n".join(lines[start - 1 : node.end_lineno]))
    exec(compile("\n\n".join(code), str(path), "exec"), ns)
    missing = set(names) - set(ns)
    assert not missing, f"{path}: {missing}"
    return ns


def _module(name, **attrs):
    mod = sys.modules.get(name) or types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(_module(parent), child, mod)
    if not hasattr(mod, "__path__"):
        mod.__path__ = []
    return mod


def _install_engine_stand_ins():
    future = "from __future__ import annotations\nimport dataclasses, enum, torch\nfrom dataclasses import dataclass, field\n"
    future += "from typing import *\nfrom collections import OrderedDict\nfrom enum import IntEnum, auto\n"
    lp = _source_defs(_src("layers/logits_processor.py"), ["LogitsProcessorOutput"], future)
    mr = _source_defs(_src("model_executor/model_runner.py"), ["ModelRunnerOutput"], future)
    common = _source_defs(_src("utils/common.py"), ["TypeBasedDispatcher"], future)
    ids = _source_defs(_src("mem_cache/kv/alloc/id_space.py"), ["IdSpaceKind"], future)
    fm = _source_defs(_src("model_executor/forward_mode.py"), ["ForwardMode", "CaptureHiddenMode"],
                      "from enum import IntEnum, auto\nfrom functools import total_ordering\n")
    du = _source_defs(_src("disaggregation/mode.py"), ["DisaggregationMode"], future + "from enum import Enum\n")
    mu = _source_defs(_src("managers/utils.py"), ["is_health_check_generate_req"], future,
                      {"HEALTH_CHECK_RID_PREFIX": "HEALTH_CHECK"})

    class TokenizedGenerateReqInput:
        cache_salt = None

    class BatchTokenizedGenerateReqInput:
        def __init__(self, batch):
            self.batch = batch

    _module("sglang.srt.layers.logits_processor", LogitsProcessorOutput=lp["LogitsProcessorOutput"])
    _module("sglang.srt.model_executor.model_runner", ModelRunnerOutput=mr["ModelRunnerOutput"])
    _module("sglang.srt.utils.common", TypeBasedDispatcher=common["TypeBasedDispatcher"])
    _module("sglang.srt.mem_cache.kv.alloc.id_space", IdSpaceKind=ids["IdSpaceKind"])
    _module("sglang.srt.model_executor.forward_mode", ForwardMode=fm["ForwardMode"],
            CaptureHiddenMode=fm["CaptureHiddenMode"])
    _module("sglang.srt.disaggregation.utils", DisaggregationMode=du["DisaggregationMode"])
    _module("sglang.srt.managers.utils", is_health_check_generate_req=mu["is_health_check_generate_req"])
    _module("sglang.srt.managers.io_struct", TokenizedGenerateReqInput=TokenizedGenerateReqInput,
            BatchTokenizedGenerateReqInput=BatchTokenizedGenerateReqInput)
    _module("sglang.srt.runtime_context",
            get_parallel=lambda: SimpleNamespace(pp_size=1, attn_dp_enabled=False, tp_rank=0, attn_tp_size=1),
            get_exec=lambda: SimpleNamespace(features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)))
    # The engine's own attn_tp_all_reduce body; its get_parallel() resolves to the stand-in above at call time.
    dpa = _source_defs(_src("layers/dp_attention.py"), ["attn_tp_all_reduce"], future,
                       {"get_parallel": lambda: sys.modules["sglang.srt.runtime_context"].get_parallel()})
    _module("sglang.srt.layers.dp_attention", attn_tp_all_reduce=dpa["attn_tp_all_reduce"])
    import importlib.util

    spec = importlib.util.spec_from_file_location("sglang.srt.managers.warmup_fill", OVERLAY / "managers/warmup_fill.py")
    wf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wf
    spec.loader.exec_module(wf)
    _module("sglang.srt.managers", warmup_fill=wf)
    return wf


warmup_fill = _install_engine_stand_ins()
LogitsProcessorOutput = sys.modules["sglang.srt.layers.logits_processor"].LogitsProcessorOutput
ModelRunnerOutput = sys.modules["sglang.srt.model_executor.model_runner"].ModelRunnerOutput
TypeBasedDispatcher = sys.modules["sglang.srt.utils.common"].TypeBasedDispatcher
IdSpaceKind = sys.modules["sglang.srt.mem_cache.kv.alloc.id_space"].IdSpaceKind
ForwardMode = sys.modules["sglang.srt.model_executor.forward_mode"].ForwardMode
CaptureHiddenMode = sys.modules["sglang.srt.model_executor.forward_mode"].CaptureHiddenMode
DisaggregationMode = sys.modules["sglang.srt.disaggregation.utils"].DisaggregationMode
WarmupFill, WarmupFillCtl = warmup_fill.WarmupFill, warmup_fill.WarmupFillCtl
FILL_SALT, DecodeFillNamespace = warmup_fill.FILL_SALT, warmup_fill.DecodeFillNamespace
TokGen = sys.modules["sglang.srt.managers.io_struct"].TokenizedGenerateReqInput
BatchTokGen = sys.modules["sglang.srt.managers.io_struct"].BatchTokenizedGenerateReqInput
_RIDS = itertools.count()

PAGE = 4
SINK = 0


class _FillCounter:
    def __init__(self, num_layers):
        self.num_layers = num_layers
        self.waits = []

    def wait_until(self, layer):
        self.waits.append(layer)


class _SubPool:
    """An MHA sub-pool: k/v buffers per layer, token rows (layout normal) or page rows (layout vectorized)."""

    def __init__(self, slots, layers=2, heads=1, dim=8, paged=False):
        rows = slots // PAGE if paged else slots
        shape = (rows, heads, PAGE, dim) if paged else (rows, heads, dim)
        self.k_buffer = [torch.randn(shape) for _ in range(layers)]
        self.v_buffer = [torch.randn(shape) for _ in range(layers)]
        row_bytes = self.k_buffer[0][0].numel() * self.k_buffer[0].element_size()
        desc = SimpleNamespace(row_bytes=row_bytes, tokens_per_row=PAGE if paged else 1)
        self._kv_buffer_descs = [desc] * (2 * layers)

    def _pd_registerable_tensors(self):
        return self.k_buffer + self.v_buffer

    def ptrs(self):
        return [t.data_ptr() for t in self._pd_registerable_tensors()]


class _SWAPool:
    """SWAKVPool shape: full side = get_contiguous_buf_infos, window side = get_state_buf_infos."""

    def __init__(self, counter, full_slots=64, swa_slots=32, paged_full=False):
        self.full_kv_pool = _SubPool(full_slots, paged=paged_full)
        self.swa_kv_pool = _SubPool(swa_slots)
        self.layer_transfer_counter = counter

    def get_contiguous_buf_infos(self):
        return self.full_kv_pool.ptrs(), None, None

    def get_state_buf_infos(self):
        return self.swa_kv_pool.ptrs(), None, None


class _RunnerIds:
    def write_ids(self, fb, kind):
        assert kind == IdSpaceKind.SLIDING_WINDOW
        return fb.swa_write_ids


class _FillRunner:
    def __init__(self, log, hidden=6, paged_full=False):
        self.log, self.hidden, self.page_size = log, hidden, PAGE
        self.hisparse_coordinator = None
        self.device = "cpu"
        self.model_config = SimpleNamespace(vocab_size=11)
        self.token_to_kv_pool = _SWAPool(_FillCounter(3), paged_full=paged_full)
        self.req_to_token_pool = SimpleNamespace(holds_state_slots=False)
        self.runner_ids = _RunnerIds()

    def _forward_raw(self, fb, pp_proxy_tensors, *args, **kwargs):
        self.log.append("model_forward")
        pool = self.token_to_kv_pool
        for buf in pool.full_kv_pool._pd_registerable_tensors():
            if buf.dim() == 3:
                buf[fb.out_cache_loc] = 5.0
        for buf in pool.swa_kv_pool._pd_registerable_tensors():
            buf[fb.swa_write_ids] = 5.0
        t, bs = fb.input_ids.shape[0], fb.batch_size
        # hidden_states: [T, 2h] (FULL) or [B, 2h] (LAST); aux: a constant leading axis of 3.
        rows = t if fb.capture_hidden_mode == CaptureHiddenMode.FULL else bs
        ret = LogitsProcessorOutput(
            next_token_logits=torch.randn(bs, 11),
            hidden_states=torch.randn(rows, 2 * self.hidden),
            last_hidden_states=torch.randn(3, rows, self.hidden),
        )
        return ModelRunnerOutput(logits_output=ret, can_run_graph=False)


class _FillGen:
    pass


class _FillSched:
    """run_batch stands in for the scheduler work around the forward: allocation, radix insert, KV send."""

    def __init__(self, log, paged_full=False):
        self.log = log
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.tp_worker = SimpleNamespace(model_runner=_FillRunner(log, paged_full=paged_full))
        self.queued = []
        self._request_dispatcher = TypeBasedDispatcher(
            [(_FillGen, self.queued.append), (TokGen, self.queued.append), (BatchTokGen, self.queued.append)]
        )
        self.arrived = set()
        self.sent = []

    def _poll_timeout_aborts(self):
        return []

    def process_input_requests(self, recv_reqs):
        for recv_req in recv_reqs:
            self._request_dispatcher(recv_req)

    def run_batch(self, batch, pp_proxy_tensors=None):
        self.log.append("alloc")
        out = self.tp_worker.model_runner._forward_raw(batch.fb, pp_proxy_tensors)
        self.log.extend(["radix_insert", "kv_transfer"])
        self.sent.append(batch.fb.out_cache_loc.tolist())
        ids = out.logits_output.next_token_logits.argmax(-1)
        return SimpleNamespace(next_token_ids=ids, logits_output=out.logits_output)


def _fill_batch(tokens, bs, max_new_tokens=1, start=8, mode=ForwardMode.EXTEND, capture=CaptureHiddenMode.FULL,
                swa=None, return_logprob=False):
    loc = torch.arange(start, start + tokens, dtype=torch.int64)
    if swa is None:
        # Older tokens of the chunk have no window slot: the plan names the sink for them.
        swa = torch.where(loc >= start + tokens - 4, loc % 16 + 8, torch.full_like(loc, SINK))
    fb = SimpleNamespace(
        forward_mode=mode,
        capture_hidden_mode=capture,
        input_ids=torch.zeros(tokens, dtype=torch.int64),
        batch_size=bs,
        out_cache_loc=loc,
        swa_write_ids=swa.to(torch.int32),
    )
    # P's handler rewrites every request's max_new_tokens to 1 (scheduler.py init_req_max_new_tokens); the client's
    # value is only visible on arrival.
    reqs = [
        SimpleNamespace(rid=f"r{next(_RIDS)}", client_max=max_new_tokens, sampling_params=SimpleNamespace(max_new_tokens=1))
        for _ in range(bs)
    ]
    return SimpleNamespace(forward_mode=mode, return_logprob=return_logprob, reqs=reqs, extend_num_tokens=tokens, fb=fb)


def _tok(rid, max_new_tokens, salt=None):
    req = TokGen()
    req.rid, req.sampling_params, req.cache_salt = rid, SimpleNamespace(max_new_tokens=max_new_tokens), salt
    return req


def run(sched, batch):
    """The batch's requests arrive on this rank (once, through the scheduler's input pass), then the batch runs."""
    new = [_tok(req.rid, req.client_max) for req in batch.reqs if req.rid not in sched.arrived]
    sched.arrived.update(req.rid for req in new)
    sched.process_input_requests(new)
    return sched.run_batch(batch)


class TestWarmupFill(unittest.TestCase):
    def _fill(self, off_file="", arm_file="", max_reqs=0, token=7, before_install=None, rank=0, paged_full=False,
              attn_tp_size=1):
        log = []
        sched = _FillSched(log, paged_full=paged_full)
        if before_install is not None:
            before_install(sched)
        fill = WarmupFill(sched, off_file=off_file, token=token, arm_file=arm_file, max_reqs=max_reqs, rank=rank,
                          attn_tp_size=attn_tp_size)
        fill.install()
        return sched, fill, log

    def _learn(self, sched, capture=CaptureHiddenMode.FULL):
        # Two real extend batches of different sizes teach the rank its output layout.
        run(sched, _fill_batch(10, 2, max_new_tokens=4, capture=capture))
        run(sched, _fill_batch(14, 4, max_new_tokens=4, capture=capture))

    def test_skip_runs_the_same_scheduler_calls_as_normal_without_the_model_forward(self):
        sched, fill, log = self._fill()
        self._learn(sched)
        log.clear()
        run(sched, _fill_batch(16, 2, max_new_tokens=4))
        normal = list(log)
        log.clear()
        result = run(sched, _fill_batch(16, 2))
        self.assertEqual(normal, ["alloc", "model_forward", "radix_insert", "kv_transfer"])
        self.assertEqual(log, ["alloc", "radix_insert", "kv_transfer"])
        self.assertEqual(sched.sent[-1], sched.sent[-2])
        self.assertEqual(result.next_token_ids.tolist(), [7, 7])
        out = result.logits_output
        self.assertEqual(tuple(out.hidden_states.shape), (16, 12))
        self.assertEqual(tuple(out.last_hidden_states.shape), (3, 16, 6))
        self.assertTrue(bool((out.hidden_states == 0).all()) and bool((out.last_hidden_states == 0).all()))
        self.assertEqual((fill.skipped_batches, fill.skipped_tokens, fill.no_template), (1, 16, 0))
        # Every layer wait the forward would make (HiCache / Atrium counter on the KV pool), once per counter.
        self.assertEqual(sched.tp_worker.model_runner.token_to_kv_pool.layer_transfer_counter.waits, [0, 1, 2])

    def test_skip_zero_fills_new_full_and_window_rows_only(self):
        for paged_full in (False, True):
            sched, fill, _ = self._fill(paged_full=paged_full)
            self._learn(sched)
            pool = sched.tp_worker.model_runner.token_to_kv_pool
            full_before = [b.clone() for b in pool.full_kv_pool._pd_registerable_tensors()]
            swa_before = [b.clone() for b in pool.swa_kv_pool._pd_registerable_tensors()]
            swa = torch.tensor([0, 0, 0, 0, 20, 21, 22, 23])
            run(sched, _fill_batch(8, 2, start=16, swa=swa))
            self.assertEqual(fill.skipped_batches, 1)
            for buf, old in zip(pool.full_kv_pool._pd_registerable_tensors(), full_before):
                lo, hi = (16 // PAGE, 24 // PAGE) if paged_full else (16, 24)
                self.assertTrue(bool((buf[lo:hi] == 0).all()))
                self.assertTrue(torch.equal(buf[:lo], old[:lo]) and torch.equal(buf[hi:], old[hi:]))
            for buf, old in zip(pool.swa_kv_pool._pd_registerable_tensors(), swa_before):
                # The window rows the backend writes, plus the sink the older tokens name; nothing else.
                touched = [0, 20, 21, 22, 23]
                self.assertTrue(bool((buf[touched] == 0).all()))
                keep = [i for i in range(buf.shape[0]) if i not in touched]
                self.assertTrue(torch.equal(buf[keep], old[keep]))

    def test_unsupported_layouts_refuse_at_install(self):
        def untransferable(sched):
            pool = sched.tp_worker.model_runner.token_to_kv_pool
            pool.get_state_buf_infos = lambda: ([123], None, None)

        def scaled(sched):
            sched.tp_worker.model_runner.token_to_kv_pool.swa_kv_pool.get_kv_scale_buf_infos = lambda: ([], [], [])

        def state_slots(sched):
            sched.tp_worker.model_runner.req_to_token_pool.holds_state_slots = True

        def hisparse(sched):
            sched.tp_worker.model_runner.hisparse_coordinator = object()

        with self.assertRaisesRegex(RuntimeError, "no zero-fill rule"):
            self._fill(before_install=untransferable)
        with self.assertRaisesRegex(RuntimeError, "scale buffers"):
            self._fill(before_install=scaled)
        with self.assertRaisesRegex(RuntimeError, "state slots"):
            self._fill(before_install=state_slots)
        with self.assertRaisesRegex(RuntimeError, "hisparse"):
            self._fill(before_install=hisparse)
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            self._fill(token=11)

    def test_template_needs_two_batches_differing_in_tokens_and_requests(self):
        sched, fill, _ = self._fill()
        # last_hidden_states' fixed dim 3 equals bs here; a same-bs pair must not mark it per-request.
        run(sched, _fill_batch(10, 3, max_new_tokens=4))
        run(sched, _fill_batch(14, 3, max_new_tokens=4))
        self.assertFalse(fill._templates[CaptureHiddenMode.FULL].ready)
        # The bs=3 capture disagrees with the next one and is dropped; two clean captures are needed.
        run(sched, _fill_batch(18, 2, max_new_tokens=4))
        self.assertFalse(fill._templates[CaptureHiddenMode.FULL].ready)
        run(sched, _fill_batch(22, 4, max_new_tokens=4))
        self.assertTrue(fill._templates[CaptureHiddenMode.FULL].ready)
        out = run(sched, _fill_batch(16, 5)).logits_output
        self.assertEqual(tuple(out.last_hidden_states.shape), (3, 16, 6))
        self.assertEqual(fill.skipped_batches, 1)

    def test_template_is_per_capture_mode_and_unlearned_batches_run_the_real_forward(self):
        sched, fill, log = self._fill()
        self._learn(sched, capture=CaptureHiddenMode.FULL)
        log.clear()
        # An eligible batch in a capture mode not learned yet runs the real forward, counted, and teaches it.
        run(sched, _fill_batch(16, 2, capture=CaptureHiddenMode.LAST))
        run(sched, _fill_batch(20, 4, capture=CaptureHiddenMode.LAST))
        self.assertEqual(log.count("model_forward"), 2)
        self.assertEqual((fill.no_template, fill.skipped_batches), (2, 0))
        out = run(sched, _fill_batch(12, 5, capture=CaptureHiddenMode.LAST)).logits_output
        self.assertEqual(tuple(out.hidden_states.shape), (5, 12))
        self.assertEqual(fill.skipped_batches, 1)
        self.assertEqual(fill.stats()["templates"], ["FULL", "LAST"])

    def test_an_output_with_index_tensors_never_forms_a_template(self):
        sched, fill, log = self._fill()
        real = _FillRunner._forward_raw

        def with_indices(self_, fb, pp_proxy_tensors, *args, **kwargs):
            out = real(self_, fb, pp_proxy_tensors)
            out.logits_output.hidden_states_token_indices = torch.arange(fb.input_ids.shape[0])
            return out

        with mock.patch.object(_FillRunner, "_forward_raw", with_indices):
            self._learn(sched)
            log.clear()
            run(sched, _fill_batch(16, 2))
        self.assertFalse(fill._templates[CaptureHiddenMode.FULL].ready)
        self.assertEqual((fill.skipped_batches, fill.no_template), (0, 1))

    def test_ineligible_batches_run_the_real_forward(self):
        sched, fill, log = self._fill()
        self._learn(sched)
        for batch in (
            _fill_batch(16, 2, max_new_tokens=4),
            _fill_batch(16, 2, return_logprob=True),
            _fill_batch(16, 2, mode=ForwardMode.MIXED),
            _fill_batch(16, 2, mode=ForwardMode.TARGET_VERIFY),
        ):
            batch.reqs[0].client_max = 1
            log.clear()
            run(sched, batch)
            self.assertIn("model_forward", log)
        self.assertEqual((fill.skipped_batches, fill.no_template), (0, 0))

    def test_off_file_is_relayed_in_band_to_every_tp_rank_and_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off")
            ranks = [self._fill(off_file=off, rank=r) for r in range(2)]
            (tp0, fill0, log0), (tp1, fill1, _) = ranks
            for sched, _, _ in ranks:
                self._learn(sched)
            self.assertEqual(tp0._poll_timeout_aborts(), [])
            open(off, "w").close()
            fill0._poll_at = 0.0
            # Only TP0 polls; its local list rides the broadcast to every rank.
            reqs = tp0._poll_timeout_aborts()
            self.assertEqual([(r.kind, type(r)) for r in reqs], [("off", WarmupFillCtl)])
            for sched, _, _ in ranks:
                for req in reqs:
                    sched._request_dispatcher(req)
            self.assertFalse(fill0.active or fill1.active)
            for sched, _, _ in ranks:
                self.assertNotIn("_forward_raw", vars(sched.tp_worker.model_runner))
                self.assertNotIn("_poll_timeout_aborts", vars(sched))
            os.remove(off)
            fill0.on_ctl(WarmupFillCtl(kind="arm", reason="re-arm must not reopen"))
            fill0.on_ctl(WarmupFillCtl(kind="off", reason="again"))
            log0.clear()
            run(tp0, _fill_batch(16, 2))
            self.assertIn("model_forward", log0)
            self.assertFalse(fill0.active)
            self.assertEqual(fill0.off_reason, off)
            self.assertEqual((fill0.skipped_batches, fill1.skipped_batches), (0, 0))

    def test_arm_file_then_request_count_latch_off_on_every_rank_alike(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = os.path.join(tmp, "arm")
            ranks = [self._fill(arm_file=arm, max_reqs=3, rank=r) for r in range(2)]
            (tp0, fill0, _), (tp1, fill1, _) = ranks
            self.assertFalse(fill0.active or fill1.active)
            self._learn(tp0)
            run(tp0, _fill_batch(16, 2))
            self.assertEqual((fill0.skipped_batches, fill0.reqs_after_arm), (0, 0))
            open(arm, "w").close()
            fill0._poll_at = 0.0
            relay = tp0._poll_timeout_aborts()
            self.assertEqual([r.kind for r in relay], ["arm"])
            gen = [_tok(f"g{i}", 1) for i in range(4)]
            health = _tok("HEALTH_CHECK_1", 1)
            queued = [len(sched.queued) for sched, _, _ in ranks]
            for sched, _, _ in ranks:
                for req in relay + gen[:2] + [health] + gen[2:3]:
                    sched._request_dispatcher(req)
                sched.arrived.update(g.rid for g in gen)
            self.assertTrue(fill0.active and fill1.active)
            batch = _fill_batch(16, 2)
            for req, g in zip(batch.reqs, gen):
                req.rid = g.rid
            run(tp0, batch)
            self.assertEqual(fill0.skipped_batches, 1)
            # Request 4 > SGLANG_WARMUP_FILL_MAX_REQS latches every rank off before it is queued.
            for (sched, fill, _), before in zip(ranks, queued):
                sched._request_dispatcher(gen[3])
                self.assertFalse(fill.active)
                # The health check is queued but never counted.
                self.assertEqual((fill.reqs_after_arm, len(sched.queued) - before), (4, 5))
                self.assertNotIn("_forward_raw", vars(sched.tp_worker.model_runner))
                self.assertEqual(fill.off_reason, "generate request 4 > SGLANG_WARMUP_FILL_MAX_REQS")
                self.assertEqual(fill.stats()["warm_rids"], 0)

    def test_measured_requests_never_skip_although_p_rewrites_their_max_new_tokens_to_1(self):
        sched, fill, log = self._fill()
        self._learn(sched)
        measured = _fill_batch(16, 2, max_new_tokens=8)
        self.assertEqual([r.sampling_params.max_new_tokens for r in measured.reqs], [1, 1])
        log.clear()
        run(sched, measured)
        self.assertIn("model_forward", log)
        # A batch mixing a warmup request with a measured one runs the real forward too.
        mixed = _fill_batch(16, 2)
        mixed.reqs[1].client_max = 8
        log.clear()
        run(sched, mixed)
        self.assertIn("model_forward", log)
        self.assertEqual(fill.skipped_batches, 0)
        run(sched, _fill_batch(16, 2))
        self.assertEqual(fill.skipped_batches, 1)
        # A batched generate input is recorded per request.
        batch = _fill_batch(8, 2)
        sched._request_dispatcher(BatchTokGen([_tok(r.rid, 1) for r in batch.reqs]))
        sched.arrived.update(r.rid for r in batch.reqs)
        run(sched, batch)
        self.assertEqual(fill.skipped_batches, 2)

    def test_class_level_hook_installed_after_fill_still_runs_around_a_skipped_batch(self):
        sched, fill, log = self._fill()
        self._learn(sched)
        orig = _FillSched.run_batch

        def around(self_, batch, pp_proxy_tensors=None):
            log.append("atrium_before")
            result = orig(self_, batch, pp_proxy_tensors)
            log.append("atrium_after")
            return result

        log.clear()
        with mock.patch.object(_FillSched, "run_batch", around):
            run(sched, _fill_batch(16, 2))
        self.assertEqual(log, ["atrium_before", "alloc", "radix_insert", "kv_transfer", "atrium_after"])
        self.assertEqual(fill.skipped_batches, 1)

    def _fenced(self, attn_tp_size=4, **kwargs):
        """A rank whose layer waits, attention-TP all-reduces and zero-fill all land in one ordered log."""
        sched, fill, log = self._fill(attn_tp_size=attn_tp_size, **kwargs)
        counter = sched.tp_worker.model_runner.token_to_kv_pool.layer_transfer_counter
        counter.wait_until = lambda layer: log.append(("wait", layer))
        zero_fill = fill._zero_fill
        fill._zero_fill = lambda fb: (log.append("zero_fill"), zero_fill(fb))[1]
        reduced = []

        def all_reduce(t):
            log.append("attn_tp_all_reduce")
            reduced.append(t)
            return t

        group = SimpleNamespace(all_reduce=all_reduce)
        parallel = SimpleNamespace(pp_size=1, attn_dp_enabled=False, tp_rank=0, attn_tp_size=attn_tp_size,
                                   attn_tp_group=group)
        patch = mock.patch.object(sys.modules["sglang.srt.runtime_context"], "get_parallel", lambda: parallel)
        patch.start()
        self.addCleanup(patch.stop)
        return sched, fill, log, reduced

    def test_skipped_forward_reduces_the_install_scalar_after_its_layer_waits_and_before_the_zero_fill(self):
        sched, fill, log, reduced = self._fenced()
        fence = fill._fence
        self.assertEqual((tuple(fence.shape), fence.dtype, str(fence.device)), ((1,), torch.float32, "cpu"))
        self._learn(sched)
        self.assertEqual(reduced, [])  # The real forward (here a double) is unchanged and gets no fence.
        for n in (1, 2):
            log.clear()
            run(sched, _fill_batch(16, 2))
            self.assertEqual(log, ["alloc", ("wait", 0), ("wait", 1), ("wait", 2), "attn_tp_all_reduce", "zero_fill",
                                   "radix_insert", "kv_transfer"])
            self.assertEqual(fill.skipped_batches, n)
        # The same startup tensor every time: no allocation per batch, and its value stays the reduced zero.
        self.assertEqual(len(reduced), 2)
        self.assertTrue(all(t is fence for t in reduced) and float(fence[0]) == 0.0)

    def test_batches_that_run_the_real_forward_never_reach_the_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = os.path.join(tmp, "arm")
            # Inactive: armed by a file that has not appeared yet.
            sched, fill, log, reduced = self._fenced(arm_file=arm)
            self._learn(sched)
            log.clear()
            run(sched, _fill_batch(16, 2))
            self.assertEqual(log.count("model_forward"), 1)
            self.assertEqual((fill.skipped_batches, reduced), (0, []))
        # Eligible but no template for the batch's capture mode.
        sched, fill, log, reduced = self._fenced()
        log.clear()
        run(sched, _fill_batch(16, 2))
        self.assertEqual((fill.no_template, fill.skipped_batches, log.count("model_forward"), reduced), (1, 0, 1, []))
        # Ineligible batches.
        self._learn(sched)
        for batch in (_fill_batch(16, 2, max_new_tokens=4), _fill_batch(16, 2, return_logprob=True),
                      _fill_batch(16, 2, mode=ForwardMode.MIXED)):
            batch.reqs[0].client_max = 1
            log.clear()
            run(sched, batch)
            self.assertIn("model_forward", log)
        self.assertEqual((fill.skipped_batches, reduced), (0, []))
        # After off the fake forward is unwrapped: nothing can reach the fence.
        fill.on_ctl(WarmupFillCtl(kind="off", reason="test"))
        log.clear()
        run(sched, _fill_batch(16, 2))
        self.assertEqual((log.count("model_forward"), fill.skipped_batches, reduced), (1, 0, []))

    def test_attention_tp_1_allocates_no_fence_and_skips_exactly_as_before(self):
        sched, fill, log, reduced = self._fenced(attn_tp_size=1)
        self.assertIsNone(fill._fence)
        self._learn(sched)
        log.clear()
        run(sched, _fill_batch(16, 2))
        self.assertEqual(log, ["alloc", ("wait", 0), ("wait", 1), ("wait", 2), "zero_fill", "radix_insert",
                               "kv_transfer"])
        self.assertEqual((fill.skipped_batches, reduced), (1, []))

    def test_module_install_takes_the_attention_tp_size_from_the_parallel_state(self):
        rt = sys.modules["sglang.srt.runtime_context"]
        for size, fenced in ((1, False), (4, True)):
            parallel = SimpleNamespace(pp_size=1, attn_dp_enabled=False, tp_rank=0, attn_tp_size=size)
            with mock.patch.object(rt, "get_parallel", lambda: parallel):
                fill = warmup_fill.install(_FillSched([]))
            self.assertEqual((fill.attn_tp_size, fill._fence is not None), (size, fenced))

    def test_module_install_only_on_a_single_stage_prefill(self):
        sched = _FillSched([])
        sched.disaggregation_mode = DisaggregationMode.NULL
        self.assertIsNone(warmup_fill.install(sched))
        self.assertEqual(vars(sched).keys() & {"run_batch", "process_input_requests"}, set())
        sched.disaggregation_mode = DisaggregationMode.DECODE
        self.assertIsInstance(warmup_fill.install(sched), DecodeFillNamespace)
        self.assertNotIn("run_batch", vars(sched))
        self.assertNotIn("_forward_raw", vars(sched.tp_worker.model_runner))
        rt = sys.modules["sglang.srt.runtime_context"]
        with mock.patch.object(rt, "get_parallel", lambda: SimpleNamespace(pp_size=2, attn_dp_enabled=False, tp_rank=0)):
            with self.assertRaisesRegex(RuntimeError, "single-stage"):
                warmup_fill.install(_FillSched([]))
        replay = SimpleNamespace(features=SimpleNamespace(enable_encoder_swa_bounded_replay=True))
        with mock.patch.object(rt, "get_exec", lambda: replay):
            with self.assertRaisesRegex(RuntimeError, "encoder SWA replay"):
                warmup_fill.install(_FillSched([]))
        env = {"SGLANG_WARMUP_FILL_ARM_FILE": "/logs/warmup-fill/arm", "SGLANG_WARMUP_FILL_MAX_REQS": "1243"}
        with mock.patch.dict(os.environ, env):
            fill = warmup_fill.install(_FillSched([]))
        self.assertEqual((fill.arm_file, fill.max_reqs, fill.off_file, fill.token, fill.active),
                         ("/logs/warmup-fill/arm", 1243, "", 0, False))

    # ---- the fill's own cache namespace

    def _hooked(self, sched):
        """Class-level stand-ins of the engine readers of a request's salt: Atrium's PROCESS hook (it admits from the
        received rows before dispatch, prefill.before_process) and the request the handler builds (Req.cache_salt)."""
        seen = []
        orig = _FillSched.process_input_requests

        def before_process(self_, recv_reqs):
            seen.extend(("process", r.rid, r.cache_salt) for x in recv_reqs for r in getattr(x, "batch", [x]))
            return orig(self_, recv_reqs)

        patch = mock.patch.object(_FillSched, "process_input_requests", before_process)
        patch.start()
        self.addCleanup(patch.stop)
        return seen

    def test_warmup_requests_are_keyed_in_the_fill_namespace_before_any_reader(self):
        sched, fill, _ = self._fill()
        seen = self._hooked(sched)
        reqs = [_tok("w1", 1), _tok("w2", 1, salt="tenant7"), _tok("m1", 8), _tok("m2", 8, salt="tenant7")]
        batch = BatchTokGen([_tok("w3", 1), _tok("m3", 8)])
        sched.process_input_requests(reqs + [batch])
        want = [("w1", FILL_SALT), ("w2", FILL_SALT + "|tenant7"), ("m1", None), ("m2", "tenant7"),
                ("w3", FILL_SALT), ("m3", None)]
        # The class-level hook already sees the namespace, and so does the handler that builds each Req.
        self.assertEqual([(rid, salt) for _, rid, salt in seen], want)
        queued = [r for x in sched.queued for r in getattr(x, "batch", [x])]
        self.assertEqual([(r.rid, r.cache_salt) for r in queued], want)
        self.assertEqual((fill.stats()["salted_reqs"], fill.stats()["warm_rids"]), (3, 3))

    def test_every_skipped_request_is_in_the_fill_namespace_whatever_path_dispatched_it(self):
        sched, fill, _ = self._fill()
        self._learn(sched)
        batch = _fill_batch(16, 2)
        direct = [_tok(r.rid, 1) for r in batch.reqs]
        for req in direct:  # (not through process_input_requests)
            sched._request_dispatcher(req)
        sched.arrived.update(r.rid for r in batch.reqs)
        run(sched, batch)
        self.assertEqual(fill.skipped_batches, 1)
        self.assertEqual([r.cache_salt for r in direct], [FILL_SALT, FILL_SALT])
        # A request already in the namespace keeps its key: salting is idempotent.
        again = _tok("w9", 1, salt=FILL_SALT + "|tenant7")
        sched.process_input_requests([again])
        self.assertEqual(again.cache_salt, FILL_SALT + "|tenant7")

    def test_off_restores_the_engine_input_path_and_later_requests_keep_their_own_keys(self):
        sched, fill, _ = self._fill()
        self.assertIn("process_input_requests", vars(sched))
        fill.on_ctl(WarmupFillCtl(kind="off", reason="test"))
        self.assertNotIn("process_input_requests", vars(sched))
        seen = self._hooked(sched)
        sched.process_input_requests([_tok("r1", 1), _tok("r2", 1, salt="tenant7")])
        self.assertEqual([(rid, salt) for _, rid, salt in seen], [("r1", None), ("r2", "tenant7")])
        self.assertEqual(fill.stats()["salted_reqs"], 0)

    def test_the_fill_namespace_is_a_different_radix_key_on_every_page(self):
        """The engine's own RadixKey (mem_cache/radix_cache.py): a radix child is found by child_key, so a real
        request with the same tokens matches no page a warm-up request inserted, and vice versa."""
        rk = _source_defs(_src("mem_cache/radix_cache.py"), ["RadixKey"],
                          "from __future__ import annotations\nfrom array import array\nfrom typing import *\n")
        RadixKey = rk["RadixKey"]
        sched, fill, _ = self._fill()
        warm, real = _tok("w", 1), _tok("m", 8)
        sched.process_input_requests([warm, real])
        tokens = rk["array"]("q", range(64))
        for page in (1, 16):
            fill_key = RadixKey(tokens, None, cache_salt=warm.cache_salt)
            real_key = RadixKey(tokens, None, cache_salt=real.cache_salt)
            for at in range(0, 64, page):
                self.assertNotEqual(fill_key.child_key_at(at, page), real_key.child_key_at(at, page))
        self.assertEqual(RadixKey(tokens, None, cache_salt=FILL_SALT).child_key(16),
                         RadixKey(tokens, None, cache_salt=warm.cache_salt).child_key(16))

    def test_decode_keys_warmup_requests_in_the_fill_namespace_until_the_off_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            off = os.path.join(tmp, "off")
            ranks = []
            for rank in range(2):
                sched = _FillSched([])
                sched.disaggregation_mode = DisaggregationMode.DECODE
                with mock.patch.dict(os.environ, {"SGLANG_WARMUP_FILL_OFF_FILE": off}):
                    ranks.append((sched, warmup_fill.install(sched)))
            (tp0, ns0), (tp1, ns1) = ranks
            seen = self._hooked(tp0)
            for _ in range(2):  # (no arm: decode keys a superset of what its prefill may skip)
                for sched, _ in ranks:
                    sched.process_input_requests([_tok("w1", 1), _tok("m1", 8), BatchTokGen([_tok("w2", 1, salt="t")])])
            self.assertEqual([(rid, salt) for _, rid, salt in seen[:3]],
                             [("w1", FILL_SALT), ("m1", None), ("w2", FILL_SALT + "|t")])
            self.assertEqual((ns0.salted, ns1.salted), (4, 4))
            self.assertEqual(tp0._poll_timeout_aborts(), [])
            open(off, "w").close()
            ns0._poll_at = 0.0
            # Only TP0 polls; its local list rides the broadcast to every rank.
            reqs = tp0._poll_timeout_aborts()
            self.assertEqual([(r.kind, type(r)) for r in reqs], [("off", WarmupFillCtl)])
            for sched, _ in ranks:
                for req in reqs:
                    sched._request_dispatcher(req)
            for sched, ns in ranks:
                self.assertTrue(ns.off)
                self.assertEqual(set(vars(sched)) & {"process_input_requests", "_poll_timeout_aborts", "run_batch"},
                                 set())
            seen.clear()
            tp0.process_input_requests([_tok("w3", 1)])
            self.assertEqual([(rid, salt) for _, rid, salt in seen], [("w3", None)])

    def test_decode_without_an_off_file_keys_for_the_whole_run(self):
        sched = _FillSched([])
        sched.disaggregation_mode = DisaggregationMode.DECODE
        ns = warmup_fill.install(sched)
        self.assertEqual(set(vars(sched)) & {"process_input_requests", "_poll_timeout_aborts"},
                         {"process_input_requests"})
        sched.process_input_requests([_tok("w1", 1)])
        self.assertEqual(ns.salted, 1)


def _scheduler_hook():
    """The overlay scheduler's own init_warmup_fill, executed on a fake scheduler."""
    text = (OVERLAY / "managers/scheduler.py").read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef) and node.name == "Scheduler":
            fn = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "init_warmup_fill")
            ns = {"os": os}
            exec(compile(ast.Module([fn], type_ignores=[]), "scheduler.py", "exec"), ns)
            return ns["init_warmup_fill"]
    raise AssertionError("no Scheduler class")


class TestSchedulerHook(unittest.TestCase):
    def test_fill_off_installs_nothing(self):
        hook = _scheduler_hook()
        for value in (None, "", "0", "false"):
            sched = _FillSched([])
            before = dict(vars(sched))
            env = {k: v for k, v in os.environ.items() if k != "SGLANG_WARMUP_FILL"}
            if value is not None:
                env["SGLANG_WARMUP_FILL"] = value
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(warmup_fill, "install") as inst:
                hook(sched)
            inst.assert_not_called()
            self.assertIsNone(sched.warmup_fill)
            self.assertEqual(set(vars(sched)) - set(before), {"warmup_fill"})
            self.assertNotIn("_forward_raw", vars(sched.tp_worker.model_runner))
            self.assertEqual(len(sched._request_dispatcher._mapping), len(_FillSched([])._request_dispatcher._mapping))

    def test_fill_on_calls_install(self):
        hook = _scheduler_hook()
        sched = _FillSched([])
        with mock.patch.dict(os.environ, {"SGLANG_WARMUP_FILL": "1"}):
            hook(sched)
        self.assertIsInstance(sched.warmup_fill, WarmupFill)
        self.assertIn("run_batch", vars(sched))

    def test_overlay_scheduler_is_the_normal_seam_plus_the_hook_only(self):
        import hashlib

        base = BASE_SCHEDULER.read_bytes()
        self.assertEqual(hashlib.sha256(base).hexdigest(),
                         "51b43d6af4fe4fdef3b5016b1e9a16e36e72634258fb61e30ffc6d9cb33a29bd")
        scheduler = (OVERLAY / "managers/scheduler.py").read_bytes()
        self.assertEqual(hashlib.sha256(scheduler).hexdigest(),
                         "790b1ad4e0adb3b6732becb174602b0c1c099aecefb3856d9dda31afbc2e2e2c")
        diff = list(difflib.unified_diff(base.decode().splitlines(), scheduler.decode().splitlines(), n=0))
        removed = [line for line in diff[2:] if line.startswith("-")]
        added = [line[1:] for line in diff[2:] if line.startswith("+")]
        self.assertEqual(removed, [])
        self.assertEqual(
            [line for line in added if line.strip()],
            [
                "        self.init_warmup_fill()",
                "    def init_warmup_fill(self) -> None:",
                '        """SGLANG_WARMUP_FILL: wrap run_batch and the target forward at init; nothing is installed when off."""',
                "        self.warmup_fill = None",
                '        if os.environ.get("SGLANG_WARMUP_FILL", "").lower() in ("1", "true"):',
                "            from sglang.srt.managers import warmup_fill",
                "            self.warmup_fill = warmup_fill.install(self)",
            ],
        )


class TestImageContract(unittest.TestCase):
    """What warmup_fill.py wraps, calls or reads, checked in the 7 engine files of the production image (not the twin).

    The engine cannot be imported on a CPU desk (CUDA kernels), so the contract is read from the image sources."""

    @staticmethod
    def _tree(rel):
        path = _src(rel)
        text = path.read_text()
        return text, ast.parse(text)

    @staticmethod
    def _method(tree, cls, name):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls:
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == name:
                        return m
        return None

    def test_attention_tp_all_reduce_and_runner_device_in_the_exact_sources(self):
        import hashlib

        path = _src("layers/dp_attention.py")
        self.assertTrue(hashlib.sha256(path.read_bytes()).hexdigest().startswith("eaa5b9c6"))
        text, tree = self._tree("layers/dp_attention.py")
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "attn_tp_all_reduce")
        self.assertEqual([a.arg for a in fn.args.args], ["input"])
        self.assertEqual(ast.get_source_segment(text, fn.body[0]), "return get_parallel().attn_tp_group.all_reduce(input)")
        mr, _ = self._tree("model_executor/model_runner.py")
        self.assertIn("self.device = get_device().device", mr)
        self.assertIn("torch.get_device_module(self.device).set_device(get_device().gpu_id)", mr)
        # The attention-TP width the DSPARK worker in the same image reads.
        dspark, _ = self._tree("speculative/dspark_components/dspark_worker_v2.py")
        self.assertIn("get_parallel().attn_tp_size > 1", dspark)

    def test_the_engine_reads_input_on_the_instance_and_keys_its_tree_on_the_request_salt(self):
        sched_text = (OVERLAY / "managers/scheduler.py").read_text()
        # recv_requests calls it on the instance: an instance wrapper runs before the class-level hook chain.
        self.assertEqual(sched_text.count("self.process_input_requests(recv_reqs)"), 1)
        self.assertIn("cache_salt=recv_req.cache_salt,", sched_text)
        text, tree = self._tree("mem_cache/radix_cache.py")
        child = ast.get_source_segment(text, self._method(tree, "RadixKey", "child_key_at"))
        self.assertIn("return ((self.extra_key, self.cache_salt), plain)", child)

    def test_image_files_are_the_sha_verified_copies(self):
        import hashlib

        for rel, prefix in IMAGE_FILES.items():
            self.assertTrue(hashlib.sha256(_src(rel).read_bytes()).hexdigest().startswith(prefix), rel)

    def test_target_forward_entry(self):
        text, tree = self._tree("model_executor/model_runner.py")
        raw = self._method(tree, "ModelRunner", "_forward_raw")
        self.assertEqual([a.arg for a in raw.args.args], ["self", "forward_batch", "pp_proxy_tensors"])
        # forward() and the elastic-EP retry call it on the instance, so an instance wrapper sees every call.
        self.assertEqual(text.count("output = self._forward_raw(forward_batch, pp_proxy_tensors)"), 2)
        out = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelRunnerOutput")
        fields = [n.target.id for n in out.body if isinstance(n, ast.AnnAssign)]
        self.assertEqual(fields[:2], ["logits_output", "can_run_graph"])
        for attr in ("self.hisparse_coordinator = None", "self.runner_ids = RunnerIds(", "self.token_to_kv_pool = "):
            self.assertIn(attr, text)
        self.assertIsNotNone(self._method(tree, "ModelRunner", "_maybe_execute_deferred_mamba_cow_and_clear"))
        tp_text, tp_tree = self._tree("managers/tp_worker.py")
        self.assertIn("return self._model_runner", tp_text)
        gen = ast.get_source_segment(tp_text, self._method(tp_tree, "TpModelWorker", "forward_batch_generation"))
        self.assertIn("out = self.model_runner.forward(", gen)
        self.assertIn("self.set_hicache_consumer(batch.hicache_consumer_index)", gen)

    def test_dspark_prefill_reads_only_hidden_states_and_indices_of_the_target_output(self):
        text, tree = self._tree("speculative/dspark_components/dspark_worker_v2.py")
        body = ast.get_source_segment(text, self._method(tree, "DSparkWorkerV2", "_forward_prefill")
                                      or next(m for m in ast.walk(tree)
                                              if isinstance(m, ast.FunctionDef) and m.name == "_forward_prefill"))
        self.assertIn("self.target_worker.forward_batch_generation(", body)
        self.assertIn("capture_hidden_mode=CaptureHiddenMode.FULL", body)
        reads = sorted(set(re.findall(r"logits_output\.(\w+)", body)))
        self.assertEqual(reads, ["hidden_states", "hidden_states_token_indices"])

    def test_kv_writes_on_extend_use_out_cache_loc_and_the_window_write_ids(self):
        text, tree = self._tree("layers/attention/trtllm_mha_backend.py")
        self.assertIn(
            "metadata.swa_out_cache_loc = self.runner_ids.write_ids(\n"
            "                forward_batch, IdSpaceKind.SLIDING_WINDOW\n            )", text)
        ext = ast.get_source_segment(text, self._method(tree, "TRTLLMHAAttnBackend", "forward_extend"))
        self.assertIn("KVWriteLoc.for_batch(", ext)
        self.assertIn("self.runner_ids, self.forward_metadata.swa_out_cache_loc", ext)
        rt, rtree = self._tree("mem_cache/kv/alloc/runner_ids.py")
        w = self._method(rtree, "RunnerIds", "write_ids")
        self.assertEqual([a.arg for a in w.args.args], ["self", "forward_batch", "kind"])
        self.assertIn("pad_with_sink(ids, out_cache_loc.shape[0])", ast.get_source_segment(rt, w))

    def test_pools_expose_what_the_zero_fill_reads(self):
        text, tree = self._tree("mem_cache/swa_memory_pool.py")
        for name in ("get_contiguous_buf_infos", "get_state_buf_infos", "register_layer_transfer_counter"):
            self.assertIsNotNone(self._method(tree, "SWAKVPool", name), name)
        for attr in ("self.full_kv_pool = ", "self.swa_kv_pool = ", "self.layer_transfer_counter = "):
            self.assertIn(attr, text)
        mtext, mtree = self._tree("mem_cache/memory_pool.py")
        self.assertIsNotNone(self._method(mtree, "MHATokenToKVPool", "_pd_registerable_tensors"))
        self.assertIsNone(self._method(mtree, "MHATokenToKVPool", "get_kv_scale_buf_infos"))
        self.assertIsNone(self._method(mtree, "KVCache", "get_kv_scale_buf_infos"))
        self.assertIn("self._kv_buffer_descs = self._build_kv_buffer_descs()", mtext)
        self.assertIn('__slots__ = ("name", "shape", "row_bytes", "tokens_per_row")', mtext)
        self.assertIn("holds_state_slots: bool = False", mtext)


if __name__ == "__main__":
    unittest.main()
