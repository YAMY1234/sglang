"""CPU-only checks of the failed-load seam, without loading GPU dependencies.

The production methods are compiled unchanged against small request/cache fakes.
The four-stage scheduling and relayed requeue cases live in Atrium's adapter tests.
"""

import ast
import runpy
import sys
from array import array
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


@pytest.mark.parametrize(
    "name",
    [
        "SGLANG_DISAGG_PP_EAGER_SEND",
        "SGLANG_DISAGG_PREFILL_COMPLETE_HYBRID",
        "SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE",
        "SGLANG_HICACHE_SWA_BACKUP_ENDPOINTS_ONLY",
    ],
)
def test_overlay_fields_are_declared_and_off_by_default(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    envs = runpy.run_path(str(ROOT / "environ.py"))["envs"]
    assert getattr(envs, name).get() is False
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name).get() is True


def method(path, cls, name, **namespace):
    tree = ast.parse((ROOT / path).read_text())
    owner = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls
    )
    fn = next(
        (n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name),
        None,
    )
    assert fn is not None, f"{cls}.{name} is missing"
    fn.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            fn,
        ],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace
    )
    return namespace[name]


@pytest.mark.parametrize("eager", [False, True])
def test_eager_send_field_runs_the_existing_pipeline_guard(monkeypatch, eager):
    monkeypatch.setenv("SGLANG_DISAGG_PP_EAGER_SEND", str(int(eager)))
    envs = runpy.run_path(str(ROOT / "environ.py"))["envs"]
    can_send = method(
        "disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "_can_send_kv_on_transfer_info",
        envs=envs,
        get_parallel=lambda: SimpleNamespace(pp_size=4),
        get_memory=lambda: SimpleNamespace(enable_unified_memory=False),
    )
    sched = SimpleNamespace(
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(_dcp_pack_max_tokens=None)
        )
    )
    assert can_send(sched) is eager


@pytest.mark.parametrize("hybrid", [False, True])
def test_hybrid_field_runs_the_existing_bootstrap_guard(monkeypatch, hybrid):
    monkeypatch.setenv("SGLANG_DISAGG_PREFILL_COMPLETE_HYBRID", str(int(hybrid)))
    envs = runpy.run_path(str(ROOT / "environ.py"))["envs"]
    can_prefill = method(
        "disaggregation/prefill.py",
        "PrefillBootstrapQueue",
        "can_prefill_before_bootstrap",
        envs=envs,
        get_disagg=lambda: SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_complete",
            optimistic_prefill_attempts=1,
        ),
        _uses_write_through_cache=lambda cache: True,
    )
    queue = SimpleNamespace(scheduler=SimpleNamespace(tree_cache=object()))
    req = SimpleNamespace(
        prefill_attempt_count=0,
        swa_branching_seqlen=16,
        kv=SimpleNamespace(cache_protected_len=0),
    )
    assert can_prefill(queue, req) is hybrid


def discard_method(monkeypatch):
    class FinishAbort:
        def __init__(self, message, status_code):
            self.message, self.status_code = message, status_code

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.req_types",
        SimpleNamespace(FINISH_ABORT=FinishAbort),
    )
    return method(
        "mem_cache/unified_radix_cache.py",
        "UnifiedRadixCache",
        "_discard_failed_loads",
        HTTPStatus=HTTPStatus,
    )


def request(rid):
    return SimpleNamespace(rid=rid, skip_radix_cache_insert=False, request_discard=Mock())


def cache_with_handler(handle):
    return SimpleNamespace(
        linker=SimpleNamespace(cache_linker=SimpleNamespace(handle_failed_load=handle))
    )


def test_handled_failure_stays_in_pipeline_without_discarding_batch_peer(monkeypatch):
    failed, peer = request("failed"), request("peer")
    handle = Mock(return_value=True)
    cache = cache_with_handler(handle)
    assert discard_method(monkeypatch)(cache, [failed, peer], {"failed"}) == []
    handle.assert_called_once_with(failed)
    assert failed.skip_radix_cache_insert
    assert not peer.skip_radix_cache_insert
    failed.request_discard.assert_not_called()
    peer.request_discard.assert_not_called()


@pytest.mark.parametrize("handle", [None, lambda req: False])
def test_default_or_declined_failure_preserves_native_abort(monkeypatch, handle):
    failed, peer = request("failed"), request("peer")
    cache = cache_with_handler(handle)
    assert discard_method(monkeypatch)(cache, [failed, peer], {"failed"}) == [failed]
    assert failed.skip_radix_cache_insert
    reason = failed.request_discard.call_args.args[0]
    assert reason.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    peer.request_discard.assert_not_called()


def test_success_does_not_inspect_failure_callback(monkeypatch):
    cache = SimpleNamespace()  # Access to cache.linker would fail on the success path.
    peer = request("peer")
    assert discard_method(monkeypatch)(cache, [peer], set()) == []
    peer.request_discard.assert_not_called()


@pytest.mark.parametrize("unaccepted", [False, True], ids=["sampling-mask", "grammar"])
def test_failed_result_stays_parked_without_accepting_invalid_output(unaccepted):
    callback = Mock(return_value=True)
    moved = Mock()
    recover = method(
        "disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "_recover_failed_external_result",
        move=moved,
        get_disagg=lambda: SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_complete"
        ),
    )
    req = SimpleNamespace(
        output_ids=[97] if unaccepted else [],
        skip_radix_cache_insert=False,
        disagg_kv_sender=Mock(),
        time_stats=Mock(),
    )
    sched = SimpleNamespace(
        enable_unified_cache_external_linker=True,
        tree_cache=SimpleNamespace(
            linker=SimpleNamespace(
                cache_linker=SimpleNamespace(handle_failed_result=callback)
            )
        ),
        checkpoint_disagg_prefill=Mock(),
        disagg_prefill_transfer_queue=[],
    )
    assert recover(sched, req, unaccepted_token=unaccepted)
    callback.assert_called_once_with(req)
    assert req.output_ids == []
    assert req.skip_radix_cache_insert
    sched.checkpoint_disagg_prefill.assert_called_once_with(req)
    moved.assert_called_once_with([req], sched.disagg_prefill_transfer_queue)
    req.disagg_kv_sender.mark_prefill_complete.assert_called_once_with()
    req.time_stats.set_prefill_transfer_queue_entry_time.assert_called_once_with()


@pytest.mark.parametrize(
    "enabled,handle", [(False, None), (True, None), (True, lambda req: False)]
)
def test_unhandled_result_keeps_native_error_state(enabled, handle):
    recover = method(
        "disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "_recover_failed_external_result",
    )
    req = SimpleNamespace(output_ids=[97], skip_radix_cache_insert=False)
    sched = SimpleNamespace(
        enable_unified_cache_external_linker=enabled,
        tree_cache=SimpleNamespace(
            linker=SimpleNamespace(
                cache_linker=SimpleNamespace(handle_failed_result=handle)
            )
        ),
    )
    assert not recover(sched, req, unaccepted_token=True)
    assert req.output_ids == [97]
    assert not req.skip_radix_cache_insert


@pytest.mark.parametrize("keeps_place", [False, True], ids=["native", "keeps-place"])
@pytest.mark.parametrize("pending", [False, True], ids=["resolved", "parked"])
@pytest.mark.parametrize("kept", [False, True], ids=["withheld", "kept-at-decode"])
def test_requeue_keeps_handshake_and_restarts_only_unsent_stage(
    monkeypatch, pending, kept, keeps_place
):
    monkeypatch.setenv("SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE", str(int(keeps_place)))
    released = Mock()

    def move(reqs, dst, *, at=None):
        assert at == 0
        for req in reqs:
            req.owner_list.remove(req)
            req.owner_list = dst
        dst[at:at] = reqs

    requeue = method(
        "disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin",
        "requeue_failed_load",
        array=array,
        release_kv_cache=released,
        move=move,
        CacheRequestOutcome=SimpleNamespace(ABORT="abort"),
        envs=runpy.run_path(str(ROOT / "environ.py"))["envs"],
    )
    sender = SimpleNamespace(
        curr_idx=7, conclude_state="success", _prefill_complete_time=123
    )
    lp = SimpleNamespace(
        **{
            name: [1]
            for name in (
                "output_token_logprobs_val",
                "output_token_logprobs_idx",
                "output_top_logprobs_val",
                "output_top_logprobs_idx",
                "output_token_ids_logprobs_val",
                "output_token_ids_logprobs_idx",
            )
        }
    )
    req = SimpleNamespace(
        rid="failed",
        cache_request_handle="attempt-0",
        output_ids=[41],
        grammar=SimpleNamespace(rollback=Mock(), finished=True),
        return_logprob=True,
        logprob=lp,
        return_sampling_mask=True,
        sampling_mask_rows=SimpleNamespace(take=Mock()),
        reset_for_retract=Mock(),
        start_send_idx=32,
        end_send_idx=32,
        disagg_decode_prefix_len=8,
        disagg_kv_sender=sender,
        pending_bootstrap=pending,
        metadata_buffer_index=9,
        bootstrap_room=5,
        kv_sent_on_transfer_info=True,
        skip_radix_cache_insert=True,
        clear_requested_finish=Mock(),
        discard_output_reason="old discard",
        time_stats=Mock(),
        advance_cache_request_handle=Mock(),
        storage_prefetch_retry_attempts=3,
        storage_prefetch_last_match_len=12,
        inflight_steps=0,
    )
    transfer = [req]
    req.owner_list = transfer
    peer = object()
    earlier_retry = object()
    sched = SimpleNamespace(
        tree_cache=Mock(),
        waiting_queue=[peer],
        processed_tokens_counter=37,
        disagg_void_retries=(earlier_retry,),
    )
    requeue(sched, req, transfer, kept_at_decode=kept)
    sched.tree_cache.finish.assert_called_once_with("attempt-0", "abort")
    released.assert_called_once_with(req, sched.tree_cache, checkpoint=False)
    assert not transfer
    assert sched.waiting_queue == [req, peer]
    assert req.pending_bootstrap is pending
    assert req.metadata_buffer_index == 9 and req.bootstrap_room == 5
    assert req.disagg_decode_prefix_len == req.start_send_idx == 8
    assert req.disagg_kv_sender is sender and sender._prefill_complete_time == 123
    assert sender.curr_idx == (7 if kept else 0)
    assert sender.conclude_state == "success"
    assert req.kv_sent_on_transfer_info is kept
    assert req.end_send_idx == -1
    assert list(req.output_ids) == []
    assert req.customized_info is None
    assert req.hidden_states_tensor is None and req.output_dsa_topk_indices is None
    assert req.discard_output_reason is None
    req.clear_requested_finish.assert_called_once_with()
    assert req.storage_prefetch_retry_attempts == 0
    assert req.storage_prefetch_last_match_len is None
    assert req.arrival_processed_tokens == 37
    # With SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE the retry goes first after the
    # earlier ones; every PP stage runs the same requeues in the same order.
    assert list(sched.disagg_void_retries) == (
        [earlier_retry, req] if keeps_place else [earlier_retry]
    )
    req.grammar.rollback.assert_called_once_with(1)
    assert not req.grammar.finished
    assert all(values == [] for values in vars(lp).values())
    req.sampling_mask_rows.take.assert_called_once_with()
    req.time_stats.reset_prefill_retry_time.assert_called_once_with()
    req.time_stats.set_wait_queue_entry_time.assert_called_once_with()
    req.advance_cache_request_handle.assert_called_once_with()


@pytest.mark.parametrize("streaming", [False, True], ids=["plain", "streaming"])
@pytest.mark.parametrize("fresh", [False, True], ids=["same-room", "eager-room"])
def test_requeue_holds_a_failed_load_row_until_the_caller_gives_it_back(
    fresh, streaming
):
    """``hold_kv``: the row leaves the request and the tree now; its pages and
    row go back only at ``release_held_kv``, counted as session rows until then.
    An eager recompute's fresh room holds the row the same way. A streaming
    turn's row is its session slot's: the slot leaves the session and its tree
    lock goes now, before the session would free the row under the read."""
    events = []
    storage = SimpleNamespace(
        end_network_transfer=lambda r: events.append(("end", r.rid)),
        hold_row=lambda h: events.append(("hold", h.kv.req_pool_idx)),
        release_row=lambda h: events.append(("release_row", h.kv.req_pool_idx)),
    )

    class Req:
        pass

    names = dict(kv_storage_of=lambda *_: storage, Req=Req)
    path, cls = "disaggregation/prefill.py", "SchedulerDisaggregationPrefillMixin"
    detach = method(path, cls, "_detach_failed_load_kv", **names)
    give_back = method(path, cls, "release_held_kv", **names)
    released = Mock()
    requeue = method(
        path,
        cls,
        "requeue_failed_load",
        array=array,
        release_kv_cache=released,
        move=lambda reqs, dst, *, at: dst.insert(at, *reqs),
        CacheRequestOutcome=SimpleNamespace(ABORT="abort"),
        envs=runpy.run_path(str(ROOT / "environ.py"))["envs"],
        **names,
    )
    rows = method(
        "managers/scheduler_components/pool_stats_observer.py",
        "SchedulerPoolStatsObserver",
        "_session_kv_rows",
    )
    session = SimpleNamespace(slots={}, _free_slot_mamba=lambda slot: None)
    tree = SimpleNamespace(
        finish=Mock(),
        on_release=lambda r, checkpointed: events.append(("on_release", checkpointed)),
        unlock=lambda lock: events.append(("unlock", lock)),
        free_kv_row=lambda kv, ranges: events.append(("free", kv.req_pool_idx, ranges)),
        session_records=lambda: {sid: s.kv for sid, s in session.slots.items()},
        session=session,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    )
    session.cache = tree
    streaming_path = "session/streaming_session.py", "StreamingSession"
    borrowed = method(
        *streaming_path, "borrowed_slot", _is_streaming=lambda r: r.session is not None
    )
    release = method(*streaming_path, "release_session", logger=Mock(), **names)
    session.borrowed_slot = lambda r: borrowed(session, r)
    session.release_session = lambda sid: release(session, sid)
    tree.failed_load_rows = lambda: method(
        "mem_cache/base_prefix_cache.py", "BasePrefixCache", "failed_load_rows"
    )(tree)

    def kv(row):
        return SimpleNamespace(
            req_pool_idx=row,
            holds_kv=row is not None,
            holds_mamba=False,
            cache_protected_len=0,
            kv_allocated_len=256 if row is not None else 0,
        )

    req = Mock(rid="failed", kv=kv(3), lock="lock", output_ids=[])
    req.detach_kv = lambda: (req.kv, setattr(req, "kv", kv(None)))[0]
    if streaming:  # (a turn borrows its slot's record; the slot keeps the lock)
        slot = SimpleNamespace(kv=req.kv, lock="slot-lock")
        session.slots[req.session.session_id] = slot
        req.lock = None
    else:
        req.session = None
    sched = SimpleNamespace(
        tree_cache=tree,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        waiting_queue=[],
        processed_tokens_counter=0,
    )
    sched._detach_failed_load_kv = lambda r: detach(sched, r)
    sched._force_eager_recompute_miss = Mock()
    req.bootstrap_room = 5
    fresh_sender = SimpleNamespace(kv_mgr=SimpleNamespace(attn_dp_rank=0))
    req.disagg_kv_sender.kv_mgr.eager_recompute_sender = lambda old, new: (
        fresh_sender if (old, new) == (5, 9) else None
    )
    held = []
    requeue(sched, req, hold_kv=held.append, new_room=9 if fresh else None)
    released.assert_not_called()
    assert req.bootstrap_room == (9 if fresh else 5)
    assert (req.disagg_kv_sender is fresh_sender) is fresh
    assert sched.waiting_queue == [req] and not req.kv.holds_kv and req.lock is None
    assert [h.kv.req_pool_idx for h in held] == [3]
    released_lock = (
        [("unlock", "slot-lock")]
        if streaming
        else [("on_release", False), ("unlock", "lock")]
    )
    assert events == [*released_lock, ("end", "failed"), ("hold", 3)]
    assert session.slots == {} and (not streaming or slot.lock is None)
    assert [r.req_pool_idx for r in rows(SimpleNamespace(tree_cache=tree))] == [3]
    give_back(sched, held[0])
    assert events[len(released_lock) + 2 :] == [
        ("free", 3, [(0, 256)]),
        ("release_row", 3),
    ]
    assert rows(SimpleNamespace(tree_cache=tree)) == [] and tree.failed_load_rows() == {}
