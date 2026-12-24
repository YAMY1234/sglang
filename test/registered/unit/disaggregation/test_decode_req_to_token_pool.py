import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _init_decode_pool(pool):
    DecodeReqToTokenPool.__init__(
        pool,
        size=1,
        max_context_len=4,
        device="cpu",
        enable_memory_saver=False,
        pre_alloc_size=1,
    )
    return pool


def test_decode_pool_supports_noop_aux_cache_contract():
    pool = _init_decode_pool(DecodeReqToTokenPool.__new__(DecodeReqToTokenPool))
    req_to_token = pool.req_to_token.clone()

    pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=torch.tensor([1]),
        target_seq_lens_cpu=torch.tensor([3]),
    )
    pool.reset_aux_cache_allocator()

    assert torch.equal(pool.req_to_token, req_to_token)


@pytest.mark.parametrize(
    "pool_cls, pool_kwargs",
    [(ReqToTokenPool, {}), (DecodeReqToTokenPool, {"pre_alloc_size": 0})],
    ids=["ReqToTokenPool", "DecodeReqToTokenPool"],
)
def test_request_pool_clear_keeps_row_generations_monotonic(pool_cls, pool_kwargs):
    """Readers that stash req_generation[row] detect row reuse by inequality with
    the live value. clear() (flush_cache) must not reset the counter: the row's
    next request would otherwise match the generation its previous request had."""
    pool = pool_cls(
        size=2,
        max_context_len=4,
        device="cpu",
        enable_memory_saver=False,
        **pool_kwargs,
    )

    def start_request() -> int:
        (row,) = pool.alloc([SimpleNamespace(kv=ReqKvInfo())])
        return row

    row = start_request()
    stored_generation = pool.req_generation[row].item()

    pool.clear()

    assert start_request() == row
    assert pool.req_generation[row].item() != stored_generation


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


class _FakeEvent:
    def __init__(self):
        self.ready = False

    def query(self):
        return self.ready


def test_free_quarantine_holds_frees_until_the_next_forward_ends():
    from sglang.srt.disaggregation.free_quarantine import FreeQuarantine

    events, syncs, freed = [], [], []
    q = FreeQuarantine(lambda stream: events.append(_FakeEvent()) or events[-1], lambda: syncs.append(1))
    q.defer(freed.append, "before-any-launch")
    assert freed == ["before-any-launch"]  # nothing in flight: freed at once
    q.on_launch(None)  # forward 1
    q.defer(freed.append, "row-a")  # freed while forward 1 runs
    q.on_launch(None)  # forward 2
    assert q.drain() == 0 and freed == ["before-any-launch"]
    events[0].ready = True  # forward 1 done: row-a waits for forward 2
    assert q.drain() == 0 and q.pending() == 1
    events[1].ready = True  # forward 2 done (ordered after all of forward 1)
    assert q.drain() == 1 and freed[-1] == "row-a"
    assert syncs == []


def test_free_quarantine_idle_releases_after_one_device_sync():
    from sglang.srt.disaggregation.free_quarantine import FreeQuarantine

    events, syncs, freed = [], [], []
    q = FreeQuarantine(lambda stream: events.append(_FakeEvent()) or events[-1], lambda: syncs.append(1))
    q.on_launch(None)
    q.defer(freed.append, "page-x")
    assert q.drain() == 0 and syncs == []  # forward 1 still running: no sync
    events[0].ready = True  # no further launch comes (idle)
    assert q.drain() == 1 and freed == ["page-x"] and syncs == [1]
    assert q.drain() == 0 and syncs == [1]  # nothing held: no more syncs


def test_free_quarantine_install_defers_row_kv_and_state_frees():
    from sglang.srt.disaggregation.free_quarantine import install

    class Pool:
        def __init__(self):
            self.free_slots, self.freed = [], []

        def free_rows(self, rows):
            self.free_slots.extend(rows)

        def free(self, idx):
            self.freed.append(idx)

    class Alloc(Pool):
        def __init__(self):
            super().__init__()
            self.state_slots = Pool()

    rp, alloc, events = Pool(), Alloc(), []
    q = install(rp, alloc, new_event=lambda s: events.append(_FakeEvent()) or events[-1], device_sync=lambda: None)
    q.on_launch(None)
    rp.free_rows([3])
    alloc.free("kv-pages")
    alloc.state_slots.free("slot-7")
    assert rp.free_slots == [] and alloc.freed == [] and alloc.state_slots.freed == []
    q.on_launch(None)
    for e in events:
        e.ready = True
    assert q.drain() == 3
    assert rp.free_slots == [3] and alloc.freed == ["kv-pages"] and alloc.state_slots.freed == ["slot-7"]
