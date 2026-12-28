import types

import pytest

from sglang.srt.managers import dp_decode_placement as pl
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def drain(monkeypatch):
    monkeypatch.setenv("SGLANG_DP_DECODE_BIND_AT_LANDING", "1")
    monkeypatch.setenv("MSPARK_DP_BIND_WHEN_ROOM", "1")

    def make(wait, reqs, tokens):
        monkeypatch.setenv("MSPARK_DP_BIND_WAIT_S", str(wait))
        now = [100.0]
        binder = pl.LandingBinder(("h", 1), 300.0, clock=lambda: now[0], reserve=0)
        budget = pl.DecodePlacementBudget(len(reqs), req_cost_tokens=100, clock=lambda: now[0])
        budget.reqs, budget.tokens = list(reqs), list(tokens)
        budget.cap_reqs, budget.cap_tokens = [48] * len(reqs), [10_000] * len(reqs)

        def land(n):
            binder.landed.append((now[0], now[0], types.SimpleNamespace(input_ids=[0] * n), True))

        def run(after=0.0):
            now[0] += after
            return [(len(r.input_ids), t) for r, t in binder.drain(budget, range(len(reqs)))]

        return land, run

    return make


def test_bind_wait_takes_only_a_rank_that_adds_no_step_time(drain):
    land, run = drain(0.3, reqs=[5, 4, 5], tokens=[3000, 2900, 2000])
    land(500)  # rank 1 has a free row but would pass 3000 tokens; rank 2 has the tokens but not the row
    land(80)  # rank 1 takes it: 5 rows, 2980 tokens
    assert run() == [(80, 1)]
    assert run(0.2) == []
    assert run(0.2) == [(500, 2)]  # past the wait: the least added step time


def test_no_bind_wait_places_at_once(drain):
    land, run = drain(0, reqs=[5, 4, 5], tokens=[3000, 2900, 2000])
    land(500)
    assert len(run()) == 1
