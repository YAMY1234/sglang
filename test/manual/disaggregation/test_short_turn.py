"""CPU-only controller and keeper integration. Put Atrium, its tests, tests/service and tests/adapters/sglang on PYTHONPATH."""

import importlib.util
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace as NS

import msgpack
import numpy as np
import pytest
import zmq
from atrium.adapters.sglang import caps, decode, windowdecode
from atrium.adapters.sglang.exportepoch import ExportEpoch
from atrium.adapters.sglang.rank import RankConfig
from atrium.adapters.sglang.shortturn import LocalKeeper, LocalRank, fingerprint
from atrium.adapters.sglang.windowpool import WindowPool
from atrium.service import protocol as P
from sgl_fake import FakeSWAAllocator

SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def load(monkeypatch, module, path):
    spec = importlib.util.spec_from_file_location(module, SRT / path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module, mod)
    spec.loader.exec_module(mod)
    return mod


class Request:
    def __init__(self, n, room=2):
        self.bootstrap_room = room
        self.rid = str(room)
        self.bootstrap_host = "p"
        self.cache_salt = "tenant"
        self.origin_input_ids = array("q", range(n))
        self.output_ids = []
        self.kv = kv = NS(
            req_pool_idx=None, holds_kv=False, cache_protected_len=0, cursor=0
        )
        kv.protect_prefix = lambda x: setattr(kv, "cache_protected_len", x)
        kv.commit_prealloc = lambda x: setattr(kv, "committed", x)
        kv.get_evicted_seqlen = lambda pool: kv.cursor
        kv.set_evicted_seqlen = lambda pool, x: setattr(kv, "cursor", x)
        kv.window_dead_lo = lambda ps: kv.cache_protected_len
        self.time_stats = NS(set_bootstrap_done_time=lambda: None)
        self.sampling_params = NS(max_new_tokens=64)
        self.owner_list = self.finished_reason = self.to_finish = None
        self.grammar_key = self.grammar = self.input_embeds = self.lora_id = (
            self.session
        ) = None
        self.multimodal_inputs = None
        self.is_retracted = self.return_logprob = self.return_sampling_mask = False
        self.return_hidden_states = self.return_routed_experts = False

    def owned_kv_len(self):
        return self.kv.committed

    def finished(self):
        return self.finished_reason is not None


class FINISH_ABORT:
    pass


class Rig:
    def __init__(self, monkeypatch):
        lists = load(
            monkeypatch,
            "sglang.srt.managers.scheduler_components.request_list",
            "managers/scheduler_components/request_list.py",
        )
        self.api = load(monkeypatch, "short_turn", "disaggregation/short_turn.py")
        self.move = lists.move
        self.polls, self.sent = [], []
        self.vote = lambda values: values

        def reduce(values, group):
            self.polls.append(values)
            return self.vote(values)

        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.disaggregation.base.conn",
            NS(KVPoll=NS(Bootstrapping=1, WaitingForInput=2)),
        )
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.disaggregation.utils",
            NS(
                _is_fake_transfer=lambda req: False,
                _all_reduce_polls=reduce,
                _poll_with_failure_injection=lambda pollers: [p.state for p in pollers],
            ),
        )
        epoch = ExportEpoch()
        pages = epoch.add_pages(1, 98)
        words = epoch.add_words(98)
        cfg = RankConfig(
            "gen",
            "d0",
            "host",
            0,
            stage=0,
            nstages=4,
            group="D",
            tpb=64,
            page_bytes=16,
            kv_logical=64,
            num_pages=96,
            logical={0: 64, 1: 64},
            caps=caps.CLASSES["S5"],
            req_log=False,
            d_req_log=False,
        )
        members = [dict(member=f"d{i}", **epoch.report()) for i in range(4)]
        for i in range(1, 4):
            members[i]["source_process"] = bytes([i]) * 16
        self.rank = rank = LocalRank(
            cfg,
            None,
            window_epoch=epoch,
            window_mode="claim",
            page_members=members,
            hold_members=members,
        )
        rank.ch = NS(send=self.sent.append)
        rank.ready = rank.claim_ids = rank.window_ready = True
        self.alloc = alloc = FakeSWAAllocator(None, 96, 96, 64)
        mapping = alloc.full_to_swa_index_mapping
        alloc.set_full_to_swa_mapping = mapping.__setitem__
        alloc.clear_full_to_swa_mapping = lambda ids: mapping.__setitem__(ids, 0)
        self.rows = rows = np.zeros((2, 6144), np.int64)
        pool = WindowPool(alloc, rows, 64)
        self.k = LocalKeeper(
            pool,
            rank,
            budget_us=float("inf"),
            window_tokens=512,
            window_epochs=pages,
            window_mode="claim",
            page_words=words,
        )
        monkeypatch.setattr(decode, "_K", self.k)
        monkeypatch.setattr(decode, "_ABANDON", rank.exec_abandon)
        monkeypatch.setattr(decode, "_received", set())
        slots = NS(
            size=96,
            row_width=6144,
            available_size=lambda: 1,
            free_slots=[1],
            req_generation=[0, 0],
            write=rows.__setitem__,
        )

        def acquire(reqs):
            slots.req_generation[1] += 1
            reqs[0].kv.req_pool_idx = 1
            reqs[0].kv.holds_kv = True
            return [1]

        def allocate(allocator, **kw):
            assert not kw["uses_swa_tail"]
            return allocator.alloc_row(kw["delta_len"], 0)[0]

        processor = NS(
            commit_handoff_token=lambda req, token: req.output_ids.append(token)
        )
        sched = NS(
            last_batch=None,
            max_running_requests=96,
            request_retirer=NS(abort=self.cancel),
            batch_result_processor=processor,
        )
        self.q = q = NS(
            scheduler=sched,
            req_to_token_pool=slots,
            gloo_group=object(),
            _active_req_count=lambda: 0,
            draft_kv_ring=NS(min_pos=[0, 0]),
            _window_aware_allocatable_token_budgets=lambda: (6000, {"swa": 6000}),
            _required_admission_tokens=lambda req, n, c, r: n + 64,
            num_reserved_decode_tokens=64,
            _storage=lambda: NS(acquire=acquire),
            _alloc_for_decode_prealloc=allocate,
        )
        q.queue = lists.IndexedReqList(
            lists.ListKind.PD_PREALLOC, req_of=lambda dr: dr.req
        )
        self.api.install(
            NS(disagg_decode_prealloc_queue=q, short_turn_hints=("unused", 0)), self.k
        )
        rank.hints = None
        self.point()
        req = self.land(1024, 1)
        # The prompt is indexed only after the directory accepted its whole claim.
        (claim,) = [m for m in self.sent if m["t"] == P.CLAIM]
        ack = {"claim": True, "req": claim["req"], "cid": claim["cid"]}
        rank._m_ack(dict(ack, fa_end=16, tracked=P.pack([0, 16])))
        self.release(req)
        self.point()

    def land(self, n, room):
        req = Request(n, room)
        self.q._storage().acquire([req])
        self.rows[1, :n] = self.alloc.alloc_row(n, n - 512)[0]
        req.kv.commit_prealloc(n)
        req.kv.cursor = n - 512
        windowdecode.after_transferred(([req],), None)
        self.point()
        return req

    def point(self):
        self.k.incoming = self.k.decide()
        self.k.round()
        while self.rank._inq:
            self.rank._do(self.rank._inq.popleft())
        self.k.check(self.alloc.full_attn_allocator.free_pages)

    def release(self, req, aborted=False, retract=False):
        if not retract:
            req.finished_reason = FINISH_ABORT() if aborted else object()
        if req.owner_list:
            req.owner_list._leave([req])

        def native(req, tree):
            kv = req.kv
            self.alloc.free_kv_row(
                self.rows[1],
                kv.cache_protected_len,
                len(req.origin_input_ids),
                evicted=kv.cursor,
                dead_lo=kv.cache_protected_len,
            )
            kv.holds_kv = False

        windowdecode.around_release(native, req, None)

    def cancel(self, req):
        self.release(req, True)

    def admit(self, n, room=2, status=1):
        req = Request(n, room)
        receiver = NS(
            state=status, send_local=lambda: self.sent.append("LOCAL") is None
        )
        dr = NS(
            req=req,
            kv_receiver=receiver,
            awaiting_prefill_dp_rank=False,
            waiting_for_input=False,
            is_rebootstrap=False,
        )
        self.move([dr], self.q.queue)
        polls = self.api.poll(self.q)
        if not polls:
            assert self.sent[-1] == "LOCAL" and self.q.local_prompts[0] is req
        else:
            assert polls == [status]
        return self.api.active()

    def free_all(self):
        self.point()
        self.k.release_all()
        self.point()
        assert not self.k.windows and not self.k.endpoints and not self.k.parents
        assert not self.k.lend.lent_n and not self.k._parked_pages
        assert not self.alloc.full_to_swa_index_mapping.any()
        for pool in (self.alloc.full_attn_allocator, self.alloc.swa_attn_allocator):
            assert sorted(pool.free_pages) == list(range(1, 97))


@pytest.fixture
def rig(monkeypatch):
    return Rig(monkeypatch)


def test_no_keeper_vote_vetoes_admission(rig, monkeypatch):
    """An unavailable member must participate with the same width as its peers."""
    rig.vote = lambda values: [values[0], 0, *values[2:]]
    assert rig.admit(1536) is None
    (proposal,) = rig.polls
    assert proposal[1] > 0
    veto = [1] + [0] * (len(proposal) - 1)
    rig.vote = lambda values: values
    assert rig.api.poll(rig.q, eligible=False) == [1]
    assert rig.polls[-1] == veto
    monkeypatch.setattr(rig.api, "_admission", None)
    assert rig.api.poll(rig.q) == [1]
    assert rig.polls[-1] == veto
    rig.free_all()


def test_no_capacity_hint_before_engine_gates(rig):
    """A keeper round must work without a draft ring when initialization is skipped."""
    events = []
    ring = rig.q.draft_kv_ring
    rig.q.draft_kv_ring = None
    rig.rank.hints = lambda *event: events.append(event)
    rig.point()
    assert not events
    rig.q.draft_kv_ring = ring
    rig.api.enable_hints(NS(short_turn_hints=("unused", 0)))
    rig.rank.hints = lambda *event: events.append(event)
    rig.point()
    assert events == [("busy", False)]
    rig.free_all()


@pytest.mark.parametrize("new", [511, 512, 513, 2048, 2049])
def test_bounds_and_disconnect(rig, new):
    loan = rig.admit(1024 + new)
    assert len(rig.polls) == 1
    assert (loan is not None) == (512 <= new <= 2048)
    if loan:
        rig.api.rows_retired(loan, 1280)
        rig.q.local_prompts.abort(NS(matches=lambda rid: rid == "2"))
        assert loan.cancelled and rig.k.window_loans
        rig.api.abort(loan)
        rig.api.abort(loan)
        rig.api.prompt_done(loan, 10)
        rig.point()
        assert rig.sent[-1]["t"] == P.GEN_DONE and "cid" not in rig.sent[-1]
    rig.free_all()


def test_real_tokens_salt_and_generations(rig):
    req = Request(1536)
    e = rig.k.match(req)
    assert e is not None
    req.origin_input_ids[71] += 1
    assert fingerprint(req.origin_input_ids, req.cache_salt, 1024) == e.key
    assert rig.k.match(req) is None
    req.origin_input_ids[71] -= 1
    req.cache_salt = "other"
    assert rig.k.match(req) is None
    req.cache_salt = "tenant"
    rig.k.page_words.memory[e.pages[0]] += 1
    assert rig.k.match(req) is None
    rig.k.page_words.memory[e.pages[0]] -= 1
    rig.k.window_epochs.invalidate(e.window)
    assert rig.k.match(req) is None
    rig.free_all()


@pytest.mark.parametrize("when", ["before", "after", "vote", "capacity", "failure"])
def test_eviction_and_member_veto(rig, when):
    e = next(iter(rig.k.endpoints.values()))
    if when == "before":
        rig.k.drop(e.pages[:1])
    elif when == "vote":
        rig.vote = lambda values: [values[0], 0, *values[2:]]
    elif when == "capacity":
        rig.q._active_req_count = lambda: 96
    loan = rig.admit(2048, status=0 if when == "failure" else 2)
    if when == "after":
        rig.k.drop(e.pages)
        rig.k.drop_window(e.window)
        assert rig.k._parked_pages == len(e.pages)
        assert rig.k.window_loans and rig.k.match(Request(2048)) is None
        rig.api.rows_retired(loan, 1535)
        assert rig.k.window_loans
        rig.api.rows_retired(loan, 1536)
        assert not rig.k.window_loans and not rig.k.windows
        rig.api.rows_retired(loan, 2048)
        rig.api.prompt_done(loan, 42)
        rig.point()
        rig.release(loan.req)
    else:
        assert not loan and "LOCAL" not in rig.sent
        rig.vote = lambda values: values
        rig.api.poll(rig.q)
        assert "LOCAL" not in rig.sent
    rig.free_all()


def test_three_consecutive_turns_with_row_reuse(rig):
    previous = None
    for i in range(3):
        end = 1024 + 512 * (i + 1)
        loan = rig.admit(end + 7, 2 + i)
        assert loan.cached == end - 512
        np.testing.assert_array_equal(
            loan.fa_pages, rig.rows[1, : loan.cached : 64] // 64
        )
        if previous:
            rig.api.abort(previous)
            assert rig.api.active() is loan
        rig.api.rows_retired(loan, end + 7)
        rig.api.prompt_done(loan, 7)
        rig.api.prompt_done(loan, 8)
        assert loan.req.output_ids == [7] and loan.req.cached_tokens == end - 512
        rig.point()
        begin, claim = rig.sent[-2:]
        assert begin["t"] == P.LOCAL_BEGIN and begin["local"] == claim["local"]
        assert (
            claim["first"] == loan.cached // 64 and len(P.unpack(claim["slots"])) == 8
        )
        assert claim["win"]["q"] == end // 64
        ack = {
            "claim": True,
            "req": claim["req"],
            "cid": claim["cid"],
            "fa_end": end // 64,
            "tracked": P.pack([claim["first"], end // 64]),
        }
        rig.rank._m_ack(dict(ack, local=["old", i]))
        assert not rig.rank._claims[claim["cid"]].acked
        rig.rank._m_ack(dict(ack, local=claim["local"]))
        rig.rank._m_ack(dict(ack, local=claim["local"], tracked=P.pack([])))
        rig.release(loan.req)
        rig.point()
        assert (
            rig.sent[-1]["t"] == P.GEN_DONE and rig.sent[-1]["local"] == claim["local"]
        )
        previous = loan
    rig.free_all()


def test_controller_longest_active_unambiguous_hint(rig):
    packets = []

    def recv(flags):
        if packets:
            return msgpack.packb(packets.pop(0))
        raise zmq.Again

    hints = rig.api.RankHints(NS(recv=recv))
    ids = range(2048)
    shallow, deep = [fingerprint(ids, "", end) for end in (1024, 1536)]
    packets.extend([(0, "add", 0, shallow), (1, "add", 1, deep)])
    assert hints.choose(ids, None, [0, 1]) == 1
    assert hints.choose(ids, None, [0]) is None
    packets.extend([(1, "drop", 0, deep), (1, "busy", True, None)])
    assert hints.choose(ids, None, [0, 1]) is None
    packets.extend([(1, "busy", False, None), (0, "add", 2, deep)])
    assert hints.choose(ids, None, [0, 1]) is None
    packets.extend([(1, "drop", 1, deep), (0, "drop", 2, deep)])
    assert hints.choose(ids, None, [0, 1]) == 0


@pytest.mark.parametrize("when", ["slot", "room", "depth", "prebuilt"])
def test_unanimous_room_and_capacity(rig, when):
    if when == "prebuilt":
        rig.q._active_req_count = lambda: 95
        rig.q.scheduler.last_batch = NS(
            reqs=[1], forward_mode=NS(is_prebuilt=lambda: True)
        )
    else:

        def different(votes):
            index = {"slot": 2, "room": 7, "depth": 3}[when]
            votes[2 + index * 2] -= 1
            return votes

        rig.vote = different
    assert rig.admit(1536, room=(1 << 64) - 1) is None
    assert "LOCAL" not in rig.sent
    rig.free_all()


def test_claim_roundtrip_with_directory(rig, monkeypatch):
    # The service fixture supplies the other three members' registrations.
    import test_running_reads as service

    meta = service.meta
    epoch = rig.rank.window_epoch.report()
    monkeypatch.setattr(
        service,
        "meta",
        lambda ep, sp: meta(
            epoch["export_epoch"], sp if sp[0] else epoch["source_process"]
        ),
    )
    world = service.local_world()
    rig.rank.boot = world.svc.parts["d0"].boot

    def deliver():
        while rig.sent:
            msg = rig.sent.pop(0)
            if msg == "LOCAL":
                continue
            out = world.send("d0", P.decode(P.encode(msg)))
            for ack in world.to("d0", P.ACK, out):
                rig.rank._m_ack(P.decode(P.encode(ack)))

    attempt = {"req": "room-1", "read_attempt": ["p0", 1]}
    keys = P.chain_keys(np.arange(1024), 64, 16, b"salt:tenant")
    world.send("p0", dict(attempt, t=P.ADMIT, keys=keys, at_pick=0))
    world.send("p0", dict(attempt, t=P.PREFILL, k=16, fa_slots=P.pack([-1] * 16)))
    world.send("p0", dict(attempt, t=P.CTX_FREE, expect_gen=True))
    deliver()
    for i in range(3):
        end = 1536 + 512 * i
        loan = rig.admit(end, room=3)
        assert loan.cached == end - 512
        rig.api.rows_retired(loan, end)
        rig.api.prompt_done(loan, 11)
        rig.point()
        deliver()
        rig.release(loan.req)
        rig.point()
        deliver()
        assert world.svc.counters["local_published"] == i + 1
        assert not rig.rank._claims and not rig.rank.pending_local
        assert not world.svc.reqs and not world.core.reqs and not world.core.leases
        world.core.check()
    rig.free_all()


def test_ordinary_turn_over_an_older_copy_stays_an_endpoint(rig, monkeypatch):
    """The directory keeps the older copy of a shared prefix. The next turn still finds the whole prompt here."""
    import test_running_reads as service

    meta = service.meta
    epoch = rig.rank.window_epoch.report()
    monkeypatch.setattr(
        service,
        "meta",
        lambda ep, sp: meta(
            epoch["export_epoch"], sp if sp[0] else epoch["source_process"]
        ),
    )
    world = service.local_world()
    rig.rank.boot = world.svc.parts["d0"].boot

    def deliver():
        while rig.sent:
            msg = rig.sent.pop(0)
            out = world.send("d0", P.decode(P.encode(msg)))
            for ack in world.to("d0", P.ACK, out):
                rig.rank._m_ack(P.decode(P.encode(ack)))
        rig.point()

    def prefill(room, n):
        attempt = {"req": f"room-{room}", "read_attempt": ["p0", room]}
        keys = P.chain_keys(np.arange(n), 64, n // 64, b"salt:tenant")
        world.send("p0", dict(attempt, t=P.ADMIT, keys=keys, at_pick=0))
        world.send(
            "p0", dict(attempt, t=P.PREFILL, k=n // 64, fa_slots=P.pack([-1] * (n // 64)))
        )
        world.send("p0", dict(attempt, t=P.CTX_FREE, expect_gen=True))

    prefill(1, 1024)
    deliver()
    for room, n in ((5, 1536), (6, 2048)):
        prefill(room, n)
        req = rig.land(n, room)
        deliver()
        rig.release(req)
        rig.point()
        deliver()
        assert world.svc.counters["claim_untracked_dup_blocks"] == (n - 512) // 64 + (
            16 if n == 2048 else 0
        )
        e = rig.k.match(Request(n + 512, 9))
        assert e is not None and len(e.ids) == n
        assert len(e.pages) == n // 64 and rig.k.owns(e)
    rig.free_all()


@pytest.mark.parametrize("stage", ["before", "decided", "claimed"])
def test_retract_preserves_only_the_original_loan_source(rig, stage):
    loan = rig.admit(1536)
    rig.api.rows_retired(loan, 1536)
    rig.api.prompt_done(loan, 1)
    if stage == "claimed":
        rig.point()
    if stage == "decided":
        packet = rig.k.decide()
    rig.release(loan.req, retract=True)
    if stage == "decided":
        rig.k.incoming = packet
        rig.k.round()
    rig.point()
    (begin,) = [m for m in rig.sent if m != "LOCAL" and m["t"] == P.LOCAL_BEGIN]
    (done,) = [
        m for m in rig.sent if m != "LOCAL" and m.get("local") and m["t"] == P.GEN_DONE
    ]
    assert begin["local"] == done["local"]
    assert ("lost" in done) == (stage != "before")
    assert not rig.rank.pending_local
    assert rig.k.match(Request(2048)).number == loan.window
    rig.free_all()


def test_late_ack_is_not_an_ordinary_claim(rig):
    req = rig.land(1536, 3)
    (g,) = rig.rank._claims.values()
    rig.rank._m_ack(
        {
            "claim": True,
            "req": g.rid,
            "cid": g.cid,
            "local": ["prior", 1],
            "tracked": P.pack([]),
        }
    )
    assert not g.acked
    rig.release(req)
    rig.free_all()


def test_stale_generation_cannot_unbind_reused_row(rig):
    loan = rig.admit(1536)
    generations = rig.q.req_to_token_pool.req_generation
    generations[loan.slot] += 1
    with pytest.raises(RuntimeError, match="lost its request row"):
        rig.api.rows_retired(loan, 1536)
    assert rig.k.window_loans and loan.retired == 1024
    generations[loan.slot] -= 1
    rig.api.abort(loan)
    rig.free_all()


def test_no_local_with_expired_hold_or_missing_window(rig):
    e = rig.k.match(Request(1536))
    slot, _ = rig.k.holds[e.holds[0]].slot
    owner = rig.k.gens.slots[slot]
    owner.poisoned = True
    assert rig.k.match(Request(1536)) is None
    owner.poisoned = False
    rig.k.drop_window(e.window)
    assert rig.admit(1536) is None
    rig.free_all()
