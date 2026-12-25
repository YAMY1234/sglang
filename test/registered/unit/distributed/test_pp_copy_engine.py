import ctypes
import pickle
import sys
import unittest
import weakref
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed import pp_copy_engine as ce
from sglang.srt.distributed.pp_stage_reads import (
    StageField,
    StageReadModel,
    StageReadPlan,
    StageReads,
    _StageDriver,
)
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin as pp_mod
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stream:
    """A stream that queues its operations; `_run` executes them in stream order."""

    def __init__(self, name):
        self.name = name
        self.cuda_stream = id(self)
        self.ops = deque()

    def wait_event(self, event):
        self.ops.append(("wait_event", event))


class _Event:
    def __init__(self):
        self.recorded_on = None
        self.done = False

    def record(self, stream):
        self.recorded_on = stream
        stream.ops.append(("record", self))

    def query(self):
        return self.done


class _DeviceModule:
    Event = _Event

    @staticmethod
    @contextmanager
    def stream(stream):
        yield


class _Driver:
    """Queues the transport's driver calls on their stream, as the GPU front end would."""

    def copy(self, stream, dst, src, nbytes):
        stream.ops.append(("copy", dst, src, nbytes))

    def write(self, stream, address, value):
        stream.ops.append(("write", address, value))

    def wait(self, stream, address, value):
        stream.ops.append(("wait", address, value))

    def gather(self, stream, source, index, out):
        stream.ops.append(("gather", source, index, out))

    def scatter(self, stream, target, index, rows):
        stream.ops.append(("scatter", target, index, rows))

    def number_rows(self, stream, table, index):
        stream.ops.append(("number_rows", table, index))

    def map_rows(self, stream, table, slots, out):
        stream.ops.append(("map_rows", table, slots, out))


def _flag(address):
    return ctypes.c_int32.from_address(address)


def _run(streams):
    """Execute queued operations until none can advance; returns the blocked heads."""
    progress = True
    while progress:
        progress = False
        for stream in streams:
            while stream.ops:
                op = stream.ops[0]
                if (
                    op[0] == "wait"
                    and (_flag(op[1]).value - op[2]) % (1 << 32) >= 1 << 31
                ):
                    break
                if op[0] == "wait_event" and not op[1].done:
                    break
                if op[0] == "copy":
                    ctypes.memmove(op[1], op[2], op[3])
                elif op[0] == "write":
                    _flag(op[1]).value = op[2]
                elif op[0] == "record":
                    op[1].done = True
                elif op[0] == "gather":
                    torch.index_select(op[1], 0, op[2], out=op[3])
                elif op[0] == "scatter":
                    op[1][op[2]] = op[3]
                elif op[0] in ("number_rows", "map_rows"):
                    getattr(_StageDriver, op[0])(None, None, *op[1:])
                elif op[0] == "call":
                    op[1]()
                stream.ops.popleft()
                progress = True
    return [(s.name, s.ops[0]) for s in streams if s.ops]


def _ring(world_size, slot_bytes=4096, num_slots=2):
    staging = [
        torch.zeros(num_slots * slot_bytes, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    flags = [torch.zeros(2, dtype=torch.int32) for _ in range(world_size)]
    ranks = []
    for rank in range(world_size):
        ranks.append(
            ce.PPCopyEngineTransport(
                staging=staging[rank],
                flags=flags[rank],
                peer_staging_ptrs=[t.data_ptr() for t in staging],
                peer_flag_ptrs=[t.data_ptr() for t in flags],
                rank=rank,
                world_size=world_size,
                slot_bytes=slot_bytes,
                num_slots=num_slots,
                send_stream=_Stream(f"send{rank}"),
                recv_stream=_Stream(f"recv{rank}"),
                device_module=_DeviceModule,
                driver=_Driver(),
            )
        )
    return ranks


def _message(i):
    return [
        (
            "hidden_states",
            torch.arange(6 * (i + 1), dtype=torch.bfloat16).reshape(-1, 6) + i,
        ),
        ("next_token_ids", torch.full((i + 2,), 100 + i, dtype=torch.int64)),
    ]


class TestCopyEngineProtocol(CustomTestCase):
    def test_ring_delivers_messages_in_order_without_overwriting_unpulled_slots(self):
        """With two slots, a sender many messages ahead must wait until the receiver
        pulled a slot before restaging it; otherwise the receiver reads a later
        message's bytes for an earlier one."""
        sender, receiver = _ring(2)
        sent = []
        for i in range(5):
            tensors = _message(i)
            descriptor, _ = sender.send(tensors, ready_event=None)
            sent.append((descriptor, tensors))
        # The sender's stream runs ahead first, as far as its flags allow.
        blocked = _run([sender.send_stream])
        self.assertEqual(
            [op[0] for _, op in blocked],
            ["wait"],
            "message 3 must wait for a free slot",
        )
        for descriptor, tensors in sent:
            out, pulled = receiver.recv(descriptor, device="cpu")
            _run([receiver._recv_stream, sender.send_stream])
            self.assertTrue(pulled.done)
            for key, tensor in tensors:
                torch.testing.assert_close(out[key], tensor, rtol=0, atol=0)
        self.assertEqual(_run([sender.send_stream, receiver._recv_stream]), [])

    def test_messages_must_be_received_in_send_order(self):
        sender, receiver = _ring(2)
        first, _ = sender.send(_message(0), ready_event=None)
        second, _ = sender.send(_message(1), ready_event=None)
        with self.assertRaises(RuntimeError):
            receiver.recv(second, device="cpu")
        receiver.recv(first, device="cpu")

    def test_publish_follows_the_copies_and_the_receive_never_waits_for_a_forward(self):
        """The full flag is written on the staging stream after every copy, so stream
        order puts it behind the data; the pull waits only on its own flag, never on
        an event (a forward), so it can be posted early."""
        sender, receiver = _ring(2)
        forward_done = _Event()
        descriptor, staged = sender.send(_message(0), ready_event=forward_done)
        kinds = [op[0] for op in sender.send_stream.ops]
        self.assertEqual(kinds, ["wait_event", "copy", "copy", "write", "record"])
        self.assertIs(staged.recorded_on, sender.send_stream)
        receiver.recv(descriptor, device="cpu")
        kinds = [op[0] for op in receiver._recv_stream.ops]
        self.assertEqual(kinds, ["wait", "copy", "copy", "write", "record"])

    def test_driver_writes_flags_a_peer_node_can_receive_and_waits_geq(self):
        """Bug regression: cuStreamWriteValue32 rejects memory mapped from another
        node (CUDA_ERROR_INVALID_VALUE), so a pipeline over two nodes died on its
        first message; a one-word memset on the same stream reaches both."""
        calls = []
        fake = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=0),
            CUstream=lambda s: s,
            CUdeviceptr=lambda p: p,
            CUstreamWaitValue_flags=SimpleNamespace(CU_STREAM_WAIT_VALUE_GEQ=0x0),
            cuMemsetD32Async=lambda *a: calls.append(("write", a)) or (0,),
            cuStreamWaitValue32=lambda *a: calls.append(("wait", a)) or (0,),
        )
        bindings = SimpleNamespace(driver=fake)
        modules = {
            "cuda": SimpleNamespace(bindings=bindings),
            "cuda.bindings": bindings,
            "cuda.bindings.driver": fake,
        }
        with mock.patch.dict(sys.modules, modules):
            driver = ce._Driver()
        stream = SimpleNamespace(cuda_stream=7)
        driver.write(stream, 0x1000, 3)
        driver.wait(stream, 0x1004, 2)
        self.assertEqual(calls[0], ("write", (0x1000, 3, 1, 7)))
        self.assertEqual(calls[1], ("wait", (7, 0x1004, 2, 0x0)))

    def test_layout_refuses_messages_larger_than_a_slot(self):
        small = [("a", torch.zeros(10, dtype=torch.float32))]
        self.assertIsNotNone(ce.plan_layout(small, 40))
        self.assertIsNone(ce.plan_layout(small + small, 40 + 255))
        layout = ce.plan_layout(small + small, 1024)
        self.assertEqual([e.offset % 256 for e in layout], [0, 0])

    def test_descriptor_round_trips_through_pickle(self):
        # The PP group's CPU channel pickles the descriptor.
        tensors = [
            ("hidden_states", torch.zeros(3, 4, dtype=torch.bfloat16)),
            ("next_token_ids", torch.zeros(3, dtype=torch.int64)),
        ]
        descriptor = ce.CopyEngineDescriptor(
            seq=5, slot=1, entries=ce.plan_layout(tensors, 1024)
        )
        restored = pickle.loads(pickle.dumps(descriptor))
        self.assertEqual(restored, descriptor)
        self.assertEqual(
            [entry.dtype for entry in restored.entries], [torch.bfloat16, torch.int64]
        )


class _StageRank:
    """One rank of a three-stage pipeline: rank 0 publishes a tensor and rows of
    its pool, rank 1 reads the tensor and rank 2 reads both."""

    PLAN = StageReadPlan(
        published=(
            (
                StageField("topk", (2,), torch.int32),
                StageField("kv", (3,), torch.int64),
            ),
            (),
            (),
        ),
        wanted=({}, {0: ("topk",)}, {0: ("topk", "kv")}),
        max_rows=2,
    )

    def __init__(self, rank, staging, flags):
        self.forward, *copy_streams = (
            _Stream(f"{name}{rank}") for name in ("forward", "write", "read", "store")
        )
        self.streams = [self.forward, *copy_streams]
        self.pool = torch.zeros(16, 3, dtype=torch.int64)
        self.reads = StageReads(
            plan=self.PLAN,
            rank=rank,
            staging=staging[rank],
            peer_staging_ptrs=[t.data_ptr() for t in staging],
            flags=flags[rank],
            peer_flag_ptrs=[t.data_ptr() for t in flags],
            write_stream=copy_streams[0],
            read_stream=copy_streams[1],
            store_stream=copy_streams[2],
            device_module=SimpleNamespace(
                Event=_Event,
                stream=_DeviceModule.stream,
                current_stream=lambda: self.forward,
            ),
            driver=_Driver(),
        )

    @classmethod
    def pipeline(cls):
        plan = cls.PLAN
        staging = [
            torch.zeros(plan.depth * plan.slot_bytes, dtype=torch.uint8)
            for _ in range(3)
        ]
        flags = [torch.zeros(6, dtype=torch.int32) for _ in range(3)]
        return [cls(rank, staging, flags) for rank in range(3)]

    def publish(self, batch):
        loc = torch.tensor([2 * batch, 2 * batch + 1])
        self.reads.begin_batch()
        self.reads.publish("topk", _topk(batch))
        self.reads.publish("kv", self.pool, index=loc)

    def read(self, batch):
        loc = torch.tensor([2 * batch, 2 * batch + 1])
        return self.reads.read(
            rows=2, device=torch.device("cpu"), stores={"kv": (self.pool, loc)}
        )


_TOPK = [torch.full((2, 2), 100 + batch, dtype=torch.int32) for batch in range(8)]


def _topk(batch):
    return _TOPK[batch]


class _RowsRank(_StageRank):
    """Rank 0 publishes a Top-K of pool slots; rank 1 reads it as it is (its
    chain) and rank 2 as rows of the prefix it fetches whole."""

    PLAN = StageReadPlan(
        published=(
            (
                StageField("topk", (3,), torch.int32),
                StageField("topk_rows", (3,), torch.int32),
            ),
            (),
            (),
        ),
        wanted=({}, {0: ("topk",)}, {0: ("topk_rows",)}),
        max_rows=2,
    )


class _PrefixRank:
    """One rank of a three-stage pipeline: rank 2 reads rank 0's Top-K through
    the slots and four of its KV layers whole, through a ring of three buffers."""

    KV = tuple(StageField(f"kv_{layer}", (3,), torch.int64) for layer in range(4))
    PLAN = StageReadPlan(
        published=((StageField("topk", (2,), torch.int32),), (), ()),
        wanted=({}, {}, {0: ("topk",)}),
        max_rows=2,
        prefix_wanted=({}, {}, {0: KV}),
        max_prefix_rows=6,
    )

    def __init__(self, rank, staging, prefix_staging, flags):
        self.forward, self.write, *copy_streams, self.pair = (
            _Stream(f"{name}{rank}")
            for name in ("forward", "write", "read", "store", "pair")
        )
        self.streams = [self.forward, self.write, *copy_streams, self.pair]
        self.pool = torch.zeros(len(self.KV), 16, 3, dtype=torch.int64)
        plan = self.PLAN
        wanted = plan.prefix_wanted[rank]
        self.reads = StageReads(
            plan=plan,
            rank=rank,
            staging=staging[rank],
            peer_staging_ptrs=[t.data_ptr() for t in staging],
            flags=flags[rank],
            peer_flag_ptrs=[t.data_ptr() for t in flags],
            write_stream=self.write,
            read_stream=copy_streams[0],
            store_stream=copy_streams[1],
            device_module=SimpleNamespace(
                Event=_Event,
                stream=_DeviceModule.stream,
                current_stream=lambda: self.forward,
            ),
            driver=_Driver(),
            prefix_staging=prefix_staging[rank],
            peer_prefix_staging_ptrs=[t.data_ptr() for t in prefix_staging],
            prefix_rings=torch.zeros(
                len(wanted) * plan.prefix_ring_bytes, dtype=torch.uint8
            ),
            prefix_streams={
                peer: self.pair for peer in (*plan.prefix_readers(rank), *wanted)
            },
        )

    @classmethod
    def pipeline(cls):
        plan = cls.PLAN
        staging = [
            torch.zeros(plan.depth * plan.slot_bytes, dtype=torch.uint8)
            for _ in range(3)
        ]
        prefix_staging = [
            torch.zeros(plan.prefix_staging_bytes, dtype=torch.uint8) for _ in range(3)
        ]
        flags = [torch.zeros(12, dtype=torch.int32) for _ in range(3)]
        return [cls(rank, staging, prefix_staging, flags) for rank in range(3)]

    def publish(self, batch, token_ids, *, sent=True):
        """A source's forward: the Top-K, then each KV layer over every row the
        batch's requests hold."""
        self.reads.begin_batch()
        self.reads.publish("topk", _topk(batch))
        for layer, field in enumerate(self.KV):
            self.reads.publish(field.name, self.pool[layer], index=token_ids)
        if sent:
            self.reads.start_prefix_gathers()

    def run_forward(self, rows):
        """A reader's forward: each layer is waited for at its use, copied out
        when the forward stream gets there, and frees its buffer after."""
        seen, landed = {}, dict(self.reads.read_prefix(rows=rows))
        for field in self.KV:
            buffer, arrived = landed.pop(field.name)
            self.forward.wait_event(arrived)
            self.forward.ops.append(
                ("call", lambda b=buffer, n=field.name: seen.update({n: b[:rows] + 0}))
            )
            landed.update(self.reads.release_prefix(field.name))
        return seen


class TestStageReads(CustomTestCase):
    def test_a_source_ahead_waits_for_its_slowest_reader(self):
        """A source laps its staging slots; restaging one before every reader has
        copied it hands a later batch's Top-K or KV to an earlier batch."""
        source, near, far = ranks = _StageRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        source.pool.copy_(torch.arange(48).reshape(16, 3))
        batches = range(_StageRank.PLAN.depth + 3)
        for batch in batches:
            source.publish(batch)
        landed = {near: [near.read(batch) for batch in batches]}
        self.assertIn("write0", dict(_run(streams)), "the far reader copied nothing")
        landed[far] = [far.read(batch) for batch in batches]
        self.assertEqual(_run(streams), [])
        for reads in landed.values():
            for batch in batches:
                torch.testing.assert_close(reads[batch]["topk"][0], _topk(batch))
        rows = 2 * len(batches)
        torch.testing.assert_close(far.pool[:rows], source.pool[:rows])

    def test_rows_in_use_by_an_earlier_forward_are_left_alone(self):
        """A pool may hand a finished request's rows to the next batch while an
        earlier forward still reads them, or their copy has not left the pool."""
        source, _, far = ranks = _StageRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        running, held = _Event(), _Event()
        far.forward.wait_event(running)
        source.streams[1].wait_event(held)
        source.pool[:2] = 7
        source.publish(0)
        source.reads.begin_batch()
        overwritten = _Event()
        overwritten.record(source.forward)
        far.read(0)
        _run(streams)
        self.assertFalse(overwritten.done, "the rows are not staged yet")
        held.done = True
        _run(streams)
        self.assertTrue(overwritten.done)
        self.assertEqual(int(far.pool.sum()), 0, "the earlier forward still runs")
        running.done = True
        self.assertEqual(_run(streams), [])
        self.assertEqual(far.pool[:2].unique().tolist(), [7])

    def test_a_prefix_buffer_is_refilled_only_after_its_layer_was_read(self):
        """Four KV layers a batch pass through rings of three buffers. A source
        that regathers a buffer the reader has not copied out, or a reader that
        copies into one its forward has not read, hands an earlier layer's
        attention a later layer's rows."""
        source, _, reader = ranks = _PrefixRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        source.pool.copy_(torch.arange(source.pool.numel()).view_as(source.pool))
        ids = torch.tensor([3, 1, 4, 0, 5])
        source.publish(0, ids)
        self.assertEqual(
            [(name, op[0]) for name, op in _run(streams)],
            [("pair0", "wait")],
            "the fourth layer waits until the reader copied the first out",
        )
        reading = _Event()
        reader.forward.wait_event(reading)
        seen = reader.run_forward(rows=len(ids))
        self.assertEqual(
            sorted((name, op[0]) for name, op in _run(streams)),
            [("forward2", "wait_event"), ("pair2", "wait_event")],
            "the fourth layer waits until the forward read the first",
        )
        self.assertEqual(seen, {})
        reading.done = True
        self.assertEqual(_run(streams), [])
        for layer, field in enumerate(_PrefixRank.KV):
            torch.testing.assert_close(seen[field.name], source.pool[layer][ids])

    def test_a_reader_gets_every_row_its_batch_holds_from_the_source_pool(self):
        """A later cycle attends the whole prefix: the rows earlier chunks cached
        as well as the new ones, in the batch's request order, as the stage that
        produced them holds them; the reader's own copy is never filled."""
        source, _, reader = ranks = _PrefixRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        source.pool.copy_(
            torch.randint(
                1 << 40, source.pool.shape, generator=torch.Generator().manual_seed(0)
            )
        )
        batches = [
            torch.tensor([7, 2]),
            # The request's next chunk, over the two rows cached above.
            torch.tensor([7, 2, 9, 4]),
            # Two requests sharing that prefix.
            torch.tensor([7, 2, 9, 7, 2, 11]),
        ]
        for batch, ids in enumerate(batches):
            source.publish(batch, ids)
        seen = [reader.run_forward(rows=len(ids)) for ids in batches]
        self.assertEqual(_run(streams), [])
        for ids, landed in zip(batches, seen):
            for layer, field in enumerate(_PrefixRank.KV):
                torch.testing.assert_close(
                    landed[field.name], source.pool[layer][ids], rtol=0, atol=0
                )
        self.assertEqual(int(reader.pool.abs().sum()), 0)
        with self.assertRaisesRegex(ValueError, "exceeds the 6 rows"):
            reader.reads.read_prefix(rows=7)

    def test_a_reader_of_whole_prefixes_gets_the_top_k_as_their_rows(self):
        """The slowest stage attends the fetched prefix with the Top-K as it
        lands. The source numbers the batch's rows once per batch and maps each
        pool slot to the row holding it on its write stream, never its forward
        stream; an empty slot stays negative and the chain keeps pool slots."""
        source, near, far = ranks = _RowsRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        batches = [
            (torch.tensor([5, 2, 7]), [[7, 5, -1], [2, 7, 5]]),
            # The request's next chunk over its cached rows, and a second
            # request sharing them.
            (torch.tensor([5, 2, 7, 0, 5, 2, 9]), [[0, 7, -1], [9, 2, 5]]),
        ]
        for ids, topk in batches:
            topk = torch.tensor(topk, dtype=torch.int32)
            source.reads.begin_batch()
            source.reads.publish("topk", topk)
            source.reads.publish_rows("topk_rows", topk, token_ids=ids, num_slots=16)
        forward_ops = {op[0] for op in source.forward.ops}
        self.assertFalse(forward_ops & {"number_rows", "map_rows"})
        write_ops = [op[0] for op in source.streams[1].ops]
        self.assertEqual(write_ops.count("number_rows"), len(batches))
        self.assertEqual(write_ops.count("map_rows"), len(batches))
        cpu = torch.device("cpu")
        landed = {
            rank: [rank.reads.read(rows=2, device=cpu, stores={}) for _ in batches]
            for rank in (near, far)
        }
        self.assertEqual(_run(streams), [])
        for batch, (ids, topk) in enumerate(batches):
            topk = torch.tensor(topk, dtype=torch.int32)
            torch.testing.assert_close(landed[near][batch]["topk"][0], topk)
            rows = landed[far][batch]["topk_rows"][0]
            self.assertTrue(torch.equal(rows < 0, topk < 0))
            # The row holds the same pool slot, so the same KV bytes.
            held = ids[rows.clamp(min=0).long()].to(torch.int32)
            self.assertTrue(torch.equal(torch.where(topk < 0, topk, held), topk))

    def test_prefix_fields_take_no_staging_slot(self):
        """Every rank's shared slots are sized for depth batches of each field;
        whole prefixes there would cost more than the copy they replace."""
        source, _, _ = _PrefixRank.pipeline()
        source.publish(0, torch.arange(6))
        self.assertEqual(
            [op[0] for op in source.write.ops],
            ["wait_event", "copy", "write", "record"],
            "the shared slots carry the Top-K only",
        )
        self.assertEqual([op[0] for op in source.pair.ops].count("gather"), 4)

    def test_a_prefix_gather_starts_only_after_the_batch_was_sent_on(self):
        """The fourth gather waits on the device for a buffer the reader frees in
        this batch's forward. Launched before the batch's message was sent, that
        wait hung the server: the source's first 16K kernel load drains the
        device, and the reader had nothing to run."""
        source, _, _ = _PrefixRank.pipeline()
        source.publish(0, torch.arange(6), sent=False)
        self.assertEqual(source.pair.ops, [])
        source.reads.start_prefix_gathers()
        self.assertEqual([op[0] for op in source.pair.ops].count("gather"), 4)

    def test_a_rank_that_serves_no_reader_keeps_its_prefix_staging(self):
        """A rank's own symmetric allocation holds its mappings of the peers'
        rings: a pure reader that dropped it crashed in its first prefix copy."""
        plan = _PrefixRank.PLAN
        staging, prefix_staging = (
            [torch.zeros(nbytes, dtype=torch.uint8) for _ in range(3)]
            for nbytes in (plan.depth * plan.slot_bytes, plan.prefix_staging_bytes)
        )
        flags = [torch.zeros(12, dtype=torch.int32) for _ in range(3)]
        own = weakref.ref(prefix_staging[2])
        reader = _PrefixRank(2, staging, prefix_staging, flags)
        self.assertEqual(plan.prefix_readers(2), ())
        del prefix_staging
        self.assertIsNotNone(own(), reader)

    def test_freeing_a_slot_a_reader_has_not_fetched_is_caught_in_debug(self):
        """Nothing holds a source's pages for its readers yet: a page freed and
        reused before the reader copied it hands that stage another request's
        KV, silently."""
        source, _, reader = ranks = _PrefixRank.pipeline()
        streams = [stream for rank in ranks for stream in rank.streams]
        source.reads.track_unfetched()
        source.publish(0, torch.tensor([3, 1]))
        source.reads.check_freed(torch.tensor([8]))
        with self.assertRaisesRegex(RuntimeError, r"\[1\] were freed"):
            source.reads.check_freed(torch.tensor([1, 8]))
        reader.run_forward(rows=2)
        self.assertEqual(_run(streams), [])
        source.reads.check_freed(torch.tensor([1, 8]))


class _Transport:
    def __init__(self, staged=True):
        self.staged = staged
        self.sent, self.pulled = [], []
        self.send_stream = SimpleNamespace(name="ce-send")

    def send(self, tensors, ready_event):
        self.sent.append([k for k, _ in tensors])
        if not self.staged:
            return None
        return ce.CopyEngineDescriptor(
            seq=len(self.sent), slot=0, entries=()
        ), f"staged{len(self.sent)}"

    def recv(self, descriptor, device):
        self.pulled.append(descriptor.seq)
        return {"hidden_states": torch.zeros(1)}, f"pulled{descriptor.seq}"


def _scheduler(transport, inbound=()):
    sent = []
    inbound = deque(inbound)
    scheduler = SchedulerPPMixin()
    scheduler.__dict__.update(
        pp_copy_engine=transport,
        pp_comm_stream=None,
        pp_comm_stream_ctx=nullcontext(),
        pp_send_done_event=None,
        send_proxy_work=[],
        launch_event="forward-done",
        attn_tp_group=None,
        _pp_tensor_dict_inbox=defaultdict(deque),
        pp_group=SimpleNamespace(
            send_tensor_dict=lambda tensor_dict, all_gather_group, async_send: (
                sent.append(dict(tensor_dict)) or []
            ),
            recv_tensor_dict=lambda all_gather_group: inbound.popleft(),
        ),
        device_module=SimpleNamespace(
            Event=_Event, current_stream=lambda: _Stream("cur")
        ),
        device="cpu",
    )
    return scheduler, sent


class TestCopyEngineScheduling(CustomTestCase):
    def test_graph_outputs_wait_only_for_the_local_staging_copy(self):
        """A replayed graph overwrites its output buffers; the next forward must wait
        until they are staged, and only that, not until the next stage pulled them."""
        transport = _Transport()
        scheduler, sent = _scheduler(transport)
        # Device tensors (meta: no data is touched); CPU tensors stay in the metadata.
        proxy = {
            "hidden_states": torch.ones(2, device="meta"),
            "residual": torch.ones(2, device="meta"),
        }
        result = SimpleNamespace(
            pp_hidden_states_proxy_tensors=SimpleNamespace(tensors=proxy),
            can_run_cuda_graph=True,
        )
        scheduler._pp_send_proxy_to_next_stage(result)
        scheduler._pp_commit_proxy_send_work()
        self.assertEqual(scheduler.pp_send_done_event, "staged1")
        self.assertEqual(transport.sent, [["hidden_states", "residual"]])
        # Only the descriptor and plain values go on the CPU channel.
        self.assertFalse(any(isinstance(v, torch.Tensor) for v in sent[0].values()))
        self.assertIn(pp_mod._COPY_ENGINE_KEY, sent[0])

    def test_message_larger_than_a_slot_goes_over_nccl_with_its_tensors(self):
        """A proxy that falls back to NCCL leaves no staging event behind, or the
        next forward would be fenced on it instead of on the NCCL send."""
        transport = _Transport(staged=False)
        scheduler, sent = _scheduler(transport)
        scheduler._pp_copy_engine_proxy_staged = "staged-earlier"
        scheduler._pp_send_dict_to_next_stage(
            {"hidden_states": torch.ones(2, device="meta")}, msg_type="proxy"
        )
        self.assertEqual(transport.sent, [["hidden_states"]])
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, sent[0])
        self.assertIsInstance(sent[0]["hidden_states"], torch.Tensor)
        self.assertIsNone(scheduler._pp_copy_engine_proxy_staged)

    def test_message_of_the_other_kind_is_pulled_when_received_and_stashed(self):
        """Pulls must follow send order even when a message waits in the inbox for
        its consumer; the stashed entry carries its own pull event."""
        transport = _Transport()
        output = {
            "__msg_type__": "output",
            pp_mod._COPY_ENGINE_KEY: ce.CopyEngineDescriptor(1, 1, ()),
        }
        proxy = {
            "__msg_type__": "proxy",
            pp_mod._COPY_ENGINE_KEY: ce.CopyEngineDescriptor(2, 0, ()),
        }
        scheduler, _ = _scheduler(transport, inbound=[output, proxy])
        got, event = scheduler._pp_recv_typed_dict("proxy")
        self.assertEqual(transport.pulled, [1, 2])
        self.assertEqual(event, "pulled2")
        stashed, stashed_event = scheduler._pp_tensor_dict_inbox["output"][0]
        self.assertEqual(stashed_event, "pulled1")
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, got)
        self.assertIn("hidden_states", stashed)

    def test_only_the_copy_engine_backend_sets_up_the_transport(self):
        """'auto' selects NCCL for now, so only an explicit 'copy_engine' allocates
        the staging slots."""
        for backend, selected in (
            ("auto", False),
            ("nccl", False),
            ("copy_engine", True),
        ):
            with self.subTest(backend=backend):
                scheduler = SchedulerPPMixin()
                scheduler.__dict__.update(
                    device="cuda",
                    device_module=None,
                    pp_group=SimpleNamespace(
                        device_group=None, rank_in_group=0, world_size=2
                    ),
                    schedule_stream=None,
                    forward_stream=None,
                    copy_stream=None,
                    pp_comm_stream=None,
                )
                parallel = SimpleNamespace(
                    pp_transport_backend=backend,
                    attn_tp_size=1,
                    pp_copy_engine_slot_mb=1,
                )
                create = mock.Mock(return_value=_Transport())
                with (
                    mock.patch.object(pp_mod, "get_parallel", return_value=parallel),
                    mock.patch.object(pp_mod, "is_cuda", return_value=True),
                    mock.patch.object(
                        pp_mod, "create_pp_copy_engine_transport", create
                    ),
                ):
                    scheduler._pp_init_copy_engine()
                self.assertEqual(create.called, selected)
                self.assertEqual(scheduler.pp_copy_engine is not None, selected)

    @staticmethod
    def _init_stage_reads(plans):
        """`_pp_init_stage_reads` of rank 0 of three, for a model whose plan is
        ``plans[(kv_row_bytes, max_rows, max_prefix_rows)]``."""

        class _Model(StageReadModel):
            start_layer, reads = 0, None

            def stage_read_plan(self, *, kv_row_bytes, max_rows, max_prefix_rows):
                return plans.get((kv_row_bytes, max_rows, max_prefix_rows))

            def attach_stage_reads(self, reads):
                self.reads = reads

        layer = SimpleNamespace(key=lambda: torch.zeros(3, 1, 4))
        runner = SimpleNamespace(
            model=_Model(),
            token_to_kv_pool=SimpleNamespace(
                layer_router=SimpleNamespace(layer=lambda layer_id: layer)
            ),
        )
        transport, _ = _ring(2)
        scheduler = SchedulerPPMixin()
        scheduler.__dict__.update(
            tp_worker=SimpleNamespace(model_runner=runner),
            device="cuda",
            device_module=None,
            max_running_requests=8,
            model_config=SimpleNamespace(context_len=1000),
            prefill_max_batch_rows=None,
            pp_loop_size=4,
            token_to_kv_pool_allocator="allocator",
            tree_cache="tree",
            invariant_checker=SimpleNamespace(get_leased_tokens=lambda: 0),
            pp_group=SimpleNamespace(device_group=None, rank_in_group=0),
            schedule_stream=_Stream("schedule"),
            forward_stream=_Stream("forward"),
            copy_stream=_Stream("copy"),
            pp_comm_stream=None,
            pp_copy_engine=transport,
        )
        create = mock.Mock(return_value="reads")
        with (
            mock.patch.object(
                pp_mod, "get_parallel", return_value=SimpleNamespace(pp_size=3)
            ),
            mock.patch.object(
                pp_mod,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=64, page_size=16),
            ),
            mock.patch.object(pp_mod, "create_stage_reads", create),
            mock.patch.object(pp_mod, "install_page_lease") as install,
        ):
            scheduler._pp_init_stage_reads()
        if scheduler.pp_page_lease is not None:
            install.assert_called_once_with(
                scheduler.pp_page_lease, allocator="allocator", tree_cache="tree"
            )
        return scheduler, runner.model, create

    def test_stage_reads_share_no_stream_with_the_loop(self):
        """A flag wait on a stream the forward or the transport also uses stalls
        it until another stage gets that far."""
        scheduler, model, create = self._init_stage_reads(
            {(16, 64, None): _StageRank.PLAN}
        )
        self.assertEqual(model.reads, "reads")
        self.assertIsNone(scheduler.prefill_max_batch_rows)
        self.assertIsNone(scheduler.pp_page_lease)
        self.assertEqual(
            {stream.name for stream in create.call_args.kwargs["avoid_streams"]},
            {"schedule", "forward", "copy", "send0", "recv0"},
        )

    def test_prefix_reads_bound_their_buffers_and_the_prefill_batch_alike(self):
        """A prefill batch's requests may hold more tokens together than the
        context length. One bound sizes the read buffers, rounded to a page, and
        the prefill admission of every rank, which shares the plan; it may not
        be below the context length, so a request always fits alone."""
        for rows, buffer_rows, bound in ((None, 1072, 1064), (1500, 1504, 1500)):
            with (
                envs.SGLANG_ENABLE_PP_LOOP_PREFIX_READS.override(True),
                envs.SGLANG_PP_LOOP_PREFIX_READS_MAX_ROWS.override(rows),
            ):
                scheduler, model, _ = self._init_stage_reads(
                    {(16, 64, buffer_rows): _PrefixRank.PLAN}
                )
            self.assertEqual(model.reads, "reads")
            self.assertEqual(scheduler.prefill_max_batch_rows, bound)
            # Frees wait as many launches as a stage runs ahead of its results.
            self.assertEqual(scheduler.pp_page_lease.batches, 4)
        with (
            envs.SGLANG_ENABLE_PP_LOOP_PREFIX_READS.override(True),
            envs.SGLANG_PP_LOOP_PREFIX_READS_MAX_ROWS.override(999),
            self.assertRaisesRegex(ValueError, "below the context length"),
        ):
            self._init_stage_reads({})


if __name__ == "__main__":
    unittest.main()
