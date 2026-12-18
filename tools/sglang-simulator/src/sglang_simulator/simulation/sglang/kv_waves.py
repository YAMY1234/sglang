"""Turn Prefill EXTEND chunks into KV transfer waves and schedule them.

Every chunk that finishes after the Decode bootstrap becomes one page-aligned
wave, as ``send_kv_chunk`` sends it. Each prefill instance hands waves to its
transfer workers as SGLang's Mooncake backend does, and waves in flight share the
bandwidth of the nodes they send from and to.
"""

from __future__ import annotations

import heapq
import itertools
import math
import zlib
from collections import Counter, deque
from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, NamedTuple, Optional, Sequence

from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator

# SGLang's default SGLANG_DISAGGREGATION_QUEUE_SIZE.
DEFAULT_DISAGGREGATION_QUEUE_SIZE = 4


@dataclass(frozen=True)
class WaveOptions:
    # kv_transfer_config.chunked_prefill=False forces one wave per request; it
    # cannot enable chunking that serving disabled.
    enabled: bool
    page_size: int
    bytes_per_token: float
    bootstrap_alpha_s: float = 0.0


def resolve_wave_options(
    kv_transfer_config: dict,
    *,
    chunked_prefill_size: Optional[int],
    page_size: int,
    bytes_per_token: float,
) -> WaveOptions:
    serving_chunks = chunked_prefill_size is not None and chunked_prefill_size > 0
    bootstrap_alpha_s = float(kv_transfer_config.get("bootstrap_alpha_s", 0.0))
    if not math.isfinite(bootstrap_alpha_s) or bootstrap_alpha_s < 0:
        raise ValueError("bootstrap_alpha_s must be finite and non-negative")
    return WaveOptions(
        enabled=serving_chunks
        and bool(kv_transfer_config.get("chunked_prefill", True)),
        page_size=max(int(page_size), 1),
        bytes_per_token=float(bytes_per_token),
        bootstrap_alpha_s=bootstrap_alpha_s,
    )


@dataclass(frozen=True)
class PrefillChunk:
    """A finished EXTEND, or a device-cached prefix sent ahead of a forward.

    The KV of prompt positions ``[0, extend_end)`` exists at ``t``; the last
    chunk of a request finishes its prefill.
    """

    t: float
    extend_end: int


@dataclass(frozen=True)
class Wave:
    req_id: str
    wave_index: int
    emit: float
    tokens: int
    nbytes: int


@dataclass(frozen=True)
class RequestWaves:
    req_id: str
    waves: Sequence[Wave]
    prefill_end: float
    # The nodes the KV leaves and enters; queues through one node share it.
    src: Hashable = None
    dst: Hashable = None


@dataclass(frozen=True)
class ScheduledTransfer:
    req_id: str
    first_start: float
    last_done: float
    service_s: float
    excursion_s: float
    visible_s: float
    wave_tokens: list[int]

    @property
    def send_s(self) -> float:
        return self.service_s + self.excursion_s

    def as_stats(self) -> dict:
        return {
            "kv_xfer_visible_s": self.visible_s,
            "kv_xfer_n_waves": len(self.wave_tokens),
            "kv_xfer_service_s": self.service_s,
            "kv_xfer_excursion_s": self.excursion_s,
            "kv_xfer_send_s": self.send_s,
            "kv_xfer_wave_tokens": list(self.wave_tokens),
        }


def waves_from_chunks(
    chunks: Sequence[PrefillChunk],
    *,
    req_id: str,
    created_time: float,
    input_length: int,
    options: WaveOptions,
) -> list[Wave]:
    """The waves ``send_kv_chunk`` emits for one request's prompt."""
    if not chunks or input_length <= 0:
        return []
    page_size = options.page_size

    def wave(index: int, emit: float, start: int, end: int) -> Wave:
        # A wave moves whole pages, so a partial last page costs a full one.
        pages = -(-(end - start) // page_size)
        nbytes = round(pages * page_size * options.bytes_per_token)
        return Wave(req_id, index, emit, end - start, nbytes)

    # Chunks done before the Decode bootstrap are merged into the next send; a
    # prefill that finishes first sends everything once the bootstrap is done.
    bootstrap_done = created_time + options.bootstrap_alpha_s
    last_emit = max(chunks[-1].t, bootstrap_done)
    if not options.enabled:
        return [wave(0, last_emit, 0, input_length)]

    waves: list[Wave] = []
    sent = 0
    for chunk in chunks[:-1]:
        if chunk.t < bootstrap_done:
            continue
        filled = min(chunk.extend_end, input_length)
        end = filled - filled % page_size
        if end > sent:
            waves.append(wave(len(waves), chunk.t, sent, end))
            sent = end
    waves.append(wave(len(waves), last_emit, sent, input_length))
    return waves


class _Send(NamedTuple):
    """Wave ``index`` of request ``room``, as one chunk a transfer worker sends."""

    room: str
    index: int


class _RoomSends:
    __slots__ = ("target", "chunks", "busy")

    def __init__(self, target: Hashable) -> None:
        self.target = target
        self.chunks: deque[tuple[int, _Send]] = deque()
        self.busy = False


class _TransferScheduler:
    """TransferScheduler of sglang.srt.disaggregation.common.utils, single-threaded:
    get() returns None instead of blocking, and nothing is requeued. SGLang's
    test_mooncake_transfer_batching.py checks that both start the same transfers."""

    def __init__(self, *, max_inflight_per_target: int, target_of) -> None:
        self._max_inflight = max_inflight_per_target
        self._target_of = target_of
        self._put_order = itertools.count()
        self._rooms: dict[str, _RoomSends] = {}
        # Per target, a heap of (put order of the head chunk, room) of the rooms
        # with a queued chunk and none held.
        self._ready: dict[Hashable, list[tuple[int, str]]] = {}
        self._inflight: dict[Hashable, int] = {}
        # Targets with a ready room and under the cap, each listed once.
        self._servable: deque[Hashable] = deque()

    def put(self, chunk: _Send) -> None:
        room = self._rooms.get(chunk.room)
        if room is None:
            room = self._rooms[chunk.room] = _RoomSends(self._target_of(chunk))
        room.chunks.append((next(self._put_order), chunk))
        if not room.busy and len(room.chunks) == 1:
            self._make_ready(chunk.room, room)

    def get(self) -> Optional[_Send]:
        if not self._servable:
            return None
        target = self._servable.popleft()
        ready = self._ready[target]
        _, room_id = heapq.heappop(ready)
        room = self._rooms[room_id]
        room.busy = True
        inflight = self._inflight[target] = self._inflight.get(target, 0) + 1
        if not ready:
            del self._ready[target]
        elif inflight < self._max_inflight:
            self._servable.append(target)
        return room.chunks.popleft()[1]

    def done(self, chunk: _Send) -> None:
        room = self._rooms[chunk.room]
        room.busy = False
        self._inflight[room.target] -= 1
        if (
            self._inflight[room.target] == self._max_inflight - 1
            and room.target in self._ready
        ):
            self._servable.append(room.target)
        if room.chunks:
            self._make_ready(chunk.room, room)
        else:
            del self._rooms[chunk.room]

    def _make_ready(self, room_id: str, room: _RoomSends) -> None:
        ready = self._ready.setdefault(room.target, [])
        heapq.heappush(ready, (room.chunks[0][0], room_id))
        if len(ready) == 1 and self._inflight.get(room.target, 0) < self._max_inflight:
            self._servable.append(room.target)


class _TransferQueues:
    """Mooncake before TransferScheduler: FIFO queues with one worker each, and a
    room goes to the queue of its decode sessions' port sum. The ports are unknown
    here, so a stable hash of the decode instance picks the queue instead."""

    def __init__(self, *, queue_count: int, target_of) -> None:
        self._target_of = target_of
        self._queues: list[deque[_Send]] = [deque() for _ in range(queue_count)]
        self._busy = [False] * queue_count

    def put(self, chunk: _Send) -> None:
        self._queues[self._queue_of(chunk)].append(chunk)

    def get(self) -> Optional[_Send]:
        for index, queue in enumerate(self._queues):
            if queue and not self._busy[index]:
                self._busy[index] = True
                return queue.popleft()
        return None

    def done(self, chunk: _Send) -> None:
        self._busy[self._queue_of(chunk)] = False

    def _queue_of(self, chunk: _Send) -> int:
        target = repr(self._target_of(chunk)).encode()
        return zlib.crc32(target) % len(self._queues)


@dataclass
class _InFlight:
    send: _Send
    item: RequestWaves
    start: float
    data_start: float
    service: float
    excursion: float
    # Transfer time still to go (bytes and excursion) at the unshared rate.
    work: float
    shared: bool = False


def schedule_transfers(
    requests: Iterable[RequestWaves],
    estimator: KVTransferEstimator,
    *,
    disaggregation_queue_size: int = DEFAULT_DISAGGREGATION_QUEUE_SIZE,
    transfer_scheduler: bool = True,
    visible_scale: float = 1.0,
) -> dict[str, ScheduledTransfer]:
    """Schedule the waves of every request at once.

    With ``transfer_scheduler``, each prefill instance (a request's ``src``) has
    ``2 * disaggregation_queue_size`` transfer workers and a ``TransferScheduler``:
    a request's waves go out one at a time in emit order, a decode instance
    (``dst``) has at most ``disaggregation_queue_size`` requests in flight,
    decode instances take turns, and within one the request whose next wave was
    emitted first goes first. Without it, each prefill instance has
    ``disaggregation_queue_size`` FIFO queues with one worker each, and all
    waves to one decode instance share one queue. A wave moves at the single-flow rate a profile is fitted at; while n
    waves move data out of its ``src`` node, or into its ``dst`` node, it
    advances at 1/n of that rate. Only the per-send alpha is not stretched.
    ``visible_scale`` scales only the wait Decode observes.
    """
    if disaggregation_queue_size < 1:
        raise ValueError("disaggregation_queue_size must be >= 1")
    if not 0.0 <= visible_scale <= 1.0:
        raise ValueError("visible_scale must be between 0 and 1")

    alpha = estimator.est_service_dur(0)
    by_id: dict[str, RequestWaves] = {}
    # Waves are queued in emit order; a tie keeps the order of ``requests``.
    emits: list[tuple[float, int, int, str]] = []
    for order, item in enumerate(requests):
        by_id[item.req_id] = item
        emits.extend(
            (wave.emit, order, index, item.req_id)
            for index, wave in enumerate(item.waves)
        )
    emits.sort()
    schedulers: dict[Hashable, _TransferScheduler | _TransferQueues] = {}
    idle: dict[Hashable, int] = {}
    in_flight: list[_InFlight] = []
    placed: dict[str, list[tuple[float, float, float, float]]] = {}
    queued = 0
    now = emits[0][0] if emits else 0.0

    def target_of(send: _Send) -> Hashable:
        return by_id[send.room].dst

    def rates() -> list[float]:
        moving = [f for f in in_flight if f.data_start <= now]
        senders = Counter(f.item.src for f in moving)
        receivers = Counter(f.item.dst for f in moving)
        return [
            1.0 / max(senders[f.item.src], receivers[f.item.dst])
            if f.data_start <= now
            else 0.0
            for f in in_flight
        ]

    while True:
        while queued < len(emits) and emits[queued][0] <= now:
            _, _, index, req_id = emits[queued]
            queued += 1
            src = by_id[req_id].src
            if src not in schedulers:
                if transfer_scheduler:
                    schedulers[src] = _TransferScheduler(
                        max_inflight_per_target=disaggregation_queue_size,
                        target_of=target_of,
                    )
                    # Mooncake's transfer workers per prefill rank, shared by all decodes.
                    idle[src] = 2 * disaggregation_queue_size
                else:
                    schedulers[src] = _TransferQueues(
                        queue_count=disaggregation_queue_size, target_of=target_of
                    )
                    idle[src] = disaggregation_queue_size
            schedulers[src].put(_Send(req_id, index))
        for src, scheduler in schedulers.items():
            while idle[src] and (send := scheduler.get()) is not None:
                idle[src] -= 1
                item = by_id[send.room]
                wave = item.waves[send.index]
                service = estimator.est_service_dur(wave.nbytes)
                excursion = estimator.est_excursion(
                    wave.nbytes, req_id=item.req_id, wave_index=wave.wave_index
                )
                work = service - alpha + excursion
                if not math.isfinite(now + alpha) or not math.isfinite(
                    now + alpha + work
                ):
                    raise ValueError(
                        f"Non-finite KV transfer time for request {item.req_id!r}; check the network profile"
                    )
                in_flight.append(
                    _InFlight(
                        send=send,
                        item=item,
                        start=now,
                        data_start=now + alpha,
                        service=service,
                        excursion=excursion,
                        work=work,
                    )
                )
        if not in_flight and queued == len(emits):
            break

        rate = rates()
        ends = []
        for f, r in zip(in_flight, rate):
            if r == 0.0:
                ends.append(f.data_start)
            elif not f.shared and r == 1.0:
                ends.append(f.start + f.service + f.excursion)
            else:
                ends.append(now + f.work / r)
        candidates = list(ends)
        if queued < len(emits):
            candidates.append(emits[queued][0])
        step = min(t for t in candidates if t >= now)

        for f, r in zip(in_flight, rate):
            if r:
                f.work = max(0.0, f.work - r * (step - now))
                f.shared |= r < 1.0
        now = step

        finished = [f for f, r, end in zip(in_flight, rate, ends) if r and end <= now]
        for f in finished:
            in_flight.remove(f)
            schedulers[f.item.src].done(f.send)
            idle[f.item.src] += 1
            service = now - f.start - f.excursion if f.shared else f.service
            placed.setdefault(f.item.req_id, []).append(
                (f.start, now, service, f.excursion)
            )

    scheduled = {}
    for req_id, intervals in placed.items():
        item = by_id[req_id]
        last_done = intervals[-1][1]
        scheduled[req_id] = ScheduledTransfer(
            req_id=req_id,
            first_start=intervals[0][0],
            last_done=last_done,
            service_s=math.fsum(interval[2] for interval in intervals),
            excursion_s=math.fsum(interval[3] for interval in intervals),
            visible_s=max(0.0, last_done - item.prefill_end) * visible_scale,
            wave_tokens=[wave.tokens for wave in item.waves],
        )
    return scheduled


@dataclass(frozen=True)
class KVTransferPlan:
    transfers: dict[str, ScheduledTransfer]
    estimator: KVTransferEstimator
    disaggregation_queue_size: int


def plan_kv_transfers(
    prefill_stats: Mapping[str, dict],
    routes: Mapping[str, tuple[int, int]],
    kv_layouts: Sequence[Optional[dict]],
    config: dict,
    *,
    transfer_scheduler: bool,
    accelerator_bandwidth: Optional[float] = None,
) -> KVTransferPlan:
    """Schedule the KV waves of every routed request after the Prefill pass.

    ``transfer_scheduler`` says whether the SGLang checkout's Mooncake backend
    sends through ``TransferScheduler``; see ``schedule_transfers``.

    Transfers share node bandwidth and the transfer workers of their prefill
    instance across decode instances, so no single instance can compute its own.
    """
    for key in ("transfer_queues", "max_inflight_waves"):
        if key in config:
            raise ValueError(
                f"kv_transfer_config.{key} was removed with the room-hash "
                "transfer queues; set disaggregation_queue_size, SGLang's "
                "SGLANG_DISAGGREGATION_QUEUE_SIZE."
            )
    queue_size = int(
        config.get("disaggregation_queue_size", DEFAULT_DISAGGREGATION_QUEUE_SIZE)
    )
    estimator = KVTransferEstimator(config, accelerator_bandwidth)

    options: dict[int, WaveOptions] = {}
    requests: list[RequestWaves] = []
    for req_id, (p_index, d_index) in routes.items():
        stat = prefill_stats.get(req_id)
        if stat is None:
            continue
        if p_index not in options:
            layout = kv_layouts[p_index]
            if (
                not layout
                or not math.isfinite(layout["bytes_per_token"])
                or layout["bytes_per_token"] <= 0
            ):
                raise RuntimeError(
                    f"Prefill instance {p_index} reported no KV cache layout, "
                    f"so KV transfers cannot be sized: {layout!r}"
                )
            options[p_index] = resolve_wave_options(config, **layout)
        waves = waves_from_chunks(
            [PrefillChunk(**chunk) for chunk in stat["kv_prefill_chunks"]],
            req_id=req_id,
            created_time=stat["created_time"],
            input_length=stat["input_length"],
            options=options[p_index],
        )
        if waves:
            requests.append(
                RequestWaves(
                    req_id=req_id,
                    waves=waves,
                    prefill_end=stat["last_event_time"],
                    src=p_index,
                    dst=d_index,
                )
            )

    transfers = schedule_transfers(
        requests,
        estimator,
        disaggregation_queue_size=queue_size,
        transfer_scheduler=transfer_scheduler,
        visible_scale=config.get("visible_scale", 1.0),
    )
    return KVTransferPlan(transfers, estimator, queue_size)
