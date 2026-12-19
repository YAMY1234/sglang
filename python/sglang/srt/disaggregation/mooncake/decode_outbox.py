"""A prefill's messages to its decode ranks, sent in order without making the
sending thread wait on a decode."""

import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

import zmq

logger = logging.getLogger(__name__)

# How long a sender waits for room in its decode's socket before it checks
# whether that decode failed or the outboxes closed.
_SEND_SLICE_MS = 100
# Arbitrary: a sender with nothing queued exits after this long.
_SENDER_IDLE_S = 5.0


class _Outbox:
    __slots__ = ("messages", "sending", "sender", "wake")

    def __init__(self, lock: threading.Lock):
        # (frames, is_ipv6) not sent yet, oldest first.
        self.messages: Deque[Tuple[List[bytes], bool]] = deque()
        # A thread is sending the head message, or one that was never queued.
        self.sending = False
        self.sender: Optional[threading.Thread] = None
        self.wake = threading.Condition(lock)


class DecodeOutboxes:
    """Sends each decode endpoint's messages in put order.

    put() sends at once when nothing is queued for the endpoint and its socket
    takes the message. Otherwise the message is queued, and a sender thread
    that serves only that endpoint sends it, waiting on that decode alone. A
    queued message is dropped only when its decode takes no message while its
    session is failed, or when the outboxes close.
    """

    def __init__(
        self,
        *,
        connect: Callable[..., zmq.Socket],
        endpoint_failed: Callable[[str], bool],
    ):
        self._connect = connect
        self._endpoint_failed = endpoint_failed
        self._lock = threading.Lock()
        self._outboxes: Dict[str, _Outbox] = {}
        self._closed = False

    def put(self, endpoint: str, parts: List[bytes], *, is_ipv6: bool) -> None:
        with self._lock:
            if self._closed:
                return
            outbox = self._outboxes.get(endpoint)
            if outbox is None:
                outbox = self._outboxes[endpoint] = _Outbox(self._lock)
            if outbox.messages or outbox.sending:
                outbox.messages.append((parts, is_ipv6))
                self._serve(endpoint, outbox)
                return
            outbox.sending = True
        sent = self._send(endpoint, parts, is_ipv6, wait_ms=0)
        with self._lock:
            outbox.sending = False
            if not sent:
                outbox.messages.appendleft((parts, is_ipv6))
            if outbox.messages:
                self._serve(endpoint, outbox)

    def close(self) -> None:
        """Drop every queued message and stop the senders."""
        with self._lock:
            self._closed = True
            senders = []
            for outbox in self._outboxes.values():
                outbox.messages.clear()
                outbox.wake.notify()
                if outbox.sender is not None:
                    senders.append(outbox.sender)
        for sender in senders:
            sender.join(timeout=2 * _SEND_SLICE_MS / 1000)

    def _serve(self, endpoint: str, outbox: _Outbox) -> None:
        """Caller holds the lock."""
        if outbox.sender is not None:
            outbox.wake.notify()
            return
        outbox.sender = threading.Thread(
            target=self._run,
            args=(endpoint, outbox),
            name=f"MooncakeDecodeOutbox-{endpoint}",
            daemon=True,
        )
        outbox.sender.start()

    def _run(self, endpoint: str, outbox: _Outbox) -> None:
        while True:
            with self._lock:
                outbox.wake.wait_for(
                    lambda: (outbox.messages and not outbox.sending) or self._closed,
                    timeout=_SENDER_IDLE_S,
                )
                # A thread sending one that was never queued serves again after.
                if self._closed or not outbox.messages or outbox.sending:
                    outbox.sender = None
                    return
                parts, is_ipv6 = outbox.messages[0]
                outbox.sending = True
            sent = self._send(endpoint, parts, is_ipv6, wait_ms=_SEND_SLICE_MS)
            drop = not sent and self._endpoint_failed(endpoint)
            with self._lock:
                outbox.sending = False
                if sent:
                    outbox.messages.popleft()
                elif drop:
                    logger.warning(
                        "Dropped %d messages to failed decode %s",
                        len(outbox.messages),
                        endpoint,
                    )
                    outbox.messages.clear()

    def _send(
        self, endpoint: str, parts: List[bytes], is_ipv6: bool, *, wait_ms: int
    ) -> bool:
        try:
            sock = self._connect(endpoint, is_ipv6=is_ipv6)
            if wait_ms and not sock.poll(wait_ms, zmq.POLLOUT):
                return False
            sock.send_multipart(parts, flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False
        except zmq.ZMQError as e:
            logger.warning("Sending to decode %s failed: %s", endpoint, e)
            # Keeps a sender that fails at once from spinning.
            time.sleep(wait_ms / 1000)
            return False
