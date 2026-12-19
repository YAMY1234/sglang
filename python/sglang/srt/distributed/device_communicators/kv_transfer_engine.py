"""Transport-agnostic RDMA engine interface shared by PD, encoder and diffusion disaggregation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional

import numpy as np


class TransferIntent(str, Enum):
    """What a transfer is for; engines that support QoS map it to an isolated lane."""

    # On a request's critical path, e.g. PD KV cache the decode side waits for.
    FOREGROUND = "foreground"
    # Throughput traffic nobody waits on now, e.g. storage write-back or prefetch.
    BACKGROUND = "background"


class KVTransferEngine(ABC):
    """One engine per process; peers address each other by `session_id` ("host:port").

    Transfer methods return 0 on success and a negative value on failure, so
    connectors can treat every backend the same way.
    """

    session_id: str
    ib_device: Optional[str]
    # Whether submit_scatter_write() returns a ticket that tells when the write stopped.
    supports_scatter_write: bool = False

    @abstractmethod
    def register(self, ptr: int, length: int) -> None: ...

    @abstractmethod
    def deregister(self, ptr: int) -> None: ...

    @abstractmethod
    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        """Register every region, raising RuntimeError if the engine rejects one."""

    def try_register(self, ptr: int, length: int) -> bool:
        """Register one region; False if it overlaps a registered one, so the
        caller can retry with another allocation. Engines that cannot tell an
        overlap apart raise on it like any other failure."""
        self.batch_register([ptr], [length])
        return True

    @abstractmethod
    def batch_deregister(self, ptrs: List[int]) -> int: ...

    @abstractmethod
    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
        intent: Optional[TransferIntent] = None,
    ) -> int:
        """RDMA-write local `buffers` to the peer's addresses; blocks until done.

        `intent` is a hint; engines without QoS support ignore it. A negative
        return does not mean nothing was written: some writes may still land
        on the peer, so the caller must treat the target pages as unsettled.
        """

    def batch_transfer_sync_arrays(
        self,
        session_id: str,
        buffers: np.ndarray,
        peer_buffer_addresses: np.ndarray,
        lengths: np.ndarray,
        intent: Optional[TransferIntent] = None,
    ) -> int:
        """batch_transfer_sync with 1-D C-contiguous uint64 arrays; engines with
        an array API take them without a per-element conversion."""
        return self.batch_transfer_sync(
            session_id,
            buffers.tolist(),
            peer_buffer_addresses.tolist(),
            lengths.tolist(),
            intent,
        )

    def transfer_sync(
        self,
        session_id: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
        intent: Optional[TransferIntent] = None,
    ) -> int:
        return self.batch_transfer_sync(
            session_id, [buffer], [peer_buffer_address], [length], intent
        )

    @abstractmethod
    def send_probe(self, peer_session_id: str) -> int:
        """Return 0 if the peer is reachable."""

    def fence_peer(self, peer_session_id: str) -> int:
        """Retire this engine's connections to a dead peer and return how many;
        once that returns, none of the peer's writes can land here and this
        engine's writes to it end. -1: this engine cannot fence (for example a
        transport other than RDMA)."""
        return -1

    def get_session_id(self) -> str:
        return self.session_id

    def get_instance_id(self) -> str:
        """This process's engine instance, which a write can require its
        target to be; "" when the engine has none."""
        return ""

    def get_ib_device(self) -> Optional[str]:
        return self.ib_device
