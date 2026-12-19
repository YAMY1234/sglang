import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import requests

from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    MooncakeBufferKey,
)
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, PeerBuffers
from sglang.srt.disaggregation.mooncake.send_tickets import TicketSender
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport, Registration
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
)
from sglang.test.server_fixtures.disaggregation_fixture import (
    get_rdma_devices_args,
)
from sglang.test.test_utils import find_available_port


class MooncakeTestServices:
    """Lifecycle for a local Mooncake master and external storage client."""

    def __init__(
        self,
        *,
        protocol: str = "rdma",
        store_segment_size: int = 4 * 1024**3,
        device: str | None = None,
        local_hostname: str | None = None,
    ):
        self.protocol = protocol
        self.store_segment_size = store_segment_size
        self.device = device if device is not None else self._default_device(protocol)
        self.local_hostname = local_hostname or "127.0.0.1"

        self.master_port = find_available_port(50051)
        self.master_metrics_port = find_available_port(9003)
        self.metadata_port = find_available_port(8080)
        self.store_port = find_available_port(50052)
        self.store_http_port = find_available_port(8081)

        self.metadata_process = None
        self.master_process = None
        self.store_process = None
        self._log_paths: dict[str, str] = {}

    @staticmethod
    def _default_device(protocol: str) -> str:
        configured = os.environ.get("SGLANG_TEST_MOONCAKE_DEVICE")
        if configured is not None:
            return configured
        if protocol == "rdma":
            return get_rdma_devices_args().split(",")[0]
        return ""

    def start(self):
        self.metadata_process = self._launch(
            "metadata service",
            [
                "python3",
                "-m",
                "mooncake.http_metadata_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.metadata_port),
            ],
        )
        try:
            self.master_process = self._launch(
                "master service",
                [
                    "mooncake_master",
                    "--port",
                    str(self.master_port),
                    "--metrics_port",
                    str(self.master_metrics_port),
                ],
            )
            self._wait_for_core_services()
            self.store_process = self._launch(
                "store service",
                [
                    "mooncake_client",
                    f"--host={self.local_hostname}",
                    f"--port={self.store_port}",
                    f"--master_server_address=127.0.0.1:{self.master_port}",
                    f"--metadata_server=http://127.0.0.1:{self.metadata_port}/metadata",
                    f"--protocol={self.protocol}",
                    f"--device_names={self.device}",
                    f"--global_segment_size={self.store_segment_size}",
                    "--enable_http_server=true",
                    f"--http_port={self.store_http_port}",
                ],
                env={**os.environ, "MC_MS_AUTO_DISC": "0"},
            )
            self._wait_for_store()
        except Exception:
            self.stop()
            raise

    def stop(self):
        for name in ("store_process", "master_process", "metadata_process"):
            process = getattr(self, name)
            if process is None:
                continue
            self._stop_process_group(process)
            setattr(self, name, None)

    def server_env(self) -> dict[str, str]:
        return {
            "MOONCAKE_MASTER": f"127.0.0.1:{self.master_port}",
            "MOONCAKE_PROTOCOL": self.protocol,
            "MC_MS_AUTO_DISC": "0",
            "MOONCAKE_DEVICE": self.device,
            "MOONCAKE_LOCAL_HOSTNAME": self.local_hostname,
            "MOONCAKE_TE_META_DATA_SERVER": (
                f"http://127.0.0.1:{self.metadata_port}/metadata"
            ),
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": "0",
        }

    def master_metric(self, name: str) -> float:
        response = requests.get(
            f"http://127.0.0.1:{self.master_metrics_port}/metrics",
            timeout=5,
        )
        response.raise_for_status()
        prefix = f"{name} "
        for line in response.text.splitlines():
            if line.startswith(prefix):
                return float(line.split()[1])
        raise AssertionError(f"{name} is missing from Mooncake master metrics")

    def _launch(self, name: str, command, env=None):
        log = tempfile.NamedTemporaryFile(
            prefix=f"mooncake-{name.split()[0]}-", suffix=".log", delete=False
        )
        self._log_paths[name] = log.name
        with log:
            return subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
                env=env,
            )

    def _wait_for_core_services(self, timeout: int = 30):
        deadline = time.monotonic() + timeout
        master_ready_at = time.monotonic() + 3
        while time.monotonic() < deadline:
            self._raise_if_exited(self.metadata_process, "metadata service")
            self._raise_if_exited(self.master_process, "master service")
            try:
                requests.get(
                    f"http://127.0.0.1:{self.metadata_port}/metadata",
                    timeout=2,
                )
                if time.monotonic() >= master_ready_at:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError("Timed out waiting for Mooncake metadata and master")

    def _wait_for_store(self, timeout: int = 90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._raise_if_exited(self.store_process, "store service")
            try:
                with socket.create_connection(
                    (self.local_hostname, self.store_port), timeout=2
                ):
                    return
            except OSError:
                time.sleep(1)
        raise TimeoutError("Timed out waiting for Mooncake store")

    def _raise_if_exited(self, process, name: str):
        returncode = process.poll()
        if returncode is None:
            return
        with open(self._log_paths[name], errors="replace") as f:
            tail = "".join(f.readlines()[-30:])
        raise RuntimeError(
            f"Mooncake {name} exited with code {returncode}; log tail:\n{tail}"
        )

    @staticmethod
    def _stop_process_group(process):
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            process.wait(timeout=10)
        except ProcessLookupError:
            return
        except (subprocess.TimeoutExpired, OSError):
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
                pass


def engine_writes(fn):
    """A Mooncake engine stand-in whose batch_transfer_sync (lists) and
    batch_transfer_sync_arrays hand `fn` (session, [(src, dst, length), ...])
    and return what `fn` returns."""
    engine = SimpleNamespace(
        batch_register=lambda ptrs, lengths: 0,
        batch_transfer_sync=lambda session, srcs, dsts, lengths, intent=None: fn(
            session, list(zip(srcs, dsts, lengths))
        ),
    )
    engine.batch_transfer_sync_arrays = partial(
        KVTransferEngine.batch_transfer_sync_arrays, engine
    )
    return engine


def attach_mooncake_transport(
    manager,
    engine,
    *,
    kv=(),
    aux=(),
    state=(),
    staging=(),
    peer_kv=(),
    peer_aux=(),
    peer_state=(),
    peer_staging=0,
    sessions=("session",),
):
    """Give `manager` a real MooncakeTransport over `engine`: this side's buffers
    registered, and every session in `sessions` importing the peer's."""
    if isinstance(engine, Mock):
        # Array writes reach the mock's batch_transfer_sync as lists.
        engine.batch_transfer_sync_arrays.side_effect = partial(
            KVTransferEngine.batch_transfer_sync_arrays, engine
        )
    transport = MooncakeTransport(engine=engine)
    staging_keys = {
        ptr: MooncakeBufferKey(BufferKind.STAGING, i) for i, ptr in enumerate(staging)
    }
    local = (list(kv), list(aux), [list(s) for s in state])
    local_keys = BufferKeys.for_buffers(*local)
    local_buffers = local_keys.pair(*local)
    local_buffers += [(key, ptr) for ptr, key in staging_keys.items()]
    transport.register_all(
        [
            Registration(key=key, ptr=ptr, length=1, device=0)
            for key, ptr in local_buffers
        ]
    )
    peer = (list(peer_kv), list(peer_aux), [list(s) for s in peer_state])
    peer_keys = BufferKeys.for_buffers(*peer)
    peer_bases = dict(peer_keys.pair(*peer))
    if peer_staging:
        peer_bases[PEER_STAGING_KEY] = peer_staging
    manager.transport = transport
    manager.send_ticket = transport.send_ticket
    manager._staging_keys = staging_keys
    manager._local_keys = local_keys
    manager._peers = {
        session: PeerBuffers(
            remote=transport.import_registration(session_id=session, bases=peer_bases),
            keys=peer_keys,
        )
        for session in sessions
    }


class FakeTicket:
    """A ScatterTransferTicket stand-in: drain() waits up to its timeout for
    finish() and returns the status, COMPLETION_UNKNOWN (-2) until then."""

    def __init__(self, status=None):
        self._finished = threading.Event()
        self.status = -2
        self.drains = 0
        if status is not None:
            self.finish(status)

    def finish(self, status: int) -> None:
        self.status = status
        self._finished.set()

    def drain(self, timeout_ms: int) -> int:
        self.drains += 1
        self._finished.wait(timeout_ms / 1000)
        return self.status


class TicketEngine:
    """A Mooncake engine stand-in whose scatter writes return FakeTickets:
    outcome(session_id) is a new ticket's status, or None for one that waits
    for finish(). probe(session_id) is send_probe's return code. With arrays it
    also has the array form of submit_scatter_write."""

    supports_scatter_write = True

    def __init__(
        self, outcome=lambda session_id: 0, probe=lambda session_id: 0, arrays=False
    ):
        self.outcome = outcome
        self.probe = probe
        self.supports_scatter_write_arrays = arrays
        # (session_id, ticket, the submit's range arguments), in submit order.
        self.writes = []
        # The expected_instance of each write, in the same order.
        self.instances = []
        # Sessions passed to fence_peer, in call order.
        self.fenced = []
        self._lock = threading.Lock()

    def send_probe(self, session_id):
        return self.probe(session_id)

    def fence_peer(self, session_id):
        self.fenced.append(session_id)
        return 1

    def batch_register(self, ptrs, lengths):
        return 0

    def batch_deregister(self, ptrs):
        return 0

    def submit_scatter_write(self, session_id, expected_instance="", **ranges):
        ticket = FakeTicket(self.outcome(session_id))
        with self._lock:
            self.writes.append((session_id, ticket, ranges))
            self.instances.append(expected_instance)
        return ticket

    def submit_scatter_write_arrays(
        self, session_id, local_addrs, remote_addrs, lengths, expected_instance=""
    ):
        assert self.supports_scatter_write_arrays
        for array in (local_addrs, remote_addrs, lengths):
            assert array.dtype == np.uint64 and array.ndim == 1
            assert array.flags.c_contiguous and len(array) == len(lengths)
        return self.submit_scatter_write(
            session_id,
            expected_instance,
            local_addrs=local_addrs,
            remote_addrs=remote_addrs,
            lengths=lengths,
        )

    def tickets(self, session_id):
        with self._lock:
            return [t for s, t, _ in self.writes if s == session_id]


def scatter_triples(ranges):
    """(local, remote, length) of each fragment of a TicketEngine write, in
    either form."""
    if "local_addrs" in ranges:
        return list(
            zip(
                ranges["local_addrs"].tolist(),
                ranges["remote_addrs"].tolist(),
                ranges["lengths"].tolist(),
            )
        )
    return [
        (local_base + local, remote_base + remote, length)
        for local_base, remote_base, locals_, remotes, lengths in zip(
            ranges["local_bases"],
            ranges["remote_bases"],
            ranges["local_offsets"],
            ranges["remote_offsets"],
            ranges["lengths"],
        )
        for local, remote, length in zip(locals_, remotes, lengths)
    ]


def attach_ticket_sender(manager, *, slice_budget=None):
    """Send `manager`'s writes with tickets over its transport, as a prefill
    whose engine has submit_scatter_write does; its waiters skip binding a GPU."""
    manager.transport.send_ticket = manager.send_ticket = True
    manager.transport._scatter_arrays = (
        manager.transport._engine.supports_scatter_write_arrays
    )
    manager._slice_budget = slice_budget
    manager._ticket_sender = TicketSender(
        transport=manager.transport,
        slice_budget=slice_budget,
        session_failed=lambda session_id: session_id in manager.failed_sessions,
        on_write_failed=partial(MooncakeKVManager._fail_session, manager),
        on_room_drained=partial(MooncakeKVManager._on_room_drained, manager),
        init_waiter=lambda: None,
        probe=partial(MooncakeKVManager._send_probe, manager),
        on_probe_failed=partial(
            MooncakeKVManager._on_stalled_session_probe_failed, manager
        ),
    )
    return manager._ticket_sender
