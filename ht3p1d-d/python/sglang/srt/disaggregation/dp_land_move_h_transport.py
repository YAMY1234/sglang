"""D-B v0.6-H transport v0.2 (pdep PDEP180.9, 11-30 PST, Claude Code; VR200 internal; design lanes/pdep/DESIGN_DB_V06H_1130.md).

The GPU side of dp_land_move_h.Engine. A source rank gathers a move's chunk into one half of its own symmetric staging; the
destination rank with the same attention-TP index reads that half through the symmetric mapping and scatters it into its own pages.
Gather / scatter and the chunk wire layout are v0.5's (dp_land_move._gather / _scatter / chunk_segments, unchanged).

Two ways to read the peer's half (``pull``):
- "sm" (v0.1, h2t hecate:1394136): the scatter kernels read the mapped peer half directly. Measured over 2 trays: 0.49 TB/s against
  1.93 TB/s for a local read, and it held a concurrent forward back by about its whole duration (+1.4 ms a 137K move).
- "ce" (v0.2): a copy-engine copy (cuMemcpyAsync through libcuda) first pulls the chunk's bytes from the peer half into one local
  incoming buffer, then the scatter reads that local buffer. The copy uses no SMs; the scatter runs at the local rate.
  Both run on the scatter side stream, so the next chunk's copy into the same local buffer follows the previous scatter.

Rule H1: nothing here waits on another GPU. Each launch first orders its side stream after the streams ``order_after()``
returns (work already enqueued on this GPU: the forward and the schedule stream), then runs the copies / kernels and records an
event. The host polls the event (done); cross-GPU order comes only from the Engine's table protocol (a destination launches a
chunk's pull only after the table shows that chunk gathered; a source reuses a half only after the table shows its scatter done,
which in "ce" mode is after both the pull and the local scatter). All gathers of a rank run on one side stream and all its scatters
on another, so each kind completes in launch order, as the Engine assumes.
"""

from __future__ import annotations

import ctypes
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from sglang.srt.disaggregation import dp_land_move as E5
except ImportError:  # standalone kit (GPU check): the module sits next to this file
    import dp_land_move as E5

PULL_MODES = ("sm", "ce")


def half_bytes(stage_bytes: int, item_bytes: Sequence[int]) -> int:
    """One staging half: holds any chunk chunk_segments(..., stage_bytes) makes (an item larger than that is a chunk alone)."""
    return E5._align(max([int(stage_bytes)] + [int(b) for b in item_bytes]))


def allocate_symmetric(nbytes: int, device: torch.device, group) -> Tuple[torch.Tensor, object]:
    """Symmetric uint8 buffer over ``group`` (a torch ProcessGroup); the same calls as the tree's custom all-reduce v2
    (custom_all_reduce_v2._allocate_symmetric_memory). Collective: every rank of the group calls it with the same nbytes."""
    from torch._C._distributed_c10d import _SymmetricMemory

    if torch.__version__ < "2.11.0":
        import torch.distributed._symmetric_memory as torch_symm_mem

        torch_symm_mem.enable_symm_mem_for_group(group.group_name)
    tensor = _SymmetricMemory.empty_strided_p2p((nbytes,), [1], torch.uint8, device, group.group_name)
    return tensor, _SymmetricMemory.rendezvous(tensor)


def staging_halves(handle, rank: int, half: int) -> List[torch.Tensor]:
    """The two halves of group rank ``rank``'s staging, as tensors on this device (the local ones when rank is this rank)."""
    buf = handle.get_buffer(rank, [2 * half], torch.uint8)
    return [buf[:half], buf[half : 2 * half]]


class CopyEngine:
    """cuMemcpyAsync through libcuda (ctypes; no cuda-python needed). Device pointers in one address space (the peer half is
    mapped into this device's), so the driver runs it as a device-to-device copy on a copy engine."""

    def __init__(self):
        cu = ctypes.CDLL("libcuda.so.1")
        self.cu = cu
        self.memcpy = cu.cuMemcpyAsync
        self.memcpy.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]

    def copy(self, stream: torch.cuda.Stream, dst: int, src: int, n: int) -> None:
        rc = self.memcpy(ctypes.c_uint64(dst), ctypes.c_uint64(src), ctypes.c_size_t(n), ctypes.c_void_p(stream.cuda_stream))
        if rc != 0:
            s = ctypes.c_char_p()
            self.cu.cuGetErrorName(int(rc), ctypes.byref(s))
            raise RuntimeError(f"cuMemcpyAsync rc={rc} {(s.value or b'?').decode()}")


class Transport:
    """gather(mid, c, half) / scatter(mid, c, src_group, half) -> torch.cuda.Event; done(event) -> bool.

    wide / runs: this rank's item views (dp_land_move.wide_rows) and layer runs, as the v0.5 glue builds them at setup.
    mine: this rank's two staging halves. peers: source DP group -> that group's same-index rank's two halves (mapped here).
    order_after: () -> streams every launch must follow (enqueued earlier on this GPU only).
    pull: "sm" (scatter reads the peer half) or "ce" (copy-engine pull into a local buffer, then a local scatter)."""

    def __init__(self, wide, runs, mine: Sequence[torch.Tensor], peers: Dict[int, Sequence[torch.Tensor]],
                 order_after: Callable[[], Sequence[torch.cuda.Stream]], device: torch.device, pull: str = "sm"):
        if pull not in PULL_MODES:
            raise ValueError(f"dp_land_move_h_transport: pull {pull!r} not in {PULL_MODES}")
        self.wide, self.runs = wide, runs
        self.mine, self.peers = list(mine), {int(k): list(v) for k, v in peers.items()}
        self.order_after = order_after
        self.pull = pull
        self.g_stream = torch.cuda.Stream(device=device)
        self.s_stream = torch.cuda.Stream(device=device)
        self.ce: Optional[CopyEngine] = None
        self.inc: Optional[torch.Tensor] = None
        if pull == "ce":
            self.ce = CopyEngine()
            self.inc = torch.empty(self.mine[0].numel(), dtype=torch.uint8, device=device)  # one local incoming buffer
        self.out: Dict[int, tuple] = {}  # mid -> (sel, chunks) of this rank's outgoing move
        self.inn: Dict[int, tuple] = {}  # mid -> (sel, chunks) of an incoming move
        self.last_in: Dict[int, torch.cuda.Event] = {}  # mid -> event of its latest scatter (admission orders after it)

    def set_out(self, mid: int, sel, chunks) -> None:
        self.out[mid] = (sel, chunks)

    def set_in(self, mid: int, sel, chunks) -> None:
        self.inn[mid] = (sel, chunks)

    def drop(self, mid: int) -> None:
        """Forget a decided move. Index tensors stay valid for work still queued (record_stream at launch)."""
        self.out.pop(mid, None)
        self.inn.pop(mid, None)
        self.last_in.pop(mid, None)

    def _launch(self, stream: torch.cuda.Stream, sel, fn) -> torch.cuda.Event:
        for s in self.order_after():
            stream.wait_stream(s)
        for t in sel:
            t.record_stream(stream)
        with torch.cuda.stream(stream):
            fn()
            ev = torch.cuda.Event()
            ev.record(stream)
        return ev

    def gather(self, mid: int, c: int, half: int) -> torch.cuda.Event:
        sel, chunks = self.out[mid]
        buf = self.mine[half]
        assert E5._chunk_size(self.wide, chunks[c]) <= buf.numel(), "chunk larger than a staging half"
        return self._launch(self.g_stream, sel, lambda: E5._gather(self.wide, sel, chunks[c], buf, self.runs))

    def scatter(self, mid: int, c: int, src_group: int, half: int) -> torch.cuda.Event:
        sel, chunks = self.inn[mid]
        buf = self.peers[src_group][half]
        n = E5._chunk_size(self.wide, chunks[c])
        assert n <= buf.numel(), "chunk larger than a staging half"
        if self.pull == "ce":
            inc, st = self.inc, self.s_stream

            def fn():
                self.ce.copy(st, inc.data_ptr(), buf.data_ptr(), n)
                E5._scatter(self.wide, sel, chunks[c], inc, self.runs)

        else:

            def fn():
                E5._scatter(self.wide, sel, chunks[c], buf, self.runs)

        ev = self._launch(self.s_stream, sel, fn)
        self.last_in[mid] = ev
        return ev

    def done(self, ev: torch.cuda.Event) -> bool:
        return ev.query()
