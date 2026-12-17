# SPDX-License-Identifier: Apache-2.0
"""SGLANG_K31_AUXAG_DEFER (wcore WCORER218.4, 12-03 PST, Claude Code; VR200 internal; RIG ONLY; default 0 = served code).

DFlash / DSpark aux capture on the attention-residual bank path with attention-TP-sharded rows: the served code gathers each
capture's [T, H] local mixture over attention TP (NCCL) and the packer copies the [G, H] result into its column block of the
[G, K*H] packed aux buffer (K captures, G = T * attn_tp_size). With the word on, each local mixture is copied at capture time
into its column block of a local [T, K*H] pack, and after the last layer ONE gather of that pack (viewed [K*T, H]) writes the
packed buffer (viewed [K*G, H]) directly. Rank-major layout: gathered row r*K*T + K*j + c = rank r, local row j, capture c =
packed row r*T + j, column block c, which is the buffer the K separate gathers + packer copies write. Copies and gathers
only (no arithmetic), so the packed buffer is bitwise the served one.

Gather path: K3 SP push (CustomAllReduceV2 push workspace on the attention-TP group) when the K3 SP collective is enabled and
its table picks push for the K*G rows; or, with SGLANG_K31_AUXAG_PUSH_FIT=1 (default), push 128x512 where the table says NCCL
but each rank's bytes fit the push slot (comm.max_push_size; auxag1 arm E, G 384); otherwise the group's NCCL
all_gather_into_tensor.
Declines, in capture order, to the served sequence: a capture whose rows are already full (not an attention-TP shard), a
local capture of another shape, or more than K captures flushes the pending locals the served way and runs every later capture
the served way; fewer than K captures at finish flush the served way (the packer then raises as the served code would).
SGLANG_K31_AUXAG_CHECK=1 (diagnostic, default 0): each local capture also runs the served gather into a shadow packed buffer;
finish compares it with the deferred buffer (torch._assert_async inside graphs: a mismatch is a device assert; eager calls log
'K31_AUXAG_CHECK ... mismatched <n>').

AUXSIDE v0.1 (wcore WCORER336.3, 12-08 PST, Claude Code; VR200 internal; RIG ONLY; word SGLANG_K31_AUXAG_SIDE, default 0 =
the code above unchanged; needs SGLANG_K31_AUXAG_DEFER=1; DESIGN_AUXSIDE.md): '1' runs each local capture's mixture (the
aggregate kernels) and its slot copy on one side stream per device, '2' the same on a high-priority side stream. The caller
(KimiK3LinearModel._dspark_capture_stream) keeps the peek (the pending stream's add) on the current stream, makes the cached
score weight on the current stream (get_cw), and hands add_side() a compute() closure. add_side() pre-allocates the local
pack on the current stream, makes the side stream wait on the current stream, runs compute() and the copy there, and keeps a
reference to every input until the join. The join (current stream waits on the side stream) runs first in finish() on every
return path and before any served flush, so the one deferred gather, and any served gather of the pending locals, reads the
pack after the side copies. Same kernels on the same inputs, so the packed buffer is bitwise the word-off buffer. Declines to
the current-stream path (word off behaviour, logged once): CHECK on, no side stream yet inside a graph capture, a capture the
local path would not take (full rows, served, more than K, another shape).
"""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_K31_AUXAG_DEFER", "0") == "1"
PUSH_FIT = os.environ.get("SGLANG_K31_AUXAG_PUSH_FIT", "1") == "1"
CHECK = os.environ.get("SGLANG_K31_AUXAG_CHECK", "0") == "1"
SIDE = os.environ.get("SGLANG_K31_AUXAG_SIDE", "0")
if SIDE in ("1", "2") and os.environ.get("SGLANG_DV2_FCLOCAL", "0").strip() not in ("", "0"):  # union ut2 (trtht draft)
    raise ValueError("SGLANG_K31_AUXAG_SIDE and SGLANG_DV2_FCLOCAL are exclusive (AUXSIDE captures never launch the FCLOCAL fc); set one")
_H = 7168  # the K3 SP push tables' hidden size (k3_sp_collective._HIDDEN_SIZE)
_FIT_TUNING = (128, 512)
_SEEN = set()
_EAGER_CHECKS = [0]
_SIDE_STREAMS = {}


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else -1
    except Exception:  # noqa: BLE001
        return -1


def _once(key, msg: str) -> None:
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info(msg)


def _side_stream(device: torch.device):
    """The AUXSIDE side stream of ``device`` (made once, outside any graph capture), or None."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SIDE_STREAMS.get(idx)
    if s is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        s = torch.cuda.Stream(device=idx, priority=-1 if SIDE == "2" else 0)
        _SIDE_STREAMS[idx] = s
    return s


def _k3_state():
    """(comm, world_size) of the K3 SP collective (attention-TP group, push workspace), or None (NCCL)."""
    from sglang.srt.layers.communication import k3_sp_collective

    state = k3_sp_collective._init_state()
    if state is None:
        return None
    return state.comm, state.group.world_size


def gather_into(out2d: torch.Tensor, in2d: torch.Tensor, group) -> str:
    """out2d [world * n, H] <- rank-major all-gather of in2d [n, H] over ``group`` (attention TP). Returns the path."""
    st = _k3_state()
    if (
        st is not None
        and in2d.dtype == torch.bfloat16
        and in2d.ndim == 2
        and in2d.shape[1] == _H
        and in2d.shape[0] > 0
        and in2d.is_contiguous()
        and out2d.is_contiguous()
    ):
        comm, world = st
        if world == group.world_size:
            from sglang.kernels.ops.communication import sp_collective

            d = sp_collective.get_dispatch(
                "all_gather",
                world,
                _H,
                in2d.shape[0] * world,
                in2d.device,
                element_size=in2d.element_size(),
                max_push_size=comm.max_push_size,
            )
            tuning, path = None, "nccl"
            if d is not None and d.strategy == "push":
                tuning, path = d.tuning, "push"
            elif (
                d is None
                and PUSH_FIT
                and in2d.numel() * in2d.element_size() <= comm.max_push_size
            ):
                tuning, path = sp_collective.Tuning(*_FIT_TUNING), "pushfit"
            if tuning is not None:
                sp_collective.all_gather(world, in2d, out2d, tuning=tuning)
                return f"{path}{tuning.num_blocks}x{tuning.block_size}"
    group.all_gather_into_tensor(out2d, in2d)
    return "nccl"


class AuxGatherDefer:
    """Collects one forward's aux captures for the AuxHiddenStatePacker ``packer`` (see the module doc)."""

    def __init__(self, packer, num_captures: int, group) -> None:
        self.packer = packer
        self.k = int(num_captures)
        self.group = group
        self.loc: Optional[torch.Tensor] = None
        self.n = 0
        self.served = False
        self.shadow = None
        # dv2 FCLOCAL v0.1 (SGLANG_DV2_FCLOCAL, default off; dv2_fclocal.py): the model sets fcl to the installed hook on a
        # target verify; fcl_out = this forward's local fc rows on the hook's side stream; projected = the gathered rows.
        self.fcl = None
        self.fcl_out = None
        self.projected = None
        # AUXSIDE state: the side stream (None = off or declined), whether side work is not joined yet, and the
        # tensors the side work reads or writes (kept referenced until the join).
        self._side = None
        self._side_pending = False
        self._side_n = 0
        self._keep = []
        if CHECK:
            from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker

            self.shadow = AuxHiddenStatePacker(self.k)
        if SIDE in ("1", "2"):
            if CHECK:
                _once("side_check", f"K31_AUXAG_SIDE DECLINED rank {_rank()} reason check (SGLANG_K31_AUXAG_CHECK=1)")
            else:
                self._side = "lazy"

    def side_ready(self, like: torch.Tensor) -> bool:
        """True when the next local capture (a mixture of ``like``'s shape and dtype) takes the AUXSIDE form."""
        if self._side is None or self.served or self.k <= 0 or self.n >= self.k or like.dim() != 2:
            return False
        if self.loc is not None and (
            like.dtype != self.loc.dtype
            or like.shape[0] != self.loc.shape[0]
            or like.shape[1] * self.k != self.loc.shape[1]
        ):
            return False
        if self._side == "lazy":
            s = _side_stream(like.device)
            if s is None:
                _once("side_capture", f"K31_AUXAG_SIDE DECLINED rank {_rank()} reason no side stream before a graph capture")
                self._side = None
                return False
            self._side = s
        return True

    def _hold(self, tensors) -> None:
        self._keep.extend(tensors)

    def add_side(self, compute, inputs) -> None:
        """One local capture in the AUXSIDE form (side_ready() was True): ``compute()`` returns the local mixture; ``inputs``
        are the tensors it reads that the current stream wrote or may reuse (kept until the join)."""
        cur = torch.cuda.current_stream()
        side = self._side
        if self.loc is None:
            like = inputs[0]
            self.loc = like.new_empty((like.shape[0], self.k * like.shape[1]))
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            mixed = compute()
            ok = (
                mixed.dim() == 2
                and mixed.dtype == self.loc.dtype
                and mixed.shape[0] == self.loc.shape[0]
                and mixed.shape[1] * self.k == self.loc.shape[1]
            )
            if ok:
                h = mixed.shape[1]
                self.loc[:, self.n * h : (self.n + 1) * h].copy_(mixed)
        self._side_pending = True
        self._hold(tuple(inputs) + (mixed,))
        if ok:
            self.n += 1
            self._side_n += 1
            return
        # Not the shape the local path takes: join, then the served way on the current stream.
        self._join()
        mixed.record_stream(cur)
        self.add(mixed, local=True)

    def _join(self) -> None:
        if self._side_pending:
            torch.cuda.current_stream().wait_stream(self._side)
            self._side_pending = False
        self._keep.clear()

    def add(self, mixed: torch.Tensor, local: bool) -> None:
        """One capture, in capture order: ``mixed`` is this rank's attention-TP shard of the rows when ``local``, else all rows."""
        if not self.served and local:
            if self.loc is None and self.k > 0:
                self.loc = mixed.new_empty((mixed.shape[0], self.k * mixed.shape[1]))
            if (
                self.loc is not None
                and self.n < self.k
                and mixed.dim() == 2
                and mixed.dtype == self.loc.dtype
                and mixed.shape[0] == self.loc.shape[0]
                and mixed.shape[1] * self.k == self.loc.shape[1]
            ):
                h = mixed.shape[1]
                self.loc[:, self.n * h : (self.n + 1) * h].copy_(mixed)
                self.n += 1
                if self.fcl is not None and self.n == self.k:
                    self.fcl_out = self.fcl.launch(self.loc)  # dv2 FCLOCAL: fc of the K local captures, side stream
                if self.shadow is not None:
                    self.shadow.append(self.group.all_gather(mixed, dim=0))
                return
        if not self.served:
            self._flush_served()
        self.packer.append(self.group.all_gather(mixed, dim=0) if local else mixed)

    def _flush_served(self) -> None:
        if self.fcl_out is not None:  # dv2 FCLOCAL: a decline after the launch joins the side stream, then serves
            self.fcl.join()
            self.fcl_out = None
        self._join()
        if self.n:
            h = self.loc.shape[1] // self.k
            for j in range(self.n):
                self.packer.append(
                    self.group.all_gather(self.loc[:, j * h : (j + 1) * h].contiguous(), dim=0)
                )
        self.n = 0
        self.served = True

    def finish(self) -> None:
        """After the last layer: one gather of the K local captures into the packer's buffer."""
        self._join()
        if self.served or self.n == 0:
            return
        if self.n != self.k:
            self._flush_served()
            return
        if self.fcl_out is not None:  # dv2 FCLOCAL: one gather of the fc rows [T, H] instead of the pack [T, K*H]
            self.projected, path = self.fcl.finish(self.fcl_out, self.group, gather_into)
            self.fcl_out = None
            self.served = True
            capturing = torch.cuda.is_current_stream_capturing()
            rows = int(self.projected.shape[0])
            _once(
                ("fcl", rows, path, capturing),
                f"K31_AUXAG FCLOCAL rank {_rank()} rows {rows} T {rows // self.group.world_size} captures {self.k} "
                f"path {path} graph {int(capturing)}",
            )
            return
        t, kh = self.loc.shape
        h = kh // self.k
        rows = t * self.group.world_size
        buf = self.packer.claim_all(rows, self.loc[:, :h])
        src = self.loc.view(self.k * t, h)
        if buf.is_contiguous():
            path = gather_into(buf.view(self.k * rows, h), src, self.group)
        else:
            tmp = torch.empty((rows, kh), dtype=buf.dtype, device=buf.device)
            path = gather_into(tmp.view(self.k * rows, h), src, self.group)
            buf.copy_(tmp)
            path += "+copy"
        self.served = True
        capturing = torch.cuda.is_current_stream_capturing()
        _once(
            (rows, path, capturing),
            f"K31_AUXAG ENGAGED rank {_rank()} rows {rows} captures {self.k} path {path} "
            f"graph {int(capturing)} check {int(self.shadow is not None)}",
        )
        if self._side_n:
            _once(
                ("side", rows, capturing),
                f"K31_AUXAG_SIDE ENGAGED rank {_rank()} rows {rows} side_captures {self._side_n} of {self.k} "
                f"priority {'high' if SIDE == '2' else 'default'} graph {int(capturing)}",
            )
        if self.shadow is not None:
            ref = self.shadow.finalize()
            bad = (ref != buf).sum()
            if capturing:
                torch._assert_async(bad == 0)
            else:
                nb = int(bad.item())
                _EAGER_CHECKS[0] += 1
                if nb or _EAGER_CHECKS[0] <= 3 or _EAGER_CHECKS[0] % 500 == 0:
                    logger.info(
                        f"K31_AUXAG_CHECK rank {_rank()} eager_call {_EAGER_CHECKS[0]} rows {rows} "
                        f"elems {buf.numel()} mismatched {nb}"
                    )
                if nb:
                    raise RuntimeError(f"K31_AUXAG_CHECK mismatched {nb} of {buf.numel()} (rows {rows})")
