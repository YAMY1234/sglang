"""K3.1 ECOUNT host side v0.1.2 (wexp WEXPR349.7, 12-08, Claude Code; v0.1.1 WEXPR349.6, v0.1 WEXPR349.5; VR200 internal; RIG ONLY until its
E-8h unit passes).
v0.1.2: the rows terms are the DP group's REAL (unpadded) rows, ForwardBatch.global_num_token_non_padded_cpu (set at ForwardBatch init from
len(input_ids), before prepare_mlp_sync_batch pads input_ids to the DP MAX_LEN width in eager forwards); v0.1.1 read input_ids rows after the
forward, which are padded in eager DP-attention forwards when the two DP groups differ in rows (ECNTHU eager K2 miss, DESIGN_E16MM s95).
The padded input_ids rows are kept as header slots 8 / 9 (header 10 x int64, meta header_int64 10) for the reader's PAD line.

SGLANG_K31_WEXP_ECOUNT=1 (default off): live per-layer LOGICAL expert row counts of the target model's decode front, read outside the
CUDA graph and written per rank to SGLANG_K31_WEXP_ECOUNT_DIR (required when the word is on; boot fails closed without it).
- Device side (apply_ecount.py v0.1): the STAGE_FOLD front's mapped_counted entry adds cnt[logical id] += 1 per live selected slot
  (pad rows excluded) into a caller-owned [E] int32 row that accumulates across calls and graph replays.
- This module owns one [E] int32 row per target MoE layer (separate tensors, so no view offset reaches the kernel), registered at
  post-load before graph capture. KimiK3MoE sets an identity id_map when none is set (the counted entry is the mapped one; identity
  mapped = unmapped bitwise, kitfmap C2) and passes its row as fused_front(count=) whenever the STAGE_FOLD stage is used.
- ModelRunner.forward (target worker only) calls on_forward_end after each forward: at the first forward and then every
  SGLANG_K31_WEXP_ECOUNT_EVERY forwards (default 1000), when no copy is pending, the rows are stacked into a device staging buffer and
  copied to pinned host memory on the current (forward) stream with an event; a later call that finds the event done hands the bytes to
  a writer thread, so the scheduler thread never blocks on the GPU or on the file system. Records are cumulative; the reader diffs them.
- Per forward it also accumulates host-side terms independent of the counter: the forward's real (unpadded) token rows
  (v0.1.2: forward_batch.global_num_token_non_padded_cpu; v0.1.1 used input_ids rows, which eager MAX_LEN forwards pad) for decode /
  target-verify forwards and for other forwards, plus the input_ids rows and the forward counts, so the reader can check
  sum(counts of a layer) = top-k x rows / attn-TP size per interval.
File per rank: ecount_<host>_tp<rank>_<pid>.bin (fixed-size records) + .json (meta: layers, E, record layout, ranks, words).
Record: little-endian int64 x 10 [magic 0x45434E5401, n_fwd (forwards seen), fwd_id (ModelRunner.forward_pass_id), t_ns (wall, at the
copy), dec_fwd, dec_rows (real), oth_fwd, oth_rows (real), dec_rows_in, oth_rows_in (input_ids rows after the forward)] then int32 [L, E]
cumulative counts (L = registered layers in meta order).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import struct
import threading
import time
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

MAGIC = 0x45434E5401
HDR = struct.Struct("<10q")
VERSION = "0.1.2"

_ON: Optional[bool] = None
_ROWS: Dict[int, torch.Tensor] = {}
_ST = None


def enabled() -> bool:
    global _ON
    if _ON is None:
        from sglang.srt.environ import envs

        _ON = bool(envs.SGLANG_K31_WEXP_ECOUNT.get())
    return _ON


def register_layer(layer_idx: int, num_experts: int, device) -> torch.Tensor:
    """One [E] int32 count row for a target MoE layer (called at post-load, before graph capture)."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_K31_WEXP_ECOUNT_DIR.get():
        raise ValueError("SGLANG_K31_WEXP_ECOUNT=1 needs SGLANG_K31_WEXP_ECOUNT_DIR (a directory every rank can write)")
    if _ST is not None:
        raise RuntimeError("K3.1 ECOUNT: layer %d registered after the first forward" % layer_idx)
    row = _ROWS.get(layer_idx)
    if row is None:
        row = torch.zeros(num_experts, dtype=torch.int32, device=device)
        _ROWS[layer_idx] = row
    elif row.numel() != num_experts:
        raise ValueError("K3.1 ECOUNT: layer %d registered with %d and %d experts" % (layer_idx, row.numel(), num_experts))
    return row


class _State:
    def __init__(self):
        from sglang.srt.environ import envs

        self.layers: List[int] = sorted(_ROWS)
        self.rows = [_ROWS[i] for i in self.layers]
        self.E = int(self.rows[0].numel())
        if any(int(r.numel()) != self.E for r in self.rows):
            raise ValueError("K3.1 ECOUNT: layers differ in expert count")
        dev = self.rows[0].device
        self.stage = torch.empty((len(self.rows), self.E), dtype=torch.int32, device=dev)
        self.host = torch.empty((len(self.rows), self.E), dtype=torch.int32, pin_memory=True)
        self.every = max(1, int(envs.SGLANG_K31_WEXP_ECOUNT_EVERY.get()))
        self.dir = envs.SGLANG_K31_WEXP_ECOUNT_DIR.get()
        self.n = 0
        self.dec_fwd = self.dec_rows = self.oth_fwd = self.oth_rows = 0
        self.dec_in = self.oth_in = 0  # v0.1.2: input_ids rows (padded in eager MAX_LEN forwards)
        self.real_fallback = 0
        self.pending = None  # (event, header ints)
        self.q: "queue.Queue" = queue.Queue()
        self.written = 0
        self.par = {}
        try:
            from sglang.srt.runtime_context import get_parallel

            par = get_parallel()
            self.tp_rank, self.tp_size = int(par.tp_rank), int(par.tp_size)
            for k in dir(par):  # every int rank / size field (attn DP / CP / TP, EP), for the reader's group sums
                if k.startswith("_") or not ("rank" in k or "size" in k):
                    continue
                try:
                    v = getattr(par, k)
                except Exception:
                    continue
                if isinstance(v, int) and not isinstance(v, bool):
                    self.par[k] = v
        except Exception:
            self.tp_rank, self.tp_size = -1, -1
        self.grank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        host = socket.gethostname().split(".")[0]
        os.makedirs(self.dir, exist_ok=True)
        base = os.path.join(self.dir, "ecount_%s_tp%02d_%d" % (host, self.tp_rank, os.getpid()))
        self.path = base + ".bin"
        meta = {
            "version": VERSION,
            "host": host,
            "pid": os.getpid(),
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "global_rank": self.grank,
            "parallel": self.par,
            "device": str(dev),
            "layers": self.layers,
            "num_experts": self.E,
            "every": self.every,
            "header_int64": 10,
            "rows": "slots 5 / 7 = real rows (ForwardBatch.global_num_token_non_padded_cpu, the DP group's unpadded rows; input_ids rows if unset); slots 8 / 9 = input_ids rows after the forward (padded to the DP MAX_LEN width in eager forwards)",
            "record_bytes": HDR.size + 4 * len(self.rows) * self.E,
            "words": {k: v for k, v in os.environ.items() if k.startswith("SGLANG_K31_WEXP_ECOUNT")},
        }
        with open(base + ".json", "w") as f:
            json.dump(meta, f)
        self.fh = open(self.path, "ab")
        self.thread = threading.Thread(target=self._writer, name="k31-ecount-writer", daemon=True)
        self.thread.start()
        logger.info(
            "K3.1 ECOUNT on: %d target MoE layers (%d..%d), E %d, a record every %d forwards -> %s",
            len(self.layers), self.layers[0], self.layers[-1], self.E, self.every, self.path,
        )

    def _writer(self):
        while True:
            item = self.q.get()
            try:
                self.fh.write(item)
                self.fh.flush()
            except Exception as e:  # never take the server down for a census write
                logger.warning("K3.1 ECOUNT write failed: %s", e)

    def poll(self):
        if self.pending is None:
            return
        ev, hdr = self.pending
        if not ev.query():
            return
        self.q.put(HDR.pack(*hdr) + self.host.numpy().tobytes())
        self.pending = None
        self.written += 1
        if self.written == 1:
            logger.info("K3.1 ECOUNT first record queued (forward %d) -> %s", hdr[2], self.path)

    def snapshot(self, fwd_id: int):
        torch.stack(self.rows, out=self.stage)
        self.host.copy_(self.stage, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        hdr = (MAGIC, self.n, int(fwd_id), time.time_ns(), self.dec_fwd, self.dec_rows, self.oth_fwd, self.oth_rows, self.dec_in,
               self.oth_in)
        self.pending = (ev, hdr)


def _rows_of(forward_batch) -> int:
    ids = getattr(forward_batch, "input_ids", None)
    return int(ids.shape[0]) if ids is not None else 0


def _real_rows(forward_batch):
    """v0.1.2: (the DP group's real rows, fallback used). global_num_token_non_padded_cpu is len(input_ids) at ForwardBatch init, before
    prepare_mlp_sync_batch pads input_ids (an idle DP group's is 0); input_ids rows only when it is unset."""
    v = getattr(forward_batch, "global_num_token_non_padded_cpu", None)
    if v is not None:
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = -1
        if v >= 0:
            return v, False
    return _rows_of(forward_batch), True


def _is_decode(forward_batch) -> bool:
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None:
        return False
    try:
        return bool(fm.is_decode() or fm.is_target_verify())
    except Exception:
        return False


def on_forward_end(fwd_id: int, forward_batch) -> None:
    """Target ModelRunner.forward, after the forward is launched (scheduler thread, forward stream current)."""
    global _ST
    if not _ROWS:
        return
    if torch.cuda.is_current_stream_capturing():  # v0.1.1: never stage, copy or record an event inside a graph capture
        return
    if _ST is None:
        _ST = _State()
    st = _ST
    st.n += 1
    r_in = _rows_of(forward_batch)
    r, fb = _real_rows(forward_batch)
    if fb:
        st.real_fallback += 1
        if st.real_fallback == 1:
            logger.warning("K3.1 ECOUNT rows: global_num_token_non_padded_cpu unset at forward %d; input_ids rows used", fwd_id)
    if _is_decode(forward_batch):
        st.dec_fwd += 1
        st.dec_rows += r
        st.dec_in += r_in
    else:
        st.oth_fwd += 1
        st.oth_rows += r
        st.oth_in += r_in
    st.poll()
    if st.pending is None and (st.n == 1 or st.n % st.every == 0):
        st.snapshot(fwd_id)
