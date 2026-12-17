# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 CANDOUT v0.1 (H-CANDOUT-BCAST; DV2R332.28, 12-06 PST, Claude Code; VR200 internal; RIG ONLY; default off).

SGLANG_DV2_CANDOUT=1: the corrector draft sampler's candidate_out ([max_bs, slots, pool] int64; the worker hands
candidate_out[:bs] to the accept after a draft replay) becomes a stride-0 view of one [max_bs, pool] int64 static buffer
(base): candidate_out = base[:, None, :].expand(max_bs, slots, pool). While the sampler's capture hook runs a proposal
(TGLUE), the DPOOL2 path's dpool_own writes the candidate ids straight into base[:bs] (its ids_out), and the TGLUE return is
candidate_out[:bs] (strides (pool, 0, 1)): the [bs, slots, pool] expand copy (2.75 MB at bs 24) leaves the draft graph.
Same values at every slot as the served copy: with num_unary_slots == 0 every slot's candidates are the pool ids.
Consumers (CR, r41m): svport SVF kernels index candidate ids by stride(0) / stride(1) with a unit last stride; SVIN keys
in-place inputs by pointer + strides (stable per bs); the dense accept uses scatter_ (any index strides).

Declines (served buffers, a DECLINED line) when TGLUE is off, sampling is off, num_unary_slots > 0, max_bs < 1 (the eager
sampler) or SGLANG_DV2_DPOOL != 2. If dpool_own did not write base (another candidate path), the TGLUE block copies the
[bs, pool] ids into base[:bs] (counted 'copy'); the capture hook's non-TGLUE fallback copies slot 0 (counted 'fallback').

SGLANG_DV2_CANDOUT_CHECK=1 (unit / smoke only, never timed): the graph also runs dpool_own into a fresh tensor and copies it
into a separate [max_bs, pool] ref buffer; every stage_sampling_params call (host, before the next replay, after the
previous step's accept) compares the previous step's candidate_out[:bs] (the stride-0 view) with ref[:bs] expanded.
K-BOOT lines (logger, every rank): 'DV2_CANDOUT ENGAGED max_bs=.. slots=.. pool=.. check=..', 'DV2_CANDOUT DECLINED
reason=..', once per bs 'DV2_CANDOUT CAPTURE bs=.. direct=0|1 plant=..', and with CHECK 'DV2_CANDOUT CHECK n=.. mismatch=..
last_bs=..' every SGLANG_DV2_CANDOUT_LOG_EVERY checks (default 50) and on every mismatch.
SGLANG_DV2_CANDOUT_PLANT (harness only; must-fail controls): 1 = dpool_own writes a fresh tensor and nothing writes base
(stale base); 2 = dpool_own writes base[1:bs + 1] and the TGLUE block takes it as direct (rows shifted by one).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_DV2_CANDOUT", "0").strip() == "1"
CHECK = os.environ.get("SGLANG_DV2_CANDOUT_CHECK", "0").strip() == "1"
LOG_EVERY = max(1, int(os.environ.get("SGLANG_DV2_CANDOUT_LOG_EVERY", "50") or 50))
PLANT = int(os.environ.get("SGLANG_DV2_CANDOUT_PLANT", "0") or 0)
if PLANT not in (0, 1, 2):
    raise ValueError("SGLANG_DV2_CANDOUT_PLANT must be 0, 1 or 2, got %r" % PLANT)
STATS = {"engaged": 0, "declined": 0, "finish": 0, "direct": 0, "copy": 0, "plant_skip": 0, "fallback": 0, "own_dest": 0,
         "own_decline": 0, "ref": 0, "checks": 0, "mismatch": 0}
_SAID = set()
DEST = None  # the _CandOut the DPOOL2 own kernel writes into; set only inside call_with_dest


def _say(key, msg, *args):
    if key in _SAID:
        return
    _SAID.add(key)
    logger.info(msg, *args)


class _CandOut:
    __slots__ = ("base", "ref", "view", "slots", "pool", "last_bs")

    def __init__(self, base, ref, slots):
        self.base, self.ref, self.slots, self.pool = base, ref, int(slots), int(base.shape[1])
        self.view = base[:, None, :].expand(int(base.shape[0]), self.slots, self.pool)
        self.last_bs = None


def decline_reason(*, tglue, sampling_enabled, num_unary_slots, max_bs, pool, dpool_word=None):
    if not ENABLED:
        return "word_off"
    if not tglue:
        return "tglue_off"
    if not sampling_enabled or int(pool) <= 0:
        return "sampling_off"
    if int(num_unary_slots) != 0:
        return "unary_slots_%d" % int(num_unary_slots)
    if int(max_bs) < 1:
        return "max_bs_%d" % int(max_bs)
    w = os.environ.get("SGLANG_DV2_DPOOL", "0").strip() if dpool_word is None else str(dpool_word)
    if w != "2":
        return "dpool_%s" % (w or "0")
    return None


def build(*, max_bs, slots, pool, device, tglue, sampling_enabled, num_unary_slots, dpool_word=None):
    """The sampler's buffers under the word, or None (the served [max_bs, slots, pool] buffer stays)."""
    if not ENABLED:
        return None
    why = decline_reason(tglue=tglue, sampling_enabled=sampling_enabled, num_unary_slots=num_unary_slots, max_bs=max_bs,
                         pool=pool, dpool_word=dpool_word)
    if why is not None:
        STATS["declined"] += 1
        _say(("decline", why), "DV2_CANDOUT DECLINED reason=%s (served candidate_out buffer)", why)
        return None
    base = torch.zeros((int(max_bs), int(pool)), dtype=torch.int64, device=device)
    ref = torch.zeros((int(max_bs), int(pool)), dtype=torch.int64, device=device) if CHECK else None
    co = _CandOut(base, ref, slots)
    STATS["engaged"] += 1
    _say(("engaged", int(max_bs), int(slots), int(pool)), "DV2_CANDOUT ENGAGED max_bs=%d slots=%d pool=%d check=%d plant=%d",
         int(max_bs), int(slots), int(pool), int(CHECK), PLANT)
    return co


def call_with_dest(co, fn, *args, **kwargs):
    """fn(*args, **kwargs) with DEST = co (None: as served); DEST is restored on any exit."""
    global DEST
    prev = DEST
    DEST = co
    try:
        return fn(*args, **kwargs)
    finally:
        DEST = prev


def own_kwargs(batch_size, pool, device):
    """dpool_own's ids_out for this call ({} when no dest is set or it does not fit)."""
    co = DEST
    if co is None or PLANT == 1:
        return {}
    lo = 1 if PLANT == 2 else 0
    b = co.base
    if b.device != torch.device(device) or int(b.shape[1]) != int(pool) or lo + int(batch_size) > int(b.shape[0]):
        STATS["own_decline"] += 1
        _say(("own_decline", int(batch_size)), "DV2_CANDOUT OWN DECLINED bs=%d pool=%d (dest %s %s)", int(batch_size),
             int(pool), tuple(b.shape), b.device)
        return {}
    STATS["own_dest"] += 1
    return {"ids_out": b[lo:lo + int(batch_size)]}


def after_own(dpool_own, gathered, positions, local, kw):
    """CHECK only: an independent dpool_own launch (fresh ids) copied into ref[:bs]."""
    co = DEST
    if co is None or co.ref is None:
        return
    bs = int(kw["batch_size"])
    ids_ref, _ = dpool_own(gathered, positions, local, **kw)
    co.ref[:bs].copy_(ids_ref)
    STATS["ref"] += 1


def _at_base(co, ids, bs):
    b = co.base[:bs]
    return (ids.data_ptr() == b.data_ptr() and ids.dtype == b.dtype and tuple(ids.shape) == tuple(b.shape)
            and tuple(ids.stride()) == tuple(b.stride()))


def finish(co, candidate_ids, bs):
    """The TGLUE return under the word: candidate_out[:bs] (stride-0 view), base[:bs] written (direct) or copied once."""
    bs = int(bs)
    STATS["finish"] += 1
    direct = PLANT == 2 or _at_base(co, candidate_ids, bs)
    if direct:
        STATS["direct"] += 1
    elif PLANT == 1:
        STATS["plant_skip"] += 1
    else:
        if tuple(candidate_ids.shape) != (bs, co.pool):
            raise RuntimeError("DV2_CANDOUT: candidate ids %s, want (%d, %d)" % (tuple(candidate_ids.shape), bs, co.pool))
        co.base[:bs].copy_(candidate_ids)
        STATS["copy"] += 1
    _say(("capture", bs), "DV2_CANDOUT CAPTURE bs=%d direct=%d plant=%d", bs, int(direct and PLANT != 2), PLANT)
    return co.view[:bs]


def fallback(co, candidates, bs):
    """The capture hook's non-TGLUE copy under the word: slot 0 into base[:bs] (U = 0: every slot holds the pool ids)."""
    bs = int(bs)
    co.base[:bs].copy_(candidates[:, 0, :])
    STATS["fallback"] += 1
    _say(("fallback", bs), "DV2_CANDOUT FALLBACK bs=%d (slot 0 copied into base)", bs)


def check(co, bs):
    """CHECK: the previous step's view vs ref (host compare; syncs). Then remembers this step's bs."""
    prev, co.last_bs = co.last_bs, int(bs)
    if co.ref is None or prev is None or prev < 1:
        return None
    v = co.view[:prev]
    ok = bool(torch.equal(v, co.ref[:prev, None, :].expand_as(v)))
    STATS["checks"] += 1
    if not ok:
        STATS["mismatch"] += 1
    if not ok or STATS["checks"] % LOG_EVERY == 0:
        logger.info("DV2_CANDOUT CHECK n=%d mismatch=%d last_bs=%d direct=%d copy=%d fallback=%d ref=%d", STATS["checks"],
                    STATS["mismatch"], prev, STATS["direct"], STATS["copy"], STATS["fallback"], STATS["ref"])
    return ok
