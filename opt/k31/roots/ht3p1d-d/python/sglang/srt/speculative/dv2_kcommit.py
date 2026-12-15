# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 KCOMMIT1 (SGLANG_DV2_KCOMMIT1=1, default off; dv2 DV2R332.23, Claude Code): skip the commit-prep launch where its outputs are unread.

With K31HT_KDA_COMMIT_PREP=1 the worker launches _prepare_dflash_mamba_commit3 after every verify. It writes six [bs] buffers: last steps
(int64), track steps (int64), accept_lens (int64), last steps (int32), source rows (int32) and accept_lens (int32). Under KdaFlow
(SGLANG_K31_KDA_CONV_DS_WINDOW != 0, pending fold on, no track indices, no PP rows) the commit that follows only records
pending[slot] = int32(accept_len) (kda_replayssm_spec_decode.commit_kda_replayssm_after_verify, the KdaFlow branch) and reads exactly one
of those buffers: conv_prep[2] = int32(commit_lens). The record kernel already converts its input to int32, so this hands it commit_lens
itself and skips the launch. pending gets the same integers (int32(int64(c)) == int32(c) for the commit lengths a verify produces).
The buffers the KdaFlow commit never reads are replaced by stand-ins that raise on any use, so a path that does read them fails loudly
instead of reading stale values. Engagement re-checks the KdaFlow branch's conditions and pins the two files whose code this argument
reads (the backend's update_mamba_state_after_mtp_verify and the KdaFlow commit); anything else runs the stock launch.
RIG ONLY words: SGLANG_DV2_KCOMMIT1_CHECK=1 also launches the stock commit-prep and compares pending against its int32 accept_lens after
every engaged commit (a CHECK line every SGLANG_DV2_KCOMMIT1_LOG_EVERY calls, default 50), then restores the stock values;
SGLANG_DV2_KCOMMIT1_PLANT=plus1 (with CHECK) records commit_lens + 1 instead (must-fail control for the check)."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os

import torch

logger = logging.getLogger(__name__)
WORD = "SGLANG_DV2_KCOMMIT1"
CHECK_WORD = "SGLANG_DV2_KCOMMIT1_CHECK"
PLANT_WORD = "SGLANG_DV2_KCOMMIT1_PLANT"
EVERY_WORD = "SGLANG_DV2_KCOMMIT1_LOG_EVERY"
# Files whose code the unread-buffer argument rests on (r41j bytes): the backend's update_mamba_state_after_mtp_verify and the KdaFlow
# commit. Any other bytes decline (stock launch).
PINS = {
    "hybrid_linear_attn_backend.py": "405c12f7dd9eb2b95dea7e138eaa3255",
    "kda_replayssm_spec_decode.py": "f74ad508aca20bf0be40de2317b4d342",
}


def _flag(name: str) -> bool:
    """Fail-closed parse: unset / '' / '0' off, '1' on, anything else refused."""
    v = os.environ.get(name, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{name}={v!r}: expected 0 or 1")


def requested() -> bool:
    return _flag(WORD)


def _plant() -> str:
    v = os.environ.get(PLANT_WORD, "").strip()
    if v not in ("", "plus1"):
        raise ValueError(f"{PLANT_WORD}={v!r}: expected unset or plus1")
    return v


class _Unread:
    """A commit-prep output the KdaFlow commit never reads. Only .shape is defined (the backend reads shape[0]); any other use raises."""

    __slots__ = ("_name", "shape")

    def __init__(self, name: str, n: int):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "shape", torch.Size([int(n)]))

    def _die(self, *_a, **_k):
        raise RuntimeError(f"dv2 KCOMMIT1: {object.__getattribute__(self, '_name')} was not computed (KCOMMIT1 skips the commit-prep "
                           "launch; only the KdaFlow commit may run with it)")

    def __getattr__(self, _attr):
        self._die()

    __getitem__ = __len__ = __iter__ = __bool__ = __index__ = __int__ = __float__ = _die
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _die
    __hash__ = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise RuntimeError(f"dv2 KCOMMIT1: an unread commit-prep stand-in reached {getattr(func, '__name__', func)}")


def prep(commit_lens: torch.Tensor, plant: str = ""):
    """(last_correct_step_indices, commit_prep) for the KdaFlow commit without the commit-prep launch."""
    n = int(commit_lens.shape[0])
    acc = commit_lens + 1 if plant == "plus1" else commit_lens
    return _Unread("last_correct_step_indices", n), (
        _Unread("accept_lens int64", n), _Unread("last steps int32", n), _Unread("source rows int32", n), acc)


def _file_md5(obj) -> str:
    with open(inspect.getsourcefile(obj), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _static(worker):
    """('' , ctx) when the KdaFlow branch is the commit's path for the life of this worker, else (reason, None)."""
    if not getattr(worker, "_k31_commit_prep", False):
        return "K31HT_KDA_COMMIT_PREP is off", None
    from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as kda

    if not kda._k31_conv_ds_window():
        return "KdaFlow is off (SGLANG_K31_KDA_CONV_DS_WINDOW 0)", None
    from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled

    if pp_spec_stable_rows_enabled():
        return "PP stable rows", None
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hlab
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

    for mod, key in ((hlab, "hybrid_linear_attn_backend.py"), (kda, "kda_replayssm_spec_decode.py")):
        got = _file_md5(mod)
        if got != PINS[key]:
            return f"{key} md5 {got[:8]} is not the read bytes {PINS[key][:8]}", None
    ab = worker.target_worker.model_runner.attn_backend
    hl = ab
    if isinstance(ab, HybridAttnBackend):
        if type(ab).update_mamba_state_after_mtp_verify is not HybridAttnBackend.update_mamba_state_after_mtp_verify:
            return f"{type(ab).__name__} overrides the commit delegation", None
        hl = ab.decode_backend if ab.spec_attn_is_decode else ab.prefill_backend
    L = hlab.HybridLinearAttnBackend
    if not isinstance(hl, L) or type(hl).update_mamba_state_after_mtp_verify is not L.update_mamba_state_after_mtp_verify:
        return f"commit backend {type(hl).__name__} is not the read HybridLinearAttnBackend commit", None
    lin = hl.linear_attn_backend
    pool = lin.req_to_token_pool.mamba_pool
    if not getattr(pool, "replayssm_is_kda", False) or getattr(pool, "kda_fold_pending", None) is None:
        return "not ReplaySSM-KDA with the pending fold", None
    if len(lin.req_to_token_pool.get_speculative_mamba2_params_all_layers().intermediate_conv_window) != 0:
        return "per-draft conv windows are allocated", None
    return "", (lin, pool)


def engage(worker, batch, commit_lens: torch.Tensor, has_track: bool) -> bool:
    """True: this call takes the KCOMMIT1 path. Static checks run once per worker; the per-call form check is cheap."""
    st = worker.__dict__.get("_dv2_kc1_static")
    if st is None:
        why, ctx = _static(worker)
        st = worker._dv2_kc1_static = (why, ctx)
        if why:
            logger.info("DV2_KCOMMIT1 DECLINED: %s; the stock commit-prep launch runs", why)
        else:
            logger.info("DV2_KCOMMIT1 ENGAGED: the KdaFlow commit records pending from commit_lens; the commit-prep launch is skipped "
                        "(its other outputs are unread under KdaFlow)")
    if st[0]:
        return False
    ok = (not has_track and batch.mamba_track_indices is None and commit_lens.is_cuda and commit_lens.dim() == 1
          and commit_lens.is_contiguous() and commit_lens.dtype in (torch.int32, torch.int64))
    if not ok and not worker.__dict__.get("_dv2_kc1_stock_logged"):
        worker._dv2_kc1_stock_logged = True
        logger.info("DV2_KCOMMIT1 STOCK call: track indices %s, commit_lens %s %s contiguous %s",
                    batch.mamba_track_indices is not None, commit_lens.dtype, tuple(commit_lens.shape), commit_lens.is_contiguous())
    return ok


class Checker:
    """RIG ONLY (CHECK_WORD): compare pending after the KCOMMIT1 record against the stock int32 accept_lens, then restore the stock values."""

    def __init__(self):
        self.calls = 0
        self.bad = None
        self.every = max(1, int(os.environ.get(EVERY_WORD, "50") or 50))
        self.plant = _plant()
        logger.info("DV2_KCOMMIT1 CHECK installed (log every %d calls; plant %s)", self.every, self.plant or "-")
        if self.plant:
            logger.info("DV2_KCOMMIT1 PLANT %s: the record reads commit_lens + 1 (must-fail control)", self.plant)

    def after(self, ctx, bs: int, accept32: torch.Tensor) -> None:
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import record_kda_pending

        lin, pool = ctx
        pending = pool.kda_fold_pending
        slots = lin.forward_metadata.mamba_cache_indices[:bs]
        rows = torch.where(slots >= 0, slots, pending.numel() - 1).to(torch.int64)
        got = pending.index_select(0, rows)
        want = torch.where(slots >= 0, accept32.to(torch.int32), got)
        m = (got != want).sum()
        self.bad = m if self.bad is None else self.bad + m
        record_kda_pending(pending=pending, slots=slots, accept_lens=accept32)  # stock values from here on
        self.calls += 1
        if self.calls % self.every == 0 or self.calls == 1:
            logger.info("DV2_KCOMMIT1 CHECK calls %d mismatch %d bs %d", self.calls, int(self.bad.item()), bs)


def checker(worker):
    if not _flag(CHECK_WORD):
        if os.environ.get(PLANT_WORD, "").strip():
            raise ValueError(f"{PLANT_WORD} needs {CHECK_WORD}=1")
        return None
    c = worker.__dict__.get("_dv2_kc1_checker")
    if c is None:
        c = worker._dv2_kc1_checker = Checker()
    return c
