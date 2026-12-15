# K31PF MBR v1 (K31PF_MLA_BR2; prefill-k PFKG373.20, 12-10 PST, Claude Code; plain ASCII; K3.1 campaign, VR200 internal; default off).
# Balanced registers on the HT prefill sparse-MLA plan: wraps FlashInfer prims_ts mla_decode.select_sparse_mla_profile (the vendored
# 784bfaf5 module that prims_ts.py loads under SGLANG_ENABLE_PRIMS_TS_SM107) so a plan whose policy profile is family '2cta', dtype fp8,
# KV format native, with rows >= MIN_ROWS gets the same profile with balanced_registers=True. Packed prefill plans pass rows = their
# power-of-two capacity (prims_ts._plan_capacity); exact decode / verify plans have rows <= 1,024 and are never touched.
# Evidence: mbr1bh (M, 1 GPU, served PrimsTSSparseMLA + this hook form): bitwise on 16,384 and 32,768 rows; 32,768 rows -52.3 us a call
# capped (-1.06 %), -60.8 us cold (-1.54 %); 16,384 rows inside A/A (-0.35 % capped). Capacities 2,048-8,192 are unmeasured, so the
# default MIN_ROWS is 16,384 (prefill-k's choice; K31PF_MLA_BR2_MIN_ROWS overrides it).
# Env: K31PF_MLA_BR2 = 0 / unset: prims_ts.py does not import this module (nothing changes); 1: on.
#      K31PF_MLA_BR2_MIN_ROWS = smallest plan rows forced (default 16384).  K31PF_MLA_BR2_LOG = per-call proof lines a process (default 3).
# Lines (stderr, each with pid=): 'K31PF MBR engaged v1 ...' at import, 'K31PF MBR hooked ...' when the FlashInfer module is wrapped,
# 'K31PF MBR forced rows=R ...' once per forced plan size, 'K31PF MBR call n=N rows=R cap=C balanced=1 ...' for the first LOG calls
# that run a forced plan. The compile spec carries the flag (MlaDecodeTs.sparse_balanced_registers is in its compile signature), so
# forced plans compile and cache as their own kernels.
import dataclasses
import os
import sys

VERSION = "v1"
_state = {"hooked": False, "forced": {}, "calls": 0, "logged": 0, "min_rows": 16384, "log_n": 3, "md_file": None}


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _int_env(name, default):
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def _hook_flashinfer():
    """Wrap mla_decode.select_sparse_mla_profile once a process (after prims_ts loaded the vendored 784bfaf5 files)."""
    if _state["hooked"]:
        return
    _state["hooked"] = True
    import flashinfer.attention.prims_ts.mla_decode as md

    sel = getattr(md, "select_sparse_mla_profile", None)
    if sel is None:
        _log("K31PF MBR NOT ENGAGED: %s has no select_sparse_mla_profile pid=%d" % (getattr(md, "__file__", "?"), os.getpid()))
        return
    if getattr(sel, "_k31pf_mbr", False):
        return
    min_rows = _state["min_rows"]

    def select_sparse_mla_profile(*args, **kwargs):
        p = sel(*args, **kwargs)
        rows = int(kwargs.get("rows") or 0)
        if (
            rows >= min_rows
            and getattr(p, "family", "") == "2cta"
            and kwargs.get("dtype") == "fp8"
            and kwargs.get("kv_cache_format", "native") == "native"
            and not getattr(p, "balanced_registers", True)
        ):
            p = dataclasses.replace(p, balanced_registers=True)
            n = _state["forced"].get(rows, 0)
            _state["forced"][rows] = n + 1
            if n == 0:
                _log("K31PF MBR forced rows=%d heads=%s qlen=%s cap=%s sms=%s family=2cta balanced_registers=True pid=%d"
                     % (rows, kwargs.get("heads"), kwargs.get("query_length"), kwargs.get("capacity"), kwargs.get("sm_count"),
                        os.getpid()))
        return p

    select_sparse_mla_profile._k31pf_mbr = True
    select_sparse_mla_profile._k31pf_mbr_orig = sel
    md.select_sparse_mla_profile = select_sparse_mla_profile
    _state["md_file"] = getattr(md, "__file__", "?")
    _log("K31PF MBR hooked select_sparse_mla_profile in %s min_rows=%d pid=%d" % (_state["md_file"], min_rows, os.getpid()))


def install(mod):
    """mod = the prims_ts module. Wraps PrimsTSSparseMLA._wrapper (every plan and every forward passes it, the JIT warm-up's
    discovery included): on its first call it loads FlashInfer prims_ts the served way, then hooks the profile policy."""
    cls = mod.PrimsTSSparseMLA
    if getattr(cls, "_k31pf_mbr", False):
        return
    _state["min_rows"] = _int_env("K31PF_MLA_BR2_MIN_ROWS", 16384)
    _state["log_n"] = _int_env("K31PF_MLA_BR2_LOG", 3)
    orig = cls._wrapper
    plan_capacity = mod._plan_capacity

    def _wrapper(self, *, rows, heads, width):
        if not _state["hooked"]:
            mod._flashinfer_prims_ts()
            _hook_flashinfer()
        res = orig(self, rows=rows, heads=heads, width=width)
        if _state["logged"] < _state["log_n"] and _state["forced"]:
            cap = plan_capacity(rows)
            if cap is not None and cap in _state["forced"]:
                _state["calls"] += 1
                _state["logged"] += 1
                _log("K31PF MBR call n=%d rows=%d cap=%d heads=%d width=%d balanced=1 pid=%d"
                     % (_state["calls"], rows, cap, heads, width, os.getpid()))
        return res

    _wrapper._k31pf_mbr_orig = orig
    cls._wrapper = _wrapper
    cls._k31pf_mbr = True
    _log("K31PF MBR engaged %s min_rows=%d log=%d pid=%d" % (VERSION, _state["min_rows"], _state["log_n"], os.getpid()))


def state():
    return dict(_state, forced=dict(_state["forced"]))
