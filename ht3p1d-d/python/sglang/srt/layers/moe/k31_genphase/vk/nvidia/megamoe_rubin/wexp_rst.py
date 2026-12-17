# wexp RST probe host dumper (wexp WEXPR169.1, 12-03 PST, Claude Code; VR200 internal; RIG ONLY, never served; plain ASCII).
# v0.4 (wexp WEXPR215.2, 12-03 PST): each window dump also copies the session's served EP-balance ring (megamoe_rubin/ep_balance.py,
# session._ep_balance_ring.buffer: int32 [EPBAL_SLOTS * EPBAL_SLOT_WORDS]; the genphase helper writes this rank's per-local-expert token
# counts of one call in 64 with a %globaltimer stamp; call id = tail epoch + 1, the same counter the mega stamps use) in the same
# snapshot, saved as npz key 'epbal' (meta epbal / epbal_tag / epbal_words). Host-only: no kernel, layout or session change; a session
# without the ring dumps as v0.3 (meta epbal 0). Nothing else changed.
# v0.3 (wexp WEXPR206.1, 12-03 PST; LEAD_ANSWER wexp 16:09:06): synchronized windows. The kernels (apply_rst.py v0.3) write stamps only
# for launch indices i with (i mod PERIOD) >= PERIOD - RING, so the rings hold window m = launches [m*PERIOD - RING, m*PERIOD) and
# nothing overwrites them before (m+1)*PERIOD - RING. This dumper polls the two launch counters (mega tail epoch, reduce ticket) and
# copies window m once both counters passed m*PERIOD + GUARD: every rank dumps the same launch indices (v0.2 dumped on a timer, so
# ranks' rings held different launches: at most 4 of 16 shared an epoch in R24P22, M). A window that started before this process saw
# <DIR>/ON is skipped (all launches of a dumped window ran inside the window the kit opened); a window whose next one may already have
# started writing when the copy ended is dropped (WINDOW_TORN); the next window is taken instead (WINDOW_MISSED is logged).
# v0.2 (wexp WEXPR170.1, 12-03 PST): the dumper thread sets its own CUDA stream-capture interaction mode to thread-local before its
# first CUDA call (_thread_local_capture), so its event sync neither fails nor invalidates a graph capture that another thread
# starts in the global mode (rstsmk 12-03 07:32: DV2_AUXEARLY's lazy batch-56 capture died on 2 of 4 ranks under v0.1).
"""Host side of the wexp RST probe: per-CTA stamps of the GenPhase MegaMoE kernel and its standalone top-k reduce.

Words (environment, read once per process):
  SGLANG_K31_WEXP_RST=1        compile the stamp code into the mega kernel and the E2a reduce (default off: the kernel name,
                               workspace and traced code are unchanged, and this module is never imported).
  SGLANG_K31_WEXP_RST_DIR      shared directory for the dumps (unset: stamps are written on the GPU but never copied out).
  SGLANG_K31_WEXP_RST_RANKS    'all' (default) or a comma list of EP ranks that dump.
  SGLANG_K31_WEXP_RST_PERIOD   window period in launches (power of 2, default 16384; the kernel reads the same word; register() gets
                               the kernel's value and this module uses that one).
  SGLANG_K31_WEXP_RST_MAX      windows dumped per session (default 12).
  SGLANG_K31_WEXP_RST_POLL     seconds between counter polls while <DIR>/ON exists (default 0.05).
  SGLANG_K31_WEXP_RST_RING / _MAXC  ring launches (default 128) / reduce CTAs a launch (default cap 2048); read by the kernel.
Window: the dumper thread issues no CUDA work at all until the file <DIR>/ON exists. While it exists, each poll copies the two
4-byte counters of every session (an asynchronous device-to-host copy on the dumper's own stream); when a window is complete it
copies the rings and writes <DIR>/rst_r<rank>_<tag>_w<window>.npz (a .tmp name, then renamed) holding only the window's rows, with
meta window / lo / hi / period / on_epoch / counters before and after the copy. ON removed: the next ON re-arms (new on_epoch).
A dump error is logged once ('K31 WEXP_RST DUMP_FAILED') and stops this process's dumps; it never raises into the server.
Graph captures: the server can capture CUDA graphs at any time (DV2_AUXEARLY captures per new batch size, in the global mode),
so the dumper thread runs in the thread-local capture mode (v0.2); 'K31 WEXP_RST CAPTURE_MODE thread_local' is logged once.
"""
import json
import os
import sys
import threading
import time

import numpy as np

from . import wexp_rst_layout as L

VERSION = "v0.4"
GUARD = 4  # launches past m * period before window m is copied (its last launch's end stamps are written by then)
_lock = threading.Lock()
_entries = {}
_thread = None
_snapshot_fn = None  # tests inject a numpy snapshot fn(e, keys) (no torch on the test host)
_KEYS = ("mega", "reduce", "ctr", "epoch")
_CTRS = ("ctr", "epoch")
_tls = threading.local()


def _env(name, default):
    return os.environ.get(name, default)


def _log(msg):
    print(f"K31 WEXP_RST {msg}", file=sys.stderr, flush=True)


def rank_selected(rank) -> bool:
    sel = _env("SGLANG_K31_WEXP_RST_RANKS", "all").strip()
    return sel == "all" or str(int(rank)) in [s.strip() for s in sel.split(",")]


def register(session, *, tag, rank, world, experts, mega, reduce, ctr, epoch, ring, ncta, maxc, device, period=0):
    """Called by RubinMegaMoeSession.carve (word on only). The views are byte slices of the session's local workspace."""
    d = _env("SGLANG_K31_WEXP_RST_DIR", "")
    period = int(period)
    ok_period = period >= 4 * int(ring) and (period & (period - 1)) == 0
    epb = getattr(session, "_ep_balance_ring", None)  # v0.4: served EP-balance ring of this session (None: dumps as v0.3)
    e = dict(tag=str(tag), rank=int(rank), world=int(world), experts=int(experts), mega=mega, reduce=reduce, ctr=ctr,
             epoch=epoch, ring=int(ring), ncta=int(ncta), maxc=int(maxc), period=period, device=device, host=None, stream=None,
             on_epoch=None, last_m=0, windows=0, epbal=getattr(epb, "buffer", None), epbal_tag=str(getattr(epb, "tag", "-")))
    with _lock:
        _entries[id(session)] = e
    sel = rank_selected(rank) and bool(d) and ok_period
    _log(f"ENGAGED {VERSION} rank={rank} tag={tag} ring={ring} period={period} ncta={ncta} maxc={maxc} world={world} "
         f"experts={experts} dir={d or '-'} dumps={int(sel)} epbal={0 if e['epbal'] is None else int(e['epbal'].numel() if hasattr(e['epbal'], 'numel') else np.asarray(e['epbal']).size)}" + ("" if ok_period else " PERIOD_BAD (no dumps)"))
    if sel:
        _start(d)


def unregister(session):
    with _lock:
        _entries.pop(id(session), None)


def _start(d):
    global _thread
    with _lock:
        if _thread is not None:
            return
        _thread = threading.Thread(target=_loop, args=(d,), name="wexp-rst-dumper", daemon=True)
        _thread.start()


def _loop(d):
    poll = float(_env("SGLANG_K31_WEXP_RST_POLL", "0.05"))
    state = {"dumps": 0, "failed": False}
    while not state["failed"]:
        time.sleep(poll)
        loop_once(d, state)
    _log(f"DUMPER_END dumps={state['dumps']} failed={int(state['failed'])}")


def _counters(e):
    s = _snapshot(e, _CTRS)
    return int(np.asarray(s["epoch"]).view(np.int32)[0]), int(np.asarray(s["ctr"]).view(np.int32)[0])


def loop_once(d, state) -> int:
    """One poll; returns the number of windows dumped. Never raises."""
    cap = int(_env("SGLANG_K31_WEXP_RST_MAX", "12"))
    with _lock:
        entries = list(_entries.values())
    if not os.path.exists(os.path.join(d, "ON")):
        for e in entries:
            e["on_epoch"] = None  # the next ON re-arms
        return 0
    n = 0
    try:
        for e in entries:
            if e["windows"] >= cap or e["period"] <= 0:
                continue
            ep, tk = _counters(e)
            if e["on_epoch"] is None:
                e["on_epoch"] = min(ep, tk)
                _log(f"ARMED rank={e['rank']} tag={e['tag']} epoch={ep} ticket={tk} period={e['period']}")
                continue
            P, ring = e["period"], e["ring"]
            m = (min(ep, tk) - GUARD) // P
            lo, hi = L.window_bounds(m, P, ring)
            if m <= e["last_m"] or lo < e["on_epoch"]:
                continue
            if max(ep, tk) >= (m + 1) * P - ring:
                _log(f"WINDOW_MISSED rank={e['rank']} tag={e['tag']} window={m} epoch={ep} ticket={tk}")
                e["last_m"] = m
                continue
            if _dump(d, e, m, lo, hi, ep, tk):
                n += 1
                state["dumps"] += 1
    except Exception as exc:  # noqa: BLE001 - a probe must never take the server down
        state["failed"] = True
        _log(f"DUMP_FAILED {type(exc).__name__}: {exc}")
    return n


def _snapshot(e, keys=_KEYS):
    if _snapshot_fn is not None:
        return _snapshot_fn(e, keys)
    import torch

    with torch.cuda.device(e["device"]):
        _thread_local_capture()
        if e["stream"] is None:
            e["stream"] = torch.cuda.Stream(device=e["device"])
            e["host"] = {k: torch.empty(e[k].numel(), dtype=torch.uint8, pin_memory=True) for k in _KEYS}
            if e["epbal"] is not None:  # v0.4
                e["host"]["epbal"] = torch.empty(e["epbal"].numel(), dtype=e["epbal"].dtype, pin_memory=True)
        ev = torch.cuda.Event()
        with torch.cuda.stream(e["stream"]):
            for k in keys:
                e["host"][k].copy_(e[k], non_blocking=True)
            ev.record(e["stream"])
        ev.synchronize()
        return {k: e["host"][k].numpy().copy() for k in keys}


def _thread_local_capture():
    """Once per thread, before any other CUDA call of this thread: CUDA stream-capture mode thread-local (cudaStreamCaptureMode
    ThreadLocal = 1). In the default global mode, a potentially unsafe call here (cuEventSynchronize, a pinned allocation) while
    any other thread captures a graph in the global mode is refused and invalidates that capture."""
    if getattr(_tls, "mode_set", False):
        return
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart
    err, old = cudart.cudaThreadExchangeStreamCaptureMode(cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal)
    if int(err) != 0:
        raise RuntimeError(f"cudaThreadExchangeStreamCaptureMode failed: {err}")
    _tls.mode_set = True
    _log(f"CAPTURE_MODE thread_local (was {int(old)}) thread={threading.current_thread().name}")


def _dump(d, e, m, lo, hi, ep0, tk0) -> bool:
    t0 = time.time()
    snap = _snapshot(e, _KEYS + (("epbal",) if e.get("epbal") is not None else ()))
    ep1 = int(np.asarray(snap["epoch"]).view(np.int32)[0])
    tk1 = int(np.asarray(snap["ctr"]).view(np.int32)[0])
    e["last_m"] = m
    if max(ep1, tk1) >= (m + 1) * e["period"] - e["ring"]:
        _log(f"WINDOW_TORN rank={e['rank']} tag={e['tag']} window={m} epoch_after={ep1} ticket_after={tk1} (dropped)")
        return False
    mega = L.as_records(snap["mega"])
    red = L.as_records(snap["reduce"])
    mi = mega[:, 0].astype(np.int64) - 1
    ri = red[:, 0].astype(np.int64) - 1
    mega = mega[L.written(mega) & (mi >= lo) & (mi < hi)]
    red = red[L.written(red) & (ri >= lo) & (ri < hi)]
    meta = dict(version=VERSION, tag=e["tag"], rank=e["rank"], world=e["world"], experts=e["experts"], ring=e["ring"],
                ncta=e["ncta"], maxc=e["maxc"], period=e["period"], window=int(m), lo=int(lo), hi=int(hi),
                on_epoch=int(e["on_epoch"]), seq=int(e["windows"]), host_time=t0, pid=os.getpid(), epoch=int(ep0), ticket=int(tk0),
                epoch_after=ep1, ticket_after=tk1, epbal=int("epbal" in snap), epbal_tag=e.get("epbal_tag", "-"))
    arrays = dict(mega=mega, reduce=red, meta=np.frombuffer(json.dumps(meta if "epbal" not in snap else dict(
        meta, epbal_words=int(np.asarray(snap["epbal"]).view(np.int32).size))).encode(), dtype=np.uint8))
    if "epbal" in snap:
        arrays["epbal"] = np.ascontiguousarray(np.asarray(snap["epbal"])).view(np.int32).ravel()
    base = os.path.join(d, f"rst_r{e['rank']:02d}_{e['tag']}_w{m:06d}")
    np.savez(base + ".tmp.npz", **arrays)
    os.replace(base + ".tmp.npz", base + ".npz")
    if e["windows"] == 0 or e["windows"] % 4 == 0:
        _log(f"DUMP rank={e['rank']} tag={e['tag']} window={m} lo={lo} hi={hi} mega_rows={len(mega)} reduce_rows={len(red)} "
             f"epoch={ep0}->{ep1} ticket={tk0}->{tk1} epbal={int('epbal' in snap)} s={time.time() - t0:.3f}")
    e["windows"] += 1
    return True
