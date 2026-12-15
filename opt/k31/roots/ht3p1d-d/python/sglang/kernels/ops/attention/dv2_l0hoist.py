"""dv2 L0HOIST v0.3 (DV2R303.2, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until its smoke and bundle arm) = v0.2e (0afe16dc) plus
a module keep list (_KEEP), so that a CUDA-graph capture never frees a tensor that an eager forward made and record_stream-ed:
  - fork() outside a capture: _KEEP is cleared before the new preps (the previous eager preps are freed here, eagerly, after their
    cache entries are replaced), and after record_stream(cur) the new eager preps (loc32, window indices, counts) are appended.
  - fork() inside a capture: _KEEP is left alone, so the eager preps that the capture's cache replacement drops stay referenced.
Why (M, l0hdiag2 + l0hrepro2, 12-04): the capture's fork replaced the backend caches, freeing the eager preps inside the capture; their
record_stream use deferred the free; the first RNG op of the capture (d1b_rollout.prepare noise.exponential_) creates the per-capture
generator state with a malloc on the default stream outside the capture context; that malloc runs process_events, which records and
queries events on the capturing stream -> cudaErrorCapturedEvent (907) -> capture invalidated. l0hrepro2 arm FK (keep list) PASS.
No compute change: the same functions on the same inputs; only the lifetime of the eager prep tensors changes (at most the last
eager fork's three small int32 tensors stay alive until the next eager fork). TEST_NO_KEEP (unit plant only) restores v0.2e.
v0.2e docstring follows.
dv2 L0HOIST v0.2e (DV2R233.30, 12-04 PST, Claude Code; VR200 internal; DIAGNOSTIC build, RIG ONLY; never served) = v0.2d plus two
diagnostic words (defaults keep v0.2d's behaviour), for the l0hdiag2 boots only:
  SGLANG_DV2_L0HOIST_FORKEV=1: fork / join through two persistent torch.cuda.Event objects per device (record on the producer, wait on
    the consumer) instead of Stream.wait_stream's fresh event per call.
  SGLANG_DV2_L0HOIST_PREALLOC=1: the int32 KV write locations are allocated on the current stream before the fork and the side stream
    only copies into them (loc32.copy_(loc), the same bytes as loc.to(int32)), so the side stream allocates nothing.
v0.2d docstring follows.
dv2 L0HOIST v0.2d (DV2R233.29, 12-04 PST, Claude Code; VR200 internal; DIAGNOSTIC build of v0.2, RIG ONLY; never served).
v0.2d = v0.2 (548a842f) plus two env words that default to v0.2's behaviour, for the l0hdiag boots only:
  SGLANG_DV2_L0HOIST_SIDE=pool|own|inline (default pool = v0.2: torch.cuda.Stream(priority=-1), a stream from torch's pool);
    own = a dedicated non-blocking stream made with cudaStreamCreateWithPriority (cuda.bindings), wrapped as torch ExternalStream;
    inline = no side stream: the same two preps run on the current stream at the forward's start (no join).
  SGLANG_DV2_L0HOIST_PEEK=1 (default 0): cudaPeekAtLastError (every libcudart loaded in the process, from /proc/self/maps) at fork
    entry / exit, join and finish; and, from the first fork made while the current stream is capturing, a sys.setprofile hook that
    peeks after every Python return / C call return on this thread until the first nonzero code, then prints that call, the code and
    the stack once and removes itself (cap 5,000,000 events). Peek never clears the error.
Why: l0hsmk2 attempt 2 (gpool hecate 20261204-132226-dv2-l0hsmk2-6c0c): the v0.2 ON boot died in the first draft graph capture
(bs 64) with cudaErrorCapturedEvent raised at d1b_rollout.prepare's noise.exponential_ (a sticky error from an earlier unchecked
runtime call); the OFF boot captured every shape.

v0.2 docstring follows.
SGLANG_DV2_L0HOIST=1 (default 0; draft runner only): the draft forward's two per-forward index preps run on a side stream
at the forward's start, beside the embed / norms / projections, instead of serially in front of their first consumer:
  - ROPEKV's int32 KV write locations (dv2_ropekv.loc_int32's cast of forward_batch.out_cache_loc), stored in the backend's
    loc cache as (forward_batch, -1, loc, loc32) so layer 0 hits it;
  - the first sliding layer L's window indices / counts (TRTLLMMLABackend._window_sparse_indices), stored in the backend's
    window cache as (forward_batch, L - 1, indices, counts) so layer L hits it.
Same functions on the same inputs, so the bytes are identical. The first cache hit (loc_int32 or _window_sparse_indices)
joins the side stream; finish() joins it at the forward's end when no consumer did (graph capture needs the join).
"""

import ctypes
import os
import sys
import traceback

import torch

_WORD = os.environ.get("SGLANG_DV2_L0HOIST", "0").strip()
if _WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_DV2_L0HOIST must be 0 or 1, got {_WORD!r}")
ENABLED = _WORD == "1"
SIDE_MODE = os.environ.get("SGLANG_DV2_L0HOIST_SIDE", "pool").strip()
if SIDE_MODE not in ("pool", "own", "inline"):
    raise ValueError(f"SGLANG_DV2_L0HOIST_SIDE must be pool, own or inline, got {SIDE_MODE!r}")
PEEK = os.environ.get("SGLANG_DV2_L0HOIST_PEEK", "0").strip() == "1"
FORKEV = os.environ.get("SGLANG_DV2_L0HOIST_FORKEV", "0").strip() == "1"
PREALLOC = os.environ.get("SGLANG_DV2_L0HOIST_PREALLOC", "0").strip() == "1"
_EV = {}
# v0.3: eager (non-capture) prep tensors that carry a record_stream use, held until the next eager fork.
_KEEP = []

_SIDE = {}
_SEEN = set()
# Test hooks (unit only): spin cycles on the side stream before the hoisted work; a planted no-op consumer join.
TEST_SIDE_DELAY_CYCLES = 0
TEST_SKIP_CONSUMER_JOIN = False
TEST_NO_KEEP = False  # v0.3 unit plant: True = v0.2e lifetime (no keep list)


def say(tag: str, msg: str) -> None:
    """Path proof: one line per (tag, message head) and process."""
    key = (tag, msg.split(" ")[0])
    if key in _SEEN:
        return
    _SEEN.add(key)
    print(f"DV2_L0HOIST {tag} v0.3 {msg} pid={os.getpid()}", flush=True)


# ---- diagnostic peek (SGLANG_DV2_L0HOIST_PEEK=1) ----
_RT = None
_PROF = {"on": False, "n": 0, "found": False}
_PROF_CAP = 5_000_000


def _runtimes():
    global _RT
    if _RT is None:
        libs = []
        try:
            paths = []
            with open("/proc/self/maps") as f:
                for line in f:
                    parts = line.split()
                    p = parts[-1] if len(parts) >= 6 else ""
                    if "libcudart.so" in p and p not in paths:
                        paths.append(p)
            for p in paths:
                fn = ctypes.CDLL(p).cudaPeekAtLastError
                fn.restype = ctypes.c_int
                fn.argtypes = []
                libs.append((os.path.basename(p), fn))
        except Exception as e:  # diagnostic only
            print(f"DV2_L0HOIST PEEKLIB v0.2d error {type(e).__name__}: {e} pid={os.getpid()}", flush=True)
        _RT = libs
        print(f"DV2_L0HOIST PEEKLIB v0.2d libs={[n for n, _ in libs]} pid={os.getpid()}", flush=True)
    return _RT


def _peek():
    """Nonzero (lib, code) pairs; empty when every loaded runtime reports cudaSuccess."""
    return [(n, c) for n, c in ((n, fn()) for n, fn in _runtimes()) if c != 0]


def peek(site: str) -> None:
    if not PEEK:
        return
    bad = _peek()
    if bad:
        key = ("PEEK", site)
        if key not in _SEEN:
            _SEEN.add(key)
            stack = "".join(traceback.format_stack(limit=14))
            print(f"DV2_L0HOIST PEEK v0.2d at={site} err={bad} pid={os.getpid()}\n{stack}", flush=True)


def _prof(frame, event, arg):
    if event not in ("return", "c_return", "c_exception"):
        return
    _PROF["n"] += 1
    bad = _peek()
    if bad or _PROF["n"] >= _PROF_CAP:
        sys.setprofile(None)
        _PROF["on"] = False
        if bad:
            _PROF["found"] = True
            if event == "return":
                what = "<python return>"
            else:
                what = getattr(arg, "__qualname__", None) or getattr(arg, "__name__", None) or repr(arg)[:80]
            stack = "".join(traceback.format_stack(frame, limit=24))
            print(
                f"DV2_L0HOIST CULPRIT v0.2d err={bad} event={event} call={what} in {frame.f_code.co_name} "
                f"{frame.f_code.co_filename}:{frame.f_lineno} after_events={_PROF['n']} pid={os.getpid()}\n{stack}",
                flush=True,
            )
        else:
            print(f"DV2_L0HOIST CULPRIT v0.2d none in {_PROF['n']} events (cap) pid={os.getpid()}", flush=True)


def _arm_profile() -> None:
    if PEEK and not _PROF["on"] and not _PROF["found"] and _PROF["n"] < _PROF_CAP:
        if torch.cuda.is_current_stream_capturing():
            _PROF["on"] = True
            sys.setprofile(_prof)
            say("PROFILE", "armed at the first capturing fork")


# ---- side stream ----
def _own_stream(device: torch.device) -> torch.cuda.Stream:
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:  # older cuda-python
        from cuda import cudart
    with torch.cuda.device(device):
        err, _least, greatest = cudart.cudaDeviceGetStreamPriorityRange()
        if int(err) != 0:
            raise RuntimeError(f"cudaDeviceGetStreamPriorityRange {err}")
        err, handle = cudart.cudaStreamCreateWithPriority(cudart.cudaStreamNonBlocking, greatest)
        if int(err) != 0:
            raise RuntimeError(f"cudaStreamCreateWithPriority {err}")
    s = torch.cuda.ExternalStream(int(handle), device=device)
    say("OWNSTREAM", f"handle=0x{int(handle):x} priority={greatest}")
    return s


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    s = _SIDE.get(device)
    if s is None:
        s = _SIDE[device] = _own_stream(device) if SIDE_MODE == "own" else torch.cuda.Stream(device=device, priority=-1)
        say("SIDESTREAM", f"mode={SIDE_MODE} handle=0x{int(s.cuda_stream):x}")
    return s


def _events(device: torch.device):
    """FORKEV: the (fork, join) event pair of this device, created once (lazily created by torch on first record)."""
    ev = _EV.get(device)
    if ev is None:
        ev = _EV[device] = (torch.cuda.Event(), torch.cuda.Event())
        say("FORKEV", "persistent fork / join events")
    return ev


def _first_sliding_attn(model):
    """The first draft layer's absorbed-MLA RadixAttention with a sliding window, or None (cached on the model)."""
    hit = getattr(model, "_dv2_l0hoist_first", None)
    if hit is not None:
        return hit[0]
    attn = None
    for layer in getattr(model, "layers", ()):
        a = getattr(getattr(layer, "self_attn", None), "attn_mqa", None)
        if a is not None and getattr(a, "sliding_window_size", -1) >= 0:
            attn = a
            break
    model._dv2_l0hoist_first = (attn,)
    return attn


def _join(owner, at: str) -> None:
    side = getattr(owner, "_dv2_l0hoist_join", None)
    if side is None:
        return
    peek(f"join_{at}_in")
    owner._dv2_l0hoist_join = None
    if FORKEV:
        cur = torch.cuda.current_stream()
        ev = _events(cur.device)[1]
        ev.record(side)
        cur.wait_event(ev)
    else:
        torch.cuda.current_stream().wait_stream(side)
    say("JOIN", f"at={at}")
    peek(f"join_{at}_out")


def join(owner, at: str) -> None:
    """Consumer join (the loc_int32 / _window_sparse_indices cache-hit paths): the main stream waits for the side stream."""
    if TEST_SKIP_CONSUMER_JOIN:
        return
    _join(owner, at)


def finish(owner) -> None:
    """Forward end: join the side stream if no consumer did (a capture must not end with unjoined side work)."""
    peek("finish")
    if owner is not None:
        _join(owner, "finish")


def fork(model, forward_batch):
    """Hoist both preps onto the side stream; returns the backend to pass to finish(), or None (nothing hoisted)."""
    peek("fork_in")
    _arm_profile()
    be, src = None, "none"
    try:
        from sglang.srt.model_executor import forward_context as _fc

        if _fc.has_forward_context():
            be, src = _fc.get_forward_context().attn_backend, "ctx"
    except ImportError:
        pass
    if be is None:
        be, src = getattr(forward_batch, "attn_backend", None), "fb"
    window_ok = getattr(be, "_dv2_l0hoist_window_ok", None)
    if window_ok is None or not getattr(be, "is_draft_runner", False):
        say("DECLINE", f"backend={type(be).__name__} src={src}")
        return None
    if getattr(be, "_dv2_l0hoist_join", None) is not None:
        _join(be, "stale")  # an earlier forward's side work that nothing joined (an exception left it)
    from sglang.kernels.ops.attention import dv2_ropekv as _rk

    loc = forward_batch.out_cache_loc
    do_loc = bool(_rk.ENABLED and loc is not None and loc.is_cuda and loc.dtype != torch.int32)
    attn = _first_sliding_attn(model)
    do_win = bool(attn is not None and window_ok(forward_batch))
    if not (do_loc or do_win):
        say("DECLINE", f"nothing loc_word={int(_rk.ENABLED)} sliding={int(attn is not None)}")
        return None
    cur = torch.cuda.current_stream()
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and not TEST_NO_KEEP:
        _KEEP.clear()  # v0.3: release the previous eager preps outside any capture
    made = []
    if SIDE_MODE == "inline":
        if do_loc:
            loc32 = loc.to(torch.int32)
            be._dv2_ropekv_loc = (forward_batch, -1, loc, loc32)
        if do_win:
            be._window_index_cache = None
            indices, counts = be._window_sparse_indices(attn, forward_batch)
            be._window_index_cache = (forward_batch, attn.layer_id - 1, indices, counts)
        be._dv2_l0hoist_join = None
        say("ENGAGED", f"loc={int(do_loc)} win={int(do_win)} side=inline rows={forward_batch.positions.shape[0]} src={src}")
        peek("fork_out")
        return be
    side = _side_stream(cur.device)
    pre32 = torch.empty(loc.shape, dtype=torch.int32, device=loc.device) if (do_loc and PREALLOC) else None
    if FORKEV:
        ev = _events(cur.device)[0]
        ev.record(cur)
        side.wait_event(ev)
    else:
        side.wait_stream(cur)
    with torch.cuda.stream(side):
        if TEST_SIDE_DELAY_CYCLES:
            torch.cuda._sleep(TEST_SIDE_DELAY_CYCLES)
        if do_loc:
            loc32 = pre32.copy_(loc) if pre32 is not None else loc.to(torch.int32)
            be._dv2_ropekv_loc = (forward_batch, -1, loc, loc32)
            made.append(loc32)
        if do_win:
            be._window_index_cache = None
            indices, counts = be._window_sparse_indices(attn, forward_batch)
            be._window_index_cache = (forward_batch, attn.layer_id - 1, indices, counts)
            made += [indices, counts]
    if not capturing:
        for t in made:
            t.record_stream(cur)
        if not TEST_NO_KEEP:
            _KEEP.extend(made)  # v0.3: a later capture's cache replacement must not free these inside the capture
    be._dv2_l0hoist_join = side
    say(
        "ENGAGED",
        f"loc={int(do_loc)} win={int(do_win)} first_sliding={attn.layer_id if attn is not None else -1} "
        f"rows={forward_batch.positions.shape[0]} src={src} side={SIDE_MODE} forkev={int(FORKEV)} prealloc={int(PREALLOC)} "
        f"capturing={int(capturing)} keep={len(_KEEP)}",
    )
    peek("fork_out")
    return be
