"""dv2 CKGAP v0.4 (v0.1 DV2R337.6, v0.2 DV2R337.7 rank, v0.3 DV2R339.2 allocation line + df field, v0.4 DV2R340.2 file toggle;
12-06 PST, Claude Code; VR200 internal; RIG ONLY / DIAGNOSTIC; default off; plain ASCII).

H-LAND-WAW outcome control for a 1 P + 1 D rig whose P and D have the same attention TP width, no DCP and no PP.
The stock --disaggregation-enable-kv-checksum cannot serve here: it applies ONE state index vector (the KDA slot) to
every state buffer, while K3.1 transfers several state types with their own indices (checksum.py l.120-125 vs
decode.py l.1823-1844), so it would compare unrelated bytes.

CKGAP digests what the transfer pairs: the P's source pages / state rows and the D's destination pages / state rows,
taken from the very index lists the two sides hand to the transfer (P: sender.send(page_indices, state_indices);
D: kv_receiver.send_metadata(page_indices, metadata_index, state_indices)).

Words (environment):
  K31_DV2_CKGAP=1               P and D: one digest line per request and rank (below).
  K31_DV2_GAPSLEEP_FILE=<path>  D only (must-fail twin): while <path> exists, a GPU sleep of K31_DV2_GAPSLEEP_MS
  K31_DV2_GAPSLEEP_MS=<ms>      (default 40) is queued on the forward stream before every batch launch. It delays
                                batch N+1's writes, so a landing into a slot freed in N beats them.
  K31_DV2_CKGAP_SEC=<s>         summary period (default 60).
  K31_DV2_CKGAP_FILE=<path>     v0.4, P and D: digest only while <path> exists (unset: always, as v0.3). With the file absent
                                the hooks stay installed but take no torch.cuda.synchronize(), print no line and copy no index;
                                each costs one cached flag read. A P request latches the toggle at its first chunk (no partial
                                page list); a request whose file vanished before its last chunk (P) or its admission (D) is
                                dropped without a sync. The file is stat'ed at most once per K31_DV2_CKGAP_FILE_SEC (default 0.5 s)
                                per process, so remove it at least 1 s before a scored window and put it on node-local storage
                                (/dev/shm) on every node that runs a P or D.

Where the digest is taken:
  P: right after _send_kv_chunk(last chunk) returned, after torch.cuda.synchronize() (the prefill forward that wrote
     the bytes is complete; the P frees nothing before the transfer completes). Pages = every page this request
     sent in all its chunks, in send order.
  D: when the landed request leaves the waiting queue for its first batch (_get_new_prebuilt_batch returned it),
     after torch.cuda.synchronize(), so every forward queued before that point (the stale batch N+1 included) has
     finished. That is the state the request's first forward reads.

Lines (stdout, flushed):
  DV2_CKGAP ARMED v0.3 role=<P|D> r=<tp_rank> sleep_file=<path|-> sleep_ms=<ms> cyc_per_ms=<n|-> ...
  DV2_CKGAP <P|D> t=<epoch> room=<room> r=<tp_rank> np=<pages> slp=<0|1> df=<0|1> g=<name>:<hex8>,...
      df (v0.3, D only; P prints 0): the DFREE toggle file K31_DV2_DFREE_FILE existed at admission.
  DV2_CKGAP A t=<epoch> room=<room> r=<tp_rank> np=<pages>   (v0.3, D: when the D sends its destination indices to the P, i.e. right
      after it allocated them; the reader takes P t - A t as the allocation-to-send-done witness)
      names: K (target KV pages), DK (draft KV pages), <STATE>.<j> (buffer j of state type STATE, e.g. MAMBA.3).
  DV2_CKGAP SUM role=<P|D> r=<rank> lines=<n> err=<n> sleeps=<n> pend=<n>
  DV2_CKGAP ERROR <where> <exception>   (the counter disables itself; the server's own call always runs)
Every hook is per rank and issues no collective, so it cannot desync the TP ranks.
"""
import os
import sys
import time

ENABLED = os.environ.get("K31_DV2_CKGAP", "0") == "1"
VERSION = "v0.4"
S_DF = [""]  # v0.3: the DFREE toggle file (D only)


class _S:
    pass


S = _S()
S.on = False
S.role = "-"
S.rank = -1
S.lines = 0
S.err = 0
S.sleeps = 0
S.sleep_file = ""
S.sleep_ms = 40.0
S.cyc_per_ms = None
S.stream = None
S.period = 60.0
S.last = 0.0
S.out = None
S.kv_args = None
S.adler = None
S.torch = None
S.np = None
S.ck_file = ""    # v0.4 toggle file ("" = always on)
S.ck_ttl = 0.5    # v0.4 seconds between stats of the toggle file
S.ck_t = None     # v0.4 monotonic time of the last stat (None = never)
S.ck_v = False    # v0.4 the cached result of the last stat


def _ck_on():
    """v0.4: True while digests are wanted. No file named -> always True (v0.3 behaviour)."""
    f = S.ck_file
    if not f:
        return True
    now = time.monotonic()
    if S.ck_t is None or now - S.ck_t >= S.ck_ttl:
        S.ck_t = now
        S.ck_v = os.path.exists(f)
    return S.ck_v


def _emit(msg):
    out = S.out if S.out is not None else sys.stdout
    try:
        out.write(msg + "\n")
        out.flush()
    except Exception:
        pass


def _fail(where, exc):
    if S.on:
        _emit("DV2_CKGAP ERROR %s %s: %s" % (where, type(exc).__name__, str(exc)[:200]))
    S.on = False
    S.err += 1


def _flat_int64(x):
    """Index payload -> flat list of ints (numpy array, list, tuple, nested, torch tensor)."""
    t = S.torch
    if t is not None and isinstance(x, t.Tensor):
        return [int(v) for v in x.detach().reshape(-1).to("cpu").tolist()]
    np = S.np
    if np is not None and isinstance(x, np.ndarray):
        return [int(v) for v in x.reshape(-1).tolist()]
    if isinstance(x, (list, tuple)):
        res = []
        for v in x:
            res.extend(_flat_int64(v))
        return res
    return [int(x)]


def _idx(lst):
    """Flat int list -> contiguous int64 index tensor on this rank's current GPU (adler32_strided_checksum input)."""
    return S.torch.tensor(lst, dtype=S.torch.int64, device="cuda").contiguous()


def _digest_groups(page_list, state_indices):
    """[(name, hex8)] for every buffer group, from this rank's kv_args and the given indices."""
    ka = S.kv_args
    out = []
    ptrs = list(ka.kv_data_ptrs)
    lens = list(ka.kv_item_lens)
    nd = int(getattr(ka, "num_draft_entries", 0) or 0)
    nt = len(ptrs) - nd
    pages = [int(p) for p in page_list]
    ti = _idx(pages) if pages else None
    for name, lo, hi in (("K", 0, nt), ("DK", nt, len(ptrs))):
        if hi > lo and pages:
            out.append((name, S.adler(ptrs[lo:hi], lens[lo:hi], [ti] * (hi - lo))))
    sts = list(getattr(ka, "state_types", None) or [])
    sptrs = list(getattr(ka, "state_data_ptrs", None) or [])
    slens = list(getattr(ka, "state_item_lens", None) or [])
    if state_indices is None:
        return out
    for i, st in enumerate(sts):
        if i >= len(state_indices) or state_indices[i] is None or i >= len(sptrs):
            continue
        rows = _flat_int64(state_indices[i])
        if not rows:
            continue
        stn = getattr(st, "name", str(st))
        tr = _idx(rows)
        for j, (p, ln) in enumerate(zip(sptrs[i], slens[i])):
            out.append(("%s.%d" % (stn, j), S.adler([p], [ln], [tr])))
    return out


def _line(role, room, npages, groups, slp, df=0):
    S.lines += 1
    g = ",".join("%s:%08x" % (n, int(v) & 0xFFFFFFFF) for n, v in groups)
    _emit("DV2_CKGAP %s t=%.3f room=%s r=%d np=%d slp=%d df=%d g=%s" % (role, time.time(), room, S.rank, npages, slp, df, g))


def _df_on():
    return bool(S_DF[0]) and os.path.exists(S_DF[0])


def _maybe_sum():
    now = time.time()
    if now - S.last >= S.period:
        S.last = now
        _emit("DV2_CKGAP SUM role=%s r=%d lines=%d err=%d sleeps=%d" % (S.role, S.rank, S.lines, S.err, S.sleeps))


def _sleep_on():
    return bool(S.sleep_file) and os.path.exists(S.sleep_file)


# ---------------- P side ----------------

def _p_wrap(orig):
    def _send_kv_chunk(req, *a, **kw):
        if not S.on:
            return orig(req, *a, **kw)
        snd = getattr(req, "disagg_kv_sender", None)
        if snd is None:
            return orig(req, *a, **kw)
        latch = getattr(req, "_dv2ck_latch", None)
        if latch is None:  # v0.4: the toggle is read once per request, at its first chunk
            latch = _ck_on()
            try:
                req._dv2ck_latch = latch
            except Exception:
                latch = False
        if not latch:
            return orig(req, *a, **kw)
        calls = []
        had = "send" in getattr(snd, "__dict__", {})
        osend = snd.send

        def cap(page_indices, state_indices=None, *aa, **kk):
            calls.append((page_indices, state_indices))
            return osend(page_indices, state_indices, *aa, **kk)

        try:
            snd.send = cap
        except Exception as e:  # cannot hook this sender: run unhooked
            _fail("p_hook", e)
            return orig(req, *a, **kw)
        try:
            return orig(req, *a, **kw)
        finally:
            try:
                if had:
                    snd.send = osend
                else:
                    del snd.send
            except Exception as e:
                _fail("p_restore", e)
            if S.on and calls:
                try:
                    _p_after(req, calls)
                except Exception as e:
                    _fail("p_digest", e)

    return _send_kv_chunk


def _p_after(req, calls):
    if not _ck_on():  # v0.4: the file vanished after this request latched on: drop it, no sync, no line
        req._dv2ck_pages = None
        req._dv2ck_latch = False
        return
    acc = getattr(req, "_dv2ck_pages", None)
    if acc is None:
        acc = []
        req._dv2ck_pages = acc
    S.torch.cuda.synchronize()  # forward done, async page-index copies landed
    last_state = None
    for pg, st in calls:
        acc.extend(_flat_int64(pg))
        if st is not None:
            last_state = st
    if last_state is None:
        return
    groups = _digest_groups(acc, last_state)
    _line("P", getattr(req, "bootstrap_room", None), len(acc), groups, 0)
    req._dv2ck_pages = None
    _maybe_sum()


# ---------------- D side ----------------

def _d_meta_wrap(orig):
    def _send_kv_metadata(decode_req, *a, **kw):
        if not S.on or not _ck_on():  # v0.4: toggle off -> no capture, no A line
            return orig(decode_req, *a, **kw)
        rcv = getattr(decode_req, "kv_receiver", None)
        if rcv is None:
            return orig(decode_req, *a, **kw)
        got = []
        had = "send_metadata" in getattr(rcv, "__dict__", {})
        osm = rcv.send_metadata

        def cap(page_indices, metadata_index, state_indices=None, *aa, **kk):
            try:  # v0.3: the allocation witness line, before the indices leave for the P
                pg = _flat_int64(page_indices)
                _emit("DV2_CKGAP A t=%.3f room=%s r=%d np=%d" % (time.time(), getattr(getattr(decode_req, "req", None), "bootstrap_room", None),
                                                               S.rank, len(pg)))
            except Exception as e:
                _fail("d_alloc_line", e)
            try:
                got.append((_flat_int64(page_indices), [None if s is None else _flat_int64(s) for s in (state_indices or [])]
                            if state_indices is not None else None))
            except Exception as e:
                _fail("d_capture", e)
            return osm(page_indices, metadata_index, state_indices, *aa, **kk)

        try:
            rcv.send_metadata = cap
        except Exception as e:
            _fail("d_hook", e)
            return orig(decode_req, *a, **kw)
        try:
            return orig(decode_req, *a, **kw)
        finally:
            try:
                if had:
                    rcv.send_metadata = osm
                else:
                    del rcv.send_metadata
            except Exception as e:
                _fail("d_restore", e)
            if S.on and got:
                try:
                    decode_req.req._dv2ck_dst = got[-1]
                except Exception as e:
                    _fail("d_stash", e)

    return _send_kv_metadata


def _d_admit_wrap(orig):
    def _get_new_prebuilt_batch(*a, **kw):
        batch = orig(*a, **kw)
        if not S.on or batch is None or not _ck_on():  # v0.4: toggle off -> stashed requests are dropped, no sync
            return batch
        try:
            reqs = [r for r in getattr(batch, "reqs", []) if getattr(r, "_dv2ck_dst", None) is not None]
            if reqs:
                S.torch.cuda.synchronize()  # every forward queued before admission (stale N+1 included) is done
                slp = 1 if _sleep_on() else 0
                df = 1 if _df_on() else 0
                for r in reqs:
                    pages, st = r._dv2ck_dst
                    r._dv2ck_dst = None
                    _line("D", getattr(r, "bootstrap_room", None), len(pages), _digest_groups(pages, st), slp, df)
            _maybe_sum()
        except Exception as e:
            _fail("d_digest", e)
        return batch

    return _get_new_prebuilt_batch


def _calibrate():
    t = S.torch
    a = t.cuda.Event(enable_timing=True)
    b = t.cuda.Event(enable_timing=True)
    cyc = 20_000_000
    with t.cuda.stream(S.stream):
        a.record()
        t.cuda._sleep(cyc)
        b.record()
    b.synchronize()
    ms = a.elapsed_time(b)
    return cyc / ms if ms > 0 else None


def _run_wrap(orig):
    def run_batch(batch, *a, **kw):
        if S.sleep_file and S.stream is not None:
            try:
                if _sleep_on():
                    if S.cyc_per_ms is None:
                        S.cyc_per_ms = _calibrate()
                        _emit("DV2_CKGAP CALIB r=%d cyc_per_ms=%s" % (S.rank, S.cyc_per_ms))
                    if S.cyc_per_ms:
                        with S.torch.cuda.stream(S.stream):
                            S.torch.cuda._sleep(int(S.sleep_ms * S.cyc_per_ms))
                        S.sleeps += 1
            except Exception as e:
                S.sleep_file = ""
                _emit("DV2_CKGAP ERROR sleep %s: %s" % (type(e).__name__, str(e)[:200]))
        return orig(batch, *a, **kw)

    return run_batch


# ---------------- install ----------------

def _rank_of(sched):
    """v0.2 (DV2R337.7, CR on r32fg): the r32fg Scheduler has no tp_rank attribute (scheduler.py reads
    get_parallel().tp_rank), so v0.1 printed r=-1 on every rank and P / D lines could not pair per rank."""
    r = getattr(sched, "tp_rank", None)
    if r is not None:
        return int(r)
    try:
        from sglang.srt.runtime_context import get_parallel
        return int(get_parallel().tp_rank)
    except Exception:
        pass
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    return -1


def install(sched, role, kv_args=None, adler=None, torch_mod=None, np_mod=None, out=None, period=None):
    """Install the hooks as instance attributes. role 'P' (from the prefill event loop) or 'D' (decode loop)."""
    S.out = out
    try:
        if torch_mod is None:
            import torch as torch_mod  # noqa
        if np_mod is None:
            import numpy as np_mod  # noqa
        if adler is None:
            from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum as adler
        S.torch, S.np, S.adler = torch_mod, np_mod, adler
        S.role = role
        S.rank = _rank_of(sched)
        S.period = float(period if period is not None else os.environ.get("K31_DV2_CKGAP_SEC", "60"))
        S.last = time.time()
        S.ck_file = os.environ.get("K31_DV2_CKGAP_FILE", "")
        S.ck_ttl = float(os.environ.get("K31_DV2_CKGAP_FILE_SEC", "0.5"))
        S.ck_t = None
        if role == "P":
            q = sched.disagg_prefill_bootstrap_queue
            S.kv_args = kv_args if kv_args is not None else q.kv_manager.kv_args
            sched._send_kv_chunk = _p_wrap(sched._send_kv_chunk)
        elif role == "D":
            q = sched.disagg_decode_prealloc_queue
            S.kv_args = kv_args if kv_args is not None else q.kv_manager.kv_args
            q._send_kv_metadata = _d_meta_wrap(q._send_kv_metadata)
            sched._get_new_prebuilt_batch = _d_admit_wrap(sched._get_new_prebuilt_batch)
            S.stream = getattr(sched, "forward_stream", None)
            S.sleep_file = os.environ.get("K31_DV2_GAPSLEEP_FILE", "")
            S_DF[0] = os.environ.get("K31_DV2_DFREE_FILE", "")
            S.sleep_ms = float(os.environ.get("K31_DV2_GAPSLEEP_MS", "40"))
            if S.sleep_file:
                sched.run_batch = _run_wrap(sched.run_batch)
        else:
            raise ValueError("role %r" % (role,))
        S.on = True
        ka = S.kv_args
        _emit("DV2_CKGAP ARMED %s role=%s r=%d ck_file=%s ck_sec=%g kv=%d draft=%d states=%s sleep_file=%s sleep_ms=%g stream=%s" % (
            VERSION, role, S.rank, S.ck_file or "-", S.ck_ttl, len(ka.kv_data_ptrs), int(getattr(ka, "num_draft_entries", 0) or 0),
            "/".join("%s:%d" % (getattr(t, "name", str(t)), len(p)) for t, p in
                     zip(getattr(ka, "state_types", None) or [], getattr(ka, "state_data_ptrs", None) or [])),
            S.sleep_file or "-", S.sleep_ms, "fwd" if S.stream is not None else "-"))
    except Exception as e:
        S.on = True
        _fail("install", e)
