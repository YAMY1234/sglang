# L55 GC probe/fix, loaded by every Python process that has this dir on PYTHONPATH (works with -s; spawn children too).
#   L55_GC_LOG_MS=N      log every GC pass that takes >= N ms: "L55GC pid gen ms collected uncollectable epoch" to stderr
#   L55_GC_FREEZE_S=T    every T s call gc.freeze() (O(1)): objects alive for >= T s leave the collector's scans,
#                        so a gen-2 pass only walks objects younger than T s instead of all in-flight token lists.
import gc as _gc, os as _os, sys as _sys, time as _time
_log_ms = float(_os.environ.get("L55_GC_LOG_MS", "0") or 0)
if _log_ms > 0:
    _t0 = [0.0]
    def _cb(phase, info):
        if phase == "start":
            _t0[0] = _time.perf_counter()
        else:
            ms = (_time.perf_counter() - _t0[0]) * 1e3
            if ms >= _log_ms:
                _sys.stderr.write("L55GC pid=%d gen=%d ms=%.1f collected=%d uncollectable=%d t=%.3f\n" % (
                    _os.getpid(), info.get("generation", -1), ms, info.get("collected", 0), info.get("uncollectable", 0), _time.time()))
                _sys.stderr.flush()
    _gc.callbacks.append(_cb)
_freeze_s = float(_os.environ.get("L55_GC_FREEZE_S", "0") or 0)
if _log_ms > 0 or _freeze_s > 0:
    _sys.stderr.write("L55GC loaded pid=%d log_ms=%g freeze_s=%g file=%s\n" % (_os.getpid(), _log_ms, _freeze_s, __file__)); _sys.stderr.flush()
if _freeze_s > 0:
    import threading as _th
    def _freezer():
        while True:
            _time.sleep(_freeze_s)
            _gc.freeze()
    _th.Thread(target=_freezer, name="l55-gc-freeze", daemon=True).start()
# L55_FAST_VALIDATE=1: Dynamo BaseWorkerHandler._validate_token_ids walks every prompt token in Python on the asyncio
# loop (~13 ms per 93k-token prompt). Fast path accepts exactly the inputs the original accepts (all elements of type int,
# min >= 0, max <= _max_input_token_id) using C-level type/min/max; anything else falls back to the original, so the
# raised errors are unchanged.
_TARGET = "dynamo.sglang.request_handlers.handler_base"
def _ok_set(p, mx):
    return set(map(type, p)) == {int} and min(p) >= 0 and (mx is None or max(p) <= mx)
# L55_FAST_VALIDATE_MARSHAL=1: same accept set in one C pass. marshal format 2 (no back-references) writes an exact int in
# int32 range as b"i" + 4-byte LE value and anything else (bool, float, int subclass, larger int) differently or not at all,
# so "length == 5 + 5n and every 5th byte is b'i'" holds iff every element is such an int; min/max then run on the bytes.
def _ok_marshal(p, mx):
    import marshal, numpy as np
    try:
        b = marshal.dumps(p, 2)
    except ValueError:
        return False
    n = len(p)
    if len(b) != 5 + 5 * n or b[5::5] != b"i" * n:
        return False
    v = np.frombuffer(b, dtype=np.dtype([("c", "u1"), ("v", "<i4")]), offset=5)["v"]
    return int(v.min()) >= 0 and (mx is None or int(v.max()) <= mx)
def _l55_patch_validate(mod):
    cls = getattr(mod, "BaseWorkerHandler", None)
    orig = getattr(cls, "_validate_token_ids", None) if cls is not None else None
    if orig is None or getattr(orig, "_l55", False):
        _sys.stderr.write("L55VAL patch skipped (BaseWorkerHandler._validate_token_ids not found)\n"); return
    _ok = _ok_set
    if _os.environ.get("L55_FAST_VALIDATE_MARSHAL") == "1":
        _ok = _ok_marshal
    def _validate_token_ids(self, token_ids, allowed_oov_ids=frozenset(), *, label="token_ids"):
        if type(token_ids) is list:
            prompts = token_ids if (token_ids and isinstance(token_ids[0], list)) else (token_ids,)
            mx = self._max_input_token_id
            for p in prompts:
                if type(p) is not list:
                    break
                if p and not _ok(p, mx):
                    break
            else:
                return None
        return orig(self, token_ids, allowed_oov_ids, label=label)
    _validate_token_ids._l55 = True
    cls._validate_token_ids = _validate_token_ids
    _sys.stderr.write("L55VAL patched %s.BaseWorkerHandler._validate_token_ids check=%s pid=%d\n" % (_TARGET, _ok.__name__, _os.getpid())); _sys.stderr.flush()
if _os.environ.get("L55_FAST_VALIDATE") == "1":
    import importlib.abc as _iabc, importlib.machinery as _imach
    class _L55Finder(_iabc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = _imach.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            _exec = spec.loader.exec_module
            def exec_module(module, _exec=_exec):
                _exec(module); _l55_patch_validate(module)
            spec.loader.exec_module = exec_module
            return spec
    _sys.meta_path.insert(0, _L55Finder())
# FP_METRICS_TTL_S=T: every /metrics scrape makes Dynamo render the engine's multiprocess Prometheus registry under the
# GIL on a tokio thread (AIPerf --server-metrics polls each worker every 333 ms; ~0.1 s of GIL per render on a decode
# main process). Reuse a render for T s and let concurrent scrapes share one render; the text is at most T s old.
_PROM = "dynamo.common.utils.prometheus"
def _fp_patch_metrics(mod):
    orig = getattr(mod, "get_prometheus_expfmt", None)
    if orig is None or getattr(orig, "_fp", False):
        return
    import threading as _th
    ttl = float(_os.environ["FP_METRICS_TTL_S"])
    lock, cache = _th.Lock(), {}
    def get_prometheus_expfmt(registry, *args, **kwargs):
        key = (id(registry), repr(args), repr(sorted(kwargs.items())))
        hit = cache.get(key)
        if hit is None or _time.monotonic() - hit[0] >= ttl:
            with lock:
                hit = cache.get(key)
                if hit is None or _time.monotonic() - hit[0] >= ttl:
                    hit = cache[key] = (_time.monotonic(), orig(registry, *args, **kwargs))
        return hit[1]
    get_prometheus_expfmt._fp = True
    mod.get_prometheus_expfmt = get_prometheus_expfmt
    _sys.stderr.write("FPMETRICS patched %s.get_prometheus_expfmt ttl_s=%g pid=%d\n" % (_PROM, ttl, _os.getpid())); _sys.stderr.flush()
if float(_os.environ.get("FP_METRICS_TTL_S", "0") or 0) > 0:
    if _PROM in _sys.modules:
        _fp_patch_metrics(_sys.modules[_PROM])
    else:
        import importlib.abc as _iabc, importlib.machinery as _imach
        class _FPFinder(_iabc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name != _PROM:
                    return None
                spec = _imach.PathFinder.find_spec(name, path)
                if spec is None or spec.loader is None:
                    return None
                _exec = spec.loader.exec_module
                def exec_module(module, _exec=_exec):
                    _exec(module); _fp_patch_metrics(module)
                spec.loader.exec_module = exec_module
                return spec
        _sys.meta_path.insert(0, _FPFinder())
# MP_STREAM_FASTPATH=1: Dynamo's CancellationMixin._stream_until_cancelled reads the engine stream in a helper task and
# hands every chunk over with a request/reply future pair: three task steps per chunk on the decode main loop. This version
# awaits the stream in the consumer's own task (one step per chunk). Abort semantics are kept: after the cancellation
# monitor finishes, chunks still drain for _CANCELLATION_DRAIN_TIMEOUT_S, then the pending read is cancelled; a monitor
# failure interrupts at once and is re-raised.
_CANCEL_MOD = "dynamo.sglang.request_handlers.cancellation"
def _mp_patch_stream(mod):
    cls = getattr(mod, "CancellationMixin", None)
    if cls is None or getattr(cls._stream_until_cancelled, "_mp", False):
        _sys.stderr.write("MPSTREAM patch skipped\n"); return
    import asyncio, logging
    END, DRAIN = mod._STREAM_END, mod._CANCELLATION_DRAIN_TIMEOUT_S
    async def _stream_until_cancelled(self, stream_source, cancellation_task):
        iterator = aiter(stream_source)
        loop = asyncio.get_running_loop()
        st = {"stop": False, "reader": None, "ours": False, "timer": None}
        def interrupt():
            st["stop"] = True
            if st["reader"] is not None and not st["ours"]:
                st["ours"] = True
                st["reader"].cancel()
        def on_cancellation(task):
            if task.cancelled() or task.exception() is not None:
                interrupt()
            else:
                st["timer"] = loop.call_later(DRAIN, interrupt)
        cancellation_task.add_done_callback(on_cancellation)
        try:
            while not st["stop"]:
                me = st["reader"] = asyncio.current_task()
                try:
                    item = await anext(iterator, END)
                except asyncio.CancelledError:
                    if not st["ours"]:
                        raise
                    item = None
                finally:
                    st["reader"] = None
                if st["ours"]:
                    st["ours"] = False
                    if me.uncancel() > 0:  # cancelled from outside as well
                        raise asyncio.CancelledError()
                    break
                if item is END:
                    return
                if st["stop"]:
                    break
                yield item
            cancellation_task.result()  # re-raise a monitor failure
            logging.warning("Timed out draining SGLang stream after cancellation")
        finally:
            cancellation_task.remove_done_callback(on_cancellation)
            if st["timer"] is not None:
                st["timer"].cancel()
    _stream_until_cancelled._mp = True
    cls._stream_until_cancelled = _stream_until_cancelled
    _sys.stderr.write("MPSTREAM patched %s.CancellationMixin._stream_until_cancelled pid=%d\n" % (_CANCEL_MOD, _os.getpid())); _sys.stderr.flush()
if _os.environ.get("MP_STREAM_FASTPATH") == "1":
    if _CANCEL_MOD in _sys.modules:
        _mp_patch_stream(_sys.modules[_CANCEL_MOD])
    else:
        import importlib.abc as _iabc, importlib.machinery as _imach
        class _MPFinder(_iabc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name != _CANCEL_MOD:
                    return None
                spec = _imach.PathFinder.find_spec(name, path)
                if spec is None or spec.loader is None:
                    return None
                _exec = spec.loader.exec_module
                def exec_module(module, _exec=_exec):
                    _exec(module); _mp_patch_stream(module)
                spec.loader.exec_module = exec_module
                return spec
        _sys.meta_path.insert(0, _MPFinder())
# chain to the next sitecustomize on sys.path (e.g. the distro one), if any; only when loaded as the real sitecustomize
# (L42 12-08: the harness /aria-source-control/sitecustomize.py comes first, so sglang/__init__.py imports this module instead)
try:
    if __name__ != "sitecustomize":
        raise ImportError("not loaded as sitecustomize; no chain")
    import importlib.util as _iu
    _me = _os.path.dirname(_os.path.abspath(__file__))
    for _p in _sys.path:
        if _p and _os.path.abspath(_p) != _me and _os.path.isfile(_os.path.join(_p, "sitecustomize.py")):
            _spec = _iu.spec_from_file_location("_l55_next_sitecustomize", _os.path.join(_p, "sitecustomize.py"))
            _spec.loader.exec_module(_iu.module_from_spec(_spec)); break
except ImportError:
    pass
except Exception as _e:
    _sys.stderr.write("L55GC chain sitecustomize failed: %r\n" % (_e,))
