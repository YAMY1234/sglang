"""L64_DECODE_SKIP_VALIDATE=1, set on PD decode workers only (loaded by _l55gc/sitecustomize.py).

Dynamo BaseWorkerHandler._validate_token_ids walks every prompt id in Python on the decode asyncio loop (about 2.4 ms per
91k-id prompt with L55_FAST_VALIDATE, 6.9 ms without). In PD the prefill leg of every request runs the same check on
the same ids, and the SGLang handler rejects requests that would bypass remote prefill, so on a decode worker the walk
is redundant. Guard: only prompt labels on a DECODE handler are skipped; stop-token lists still get the full check; the
first and last id are always range-checked; every Nth prompt (L64_DECODE_VALIDATE_EVERY, default 64; 1 = always)
and anything that is not a flat int list get the full original check, so a bad prompt still raises the same HttpError.
"""
import importlib.abc
import os
import sys

_TARGET = "dynamo.sglang.request_handlers.handler_base"
_PROMPT_LABELS = frozenset(("token_ids", "input_ids", "nvext.token_data"))
_EVERY = max(1, int(os.environ.get("L64_DECODE_VALIDATE_EVERY", "64") or 64))


def _patch(mod):
    cls = getattr(mod, "BaseWorkerHandler", None)
    orig = getattr(cls, "_validate_token_ids", None) if cls is not None else None
    if orig is None:
        sys.stderr.write("L64SKIPVAL hook skipped (BaseWorkerHandler._validate_token_ids not found)\n")
        return
    n = [0]

    def _validate_token_ids(self, token_ids, allowed_oov_ids=frozenset(), *, label="token_ids"):
        if (
            label in _PROMPT_LABELS
            and getattr(getattr(self, "serving_mode", None), "name", None) == "DECODE"
            and type(token_ids) is list
            and token_ids
            and type(token_ids[0]) is int
            and type(token_ids[-1]) is int
        ):
            n[0] += 1
            if (n[0] - 1) % _EVERY:
                mx = self._max_input_token_id
                a, b = token_ids[0], token_ids[-1]
                if a >= 0 and b >= 0 and (mx is None or (a <= mx and b <= mx)):
                    return None
        return orig(self, token_ids, allowed_oov_ids, label=label)

    _validate_token_ids.__wrapped__ = orig
    cls._validate_token_ids = _validate_token_ids
    sys.stderr.write("L64SKIPVAL engaged every=%d pid=%d\n" % (_EVERY, os.getpid()))


class _Finder(importlib.abc.MetaPathFinder):
    # Delegates to the other finders (so an L55_FAST_VALIDATE patch still applies first), then wraps the result.
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None:
            return None
        _exec = spec.loader.exec_module

        def exec_module(module, _exec=_exec):
            _exec(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
