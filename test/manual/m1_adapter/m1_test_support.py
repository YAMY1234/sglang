"""Source extraction for adapter checks without importing SGLang or its kernels.

The copied methods are compiled unchanged, with postponed annotations. Test doubles
replace their dependencies; no method body is reimplemented here.
"""

import ast
import logging
import os
from http import HTTPStatus
from pathlib import Path
import sys
import types
from types import SimpleNamespace


DEFAULT_SRC = os.path.expanduser("~/Documents/Projects/sglang-r1210-m1-adapter")


def source_root():
    override = os.environ.get("M1_SGLANG_SRC")
    if override:
        return os.path.expanduser(override)
    for parent in Path(__file__).resolve().parents:
        if (parent / "python/sglang/srt").is_dir():
            return str(parent)
    return DEFAULT_SRC


def extract_methods(src, rel, class_name, names, namespace):
    path = Path(src) / "python/sglang/srt" / rel
    tree = ast.parse(path.read_text(), filename=str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    selected = [methods[name] for name in names]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
              *selected],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    env = dict(namespace, logger=logging.getLogger("m1-test"))
    exec(compile(module, str(path), "exec"), env)
    return {name: env[name] for name in names}


class Toggle:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def adapter_env(cow=False, finish=False, per_layer=False):
    return SimpleNamespace(
        SGLANG_M1_LINKER_COW_NO_WAIT=Toggle(cow),
        SGLANG_M1_LINKER_FINISH_AT_RESULT=Toggle(finish),
        SGLANG_HICACHE_COW_PER_LAYER=Toggle(per_layer),
    )


def verdict_adapter(src, backend, torch_module, *, deferred=True):
    """Execute actual wrapper, tree verdict marking and scheduler phase dispatch."""
    wrapper = SimpleNamespace(
        cache_linker=backend, _finish_at_result=deferred,
        inflight_load_rids=[], inflight_load_index=-1, last_load_rids=frozenset(),
        private_load_indices={}, pending_load_batches={}, pending_load_indices={},
        completed_load_results={}, hit_markers={},
    )
    reductions = []
    cache = SimpleNamespace(linker=wrapper)
    cache._all_reduce_attn_groups = lambda landed, op: reductions.append(landed.item())
    wrapper.cache = cache
    funcs = extract_methods(
        src, "mem_cache/unified_cache/unified_cache_linker.py", "UnifiedCacheLinkerWrapper",
        ["start_layer_wise_loading", "finish_loads", "has_pending_load", "load_rids", "release_request"],
        {"torch": torch_module},
    )
    for name, func in funcs.items():
        setattr(wrapper, name, types.MethodType(func, wrapper))
    schedule_batch = types.ModuleType("sglang.srt.managers.schedule_batch")
    schedule_batch.FINISH_ABORT = lambda message, status: (message, status)
    sys.modules[schedule_batch.__name__] = schedule_batch
    tree_func = extract_methods(
        src, "mem_cache/unified_radix_cache.py", "UnifiedRadixCache",
        ["finish_external_linker_loads"], {"HTTPStatus": HTTPStatus},
    )["finish_external_linker_loads"]
    cache.finish_external_linker_loads = types.MethodType(tree_func, cache)
    scheduler = SimpleNamespace(
        enable_unified_cache_external_linker=True, tree_cache=cache,
        chunked_req=None, _pending_chunked_abort_req=None,
    )
    scheduler_func = extract_methods(
        src, "managers/scheduler.py", "Scheduler", ["_finish_external_linker_batch"],
        {"envs": adapter_env(finish=deferred)},
    )["_finish_external_linker_batch"]
    scheduler._finish_external_linker_batch = types.MethodType(scheduler_func, scheduler)
    return wrapper, cache, scheduler, reductions


def queue_batch(wrapper, *rids):
    wrapper.inflight_load_rids.extend(rids)
    for rid in rids:
        wrapper.private_load_indices[rid] = object()
    index = wrapper.start_layer_wise_loading()
    reqs = [SimpleNamespace(rid=rid, skip_radix_cache_insert=False,
                            discard_output_reason=None) for rid in rids]
    return SimpleNamespace(hicache_consumer_index=index, reqs=reqs)
