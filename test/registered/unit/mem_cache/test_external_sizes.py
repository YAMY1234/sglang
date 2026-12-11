"""Native external-capacity accounting, executing the real methods without CUDA imports."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[4] / "python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py"
GETTERS = (
    "evictable_size", "protected_size", "component_evictable_size", "component_protected_size",
    "full_evictable_size", "full_protected_size", "swa_evictable_size", "mamba_evictable_size",
    "swa_protected_size", "mamba_protected_size",
)


def core_class():
    """Compile exactly the dependency-free production methods, not copies of their arithmetic."""
    source = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    core = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "UnifiedTreeCore")
    methods = [node for node in core.body if isinstance(node, ast.FunctionDef)
               and node.name in {*GETTERS, "set_external_component_sizes", "reset"}]
    assert len(methods) == len(GETTERS) + 2
    cls = ast.ClassDef(name="Core", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {"BASE_COMPONENT_TYPE": "full",
                 "ComponentType": SimpleNamespace(SWA="swa", MAMBA="state")}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["Core"]


def core():
    result = core_class()()
    result.component_types = ("full", "state")
    result.component_evictable_size_ = {"full": 300, "state": 2}
    result.component_protected_size_ = {"full": 200, "state": 1}
    result.external_component_sizes = {}
    return result


def test_native_counters_include_external_protection_then_evictable_capacity():
    value = core()
    first, second = object(), object()
    value.set_external_component_sizes(first, {}, {"full": 512, "state": 1})
    assert value.full_protected_size() == 712 and value.mamba_protected_size() == 2
    assert value.full_evictable_size() == 300 and value.mamba_evictable_size() == 2
    value.set_external_component_sizes(second, {"full": 256, "state": 1}, {})
    value.set_external_component_sizes(first, {"full": 512, "state": 1}, {})
    assert value.full_protected_size() == 200 and value.mamba_protected_size() == 1
    assert value.full_evictable_size() == 1068 and value.mamba_evictable_size() == 4
    # Repeating an ownership receipt must not double-credit native budgets.
    value.set_external_component_sizes(first, {"full": 512, "state": 1}, {})
    assert value.full_evictable_size() == 1068
    value.set_external_component_sizes(first, {}, {})
    value.set_external_component_sizes(first, {}, {})
    value.set_external_component_sizes(second, {}, {})
    assert value.component_evictable_size_ == {"full": 300, "state": 2}
    assert value.component_protected_size_ == {"full": 200, "state": 1}
    assert not value.external_component_sizes


@pytest.mark.parametrize("invalid", [{"full": -1}, {"foreign": 1}, {"full": 0.5}])
@pytest.mark.parametrize("protected", [False, True])
def test_invalid_receipt_does_not_partially_change_native_counts(invalid, protected):
    value = core()
    value.set_external_component_sizes("owner", {"full": 512}, {"state": 1})
    before = (dict(value.component_evictable_size_), dict(value.component_protected_size_),
              dict(value.external_component_sizes))
    with pytest.raises(ValueError, match="invalid external"):
        value.set_external_component_sizes("owner", {} if protected else invalid, invalid if protected else {})
    assert before == (value.component_evictable_size_, value.component_protected_size_, value.external_component_sizes)


def test_saved_receipts_do_not_alias_callers_mutable_maps():
    value = core()
    evictable, protected = {"full": 512}, {"state": 1}
    value.set_external_component_sizes("owner", evictable, protected)
    evictable["full"] = 8192
    protected.clear()
    value.set_external_component_sizes("owner", {}, {})
    assert value.component_evictable_size_ == {"full": 300, "state": 2}
    assert value.component_protected_size_ == {"full": 200, "state": 1}


def test_ordinary_size_getters_do_not_visit_external_owner_metadata():
    class NoVisits(dict):
        def values(self):
            raise AssertionError("normal size getter scanned external owners")

        def get(self, *_):
            raise AssertionError("normal size getter read external owners")

        def __iter__(self):
            raise AssertionError("normal size getter iterated external owners")

    value = core()
    value.external_component_sizes = NoVisits()
    assert value.evictable_size() == value.full_evictable_size() == 300
    assert value.protected_size() == value.full_protected_size() == 200
    assert value.component_evictable_size("state") == value.mamba_evictable_size() == 2
    assert value.component_protected_size("state") == value.mamba_protected_size() == 1
    assert value.swa_evictable_size() == value.swa_protected_size() == 0
    assert value.component_evictable_size("missing") == value.component_protected_size("missing") == 0


def test_reset_refuses_to_forget_outstanding_external_native_allocations():
    value = core()
    value.set_external_component_sizes("owner", {}, {"full": 512, "state": 1})
    with pytest.raises(RuntimeError, match="release its allocations"):
        value.reset()
    assert value.protected_size() == 712 and value.mamba_protected_size() == 2
