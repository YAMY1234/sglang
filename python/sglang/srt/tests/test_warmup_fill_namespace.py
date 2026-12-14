"""The warm-up fill's cache namespace against the real engine radix tree, on CPU.

A warm-up request (client max_new_tokens == 1) gets its cache_salt from the fill's own _salt_warmup. Its pages go
into the tree under the key the engine builds for a finished request (RadixKey with req.cache_salt); a real request
with the same tokens, built by the scheduler's own match-key path (_req_radix_key), must match none of them. The
pages still hold memory, count as evictable, and leave under eviction like any other entry.

Run in the Ergo image with the render's overlay mounted: python -m pytest -q test_warmup_fill_namespace.py
"""

from array import array
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.warmup_fill import FILL_SALT, _salt_warmup
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig

PAGE = 4
TOKENS = list(range(1000, 1000 + 16 * PAGE))


def _warm_salt(user_salt):
    """The salt the fill gives a warm-up request carrying ``user_salt``."""
    recv = SimpleNamespace(rid="w", sampling_params=SimpleNamespace(max_new_tokens=1), cache_salt=user_salt)
    assert _salt_warmup([recv]) == [recv]
    return recv.cache_salt


def _matched(cache, salt):
    req = Req(
        rid="real",
        origin_input_text="",
        origin_input_ids=array("q", TOKENS),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=64),
        cache_salt=salt,
    )
    key = _req_radix_key(cache, req, array("q", TOKENS))
    return cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len


@pytest.fixture(params=["python", "rust"])
def tree(request, monkeypatch):
    if not torch.cuda.is_available():  # (a CPU node: the kit's pools on the host; the tree does not use the device)
        monkeypatch.setattr(fixtures, "get_device", lambda *a, **k: "cpu")
    cache, allocator, _ = fixtures.build_fixture(CacheConfig(page_size=PAGE), tree_core_backend="python")
    if request.param == "rust":
        # The production TreeCore (the kit's Rust inspector is a separate build the image does not bundle).
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            cache = UnifiedRadixCache(params=cache.cache_init_params)
    print(f"tree core: {type(cache.tree_core).__name__}")
    assert type(cache.tree_core).__name__ == {"python": "UnifiedTreeCoreInspector", "rust": "RustUnifiedTreeCore"}[
        request.param
    ]
    return cache, allocator


@pytest.mark.parametrize("user_salt", [None, "tenant7"])
def test_real_request_gets_no_fill_page_and_fill_pages_hold_memory(tree, user_salt):
    cache, allocator = tree
    salt = _warm_salt(user_salt)
    assert salt == (FILL_SALT if user_salt is None else f"{FILL_SALT}|{user_salt}")
    free = allocator.available_size()
    value = allocator.alloc(len(TOKENS))
    cache.insert(InsertParams(key=RadixKey(array("q", TOKENS), None, cache_salt=salt), value=value))
    assert allocator.available_size() == free - len(TOKENS)
    assert cache.evictable_size() == len(TOKENS)  # the fill's pages take memory and can be evicted

    for real in {user_salt, None, "tenant7"}:
        assert _matched(cache, real) == 0, real  # the same tokens, any real namespace: 0 cached tokens
    assert _matched(cache, salt) == len(TOKENS)  # the entry is real, under the fill's namespace only

    cache.evict(EvictParams(num_tokens=len(TOKENS)))
    assert cache.evictable_size() == 0 and allocator.available_size() == free


def test_a_real_entry_is_not_reachable_from_the_fill_namespace(tree):
    """The other direction: a later fill of the same prompt does not reuse a real request's pages either."""
    cache, allocator = tree
    cache.insert(InsertParams(key=RadixKey(array("q", TOKENS), None), value=allocator.alloc(len(TOKENS))))
    assert _matched(cache, None) == len(TOKENS)
    assert _matched(cache, _warm_salt(None)) == 0
