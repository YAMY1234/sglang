"""The warm-up fill's cache namespace against the real Atrium directory, on CPU.

Runs inside an Atrium tree, next to tests/adapters/sglang/integ_world.py (the real service, the SGLang adapter, a
prefill server and a decode rank): copy this file there and run it with python -m pytest -q. The salt comes from the
fill module itself (the image's sglang must import). A warm-up prompt's KV is filed under its admission's keys, so a
real request with the same tokens reads none of it, while the warm-up's pages hold decode HBM like any prompt's.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("msgpack")

from integ_world import PS, kinds, toks, world  # noqa: E402,F401

from sglang.srt.managers.warmup_fill import FILL_SALT, _salt_warmup  # noqa: E402


def _warm_salt(user_salt):
    recv = SimpleNamespace(rid="w", sampling_params=SimpleNamespace(max_new_tokens=1), cache_salt=user_salt)
    assert _salt_warmup([recv]) == [recv]
    return recv.cache_salt


@pytest.mark.parametrize("user_salt", [None, "tenant7"])
def test_fill_pages_are_never_a_hit_for_a_real_request(world, user_salt):
    w = world(d_pages=64)
    t1 = toks(1, 10 * PS + 2)
    salt = _warm_salt(user_salt)
    assert salt.startswith(FILL_SALT)
    assert w.turn(1, t1, salt=salt) == 0  # the warm-up prompt
    assert w.d[0].keeper.held_pages() == 10  # its pages hold decode HBM
    for room, real in enumerate(dict.fromkeys((user_salt, None, "tenant7")), start=2):
        t = np.concatenate([t1[: 10 * PS], toks(room, 3 * PS)])
        assert w.turn(room, t, salt=real) == 0, real  # same tokens, a real namespace: 0 pages from the fill
    t5 = np.concatenate([t1[: 10 * PS], toks(5, 3 * PS)])
    preq, n = w.admit(5, t5, salt=salt)
    assert n == 10 and kinds(w, 5) == [("gpu", 0, 10)]  # the fill's copy is still there, in its own namespace
    # (two real turns filed their own 13-page prompts beside it: the fill's 10 pages were not reused)
    assert w.load(preq, t5, n) == [True] * 4
    w.finish(preq, t5)
    w.check()
