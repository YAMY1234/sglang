"""CPU contract probes against actual fixed-S functions, without importing torch.

These demonstrate adapter expressibility; they are not production Atrium hooks.
Run with python3.12 -I -B hook_tests/test_fixed_s_contract.py.
"""
import ast
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

_repo = Path(__file__).resolve().parents[4]
if not (_repo / 'python/sglang/srt').is_dir():
    _repo = Path('/home/yangminl/Documents/Projects/sglang-k31-dstore-u8')
S = Path(os.environ.get('U8_SGLANG_ROOT', _repo)) / 'python/sglang/srt'


def function(path, name, scope=None, **namespace):
    tree = ast.parse((S / path).read_text())
    body = tree.body
    if scope:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == scope).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(S / path), 'exec'), namespace)
    return namespace[name]


def registry():
    spec = importlib.util.spec_from_file_location('u8_fixed_hook_registry', S / 'plugins/hook_registry.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FixedHookTests(unittest.TestCase):
    def test_after_receives_direct_list_and_preserves_native_result(self):
        hooks = registry()
        reqs = [types.SimpleNamespace(rid='one'), types.SimpleNamespace(rid='two')]
        seen = []

        def after(result, queue, rids_to_check=None):
            seen.extend(req.rid for req in result)

        wrapped = hooks._wrap_fn(lambda queue, rids_to_check=None: reqs, after, hooks.HookType.AFTER)
        self.assertIs(wrapped(object(), rids_to_check=['one', 'two']), reqs)
        self.assertEqual(seen, ['one', 'two'])

    def test_canonical_release_hook_reaches_imported_alias(self):
        hooks = registry()
        source = types.ModuleType('u8_release_source')
        caller = types.ModuleType('u8_release_caller')
        events = []

        def release(req, tree_cache, *, checkpoint):
            events.append(('native', req, checkpoint))
            return 'native-result'

        def around(orig, req, tree_cache, *, checkpoint):
            events.append(('invalidate', req))
            return orig(req, tree_cache, checkpoint=checkpoint)

        source.release = caller.release = release
        sys.modules[source.__name__] = source
        sys.modules[caller.__name__] = caller
        try:
            hooks.HookRegistry.register('u8_release_source.release', around, hooks.HookType.AROUND)
            hooks.HookRegistry.apply_hooks()
            self.assertIs(source.release, caller.release)
            self.assertEqual(caller.release('r', object(), checkpoint=False), 'native-result')
            self.assertEqual(events, [('invalidate', 'r'), ('native', 'r', False)])
        finally:
            del sys.modules[source.__name__]
            del sys.modules[caller.__name__]

    def test_before_is_not_a_result_suppression_hook(self):
        hooks = registry()
        called = []
        wrapped = hooks._wrap_fn(lambda: called.append('native'), lambda: None, hooks.HookType.BEFORE)
        wrapped()
        self.assertEqual(called, ['native'])
        # AROUND can withhold one request without invoking native side effects.
        wrapped = hooks._wrap_fn(lambda req: called.append(req), lambda orig, req: None, hooks.HookType.AROUND)
        wrapped('pending')
        self.assertEqual(called, ['native'])

    def test_fixed_queue_and_landing_annotations(self):
        path = S / 'disaggregation/decode.py'
        tree = ast.parse(path.read_text())
        transfer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DecodeTransferQueue')
        landing = next(n for n in transfer.body if isinstance(n, ast.FunctionDef) and n.name == 'pop_transferred')
        self.assertEqual(ast.unparse(landing.returns), 'List[Req]')
        self.assertFalse(any(isinstance(n, ast.FunctionDef) and n.name == 'pop_transferred_with_outcomes' for n in transfer.body))
        prealloc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DecodePreallocQueue')
        pop = next(n for n in prealloc.body if isinstance(n, ast.FunctionDef) and n.name == 'pop_preallocated')
        self.assertEqual(ast.unparse(pop.returns), 'Tuple[List[DecodeRequest], List[DecodeRequest]]')
        self.assertFalse((S / 'managers/scheduler_components/request_retirer.py').exists())

    def test_native_deficit_uses_widened_page_once(self):
        required = function('disaggregation/decode.py', '_prealloc_required_tokens', 'DecodePreallocQueue',
                            ceil_align=lambda n, p: -(-n // p) * p,
                            get_memory=lambda: types.SimpleNamespace(disable_radix_cache=True))
        queue = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(page_size=256),
                                      num_reserved_decode_tokens=512,
                                      _prealloc_kv_lens=lambda req: (257, 257))
        full, swa = required(queue, object())
        self.assertEqual((full, swa), (1024, 512))
        self.assertEqual(full // queue.token_to_kv_pool_allocator.page_size, 4)
        self.assertNotEqual(-(-257 // 256) + 1, 4)


class TailReleaseTests(unittest.TestCase):
    def run_release(self, prompt, owned, allocated):
        released_pages = []
        events = []
        kv = types.SimpleNamespace(req_pool_idx=1, holds_kv=True, is_kv_released=False,
                                   cache_protected_len=min(-(-prompt // 256) * 256, owned),
                                   kv_allocated_len=allocated, kv_committed_len=owned)
        kv.mark_kv_released = lambda: events.append('row-released')
        req = types.SimpleNamespace(kv=kv, skip_radix_cache_insert=True, lock=None,
                                    owned_kv_len=lambda: owned)

        def free_row(record, ranges):
            # Model paged.free's whole-page behavior using identity row locations.
            for lo, hi in ranges:
                for page in sorted({token // 256 for token in range(lo, hi)}):
                    self.assertNotIn(page, released_pages, 'page double free')
                    released_pages.append(page)

        pool = types.SimpleNamespace(free=lambda req: events.append('pool-free'))
        cache = types.SimpleNamespace(claim_kv_row=lambda req: False, free_kv_row=free_row,
                                      unlock=lambda lock: None, on_release=lambda req, checkpointed: events.append(('on-release', checkpointed)),
                                      req_to_token_pool=pool, token_to_kv_pool_allocator=types.SimpleNamespace(page_size=256))
        extra = function('mem_cache/common.py', '_release_overallocated_kv_indices',
                         ceil_align=lambda n, p: -(-n // p) * p,
                         get_spec=lambda: types.SimpleNamespace(speculative_algorithm='fixture'),
                         get_serving=lambda: types.SimpleNamespace(strip_thinking_cache=False))
        release = function('mem_cache/common.py', 'release_kv_cache',
                           get_draft_kv_ring=lambda: None, _release_overallocated_kv_indices=extra)
        release(req, cache, checkpoint=True)
        self.assertEqual(events, [('on-release', False), 'pool-free', 'row-released'])
        return released_pages

    def test_partial_prompt_page_retained_output_only_pages_freed(self):
        self.assertEqual(self.run_release(prompt=257, owned=600, allocated=768), [2])

    def test_finish_within_partial_tail_does_not_free_tail(self):
        self.assertEqual(self.run_release(prompt=257, owned=300, allocated=768), [2])

    def test_aligned_prompt_frees_only_following_pages(self):
        self.assertEqual(self.run_release(prompt=256, owned=600, allocated=768), [1, 2])

    def test_empty_prompt_retains_nothing(self):
        self.assertEqual(self.run_release(prompt=0, owned=300, allocated=768), [0, 1, 2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
