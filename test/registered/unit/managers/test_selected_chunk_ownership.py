"""Run the served admission methods with CPU memory/transport boundaries."""
import ast
from collections import namedtuple
from contextlib import nullcontext
from enum import Enum
import os
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
import unittest


class Result(Enum):
    CONTINUE = 0
    OTHER = 1
    NO_TOKEN = 2


Admission = namedtuple(
    "Admission", "prefix_len extend_len max_new_tokens is_chunked replay_len branch_split"
)


def methods():
    default = Path(__file__).resolve().parents[4] / "python/sglang/srt/managers/schedule_policy.py"
    path = Path(os.environ.get("SGLANG_SELECTED_CHUNK_SOURCE", default))
    root = ast.parse(path.read_text())
    cls = next(n for n in root.body if isinstance(n, ast.ClassDef) and n.name == "PrefillAdder")
    names = {"add_one_req", "_select_prefill_admission", "_commit_prefill_admission"}
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
              *functions], type_ignores=[]
    )
    env = dict(AddReqResult=Result, CLIP_MAX_NEW_TOKENS=4096, nullcontext=nullcontext,
               UnifiedRadixCache=type("UnifiedRadixCache", (), {}), _PrefillAdmission=Admission,
               InitLoadBackParams=lambda **kw: NS(**kw))
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env


def admit(*, live=False, earlier=False, advice=150, grant=0, external=True, scratch=False):
    env, calls = methods(), []
    existing = NS(rid="existing-unfinished-chunk")
    req = NS(rid="candidate", sampling_params=NS(ignore_eos=False, max_new_tokens=10),
             output_ids=[], full_untruncated_fill_ids=range(200), prefix_len=0,
             host_hit_length=advice, swa_host_hit_length=0, last_node=object(),
             best_match_node=object(), retracted_stain=False, kv=NS(cache_protected_len=0),
             needs_host_load_back=lambda: bool(advice))

    def begin(req, compute):
        calls.append("begin_selected")
        return 0 if advice else None

    def commit(req, compute):
        calls.append("commit_selected")
        return NS(resume_tokens=grant, compute_tokens=compute, end_tokens=grant + compute)

    def load_back(params):
        calls.append("init_load_back")
        return params.host_hit_length, req.last_node

    linker = NS(begin_selected=begin, commit_selected=commit) if external else None
    tree = NS(linker=NS(cache_linker=linker), init_load_back=load_back,
              load_back_is_cache_owned=lambda: False, lock=lambda node: object())
    adder = NS(prefill_max_requests=None, can_run_list=[existing] if live or earlier else [],
               per_req_token_overhead=0, tree_cache=tree, rem_mamba_slots=None,
               _mamba_gap_budget_for_req=lambda *a, **k: 0,
               _request_slot_reserve_for_req=lambda *a, **k: 0,
               _lock_node=lambda *a, **k: nullcontext(),
               prefill_delayer_single_pass=None, kv_shard_scratch_spec=object() if scratch else None,
               kv_shard_block_bound_pages=3, kv_shard_chunk_pages=4,
               memory_budget=NS(load_back_needs_full_tokens=False, prepare_load_back=lambda **k: True),
               rem_chunk_tokens=16384, rem_input_tokens=16384, page_size=64,
               exact_chunk_fill=False, dllm_config=None, _replay_len=lambda *a: 0,
               ceil_paged_tokens=lambda n: -(-n // 64) * 64,
               _check_prefill_budget=lambda *a, **k: (True, 16384),
               _check_prefill_tile_budget=lambda *a: None, _branch_split_len=lambda *a: None,
               _update_prefill_budget=lambda *a, **k: None,
               _reserve_chunked_tail=lambda *a: None,
               _account_prefill_cache_admission=lambda *a: None,
               new_chunked_req=existing if earlier else None,
               budget_state=lambda: Result.CONTINUE)

    def reserve_scratch(**kwargs):
        adder.kv_shard_block_bound_pages += 1
        adder.kv_shard_chunk_pages += 1
        return True

    adder._kv_shard_reserve_scratch = reserve_scratch
    for name in ("_select_prefill_admission", "_commit_prefill_admission"):
        setattr(adder, name, MethodType(env[name], adder))
    result = env["add_one_req"](adder, req, live, None)
    return result, adder, req, existing, calls


class TestSelectedChunkOwnership(unittest.TestCase):
    def test_existing_chunk_defers_before_pick_or_read(self):
        for live, earlier in ((True, False), (False, True)):
            for grant in (0, 100, 150):
                with self.subTest(live=live, earlier=earlier, grant=grant):
                    result, adder, req, existing, calls = admit(live=live, earlier=earlier, grant=grant)
                    self.assertIs(result, Result.OTHER)
                    self.assertEqual(calls, [])
                    self.assertEqual(adder.can_run_list, [existing])
                    self.assertIs(adder.new_chunked_req, existing if earlier else None)

    def test_free_chunk_slot_keeps_hit_and_miss_admission(self):
        for grant in (0, 100, 150):
            with self.subTest(grant=grant):
                result, adder, req, _, calls = admit(grant=grant)
                self.assertIs(result, Result.CONTINUE)
                self.assertEqual(calls, ["begin_selected", "commit_selected", "init_load_back"])
                self.assertEqual((req.prefix_len, req.extend_end), (grant, grant + 50))
                self.assertIs(adder.new_chunked_req, req if grant < 150 else None)

    def test_deferral_restores_scratch_budget(self):
        result, adder, req, existing, calls = admit(live=True, scratch=True)
        self.assertIs(result, Result.OTHER)
        self.assertEqual(calls, [])
        self.assertEqual((adder.kv_shard_block_bound_pages, adder.kv_shard_chunk_pages), (3, 4))

    def test_no_host_hit_does_no_pick_work_with_live_chunk(self):
        result, adder, req, existing, calls = admit(live=True, advice=0)
        self.assertIs(result, Result.CONTINUE)
        self.assertEqual(calls, [])
        self.assertEqual(adder.can_run_list, [existing, req])
        self.assertIsNone(adder.new_chunked_req)

    def test_native_host_hit_without_selected_linker_is_unchanged(self):
        result, adder, req, existing, calls = admit(live=True, external=False)
        self.assertIs(result, Result.CONTINUE)
        self.assertEqual(calls, ["init_load_back"])
        self.assertEqual(adder.can_run_list, [existing, req])
        self.assertIsNone(adder.new_chunked_req)


if __name__ == "__main__":
    unittest.main()
