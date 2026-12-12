"""Execute native external-pick admission and queue control without GPU imports."""
import ast
from collections import namedtuple
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


ROOT = Path(__file__).parents[4] / "python/sglang/srt/managers"


def native_blocks():
    path = ROOT / "schedule_policy.py"
    tree = ast.parse(path.read_text())
    enum = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AddReqResult")
    commit = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "picked_attempt is not None"
                  and "commit_selected" in ast.unparse(n))
    wrapper = ast.parse(
        "def commit(self, req, picked_attempt, picked_linker, admission, scratch_mark):\n"
        "    pass\n    return admission\n").body[0]
    wrapper.body[0] = commit
    shape = namedtuple("Admission", "prefix_len extend_len max_new_tokens is_chunked replay_len branch_split")
    env = dict(Enum=Enum, auto=auto, _PrefillAdmission=shape)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[enum, wrapper], type_ignores=[])),
                 str(path), "exec"), env)
    path = ROOT / "scheduler.py"
    tree = ast.parse(path.read_text())
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                and ast.unparse(n.iter) == "self.waiting_queue"
                and "adder.add_one_req(" in ast.unparse(n))
    result_index = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                        and ast.unparse(n).startswith("res = adder.add_one_req("))
    removal = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and ast.unparse(n).startswith("self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]"))
    wrapper = ast.parse(
        "def scan(self, adder, running_batch, rows, running_loras):\n"
        "    visited = []\n"
        "    for req, res in rows:\n        visited.append(req)\n"
        "    can_run_set = set(adder.can_run_list)\n"
        "    pass\n"
        "    return visited\n").body[0]
    wrapper.body[1].body.extend(loop.body[result_index + 1:])
    wrapper.body[3] = removal
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(path), "exec"), env)
    return NS(**env), shape


class TestExternalPickDeferCPU(unittest.TestCase):
    def test_pending_selection_keeps_request_and_restores_scratch(self):
        native, shape = native_blocks()
        for scratch in (None, object()):
            req = NS(prefix_len=0, host_hit_length=257, full_untruncated_fill_ids=range(600))
            adder = NS(kv_shard_scratch_spec=scratch, kv_shard_block_bound_pages=10,
                       kv_shard_chunk_pages=8)
            before = shape(257, 343, 1, False, 0, False)
            result = native.commit(adder, req, 0, NS(commit_selected=lambda *a: None), before, (3, 2))
            self.assertIs(result, native.AddReqResult.DEFER)
            self.assertEqual((req.prefix_len, req.host_hit_length), (0, 257))
            self.assertEqual((adder.kv_shard_block_bound_pages, adder.kv_shard_chunk_pages),
                             (10, 8) if scratch is None else (3, 2))

    def test_no_pick_does_not_query_external_readiness(self):
        native, shape = native_blocks()
        before = shape(0, 600, 1, False, 0, False)
        linker = NS(commit_selected=lambda *a: self.fail("no pick queried readiness"))
        self.assertIs(native.commit(NS(), NS(), None, linker, before, None), before)

    def test_deferral_continues_queue_and_reverts_only_temporary_state(self):
        native, _ = native_blocks()
        pending, ready = object(), object()
        reverted = []
        sched = NS(waiting_queue=[pending, ready], _revert_unadmitted_mamba=reverted.append, enable_lora=False)
        adder = NS(can_run_list=[ready])
        batch = NS(batch_is_full=False, is_empty=lambda: True)
        rows = [(pending, native.AddReqResult.DEFER), (ready, native.AddReqResult.CONTINUE)]
        self.assertEqual(native.scan(sched, adder, batch, rows, set()), [pending, ready])
        self.assertEqual(sched.waiting_queue, [pending])
        self.assertEqual(reverted, [pending])
        self.assertFalse(batch.batch_is_full)

    def test_existing_capacity_stops_still_stop(self):
        native, _ = native_blocks()
        for result in (native.AddReqResult.NO_TOKEN, native.AddReqResult.OTHER):
            first, second = object(), object()
            reverted = []
            sched = NS(waiting_queue=[first, second], _revert_unadmitted_mamba=reverted.append, enable_lora=False)
            batch = NS(batch_is_full=False, is_empty=lambda: True)
            rows = [(first, result), (second, native.AddReqResult.CONTINUE)]
            self.assertEqual(native.scan(sched, NS(can_run_list=[]), batch, rows, set()), [first])
            self.assertEqual(sched.waiting_queue, [first, second])
            self.assertEqual(reverted, [first])

    def test_deferred_request_does_not_spend_lora_capacity(self):
        native, _ = native_blocks()
        class Request:
            pass
        pending, ready = Request(), Request()
        pending.lora_id, ready.lora_id = "pending", "ready"
        sched = NS(waiting_queue=[pending, ready], _revert_unadmitted_mamba=lambda req: None,
                   enable_lora=True)
        rows = [(pending, native.AddReqResult.DEFER), (ready, native.AddReqResult.CONTINUE)]
        active = {"existing"}
        native.scan(sched, NS(can_run_list=[ready]), NS(), rows, active)
        self.assertEqual(active, {"existing", "ready"})


if __name__ == "__main__":
    unittest.main()
