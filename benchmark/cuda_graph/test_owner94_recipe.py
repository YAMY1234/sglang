"""CPU contract checks for the opt-in owner94 recipe; no torch/GPU import.

Execute the actual production bucket/filter/guard functions with CPU context
stubs, rather than duplicating their decision logic. GPU correctness, graph
allocation, and engagement still need the four-rank integration test.
"""
import ast
import bisect
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
BASE = [8, 16, 24, 32] + list(range(36, 117, 4))
PATCH = json.loads(Path(__file__).with_name("dcp_owner94.json").read_text())["decode"]["bs"]


def production_function(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(matches) == 1, (path, name)
    node = matches[0]
    node.decorator_list = []
    code = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), path, "exec"), namespace)
    return namespace[name]


class Owner94RecipeTest(unittest.TestCase):
    def setUp(self):
        self.ctx = NS(graph=NS(cuda_graph_config=NS(decode=NS(bs=PATCH)), torch_compile_max_bs=116),
                      overlap=NS(enable_two_batch_overlap=False))
        self.parallel = NS(attn_tp_size=4, attn_cp_size=4)
        ns = dict(List=List, Optional=Optional, Sequence=Sequence, Tuple=Tuple, ModelRunner=object,
                  get_exec=lambda: self.ctx, get_parallel=lambda: self.parallel,
                  require_gathered_buffer=lambda: True, is_hip=lambda: False,
                  get_flags=lambda: NS(capture=NS(enable_torch_compile=False)),
                  DllmConfig=NS(from_server_args=lambda _: None),
                  ceil_align=lambda x, y: (x+y-1)//y*y, bisect=bisect)
        production_function("python/sglang/srt/utils/common.py", "get_cuda_graph_batch_size_alignment", ns)
        base = "python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py"
        self.capture = production_function(base, "get_batch_sizes_to_capture", ns)
        self.pad = production_function(base, "_pad_to_bucket", ns)
        self.owner = production_function("python/sglang/srt/layers/attention/dsa/dsa_dcp_sharded.py", "owner_call", ns)
        self.merge = NS(owner_merge=True, owner_cluster_rows=106, world=4, owner_slots=424)
        self.runner = NS(req_to_token_pool=NS(size=132), server_args=NS())

    def test_only_added_bucket_and_unchanged_capacity(self):
        self.assertEqual(sorted(set(BASE) | {94}), PATCH)
        self.assertEqual(max(BASE), max(PATCH))
        self.assertEqual(PATCH, self.capture(self.runner, 6)[0])
        # NO_DCP draft context: token alignment still admits the extra bucket.
        self.parallel.attn_cp_size = 1
        self.assertEqual(PATCH, self.capture(self.runner, 6)[0])

    def test_all_request_counts_and_control_coverage(self):
        changed = [r for r in range(1, 117) if self.pad(r, BASE) != self.pad(r, PATCH)]
        self.assertEqual(changed, [93, 94])
        for r in range(1, 117):
            bucket = self.pad(r, PATCH)
            self.assertGreaterEqual(bucket, r)
            self.assertEqual(bucket * 6 % 4, 0)
        for r in range(98, 117):
            self.assertEqual(self.pad(r, BASE), self.pad(r, PATCH))
        for r in (84, 112):
            self.assertEqual(self.pad(r, BASE), self.pad(r, PATCH))
        for buckets in (BASE, PATCH):
            with self.assertRaises(AssertionError):
                self.pad(117, buckets)

    def test_owner_guard_is_preserved_at_the_boundary(self):
        self.assertTrue(self.owner(self.merge, self.pad(94, PATCH)*6))
        self.assertFalse(self.owner(self.merge, self.pad(94, BASE)*6))
        self.assertFalse(self.owner(self.merge, 565))
        self.merge.owner_slots = 423
        self.assertFalse(self.owner(self.merge, 564))
        self.merge.owner_slots = 424
        self.merge.owner_merge = False
        self.assertFalse(self.owner(self.merge, 564))

    def test_other_spec_width_and_overlap_still_use_existing_filter(self):
        # The recipe does not override any runtime alignment requirement.
        self.assertNotIn(94, self.capture(self.runner, 1)[0])
        self.ctx.overlap.enable_two_batch_overlap = True
        self.assertNotIn(94, self.capture(self.runner, 6)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
