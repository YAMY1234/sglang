"""Execute the real KDA projection control flow with CPU-only stream spies.

Run with Python's standard library; no torch/SGLang installation is needed.
This checks dispatch and dependency ordering, not CUDA or numerical correctness.
"""

import ast
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch


WORKTREE = Path(__file__).resolve().parents[2]
SRT = WORKTREE / "python/sglang/srt"
# Exact --cuda-graph-bs-decode from this task's stage/owner94.args; six rows/request.
BUCKETS = (8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68,
           72, 76, 80, 84, 88, 92, 94, 96, 100, 104, 108, 112, 116)


def load_definitions(path, names, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef)
                     and n.name == class_name)
    selected = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
         namespace)


class Tensor:
    def __init__(self, rows, width, dtype="bf16", name="hidden"):
        self.shape, self.dtype, self.name = (rows, width), dtype, name


class Backend:
    def __init__(self, name):
        self.name = name

    def is_flashinfer_cutlass(self):
        return self.name == "cutlass"

    def is_flashinfer_cutedsl(self):
        return self.name == "cutedsl"


class Stream:
    def __init__(self, harness, name):
        self.harness, self.name = harness, name

    def wait_stream(self, other):
        self.harness.events.append(("wait", self.name, other.name))


class Projection:
    def __init__(self, harness, name, width):
        self.harness, self.name, self.width = harness, name, width
        self.quant_method = SimpleNamespace(
            mxfp8_dense_backend=Backend("cutedsl"), use_mxfp8=True,
            use_marlin=False, block_fp8_as_mxfp8=False)
        self.inputs = []

    def __call__(self, value):
        self.inputs.append(value)
        self.harness.events.append(("project", self.name, self.harness.current.name))
        return Tensor(self.harness.rows, self.width,
                      dtype=getattr(value, "dtype", "bf16"), name=self.name), None


class Harness:
    def __init__(self, rows=564, dtype="bf16", enabled=True, capture=True,
                 basisb=True, side=True, generic_sp=False):
        self.rows, self.capture, self.events = rows, capture, []
        self.main, self.side = Stream(self, "main"), Stream(self, "side")
        self.current = self.main
        self.hidden = Tensor(rows, 7168, dtype)
        cuda = SimpleNamespace(current_stream=lambda: self.current, stream=self.stream)
        torch = SimpleNamespace(Tensor=Tensor, bfloat16="bf16", cuda=cuda,
                                split=self.split)
        marker = ModuleType("sglang.srt.layers.quantization.mxfp8_input")
        marker.__dict__.update(torch=torch, NamedTuple=NamedTuple)
        load_definitions(SRT / "layers/quantization/mxfp8_input.py",
                         ("Mxfp8SwizzledInput", "accepts_mxfp8_swizzled_input"),
                         marker.__dict__)
        quant = ModuleType("sglang.srt.layers.quantization.fp8_utils")
        quant.flashinfer_mxfp8_quantize = self.quantize
        runtime = ModuleType("sglang.srt.runtime_context")
        runtime.get_forward = lambda: SimpleNamespace(sp_active=generic_sp)
        self.modules = {marker.__name__: marker, quant.__name__: quant,
                        runtime.__name__: runtime}
        self.marker = marker.Mxfp8SwizzledInput
        namespace = dict(torch=torch, get_is_capture_mode=lambda: self.capture,
                         _is_hip=False)
        load_definitions(SRT / "models/kimi_k3.py",
                         ("_unfused_b_f", "forward_qkvbfg_fused"), namespace,
                         class_name="KimiK3DeltaAttention")
        self.owner = SimpleNamespace(
            use_full_rank_gate=True, _bfa_w=None, _basisb_bfao=basisb,
            _share_kda_input_quant=enabled, _bfa_alt_stream=self.side if side else None,
            _bfa_bs_limit=1344, split_sizes=(9216, 3072),
            fused_qkvg_proj=Projection(self, "qkvg", 12288),
            b_proj=Projection(self, "beta", 24),
            f_a_proj=Projection(self, "fa", 128),
            f_b_proj=Projection(self, "fb", 3072))
        self.owner._unfused_b_f = MethodType(namespace["_unfused_b_f"], self.owner)
        self.forward = namespace["forward_qkvbfg_fused"]

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def quantize(self, hidden, **kwargs):
        assert hidden is self.hidden
        assert kwargs == dict(is_sf_swizzled_layout=True, alignment=32)
        self.events.append(("quantize", self.current.name))
        return Tensor(self.rows, 7168, "fp8"), object()

    @staticmethod
    def split(value, sizes, dim):
        assert dim == -1
        return tuple(Tensor(value.shape[0], size, name=name)
                     for size, name in zip(sizes, ("qkv", "gate")))

    @property
    def input_projections(self):
        return (self.owner.fused_qkvg_proj, self.owner.b_proj, self.owner.f_a_proj)

    def run(self, defer=False):
        with patch.dict(sys.modules, self.modules):
            return self.forward(self.owner, self.hidden, defer_f_b=defer)


class SharedInputQuantControlFlow(unittest.TestCase):
    def assert_shared(self, harness, defer=False):
        outputs = harness.run(defer)
        values = [proj.inputs[0] for proj in harness.input_projections]
        self.assertIsInstance(values[0], harness.marker)
        self.assertTrue(all(value is values[0] for value in values))
        self.assertEqual(harness.events, [
            ("quantize", "main"), ("wait", "side", "main"),
            ("project", "qkvg", "main"), ("project", "beta", "side"),
            ("project", "fa", "side"),
            *([] if defer else [("project", "fb", "side")]),
            ("wait", "main", "side")])
        self.assertEqual([value.shape for value in outputs], [
            (harness.rows, 9216), (harness.rows, 24),
            (harness.rows, 128 if defer else 3072), (harness.rows, 3072)])
        if defer:
            self.assertEqual(harness.owner.f_b_proj.inputs, [])
        else:
            fa = harness.owner.f_b_proj.inputs[0]
            self.assertIsInstance(fa, Tensor)
            self.assertEqual((fa.name, fa.dtype), ("fa", "bf16"))

    def assert_original_input(self, harness, fork):
        harness.run()
        for proj in harness.input_projections:
            self.assertEqual(len(proj.inputs), 1)
            self.assertIs(proj.inputs[0], harness.hidden)
        self.assertNotIn("quantize", [event[0] for event in harness.events])
        self.assertEqual([event for event in harness.events if event[0] == "wait"],
                         [("wait", "side", "main"), ("wait", "main", "side")]
                         if fork else [])
        self.assertEqual(harness.owner.f_b_proj.inputs[0].dtype, harness.hidden.dtype)

    def test_all_owner94_buckets_and_side_cap(self):
        for rows in (6, *(6 * bucket for bucket in BUCKETS), 1344):
            for defer in (False, True):
                with self.subTest(rows=rows, defer=defer):
                    self.assert_shared(Harness(rows=rows), defer)

    def test_original_path_fallbacks(self):
        cases = [
            ({"enabled": False}, True), ({"capture": False}, False),
            ({"rows": 0}, False), ({"rows": 1345}, False),
            ({"dtype": "fp16"}, True), ({"dtype": "fp32"}, True),
            ({"basisb": False}, False), ({"side": False}, False),
            ({"generic_sp": True}, True),
        ]
        for kwargs, fork in cases:
            with self.subTest(**kwargs):
                self.assert_original_input(Harness(**kwargs), fork)

    def test_every_consumer_must_accept_the_layout(self):
        for index in range(3):
            for mode in ("missing", "deepgemm", "trtllm", "marlin", "not_mxfp8"):
                with self.subTest(consumer=index, mode=mode):
                    harness = Harness()
                    method = harness.input_projections[index].quant_method
                    if mode == "missing":
                        method.mxfp8_dense_backend = None
                    elif mode == "marlin":
                        method.use_marlin = True
                    elif mode == "not_mxfp8":
                        method.use_mxfp8 = False
                    else:
                        method.mxfp8_dense_backend = Backend(mode)
                    self.assert_original_input(harness, fork=True)
        # Both accepted backends consume the same producer contract.
        harness = Harness()
        harness.owner.b_proj.quant_method.mxfp8_dense_backend = Backend("cutlass")
        self.assert_shared(harness)


if __name__ == "__main__":
    unittest.main(verbosity=2)
