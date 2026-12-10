"""Run original record inputs, layout, and driver without importing vLLM.

Only named host definitions are executed from the unchanged original files.
The score/select module is the port's import-only adaptation. Non-import AST
digests pin its full kernel/driver arithmetic and the original Q encoder.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import types

HERE = Path(__file__).resolve().parent
STEP_FUNCTIONS = {
    'group_bytes', 'publish_bytes', 'recovery_bytes', '_Group', '_host_copies',
    '_layout', '_chunk_segs', '_OnePublish', '_one_publish_layout',
}
STEP_CONSTANTS = {'_KEY', 'GROUP_ROWS', 'SCRATCH_BUDGET', 'ONE_PUBLISH', '_HOST_KEY'}
BENCH_FUNCTIONS = {'Chunk', 'mxfp4', 'keys_for', 'build', 'flagged'}
QUANT_FUNCTIONS = {'_fp32x2_to_fp4x2', '_mxfp4_quant', '_mxfp4_q_quant_kernel', 'mxfp4_q_quant'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ast_digest(path, *, functions=None, drop_imports=False):
    tree = ast.parse(Path(path).read_text())
    if functions is not None:
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
    if drop_imports:
        class WithoutImports(ast.NodeTransformer):
            def visit_Import(self, node):
                return None

            def visit_ImportFrom(self, node):
                return None
        tree = WithoutImports().visit(tree)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def selected_ast(path, functions, constants=()):
    """Keep original AST nodes, including decorators, defaults, and annotations."""
    nodes, got_functions, got_constants = [], set(), set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in functions:
            nodes.append(node)
            got_functions.add(node.name)
        elif isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if names & set(constants):
                nodes.append(node)
                got_constants |= names & set(constants)
    if got_functions != set(functions) or got_constants != set(constants):
        raise ValueError(f'{path}: incomplete original AST definitions: {got_functions}, {got_constants}')
    return ast.Module(body=nodes, type_ignores=[])


def load_record(torch, shapes):
    """Return original bench build() and provenance; every kernel is run locally."""
    pidx = importlib.import_module('sglang.kernels.ops.attention.dsa._indexer_vport.indexer')
    quant = importlib.import_module('sglang.kernels.ops.attention.dsa._indexer_vport.quant')
    source = json.loads((HERE / 'record_sources.json').read_text())
    for name in ('record_indexer_step.py', 'record_bench_hc.py'):
        if digest(HERE / name) != source[name]:
            raise ValueError(f'{name}: original record source SHA256 changed')
    if ast_digest(pidx.__file__, drop_imports=True) != source['kernel_nonimport_ast_sha256']:
        raise ValueError('record-original requires unchanged original score/select AST except imports')
    if ast_digest(quant.__file__, functions=QUANT_FUNCTIONS) != source['query_encoder_ast_sha256']:
        raise ValueError('record-original requires unchanged original query encoder AST')
    step_path = HERE / 'record_indexer_step.py'
    step_globals = dict(torch=torch, pidx=pidx, os=os)
    exec(compile(selected_ast(step_path, STEP_FUNCTIONS, STEP_CONSTANTS), str(step_path), 'exec'), step_globals)
    istep = types.SimpleNamespace(**{name: step_globals[name] for name in STEP_FUNCTIONS | STEP_CONSTANTS})

    def mqa_logits_mx_inputs(q, q_scale, weights):
        # Verbatim applicable SM100+/MXFP4 branch of original deep_gemm.py.
        # Original Q encoder always supplies q_scale here, so unit-scale cache
        # handling and unrelated platform/DeepGEMM imports are unnecessary.
        if q_scale is None:
            raise ValueError('record-original requires original MXFP4 Q scales')
        return q_scale, weights.to(torch.bfloat16)

    dev = torch.device('cuda', 0)
    hc_shapes = {k: v for k, v in shapes.items() if k != 'small'}
    hc_shapes['n136'] = [(16384, 136000 - 16384)]
    bench_globals = dict(torch=torch, dev=dev, H=pidx.HEADS, D=128, TOPK=2048,
                         SHAPES=hc_shapes, pidx=pidx, istep=istep,
                         mxfp4_q_quant=quant.mxfp4_q_quant,
                         mqa_logits_mx_inputs=mqa_logits_mx_inputs,
                         pairs_of=lambda segs: sum(r * c + r * (r + 1) // 2 for r, c in segs),
                         E2M1=torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=dev))
    bench_path = HERE / 'record_bench_hc.py'
    exec(compile(selected_ast(bench_path, BENCH_FUNCTIONS), str(bench_path), 'exec'), bench_globals)
    provenance = dict(
        implementation='original record own-input driver, host layout, Q encoder, and score/select arithmetic',
        image_delta='runs in current served SGLang image, not original frozen vLLM image; no vllm installation',
        original_input_generation='unchanged original build/keys_for/mxfp4/Chunk AST; seed=1209',
        original_host_layout='unchanged original indexer_step host definitions; same env-controlled ONE_PUBLISH',
        original_score_select='full non-import AST digest matches record source',
        original_q_encoder='function AST digest matches record source',
        q_weight_adapter='MXFP4 q_scale unchanged; weights.to(torch.bfloat16), as original SM100+ branch',
        source_sha256=source, current_kernel_sha256=digest(pidx.__file__),
        current_quant_sha256=digest(quant.__file__),
        one_publish=istep.ONE_PUBLISH,
        words={k: os.environ.get(k) for k in ('K31_PIDX_SAMPLES', 'K31_PIDX_TIESEG', 'K31_PIDX_ONE_PUBLISH')},
    )
    return bench_globals, provenance
