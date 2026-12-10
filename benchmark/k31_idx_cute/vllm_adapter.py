# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone adapter for the pinned vLLM record indexer, without vLLM installed.

Call load_record(record_root), then layer, info = build(segs, device, seed).
segs contains (new_rows, cached_prefix). layer() returns int32 top-2048 indices;
layer.groups and layer.output are also available for diagnostics.

Indexer/driver files are imported byte-for-byte from record_root. The launch
sequence, Chunk stand-in, and key fixture follow kroof1/binHC/bench_hc.py.
MXFP4 Q quantization and logits input adaptation execute exact AST nodes from
the pinned record sources, omitting only unrelated package imports.
This module does not initialize CUDA or import torch until explicitly loaded.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import types


_PREFIX = "vllm.models.kimi_k3.nvidia"
_COMMON = _PREFIX + ".specialized_decode.cutedsl.common"
_PREFILL = _PREFIX + ".specialized_prefill"
_WANT = {"indexer.py": "99f1d10dacf74019", "indexer_step.py": "ba59a90ace76f364"}
_HELPER_WANT = {
    "dsa_indexer_mxfp4.py": "8b96ccc45aa94d5e97ab177e6e5c4113450384d91e829a650816e1d9df399255",
    "deep_gemm.py": "b0b2830c76dcc13327cd615eb74522ce73d40ab5cf92cf8c3e9aa915fe1a6a3d",
}
_RECORD = None


def _package(name):
    if name in sys.modules:
        return sys.modules[name]
    parent_name, _, child = name.rpartition(".")
    parent = _package(parent_name) if parent_name else None
    module = types.ModuleType(name)
    module.__path__ = []
    module.__package__ = name
    sys.modules[name] = module
    if parent is not None:
        setattr(parent, child, module)
    return module


def _module(name):
    if name in sys.modules:
        return sys.modules[name]
    parent_name, _, child = name.rpartition(".")
    parent = _package(parent_name)
    module = types.ModuleType(name)
    module.__package__ = parent_name
    sys.modules[name] = module
    setattr(parent, child, module)
    return module


def _load_file(name, path):
    parent_name, _, child = name.rpartition(".")
    parent = _package(parent_name)
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != path.resolve():
            raise RuntimeError(f"{name} is already loaded from a different file")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    setattr(parent, child, module)
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        delattr(parent, child)
        raise
    return module


def _unused_platform(*args, **kwargs):
    raise RuntimeError("the record adapter supports _layout; platform dispatch is not shimmed")


def _load_fake_from_record(path):
    """Execute the record's exact fake function and dtype-map AST nodes only.

    The remainder of host.py imports an unrelated vLLM MoE to_cute helper.
    Indexer only imports fake, so no replacement for that dependency is needed.
    """
    import cutlass
    from cutlass.cute.runtime import make_fake_tensor
    import torch

    name = _COMMON + ".host"
    if name in sys.modules:
        raise RuntimeError("record host helper was already imported before load_record")
    parsed = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name == "fake":
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in ("_NAMES", "_DTYPES")
            for target in node.targets
        ):
            selected.append(node)
    if len(selected) != 3:
        raise RuntimeError("record host.py no longer has the expected fake helper")
    module = _module(name)
    module.__file__ = str(path)
    module.__dict__.update(math=math, cutlass=cutlass, torch=torch, make_fake_tensor=make_fake_tensor)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


def _exact_nodes(path, names):
    """Select complete original definitions, retaining their source locations."""
    parsed = ast.parse(path.read_text(), filename=str(path))
    selected, found = [], set()
    for node in parsed.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined = {node.name}
        elif isinstance(node, ast.Assign):
            defined = {target.id for target in node.targets if isinstance(target, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined = {node.target.id}
        else:
            defined = set()
        if defined & names:
            selected.append(node)
            found.update(defined & names)
    if found != names or len(selected) != len(names):
        raise RuntimeError(f"unexpected helper definitions in {path}: {sorted(found)}")
    return ast.Module(body=selected, type_ignores=[])


def _load_q_quant_from_record(path):
    """Load the four original Q-quantizer functions and MX-block constant."""
    import torch
    import triton
    import triton.language as tl

    module = _module(_PREFIX + ".ops.dsa_indexer_mxfp4")
    module.__file__ = str(path)
    # The format is explicitly fixed at 32 values per block in this source's
    # module docstring; avoid importing the unrelated sparse-attention layer.
    module.__dict__.update(torch=torch, triton=triton, tl=tl, MXFP4_BLOCK_SIZE=32)
    nodes = _exact_nodes(path, {
        "_MXFP4_BLOCK", "_fp32x2_to_fp4x2", "_mxfp4_quant",
        "_mxfp4_q_quant_kernel", "mxfp4_q_quant",
    })
    exec(compile(nodes, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _load_mx_inputs_from_record(path, platform):
    """Execute original dispatch/input helpers, without DeepGEMM lazy imports."""
    import torch

    module = _module("vllm.utils.deep_gemm")
    module.__file__ = str(path)
    module.__dict__.update(torch=torch, functools=functools, current_platform=platform)
    nodes = _exact_nodes(path, {
        "mqa_logits_use_mx_scales", "_UNIT_UE8M0_X4", "_unit_mx_scales",
        "mqa_logits_mx_inputs",
    })
    exec(compile(nodes, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def load_record(record_root):
    """Load the pinned indexer and driver without executing vLLM __init__.

    record_root contains vllm/models/kimi_k3/nvidia/... . No kernel text is
    rewritten. Missing package parents are namespace shims. Q quantization and
    input adaptation execute original AST definitions; their narrow platform
    provider reads CUDA availability and device-capability family from torch.
    The custom-op placeholder is unused by _layout.
    """
    global _RECORD
    root = Path(record_root).expanduser().resolve()
    if _RECORD is not None:
        if root != _RECORD.root:
            raise RuntimeError("a different record root is already loaded")
        return _RECORD
    base = root / "vllm/models/kimi_k3/nvidia"
    paths = {name: base / "specialized_prefill" / name for name in _WANT}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    for name, prefix in _WANT.items():
        if not hashes[name].startswith(prefix):
            raise RuntimeError(f"record SHA mismatch for {name}: {hashes[name]}")
    _package(_PREFILL)
    _package(_COMMON)
    primitive_path = base / "specialized_decode/cutedsl/common/primitives.py"
    host_path = base / "specialized_decode/cutedsl/common/host.py"
    _load_file(_COMMON + ".primitives", primitive_path)
    _load_fake_from_record(host_path)
    _module("vllm._custom_ops")
    platforms = _module("vllm.platforms")
    if not hasattr(platforms, "current_platform"):
        import torch
        platforms.current_platform = types.SimpleNamespace(
            is_device_capability=_unused_platform,
            is_cuda=lambda: torch.version.cuda is not None,
            is_device_capability_family=lambda capability:
                torch.cuda.get_device_capability()[0] == capability // 10,
        )
    quant_path = base / "ops/dsa_indexer_mxfp4.py"
    dg_path = root / "vllm/utils/deep_gemm.py"
    for path in (quant_path, dg_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != _HELPER_WANT[path.name]:
            raise RuntimeError(f"record SHA mismatch for {path.name}: {digest}")
        hashes[path.name] = digest
    quant = _load_q_quant_from_record(quant_path)
    dg = _load_mx_inputs_from_record(dg_path, platforms.current_platform)
    pidx = _load_file(_PREFILL + ".indexer", paths["indexer.py"])
    istep = _load_file(_PREFILL + ".indexer_step", paths["indexer_step.py"])
    hashes["primitives.py"] = hashlib.sha256(primitive_path.read_bytes()).hexdigest()
    hashes["host.py"] = hashlib.sha256(host_path.read_bytes()).hexdigest()
    _RECORD = types.SimpleNamespace(
        root=root, indexer=pidx, indexer_step=istep, sha256=hashes,
        mxfp4_q_quant=quant.mxfp4_q_quant, mx_inputs=dg.mqa_logits_mx_inputs,
        mx_scales=dg.mqa_logits_use_mx_scales,
    )
    return _RECORD


def _mxfp4(x):
    """bench_hc key fixture: lower-code argmin ties, packed E2M1 and UE8M0."""
    import torch

    n = x.shape[0]
    b = x.float().view(n, 4, 32)
    e = torch.ceil(torch.log2(b.abs().amax(-1).clamp_min(1e-30) / 6.0)).clamp(-127, 127)
    scaled = b / torch.exp2(e)[..., None]
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    mag = (scaled.abs()[..., None] - levels).abs().argmin(-1)
    code = (mag.to(torch.uint8) | ((scaled < 0).to(torch.uint8) << 3)).view(n, 128)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    scales = (e + 127).to(torch.uint8).contiguous().view(torch.int32).view(n)
    return packed, scales


class _Chunk:
    def __init__(self, torch, device, token_start, rows, computed, request):
        total = computed + rows
        self.token_start, self.token_end = token_start, token_start + rows
        self.cu_seqlen_ks = torch.zeros(rows, dtype=torch.int32, device=device)
        self.cu_seqlen_ke = torch.arange(computed + 1, total + 1, dtype=torch.int32, device=device)
        self.local_cu_seq_lens = torch.tensor([0, total], dtype=torch.int32, device=device)
        self.block_table = torch.full((1, 1), request, dtype=torch.int32, device=device)
        self.logits_inputs, self.pcp_deinterleave_idx = {}, None


def build(segs, device, seed=1209, *, kind="random"):
    """Return (callable layer, metadata) for the bench_hc per-layer pipeline.

    Construction/quantization/layout are outside timing. layer() includes the
    FP32-to-BF16 weight conversion and every indexer stage/allocation present
    in bench_hc. It excludes the key-cache gather, as bench_hc does.
    """
    import torch

    if _RECORD is None:
        raise RuntimeError("call load_record(record_root) before build")
    if kind not in ("random", "meanheavy"):
        raise ValueError("kind must be random or meanheavy")
    segs = [(int(rows), int(prefix)) for rows, prefix in segs]
    if not segs or any(rows <= 0 or prefix < 0 for rows, prefix in segs):
        raise ValueError("segs must contain positive new rows and nonnegative prefixes")
    device = torch.device(device)
    pidx, istep = _RECORD.indexer, _RECORD.indexer_step
    heads, dim, topk = pidx.HEADS, pidx.DIM, 2048
    gen = torch.Generator(device=device).manual_seed(seed)
    mu = torch.randn(dim, device=device, generator=gen)
    rows = sum(r for r, _ in segs)
    chunks, cursor = [], 0
    for i, (new, prefix) in enumerate(segs):
        chunks.append(_Chunk(torch, device, cursor, new, prefix, i + 1))
        cursor += new
    layout = istep._layout(chunks, device)
    one = isinstance(layout, istep._OnePublish)
    groups = [layout.pub] if one else list(layout)
    key_data = {}
    for group in groups:
        keys = torch.zeros((group.nk, 64), dtype=torch.uint8, device=device)
        ksf = torch.zeros((group.nk,), dtype=torch.int32, device=device)
        for _, _, n, base, _ in group.gathers:
            for offset in range(0, n, 65536):
                size = min(65536, n - offset)
                x = torch.randn(size, dim, device=device, generator=gen)
                if kind == "meanheavy":
                    x = mu + 0.16 * x
                packed, sf = _mxfp4(x)
                keys[base + offset : base + offset + size] = packed
                ksf[base + offset : base + offset + size] = sf
        key_data[id(group)] = keys, ksf

    # Same source distributions and original Q quantizer as bench_hc.
    iq = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16, generator=gen)
    iw = torch.randn(rows, heads, device=device, dtype=torch.bfloat16, generator=gen)
    q, q_scale, weights = _RECORD.mxfp4_q_quant(
        iq, iw, (dim**-0.5) * (heads**-0.5), heads)
    del iq, iw
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=device)

    def layer():
        for group in groups:
            sl = slice(group.r0, group.r1)
            _, w16 = _RECORD.mx_inputs(q[sl].view(torch.int8), q_scale[sl], weights[sl])
            w16 = w16.contiguous()
            q8, qs = q[sl].contiguous().view(torch.uint8), q_scale[sl].contiguous()
            keys, ksf = key_data[id(group)]
            dst = out[sl]
            args = (group.sp, q8, qs, keys, ksf, w16)
            if one:
                pidx.thresholds(*args)
                cand = pidx.publish(*args)
                pidx.cand_select(group.sp, cand, dst)
                del cand
                for recovery in layout.recs:
                    a, b = recovery.r0 - group.r0, recovery.r1 - group.r0
                    recovery.sp.row_bin[: 3 * (b - a)].copy_(group.sp.row_bin[3 * a : 3 * b])
                    pidx.recover(recovery.sp, q8[a:b], qs[a:b], keys, ksf, w16[a:b], dst[a:b])
            else:
                pidx.selective_topk(*args, dst)
        return out

    layer.groups = groups
    layer.output = out
    layer.layout = layout
    layer.inputs = dict(q=q, q_scale=q_scale, weights=weights, keys=key_data)
    pairs = sum(r * c + r * (r + 1) // 2 for r, c in segs)
    info = dict(
        segs=segs, rows=rows, pairs=pairs, n_pairs=pairs, seed=seed, kind=kind,
        layout="one_publish" if one else "regular", groups=len(groups),
        rec_groups=len(layout.recs) if one else 0,
        samples=[g.sp.samples for g in groups], nk=[g.nk for g in groups],
        sha256=dict(_RECORD.sha256), record_root=str(_RECORD.root),
        words={k: os.environ.get(k) for k in ("K31_PIDX_SAMPLES", "K31_PIDX_TIESEG", "K31_PIDX_ONE_PUBLISH")},
        samples_mode=pidx._SAMPLES_ENV, one_publish=istep.ONE_PUBLISH, tie_seg=pidx.TIE_SEG,
        mx_scale_dispatch=_RECORD.mx_scales(),
        timed_weight_cast="FP32 -> BF16 inside every layer call",
        fixture_notes=[
            "Pinned indexer.py/indexer_step.py and primitives.py are imported unchanged.",
            "host.fake and its dtype map execute exact record AST nodes; unrelated host helpers are omitted.",
            "Keys follow bench_hc nearest-magnitude argmin (lower-code ties), including its chunked RNG order.",
            "Queries and FP32-scaled head weights use the original mxfp4_q_quant function and Triton kernels outside timing.",
            "Original mqa_logits_mx_inputs and its dispatch helper execute exact AST nodes; torch supplies CUDA/capability-family queries.",
            "On the original MX-scale dispatch branch, FP32 head weights cast to BF16 while timed.",
            "seed is used directly; bench_hc's shape-name/kind seed offsets must be supplied by the caller if desired.",
            "No key-cache gather is timed, matching bench_hc; no full-model vLLM integration is represented.",
        ],
    )
    return layer, info


def flagged(layer):
    """Count recovery-flagged rows, with host synchronization; call outside timing."""
    return sum(int((g.sp.row_bin[1 : 3 * g.sp.t : 3] != 0).sum()) for g in layer.groups)
