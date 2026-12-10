"""Isolated engine register-budget probes; no serving default is changed.

The only source edits are KDA_CG0_REGS and KDA_CG1_REGS. The 8 CG0 warps,
4 CG1 warps, and 4 service warps still request exactly 65536 registers:
32 * (8*cg0 + 4*cg1 + 4*56). All math, barriers, tiles, and SILFIX stay intact.
Source copies and manifests are generated in the cluster task storage next to
SGLANG_CACHE_DIR, or in KDANORM_CORE_SRC_DIR when explicitly supplied.
KDANORM_CORE_REFERENCE_SOURCE may point to a preserved original served file;
the source must still match SERVED_SHA256 exactly.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

from core_candidates import _compiled_resolver, compare_with_served
from kda_cases import make_core

SERVED_BLOB = "53d537cea6113d95750c88c920dc29f2c1e09cfe"
SERVED_SHA256 = "21fb9839d98e81a99b01203f3f0ca350b5219f8268fac02e82f560a9558c473b"


def _reference_source():
    """Read the exact served source, optionally preserved outside the worktree.

    Set KDANORM_CORE_REFERENCE_SOURCE after production changes alter the
    imported vendored source. An override never bypasses the original hash.
    """
    override = os.environ.get("KDANORM_CORE_REFERENCE_SOURCE")
    if override:
        source_path = Path(override)
    else:
        served = importlib.import_module("flashinfer.kda_kernels.kda_chunked_bt16")
        source_path = Path(served.__file__)
    raw = source_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SERVED_SHA256:
        raise ValueError(f"requires exact served v0.7.4+SILFIX source: {source_path}")
    return source_path, raw


def _reference_module():
    """Load the original ABI for direct-host controls when an override is set."""
    source_path, _ = _reference_source()
    if not os.environ.get("KDANORM_CORE_REFERENCE_SOURCE"):
        return importlib.import_module("flashinfer.kda_kernels.kda_chunked_bt16")
    name = f"kdanorm_served_reference_{SERVED_SHA256[:12]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, source_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module


def _load_candidate(cg0, cg1):
    if 32 * (8 * cg0 + 4 * cg1 + 4 * 56) != 65536:
        raise ValueError("register allocation must preserve the served CTA total")
    source_path, raw = _reference_source()
    source = raw.decode()
    replacements = {
        "KDA_CG0_REGS: int = 160": f"KDA_CG0_REGS: int = {cg0}",
        "KDA_CG1_REGS: int = 136": f"KDA_CG1_REGS: int = {cg1}",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one source constant: {old}")
        source = source.replace(old, new)
    candidate_hash = hashlib.sha256(source.encode()).hexdigest()
    name = f"kdanorm_bt16_r{cg0}_{cg1}_{candidate_hash[:12]}"
    if name in sys.modules:
        return sys.modules[name], sys.modules[name]._kdanorm_provenance
    path_string = os.environ.get("KDANORM_CORE_SRC_DIR")
    if path_string:
        directory = Path(path_string)
    elif os.environ.get("SGLANG_CACHE_DIR"):
        directory = Path(os.environ["SGLANG_CACHE_DIR"]).parent / "core-tuning-src"
    else:
        raise ValueError("set SGLANG_CACHE_DIR or KDANORM_CORE_SRC_DIR to cluster task storage")
    directory.mkdir(parents=True, exist_ok=True)
    candidate_path = directory / f"{name}.py"
    candidate_path.write_text(source)
    provenance = dict(
        served_source=str(source_path),
        served_git_blob=SERVED_BLOB,
        served_sha256=SERVED_SHA256,
        candidate_source=str(candidate_path),
        candidate_sha256=candidate_hash,
        source_edits=replacements,
        cg0_registers=cg0,
        cg1_registers=cg1,
        service_registers=56,
        total_registers=65536,
        math_changed=False,
        silfix_preserved=True,
    )
    candidate_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    spec = importlib.util.spec_from_file_location(name, candidate_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    module._kdanorm_provenance = provenance
    return module, provenance


def make_register_case(torch, device, base, cg0, cg1):
    import cutlass
    from flashinfer import kda_prefill_cute

    module, provenance = _load_candidate(cg0, cg1)
    compiled = module.compile(
        dtype=cutlass.BFloat16,
        state_dtype=cutlass.Float32,
        gate_dtype=cutlass.BFloat16,
        safe_gate=True,
        gate_lower_bound=-5.0,
        has_state_in=True,
        has_state_out=True,
        has_state_ckpt=False,
        has_state_indices=True,
        has_checkpoint_state_indices=False,
        mode="engine",
    )

    def run():
        with _compiled_resolver(kda_prefill_cute, compiled):
            return base["fn"]()

    candidate = {k: v for k, v in base.items() if k not in ("name", "fn", "note")}
    candidate.update(
        name=f"kda_core_engine_regs_{cg0}_{cg1}",
        fn=run,
        eager_only=True,
        provenance=provenance,
        note=base["note"] + f"; isolated register rebalance CG0={cg0}, CG1={cg1}, service=56, same 65536 registers/CTA; exact source except two constants; numerical equality requires check",
    )
    candidate["check"] = lambda: compare_with_served(torch, base, candidate)
    return candidate


def make_cases(torch, device):
    base = make_core(torch, device)
    base["eager_only"] = True
    yield base
    for cg0, cg1 in ((152, 152), (144, 168)):
        try:
            yield make_register_case(torch, device, base, cg0, cg1)
        except Exception:
            yield dict(name=f"kda_core_engine_regs_{cg0}_{cg1}", error=traceback.format_exc())
