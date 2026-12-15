"""Load the bundled Rust TreeCore extension or a fingerprinted local build."""

import os
from pathlib import Path

# Loading torch first makes its libtorch dependencies resident before dlopen.
import torch

from sglang.srt.rust_extensions import load_rust_extension
from sglang.srt.rust_extensions.torch_build import torch_build_configuration

_PYTHON_MODULE = "sglang.srt.mem_cache.rust_tree_core.mem_cache"
_INSPECTION_MODULE = "sglang.srt.mem_cache.rust_tree_core.mem_cache_inspection"
_CRATE_DIR = Path(__file__).resolve().parents[5] / "rust" / "sglang-radix-tree"
_TORCH_COMPAT_HEADER = _CRATE_DIR / "torch_compat.h"


def _load_mounted_tree_core(path: str):
    """SGLANG_K31_TREE_CORE_SO: a TreeCore extension built outside the image and mounted at
    run time (same crate and torch ABI), checked against SGLANG_K31_TREE_CORE_SO_SHA256."""
    import hashlib
    import logging
    import sys

    from sglang.srt.rust_extensions.loader import _load_extension_from_path

    log = logging.getLogger(__name__)
    want = os.environ.get("SGLANG_K31_TREE_CORE_SO_SHA256", "").strip().lower()
    # Fail closed: a mounted native module loads only against a pinned digest.
    if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
        raise RuntimeError(
            f"SGLANG_K31_TREE_CORE_SO {path}: SGLANG_K31_TREE_CORE_SO_SHA256 must be the "
            f"file's 64-hex sha256 (got {want!r}); refusing to load an unverified extension"
        )
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != want:
        raise RuntimeError(
            f"SGLANG_K31_TREE_CORE_SO {path}: sha256 {got} != expected {want}"
        )
    loaded = sys.modules.get(_PYTHON_MODULE)
    if loaded is not None and os.path.realpath(
        loaded.__file__ or ""
    ) != os.path.realpath(path):
        log.warning(
            "K31 TreeCore extension: %s already loaded from %s; the mounted %s is not used",
            _PYTHON_MODULE,
            loaded.__file__,
            path,
        )
        return loaded
    module = _load_extension_from_path(_PYTHON_MODULE, Path(path))
    log.info(
        "K31 TreeCore extension: mounted %s sha256=%s (SGLANG_K31_TREE_CORE_SO)",
        path,
        got[:16],
    )
    return module


def load_tree_core_extension(*, inspection: bool = False):
    """Load the production binding or the test-only inspection variant."""
    mounted = os.environ.get("SGLANG_K31_TREE_CORE_SO", "")
    if mounted and not inspection:
        return _load_mounted_tree_core(mounted)
    build = torch_build_configuration(
        compat_header=_TORCH_COMPAT_HEADER,
        python_module=_PYTHON_MODULE,
        torch_module=torch,
    )
    return load_rust_extension(
        _PYTHON_MODULE,
        additional_features=("inspection",) if inspection else (),
        extension_module=_INSPECTION_MODULE if inspection else None,
        build_environment=build.environment,
        build_fingerprint=build.fingerprint,
    )


bindings = load_tree_core_extension()

DecLockRefParamsBinding = bindings.DecLockRefParamsBinding
InsertParamsBinding = bindings.InsertParamsBinding
MatchParamsBinding = bindings.MatchParamsBinding
RustBigramUnifiedTreeCoreBinding = bindings.RustBigramUnifiedTreeCoreBinding
RustUnifiedTreeCoreBinding = bindings.RustUnifiedTreeCoreBinding
TreeCoreInitParamsBinding = bindings.TreeCoreInitParamsBinding
