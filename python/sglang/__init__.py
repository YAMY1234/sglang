"""SGLang public API."""

import platform as _platform
import sys as _sys

from sglang.srt.debug_utils.rocprofiler_register import torch_built_with_hip as _is_hip

# sglang.srt.environ must run before the rest of this file's imports
# (hf_transformers_patches, lang.api, ...), which pull in torch and
# FlashInfer: those claim these cache dirs early, and the first value set is
# the one that sticks. Safe here -- environ has no heavy dependency (no torch).
from sglang.srt.environ import (
    redirect_third_party_caches as _redirect_third_party_caches,
)

_redirect_third_party_caches()

if _is_hip():
    from sglang.srt.debug_utils.rocprofiler_register import (
        clear_inherited_rocprofiler_registration as _clear_inherited_rocprofiler_registration,
    )

    _clear_inherited_rocprofiler_registration()

if _sys.platform == "darwin" and _platform.machine() == "arm64":
    from sglang._platform_stubs import install_platform_stubs as _install_platform_stubs

    _install_platform_stubs()

from sglang.srt.utils.hf_transformers_patches import apply_all as _apply_hf_patches

_apply_hf_patches()

from sglang.lang.api import (
    Runtime,
    assistant,
    assistant_begin,
    assistant_end,
    flush_cache,
    function,
    gen,
    gen_int,
    gen_string,
    get_server_info,
    image,
    select,
    separate_reasoning,
    set_default_backend,
    system,
    system_begin,
    system_end,
    user,
    user_begin,
    user_end,
    video,
)
from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint
from sglang.lang.choices import (
    greedy_token_selection,
    token_length_normalized,
    unconditional_likelihood_normalized,
)
from sglang.lang.global_config import global_config

# Lazy backend clients
from sglang.utils import LazyImport
from sglang.version import __version__

Anthropic = LazyImport("sglang.lang.backend.anthropic", "Anthropic")
Crusoe = LazyImport("sglang.lang.backend.crusoe", "Crusoe")
LiteLLM = LazyImport("sglang.lang.backend.litellm", "LiteLLM")
OpenAI = LazyImport("sglang.lang.backend.openai", "OpenAI")
VertexAI = LazyImport("sglang.lang.backend.vertexai", "VertexAI")

# Runtime API
ServerArgs = LazyImport("sglang.srt.server_args", "ServerArgs")
Engine = LazyImport("sglang.srt.entrypoints.engine", "Engine")

__all__ = [
    "Anthropic",
    "Crusoe",
    "Engine",
    "LiteLLM",
    "OpenAI",
    "Runtime",
    "RuntimeEndpoint",
    "ServerArgs",
    "VertexAI",
    "__version__",
    "assistant",
    "assistant_begin",
    "assistant_end",
    "flush_cache",
    "function",
    "gen",
    "gen_int",
    "gen_string",
    "get_server_info",
    "global_config",
    "greedy_token_selection",
    "image",
    "select",
    "separate_reasoning",
    "set_default_backend",
    "system",
    "system_begin",
    "system_end",
    "token_length_normalized",
    "unconditional_likelihood_normalized",
    "user",
    "user_begin",
    "user_end",
    "video",
]

# L42/L55 12-08: the harness's /aria-source-control/sitecustomize.py shadows sglang/_l55gc/sitecustomize.py on PYTHONPATH,
# so load the L55 GC/validate hooks here, once per process, when any L55_* switch is set.
import os as _l55_os
import sys as _l55_sys

if not str(getattr(_l55_sys.modules.get("sitecustomize"), "__file__", "")).endswith("_l55gc/sitecustomize.py"):
    if any(_l55_os.environ.get(_k) for _k in ("L55_GC_LOG_MS", "L55_GC_FREEZE_S", "L55_FAST_VALIDATE", "FP_METRICS_TTL_S", "MP_STREAM_FASTPATH")) and "sglang._l55gc.sitecustomize" not in _l55_sys.modules:
        from sglang._l55gc import sitecustomize as _l55_hooks

        if _l55_os.environ.get("L55_FAST_VALIDATE") == "1" and _l55_hooks._TARGET in _l55_sys.modules:
            _l55_hooks._l55_patch_validate(_l55_sys.modules[_l55_hooks._TARGET])
