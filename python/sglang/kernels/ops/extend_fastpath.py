"""Opt-in exact launch-shape fast paths for GDN extend (prefill) kernels.

Ported from origin/qwen38-fn-rubin b72221178d (``extend_fastpath.py``), GDN part only
(the MoE / hyper-connection switches of the original do not apply to dense models).
All paths are pure Triton and arch-agnostic (SM90 included).

SGLANG_Q38C_EXTEND_FASTPATH=1 enables them; the legacy per-kernel kill switches
(SGLANG_X_GDN_FRONT_DISABLE, ..._L2NORM_DISABLE, ..._GATING_DISABLE) still win.
"""

import os

ENABLED = os.environ.get("SGLANG_Q38C_EXTEND_FASTPATH", "0") == "1"
_GDN_ENABLED = ENABLED and os.environ.get("SGLANG_X_GDN_FRONT_DISABLE", "0") != "1"
GDN_L2NORM_ENABLED = _GDN_ENABLED and (
    os.environ.get("SGLANG_X_GDN_FRONT_L2NORM_DISABLE", "0") != "1"
)
GDN_GATING_ENABLED = _GDN_ENABLED and (
    os.environ.get("SGLANG_X_GDN_FRONT_GATING_DISABLE", "0") != "1"
)
