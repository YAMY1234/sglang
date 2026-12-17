# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/src/fi_numerics/moe_ep_batch_invariant/mxfp8_device.py (vllm.* imports rewritten to sglang.srt.layers.moe.k31_genphase.vk; code otherwise unchanged)
"""MXFP8 device leaves; existing MXFP4/NVFP4 interpretations stay unchanged."""

import cutlass

from .mxfp4_device import PackedF32 as _PackedF32
from .mxfp4_device import ScalarF32 as _ScalarF32


class ScalarF32(_ScalarF32):
    @staticmethod
    def cvt_out(value, fmt):
        if fmt == "e5m2":
            return value.to(cutlass.Float8E5M2)
        return _ScalarF32.cvt_out(value, fmt)


class PackedF32(_PackedF32):
    @staticmethod
    def cvt_out(value, fmt):
        return (ScalarF32.cvt_out(value[0], fmt), ScalarF32.cvt_out(value[1], fmt))
