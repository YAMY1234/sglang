# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/common/ops/moe_tail_fusion/__init__.py
# Modified by NVIDIA (wattn P7b, 12-01-2026, K3.1 internal): import root 'vllm.' renamed 'sglang.kernels.ops.attention.k31v.'; code otherwise unchanged.

"""Building blocks shared by the CuTe DSL kernels that fuse a MoE layer's tail
(top-k finalize, TP all-reduce, norms) across models."""
