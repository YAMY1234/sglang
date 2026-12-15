# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/common/ops/moe_tail_fusion/__init__.py (wcore WCORER153.3 Tier 0 vendoring; file otherwise unmodified)

"""Building blocks shared by the CuTe DSL kernels that fuse a MoE layer's tail
(top-k finalize, TP all-reduce, norms) across models."""
