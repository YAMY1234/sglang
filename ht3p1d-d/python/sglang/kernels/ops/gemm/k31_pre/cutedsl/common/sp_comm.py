# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# K31 KPK v0.1 (wkda WKDAR154.4, 11-30 PST, Claude Code; internal only, rule 25). Modified by NVIDIA: only positive_zero32,
# copied verbatim from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/sp_comm.py, so
# gemm/sm107/push_epilogue.py imports without vLLM's SP comm stack (the push epilogue itself is never compiled here).
from cutlass import Uint32

from .primitives import asm


@asm(Uint32, pure=True)
def positive_zero32(word):
    """``word``, or 0 where it is the Lamport sentinel 0x80000000 (BF16 pair (+0,
    -0)): stock's ``sanitize_lamport_payload``. A published 16-byte chunk never holds
    the sentinel, so a reader that polls it cannot mistake data for unpublished."""
    code = "{ .reg .pred p; setp.eq.u32 p,$1,0x80000000; selp.b32 $0,0,$1,p; }"
    return code, "=r,r", (Uint32(word),)
