# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Kimi Q-absorption epilogue fusion; attention/indexer stay unchanged.

Reuses the existing born-FP8 prepare handshake and the existing 128x64 kernel.
Only eager M16384, H96, no-RoPE TRTLLM prefill is covered. The backend instance
consumes the prebuilt Q at its existing concat/cast boundary.
"""

import os

import torch


class _QConsumer:
    def __init__(self, backend):
        self.backend = backend
        self.pending = None
        self.sentinel = None
        self.output = None
        original = backend._trtllm_q_fp8

        def consume(q, q_rope, num_heads, pad_heads=True):
            if self.pending is None:
                return original(q, q_rope, num_heads, pad_heads=pad_heads)
            assert q is self.sentinel and num_heads == 96 and pad_heads
            assert tuple(q_rope.shape) == (16384, 96, 64)
            from sglang.srt.models import kimi_k3_gemm_tactics as tactics

            name = self.pending
            self.pending = None
            suffix = ".self_attn.q_absorbed_fp8"
            tactics.CALLS[suffix] = tactics.CALLS.get(suffix, 0) + 1
            tactics.PREFIX_CALLS[name] = tactics.PREFIX_CALLS.get(name, 0) + 1
            return self.output

        backend._trtllm_q_fp8 = consume

    def q8kv8_acquire_born_q_buffer(self, rows, heads, dim, device):
        assert (rows, heads, dim) == (16384, 96, 576) and self.pending is None
        buf = self.backend._trtllm_q_bufs.get(128)
        if buf is None or buf.shape[0] < rows:
            buf = torch.zeros((rows, 128, dim), dtype=torch.float8_e4m3fn, device=device)
            self.backend._trtllm_q_bufs[128] = buf
        self.output = buf[:rows]
        if self.sentinel is None:
            self.sentinel = torch.full(
                (1, 1, 1), float("nan"), dtype=torch.bfloat16, device=device
            ).expand(rows, heads, 512)
        return self.output

    def q8kv8_stash_born_q(self, rows, layer_id):
        assert rows == 16384 and layer_id == self.layer_id and self.pending is None
        self.pending = self.prefix

    def q8kv8_born_q_sentinel(self, rows, heads, dim, device):
        assert (rows, heads, dim) == (16384, 96, 512)
        return self.sentinel


def install_qabs_tactics(root, prefix=""):
    if os.environ.get("K31PF_R1210_QABS", "0") != "1":
        return []
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla

    installed = []
    for relative, attn in root.named_modules():
        if type(attn).__name__ != "KimiK3MLAAttention" or getattr(attn, "_r1210_qabs", False):
            continue
        name = ".".join(part for part in (prefix, relative) if part)

        def eligible(batch, scaling, *, attn=attn, name=name):
            from sglang.srt.layers.attention.dsa_backend import is_dsa_enable_prefill_cp
            from sglang.srt.model_executor.forward_batch_info import ForwardMode
            from sglang.srt.model_executor.forward_context import get_attn_backend
            from sglang.srt.model_executor.runner import get_is_capture_mode
            from sglang.srt.models import kimi_k3_gemm_tactics as tactics

            if (
                not tactics._ENABLED
                or scaling is not None
                or batch.forward_mode != ForwardMode.EXTEND
                or batch.extend_num_tokens != 16384
                or attn.rotary_emb is not None
                or attn.current_attention_backend != "dsa"
                or attn.dcp_size != 1
                or attn.num_local_heads != 96
                or (attn.qk_nope_head_dim, attn.kv_lora_rank, attn.qk_rope_head_dim) != (128, 512, 64)
                or attn.use_deep_gemm_bmm
                or attn.w_kc.dtype != torch.bfloat16
                or tuple(attn.w_kc.shape) != (96, 128, 512)
                or torch.cuda.get_device_capability(attn.w_kc.device) != (10, 7)
                or forward_mla.is_kv_b_lora_active(attn)
                or forward_mla._SGLANG_EXPERIMENTAL_LORA_OPTI
                or is_dsa_enable_prefill_cp()
                or forward_mla.is_in_breakable_cuda_graph()
                or forward_mla.is_in_full_prefill_graph()
                or get_is_capture_mode()
                or torch.cuda.is_current_stream_capturing()
                or os.environ.get("SGLANG_OPT_Q8KV8_QPREP_VARIANT", "auto") != "auto"
            ):
                return None
            backend = get_attn_backend()
            backend = getattr(backend, "full_attn_backend", backend)
            if (
                getattr(backend, "dsa_prefill_impl", None) != "trtllm"
                or not getattr(backend, "_trtllm_fused_q", False)
                or backend.kv_cache_dtype != torch.float8_e4m3fn
                or backend.use_mha
                or backend.attn_dcp_size != 1
                or getattr(backend, "_q8kv8_born_q_tbo", False)
                or getattr(backend, "hisparse_coordinator", None) is not None
            ):
                return None
            adapter = getattr(backend, "_r1210_qabs_consumer", None)
            if adapter is None:
                adapter = backend._r1210_qabs_consumer = _QConsumer(backend)
            assert adapter.pending is None
            adapter.prefix = name + ".q_absorbed_fp8"
            adapter.layer_id = attn.attn_mqa.layer_id
            return adapter

        attn._q8kv8_born_fp8_q_backend = eligible
        attn._r1210_qabs = True
        installed.append(name + ".q_absorbed_fp8")
    if installed:
        forward_mla._ENABLE_DSA_Q8KV8_BORN_FP8_Q = True
    return installed
