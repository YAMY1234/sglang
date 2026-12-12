"""Outputs of a skipped GLM DSA target forward on a PP4/TP1 prefill worker."""

import logging

import torch
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.model_runner import ModelRunnerOutput
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class GLMWarmupOutput:
    """Declare a stage's layout at install time. Only token and request counts vary.

    At a shared-index pipeline boundary the dense and sparse kernels have
    different wire layouts. The native DSA dispatch selects between the two.
    """

    def __init__(self, runner, token=0):
        model = runner.model
        config = model.config
        parallel = get_parallel()
        if (
            config.architectures[0] != "GlmMoeDsaForCausalLM"
            or parallel.tp_size != 1
            or parallel.dp_size != 1
            or runner.pp_group.world_size != 4
            or model.capture_aux_hidden_states
        ):
            raise ValueError(
                "GLM warmup fill requires the GLM DSA target on PP4/TP1/DP1 "
                "without auxiliary hidden-state taps"
            )
        if not 0 <= token < config.vocab_size:
            raise ValueError(f"Warmup fill token {token} is outside the GLM vocabulary")
        self.token = token
        self.dtype = runner.dtype
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.last = runner.pp_group.is_last_rank
        self.topk = None
        if not self.last and dsa_layer_skips_topk(config, model.end_layer):
            self.topk = config.index_topk
            # DeepseekV2Model._dsa_forward_uses_topk reads this primary backend.
            self.backend = getattr(runner.attn_backend, "primary", runner.attn_backend)
            if not hasattr(self.backend, "set_dsa_prefill_impl"):
                raise ValueError("GLM warmup fill requires the DSA prefill backend")

        if self.last:
            layout = (
                f"next_token_logits[B,{self.vocab_size}] float32; "
                f"hidden_states FULL[T,{self.hidden_size}] / LAST[B,{self.hidden_size}] "
                f"{self.dtype}, absent on NULL; fill token {self.token}"
            )
        else:
            layout = f"hidden_states and residual[T,{self.hidden_size}] {self.dtype}"
            if self.topk is not None:
                layout += f"; sparse topk_indices[T,{self.topk}] int32"
        logger.info(
            "Warmup fill layout PP%d: %s", runner.pp_group.rank_in_group, layout
        )

    def make(self, forward_batch):
        tokens = forward_batch.input_ids.shape[0]
        device = forward_batch.input_ids.device
        if self.last:
            bs = forward_batch.batch_size
            logits = torch.full(
                (bs, self.vocab_size), -1e4, dtype=torch.float32, device=device
            )
            logits[:, self.token] = 0
            # EAGLE target prefill asks for FULL and feeds all T rows to NextN.
            mode = forward_batch.capture_hidden_mode
            hidden = None
            if mode.need_capture():
                rows = tokens if mode.is_full() else bs
                hidden = torch.zeros(
                    (rows, self.hidden_size), dtype=self.dtype, device=device
                )
            output = LogitsProcessorOutput(
                next_token_logits=logits,
                hidden_states=hidden,
                mm_input_embeds=forward_batch.mm_input_embeds,
            )
        else:
            topk = self.topk
            if topk is not None:
                # The skipped forward bypasses DSA metadata initialization. Refresh
                # its batch-local CPU decision before consulting use_mha.
                self.backend.set_dsa_prefill_impl(forward_batch)
                if self.backend.use_mha:
                    topk = None
            # The native proxy allocator emits the ordinary [T,H] residual pair
            # and, on sparse shared-index boundaries, [T,K] int32 topk_indices.
            with torch.device(device):
                tensors = allocate_pp_proxy_tensors(
                    max_num_tokens=tokens,
                    max_hidden_tokens=tokens,
                    hidden_size=self.hidden_size,
                    dtype=self.dtype,
                    pp_proxy_topk_size=topk,
                )
            output = PPProxyTensors(tensors)
        return ModelRunnerOutput(logits_output=output, can_run_graph=False)
