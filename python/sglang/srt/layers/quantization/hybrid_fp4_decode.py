"""FP8 prefill + NVFP4 decode on one model (TP=1, SM80-SM90 Marlin W4A16).

Selected linears of an FP8 checkpoint also get an NVFP4 copy read from a ModelOpt
NVFP4 checkpoint of the same model. Extend batches always run FP8; decode and
target-verify batches of at most SGLANG_HYBRID_FP4_MAX_ROWS tokens run the copy.
The choice is made once per forward in Python, so each decode CUDA graph (keyed by
batch size) bakes in one side.
"""

import json
import logging
import os
import re
import types

import torch
from safetensors import safe_open
from torch.nn import Parameter

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_active = False
_max_rows = 0

# sglang module suffix -> checkpoint shards (concatenated along the output dim).
_LINEARS = {
    "mlp": {"mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"), "mlp.down_proj": ("mlp.down_proj",)},
    "gdn": {
        "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        "linear_attn.out_proj": ("linear_attn.out_proj",),
    },
}


def select(forward_batch, num_tokens: int) -> None:
    global _active
    mode = forward_batch.forward_mode
    _active = (mode.is_decode() or mode.is_target_verify()) and num_tokens <= _max_rows


_draft_head = None


def draft_head_logits(hidden_states):
    """NVFP4 logits for the DFLASH draft candidate head (part `draft_head`), else None.
    Only acceptance depends on it, so it is used at every batch size."""
    if _draft_head is None:
        return None
    return _draft_head.quant_method.apply(_draft_head, hidden_states, None)


def lm_head_logits(lm_head, hidden_states):
    """NVFP4 logits when the copy is active for this forward, else None."""
    copy = lm_head.__dict__.get("_hybrid_fp4")
    if copy is None or not _active:
        return None
    return copy.quant_method.apply(copy, hidden_states, None)


class _Reader:
    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        with open(os.path.join(path, "hf_quant_config.json")) as f:
            layers = json.load(f)["quantization"]["quantized_layers"]
        self.nvfp4 = {k for k, v in layers.items() if v["quant_algo"].upper() == "NVFP4"}
        self.files = {}

    def get(self, name: str, device) -> torch.Tensor:
        fname = self.weight_map[name]
        if fname not in self.files:
            self.files[fname] = safe_open(os.path.join(self.path, fname), framework="pt", device=str(device))
        return self.files[fname].get_tensor(name)


def _build_copy(reader: _Reader, ckpt_names, method, device) -> torch.nn.Module:
    copy = torch.nn.Module()
    get = lambda suffix: [reader.get(f"{n}.{suffix}", device) for n in ckpt_names]
    weight = torch.cat(get("weight"))
    copy.weight = Parameter(weight, requires_grad=False)
    copy.weight_scale = Parameter(torch.cat(get("weight_scale")), requires_grad=False)
    copy.weight_scale_2 = Parameter(torch.stack([t.reshape(()) for t in get("weight_scale_2")]).float(), requires_grad=False)
    copy.input_scale = Parameter(torch.stack([t.reshape(()) for t in get("input_scale")]).float(), requires_grad=False)
    # Marlin keeps one global scale per linear (the max over shards).
    assert torch.all(copy.weight_scale_2 == copy.weight_scale_2[0]), ckpt_names
    copy.output_size_per_partition = weight.shape[0]
    copy.input_size_per_partition = weight.shape[1] * 2
    copy.logical_widths = [weight.shape[0]]
    copy.params_dtype = torch.bfloat16
    copy.quant_method = method
    method.process_weights_after_loading(copy)
    return copy


def _hybrid_forward(self, x, *args, **kwargs):
    if _active:
        copy = self.__dict__["_hybrid_fp4"]
        return copy.quant_method.apply(copy, x, None), None
    return self._hybrid_fp8_forward(x, *args, **kwargs)


def _check(module, copy, in_size: int, device) -> float:
    x = torch.randn(4, in_size, dtype=torch.bfloat16, device=device)
    ref = module.quant_method.apply(module, x, None).float()
    out = copy.quant_method.apply(copy, x, None).float()
    return torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()


def maybe_install(model: torch.nn.Module) -> None:
    global _max_rows, _draft_head
    path = envs.SGLANG_HYBRID_FP4_PATH.get()
    if not path:
        return
    parts = set(envs.SGLANG_HYBRID_FP4_PARTS.get())
    _max_rows = envs.SGLANG_HYBRID_FP4_MAX_ROWS.get()
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptFp4LinearMethod,
    )

    reader = _Reader(path)
    method = ModelOptFp4LinearMethod(ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16))
    device = next(model.parameters()).device
    before = torch.cuda.memory_allocated(device)
    cos = []
    if parts & {"lm_head", "draft_head"}:
        lm_head = model.lm_head
        copy = _build_copy(reader, ["lm_head"], method, device)
        assert copy.output_size_per_partition == lm_head.weight.shape[0], (copy.output_size_per_partition, lm_head.weight.shape)
        if "lm_head" in parts:
            lm_head.__dict__["_hybrid_fp4"] = copy
        if "draft_head" in parts:
            _draft_head = copy
        x = torch.randn(4, lm_head.weight.shape[1], dtype=torch.bfloat16, device=device)
        cos.append(("lm_head", torch.nn.functional.cosine_similarity(
            (x @ lm_head.weight.T).float().flatten(), copy.quant_method.apply(copy, x, None).float().flatten(), dim=0).item()))
    patterns = {suffix: shards for p in parts if p in _LINEARS for suffix, shards in _LINEARS[p].items()}
    n = 0
    for name, module in model.named_modules():
        m = re.search(r"layers\.(\d+)\.(.+)$", name)
        if m is None or m.group(2) not in patterns:
            continue
        ckpt = [f"model.language_model.layers.{m.group(1)}.{s}" for s in patterns[m.group(2)]]
        if not all(c in reader.nvfp4 for c in ckpt):
            continue
        copy = _build_copy(reader, ckpt, method, device)
        assert copy.output_size_per_partition == module.output_size_per_partition
        module.__dict__["_hybrid_fp4"] = copy
        module._hybrid_fp8_forward = module.forward
        module.forward = types.MethodType(_hybrid_forward, module)
        cos.append((name, _check(module, copy, copy.input_size_per_partition, device)))
        n += 1
    reader.files.clear()
    worst = min(cos, key=lambda c: c[1]) if cos else None
    logger.info(
        "Hybrid FP4 decode: parts=%s, %d linears%s, max_rows=%d, +%.2f GB, min FP8-vs-FP4 cosine %s",
        sorted(parts), n, " + lm_head" if parts & {"lm_head", "draft_head"} else "", _max_rows,
        (torch.cuda.memory_allocated(device) - before) / 1e9, worst,
    )
