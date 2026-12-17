# STUB (wcore WCORER153.3) for the Tier 0 vendoring of wzhao18/vllm eafa84b50; replaces vllm/model_executor/layers/fusion/quant_activation.py
from dataclasses import dataclass

import torch


@dataclass
class QuantizedActivation:
    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size
    quant_key: object
