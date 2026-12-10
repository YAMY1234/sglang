# Source attribution

This implementation is adapted from weizha's vLLM overlay `dh-43e3b7ef61`, fetched for task `r1210-smla` on 2026-12-10. The source files carry the Apache-2.0 SPDX identifier and copyright to contributors to the vLLM project; those headers are preserved in the adapted Python files.

Source overlay path at time of retrieval: `/lustre/fsw/coreai_comparch_inferencex/yangminl/pfonly1/gav/overlay/dh-43e3b7ef61/`. This path is outside `aria-op`; the initial task brief's `aria-op/pfonly1/...` spelling did not resolve. Paths in the table are relative to `vllm/models/kimi_k3/nvidia/`.

| Original file | SHA-256 |
| --- | --- |
| `specialized_decode/cutedsl/common/primitives.py` | `800414ed673c78ccf7399b5e85124b1a71aa4922cf9a2214db5ed9134dcfcee8` |
| `specialized_decode/cutedsl/common/tensormap.py` | `251bc446045432d7a0912f12b923e189de0064a9d52fa8d8d8cdf9f31f6b7c6f` |
| `specialized_prefill/sparse_mla.py` | `ce9b1c48f0043d133a72a248085097d3227f52b7054b89716811cd500eb18e80` |
| `specialized_prefill/sparse_mla_h2.py` | `3cdc87ca8c5827d3ae9a61f19cae9da3bca63a12b54390851af19f486e80773a` |
| `specialized_prefill/sparse_mla_h5.py` | `967f7ef7b0d69be35035e78afd59e10f83be83acf7281f2916594aa65980b37f` |
| `specialized_prefill/sparse_mla_h8.py` | `9120d3271465c97bbb5e51519f50382f560962f2bbccbee4ae1da297201744d3` |
| `specialized_prefill/sparse_mla_sol.py` | `2ad8650a4d468566b7a7bfb35f7c8f1ab7bf53ca6bdea75de876c4c0b40708b8` |

Adaptation:

- `kernel.py` derives from `specialized_prefill/sparse_mla_h8.py`; see that file for local changes.
- `helpers.py` extracts exactly the 45 functions/constants imported by h8 from `sparse_mla.py`, `sparse_mla_h2.py`, `sparse_mla_h5.py`, and `sparse_mla_sol.py`. Their bodies and decorators are unchanged. No old kernel class or entry point is included. No additional closure from those modules was needed.
- `primitives.py` contains the original `ptx` and `asm` bridge functions and their import closure. Other decode primitives are omitted.
- `tensormap.py` is a verbatim copy. Its relative import of `.primitives` resolves locally.
- Imports use this private SGLang package; importing vLLM or installing its package-wide CuTe cache hook is unnecessary.

Hardware contract: this is a Rubin SM107 kernel, not a GB300/SM103 port. It explicitly allocates 576 exclusive TMEM columns (`tcgen05.alloc.exclusive`), emits Rubin K64 dense MMA descriptors (bit 29), uses the Rubin B operand collector and fused TMEM-load max reduction, and requests 329,728 bytes of shared memory. The original sparse-MLA support predicate explicitly requires device capability 107. Changing the target architecture alone does not make this kernel valid on GB300. The wrapper must enforce the supported device and shape contract.

Numerics: FP8 E4M3 query and 576-byte KV rows (512 latent + 64 RoPE), FP32 MMA accumulation, E4M3 attention probabilities, lazy-max softmax, and BF16 output. This is not guaranteed bitwise equal to the served TRTLLM kernel; an accuracy run is required unless demonstrated bitwise equal on the actual comparison.
