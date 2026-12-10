# Record source provenance

Source overlay: `dh-43e3b7ef61` (read-only record overlay, 2026-12-10).

`indexer.py` (V1) is copied verbatim except for two local import paths. `indexer_fp8.py` (V2) derives from the same source, replacing only the scorer input/MMA/scale path; the original selection/recovery is retained. `primitives.py` contains its original `ptx`/`asm` helpers; `host.py` contains original `fake` and dtype mapping. `quant.py` contains the original MXFP4 arithmetic and query encoder. No vLLM installation is needed. Adapter code is separate.

| Original file | SHA256 | Used portion |
|---|---|---|
| `vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py` | `8b96ccc45aa94d5e97ab177e6e5c4113450384d91e829a650816e1d9df399255` | _fp32x2_to_fp4x2, _mxfp4_quant, _mxfp4_q_quant_kernel, mxfp4_q_quant |
| `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/host.py` | `2bbcd345ba0b8030dce5fcc55570eb7ec808e67cfbd57d6d2ea36617364d4152` | fake and dtype mapping |
| `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/primitives.py` | `800414ed673c78ccf7399b5e85124b1a71aa4922cf9a2214db5ed9134dcfcee8` | ptx, asm |
| `vllm/models/kimi_k3/nvidia/specialized_prefill/indexer.py` | `99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7` | entire score/select module |
| `vllm/models/kimi_k3/nvidia/specialized_prefill/indexer_step.py` | `ba59a90ace76f3640ab3b2fad96c781acc40af598d30ca15ab20822aad0ce85f` | host grouping/layout design; unchanged source retained in benchmark |
| `vllm/utils/deep_gemm.py` | `b0b2830c76dcc13327cd615eb74522ce73d40ab5cf92cf8c3e9aa915fe1a6a3d` | mqa_logits_mx_inputs BF16 weight conversion |

V2 ordinary FP8 MMA API reference: `python/sglang/kernels/ops/attention/dsa/cutedsl_fp8_paged_mqa_logits.py` at base `29d82ad07c501b2395c8c4489616ca6e620ef006`, SHA256 `d9f3b88e1ef63422cd69e5ddb13810650cebc22b4d408c1b22aa2b6acbebe1de`. The adapter retains exact served E4M3 Q/K and per-key FP32 scales. BF16 folded weights, ReLU values, head FMA/add chains, and final logits change numerics; key scaling remains after head reduction.

`plan.py` is a separate implementation of the original `plan` and
`SelectivePlan` metadata contract. It builds stable work-item order on the CPU
and expands row/sample fields from one metadata transfer with Triton, preserving
the original Float32 sample arithmetic and all public field values. Pooled
output fields retain the record kernels' 16-byte alignment requirement. The
adapter reuses these plans across a `ForwardBatch`'s DSA layers; the original
constructor and scorer/selection source remain unchanged.
`benchmark/indexer_vport/plan_parity.py` compares every scalar/tensor against the
original constructor; its reproduction command and construction-timing limits
are documented in the benchmark README.
