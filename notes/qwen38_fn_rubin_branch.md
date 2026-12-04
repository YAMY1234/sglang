# qwen38-fn-rubin branch vs main, for Qwen3.8-27B on 1x H100 (analysis 2026-12-04)

Branch targets Qwen3.8 **Flash-Next** (MoE + QSA + PLE + hyper-connections) on VR200 (SM107) / GB300 (SM103).
49 commits on top of main@4517a5ff (2026-10-28); main has since moved ~3000 commits. CI image is arm64 + CUDA 13.4 only.

Correctness: main handles Qwen3.8-27B's new `output_gate_type: swish`: it only affects the GDN gated RMSNorm
(`srt/models/qwen3_5.py:376,490-500` -> `fla/layernorm_gated.py:39-43`), and swish/silu is already the default.
Full-attention output gate stays sigmoid (`qwen3_5.py:1633-1640`). (To confirm: logits vs HF reference.)

| optimization | commits | 27B? | SM90? | relevance | enable | port |
|---|---|---|---|---|---|---|
| prefill-only mamba radix caching | e6e8993eac | yes | yes (python) | high | `--radix-cache-skip-decode-insert` | hand port (7/13 files conflict) |
| SPF fix + in-batch prefix dedupe | f2071dfccf | yes | yes | high | `--schedule-policy lpm/shortest-prefill-first` | already on main |
| ReplaySSM verify stages | eba1e9376b | yes | yes | low (decode) | env | already on main |
| GDN u-cache MTP verify + radix snapshots | bb7d3cd075..19e0a722a9 | yes | **no** (SM100+/tcgen05) | decode | `--enable-gdn-replayssm-ucache` | unusable |
| GDN prefill CP split / sparse ckpt | 3927cbbb82, 7d8adba50d | yes | **no as written** (needs sm>=10 state pool; fits for VR200/GB300) | high in principle | `SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT` | port + H100 timing fit |
| GDN prefill CUDA-graph extend | e1fdb1a776 | yes | no (validated SM100 only) | low-med | `SGLANG_PERFPF_GDN_GRAPH_FLASHINFER` | unusable |
| GDN prefill front fusions | b72221178d, e1fdb1a776 | yes | likely | medium | `SGLANG_Q38C_EXTEND_FASTPATH=1` etc. | medium-heavy |
| fused QK-norm+RoPE+gate (rows) | e1fdb1a776 | yes (hd256, rot64) | likely | low (16 layers) | `SGLANG_FUSED_QK_NORM_ROPE_ROWS=1` | easy |
| HiCache/TreeCore/mamba snapshot D2H | f2071dfccf, 9630ff7c14, 5c82ed227d | yes | yes | medium if HiCache | `SGLANG_S11_*`, `SGLANG_HICACHE_*` | heavy |
| QSA / PLE / HC / NVFP4 MoE / MK_GDN / GEMM pins | rest | no | mostly no | - | - | - |

Prefix caching for hybrid GDN on main (the likely bottleneck for an 80%-shared-prefix workload):
- UnifiedRadixCache + MambaComponent (`srt/mem_cache/components/mamba.py`), strategy `extra_buffer` with overlap scheduling,
  checkpoint grid lcm(64, page).
- Default `--hybrid-cache-checkpoints-level 2`: during prefill, saves deferred unless at a branch point; at finish the state
  lands at the last decode-tracking point, **not at the shared prefix P**. A 2nd request sharing P finds KV but no state at P
  -> recomputes; it saves a branch state at P (rounded down to 64). From the 3rd request on, P is reused.
  Requests concurrent with the first get no hit.
- Level 3: publishes KV+state at every prefill chunk (8192 tokens on H100).
- Default `fcfs` skips in-batch prefix dedupe; `lpm` does it.
- Memory: one state ~147 MiB (fp32 ssm) / ~75 MiB (bf16); 3 base + 2 ping-pong slots per running request;
  full-attn KV 64 KiB/token (20k prefix ~1.25 GiB).
