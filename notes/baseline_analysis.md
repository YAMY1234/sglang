# Baseline: sglang main (image nightly-dev-20261204-9c511c63), Qwen3.8-27B bf16, 1x H100, defaults

## Results (PDF workload, 4 shared-prefix families, warm-up = each family's longest shared prefix prefilled once)
| c | req/s | out tok/s | TTFT p50 | TTFT p90 | TPOT p50 | cache hit (ideal 0.80) |
|---|---|---|---|---|---|---|
| 1 | 0.123 | 37 | 2.15 s | 3.36 s | 19.5 ms | 0.000 |
| 4 | 0.252 | 77 | 4.36 s | 9.85 s | 30.3 ms | 0.000 |
| 8 | 0.229 | 62 | 21.7 s | 33.2 s | 28.5 ms | 0.068 |
| 16 | 0.239 | 66 | 54.0 s | 60.1 s | 30.0 ms | 0.102 |

Throughput saturates at ~0.24 req/s (~6k input tok/s, ~5.5k *uncached* tok/s): the server is prefill-bound and the
80% shared prefix is almost never reused.

## Memory budget (from server log)
- weights 51.05 GB (avail after load 27.46 GB)
- mem_fraction_static resolved to 0.7676
- mamba state pool: 28 slots, ssm 4.08 GB + conv 0.08 GB (~148 MB/slot, fp32 SSM state from model config)
  -> "max_running_requests is capped to 5 by the mamba state cache (28 slots, 5 state slots per request)"
- KV pool: 80,302 tokens (K 2.45 GB + V 2.45 GB; 16 full-attn layers x 4 kv heads x 256 x 2 x bf16 = 64 KiB/token)
- **15.81 GB still free after CUDA-graph capture** (prefill graph 2.4 GB, decode graph ~0)
- 4 families x ~32k-token prefix = ~128k tokens of KV > 80k pool: the warm prefixes cannot all stay resident,
  and each running request needs another ~25k tokens.

## Two candidate causes of the ~0% hit rate
H1 capacity: KV (80k tokens) and mamba slots (28) are too small to retain the shared prefixes while requests run.
H2 placement: with `--hybrid-cache-checkpoints-level 2`, the recurrent (GDN) state is only checkpointed at request ends
   and branch points, not at the shared-prefix boundary of *future* requests. In this workload every request's shared
   boundary (0.8 x its own length) is different, so a later request finds the KV for its prefix but no GDN state at
   (or below) its boundary -> must recompute from 0. Pure-attention models don't have this problem: KV alone suffices.

Experiments: E1 = level 3 only (tests H2), E2 = more memory only (tests H1), E3 = both.
