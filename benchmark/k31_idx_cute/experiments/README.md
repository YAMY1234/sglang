# K3.1 indexer experiments

These modules and standalone harnesses preserve the optimization history for
review. **The prepared DSA API imports none of this directory.** Its scorer is
`python/sglang/kernels/ops/attention/dsa/cutedsl_prefill_indexer.py`; the two
remaining selector candidates also stay in the production namespace.

| Files / family | Status |
|---|---|
| `scorer_predtail_variant.py`, `scorer_store_variant.py` | Historical sources for the selected predicated tail and hoisted streaming stores. Production freezes their selected configuration separately. |
| `cutedsl_prefill_indexer_occupancy.py` | Rejected: reduced BQ/staging and larger CTA grids passed selected-set checks but regressed in the GB300 comparison. |
| `cutedsl_prefill_indexer_pipe.py` | Rejected: stage-to-stage TMEM prefetch regressed in the GB300 comparison. |
| `scorer_kcache_variant.py` | Rejected: K-only evict-last did not improve the measured comparisons. |
| `cute_indexer_select_masked.py` | Not selected: the GB300 gain did not transfer to Rubin. |
| `scorer_qpair_variant.py` | Not selected: exact query-pair layout; the packed Rubin arm spilled output pointers and regressed. |
| `cutedsl_prefill_indexer_bf16.py`, `cute_indexer_boundary_bf16.py` | **Numerics changed: needs accuracy run.** BF16 scoring requires its matching recovery implementation. |
| `scorer_relu_variant.py` | Not selected; finite-input arithmetic transformation requires separate numerical validation. |
| Other layout, packing, register, prefetch, store, and persistent-selector variants | Unpromoted alternatives; inclusion here is not an accuracy or performance claim. |
| `scorer_diagnostic.py` | Ablation only. Disabling output work is not a complete or valid indexer implementation. |
| `epilogue_microbench.py` | ALU diagnostic only. The initial fixed-sign experiment was invalid as a full epilogue roof because FADD was hoisted. This revised source varies score signs and includes integer-XOR overhead; it is not a speed-of-light bound. |

Matching `bench_*_variant.py` scripts retain their validation and interleaved
timing logic. They use the shared `../bench.py`, production helper modules, and
the local resource/geometry helpers. Historical decision labels above refer to
the task's retained evidence; reproduce any quantitative claim with its GPU,
clock/power conditions, shapes, source hashes, and at least three repetitions.

From the repository root inside an already allocated GPU container:

```bash
PYTHONPATH="$PWD/benchmark/k31_idx_cute:$PWD/python/sglang/kernels/ops/attention/dsa:$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python benchmark/k31_idx_cute/experiments/bench_predtail_variant.py \
  --shape L1 --reps 3
```

The geometry and occupancy harnesses use the same module search paths. When
running `resource_probe.py` directly, supply `--module` for the scorer being
inspected. Resource inspection occurs outside timed regions. This directory
contains no cluster launch scripts, fixed hosts or claim IDs, copied record
overlay, benchmark results, or compiled artifacts.

Borrowed pipeline/TMA scheduling and helper code retain their original SPDX
headers and attribution to vLLM's record
`vllm/models/kimi_k3/nvidia/specialized_prefill/indexer.py`, SHA256
`99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7`.
