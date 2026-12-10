# SMLA benchmark harness

`bench_smla.py` borrows the synthetic input distribution and FlashInfer/original
h8 call contracts from `kern-prefill3/p5h8/bench/p5h8_r2.py`. It runs only within
an already allocated GPU container. It performs no allocation or remote access.

All shapes have 96 real query heads, FP8 e4m3 Q and KV (512 latent + 64 RoPE),
2048 selected keys, and BF16 512-value output. FlashInfer receives Q padded to
128 heads. Physical KV pages contain 64 rows. Its sparse block table contains
physical token slots, while original h8 receives request-relative indices and a
logical block table. Selection matches the old synthetic benchmark: uniform
random keys **with replacement**, except short rows enumerate all valid keys
and then use `-1` padding. These inputs are not captured model activations.

| Shape | Query rows | Request prefixes | Mean available keys/query |
|---|---:|---|---:|
| `98k` | 16384 | 98304 | 106496.5 |
| `197k` | 16384 | 196608 | 204800.5 |
| `rig` | 8192 + 8192 | 98304; 98304 | 102400.5 |
| `fresh` (optional edge fixture) | 16384 | 0 | 8192.5 |

Rig segment prefixes follow `evidence/1209-0830-update.md`: total cached tokens
196608 split equally between two requests. Default `--qk-scale` is
`192**-0.5`, the served model's original QK width (128 no-PE + 64 RoPE),
even though the absorbed Q/K tensors have width 576. The historical KP3-H8
harness used `576**-0.5`; that scale is only reproduced when explicitly supplied.
Scale is passed identically to A, B, both C forms, and the FP32 reference.

From the repository root inside a compatible container, put `python/` and the
original vLLM overlay (or its extracted package closure) on `PYTHONPATH`. Source
hashes are recorded in `python/sglang/kernels/ops/attention/dsa/_sparse_mla_h8/SOURCE.md`.
The original overlay is needed only for the `C` comparison arms:

```bash
# Rubin full comparison; default candidate g3, original g3 and g3sf.
python3 benchmark/sparse_mla_h8/bench_smla.py RUN_OUT --cluster rhea

# Optionally collect CUDA kernel names in a separate pass after ALL timings.
python3 benchmark/sparse_mla_h8/bench_smla.py RUN_OUT --cluster rhea --profile-names

# GB300 served API/reference smoke: never imports or executes h8.
python3 benchmark/sparse_mla_h8/bench_smla.py SMOKE_OUT --cluster lhr --arms A --smoke --shapes rig,fresh

# One first call per arm/shape, including JIT and GPU execution, then stop.
# This is NOT an offline/cross-compile mode; do not execute h8 on GB300.
python3 benchmark/sparse_mla_h8/bench_smla.py COMPILE_OUT --cluster rhea --compile-only

# Callable customization without editing the harness.
python3 benchmark/sparse_mla_h8/bench_smla.py RUN_OUT --candidate my_adapter:build_benchmark_arm
```

The default candidate entry point is:

```python
sparse_mla_prefill_h8_physical(q8, kv_flat, physical_indices,
                             qk_scale, pv_scale=1.0, knobs=...)
```

Alternatively `build_benchmark_arm(data, args)` returns a zero-argument callable.
The data dictionary contains `q8`, `qpad`, `kv`, `kv_flat`, `physical_indices`,
`logical_indices`, `request_ids`, `block_tables`, `served_block_tables`,
`contexts`, `seq_lens`, `max_seq_len`, `scale`, and `workspace`. A call may return
a tensor, `(output, lse)`, or `{"output": output, "lse": lse}`. Optional LSE must
be natural log with shape `[rows, heads]` (or transposed). No LSE is fabricated
when an API returns only output.

Default timing is three repetitions per shape, each targeting six seconds of
one CUDA stream: 32 calls of A1, B, A2, C_g3, C_g3sf, repeated continuously.
A per-arm single-call CUDA graph is captured once and replayed; `--no-graph`
uses ordinary Python launches. Each block has CUDA event boundaries and yields
an amortized milliseconds/call measurement. All events are allocated before
warmup; two seconds of real work precede each repetition. No clock probe, idle
spin, GPU sleep, or profiler runs. A1/A2 provide the same-kernel control.
`scheduled_slot_time_fraction` measures gaps outside the timed slot boundaries;
it does not detect host-launch gaps *inside* a block in `--no-graph` mode.

NVML is sampled on a CPU thread and attributed to the active slot using CUDA
event queries. Raw samples and per-slot clock/power distributions are recorded.
Sensors may average across neighboring arms, so these are snapshots during the
mixed stream, not an exact cycle-counter clock per kernel. If NVML is unavailable,
the error is explicit and no clock or power values are fabricated. Inspect
clock, cap, A1/A2 spread and duty records before making any performance claim.

`--profile-names` performs a separate final pass only after every timing window
has finished. It logs CUDA kernel names from one profiled call per arm and shape;
it neither exports a trace nor uses profiled durations as timings. The flag has
no effect with `--compile-only`.

`bench.jsonl` contains source hashes, environment, shape, JIT/first-call wall time,
numerics aggregates, raw block timings, raw NVML samples, and median/spread over
repetition medians. `<shape>-errors.json` contains per-head max absolute error,
maximum relative error using denominator floor `1e-3`, and relative L2 error.
The reference samples 64 rows including the 2048-key and request boundaries;
it explicitly disables TF32 and computes FP32 QK, softmax, PV from the same
decoded FP8 tensors. Every candidate/original output is also compared over the
entire output against served A. Bitwise output equality includes byte equality,
not only floating-point `==`; otherwise the label is
`numerics changed: needs accuracy run`.

`--smoke` reduces rows to 128, reference rows to 8, repetitions to one, and target
duration to 0.1 seconds. Such output is explicitly ineligible for performance
claims. `--compile-only` only performs the first call and does not check accuracy.
The harness itself makes no performance claim and does not enable a served-path
switch.

## Served integration switch

`SGLANG_DSA_PREFILL_H8=1` opts ordinary non-DCP TRT-LLM prefill into the physical
H8 kernel. It defaults to `0`; decode and speculative paths retain their
existing dispatch. The candidate requires SM107, FP8 E4M3 Q/KV, 96 heads,
512 latent + 64 RoPE dimensions, and physical int32 top-k slots with a valid
prefix followed by `-1`. Unsupported opted-in tensor shapes fail explicitly.

The backend passes its original `k_scale * layer.scaling` and retains raw FP8 V.
No model weight, KV representation, selected-key set, or indexer is changed.
Softmax/P quantization and accumulation differ from served FlashInfer:
**numerics changed: needs accuracy run**.

On an allocated Rubin GPU, the real backend integration smoke is:

```bash
python3 benchmark/sparse_mla_h8/smoke_backend.py SMOKE_OUT --sglang-python "$PWD/python"
```

It uses real imports, fused Q preparation, FlashInfer and H8 calls through
`forward_extend`; synthetic fixtures supply model-runner state. It checks
off/on/off dispatch, finite outputs, physical page permutation, valid lengths
1/63/64/65/2048 and repeated persistent-CTA token handoff. It reports FP32 errors
and requires bitwise off/off control. This is not a full-model accuracy run.

For strict single-call interleaving and a full FP32 reference on all query rows:

```bash
python3 benchmark/sparse_mla_h8/bench_smla.py RUN_OUT --cluster rhea --seconds 8 --warmup-seconds 3 --reps 3 --calls-per-slot 1 --reference-rows 16384
```
