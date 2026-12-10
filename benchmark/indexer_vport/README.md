# idx-vport benchmark

Run only in the claimed GPU container. The harness uses the current worktree's
served op and `indexer_vport.prepare_bench`; it does not import another lane.
`SOURCES.json` records the original harness files and full SHA256 digests.

```sh
python -B benchmark/indexer_vport/bench_vport.py \
  --cluster rhea --shapes L1 --kinds random \
  --parts time,numerics --reps 3 --warm-s 3 --time-s 1 \
  --vllm-hc /work/bench_hc_original.py --vllm-overlay /k31ov \
  --out /work/evidence/vport-L1.jsonl
```

`--shapes all` covers L1 plus f01 through f14 from the original hc.log. Default
numerics checks every query row. `--numerics-row-limit N` permits a clearly
labelled preliminary sample. `--graph` measures CUDA graph replay, including
conversion kernels; each record states whether it used eager or graph execution.
`--timing-arms served,vport1_score_select,vport1_key_encode,vport1_total,vport2_total`
selects only those timed phases while retaining all readiness/numerics checks.
Served brackets are automatic; unknown or unavailable arm names raise.
There is no automatic fallback between execution modes or between port modes.
Use `--parts time` first to obtain Rubin timings before a long reference pass.

For captured inputs on LHR:

```sh
python -B benchmark/indexer_vport/bench_vport.py \
  --cluster lhr --shapes none --parts numerics \
  --capture-dir /captures --capture-quantization triton --capture-expected-files 984 \
  --ref-row-chunk 192 --ref-key-chunk 16384 \
  --out /work/evidence/vport-captures.jsonl
```

The capture reader preserves original BF16 query/key inputs and the saved head
weights, and reconstructs the served FP8 arguments using the actual query and
KV-store quantizers. It rejects missing key history. Query rows are sampled
within a real forward, so optional `--capture-time` results describe that sparse
sample geometry, not a full forward. Input file hashes are logged. Capture layer
or chunk limits are reported as partial coverage.

Capture gate handling follows the saved `wsrc`: `weights_raw` needs head
normalization before the served query-scale/softmax product (BF16 rounding by
default, selectable with `--capture-raw-gate-rounding fp32` for an FP32-gate
capture). V1 consumes those original raw gates with the combined scalar.
`project_and_scale_head_gates` already contains normalized gates; its original
raw gates were **not saved**. V1 then consumes the saved normalized gates and
the softmax scalar. Every such overlap record is explicitly marked
`missing_raw_weight_proxy=true`, with the limitation repeated in the rendered
table. Q and K remain the original captured tensors; only the missing raw gate
limits exact replay of the integration's original-weight path.

The factory interface is `prepare_bench(inputs, segs=segments, mode="vport1")`.
The inputs mapping contains the served call's `q, kv, sc, w32, ks, ke, lengths,
rb, pt, page_size`, plus original `q_bf16`, `key_bf16`, `w_bf16`, and scalar
`softmax_scale`. `segs` is a CPU list of `(new_rows, cached_keys)` for synthetic
inputs; it is `None` for captures, where explicit `ks/ke` are authoritative.
The prepared object provides `total()`, `score_select()`, `key_encode()`, and
optionally `query_encode()`. `total()` includes both encoders. Selection methods
return physical-slot indices with `-1` padding. Key conversion always consumes
the FP8 store, never `key_bf16`; that tensor is for the FP32 reference only.
For `vport2`, `query_encode()` converts the served FP32 head weights to BF16
and is reported as `vport2_weight_cast`; `key_encode()` is reported as
`vport2_key_gather`, the FP8 gather cost, separately from score/select and total.
V2 total includes both of these costs and keeps the provided served FP8 queries.

The candidate block (score/select, encoders, total, original) is bracketed by
served reads on the same device, in at least three rounds. Warmup runs each arm
itself; event blocks enqueue calls back
to back. NVML records clock, power, cap, and throttle reasons against the CUDA
device UUID. Timings with overlapping observed ranges are reported as tied.
Cycles per pair per SM are `ms * MHz * 1000 * SM_count / causal_pairs`.
The original-vLLM arm uses its original independent inputs and preencoded q/k;
it is a structure/speed reference and is excluded from the overlap comparison.

`--record-original` replaces `--vllm-hc`/`--vllm-overlay` when the served image
does not contain vLLM. It executes unchanged host layout definitions from the
copied original `indexer_step.py` and unchanged input/build/driver definitions
from the copied original `bench_hc.py`, using the port's borrowed score/select
module and query encoder. Loader checks full source hashes and AST hashes;
only kernel import paths differ. The MXFP4 weight adapter reproduces the original
`q_scale, weights.to(torch.bfloat16)` branch. No vLLM package imports are needed.
This arm retains original independent inputs and driver/kernel arithmetic, but
runs in the current served SGLang image, **not the original frozen vLLM image**.
JSONL records this environment difference; cross-image equivalence is not claimed.

The FP32 reference follows p3_ref: FP32 matmul with TF32 disabled, ReLU, and
head-weighted sum accumulated in head order. It scores original BF16 q/k and
weights times the scalar softmax scale. Chunked stable merges keep the largest
2048 scores and choose smaller logical columns on ties, then apply the served
physical page mapping. This reference includes both served FP8 quantization
error and V1's additional MXFP4 quantization error. It makes no accuracy claim.

Overlap is per-row set intersection divided by the number of valid reference
indices (`min(2048, causal_keys)`), excluding padding and counting duplicate
candidate slots only once. JSONL records min, p1, mean, duplicate rows, valid
counts, and coverage. The I2 MX4A numbers 0.794/0.791 are included as a labelled
historical comparison, not as the same input population.

Each overlap record also stores exact integer intersection histograms. Capture
aggregates pool all query rows to compute min/p1/mean overall, per gate-source
class, per layer, per prompt, and per exact sampled-query geometry. P1 is the
linearly interpolated percentile of all rows; per-file percentiles are never
averaged. The report includes proxy-chunk counts and exact coverage.

For representative timing, run a separate `--parts time --capture-time --graph
--capture-timing-policy unique-geometry` pass. A geometry hash includes every
sampled query's causal end, total keys, query count, and fixed kernel dimensions.
Only the first file for each exact geometry is timed, for the requested >=3
rounds; later files state their representative. Restricting to `--capture-layers
L03 --capture-expected-files 41` is useful for the i1b data, whose 24 DSA layers
share the same prompt/chunk geometry. This is representative timing across
layers, explicitly labelled, not measurement of all 984 input values.

Local validation: `python -I -B -c` AST parsing and the stdlib-only `--dry-run`
exercise geometry and argument validation without importing torch or compiling
GPU code. No GPU result is implied by these checks.


Serving integration uses `SGLANG_K31_IDX_R1210=vport1` or `vport2`, including
file-controlled per-forward snapshots from the r1210 runtime hook. Unset/empty
keeps the served path. Decode is unchanged. Both modes require Rubin SM107,
ordinary eager NoPE prefill, 32 heads of width128, top2048, page64 unpooled FP8
index keys, packed PAGED output, and no DCP/prefill CP/TP row split. Unsupported
routes raise explicitly. No persistent second key store is added.

V1 re-encodes the authoritative paged FP8 keys to transient MXFP4 every call.
V2 retains served Q/K bytes and scales, gathers keys to transient contiguous
storage, and uses BF16 head weights/math/final logits. Both map selected local
keys through the consumer's real page table and retain trailing -1 padding.

`smoke_vport.py OUT --sglang-python TREE/python --mode vport1 --served-select2`
exercises the real indexer and DSA `forward_extend` consumer with file-controlled
OFF/ON/OFF. Replace the mode with `vport2` for its smoke. The explicit
`--served-select2` selects the existing fixed-order main selector so strict OFF
bitwise repeatability can be checked. With the legacy selector, atomic output
publication may reorder an identical set and alter the consumer's reduction
order; the smoke records those diagnostics and still fails the bitwise assertion.
Production selector defaults are unchanged. Synthetic benchmark timing already
uses the p3 harness's explicit `select2=True, sample_stride=16, rank=192`.

Kernel timings exclude CPU geometry construction and projection/cache-write
preparation. V1 total includes its Q conversion; V2 uses the same prepared FP8 Q
boundary as served and includes its head-weight cast. Any PP-stage gain derived
from these kernel times is an estimate, not an end-to-end throughput result.

Both port modes build geometry with `_indexer_vport/plan.py`. It retains the
record `SelectivePlan` field values while constructing stably sorted work items
on the CPU, transferring one metadata buffer, and expanding row/sample fields
on the current CUDA stream. Each output field starts at a 16-byte boundary to
honor the unchanged record kernels' alignment assumptions. The original record
constructor remains intact for the original-vLLM arm and parity comparison.
The adapter caches its plan on `ForwardBatch`, reusing it across DSA layers and
rebuilding when sequence lengths, extend lengths, or device change. A single
recovery group shares the publish plan without constructing a discarded copy.

Run the exact metadata comparison inside the claimed GPU container:

```sh
python -B benchmark/indexer_vport/plan_parity.py \
  --sglang-python /sglang/python --skip-timing \
  --out /work/evidence/plan-parity.json
```

Replace `/sglang/python` with the mounted worktree's Python directory. This
checks every public scalar and tensor, including dtype, shape, contiguity and
16-byte alignment, on L1, the 14 mix shapes, recovery plans and boundary cases.
Omit `--skip-timing` for interleaved record/fast/record construction diagnostics
(at least three rounds). Those timings measure isolated eager host wall time
including metadata GPU completion, with warmed compilation; they do not measure
full-duty scorer latency or serving throughput. Initial diagnostic evidence is
`r1210/tasks/idx-vport/evidence/plan-parity.json` in the task workspace.

For an isolated eager integration-cost diagnostic, run:

```sh
python -B benchmark/indexer_vport/eager_cost.py \
  --sglang-python /work/tree/python --out /work/eager-cost.jsonl --reps 3
```

This synchronizes five calls per arm per repetition and interleaves served
brackets, cached calls, newly constructed call wrappers using a shared plan,
and complete per-forward plan construction. It includes host dispatch and GPU
completion, records source hashes and sampled clock/power, and is explicitly
separate from the full-duty CUDA-graph timing tables.
