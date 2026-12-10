# R1210 KDA and surrounding-kernel measurements

This harness measures synthetic operands with the served Kimi K3 dimensions,
dtypes, strides and state indexing at T=16,384. The baseline is served overlay
`63be424223`; the production changes are default-off switches on branch
`r1210-kdanorm`. The campaign result file `r1210/results/kdanorm.md` and its
linked JSONL logs contain the measured results and run conditions.

## Environment

Run only inside an authorized GPU-pool claim/container, using the task's
cluster launch script and claimed `CUDA_VISIBLE_DEVICES`. Do compilation and
timing on the cluster. The campaign used image
`lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh` and the served
DeepGEMM package mount. The formal recipe supplies these relevant settings:

```bash
export PYTHONPATH="$CODE/python" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export SGLANG_CACHE_DIR="$TASK_DATA/cache" SGLANG_JIT_CACHE_DIR="$TASK_DATA/jitcache"
export TRITON_CACHE_DIR="$TASK_DATA/tritoncache"
export SGLANG_K31_CONV1D_FWD_WIDE=1 SGLANG_KDA_PREFILL_CONV_QKV_PLANES=1
export SGLANG_K31_KDA_PREFILL_FI_SM107=1 SGLANG_K31_KDA_SEED_CU_SEQLENS=1
export SGLANG_MAMBA_CHUNK_CKPT=none SGLANG_MAMBA_SSM_DTYPE=float32
export SGLANG_K31_PREFILL_MOE_A4W4=1 SGLANG_K31_BASISB_MXFP8=1
export SGLANG_K31_PREFILL_MOE_CUTE_FC1=1 K31PO_MX107=cublas
export K31PF_KDA_QX1=1 K31PF_MLAGATE2=2 K31PF_SITUQ=1 K31PF_NORMQ=1
export SGLANG_R1210_KDANORM_BANKQ=0 SGLANG_R1210_KDANORM_NORM=0
export SGLANG_R1210_KDANORM_CONV=0 SGLANG_R1210_KDANORM_CORE=0
export SGLANG_R1210_KDANORM_SITU=0
```

`CODE` is this checkout, `TASK_DATA` is cluster task storage, and `RUN` is an
existing directory for the run's small JSONL and stderr files. Keep stderr
separate from parsed JSONL. Keep the full launcher, source revision and GPU
identity with each run; do not run a profiler concurrently with timing.

## Baseline, candidates and final verification

For the historical served baseline, set `PYTHONPATH` to a separate archived
`63be424223` source tree while using this harness. With this branch on
`PYTHONPATH` and all five switches zero, the result is a **branch-off control**:
it retains the original algorithms but has different source/JIT cache keys.
Keep these controls distinguishable in the results.

```bash
PYTHONPATH="$BASELINE_CODE/python" python3 -B "$CODE/benchmarks/kdanorm/bench.py" \
  --modules kda_cases,small_cases --reps 3 --calls 16 --warm-s 1 --time-s 1 \
  > "$RUN/baseline.jsonl" 2> "$RUN/baseline.err"

python3 -B "$CODE/benchmarks/kdanorm/bench.py" \
  --modules conv_candidates,norm_candidates,bank_candidates,core_candidates --reps 3 \
  > "$RUN/candidates.jsonl" 2> "$RUN/candidates.err"

python3 -B "$CODE/benchmarks/kdanorm/bench.py" \
  --modules conv_launch_candidates,situ_candidates --reps 3 \
  > "$RUN/launch-sweep.jsonl" 2> "$RUN/launch-sweep.err"

python3 -B "$CODE/benchmarks/kdanorm/bench.py" \
  --modules final_candidates --reps 3 \
  > "$RUN/final-pairs.jsonl" 2> "$RUN/final-pairs.err"

python3 -B "$CODE/benchmarks/kdanorm/integration_smoke.py" \
  > "$RUN/final-smoke.jsonl" 2> "$RUN/final-smoke.err"
```

`--filter` accepts a case-name regular expression. The final module captures
actual serving off/on conv, gated-norm and SiTU launches, times core through
actual `extend` using eager events, then captures the capacity-two bank pairs.
Use `--filter '^final_core_'` for the core pair alone.
Bank `mx` and `add_mx` are low-level experiments; only pending-add
fusion is connected to serving. `KDANORM_BANK_TOKENS`, `KDANORM_BANK_DEPTH` and
`KDANORM_BANK_WRITE` select alternate bank fixtures; defaults are 16,384, 2 and
0. A non-writing bank has exactly `depth` slots; a writing bank has one extra.

`integration_smoke.py --modules bank,norm,core,conv,situ` is the default. A
comma-separated subset is supported. It sets BANKQ before importing serving
code and counts actual optimized dispatches. It checks complete FP8/scale
buffers, bank state/snapshots, conv state and KDA FP32 state. Core covers
repeated actual `FlashInferKDAPrefillKernel.extend` calls from nonzero state,
A/B/A compilation-cache isolation, and the unmodified decomp fallback. The
smoke initializes no model weights or distributed serving process: this is a
one-process component smoke, with no full-model logits, throughput or TTFT test.

## Source-copy core experiments

The original v0.7.4 + K31 SILFIX core has Git blob
`53d537cea6113d95750c88c920dc29f2c1e09cfe` and SHA256
`21fb9839d98e81a99b01203f3f0ca350b5219f8268fac02e82f560a9558c473b`.
After the production switch changes that file, supply the preserved original:

```bash
export KDANORM_CORE_REFERENCE_SOURCE="$TASK_DATA/original-core/kda_chunked_bt16.py"
export KDANORM_CORE_SRC_DIR="$TASK_DATA/core-tuning-src"
python3 -B "$CODE/benchmarks/kdanorm/bench.py" \
  --modules core_register_candidates,core_norm_candidates --reps 3 \
  > "$RUN/core-copies.jsonl" 2> "$RUN/core-copies.err"
```

Both experiments validate the original hash and write generated source plus
provenance into cluster storage. The register sweep explicitly compiles the
engine route; its global constant edits are unsuitable for the decomp route.
Production CORE changes only engine registers, from 160/136 to 144/168; decomp
keeps its original allocation. The served FlashInfer resolver is an uncached
adapter: each call reaches this branch's compile cache keyed by register
budget. The same-process smoke observes the real resolver and proves that
A/B/A uses distinct optimized and reused baseline compiled callables.

## Interpretation

The harness warms/JITs first, then reverses case order on alternate repetitions
to interleave arms on one GPU. It reports each trial's CUDA-event median and
p10/p90, then the median and min/max across at least three repetitions. Treat
differences inside the observed spread as tied. Most kernels use 16 calls per
CUDA graph; core uses eager events, so compare within the same measurement
mode. Graph replay eliminates host-launch gaps and does not reproduce the
graph-off end-to-end pipeline period.

Telemetry records GPU SM/memory clocks, power, power cap and utilization during
trials. Full-duty warmup does not by itself prove a 2,300 W cap or sustained
clock; report the actual logged values. Operands are synthetic and repeated,
so cache reuse and state fixtures differ from a complete model forward.

Bytes are mandatory logical interface traffic, not profiled DRAM transactions.
TB/s is `bytes / ms / 1e9`; SOL is `bytes / (14.4e9)` ms from the supplied Rubin
model. This bandwidth bound excludes instruction, reduction, dependency and
launch limits; the core also has scratch/recurrence traffic outside this count.
The optimized gated norm omits its unused FP32 rstd store (6,291,456 bytes at
the formal shape). SiTU input is BF16, correcting the earlier FP32 assumption.
Stage counts use pacing PP1's 12 layers, including nine KDA and three DSA;
boundary call counts differ. Summed component savings are estimates of stage
gain, not a measured serving result. Historical rejected experiment timings
must remain tied to their logged source revisions, including the pre-barrier
conv token-tiling prototype.
