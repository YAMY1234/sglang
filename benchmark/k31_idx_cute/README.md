# K3.1 FP8 CuTe prefill indexer benchmark

This package validates exact selected sets against the served indexer and compares per-layer GPU time with the pinned vLLM record pipeline. It does not enable a serving switch. Integration remains contingent on an exact candidate beating served on capped Rubin; that gate has not passed.

The frozen scorer is the repository's `cutedsl_prefill_indexer`. The final selector is `cute_indexer_select_packedcmp`, 128 threads × 8 loads, matching the public prepared pipeline and `final_lhr.py` / `final_rhea.py`. Threshold specialization was measured and rejected on Rubin; its source is retained as a dependency of the validation manifest and is not the selected timing arm.

## Stage and run

Use the task's SGLang CUDA 13.4 image with Torch, Triton, CUTLASS/CuTe DSL, CUDA bindings, `sgl_kernel`, NVML Python bindings, and the matching DeepGEMM package/headers. Run GPU work only within an authorized gpool claim; keep its `CUDA_VISIBLE_DEVICES`, `GPOOL_CLAIM` and GPU assignment. Use the same GPU for interleaved arms. No profiling while timing. Record the actual clock and power telemetry; the capped, sustained Rubin measurements are the acceptance results.

Stage on cluster storage from this checkout:

```bash
export IDX_REPO=/path/to/sglang-r1210-idx-cute
export IDX_STAGE=/path/to/cluster/task/final
python "$IDX_REPO/benchmark/k31_idx_cute/stage.py" --dest "$IDX_STAGE"
cd "$IDX_STAGE"
```

Staging copies eight harness/driver files, exactly nine repository DSA modules (including the measured, rejected threshold selector), and six pinned vLLM source dependencies. It imports no GPU packages and writes `STAGED_SOURCES.json`. Kernel source is taken from `python/sglang/kernels/ops/attention/dsa`, not from experiment copies. Shapes are embedded in `bench.py`; there is no `hc_shapes.py` dependency. `SOURCE_MANIFEST.json` records the packaged snapshot; runtime benchmark logs also hash selected modules.

Set the served sample configuration before Python imports. `bench.py` passes `serving=True, select2=True` explicitly; leaving `K31PF_FSTK_TAU` unset selects the served default stride/rank 16/192. To reproduce a different served run, use its exact tau word and report it.

```bash
unset K31PF_FSTK_TAU
export K31PF_FSTK_SEL2=1
export K31_PIDX_SAMPLES=auto
export K31_PIDX_TIESEG=1
export K31_PIDX_ONE_PUBLISH=1
export IDX_SCORE_MODULE=cutedsl_prefill_indexer
export IDX_PACKED=0
export IDX_FAST=1
export IDX_SELECTOR_MODULE=cute_indexer_select_packedcmp
export IDX_SELECTOR_THREADS=128
export IDX_SELECTOR_LOADS=8
```

For GB300 correctness, `python -u final_lhr.py` runs the prepared API (including CUDA graph replay and physical-page permutations), all synthetic shapes, ties, and every available captured query snapshot. Captures must already be mounted at the path used by `capture_check.py`; no tensors are bundled. The driver stops on a failed check. For an explicit path or smaller first check:

```bash
python -u public_api_check.py
python -u bench.py --shapes small,short --check-only
python -u bench.py --shapes ties --kind ties --check-only
python -u capture_sample.py --capture-dir /mounted/captures
python -u capture_all.py --capture-dir /mounted/captures --compare-original
```

For final capped Rubin measurements, `python -u final_rhea.py` runs L1 and f01–f14 with all three arms, three interleaved repetitions, two-second warmup and two-second timing intervals per arm. Equivalent single-shape command:

```bash
python -u bench.py --shapes L1 --vllm --reps 3 --warm 2 --seconds 2
```

Each row/key pair denominator is the valid causal count `sum(new*prefix + new*(new+1)/2)`. L1 is two `(new=8192,prefix=98304)` segments: 1,677,729,792 valid pairs. Logs report median/min/max ms, repetition count, clock, power/cap data, and `ms * MHz * 1000 * SM_count / pairs`. Treat overlapping spreads as tied. Preparation/quantization/workspace allocation is excluded. The candidate timed call includes scoring, compact selection, exact boundary recovery, served overflow repair dispatch and final physical mapping. These are standalone per-layer numbers, not full-forward latency or measured serving throughput. The three-layer stage estimate is `3*(served_ms-candidate_ms)`.

## Exactness and reference limits

The candidate uses FP8 Q/K, served scales, FP32 four-chain head arithmetic, ordered 16-bit score keys plus row histograms, and exact boundary recovery. Compare selected sets, not output order. Inputs require finite computed scores; the public prepared API additionally documents alignment/layout prerequisites. BF16 head math is not the primary arm. A changed set is labeled `numerics changed: needs accuracy run`; ordinary benchmark timing stops on mismatches. Boundary diagnostics use `deep_gemm.fp8_mqa_logits` on bad rows, while the served op's output sets remain the primary reference.

Capture replay reconstructs each prompt's complete key prefix from sequential BF16 chunks and CPU positions. It invokes the real query quantizer and, by default, real fused K-cache writer; folds gates according to `wsrc` and the serving Q/softmax-scale order. Counts cover stored sampled query rows, not every query in the original forward. The original BF16-head-gate setting was not captured. `--compare-original` is secondary: companion MLA sets are compared only when slot mapping, rows and shapes are usable; unusable mappings do not establish historical replay equivalence. Logs explicitly inventory coverage and segment metadata; they do not claim formal nine-node forward segmentation.

The vLLM arm retains its native **MXFP4 Q/K and BF16 head math**, so it is a performance reference with different numerics. Six Apache-2.0 record files are bundled unchanged, with source/license headers preserved. `vllm_adapter.py` imports its indexer/driver/primitives directly, executes original quantizer and input-adapter AST definitions, and supplies narrow package/platform shims so vLLM need not be installed. The original timed FP32-to-BF16 weight cast, threshold/publish/candidate/recovery pipeline is included; key-cache gathering and input quantization are excluded as in `bench_hc.py`. The adapter verifies pinned source hashes and logs dispatch settings. Its synthetic operands are independently generated in the record format, not the same FP8 operands used for new-versus-served exactness.

The public API check uses a private package namespace for relative imports and leaves installed served operations unchanged. Passing it proves the prepared callable's output contract; it does not prove a production serving switch, actual model prefill forward, model accuracy or end-to-end throughput. No such integration is included in this package.
