# Experimental exact prefill indexer

`PreparedPrefillIndexer` prepares fixed query windows and reusable scratch, then
runs FP8 scoring, ordered 16-bit keys with row histograms, coarse/fine candidate
selection, FP32 boundary recovery and physical-page mapping. The scorer borrows
TMA and tensor-memory scheduling from vLLM's record specialized prefill indexer;
source hashes and licenses are in the modules. The default served path is unchanged.

The candidate preserves the served four dependent K32 FP8 MMA updates and four
FP32 head-accumulation chains. Histogram/boundary overflow uses the served
repair kernels. This is currently a correctness checkpoint, not a performance
recommendation: the first full-duty Rubin L1 comparison was slower than served.

For standalone validation, stage the scripts in this directory beside all
`cute*.py` modules from `python/sglang/kernels/ops/attention/dsa/`. Use the served
base SGLang environment with CUDA, CuTe DSL and Triton available. Run on a GPU:

```bash
python public_api_check.py
IDX_FAST=1 python bench.py --shapes L1,f01,f02,f03,f04,f05,f06,f07,f08,f09,f10,f11,f12,f13,f14 --check-only
IDX_FAST=1 python bench.py --shapes L1 --reps 3 --seconds 2 --warm 2 --components
```

`bench.py --vllm` additionally requires the pinned record overlay staged under
`record/` (or `IDX_RECORD_ROOT`), including the specialized prefill indexer,
indexer_step, primitives, host, original query quantizer and MX input helpers.
`vllm_adapter.py` records their hashes and executes the original pipeline and
quantizer. Query/key fixture construction is excluded; its per-layer gate cast
is included. The two arms retain their respective FP8/FP32 and MXFP4/BF16 numerics.

CUDA graphs retain fixed metadata and inputs. All scratch must outlive graph
replays. Timings report per-arm clocks, power, repetitions, median and spread.
Compare on the same GPU under continuous duty; exploratory component timings
are not end-to-end serving results.
