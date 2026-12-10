# K3.1 prefill MoE structural alternatives, r1210 moe2

This standalone benchmark starts from the task-moe harness at `fca799cf03`.
It keeps the served SGLang runtime from `63be424223` unchanged and uses the
served table, exact synthetic MXFP4-to-NVFP4 weight conversion and routing
captures. No M-tile, raster, swizzle or F3HO tuning is performed here.

Adapters:

* `trtllm_arm.py`: native FlashInfer TRT-LLM-gen routed NVFP4 SiTU.
* `cutlass_arm.py`: native FlashInfer CUTLASS NVFP4 SiTU, explicitly
  `backend="cutlass"`; it does not use the separate Cake dispatcher.
* `dieloc_arm.py`: existing `K31PF_A4W4_DIELOC` implementation from the base,
  called directly on a separate localized weight copy. Placement or setup
  decline is an error, so fallback cannot masquerade as engagement.

Both native backends receive the same E2M1 values, E4M3 block16 scales and
per-expert global scales as served. Their layout differs; conversion is done
once outside timing. The input quantizer is the served one. Every native
backend must still pass the actual full-output numerical comparison; the
shared input formats do not imply identical intermediate rounding or reduction.

Example inside the prescribed Rubin container, with this worktree's Python
package on PYTHONPATH:

```bash
python3 bench.py --mode time --tokens 16384 \
  --backends served,trtllm --autotune-backends \
  --cases uniform,skewed,cap:L1,cap:L46,cap:L92 \
  --capture-dir /path/to/capture-ids \
  --served-tactics-json /path/to/served-table-16k.json \
  --reps 3 --warm 2 --win 6 --out /path/to/results.jsonl
```

Timing brackets each candidate with served A/B/A windows and reverses case
order in the middle pass (six served and three candidate windows). It reports
whole CUDA-window duration/completed calls plus NVML clock, power, energy and
power-cap duty. Three windows in one process are the replication unit; no
restart confidence interval is claimed. Time mode repeats numerical comparisons
after tuning and measurement. Smoke mode runs three comparisons per arm/case.
The FC1 comparison maps packed values and scales back to original token/top-k
order for served and die-local; native backends do not expose that buffer.

Acceptance is final output within the observed served A/A envelope, with
max abs, max relative (denominator clamp1e-6), global relative L2 and max-token
relative L2 reported. Speed alone does not authorize integration. The result
file records rejected runs, code hashes, commands, source and claims held.

`bucket` is an optional fourth structural arm: one input quantization and output zero, then sequential expert buckets with unchanged served FC1/FC2 kernels and tactics. The default is448 experts/bucket; `K31_MOE2_BUCKET_EXPERTS` can select224 or112. It does not retain the intermediate on chip. It exposes exact packed FC1 checks and must pass the same final-output A/A gate.
