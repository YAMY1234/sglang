# K3.1 NVFP4 routed-expert benchmark

This benchmark calls the served `cutedsl_a4w4_prefill.run` path at E=896,
H=3584, I=3072, top-k=16, with random checkpoint-format E2M1 weights repacked
by the served loader. Token and intermediate quantization remain NVFP4
block-16 E4M3 with global scale 1.0. FC1 uses SiTU beta=4, linear beta=25.
The benchmark includes token quantization, routing sort/logical permutation,
FC1+activation+quantization, output zeroing, and FC2 weighted atomic combine.
It starts from prepared route IDs/weights; the router and latent projections
are outside this timing boundary.

The AK recipe has F3HO and die-local execution disabled. The ordinary served
autotuner selects the baseline tactic. `--table-out` saves it for the separate
profiler/smoke process; `--served-tactics-json` replays that exact table.

Run inside the served CUDA 13.4 / FlashInfer 0.7.2 image, with this worktree's
`python` directory on `PYTHONPATH` and the claimed physical device selected:

```bash
python3 bench.py --mode time --tokens 16384 \
  --cases uniform,skewed,cap:L1,cap:L46,cap:L92 \
  --capture-dir /path/to/capture-ids --variants served,fc1_m_fast \
  --reps 3 --table-out /results/served-table.json --out /results/time.jsonl

python3 bench.py --mode smoke --tokens 16384 --cases uniform,skewed,cap:L46 \
  --capture-dir /path/to/capture-ids --variants served,fc1_m_fast \
  --served-tactics-json /results/served-table.json --out /results/smoke.jsonl

ncu --profile-from-start off --cache-control none --clock-control none \
  --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
  -o /results/profile python3 bench.py --mode profile --tokens 16384 \
  --cases uniform --variants served --served-tactics-json /results/served-table.json \
  --out /results/profile.jsonl
```

Timing alternates arm and shape order across at least three windows. Each
window warms for two seconds and queues real MoE calls for six seconds.
JSONL includes individual-call CUDA-event summaries, whole-window time per
call, NVML clocks/power/cap share, weight bytes, routing counts, source hashes,
and table provenance. Whole-window time may include host feed gaps; inspect
its difference from mean per-call event time before claiming full duty.
Profiler durations are explicitly not timing measurements. Never profile on
a node while another timed run is active.

`--tokens 8192,16384,32768 --variants served` measures chunk-size scaling.
At 32768, captured 16384-row routes are repeated and labeled as such. Uniform
and skewed synthetic routes always select distinct experts per token.

`--tactic-index N` adds an existing installed Rubin tactic as an A/B arm.
`--skip-tune --tactic-index N` runs only that tactic, without calling it served.
Scheduler variants patch Python callables only in this serial benchmark
process; they do not change the runtime. The `fc1_m_fast` arm changes only
FC1's raster ordering; `both_m_fast` is a diagnostic. Smoke compares both
final outputs and valid routed FC1 packed bytes/scales after undoing sort
order. BF16 final atomics can vary even in served-versus-served comparisons.

The full-duty event/NVML window and captured-route loader are adapted from
the existing `moe4/bench/km4.py` benchmark; FC1 scale unswizzling follows the
existing `kern-prefill/m3-real/bin/kp_m2.py` snapshot method. No vLLM code is
used by this benchmark.
