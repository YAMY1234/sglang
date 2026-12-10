# K3.1 NVFP4 routed-expert benchmark

This benchmark calls the served `cutedsl_a4w4_prefill.run` path at E=896,
H=3584, I=3072, top-k=16, with random checkpoint-format E2M1 weights repacked
by the served loader. Token and intermediate quantization remain NVFP4
block-16 E4M3 with global scale 1.0. FC1 uses SiTU beta=4, linear beta=25.
The benchmark includes token quantization, routing sort/logical permutation,
FC1+activation+quantization, output zeroing, and FC2 weighted atomic combine.
It starts from prepared route IDs/weights; the router and latent projections
are outside this timing boundary.

`--include-router` also runs the served biased-sigmoid TopK API on every call,
including smoke references and profiled calls. It constructs distinct FP32
logits `[T,896]` and zero bias so the prepared per-token expert **set** is
preserved exactly, checked before measurement. Combine weights become
synthetic normalized sigmoid weights; captured or prepared combine weights
are replaced and this is logged. The router GEMM and latent projections stay
outside the boundary. Reconstructed logits deliberately separate winners
from losers, so router timing is for this synthetic distribution and may
differ from real near-boundary scores. The option is off by default.

The historical 261.3ms MoE class is 255.7ms expert kernels plus 5.6ms routing
(4.6ms TopK, 1.0ms sort), while token NVFP4 quantization belongs to its
norm/act/quant class. Default benchmark timings exclude TopK and include
token quantization; router-inclusive timings still include that quantization.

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
  --smoke-reps 3 \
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
`--select-arms` filters the tactic/variant cross-product using exact final
names. For example, with `--tactic-indices 7 --variants served,fc1_m_fast`,
`--select-arms served,tactic7:fc1_m_fast` runs only those two arms. Unknown
or empty selections fail. Timing still requires at least three `--reps`.
Scheduler variants patch Python callables only in this serial benchmark
process; they do not change the runtime. The `fc1_m_fast` arm changes only
FC1's raster ordering; `both_m_fast` is a diagnostic. Smoke compares both
final outputs and valid routed FC1 packed bytes/scales after undoing sort
order. BF16 final atomics can vary even in served-versus-served comparisons.
`--smoke-reps N` (default 1) creates a fresh served reference on each pass;
keep the `served` arm selected to emit an A/A control alongside each pass's
A/B comparisons. Every smoke record includes `rep` and `comparison`.

`--with-f3ho` appends one `f3ho` arm using the existing dormant hybrid runner,
with its own fixed two-CTA/one-CTA tactics. It is not crossed with scheduler
variants or forced tables; `--select-arms served,f3ho` selects that comparison.
Use `--tokens 16384` (or an eligible count in 12288..16384) and a matching
`--max-tokens`; 8192, counts above 16384, and `--skip-tune` are rejected.
This bench-only adapter leaves `K31PF_F3HO` unset/0 and the served dispatch
unchanged. It uses the served token quantizer, restores ordinary scheduler
functions before each F3ho call, and logs the runner source hashes and split.
Smoke aligns hybrid FC1 rows back to original token/top-k order before the
byte/scale comparison. Inspect the GPU smoke records before timing any new adapter or kernel revision.
Final BF16 errors must be reported alongside A/A controls even when FC1 is exact.

`--with-f3ho --f3ho-b-sm-counts 96,128,176` additionally appends
`f3ho_b96`, `f3ho_b128`, and `f3ho_b176`. Each arm uses the existing runner's
constructor option with a different B/S persistent grid budget; the B/S
tactics, routing partition, FP4 formats/scales, and math stay unchanged.
On a 212-SM GPU, these values give (B two-CTA clusters, S single CTAs) of
(48,116), (64,84), and (88,36); default `f3ho` uses (75,62) when
`K31PF_F3HO_BSMS` is absent. These budgets do not set physical SM affinity.
The default arm honors an inherited `K31PF_F3HO_BSMS`; each explicit split
overrides it only during its serial constructor, then restores its prior
value or absence, including on failure. Logs retain the constructor value.
Both FC compile-cache keys include the grid budget. Each selected arm owns
a runner and side stream, so allow memory for the reported per-arm buffers;
all benchmark calls and snapshots remain serial.

```bash
python3 bench.py --mode smoke --tokens 16384 \
  --cases uniform,skewed,cap:L1,cap:L46,cap:L92 \
  --capture-dir /path/to/capture-ids --served-tactics-json /results/served-table.json \
  --with-f3ho --f3ho-b-sm-counts 96,128,176 \
  --select-arms served,f3ho,f3ho_b96,f3ho_b128,f3ho_b176 \
  --smoke-reps 3 --out /results/split-smoke.jsonl
```

After inspecting these smoke results, use the same options with `--mode time
--reps 3 --out /results/split-time.jsonl` to interleave all selected arms.
Split changes can change final atomic-combine order; exact FC1 packed bytes
and scales do not establish final-output equivalence.

Split-screen status (2026-12-10): the three-repetition `smoke4`/`time4`
screen is audited at T=16384 on one VR200 with a 2300 W limit. No tested
fixed split wins across all five routing cases. B128 ties served on uniform
routing but loses to default B150 on all four nonuniform cases; B176 wins
L46 but loses to B150 elsewhere; B96 loses to B150 everywhere. The 75 smoke
records are finite with exact valid FC1 bytes/scales, but all hybrid final
outputs exceed their case's sampled A/A maximum-token relative-L2 envelope.
No final numerical-equivalence claim follows. Full ranges, arm-specific
clocks/power, boundaries and immutable code hashes are recorded in the work
line's `r1210/tasks/moe/evidence/time4-audit.md` and `smoke4-audit.md`.

The full-duty event/NVML window and captured-route loader are adapted from
the existing `moe4/bench/km4.py` benchmark; FC1 scale unswizzling follows the
existing `kern-prefill/m3-real/bin/kp_m2.py` snapshot method. No vLLM code is
used by this benchmark.

`flag_smoke.py` checks the actual existing, default-off `K31PF_F3HO=1`
startup and the public `a4w4.run` dispatch in one process. It sets the flag
before import, replays the served table (or tunes when no table is supplied),
and requires the first eligible public call to engage the runner without a
fallback. The off comparisons temporarily clear the installed runner after
initialization; on comparisons restore it. The environment remains enabled.
This checks the single-layer dispatch and numerical path, not a full model
boot, pipeline startup or CUDA graph capture.

```bash
python3 flag_smoke.py --served-tactics-json /results/served-table.json \
  --capture-dir /path/to/capture-ids --out /results/flag-smoke.jsonl \
  --reps 3 --isolate-fc2
```

The optional isolation check keeps one original top-k weight column and zeros
the other fifteen, covering all sixteen columns. It compares each weighted
BF16 contribution with A/A and A/B controls, so nonzero-contribution reduction
order cannot explain any mismatch. It does not inspect the raw FP32 MMA
accumulator. Isolation failures are reported separately from the normal
finite/FC1-byte checks; the script does not invent a final-output tolerance.
