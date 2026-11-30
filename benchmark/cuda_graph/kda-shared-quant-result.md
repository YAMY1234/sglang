# Shared KDA input quantization: bounded rig result

The opt-in patch quantizes one BF16 activation once before the existing stream fork, then gives the same MXFP8 data/scales to the unchanged QKVG, beta and low-rank projections. The wide and skinny GEMMs, weights, dtypes, SP collectives and verify kernels are unchanged. Both arms include the accepted R94 graph bucket, on base `35498358d299286478e9f5704fcbb2f182fc6a60` (engine base `0841bdf846`). Engine implementation: `72bd824dddef4412fdf84c175a8bdcbf94ac1f43`.

R94 improves by **0.5766 ms/step (1.677%)**. This is a decode-only result, not counted throughput. The flag remains default-off: the broader batched greedy gate did not pass, and the high-R control did not reach three matched repeats per arm.

| Cell | Independent boots/arm | Baseline ms/step | Patch ms/step | Baseline minus patch |
|---|---:|---:|---:|---:|
| R84, bucket84 | 3 | 33.0675 ± 0.4976 | 32.6200 ± 0.2907 | +0.4475 |
| R94, bucket94 | 3 | 34.3821 ± 0.1824 | 33.8056 ± 0.2133 | +0.5766 |
| R112, bucket112, matched pacing | 2 | 38.4286 ± 0.2309 | 38.5165 ± 1.1824 | −0.0878 |

Values are mean ± sample SD across independent boots, not DP ranks. All warmed timing pauses are retained. R94 pooled boot SD is0.1984ms. The high-R difference is noise dominated; no high-R gain is established. R84/R94 used the original client. Matched high-R cells use the same448 inputs, four112-request cohorts separated by0.5s. All four DPs stay112 in B2/A2/A3/B3. A1's unpaced112/bucket112 and B1's unpaced113/112/112/111/bucket116 are retained separately. B1's three same-boot retries are not independent repeats. A4/B4 did not run: primary repeats, trace and greedy were prioritized, and the claim limit left no time for a complete extra pair.

One four-node,16-GPU claim; TP16, attention DP4, DCP4, EP16, FP8 KV, memory fraction0.916,464 running slots plus16 decode extra slots, five speculative tokens/six verify rows, simulated acceptance length3.43,120k input context and8192 output tokens. Source, args, caches and the R94 bucket are shared; only `SGLANG_K31_KDA_SHARE_INPUT_QUANT` differs. The timed window is start+15s through end−5s with the preceding log interval inside the window. R84/R94 require exact running counts; high-R preserves actual stable counts and uses them in the throughput-to-step conversion.

Correctness and engagement:

- CPU:3 tests/81 cases over all26 graph buckets and fallback conditions.
- GPU projection checks:480 cases across16 ranks. All5760 paired,11520 serial and256 saved-server/offline comparisons are bitwise; max-abs and relative errors0. Three changed-input states and output-poison graph replays pass.
- Native inputs cover layers0/44/90 at R94 and layer44 at R84. All other shapes, including R112, extend captured R94 rows. A baseline forced-eager drain reshape failure prevented native R112 capture; it is retained in the experiment record.
- All26 buckets captured on every target and draft rank in all six performance boots. Minimum full-server free memory:5.9537GiB.
- Node traces:50 target graphs on all16 GPUs per arm. Quantizer calls fall460→322 per graph. All wide and skinny GEMM launch signatures match exactly. The wide QKVG uses grid(4,1,36), block192, cluster(4,1,1),332800B dynamic shared memory and50 registers/thread.
- Real-prefill greedy:8 fixed prompts, two individual passes and two batch passes,64 output tokens each;32 cases and2048 tokens/arm. Individual A/A and B/B repeatability passes8/8 each; corresponding individual A/B outputs pass16/16 (1024 output tokens). Batch repeatability fails4/8 in baseline and4/8 in patch; corresponding batched A/B outputs differ3/16. The predeclared overall gate therefore did not pass. Baseline nondeterminism prevents attributing those batch differences to this patch; it does not prove batched equivalence.

The greedy check used an aggregate role for real prefill and acceptance, with simulation and index replay disabled. Its explicit argument differences are removal of decode-disaggregation mode, prefill caps6144 (1536/DP), and disabled radix caching to satisfy the unchanged pending-fold guard. An initial aggregate boot with default radix caching failed; that validation-config failure was fixed in the same claim. Performance configs and engine math were unchanged.

The isolated projection screen measured36.092±0.151→27.512±0.057us/layer at564 rows. Additional skinny-weight merging added no measured benefit there and was omitted. No persistent verify, P1 split, general owner/emit, precision change, counted run or unrelated block was attempted.

Machine-readable evidence: [kda-shared-quant-result.json](kda-shared-quant-result.json). Full inputs and traces stay in the experiment storage; this file contains only summaries. The idea-board post is520464b4a4af; projection-fork measurement rows were accepted in suggestion1d9001dcf41c.
