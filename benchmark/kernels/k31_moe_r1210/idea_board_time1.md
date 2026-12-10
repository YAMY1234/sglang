# Local provenance for the time1 rejected-result board draft

Draft: `idea_board_time1.json`. It is unpublished. The board is currently unreachable; no network post, duplicate query, or other message was sent. Local `board.py check` returned `ok`; `board.py code` attached the exact measured wrapper diff `63be424223..fca799cf03` for `variants.py`. The draft has not been committed by this subtask. The JSON generalizes model/site names; this companion retains the exact local evidence.

- Measured results: `/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/moe/evidence/time1/results.jsonl`, SHA256 `0ebaf9f3a8ba73bfed9faa7d4253f486f134ea73ae2477a26aff93acfc00b849`.
- Reader: `r1210/tasks/moe/evidence/time1-read.md` and `time1-read.json`.
- Hardware/conditions: Rhea `rhea0025`, physical GPU3, NVIDIA VR NVL72, UUID `62dc8901-226d-58f8-9679-d904cf6270b8`, claim `d91a7b04`, 2300 W cap. All windows cap-share1.0. Same process and GPU, T16384, E896/H3584/I3072/K16, synthetic weights and activations; three interleaved windows per arm/case, warm2s, window6s, seed1234.
- Tactic: both FCs `(128,256,256)/(128,256,128)/(1,1)`, routing tile128. Candidate changes FC1 `raster_along_m=True` only. Full-call time includes quant, sort, FC1/activation/quant, zero, FC2/combine.
- Exact measured `variants.py` SHA256 `a227111d408a6ccb3e2d2c0aa894682128b2076fadd43224c13f0d1b463bf443` equals the file in commit `fca799cf03`. Base is `63be424223`.
- Measured `bench.py` SHA256 `546f4c30df1d50485786fe7f21d0973e782775f7e13f3f7e601e53da76dce10a` is the saved file in `time1/`. Commit `fca799cf03` includes the identical timing loop plus later smoke checks and saved-table provenance validation, so its full-file hash differs. Do not claim the measured full harness equals that commit byte for byte.
- Newer commits `9165e65831` (tactic sweeps) and `b3b2bf27fd` (bounded scheduler swizzles) are not measured by time1 and are excluded from the attached code.

| routing | served median [min,max] ms | FC1 M-fast median [min,max] ms | latency change | throughput change |
|---|---|---|---:|---:|
| uniform | 2.98953 [2.96815,2.99176] | 3.76299 [3.76263,3.76343] | +25.872% | -20.554% |
| skewed rank^-0.85 | 3.17628 [3.17463,3.17763] | 3.35856 [3.35362,3.35882] | +5.739% | -5.427% |
| captured L1 | 2.84699 [2.84141,2.84733] | 3.28824 [3.28609,3.29254] | +15.499% | -13.419% |
| captured L46 | 2.46024 [2.45752,2.46495] | 2.47626 [2.47579,2.47817] | +0.651% | -0.647% |
| captured L92 | 2.77532 [2.77439,2.77536] | 2.76664 [2.76548,2.76719] | -0.313% | +0.314% |

All numbers above are measured full-call timings, three windows each, under the conditions above. One-process captured-ID inputs use synthetic BF16 activations and uniform routing weights, not captured activations. The scalar board result is uniform reciprocal-latency throughput, not a cross-routing average or E2E score.

Analytical SOL: `r1210/results/kern-sol.md` MoE[M], 92 routed layers. Full896 weights/scales are16.647192576GB/layer, a1.156055ms weight-only floor at14.4TB/s. The all-layer weight+minimum-interface floor113.107ms /92 =1.229424ms/layer; uniform served is2.43165x that estimate, candidate3.06077x. FP4 math49.005ms /92 =0.532663ms/layer is priced at2340MHz, unlike measured2004-2160MHz. These bounds do not predict achievable speed or establish repeated HBM reads.

Numerics are unvalidated in time1: no smoke/error records. The draft's `numerics.class=reorder` names the intended change category, and explicitly does not claim correctness. No NCU counters enter this post. The first profiler attempt `ncu1` refused because another process occupied GPU0 on the node; it yielded no raw.csv.
