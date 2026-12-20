# Muse Spark x Atrium GB300: SGLang snapshot of the R22 hour

This branch is the exact SGLang source tree that served the R22 hour of the Muse Spark x Atrium GB300 lane (2026-12-19,
best R-form hour so far: 107,145 tok/s/GPU (input + output tokens per second per GPU, AgentX scoring), cache hit 94.40 %, 17 errored requests of 106,680; R form = AgentX
agentx-harness 1.0.14 with the warm-up state restored from a seed hour, so it is not an unmodified canonical AgentX run).

## Base

- Container image: `lmsysorg/sglang:nightly-cu134-20261203-303484f` (arm64).
- The image's `/sgl-workspace/sglang` is a shallow git clone at `303484f3da5789f0a405bc8cfc158dff6d3791b8` (`.git` HEAD read from the image;
  `sglang._version` = `0.0.0.dev1+g303484f3d`). All 13,222 files tracked at that commit exist in the image with the same
  sizes; the image adds only build outputs (rust `target/` dirs, compiled `*.so` extensions, `_version.py`).
- The first commit of this branch above `303484f3da57` is layer 00 below.

## How the files map to the run

The run did not install a modified SGLang. It started the image above and bind-mounted single files over it. Each file
`python/...` in this branch was mounted at `/sgl-workspace/sglang/python/...` (same relative path). Files under
`muse_spark_r22/mounts/<X>` were mounted at `/<X>` in the container and are not part of the SGLang package:

- `muse_spark_r22/mounts/eplb/place16-b56cbe7b.json`: the per-layer EP expert placement map read by `muse_spark.py`
  through `SGLANG_MUSE_EP_PLACEMENT` (decode only).
- `muse_spark_r22/mounts/w24skdec/skdec/`: the speculative-decode attention kernel package loaded through
  `SGLANG_MUSE_SKDEC_PATH=/w24skdec` (decode only); `api.py` is the B1 layer's copy.

Every mounted file appears exactly once in the run config; when two layers provide the same path, the later layer's
copy was the one mounted. The commits apply the layers in that order, so each path's final content is the mounted one.

Not in this branch (separate code on `PYTHONPATH`, not SGLang): the Atrium plugin (`SGLANG_PLUGINS=atrium`, Atrium revision
`09d73dfe4899fd10e4af9f4910ede07b88a85a37`), the pack's plugin site directory, the Dynamo wheel
`1.8.0.dev20261202+dwarm15a1d89b` and the benchmark client.

## Layers (commit order = mount precedence, later wins)

Layers 00-13 are the base PP4 recipe's asset mounts that survive into the run (recipe copies that a later pack layer
replaced are not committed). Layers 14-30 are the pack's own `sglang-overlay/<layer>` directories in the order the pack's
`arm_overlay.selected_entries()` applies them. "replaces image" = the file exists at the base commit; "new" = not in the
image; "replaces layer N" = an earlier layer of this branch provided it.

### 00 recipe asset pp4/overlay-ds3

Source: base recipe mount (pp4 recipe assets). Commit `c780269b6126`.

- `python/sglang/kernels/ops/kvcache/__init__.py` (replaces image file)
- `python/sglang/kernels/ops/kvcache/strided_staging.py` (new)
- `python/sglang/srt/arg_groups/pd_disaggregation_hook.py` (replaces image file)
- `python/sglang/srt/arg_groups/serving_hook.py` (replaces image file)
- `python/sglang/srt/arg_groups/speculative_hook.py` (replaces image file)
- `python/sglang/srt/disaggregation/base/conn.py` (replaces image file)
- `python/sglang/srt/disaggregation/common/direct_store.py` (new)
- `python/sglang/srt/disaggregation/common/staging_buffer.py` (replaces image file)
- `python/sglang/srt/disaggregation/common/staging_handler.py` (replaces image file)
- `python/sglang/srt/disaggregation/common/utils.py` (replaces image file)
- `python/sglang/srt/mem_cache/hicache_storage.py` (replaces image file)
- `python/sglang/srt/mem_cache/kv_cache_configurator.py` (replaces image file)
- `python/sglang/srt/mem_cache/memory_pool.py` (replaces image file)
- `python/sglang/srt/mem_cache/pool_host/base.py` (replaces image file)
- `python/sglang/srt/mem_cache/storage/mooncake_store/managed_l3.py` (new)
- `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py` (replaces image file)
- `python/sglang/srt/model_executor/pool_configurator.py` (replaces image file)
- `python/sglang/srt/model_executor/runner/base_runner.py` (replaces image file)
- `python/sglang/srt/speculative/dflash_draft_window.py` (new)
- `python/sglang/srt/speculative/dflash_utils.py` (replaces image file)
- `python/sglang/srt/speculative/dflash_worker_v2.py` (replaces image file)

### 01 recipe asset pp4/w5/hr/ovl

Source: base recipe mount (pp4 recipe assets). Commit `b45b1046212d`.

- `python/sglang/srt/managers/cache_controller.py` (replaces image file)
- `python/sglang/srt/mem_cache/hicache_miss_trace.py` (new)
- `python/sglang/srt/mem_cache/storage_prefetch.py` (replaces image file)

### 02 recipe asset pp4/w19/overlay-probe-frz

Source: base recipe mount (pp4 recipe assets). Commit `8478428fc512`.

- `python/sglang/srt/mem_cache/hicache_l3_probe.py` (new)
- `python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py` (replaces image file)

### 03 recipe asset pp4/w26/overlay-dr2

Source: base recipe mount (pp4 recipe assets). Commit `2182904ea77c`.

- `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py` (replaces image file)

### 04 recipe asset pp4/w19/overlay-ppmin

Source: base recipe mount (pp4 recipe assets). Commit `37fa0f45960b`.

- `python/sglang/srt/mem_cache/hicache_l3_excl.py` (new)
- `python/sglang/srt/mem_cache/hicache_ppmin.py` (new)

### 05 recipe asset pp4/w21/overlay-sctrim

Source: base recipe mount (pp4 recipe assets). Commit `c5796269bfde`.

- `python/sglang/srt/mem_cache/hicache_sidecar_trim.py` (new)

### 06 recipe asset pp4/w26/overlay-dr3

Source: base recipe mount (pp4 recipe assets). Commit `4674f6a27c7f`.

- `python/sglang/srt/mem_cache/hicache_l3_refresh.py` (new)

### 07 recipe asset pp4/w20/overlay-stack-e2e

Source: base recipe mount (pp4 recipe assets). Commit `5c6ebae422db`.

- `python/sglang/srt/mem_cache/hicache_l3_touch.py` (new)

### 08 pack swafree

Source: base recipe mount (pp4 recipe assets). Commit `ac66b7cc31a2`.

- `python/sglang/srt/managers/schedule_batch.py` (replaces image file)

### 09 recipe asset pp4/w21/overlay-hw2

Source: base recipe mount (pp4 recipe assets). Commit `e09e05ae7285`.

- `python/sglang/srt/mem_cache/hicache_hit_wait.py` (new)

### 10 recipe asset pp4/overlay-exf

Source: base recipe mount (pp4 recipe assets). Commit `692f30a537a2`.

- `python/sglang/srt/managers/pp_exec_trace.py` (new)

### 11 recipe asset pp4/w24/fmha/overlay-skdec2/pkg

Source: base recipe mount (pp4 recipe assets). Commit `4756bdc07adb`.

- `muse_spark_r22/mounts/w24skdec/skdec/__init__.py` (new)
- `muse_spark_r22/mounts/w24skdec/skdec/api.py` (new)
- `muse_spark_r22/mounts/w24skdec/skdec/skdec.py` (new)
- `muse_spark_r22/mounts/w24skdec/skdec/skdec2.py` (new)

### 12 recipe asset pp4/w12/overlay-fin

Source: base recipe mount (pp4 recipe assets). Commit `80e2e94e5532`.

- `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` (replaces image file)

### 13 recipe asset pp4/w12/overlay-moetac

Source: base recipe mount (pp4 recipe assets). Commit `13c519705fd5`.

- `python/sglang/srt/model_executor/runner/flashinfer_autotune.py` (replaces image file)

### 14 pack sglang-overlay/a3ffc773fcfbd2feda4f43dbae344a430014fb3a

Source: SGLANG_SHA a3ffc773fcfbd2feda4f43dbae344a430014fb3a (parent 66167b191a2116f74b5cb1f8c051a7a533ab28dd; scheduler.py from 8006433f464ff8c4432be4b051da58a9d6db79a9). Commit `bc1bdfe88635`.

- `python/sglang/srt/disaggregation/prefill.py` (replaces image file)
- `python/sglang/srt/managers/scheduler.py` (replaces image file)
- `python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py` (replaces image file)
- `python/sglang/srt/mem_cache/unified_radix_cache.py` (replaces image file)

### 15 pack sglang-overlay/eager-09d73dfe4899fd10e4af9f4910ede07b88a85a37

Source: CODE_SHA eager sources (Atrium revision 09d73dfe4899). Commit `f36473eb7abf`.

- `python/sglang/srt/disaggregation/common/bootstrap.py` (replaces image file)
- `python/sglang/srt/disaggregation/common/conn.py` (replaces image file)
- `python/sglang/srt/disaggregation/decode.py` (replaces image file)
- `python/sglang/srt/disaggregation/mooncake/conn.py` (replaces image file)
- `python/sglang/srt/disaggregation/prefill.py` (replaces layer 14)
- `python/sglang/srt/disaggregation/utils.py` (replaces image file)
- `python/sglang/srt/managers/pp_executor.py` (new)
- `python/sglang/srt/managers/scheduler_pp_mixin.py` (replaces image file)

### 16 pack sglang-overlay/fill-810d6c0ad17ad62f5b7e261e78a34734e5d1e74e

Source: FILL_SHA fill overlay. Commit `9e201486a2f1`.

- `python/sglang/srt/environ.py` (replaces image file)
- `python/sglang/srt/managers/scheduler.py` (replaces layer 14)
- `python/sglang/srt/managers/warmup_fill.py` (new)
- `python/sglang/srt/models/muse_spark.py` (replaces image file)

### 17 pack sglang-overlay/pp4-omni

Source: PP4_OMNI pipeline-capable Omni model. Commit `2ebc885a0025`.

- `python/sglang/srt/models/muse_spark_omni.py` (replaces image file)

### 18 pack sglang-overlay/rewind-e47e6e55e8feeb14b59863397e658fab1e322a51

Source: REWIND_SGL_SHA. Commit `bb3d969b919c`.

- `python/sglang/srt/disaggregation/mori/conn.py` (replaces image file)
- `python/sglang/srt/disaggregation/nixl/conn.py` (replaces image file)
- `python/sglang/srt/mem_cache/kv/plan.py` (replaces image file)
- `python/sglang/srt/mem_cache/kv_cache_builder.py` (replaces image file)
- `python/sglang/srt/mem_cache/static_kv_storage.py` (replaces image file)
- `python/sglang/srt/mem_cache/unified_cache/components/swa.py` (replaces image file)
- `python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py` (replaces layer 14)

### 19 pack sglang-overlay/keep-0fcc6a25bc5c89fcf2e5471eaca7988fc80e125f

Source: KEEP_SGL_SHA. Commit `92ae71fcf2fc`.

- `python/sglang/srt/disaggregation/prefill.py` (replaces layer 15)
- `python/sglang/srt/environ.py` (replaces layer 16)
- `python/sglang/srt/managers/schedule_policy.py` (replaces image file)
- `python/sglang/srt/managers/scheduler.py` (replaces layer 16)
- `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py` (replaces image file)
- `python/sglang/srt/mem_cache/base_prefix_cache.py` (replaces image file)

### 20 pack sglang-overlay/d5-32232efa19cea49c0434c6d42c668c319a8a00f1

Source: D5_SGL_SHA (Atrium examples overlay). Commit `3a1d17bd07af`.

- `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` (replaces image file)
- `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` (replaces image file)
- `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` (replaces image file)
- `python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py` (replaces image file)

### 21 pack sglang-overlay/dl-1dc999c634b9bd2a9e150e091401174c707e9660

Source: DL_SGL_SHA. Commit `5b72177586ae`.

- `python/sglang/srt/disaggregation/decode.py` (replaces layer 15)
- `python/sglang/srt/environ.py` (replaces layer 19)
- `python/sglang/srt/managers/req.py` (replaces image file)
- `python/sglang/srt/managers/scheduler.py` (replaces layer 19)
- `python/sglang/srt/managers/scheduler_components/load_inquirer.py` (replaces image file)
- `python/sglang/srt/managers/scheduler_components/request_list.py` (replaces image file)

### 22 pack sglang-overlay/b1-7a835ccb1afd2b901c918e20970fc68d039146ab

Source: B1_SGL_SHA (Atrium examples overlay). Commit `567c55f959a5`.

- `python/sglang/srt/layers/attention/trtllm_mha_backend.py` (replaces image file)
- `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py` (replaces image file)
- `python/sglang/srt/models/muse_spark.py` (replaces layer 16)
- `muse_spark_r22/mounts/w24skdec/skdec/api.py` (replaces layer 11)

### 23 pack sglang-overlay/ppdp-6cb4ae5fd7861138e8303c82fd8f1378854219f2

Source: PPDP_SGL_SHA. Commit `e0b532f3f856`.

- `python/sglang/srt/disaggregation/mooncake/conn.py` (replaces layer 15)
- `python/sglang/srt/disaggregation/prefill.py` (replaces layer 19)

### 24 pack sglang-overlay/route-f273c83522630ab247e6dba3c2a93308b43ab4f1

Source: ROUTE_SGL_SHA. Commit `03a86d28e737`.

- `python/sglang/srt/managers/scheduler_components/load_inquirer.py` (replaces layer 21)

### 25 pack sglang-overlay/fmk-937accaa726f

Source: FMK_SGL_ID. Commit `9b462bec813e`.

- `python/sglang/srt/layers/attention/fmk_context_fmha.py` (new)
- `python/sglang/srt/layers/attention/fmk_context_fmha_kernel.py` (new)
- `python/sglang/srt/layers/attention/fmk_prefill.py` (new)
- `python/sglang/srt/layers/attention/trtllm_mha_backend.py` (replaces layer 22)

### 26 pack sglang-overlay/pnorm-2d3df19057967b1677e465643843444289c68682

Source: PNORM_SGL_SHA. Commit `46f2f2ec5b3d`.

- `python/sglang/kernels/ops/layernorm/muse_spark_pp_boundary.py` (new)
- `python/sglang/srt/models/muse_spark.py` (replaces layer 22)

### 27 pack sglang-overlay/ppx-9cdac16ccadc1ce1992284446646414ea8541246

Source: PPX_SGL_SHA. Commit `739bfc0f3785`.

- `python/sglang/srt/managers/pp_executor.py` (replaces layer 15)
- `python/sglang/srt/managers/pp_schedule_replay.py` (new)
- `python/sglang/srt/managers/pp_shm_handoff.py` (new)

### 28 pack sglang-overlay/dplace-8a9cef710ec6878de651ffe07e95a859a9eb1935

Source: DPLACE_SGL_SHA. Commit `1600d016e9eb`.

- `python/sglang/srt/disaggregation/common/bootstrap.py` (replaces layer 15)
- `python/sglang/srt/disaggregation/common/conn.py` (replaces layer 15)
- `python/sglang/srt/disaggregation/decode.py` (replaces layer 21)
- `python/sglang/srt/disaggregation/fake/conn.py` (replaces image file)
- `python/sglang/srt/disaggregation/mooncake/conn.py` (replaces layer 23)
- `python/sglang/srt/environ.py` (replaces layer 21)
- `python/sglang/srt/managers/data_parallel_controller.py` (replaces image file)
- `python/sglang/srt/managers/dp_decode_placement.py` (new)
- `python/sglang/srt/managers/io_struct.py` (replaces image file)
- `python/sglang/srt/managers/load_snapshot.py` (replaces image file)
- `python/sglang/srt/managers/req.py` (replaces layer 21)
- `python/sglang/srt/managers/scheduler.py` (replaces layer 21)
- `python/sglang/srt/managers/scheduler_components/dp_attn.py` (replaces image file)
- `python/sglang/srt/managers/scheduler_components/load_inquirer.py` (replaces layer 24)

### 29 pack sglang-overlay/dplaceld-eee9b29e06a56ced892e1715a6c4e26895dd8354

Source: DPLACELD_SGL_SHA. Commit `33e6f40cef26`.

- `python/sglang/srt/managers/dp_decode_placement.py` (replaces layer 28)
- `python/sglang/srt/managers/load_snapshot.py` (replaces layer 28)
- `python/sglang/srt/managers/scheduler_components/load_inquirer.py` (replaces layer 28)

### 30 pack sglang-overlay/eplbmap-761ba8eede56a0192e729da67402f846076f9fe4

Source: EPLBMAP layer id. Commit `b3f283d25b7f`.

- `muse_spark_r22/mounts/eplb/place16-b56cbe7b.json` (new)
- `python/sglang/srt/models/muse_spark.py` (replaces layer 26)

## Launch (from the run's rendered config)

- Hardware: GB300, 4 GPUs per node, 8 GPU nodes plus one CPU node for the
  frontend, router and client.
- Prefill: 4 workers, 4 GPUs each (one node each): TP1 x PP4, layer partition 15,17,16,14.
- Decode: 1 worker on 4 nodes, 16 GPUs: TP16, attention DP16, EP16, DP LM head.
- Frontend: Dynamo (`router-mode kv`), nginx session affinity on `X-Dynamo-Session-ID`; frontend env `DYN_NATS_REQUEST_TIMEOUT_SECS=1800`, `DYN_ROUTER_USE_KV_EVENTS=false`, `DYN_ROUTER_TTL_SECS=14400`, `DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT=1285`.
- Client: AgentX agentic-coding traces, agentx-harness 1.0.14, 1056 concurrent sessions, 3600 s window,
  10 warm-up requests per lane, max context 1048576; KV offload backend `atrium`.
- Speculative decoding: DFlash, 8 draft tokens, synthetic acceptance (`SGLANG_SIMULATE_ACC_LEN=4.05`, `match-expected`,
  `real-draft-token`), as AgentX allows.
- The pack launcher ran with `DPROUTE=off`: the pack already carries the DP decode placement files (layers 28-29) and
  env rows (`SGLANG_DP_DECODE_*` below), so the launcher added no routing layer of its own.

Values that are container paths (cache, log and model directories) are shown as placeholders. The run also set
`ATRIUM_WUSTATE_DIR`, `ATRIUM_WUSTATE_KEY`, `ATRIUM_WUSTATE_NODE` and `ATRIUM_WUSTATE_THREADS` on both roles to restore the
seed hour's warm-up state (run-specific; omitted below).

### prefill server args

```
--attention-backend trtllm_mha
--chunked-prefill-size 8192
--disaggregation-transfer-backend mooncake
--dyn-reasoning-parser muse_spark_open
--dyn-tool-call-parser muse_spark_open
--custom-jinja-template <chat template .jinja (no-date variant)>
--enable-cache-report
--enable-metrics
--enable-request-time-stats-logging
--expert-parallel-size 1
--kv-cache-dtype fp8_e4m3
--max-running-requests 128
--mem-fraction-static 0.941
--mm-feature-transport cpu
--moe-runner-backend flashinfer_trtllm
--page-size 128
--quantization modelopt_fp4
--reasoning-parser muse
--schedule-policy shortest-prefill-first
--served-model-name meta-models/Muse-Spark-Open-816B-A42B-NVFP4
--speculative-algorithm DFLASH
--speculative-draft-attention-backend trtllm_mha
--speculative-draft-model-path <DFlash2 draft model dir>
--speculative-num-draft-tokens 8
--swa-full-tokens-ratio 0.1
--tensor-parallel-size 1
--tokenizer-backend fastokens
--tokenizer-worker-num 4
--trust-remote-code
--watchdog-timeout 3600
--pipeline-parallel-size 4
--pp-async-batch-depth 2
--disable-overlap-schedule
--disaggregation-decode-allocation-policy prefill_complete
--optimistic-prefill-attempts 1
```

### prefill env

```
SGLANG_PP_COMM_OVERLAP=1
SGLANG_PP_LAZY_SEND_COMMIT=8
SGLANG_PREFILL_FMK=1
SGLANG_BF16_MOE_TILE_PIN=128
SGLANG_PP_SHM_HANDOFF=1
SGLANG_PP_EXECUTOR_MODE=1
SGLANG_PP_LAYER_PARTITION=15,17,16,14
SGLANG_FINALIZE_DYNAMIC_M=1
SGLANG_PP_PHASE_TRACE=1
SGLANG_PP_TRACE_PRE_SUBS=1
SGLANG_PP_TRACE_DIR=<container path>
SGLANG_PP_TRACE_MAX_ITERS=2000000000
SGLANG_SPF_MAX_WAIT_TOKENS=0
SGLANG_SPF_MATCH_REFRESH_PASSES=4
SGLANG_SPF_MATCH_HEAD=32
DYN_SKIP_SGLANG_LOG_FORMATTING=1
HF_HUB_CACHE=<container path>
HF_HUB_OFFLINE=1
MC_FORCE_MNNVL=1
MOONCAKE_PROTOCOL=nvlink
NCCL_CUMEM_ENABLE=1
NCCL_MNNVL_ENABLE=1
OMP_NUM_THREADS=8
PYTHONNOUSERSITE=1
PYTHONUNBUFFERED=1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
SGLANG_DISAGG_STAGING_BUFFER=1
SGLANG_ENABLE_EMBED_REPLICATION=1
SGLANG_MOE_NVFP4_DISPATCH=0
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1
SGLANG_PARALLEL_PROMPT_ENCODE=0
SGLANG_PLUGINS=atrium
SGLANG_SPEC_TP_SYNC=all
SGLANG_TIMEOUT_KEEP_ALIVE=1800
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=1
SGLANG_CACHE_DIR=<container path>
SGLANG_JIT_CACHE_DIR=<container path>
TRITON_CACHE_DIR=<container path>
TORCHINDUCTOR_CACHE_DIR=<container path>
CUDA_CACHE_PATH=<container path>
FLASHINFER_WORKSPACE_BASE=<container path>
TORCH_EXTENSIONS_DIR=<container path>
XDG_CACHE_HOME=<container path>
TORCH_DISTRIBUTED_DEFAULT_TIMEOUT=1800
CUDA_DEVICE_ORDER=PCI_BUS_ID
NCCL_IB_DISABLE=1
SGLANG_SIMULATE_ACC_LEN=4.05
SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
TZ=UTC
SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA=1
SGLANG_DISAGG_PREFILL_COMPLETE_HYBRID=1
SGLANG_DISAGG_TRANSFER_STATS_INTERVAL=30
SGLANG_DISAGG_SHARD_BY_ROOM=1
SGLANG_DISAGG_STAGING_DEFER_WAIT_PER_PASS=1
SGLANG_DISAGG_DIRECT_STORE=1
SGLANG_DISAGG_PP_EAGER_SEND=0
SGLANG_DISAGG_TRANSFER_STATS_DETAIL=1
SGLANG_DISAGG_DIRECT_STORE_STATE=1
ATRIUM_SGL_NIC_GID_INDEX=0
TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S=30
ATRIUM_SGL_DEGRADE_GRACE_S=30
TRTLLM_ATRIUM_NATIVE_DIR=<container path>
ATRIUM_SERVICE_ADDR_FILE=<container path>
ATRIUM_LOG_DIR=<container path>
ATRIUM_SGL_GROUPED_REGIONS=1
ATRIUM_ROLE=ctx
ATRIUM_SGL_P_LAND_THREAD=1
ATRIUM_SGL_P_STAGED_ADMIT=1
ATRIUM_SGL_P_GRANT_AT_PICK=0
ATRIUM_SGL_P_READ_AHEAD=1
ATRIUM_SGL_P_NATIVE_POST=1
ATRIUM_SGL_P_GRANT_WAIT_MS=1000
ATRIUM_SGL_P_STAGE=1
ATRIUM_SGL_P_STAGE_CHECKS=1
ATRIUM_SGL_HOST_GENS=1
ATRIUM_SGL_P_STAGE_AHEAD=1
ATRIUM_SGL_RANK_READY_REMATCH=1
ATRIUM_SGL_EXPORT_EPOCH=1
ATRIUM_SGL_P_STAGE_MB=256
ATRIUM_SGL_P_TIER=1
ATRIUM_SGL_P_TIER_PEERS=0
ATRIUM_SGL_P_TIER_CHAIN=1
ATRIUM_SGL_P_TIER_GRANT=0
ATRIUM_SGL_P_TIER_RINGS=1
ATRIUM_SGL_P_TIER_CLAIM=1
ATRIUM_SGL_P_TIER_GBS=4
ATRIUM_SGL_P_TIER_LATENCY_MS=240
ATRIUM_SGL_P_LAND_RECOVERY=1
ATRIUM_SGL_RETAINED_WINDOW=1
SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE=1
ATRIUM_SGL_REWIND=1
ATRIUM_SGL_REWIND_TOKENS=1024
ATRIUM_SGL_EAGER_RECOMPUTE=1
SGLANG_PREFILL_FMK_EARLY_QK=0
SGLANG_PREFILL_FMK_DYNAMIC=1
PYTHONPATH=<Atrium plugin checkout>:<pack plugin_site dir>
```

### decode server args

```
--attention-backend trtllm_mha
--chunked-prefill-size 65536
--cuda-graph-max-bs-decode 48
--disaggregation-transfer-backend mooncake
--dyn-reasoning-parser muse_spark_open
--dyn-tool-call-parser muse_spark_open
--custom-jinja-template <chat template .jinja (no-date variant)>
--enable-cache-report
--enable-metrics
--enable-request-time-stats-logging
--expert-parallel-size 16
--kv-cache-dtype fp8_e4m3
--max-running-requests 768
--mem-fraction-static 0.92
--mm-feature-transport cpu
--moe-runner-backend flashinfer_trtllm
--page-size 128
--quantization modelopt_fp4
--reasoning-parser muse
--served-model-name meta-models/Muse-Spark-Open-816B-A42B-NVFP4
--speculative-algorithm DFLASH
--speculative-draft-attention-backend trtllm_mha
--speculative-draft-model-path <DFlash2 draft model dir>
--speculative-num-draft-tokens 8
--swa-full-tokens-ratio 0.046
--tensor-parallel-size 16
--tokenizer-backend fastokens
--tokenizer-worker-num 4
--trust-remote-code
--watchdog-timeout 3600
--disaggregation-decode-allocation-policy prefill_complete
--attn-dp-size 16
--enable-dp-lm-head
--disable-prefill-cuda-graph
--disable-radix-cache
--load-balance-method total_tokens
--load-snapshot-publish-interval 1
```

### decode env

```
DYN_SKIP_SGLANG_LOG_FORMATTING=1
HF_HUB_CACHE=<container path>
HF_HUB_OFFLINE=1
MC_FORCE_MNNVL=1
MOONCAKE_PROTOCOL=nvlink
NCCL_CUMEM_ENABLE=1
NCCL_MNNVL_ENABLE=1
OMP_NUM_THREADS=8
PYTHONNOUSERSITE=1
PYTHONUNBUFFERED=1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
SGLANG_DISAGG_STAGING_BUFFER=0
SGLANG_ENABLE_EMBED_REPLICATION=1
SGLANG_MOE_NVFP4_DISPATCH=0
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1
SGLANG_PARALLEL_PROMPT_ENCODE=0
SGLANG_PLUGINS=atrium
SGLANG_SPEC_TP_SYNC=all
SGLANG_TIMEOUT_KEEP_ALIVE=1800
SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust
SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=1
SGLANG_CACHE_DIR=<container path>
SGLANG_JIT_CACHE_DIR=<container path>
TRITON_CACHE_DIR=<container path>
TORCHINDUCTOR_CACHE_DIR=<container path>
CUDA_CACHE_PATH=<container path>
FLASHINFER_WORKSPACE_BASE=<container path>
TORCH_EXTENSIONS_DIR=<container path>
XDG_CACHE_HOME=<container path>
TORCH_DISTRIBUTED_DEFAULT_TIMEOUT=1800
CUDA_DEVICE_ORDER=PCI_BUS_ID
NCCL_IB_DISABLE=1
SGLANG_SIMULATE_ACC_LEN=4.05
SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
TZ=UTC
SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA=1
SGLANG_DISAGG_PREFILL_COMPLETE_HYBRID=1
SGLANG_DISAGG_TRANSFER_STATS_INTERVAL=30
SGLANG_DISAGG_SHARD_BY_ROOM=1
SGLANG_DISAGG_DIRECT_STORE=1
SGLANG_DISAGG_DIRECT_STORE_STATE=1
SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS=8
SGLANG_MUSE_SKDEC=1
SGLANG_MUSE_SKDEC_PATH=/w24skdec (this branch: muse_spark_r22/mounts/w24skdec)
SGLANG_MUSE_SKDEC_KW=opt=3,pv_delay=2,hsib=1,pair=1
SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=0
GLOO_SOCKET_IFNAME=<site NIC name>
NCCL_SOCKET_IFNAME=<site NIC name>
NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=<site NIC name>
SGLANG_MUSE_DEP_A2A_PTFP4=1
SGLANG_DISAGG_PP_EAGER_SEND=0
ATRIUM_SGL_NIC_GID_INDEX=0
TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S=30
ATRIUM_SGL_DEGRADE_GRACE_S=30
TRTLLM_ATRIUM_NATIVE_DIR=<container path>
ATRIUM_SERVICE_ADDR_FILE=<container path>
ATRIUM_LOG_DIR=<container path>
ATRIUM_SGL_GROUPED_REGIONS=1
ATRIUM_ROLE=gen
ATRIUM_SGL_HOST_COPY_GBS=30
ATRIUM_SGL_HOST_COPY_SLICE_MIB=8
ATRIUM_SGL_ARENA_GIB=170
ATRIUM_SGL_ARENA_UNIFIED=1
ATRIUM_SGL_ARENA_ALLOC=mmap
ATRIUM_SGL_NIC_DEMOTE_SLICE_MIB=8
ATRIUM_SGL_NIC_DEMOTE_GBS=30
ATRIUM_SGL_EXPORT_EPOCH=1
ATRIUM_SGL_HOST_GENS=1
ATRIUM_D_WINDOW_SNAP=1
ATRIUM_D_WINDOW_RESERVE=0.03
ATRIUM_D_HELD_YIELD=1
ATRIUM_D_WINDOW_BAND_COLD=1
ATRIUM_SGL_RETAINED_WINDOW=1
ATRIUM_SGL_REWIND=1
ATRIUM_SGL_REWIND_TOKENS=1024
ATRIUM_SGL_EAGER_RECOMPUTE=1
SGLANG_DISAGG_DECODE_LOCAL_PREFILL=1
SGLANG_DISAGG_DECODE_LOCAL_PREFILL_CHUNK=8192
ATRIUM_D_GEN_LOCAL=1
PYTHONPATH=<Atrium plugin checkout>:<pack plugin_site dir>
SGLANG_DP_DECODE_PLACEMENT=1
SGLANG_DP_DECODE_BIND_AT_LANDING=1
SGLANG_DP_DECODE_REQ_COST_TOKENS=128817
SGLANG_MUSE_EP_PLACEMENT=/eplb/place16-b56cbe7b.json (this branch: muse_spark_r22/mounts/eplb/place16-b56cbe7b.json)
```
