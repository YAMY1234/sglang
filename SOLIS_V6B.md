# SOLIS V6b: Qwen3.8-Flash-Next NVFP4 on VR200, AgentX max throughput

V6b is the best AgentX max-throughput configuration found by the SOLIS campaign as of 2026-12-01.
It serves `nvidia/Qwen3.8-Flash-Next-NVFP4` (revision fc694b54) with one TP1 SGLang worker per VR200 GPU behind a Dynamo frontend.

This branch is SGLang `a89019e3c6118be44d820516aaeab3056433e7ea` (the commit the `sglang-qwen38-fn-rubin-a89019e` image is built from) plus the 54 single-file overrides that were bind-mounted into that image for the measured run. Each file sits at the path it was mounted over and is byte-identical to the mounted copy (`SOLIS_V6B.sha256`). Before this branch, V6b existed only as the base image plus bind mounts and env vars, with the pieces spread over many `solis/*` branches.

Labels such as K21 or S11 are the campaign's work-item IDs. They are used in the env var names and in the component table below.

## Measured results (2026-12-01)

All three points ran on one VR200 node in the same 1-hour window, one single-GPU server each. The fourth GPU carried a background load.

- Benchmark: AgentX (InferenceX agentic-coding traces, aiperf client), `DURATION=3600`.
- **These are real-acceptance runs.** No synthetic-acceptance env was set (NEXTN, 3 steps, 4 draft tokens); the measured mean accept length was 2.32. A counted InferenceX throughput run must use synthetic acceptance at the golden AL instead (Check 11); see [Compliant counted configuration](#compliant-counted-configuration). The golden AL for this setup is also 2.32.
- Host memory: each worker step was capped at 336,378 MiB, the per-GPU share of node memory under InferenceX #4754. This cap covers the HiCache host KV, the host Mamba pool, the pinned PLE table and the process itself.

| CONC | tok/s/GPU | P90 interactivity (tok/s/user) | TTFT p90 (s) | E2E-norm p90 | mean decode batch | mean AL | requests completed / sent | errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 240 | **840,709** | 99.6 | 0.84 | 72.2 | 64.9 | 2.32 | 30,120 / 32,745 | 0 |
| 256 | **856,025** | 98.9 | 0.87 | 70.4 | 66.7 | 2.33 | 30,891 / 33,695 | 0 |
| 272 | **866,562** | 100.0 | 0.84 | 72.2 | 68.9 | 2.32 | 32,181 / 35,155 | 0 |

Caveats:
- Each point is a single run, and there was no baseline in the same window.
- After this run, the campaign adopted c256 as its main operating point. c272 also passed its latency gates in this run; it has passed in 2 of 3 runs so far.
- The "requests completed / sent" gap is requests still queued or running at the cutoff. No request failed.
- These are not an official InferenceX submission.

## Compliant counted configuration

InferenceX Check 11 requires synthetic acceptance at the golden AL for throughput runs. The drafter still runs at full fidelity. For a counted run, add these three env vars to the worker:

```bash
export SGLANG_SIMULATE_ACC_LEN=2.32
export SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
```

- **Where 2.32 comes from.** `python -m infx.golden_al_distribution lookup qwen3.8next nextn 3` (same result for `mtp`) on SemiAnalysisAI/InferenceX `main` @ `8cda79a1` (2026-12-01) returns curve `qwen3.8-flash-next-fp8__mtp__native__default-default`, thinking_on, 3 tokens, AL **2.32**.
- **Why that curve.** V6b serves NEXTN with the native MTP head, 3 steps, the default draft sampler and standard verification, with thinking on. The golden value equals the mean AL measured in the real-acceptance runs.
- **Do not hard-code these in a recipe.** The InferenceX srt driver injects them from the curve (`infx/srt_slurm/synthetic_acceptance.py`). Set them by hand only for local runs.
- **These vars were not set in the measured run.** Its numbers above are real-acceptance results.

## Not in this branch

- **K26.** This branch is V6b minus K26. K26 is an internal fix used in the measured run (3 override files and 1 env var). It is not on this branch, is delivered separately and is not public. Without it, that code path behaves as in a89019e.
- **Benchmark harness mounts**: runner, client, caches and logs. They do not change the server.
- **AOT assets** mounted over `/opt/q38-runtime/aot`. Their cubins and manifests are byte-identical to the ones already in the a89019e image; only 3 compile logs differ. There is nothing to carry over.
- No V6b override targets a file outside the SGLang tree (plugin dirs, site-packages or scripts), so this branch has no `solis_overrides/` directory.

The Rust TreeCore extension `python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so` (S11) is a prebuilt aarch64 binary. It was force-added because `*.so` is gitignored. It is built from `rust/sglang-radix-tree` on `solis/s11-writeback-overlap`, and `SGLANG_RUST_TREE_CORE_EXTENSION_SHA256` pins it. If your image build recompiles the extension from the a89019e Rust sources, keep this file, because the S11 code needs the value-epoch bindings.

## How to run

1. Start from an image built at a89019e (`docker/Dockerfile.cu134`).
2. Make the image see this branch's files at `/sgl-workspace/sglang/...`. The measured run bind-mounted each file read-only over its path; mounting the branch's `python/` over `/sgl-workspace/sglang/python` is equivalent. The `.cuh` / JIT kernels compile on first use.
3. Launch the worker and the frontend as follows. Ports are arbitrary; the model is mounted at `/model`.

```bash
python3 -m dynamo.sglang --model-path /model --served-model-name nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --host 0.0.0.0 --port 20100 --nccl-port 20400 \
  --request-plane tcp \
  --attention-backend trtllm_mha \
  --chunked-prefill-size 16384 \
  --context-length 262144 \
  --cuda-graph-backend-decode full \
  --cuda-graph-backend-prefill breakable \
  --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 20 24 28 32 36 40 44 48 52 56 60 64 68 72 80 88 96 104 112 120 128 \
  --cuda-graph-max-bs-decode 128 \
  --decode-log-interval 10 \
  --disable-shared-experts-fusion \
  --enable-cache-report \
  --enable-gdn-replayssm-ucache \
  --enable-hierarchical-cache \
  --enable-metrics \
  --hicache-io-backend kernel \
  --hicache-mem-layout page_first \
  --hicache-size 285 \
  --hicache-write-policy write_back \
  --kv-cache-dtype fp8_e4m3 \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-verify-backend triton \
  --mamba-max-states-per-path 1 \
  --mamba-radix-cache-strategy extra_buffer_lazy \
  --mamba-ssm-dtype float16 \
  --mamba-track-interval 262144 \
  --max-mamba-cache-size 320 \
  --max-prefill-tokens 16384 \
  --max-running-requests 128 \
  --mem-fraction-static 0.89 \
  --moe-runner-backend flashinfer_trtllm \
  --page-size 64 \
  --ple-offload-backend pinned \
  --ple-offload-embedding \
  --prefill-decode-interval 15 \
  --prefill-decode-interval-min-bs 44 \
  --qsa-indexer-dtype fp8_e4m3 \
  --quantization modelopt_mixed \
  --reasoning-parser auto \
  --schedule-policy shortest-prefill-first \
  --speculative-algorithm NEXTN \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --speculative-eagle-topk 1 \
  --speculative-moe-runner-backend flashinfer_trtllm \
  --speculative-num-draft-tokens 4 \
  --speculative-num-steps 3 \
  --stream-interval 20 \
  --strip-thinking-cache \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --watchdog-timeout 1800

python3 -m dynamo.frontend --http-port=20010 --router-mode kv --router-session-affinity-ttl-secs 3600
```

The worker args are the production c176 recipe (InferenceX `qwen3.8next/sglang/vr200-fp4/agentx` `agg-top-variants`, override `c176-top-hostckpt-fp8host-mamba78`) with 2 changes: `--hicache-size` 352 → **285** (GB) and `--qsa-indexer-dtype fp8_e4m3` added.
`--mem-fraction-static 0.89` is unchanged from the recipe.

The worker env is the recipe env, with the V6b env below applied on top. The launcher also sets `DYN_REQUEST_PLANE=tcp`, `DYN_SKIP_SGLANG_LOG_FORMATTING=1`, `SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0`, `SGLANG_PYSPY_DUMP_BEFORE_CRASH=0`, the etcd endpoint and per-worker cache directories (`TRITON_CACHE_DIR`, `FLASHINFER_CACHE_DIR`, `SGLANG_CACHE_DIR`, ...). None of those are tuning.

### V6b env (62 vars, grouped by component)

The measured run also set one K26 env var. It is internal and omitted here (see Not in this branch).

```bash
# KC
export SGLANG_PERFPF_SPF_AGE_ROUNDS=0
export SGLANG_PERFPF_SPF_AGE_CAP=0
export SGLANG_PERFPF_SPF_CHUNK_MIN_PCT=0
export SGLANG_PERFPF_SPF_MATCH_EVERY=0
# K3b
export SGLANG_QSA_UNION_PREFILL_ROWTILE=1
export SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2=64
# K4
export SGLANG_HC_RSTD_PREFILL_MIN_ROWS=1024
# K7
export SGLANG_GDN_PREFILL_SM107=1
# K9
export SGLANG_GDN_CP_K9=1
export SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT=1
export SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS=1
# K10
export SGLANG_QSA_PREFILL_STREAM_TOPK=1
export SGLANG_QSA_K10_FP8_FAST=1
export SGLANG_QSA_K10_FP8_CHAIN_CTAS=64
export SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB=1024
# K21b
export SGLANG_QSA_K6_WS_SPLITS_BY_REQ=0:2,54:3,71:1,107:2,140:1
export SGLANG_QSA_K6C_WS4=1
export SGLANG_QSA_K6B_UNION_BM=1
export SGLANG_QSA_K21B_WS_RESCALE_LOG2=64
# K21
export SGLANG_QSA_K21_VSCORE=1
export SGLANG_QSA_K21_VSCORE_EPI=1
export SGLANG_QSA_K21_VSCORE_STAGES=6
export SGLANG_QSA_K21_VSCORE_PERSIST=1
export SGLANG_QSA_K21_TOPK_ZERO_STARTS=1
export SGLANG_QSA_K6_VERIFY_TOPK_WIDE=onepass
export SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS=256
export SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS=1024
# K37
export SGLANG_HC_BOUNDARY_KS_V4=10
export SGLANG_HC_BOUNDARY_K37=3114
# K39
export SGLANG_K39_MOE_DIE_LOCAL=1
export SGLANG_Q38_ROUTING_WIDE_MIN_ROWS=257
# K14
export SGLANG_K14_DRAFT_EXTEND_PRUNE=1
export SGLANG_K14_MTP_POOL_DECODE=1
export SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN=1
# K5b
export SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM=1
# K19+PG
export SGLANG_QSA_K19_FLOOR_SELECT=1
export SGLANG_QSA_K19_MAX_CAPACITY=49152
# K20a
export SGLANG_GDN_PREFILL_CONV_V2=l2
export SGLANG_GDN_PREFILL_GNORM_CUDA=1
export SGLANG_GDN_PREFILL_ALPHA_FUSED=1
# K18f
export SGLANG_HC_FUSED_FIRST_MIN_ROWS=1024
# K31
export SGLANG_QSA_PREFILL_PACK_MAX_MB=2048
# S4a
export SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED=1
export SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED=1
export SGLANG_GDN_PREFILL_SYNC_FREE_METADATA=1
# S8
export SGLANG_S8_CHUNK_PAGE_ALIGN=1
export SGLANG_S8_MAMBA_SNAPSHOT_D2H=1
export SGLANG_S8_MAMBA_SNAPSHOT_FUSED=1
# S11
export SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE=1
export SGLANG_S11_WRITE_BACK_INDEX_STREAM=1
export SGLANG_RUST_TREE_CORE_EXTENSION=/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so
export SGLANG_RUST_TREE_CORE_EXTENSION_SHA256=f838581f6fe0a664bd1364ea235569f7a42c732b28fa0ca62570daff1c6a8d50
# S12
export SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX=32768
export SGLANG_S12_SUBAGENT_IDLE_MARK_S=30
# C4
export SGLANG_HICACHE_COMPRESS=kv,idx
export SGLANG_HICACHE_COMPRESS_TABLES=runtime
export SGLANG_HICACHE_COMPRESS_DEC_CTAS=64
# C6
export SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB=5
export SGLANG_HICACHE_HOST_MEMORY_LOG_S=60
export SGLANG_HICACHE_MAMBA_SIZE_GB=50
# C6b
export SGLANG_PLE_COMPRESS=1
export SGLANG_PLE_COMPRESS_WARPS=8
```

### Recipe env (unchanged from the c176 recipe, 100 vars)

```bash
export FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN=0
export FLASHINFER_TOPK_ALGO=filtered
export MC_FORCE_MNNVL=1
export NO_COLOR=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export Q38_GDN_FRONT=1
export Q38_GDN_PDL=1
export SGLANG_BF16_GEMM_PIN_FILE=/sgl-workspace/sglang/python/sglang/srt/layers/moe/tactic_pins/qwen38next_bf16_vr200_gemm_pins.json.py
export SGLANG_CAUSAL_CONV1D_FWD_CONFIG=8,256,2,2
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=100000
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=100000
export SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH=1
export SGLANG_ENABLE_GDN_PREFILL_FUSED_STATE_COPY=1
export SGLANG_ENABLE_GDN_PREFILL_FUSED_TRACK=1
export SGLANG_ENABLE_GDN_UCACHE_FLUSH_FIRST=1
export SGLANG_ENABLE_GDN_UCACHE_FP16_KEY_RING=1
export SGLANG_ENABLE_GDN_UCACHE_FRONT=1
export SGLANG_ENABLE_GDN_UCACHE_FUSED_CONV=0
export SGLANG_ENABLE_GDN_UCACHE_FUSED_NORM=1
export SGLANG_ENABLE_GDN_UCACHE_PDL=1
export SGLANG_ENABLE_GDN_UCACHE_REQUEST_RINGS=1
export SGLANG_ENABLE_GDN_UCACHE_STRIDED_QKV=1
export SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE=1
export SGLANG_ENABLE_GDN_VERIFY_NORM_RETILE=1
export SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS=1
export SGLANG_ENABLE_POST_VERIFY_LATE_JOIN=1
export SGLANG_ENABLE_Q38_FUSED_ROUTING=1
export SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED=1
export SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION=1
export SGLANG_ENABLE_QSA_GROUPED4_DRAFT_EXTEND=1
export SGLANG_ENABLE_QSA_GROUPED4_VERIFY=1
export SGLANG_ENABLE_QSA_GROUPED4_VERIFY_CHAIN=1
export SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED=1
export SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED=1
export SGLANG_ENABLE_QSA_PREFILL_FAST_SELECT=1
export SGLANG_ENABLE_QSA_PREFILL_HOST_PATH=1
export SGLANG_ENABLE_QSA_PREFILL_SCALE_FOLD=1
export SGLANG_ENABLE_QSA_TMA_PREFILL=1
export SGLANG_ENABLE_QSA_UNION_PREFILL=1
export SGLANG_ENABLE_QWEN_MOE_PREFILL_AUTOTUNE=1
export SGLANG_FLASHINFER_TACTIC_PIN_FILE=/sgl-workspace/sglang/python/sglang/srt/layers/moe/tactic_pins/qwen38next_nvfp4_vr200_moe.json.py
export SGLANG_FORWARD_HELPER_STREAM_PRIORITY=-1
export SGLANG_FUSED_QK_NORM_ROPE_ROWS=1
export SGLANG_GDN_FUSED_VERIFY_GLUE=0
export SGLANG_GDN_PREFILL_CONV_RETILE=1
export SGLANG_GDN_TILED_COMMIT=1
export SGLANG_HC_BOUNDARY_KS_MAX_ROWS=320
export SGLANG_HC_MIX_SPLITK_MAX_ROWS=512
export SGLANG_HICACHE_BATCH_COPY_THRESHOLD=4096
export SGLANG_HICACHE_BLOCK_QUOTA=8
export SGLANG_HICACHE_GROUPED_DEVICE_FREES=1
export SGLANG_HICACHE_LOAD_BLOCK_QUOTA=8
export SGLANG_HICACHE_MAMBA_LOAD_BLOCK_QUOTA=8
export SGLANG_HICACHE_MAMBA_SLOT_STATE_ASYNC=1
export SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST=1
export SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION=1
export SGLANG_NUMA_BIND_V2=0
export SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE=0
export SGLANG_OPT_HICACHE_PINNED_INDEX_H2D=1
export SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1
export SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH=1
export SGLANG_PLB_STREAM_PRIORITY=-1
export SGLANG_PLE_FUSED_EXTEND_CONV=1
export SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES=1
export SGLANG_PLE_FUSED_VERIFY_CONV=1
export SGLANG_PLE_GATHER_PROGRAMS=64
export SGLANG_PLE_GATHER_ROWS=32
export SGLANG_PLE_PINNED_HUGEPAGE=1
export SGLANG_PLE_PREFILL_FUSED_GATE=1
export SGLANG_POST_VERIFY_MAX_GRAPH_KEYS=512
export SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING=1
export SGLANG_Q38C_EXTEND_FASTPATH=1
export SGLANG_Q38C_LOOKUP_NATIVE=1
export SGLANG_Q38C_MK_QSA=0
export SGLANG_Q38C_ROUTER_K4=1
export SGLANG_Q38C_ROUTER_WIDE=0
export SGLANG_Q38_FUSED_ROUTING_MAX_ROWS=512
export SGLANG_QSA_DECODE_CTAS_PER_ROW_LEVELS=1,256
export SGLANG_QSA_FP8_POOL_VERIFY=1
export SGLANG_QSA_FP8_POOL_VERIFY_UNION_WARPS=16
export SGLANG_QSA_FP8_POOL_VERIFY_WS=1
export SGLANG_QSA_FP8_POOL_VERIFY_WS_PDL=1
export SGLANG_QSA_FP8_POOL_VERIFY_WS_SPLITS=2
export SGLANG_QSA_FUSED_FP8_KV_WRITE=1
export SGLANG_QSA_GROUPED4_VERIFY_CHAIN_CTAS=128
export SGLANG_QSA_GROUPED4_VERIFY_CTAS=256
export SGLANG_QSA_GROUPED4_VERIFY_PIPELINE_STAGES=2
export SGLANG_QSA_PREFILL_FAST_SELECT_TOPK=onepass
export SGLANG_QSA_PREFILL_PACK_ROWS=1
export SGLANG_QSA_PREFILL_SCORER_TC=1
export SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT=1
export SGLANG_QSA_SPLIT_TOPK=0
export SGLANG_QSA_UNION_PREFILL_OUT_ALIAS=1
export SGLANG_QSA_VERIFY_TOPK=sampled
export SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS=16384
export SGLANG_QWEN_MOE_SHARED_NO_CLONE=1
export SGLANG_SPEC_ROW_ARGMAX=1
export SGLANG_TIMEOUT_KEEP_ALIVE=1800
export SGLANG_X_HC_EXTEND_MIN_ROWS=33
```

### Concurrency and client

- `CONC=240` is the V6b arm (`v6bk39_c240`). `v6bk39_c256` and `v6bk39_c272` differ only in `CONC`.
- Client: InferenceX `benchmarks/srt_agentic.sh` at `b72221178d403887e5b2cfe2a7a741a13c085ab1`, `SCENARIO_TYPE=agentic-coding`, `THINKING_MODE=thinking_on`, `DURATION=3600`, `AIPERF_TRACE_IDLE_GAP_CAP_SECONDS=300`, `AIPERF_WARMUP_REQUESTS_PER_LANE=10`, `AGENTIC_WARMUP_GRACE_PERIOD=1800`, `AIPERF_FAILED_REQUEST_THRESHOLD=0.10`, `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (session affinity through the KV router).

## Components

This branch holds 54 files in 3 commits (kernels / scheduling / capacity) on top of a89019e. "Origin" is the `YAMY1234/sglang` branch whose tree holds the same blob at the same path; `@ sha` marks files that match an earlier commit on that branch rather than its head.

| Component | Commit | What it does | Files (under `python/sglang/`) | Env switches | Origin |
|---|---|---|---|---|---|
| K3b | kernels | QSA union prefill attention with row tiling | `srt/layers/attention/qsa/union_prefill.py`<br>`srt/layers/attention/qsa/union_prefill_rowtile.py` | `SGLANG_QSA_UNION_PREFILL_ROWTILE=1`<br>`SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2=64` | solis/k-qsa-prefill |
| K4 | kernels | Hyper-connection prefill path (RSTD) | `srt/layers/hyperconnection.py` | `SGLANG_HC_RSTD_PREFILL_MIN_ROWS=1024` | solis/k-hc |
| K7 | kernels | GDN prefill kernel for sm107 | `kernels/ops/mamba/gdn_prefill_sm107.py` | `SGLANG_GDN_PREFILL_SM107=1` | solis/k-gdn-prefill |
| K9 | kernels | GDN prefill context-parallel path and sparse checkpoints | `srt/layers/attention/linear/kernels/gdn_flashinfer.py`<br>`kernels/ops/mamba/gdn_cp_t_precompute.py`<br>`kernels/ops/mamba/gdn_cp_prefill_ckpt.py` | `SGLANG_GDN_CP_K9=1`<br>`SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT=1`<br>`SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS=1` | solis/k-gdn-cp |
| K10 | kernels | FP8 indexer: prefill select, streaming top-k, tensor-core scorer | `srt/layers/attention/qsa/prefill_select.py`<br>`srt/layers/attention/qsa/prefill_scorer_tc.py` | `SGLANG_QSA_PREFILL_STREAM_TOPK=1`<br>`SGLANG_QSA_K10_FP8_FAST=1`<br>`SGLANG_QSA_K10_FP8_CHAIN_CTAS=64`<br>`SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB=1024`<br>arg `--qsa-indexer-dtype fp8_e4m3` | solis/k-fp8-indexer |
| K19+PG | kernels | Prefill floor select (K19) with a per-shape capacity gate: rows over 49,152 blocks take the previous path | `srt/layers/attention/qsa/prefill_stream_topk.py` | `SGLANG_QSA_K19_FLOOR_SELECT=1`<br>`SGLANG_QSA_K19_MAX_CAPACITY=49152` | solis/k-qsa-fbgrid @ f4f1d05 |
| K21 | kernels | Verify scoring, top-k and MQA indexer for speculative verify | `srt/layers/attention/qsa/verify_topk.py`<br>`srt/layers/attention/qsa/mqa.py`<br>`srt/layers/attention/qsa/verify_score_k21.py` | `SGLANG_QSA_K21_VSCORE=1`<br>`SGLANG_QSA_K21_VSCORE_EPI=1`<br>`SGLANG_QSA_K21_VSCORE_STAGES=6`<br>`SGLANG_QSA_K21_VSCORE_PERSIST=1`<br>`SGLANG_QSA_K21_TOPK_ZERO_STARTS=1`<br>`SGLANG_QSA_K6_VERIFY_TOPK_WIDE=onepass`<br>`SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS=256`<br>`SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS=1024` | solis/k-qsa-verify2 |
| K21b | kernels | Verify union work-split pool (K6 split table, K6c WS4, K21b rescale threshold 2^64) | `srt/layers/attention/qsa/pool_union_ws.py` | `SGLANG_QSA_K6_WS_SPLITS_BY_REQ=0:2,54:3,71:1,107:2,140:1`<br>`SGLANG_QSA_K6C_WS4=1`<br>`SGLANG_QSA_K6B_UNION_BM=1`<br>`SGLANG_QSA_K21B_WS_RESCALE_LOG2=64` | solis/k-qsa-verify3 @ f099fec |
| K31 | kernels | Bounded QSA prefill pack (chunked by PACK_MAX_MB); builds on the K14 version of the backend | `srt/layers/attention/qwen_sparse_attn_backend.py` | `SGLANG_QSA_PREFILL_PACK_MAX_MB=2048` | solis/qsa-pack-bounded |
| K14 | kernels | MTP draft path: draft-extend prune, pool decode, select attention | `srt/models/qwen4_exp_mtp.py`<br>`srt/layers/attention/qsa/pool_decode.py` | `SGLANG_K14_DRAFT_EXTEND_PRUNE=1`<br>`SGLANG_K14_MTP_POOL_DECODE=1`<br>`SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN=1` | solis/k-draft |
| K18f | kernels | Fused hyper-connection first projection for prefill | `kernels/ops/gemm/hc_rstd.py` | `SGLANG_HC_FUSED_FIRST_MIN_ROWS=1024` | solis/k-hc2 @ aadaec7 (package flattened into one file) |
| K20a | kernels | GDN prefill conv / l2norm / gated RMSNorm fusions | `kernels/ops/mamba/causal_conv1d_triton.py`<br>`kernels/ops/mamba/gdn_prefill_conv_strip_v2.py`<br>`kernels/ops/attention/fla/l2norm.py`<br>`kernels/ops/attention/fla/layernorm_gated.py`<br>`kernels/ops/attention/fla/gdn_gated_rmsnorm.py` | `SGLANG_GDN_PREFILL_CONV_V2=l2`<br>`SGLANG_GDN_PREFILL_GNORM_CUDA=1`<br>`SGLANG_GDN_PREFILL_ALPHA_FUSED=1` | solis/k-gdn-fuse |
| K37 | kernels | Hyper-connection boundary fast exit (includes K13 KS_V4) | `kernels/ops/gemm/hc_boundary_ks.py` | `SGLANG_HC_BOUNDARY_KS_V4=10`<br>`SGLANG_HC_BOUNDARY_K37=3114` | solis/k-hc-fastx |
| K5b | kernels | Prefill MoE: CuTe DSL finalize fusion and runner dispatch | `kernels/ops/moe/rubin_cutedsl_finalize_fusion.py`<br>`srt/layers/moe/moe_runner/flashinfer_trtllm.py` | `SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM=1` | solis/k-prefill-moe |
| K39 | kernels | Die-local decode MoE bundle: fused routing kernel + runner, NVFP4 CuTe prefill MoE runner, modelopt hooks (includes K13 wide routing) | `kernels/ops/moe/q38_fused_routing.py`<br>`srt/layers/moe/moe_runner/nvfp4_cute_prefill_trtllm.py`<br>`srt/layers/quantization/modelopt_quant.py`<br>`srt/layers/moe/moe_runner/q38_fused_routing.py`<br>`srt/layers/moe/moe_runner/k39_die_local.py`<br>`kernels/jit/csrc/moe/q38_fused_routing_k39.cuh` | `SGLANG_K39_MOE_DIE_LOCAL=1`<br>`SGLANG_Q38_ROUTING_WIDE_MIN_ROWS=257` | solis/k39-decode-bundle |
| K24 | kernels | NVFP4 MoE tactic pins and pin loader | `srt/layers/moe/tactic_pins/qwen38next_nvfp4_vr200_moe.json.py`<br>`srt/layers/moe/flashinfer_tactic_pins.py` | (pin table, loaded through the recipe env `SGLANG_FLASHINFER_TACTIC_PIN_FILE`) | solis/k-decode-bigb |
| K29r | kernels | BF16 GEMM tactic pins (router GEMM 384-512 rows) | `srt/layers/moe/tactic_pins/qwen38next_bf16_vr200_gemm_pins.json.py` | (pin table, loaded through the recipe env `SGLANG_BF16_GEMM_PIN_FILE`) | none (a89019e pin table + K8c + K29r router pins) |
| KC | scheduling | Shortest-prefill-first scheduling fix (port of sgl-project/sglang#46022) with the SPF aging knobs off | `srt/managers/schedule_policy.py` | `SGLANG_PERFPF_SPF_AGE_ROUNDS=0`<br>`SGLANG_PERFPF_SPF_AGE_CAP=0`<br>`SGLANG_PERFPF_SPF_CHUNK_MIN_PCT=0`<br>`SGLANG_PERFPF_SPF_MATCH_EVERY=0` | none (port of sgl-project/sglang#46022 onto a89019e) |
| S4a | scheduling | Device-ordered HiCache write-back / load-back and sync-free GDN prefill metadata (env only, code in a89019e) | (none; env only) | `SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED=1`<br>`SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED=1`<br>`SGLANG_GDN_PREFILL_SYNC_FREE_METADATA=1` | a89019e (env only) |
| S8 | scheduling | Page-aligned prefill chunk cut; fused Mamba snapshot D2H | `srt/mem_cache/prefill_budget.py`<br>`srt/mem_cache/unified_cache/components/mamba.py` | `SGLANG_S8_CHUNK_PAGE_ALIGN=1`<br>`SGLANG_S8_MAMBA_SNAPSHOT_D2H=1`<br>`SGLANG_S8_MAMBA_SNAPSHOT_FUSED=1` | solis/s8-fixes |
| S11 | scheduling | HiCache write-back on the index stream with tree value epochs; prebuilt aarch64 Rust TreeCore extension | `srt/managers/cache_controller.py`<br>`srt/mem_cache/unified_radix_cache.py`<br>`srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so` | `SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE=1`<br>`SGLANG_S11_WRITE_BACK_INDEX_STREAM=1`<br>`SGLANG_RUST_TREE_CORE_EXTENSION=/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so`<br>`SGLANG_RUST_TREE_CORE_EXTENSION_SHA256=f838581f6fe0a664bd1364ea235569f7a42c732b28fa0ca62570daff1c6a8d50` | solis/s11-writeback-overlap (the `.so` is built from its `rust/sglang-radix-tree`) |
| S12 | scheduling | Subagent sessions: short first prompts and sessions idle for 30 s are marked host-evict-first | `srt/mem_cache/cache_residency.py` | `SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX=32768`<br>`SGLANG_S12_SUBAGENT_IDLE_MARK_S=30` | solis/f2idle30 |
| C4 | capacity | Lossless host KV / indexer compression for HiCache (runtime-built tables) | `kernels/jit/csrc/kvcacheio/hicache_compress_encode.cuh`<br>`kernels/jit/csrc/kvcacheio/hicache_compress_load.cuh`<br>`kernels/ops/kvcache/hicache_compress_encode.py`<br>`kernels/ops/kvcache/hicache_compress_load.py`<br>`srt/mem_cache/hicache_compress.py`<br>`srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`<br>`srt/mem_cache/pool_host/compressed.py` | `SGLANG_HICACHE_COMPRESS=kv,idx`<br>`SGLANG_HICACHE_COMPRESS_TABLES=runtime`<br>`SGLANG_HICACHE_COMPRESS_DEC_CTAS=64` | solis/hicache-compress (`hicache_compress_load.py` @ 2156d1a) |
| C6 | capacity | Host-pool reserve margin and host-memory log; host Mamba pool 50 GB | `srt/mem_cache/pool_host/base.py` | `SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB=5`<br>`SGLANG_HICACHE_HOST_MEMORY_LOG_S=60`<br>`SGLANG_HICACHE_MAMBA_SIZE_GB=50`<br>arg `--hicache-size 285` | solis/ple-compress |
| C6b | capacity | Lossless PLE pair compression of the pinned PLE table | `kernels/jit/csrc/elementwise/qwen4_ple_codec.cuh`<br>`kernels/ops/embeddings/qwen4_ple_codec.py`<br>`srt/models/qwen4_exp_ple_codec.py` | `SGLANG_PLE_COMPRESS=1`<br>`SGLANG_PLE_COMPRESS_WARPS=8` | solis/ple-compress |
| K14+C6b | capacity | Model file: K14 draft-path changes plus the 14-line PLE codec hooks | `srt/models/qwen4_exp.py` | - | solis/k-draft (K14 proto3 model) + solis/ple-compress hooks (14 lines) |

## Boot check (2026-12-01)

A server was started from this branch's 54 files, without K26, on the a89019e image. It used the args and env above with `--hicache-size 100`, which was smaller for the check.

- It came up in about 12 minutes.
- It logged the same feature lines as the measured run:
  - K39 die-local MoE engaged, with expert weights split over 2 LDs.
  - K37 HC boundary (variant 3114).
  - PLE compression, 47.68 GiB to 40.57 GiB.
  - Rust TreeCore loaded with sha256 `f838581f`.
  - HiCache compressed host pool.
  - Weight-load memory equal to the measured run.
- It answered an arithmetic prompt and a 26.5K-token passkey prompt correctly.

This was a boot and smoke check. It was not a throughput run.

## Verify

```bash
sha256sum -c SOLIS_V6B.sha256   # 54 files, all must print OK
```
