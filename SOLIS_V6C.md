# SOLIS V6c: Qwen3.8-Flash-Next NVFP4 on VR200, AgentX max throughput

V6c is the best compliant AgentX max-throughput configuration found by the SOLIS campaign as of 2026-12-01.
It serves `nvidia/Qwen3.8-Flash-Next-NVFP4` (revision fc694b54) with one TP1 SGLang worker per VR200 GPU behind a Dynamo frontend, at CONC 256 per GPU.

This branch is SGLang `a89019e3c6118be44d820516aaeab3056433e7ea` (the commit the `sglang-qwen38-fn-rubin-a89019e` image is built from) plus the 55 single-file overrides that were bind-mounted into that image for the measured run. Each file sits at the path it was mounted over and is byte-identical to the mounted copy (`SOLIS_V6C.sha256`).

V6c = V6b (branch `solis/v6b`, which already holds K37 and K39) + **K38v3** + **K46** + `--hicache-size 289`. Relative to `solis/v6b`, 5 files changed and 1 file was added (`qsa_indexer.py`). Labels such as K21 or S11 are the campaign's work-item IDs; they appear in the env var names and in the component table below.

## Measured results (2026-12-01)

- Benchmark: AgentX (InferenceX agentic-coding traces, aiperf client), `DURATION=3600`, CONC 256, one single-GPU server per point, VR200.
- **Synthetic acceptance at the golden AL 2.32** (InferenceX Check 11), set as in [Synthetic acceptance](#synthetic-acceptance). The measured mean AL was 2.32 in every run.
- Host memory: each worker step was capped at **336,378 MiB**, the per-GPU share of node memory under InferenceX #4754 (node available memory × GPUs in the step / GPUs per node). The cap covers the HiCache host KV pool (289 GB), the host Mamba pool (50 GB), the pinned PLE table (47.7 GiB, 40.6 GiB after C6b compression) and the process itself. "Headroom" below is the cap minus the worker's peak anon + shmem memory.

| Config | CONC | tok/s/GPU | P90 interactivity (tok/s/user) | TTFT p90 (s) | E2E-norm p90 | mean decode batch | requests completed / sent | errors | headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V6c** (this branch, hicache 289) | 256 | **840,814** | 103.8 | 0.873 | 71.6 | 67.7 | 30,428 / 33,232 | 0 | 2.56 GiB |
| V6b + K37 + K39 (`solis/v6b`, hicache 285), run 1 | 256 | 828,052 | 100.8 | 0.993 | 68.2 | 68.6 | 29,974 / 32,778 | 0 | 6.23 GiB |
| V6b + K37 + K39, run 2 (same window, same arm) | 256 | 831,289 | 102.3 | 0.958 | 69.3 | 68.7 | 30,040 / 32,844 | 0 | 6.34 GiB |

Caveats:
- The V6c point is a single run. The two V6b + K37 + K39 runs came from an earlier 1-hour window on another node. The VR200 cards ran power-capped and their mean SM clocks differ by card, which moves a single run by up to ~1%. Corrected to a common clock, V6c is about 845k and the two V6b + K37 + K39 runs about 827k each.
- **Synthetic acceptance runs ~2.8–3% slower than real acceptance at the same mean AL.** Under synthetic acceptance the accepted text is near-greedy draft output, which routes ~17% more experts per verify step (MoE +0.4 ms per verify round at decode batch 64). The real-acceptance V6b point at CONC 256 was 856,025 tok/s/GPU; the synthetic numbers above are the ones to quote.
- "Requests completed / sent" counts requests still queued or running at the cutoff as not completed. No request failed.
- Other GPUs on the same node ran other configurations in the same window.
- These are not an official InferenceX submission.

## Synthetic acceptance

InferenceX Check 11 requires synthetic acceptance at the golden AL for throughput runs; the drafter still runs at full fidelity. The measured V6c run set:

```bash
export SGLANG_SIMULATE_ACC_LEN=2.32
export SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
```

- **Golden AL.** `python -m infx.golden_al_distribution lookup qwen3.8next mtp 3` (same result for `nextn`) on SemiAnalysisAI/InferenceX `main` @ `8cda79a1` returns curve `qwen3.8-flash-next-fp8__mtp__native__default-default` (native MTP head, default draft sampler, standard verification), thinking_on, 3 draft steps, AL **2.32**. V6c serves NEXTN with 3 steps, 4 draft tokens, top-k 1, the default draft sampler and standard verification, with thinking on.
- **Do not hard-code these in a recipe.** The InferenceX srt driver injects them from the curve (`infx/srt_slurm/synthetic_acceptance.py`). Set them by hand only for local runs.
- **Optional, not part of the measured V6c number:** three existing engine knobs cut the synthetic-acceptance path's own overhead without changing the acceptance distribution (AL 2.31–2.32 in every arm tested): `SGLANG_Q35MF_FUSED_ACCEPT=1` (−15.4 µs per verify round), `MKH_N3C=1` (−3 µs), `SGLANG_PERFLL_HOST_SIM_PREDRAW=1` (host only). Together −19.5 µs per round, about +0.05% tok/s/GPU.

## Not in this branch

- **QSA pending-ring fix.** The measured runs carried an internal interim fix for the size of the QSA pending-key ring under speculative verification (3 override files: `srt/layers/attention/qsa/metadata.py`, `srt/layers/attention/qsa/graph_metadata.py`, `srt/mem_cache/qsa_kv_pool.py`, plus `SGLANG_QSA_PENDING_RING_GROUPS=2`). The public fix for the same issue is **sgl-project/sglang#54413**, which sizes the ring from the speculative config instead of an env var. **Apply #54413 before serving this branch with speculative decoding.** It is not committed here because it does not apply cleanly on a89019e + V6c (checked 2026-12-01 against the PR head `ce7751b5`):
  - The five core files apply cleanly: `qsa/metadata.py`, `qsa/graph_metadata.py`, `mem_cache/qsa_kv_pool.py`, `qsa/qsa_indexer.py` (on top of the K46 version), `speculative/multi_layer_eagle_worker_v2.py`.
  - Three hunks conflict, all small: `qwen_sparse_attn_backend.py` hunk 1 (a comment line; this file is the K31 override, the other 5 hunks apply with offsets), `speculative/draft_utils.py` hunk 1 (import formatting; `max_speculative_num_draft_tokens` already exists in a89019e's `runtime_context.py`), and `disaggregation/mori/conn.py` (disaggregated serving only, unused by this aggregated recipe).
  - Tests: `test_qsa.py` conflicts and `test_qsa_npu.py` does not exist at a89019e.
  - The #54413 form was not run under this recipe's AgentX benchmark; the measured numbers above come from the interim fix.
- **Benchmark harness mounts** (runner, client, caches, logs). They do not change the server.
- **AOT assets** mounted over `/opt/q38-runtime/aot`: cubins and manifests are byte-identical to the ones already in the a89019e image.
- No V6c override targets a file outside the SGLang tree, so there is no `solis_overrides/` directory.

The Rust TreeCore extension `python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so` (S11) is a prebuilt aarch64 binary, force-added because `*.so` is gitignored. It is built from `rust/sglang-radix-tree` on `solis/s11-writeback-overlap`, and `SGLANG_RUST_TREE_CORE_EXTENSION_SHA256` pins it. If your image build recompiles the extension from the a89019e Rust sources, keep this file: the S11 code needs its value-epoch bindings.

## How to run

1. Start from an image built at a89019e (`docker/Dockerfile.cu134`).
2. Make the image see this branch's files at `/sgl-workspace/sglang/...`. The measured run bind-mounted each file read-only over its path; mounting the branch's `python/` over `/sgl-workspace/sglang/python` is equivalent. The `.cuh` / JIT kernels compile on first use. Apply #54413 (see above).
3. Launch the worker and the frontend as follows, one worker per GPU, each in a host-memory cgroup of 336,378 MiB. Ports are arbitrary; the model is mounted at `/model`.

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
  --hicache-size 289 \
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

The worker args are the production c176 recipe (InferenceX `qwen3.8next/sglang/vr200-fp4/agentx` `agg-top-variants`, override `c176-top-hostckpt-fp8host-mamba78`) with 2 changes: `--hicache-size` 352 → **289** (GB) and `--qsa-indexer-dtype fp8_e4m3` added. 289 is the largest host pool that kept ≥ 2 GiB predicted headroom under the 336,378 MiB cap; the measured headroom was 2.56 GiB.

The worker env is the recipe env with the V6c env below applied on top. The launcher also sets `DYN_REQUEST_PLANE=tcp`, `DYN_SKIP_SGLANG_LOG_FORMATTING=1`, `SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0`, `SGLANG_PYSPY_DUMP_BEFORE_CRASH=0`, the etcd endpoint and per-worker cache directories (`TRITON_CACHE_DIR`, `FLASHINFER_CACHE_DIR`, `SGLANG_CACHE_DIR`, ...). None of those are tuning.

### V6c env (68 vars by component, plus the 3 synthetic-acceptance vars above)

The measured run also set `SGLANG_QSA_PENDING_RING_GROUPS=2` for the interim ring fix; with #54413 it is not needed.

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
# K38v3
export SGLANG_QSA_K38_FB=1
export SGLANG_QSA_K38_FB_COMPACT=1
# K46
export SGLANG_K46_PLE_TAIL=1
export SGLANG_K46_EXPAND=1
export SGLANG_K46_MTP_FP8_TACTIC=128,7
export SGLANG_K46_QSA_ROPE_NOSYNC=1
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

- `CONC=256` per GPU (one server per GPU).
- Client: InferenceX `benchmarks/srt_agentic.sh` at `b72221178d403887e5b2cfe2a7a741a13c085ab1`, `SCENARIO_TYPE=agentic-coding`, `THINKING_MODE=thinking_on`, `DURATION=3600`, `AIPERF_TRACE_IDLE_GAP_CAP_SECONDS=300`, `AIPERF_WARMUP_REQUESTS_PER_LANE=10`, `AGENTIC_WARMUP_GRACE_PERIOD=1800`, `AIPERF_FAILED_REQUEST_THRESHOLD=0.10`, `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (session affinity through the KV router).

## Components

55 files on top of a89019e: the 54 V6b files (5 of them replaced) plus `qsa_indexer.py`. "Numerics" uses the campaign's classes: bitwise = Q1 (identical output); Q2 = same dtypes, different accumulation or merge order; Q4 = 8-bit indexer cache, which has a live InferenceX precedent for this checkpoint. "Origin" is the `YAMY1234/sglang` branch whose tree holds the same blob at the same path; `@ sha` marks a match on an earlier commit of that branch.

| Component | Added in | What it does | Files (under `python/sglang/`) | Env switches | Numerics | Origin |
|---|---|---|---|---|---|---|
| K3b | V6b kernels | QSA union prefill attention with row tiling | `srt/layers/attention/qsa/union_prefill.py`<br>`srt/layers/attention/qsa/union_prefill_rowtile.py` | `SGLANG_QSA_UNION_PREFILL_ROWTILE=1`<br>`SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2=64` | Q2 (merge order) | solis/k-qsa-prefill |
| K4 | V6b kernels | Hyper-connection prefill path (RSTD) | `srt/layers/hyperconnection.py` | `SGLANG_HC_RSTD_PREFILL_MIN_ROWS=1024` | Q2; sigmoid/SiLU approximations of the same class the engine already uses | solis/k-hc |
| K7 | V6b kernels | GDN prefill kernel for sm107 | `kernels/ops/mamba/gdn_prefill_sm107.py` | `SGLANG_GDN_PREFILL_SM107=1` | bitwise | solis/k-gdn-prefill |
| K9 | V6b kernels | GDN prefill context-parallel path and sparse checkpoints | `srt/layers/attention/linear/kernels/gdn_flashinfer.py`<br>`kernels/ops/mamba/gdn_cp_t_precompute.py`<br>`kernels/ops/mamba/gdn_cp_prefill_ckpt.py` | `SGLANG_GDN_CP_K9=1`<br>`SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT=1`<br>`SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS=1` | bitwise (CP split itself: Q2) | solis/k-gdn-cp |
| K10 | V6b kernels | FP8 indexer: prefill select, tensor-core scorer | `srt/layers/attention/qsa/prefill_scorer_tc.py`<br>`srt/layers/attention/qsa/prefill_select.py` (also carries K46; file listed under K46) | `SGLANG_QSA_PREFILL_STREAM_TOPK=1`<br>`SGLANG_QSA_K10_FP8_FAST=1`<br>`SGLANG_QSA_K10_FP8_CHAIN_CTAS=64`<br>`SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB=1024`<br>arg `--qsa-indexer-dtype fp8_e4m3` | Q4 FP8 indexer cache (precedented; the only lossy item) | solis/k-fp8-indexer |
| K19+PG+K38v3 | V6c K38v3 | Prefill floor select (K19) with the per-shape capacity gate (PG); K38v3: the N2 fallback runs on an SM-sized grid over compacted flagged rows | `srt/layers/attention/qsa/prefill_stream_topk.py` | `SGLANG_QSA_K19_FLOOR_SELECT=1`<br>`SGLANG_QSA_K19_MAX_CAPACITY=49152`<br>`SGLANG_QSA_K38_FB=1`<br>`SGLANG_QSA_K38_FB_COMPACT=1` | bitwise (0 rows differ from exact top-512; graph replay = eager) | solis/k-qsa-fbgrid @ a15879b9 |
| K21 | V6b kernels | Verify scoring, top-k and MQA indexer for speculative verify | `srt/layers/attention/qsa/verify_topk.py`<br>`srt/layers/attention/qsa/mqa.py`<br>`srt/layers/attention/qsa/verify_score_k21.py` | `SGLANG_QSA_K21_VSCORE=1`<br>`SGLANG_QSA_K21_VSCORE_EPI=1`<br>`SGLANG_QSA_K21_VSCORE_STAGES=6`<br>`SGLANG_QSA_K21_VSCORE_PERSIST=1`<br>`SGLANG_QSA_K21_TOPK_ZERO_STARTS=1`<br>`SGLANG_QSA_K6_VERIFY_TOPK_WIDE=onepass`<br>`SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS=256`<br>`SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS=1024` | bitwise (split table: Q2) | solis/k-qsa-verify2 |
| K21b | V6b kernels | Verify union work-split pool (K6 split table, K6c WS4, K21b rescale threshold 2^64) | `srt/layers/attention/qsa/pool_union_ws.py` | `SGLANG_QSA_K6_WS_SPLITS_BY_REQ=0:2,54:3,71:1,107:2,140:1`<br>`SGLANG_QSA_K6C_WS4=1`<br>`SGLANG_QSA_K6B_UNION_BM=1`<br>`SGLANG_QSA_K21B_WS_RESCALE_LOG2=64` | Q2 (merge order) | solis/k-qsa-verify3 @ f099fec |
| K31 | V6b kernels | Bounded QSA prefill pack (chunked by PACK_MAX_MB); builds on the K14 version of the backend | `srt/layers/attention/qwen_sparse_attn_backend.py` | `SGLANG_QSA_PREFILL_PACK_MAX_MB=2048` | bitwise | solis/qsa-pack-bounded |
| K14 | V6b kernels | MTP draft path: draft-extend prune, pool decode, select attention | `srt/models/qwen4_exp_mtp.py`<br>`srt/layers/attention/qsa/pool_decode.py`<br>`srt/models/qwen4_exp.py` (also carries K46; file listed under K46) | `SGLANG_K14_DRAFT_EXTEND_PRUNE=1`<br>`SGLANG_K14_MTP_POOL_DECODE=1`<br>`SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN=1` | Q2 (draft only; target verify unchanged) | solis/k-draft |
| K18f | V6b kernels | Fused hyper-connection first projection for prefill | `kernels/ops/gemm/hc_rstd.py` | `SGLANG_HC_FUSED_FIRST_MIN_ROWS=1024` | Q2 | solis/k-hc2 @ aadaec7 (hc_rstd package flattened to one file) |
| K20a | V6b kernels | GDN prefill conv / l2norm / gated RMSNorm fusions | `kernels/ops/mamba/causal_conv1d_triton.py`<br>`kernels/ops/mamba/gdn_prefill_conv_strip_v2.py`<br>`kernels/ops/attention/fla/l2norm.py`<br>`kernels/ops/attention/fla/layernorm_gated.py`<br>`kernels/ops/attention/fla/gdn_gated_rmsnorm.py` | `SGLANG_GDN_PREFILL_CONV_V2=l2`<br>`SGLANG_GDN_PREFILL_GNORM_CUDA=1`<br>`SGLANG_GDN_PREFILL_ALPHA_FUSED=1` | bitwise | solis/k-gdn-fuse |
| K37 | V6b kernels | Hyper-connection boundary fast exit (includes K13 KS_V4) | `kernels/ops/gemm/hc_boundary_ks.py` | `SGLANG_HC_BOUNDARY_KS_V4=10`<br>`SGLANG_HC_BOUNDARY_K37=3114` | bitwise | solis/k-hc-fastx |
| K5b | V6b kernels | Prefill MoE: CuTe DSL finalize fusion | `kernels/ops/moe/rubin_cutedsl_finalize_fusion.py`<br>`srt/layers/moe/moe_runner/flashinfer_trtllm.py` (also carries K46; file listed under K46) | `SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM=1` | Q2 (GEMM accumulation order) | solis/k-prefill-moe |
| K39 | V6b kernels | Die-local decode MoE bundle: fused routing kernel + runner, NVFP4 CuTe prefill MoE runner, modelopt hooks (includes K13 wide routing) | `kernels/ops/moe/q38_fused_routing.py`<br>`srt/layers/moe/moe_runner/nvfp4_cute_prefill_trtllm.py`<br>`srt/layers/quantization/modelopt_quant.py`<br>`srt/layers/moe/moe_runner/q38_fused_routing.py`<br>`srt/layers/moe/moe_runner/k39_die_local.py`<br>`kernels/jit/csrc/moe/q38_fused_routing_k39.cuh` | `SGLANG_K39_MOE_DIE_LOCAL=1`<br>`SGLANG_Q38_ROUTING_WIDE_MIN_ROWS=257` | bitwise | solis/k39-decode-bundle |
| K24 | V6b kernels | NVFP4 MoE tactic pins and pin loader | `srt/layers/moe/tactic_pins/qwen38next_nvfp4_vr200_moe.json.py`<br>`srt/layers/moe/flashinfer_tactic_pins.py` | (pin table via recipe env `SGLANG_FLASHINFER_TACTIC_PIN_FILE`) | bitwise | solis/k-decode-bigb |
| KC | V6b scheduling | Shortest-prefill-first scheduling fix (port of sgl-project/sglang#46022) with the SPF aging knobs off | `srt/managers/schedule_policy.py` | `SGLANG_PERFPF_SPF_AGE_ROUNDS=0`<br>`SGLANG_PERFPF_SPF_AGE_CAP=0`<br>`SGLANG_PERFPF_SPF_CHUNK_MIN_PCT=0`<br>`SGLANG_PERFPF_SPF_MATCH_EVERY=0` | scheduling only | none (port of sgl-project/sglang#46022 onto a89019e) |
| S4a | V6b scheduling | Device-ordered HiCache write-back / load-back and sync-free GDN prefill metadata (env only, code in a89019e) | (none; env only) | `SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED=1`<br>`SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED=1`<br>`SGLANG_GDN_PREFILL_SYNC_FREE_METADATA=1` | bitwise | a89019e (env only) |
| S8 | V6b scheduling | Page-aligned prefill chunk cut; fused Mamba snapshot D2H | `srt/mem_cache/prefill_budget.py`<br>`srt/mem_cache/unified_cache/components/mamba.py` | `SGLANG_S8_CHUNK_PAGE_ALIGN=1`<br>`SGLANG_S8_MAMBA_SNAPSHOT_D2H=1`<br>`SGLANG_S8_MAMBA_SNAPSHOT_FUSED=1` | bitwise | solis/s8-fixes |
| S11 | V6b scheduling | HiCache write-back on the index stream with tree value epochs; prebuilt aarch64 Rust TreeCore extension | `srt/managers/cache_controller.py`<br>`srt/mem_cache/unified_radix_cache.py`<br>`srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so` | `SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE=1`<br>`SGLANG_S11_WRITE_BACK_INDEX_STREAM=1`<br>`SGLANG_RUST_TREE_CORE_EXTENSION=/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so`<br>`SGLANG_RUST_TREE_CORE_EXTENSION_SHA256=f838581f6fe0a664bd1364ea235569f7a42c732b28fa0ca62570daff1c6a8d50` | bitwise | solis/s11-writeback-overlap |
| S12 | V6b scheduling | Subagent sessions: short first prompts and sessions idle for 30 s are marked host-evict-first | `srt/mem_cache/cache_residency.py` | `SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX=32768`<br>`SGLANG_S12_SUBAGENT_IDLE_MARK_S=30` | cache residency only | solis/f2idle30 |
| C4 | V6b capacity | Lossless host KV / indexer compression for HiCache (runtime-built tables) | `kernels/jit/csrc/kvcacheio/hicache_compress_encode.cuh`<br>`kernels/jit/csrc/kvcacheio/hicache_compress_load.cuh`<br>`kernels/ops/kvcache/hicache_compress_encode.py`<br>`kernels/ops/kvcache/hicache_compress_load.py`<br>`srt/mem_cache/hicache_compress.py`<br>`srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`<br>`srt/mem_cache/pool_host/compressed.py` | `SGLANG_HICACHE_COMPRESS=kv,idx`<br>`SGLANG_HICACHE_COMPRESS_TABLES=runtime`<br>`SGLANG_HICACHE_COMPRESS_DEC_CTAS=64` | bitwise (lossless) | solis/hicache-compress |
| C6 | V6b capacity | Host-pool reserve margin and host-memory log; host Mamba pool 50 GB | `srt/mem_cache/pool_host/base.py` | `SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB=5`<br>`SGLANG_HICACHE_HOST_MEMORY_LOG_S=60`<br>`SGLANG_HICACHE_MAMBA_SIZE_GB=50`<br>arg `--hicache-size 289` | capacity only | solis/ple-compress |
| C6b | V6b capacity | Lossless PLE pair compression of the pinned PLE table | `kernels/jit/csrc/elementwise/qwen4_ple_codec.cuh`<br>`kernels/ops/embeddings/qwen4_ple_codec.py`<br>`srt/models/qwen4_exp_ple_codec.py`<br>`srt/models/qwen4_exp.py` (also carries K46; file listed under K46) | `SGLANG_PLE_COMPRESS=1`<br>`SGLANG_PLE_COMPRESS_WARPS=8` | bitwise (lossless) | solis/ple-compress |
| K46 | V6c K46 | Five bitwise prefill items: fused PLE tail (model file), QSA block-index expand kernel (prefill select), cuBLASLt pins for router / shared down at M=16384 (BF16 pin table), MTP FP8 MoE tactic (128, 7) (MoE runner), skip of the per-layer RoPE-cache length sync in target prefill (indexer) | `srt/layers/moe/tactic_pins/qwen38next_bf16_vr200_gemm_pins.json.py` (K29r pin table + 2 K46 pins)<br>`srt/layers/attention/qsa/prefill_select.py` (K10 file + K46 expand)<br>`srt/models/qwen4_exp.py` (K14 + C6b hooks + K46 PLE tail)<br>`srt/layers/moe/moe_runner/flashinfer_trtllm.py` (K5b runner + K46 MTP tactic hook)<br>`srt/layers/attention/qsa/qsa_indexer.py` (a89019e + K46 RoPE sync skip) | `SGLANG_K46_PLE_TAIL=1`<br>`SGLANG_K46_EXPAND=1`<br>`SGLANG_K46_MTP_FP8_TACTIC=128,7`<br>`SGLANG_K46_QSA_ROPE_NOSYNC=1`<br>(pins: no env; via `SGLANG_BF16_GEMM_PIN_FILE`) | bitwise | none (single-file overrides on the V6b files; qsa_indexer.py on a89019e) |

## Optional: shared PLE table (not included)

A further +2.4–2.8% tok/s/GPU was measured at CONC 256 when the servers on a node share one compressed PLE table in `/dev/shm` instead of each pinning its own copy (one creator server plus attachers; the freed host memory goes to HiCache). It needs multi-server orchestration on each node (creation order, table lifetime and cleanup), so it is not part of this branch or recipe.

## Boot check (2026-12-01)

A server was started from this branch's 55 files, bind-mounted read-only over the a89019e image, without the interim ring fix. It used the args and env above with `--hicache-size 100` (smaller for a shared node) and without the synthetic-acceptance vars, so the probes below were verified for real.

- It came up in about 12 minutes.
- Weight-load memory equals the measured run's: target 73.81 GB (203.90 GB available after load), MTP 4.89 GB.
- Feature lines in the server log:
  - K38v3: `SGLANG_QSA_K38_FB` and `_COMPACT` read as on by the module; K19 floor select on at the first prefill.
  - K46: `K46 PLE tail fused`, `K46 QSA prefill RoPE-cache sync skipped`, `BF16 GEMM pin engaged: M=16384` for router (N=512) and shared down (N=2560), `K46 MTP FP8 MoE tactic (128, 7) at 16384 tokens`; the expand flag reads as on.
  - K37: `HC boundary KS on (K37 variant 3114, KS_V4 10)`.
  - K39: die-local MoE, experts 0-255 on LD 0 and 256-511 on LD 1.
  - C6b: PLE table 47.68 GiB to 40.57 GiB.
  - S11: Rust TreeCore loaded with sha256 `f838581f`. C4: compressed HiCache host pool (×1.182).
- It answered an arithmetic prompt (17 × 23 = 391) and a 26,491-token passkey prompt (48213) correctly.
- The only Tracebacks are 3 at startup from the image's optional `msa` plugin (`No module named 'sglang.srt.monokernels'`); the measured runs show the same 3.

This was a boot and smoke check, not a throughput run.

## Verify

```bash
sha256sum -c SOLIS_V6C.sha256   # 55 files, all must print OK
```
