# SOLIS V6c on qwen38-fn-rubin: Qwen3.8-Flash-Next NVFP4 on VR200, AgentX max throughput

V6c is the best compliant AgentX max-throughput configuration found by the SOLIS campaign as of 2026-12-01.
It serves `nvidia/Qwen3.8-Flash-Next-NVFP4` (revision fc694b54) with one TP1 SGLang worker per VR200 GPU behind a Dynamo frontend, at CONC 256 per GPU.

This branch is SGLang `qwen38-fn-rubin` @ `d06eec06589a5ee1004d5f291dc5dfe0d408149a` (sgl-project/sglang; 28 commits past `a89019e3c6118be44d820516aaeab3056433e7ea`, the commit the `sglang-qwen38-fn-rubin-a89019e` image is built from) plus the 55 V6c files of branch `solis/v6c` (`71d0b9ad`). 50 of them are byte-identical to the files bind-mounted in the measured run. 5 are 3-way merges with upstream changes to the same files (see [Merge onto qwen38-fn-rubin](#merge-onto-qwen38-fn-rubin)). 2 differ only in a comment or a provenance string (see the same section). `SOLIS_V6C_RUBIN.sha256` lists all 78 python files that differ from a89019e, which are what an a89019e image needs to see to run this branch.

V6c = V6b (branch `solis/v6b`, which already holds K37 and K39) + **K38v3** + **K46** + `--hicache-size 289`. Relative to `solis/v6b`, 5 files changed and 1 file was added (`qsa_indexer.py`). Labels such as K21 or S11 are the campaign's work-item IDs; they appear in the env var names and in the component table below.

## Measured results (2026-12-01)

**These numbers were measured on the a89019e base (branch `solis/v6c`: a89019e plus the 55 files). This merged branch has not been re-measured.** It has only been boot-checked (see [Boot check](#boot-check-2026-12-01)). On VR200, the 28 upstream commits are either off by default or inactive under the V6c env (see [Upstream commits](#upstream-commits-a89019ed06eec06-and-their-interaction-with-v6c)). They are expected not to move the number, but that has not been measured.

- Benchmark: AgentX (InferenceX agentic-coding traces, aiperf client), `DURATION=3600`, CONC 256, one single-GPU server per point, VR200.
- **Synthetic acceptance at the golden AL 2.32** (InferenceX Check 11), set as in [Synthetic acceptance](#synthetic-acceptance). The measured mean AL was 2.32 in every run.
- Host memory: each worker step was capped at **336,378 MiB**, the per-GPU share of node memory under InferenceX #4754 (node available memory × GPUs in the step / GPUs per node). The cap covers the HiCache host KV pool (289 GB), the host Mamba pool (50 GB), the pinned PLE table (47.7 GiB, 40.6 GiB after C6b compression) and the process itself. "Headroom" below is the cap minus the worker's peak anon + shmem memory.

| Config | CONC | tok/s/GPU | P90 interactivity (tok/s/user) | TTFT p90 (s) | E2E-norm p90 | mean decode batch | requests completed / sent | errors | headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V6c** (`solis/v6c` = a89019e + the 55 files, hicache 289; not this merged branch) | 256 | **840,814** | 103.8 | 0.873 | 71.6 | 67.7 | 30,428 / 33,232 | 0 | 2.56 GiB |
| V6b + K37 + K39 (`solis/v6b`, hicache 285), run 1 | 256 | 828,052 | 100.8 | 0.993 | 68.2 | 68.6 | 29,974 / 32,778 | 0 | 6.23 GiB |
| V6b + K37 + K39, run 2 (same window, same arm) | 256 | 831,289 | 102.3 | 0.958 | 69.3 | 68.7 | 30,040 / 32,844 | 0 | 6.34 GiB |

Caveats:
- The V6c point is a single run. The two V6b + K37 + K39 runs came from an earlier 1-hour window on another node. The VR200 cards ran power-capped and their mean SM clocks differ by card, which moves a single run by up to ~1%. Corrected to a common clock, V6c is about 845k and the two V6b + K37 + K39 runs about 827k each.
- **Synthetic acceptance runs ~2.8–3% slower than real acceptance at the same mean AL.** Under synthetic acceptance the accepted text is near-greedy draft output, which routes ~17% more experts per verify step (MoE +0.4 ms per verify round at decode batch 64). The real-acceptance V6b point at CONC 256 was 856,025 tok/s/GPU; the synthetic numbers above are the ones to quote.
- "Requests completed / sent" counts requests still queued or running at the cutoff as not completed. No request failed.
- Other GPUs on the same node ran other configurations in the same window.
- These are not an official InferenceX submission.

## Merge onto qwen38-fn-rubin

Base: sgl-project/sglang `qwen38-fn-rubin` @ `d06eec06` (fetched read-only on 2026-12-01). a89019e is an ancestor of it, and the branch is 28 commits ahead (35 files). The V6c commits on top:

| Commit | Files | Content |
|---|---:|---|
| kernels | 33 | QSA, GDN prefill, hyper-connection and MoE kernel paths (K3b, K7, K9, K10, K14 draft model, K18f, K19+PG+K38v3, K20a, K21, K21b, K31, K37, K39, K5b, K46 except the model file and pins) |
| scheduling | 6 | KC, S8, S11 (Python side), S12 |
| capacity | 12 | C4, C6, C6b; `qwen4_exp.py` (K14 + C6b hooks + K46 PLE tail) |
| config | 3 | BF16 GEMM pins (K29r + K46), NVFP4 MoE tactic pins and loader (K24) |
| TreeCore binary | 1 | the prebuilt aarch64 Rust TreeCore `.so` (S11) |
| recipe | 2 | this file and `SOLIS_V6C_RUBIN.sha256` |

The 50 files that upstream did not touch are V6c's version, byte for byte. The exceptions are two edits made to keep internal names out of a shared branch, both checked to change no behavior:
- `srt/mem_cache/cache_residency.py`: two comment prefixes (`SOLIS S6 (F2):`, `SOLIS S12 (F2idle):`) dropped. The AST is identical to V6c's.
- `srt/layers/moe/tactic_pins/qwen38next_bf16_vr200_gemm_pins.json.py`: the campaign name dropped from the `_provenance` string. Every other JSON field is identical, and the loader does not read `_provenance`.

### The five overlapping files

Each file is a `git merge-file` of base a89019e, ours = V6c (`solis/v6c` @ `71d0b9ad`) and theirs = d06eec06. In every file the result is exactly upstream plus V6c's delta: the merged file differs from d06eec06 by V6c's line counts and from V6c by upstream's. On VR200 (SM107) no V6c optimization is turned off, and no upstream default changes.

| File | Upstream change (commit) | V6c change | Merge |
|---|---|---|---|
| `srt/layers/attention/linear/kernels/gdn_flashinfer.py` | GB300 CP-split fit: `_CP_SPLIT_DEVICE_FITS` per compute capability (SM103 entry, incl. a "sparse" checkpoint fit), `_cp_split_fit()`, and one-sequence CP plans on devices that have their own fit (3927cbbb) | K7 (`SGLANG_GDN_PREFILL_SM107`) and K9 (`SGLANG_GDN_CP_K9`) installs in `_install_gdn_prefill_tmem_dealloc_fix` | Clean. The two sides touch different functions. On VR200 no device fit exists, so the planner uses the old fit and one-sequence prefills stay stock, as on a89019e. |
| `srt/layers/attention/qsa/mqa.py` | `_grouped4_verify_applies` also on SM103 (5195aad9) | K21 verify scoring / MQA | Clean. VR200 behaves as before. |
| `srt/layers/attention/qsa/prefill_select.py` | onepass prefill top-k: CTAs per SM and loads in flight become JIT knobs (`SGLANG_QSA_TOPK_ONEPASS_CTAS_PER_SM`=2, `SGLANG_QSA_TOPK_ONEPASS_UNROLL`=4). Non-default values add JIT flags and change `_topk_slots` (bbbe528d) | K10 FP8 select / scorer, K46 block-index expand | Clean. At the defaults the onepass build (no extra JIT key) and the row alignment equal a89019e's. V6c serves `SGLANG_QSA_PREFILL_FAST_SELECT_TOPK=onepass`, and the boot check read ctas=2, unroll=4. |
| `srt/layers/attention/qwen_sparse_attn_backend.py` | SM103: union prefill dispatches to `union_prefill_sm103` through a new `_qsa_union_prefill_for` at its two call sites, and the FP8 pool verify WS uses `pool_union_ws_sm103` (5195aad9) | K31 bounded prefill pack (`_k31_request_groups`, `_k31_triton_ck`) on the K14 backend | One textual conflict: both sides added module-level helpers after `_DRAFT_EXTEND_UNION_LOGGED`. Kept both (V6c's two K31 helpers, then `_qsa_union_prefill_for`). The other upstream hunks applied cleanly. On VR200, `_qsa_union_prefill_for` returns `union_prefill` (V6c's K3b row tiling) and verify keeps `pool_union_ws` (K21b). On GB300, upstream's SM103 modules run instead, so K3b and K21b (tuned for SM107) do not apply there. |
| `srt/layers/hyperconnection.py` | prefill mix up projection + sigmoid gated mean in one tcgen05 kernel: `SGLANG_HC_UP_GATE_TC_MIN_ROWS` (default 0 = off), class attribute `_up_gate_tc_ok`, a compiled `_down_compute` and a new branch in `mix()` (eaf77b7d) | K4 prefill rstd boundary (`SGLANG_HC_RSTD_PREFILL_MIN_ROWS`, `_rstd_ok`, `_rstd_admits`, `_combine_mix_rstd`) | One textual conflict: both sides added class attributes after `_ks_boundary_max_rows`. Kept both. No semantic conflict: the rstd boundary hands the next layer a pre-mixed input, which `mix()` returns before reaching the up/gate branch, and the up/gate kernel is off. **Untested:** turning `SGLANG_HC_UP_GATE_TC_MIN_ROWS` on together with V6c's rstd boundary. It would then apply only to mixes the boundary does not pre-mix (the first layer, and rows below 1024). |

Cross-file check: an AST pass over the merged tree resolves every `from X import name` and `module.attr` between the 55 V6c files and the 35 upstream-changed files, with 0 missing. The boot check imported all 69 changed modules.

### Upstream commits (a89019e..d06eec06) and their interaction with V6c

V6c's config enables `--enable-gdn-replayssm-ucache` with `--enable-hierarchical-cache`, `--mamba-radix-cache-strategy extra_buffer_lazy`, `SGLANG_ENABLE_GDN_UCACHE_REQUEST_RINGS=1` and `SGLANG_ENABLE_GDN_UCACHE_FP16_KEY_RING=1`. Most of the u-cache series checks these.

| Commit | Area | Interaction with V6c on VR200 | Risk |
|---|---|---|---|
| bb7d3cd0, e7205dd1, 6e149cb6, d0b99c24, 9d1408ba, ac042d61, 3a99bb42 | GDN u-cache: flag, deferred-fold verify, guards, fewer launches, FlashInfer version error | The u-cache branch was merged with a89019e in 970fa089. Its net diff against a89019e is small: guard wording, SM103 admitted, a refactored verify commit. V6c's decode path runs through this code. | low (boot OK) |
| 46113fbf, 0ee5e2fb | GDN u-cache: prompt-prefix radix caching, decode-time radix snapshots (`GdnUcacheTrackMaterializer`) | `gdn_ucache_track_snapshots()` is False because of REQUEST_RINGS / FP16_KEY_RING. Hence no track materializer, and `prepare_mamba_track_for_verify`, `spec_prepare_for_decode` and the batch result processor take the old paths. | low; **medium if REQUEST_RINGS or FP16_KEY_RING is dropped** (decode-time snapshots start, and the k ring becomes bf16) |
| d3b83395, f62d1134 | pin `GDN_UCACHE_STATE_DTYPE=fp16` when decode inserts load FlashInfer's prefix materializer | Skipped for the same reason (`gdn_ucache_track_rings_supported()` is False). | low |
| a62e0b9d | u-cache graph buffers sized for eager batches too (`max_eager_batch_size = req_to_token_pool.size`) | Correctness fix for verify batches above the CUDA-graph max. The shared verify buffers grow slightly. V6c runs at most 128 = the graph max. | low |
| b2c15e41 | u-cache verify commit moved into a helper | Same launches when no track indices are given. | low |
| 1ba080c6 | **refuse HiCache / LMCache under `--enable-gdn-replayssm-ucache`** | **Not in the d06eec06 tree**: the a89019e merge (970fa089) dropped it, and `attention_hook.py` at d06eec06 has no such guard. Had it survived, it would refuse V6c's args (HiCache + u-cache). Watch for it if the u-cache branch is merged again. | none now; high if reintroduced |
| b77c6855 | u-cache: every `--speculative-adaptive` tier ≤ 8 draft tokens; allow SM103 | V6c uses 4 draft tokens, not adaptive. | low |
| 5195aad9 | QSA: SM107 verify / prefill kernels on SM103 (new `pool_union_ws_sm103.py`, `union_prefill_sm103.py`; capability dispatch in the backend, `mqa.py`, `draft_extend_union.py`) | Merged (see above). VR200 dispatch unchanged. | low |
| 2fee3c39, 5d002616 | QSA SM103: separate FP8 K/V rings in the verify WS, cp.async union prefill | SM103-only files. | none on VR200 |
| 77e22d46, 19e0a722 | GDN u-cache: vendored flush build and FUSED_CONV on SM103 | Capability lists widened. V6c sets `SGLANG_ENABLE_GDN_UCACHE_FUSED_CONV=0`. | none on VR200 |
| 9a01ff92 | GB300 small-M BF16 GEMM routes and pins, HC mix wide tactics; `bf16_gemm_pins.py` takes bare file names | V6c gives an absolute pin path and does not enable `SGLANG_ENABLE_SM107_BF16_SMALLM_ROUTES`. One SM107 change: with `..._NONBITWISE_LOWM_ROUTES` on, low-M non-bitwise routes now replace bitwise keys (before, bitwise keys were kept). | low (off in V6c) |
| 670d4f4a | MoE finalize + gate column-chunk token cap as an env (default 64 = the old constant) | No change. | none |
| 3927cbbb | GDN CP split: GB300 fit, one-sequence CP plans | Merged (see above). VR200 uses the old fit. | low |
| eaf77b7d | HC up projection + gated mean in one tcgen05 kernel | Merged (see above). Off by default. | low (untested with K4 if turned on) |
| 370c7041 | HC GB300 mix down split_k 2 | SM103 table only, env off. | none on VR200 |
| bbbe528d | QSA onepass prefill top-k knobs | Merged (see above). Defaults equal the old build. | low |
| d06eec06 | CI: publish the GB300 image as an overlay layer on `qwen38-fn-rubin-a89019e` | No runtime effect. The overlay stages every file that differs from a89019e, so V6c's files, including the TreeCore `.so`, would enter the published GB300 image. Everything V6c adds is env-gated off except the `.so`, which replaces the bundled TreeCore that loads by default. | **flag for the shared branch** (`.so` commit) |
| 970fa089 | merge of qwen38-fn-rubin (a89019e) into the u-cache branch | See 1ba080c6. | — |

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

- **QSA pending-ring fix.** The measured runs carried an internal interim fix for the size of the QSA pending-key ring under speculative verification (3 override files: `srt/layers/attention/qsa/metadata.py`, `srt/layers/attention/qsa/graph_metadata.py`, `srt/mem_cache/qsa_kv_pool.py`, plus `SGLANG_QSA_PENDING_RING_GROUPS=2`). The public fix for the same issue is **sgl-project/sglang#54413**, which sizes the ring from the speculative config instead of an env var. **Apply #54413 before serving this branch with speculative decoding.** It is not committed here because it does not apply cleanly. This was checked on a89019e + V6c, and again on this branch (qwen38-fn-rubin @ d06eec06 + V6c), both against the PR head `ce7751b5` (OPEN). The result on this branch is the same as on a89019e:
  - The five core files apply cleanly with `git apply --3way`: `qsa/metadata.py`, `qsa/graph_metadata.py`, `mem_cache/qsa_kv_pool.py`, `qsa/qsa_indexer.py` (on top of the K46 version), `speculative/multi_layer_eagle_worker_v2.py`. None of the 28 upstream commits touches these five files.
  - Three hunks conflict, all small: `qwen_sparse_attn_backend.py` hunk 1 (the `rope_positions` comment line of `QSAPoolView`; the other hunks apply), `speculative/draft_utils.py` hunk 1 (import formatting; `max_speculative_num_draft_tokens` already exists in a89019e's `runtime_context.py`), and `disaggregation/mori/conn.py` (disaggregated serving only, unused by this aggregated recipe).
  - Tests: `test_qsa.py` conflicts, and `test_qsa_npu.py` exists neither at a89019e nor at d06eec06. `test_qsa_fused_kv_prepare.py`, `test_qsa_indexer.py` and `test_disaggregation_wire.py` apply cleanly.
  - The #54413 form was not run under this recipe's AgentX benchmark; the measured numbers above come from the interim fix.
- **Benchmark harness mounts** (runner, client, caches, logs). They do not change the server.
- **AOT assets** mounted over `/opt/q38-runtime/aot`: cubins and manifests are byte-identical to the ones already in the a89019e image.
- No V6c override targets a file outside the SGLang tree, so there is no `solis_overrides/` directory.

The Rust TreeCore extension `python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so` (S11) is a prebuilt aarch64 binary in its own commit, force-added because `*.so` is gitignored. It is built from `rust/sglang-radix-tree` on `solis/s11-writeback-overlap`, and `SGLANG_RUST_TREE_CORE_EXTENSION_SHA256` pins it. Its Rust sources are not in this branch. It sits at the path of the bundled build, which is loaded by default. If an image build recompiles the extension from the branch's Rust sources, keep this file: the S11 code needs its value-epoch bindings. **For the shared branch:** `docker/q38fn-gb300-overlay-layer.sh` (upstream d06eec06) stages every file that differs from a89019e. With this commit on the branch, the published GB300 image would therefore replace the image's TreeCore build with this binary for every user.

## How to run

1. Start from the image built at a89019e (`docker/Dockerfile.cu134`, published as `sglang-qwen38-fn-rubin-a89019e`). The 28 upstream commits change only Python and JIT sources, so no rebuild is needed.
2. Make the image see this branch's files at `/sgl-workspace/sglang/...`: the 78 python files of `SOLIS_V6C_RUBIN.sha256` (55 V6c + 28 upstream, 5 shared). The boot check bind-mounted each one read-only over its path. Another option is the upstream overlay layer, `docker/q38fn-gb300-overlay-layer.sh <repo> <this branch head> layer.tar.gz`, which stages the same files plus the non-python ones. The `.cuh` / JIT kernels compile on first use. Apply #54413 (see above).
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

55 files on top of qwen38-fn-rubin @ d06eec06: the 54 V6b files (5 of them replaced) plus `qsa_indexer.py`. Files marked † are 3-way merges with upstream (see [Merge onto qwen38-fn-rubin](#merge-onto-qwen38-fn-rubin)). "Numerics" uses the campaign's classes: bitwise = Q1 (identical output); Q2 = same dtypes, different accumulation or merge order; Q4 = 8-bit indexer cache, which has a live InferenceX precedent for this checkpoint. "Origin" is the `YAMY1234/sglang` branch whose tree holds the same blob at the same path; `@ sha` marks a match on an earlier commit of that branch.

| Component | Added in | What it does | Files (under `python/sglang/`) | Env switches | Numerics | Origin |
|---|---|---|---|---|---|---|
| K3b | V6b kernels | QSA union prefill attention with row tiling | `srt/layers/attention/qsa/union_prefill.py`<br>`srt/layers/attention/qsa/union_prefill_rowtile.py` | `SGLANG_QSA_UNION_PREFILL_ROWTILE=1`<br>`SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2=64` | Q2 (merge order) | solis/k-qsa-prefill |
| K4 | V6b kernels | Hyper-connection prefill path (RSTD) | `srt/layers/hyperconnection.py` † | `SGLANG_HC_RSTD_PREFILL_MIN_ROWS=1024` | Q2; sigmoid/SiLU approximations of the same class the engine already uses | solis/k-hc |
| K7 | V6b kernels | GDN prefill kernel for sm107 | `kernels/ops/mamba/gdn_prefill_sm107.py` | `SGLANG_GDN_PREFILL_SM107=1` | bitwise | solis/k-gdn-prefill |
| K9 | V6b kernels | GDN prefill context-parallel path and sparse checkpoints | `srt/layers/attention/linear/kernels/gdn_flashinfer.py` †<br>`kernels/ops/mamba/gdn_cp_t_precompute.py`<br>`kernels/ops/mamba/gdn_cp_prefill_ckpt.py` | `SGLANG_GDN_CP_K9=1`<br>`SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT=1`<br>`SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS=1` | bitwise (CP split itself: Q2) | solis/k-gdn-cp |
| K10 | V6b kernels | FP8 indexer: prefill select, tensor-core scorer | `srt/layers/attention/qsa/prefill_scorer_tc.py`<br>`srt/layers/attention/qsa/prefill_select.py` † (also carries K46; file listed under K46) | `SGLANG_QSA_PREFILL_STREAM_TOPK=1`<br>`SGLANG_QSA_K10_FP8_FAST=1`<br>`SGLANG_QSA_K10_FP8_CHAIN_CTAS=64`<br>`SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB=1024`<br>arg `--qsa-indexer-dtype fp8_e4m3` | Q4 FP8 indexer cache (precedented; the only lossy item) | solis/k-fp8-indexer |
| K19+PG+K38v3 | V6c K38v3 | Prefill floor select (K19) with the per-shape capacity gate (PG); K38v3: the N2 fallback runs on an SM-sized grid over compacted flagged rows | `srt/layers/attention/qsa/prefill_stream_topk.py` | `SGLANG_QSA_K19_FLOOR_SELECT=1`<br>`SGLANG_QSA_K19_MAX_CAPACITY=49152`<br>`SGLANG_QSA_K38_FB=1`<br>`SGLANG_QSA_K38_FB_COMPACT=1` | bitwise (0 rows differ from exact top-512; graph replay = eager) | solis/k-qsa-fbgrid @ a15879b9 |
| K21 | V6b kernels | Verify scoring, top-k and MQA indexer for speculative verify | `srt/layers/attention/qsa/verify_topk.py`<br>`srt/layers/attention/qsa/mqa.py` †<br>`srt/layers/attention/qsa/verify_score_k21.py` | `SGLANG_QSA_K21_VSCORE=1`<br>`SGLANG_QSA_K21_VSCORE_EPI=1`<br>`SGLANG_QSA_K21_VSCORE_STAGES=6`<br>`SGLANG_QSA_K21_VSCORE_PERSIST=1`<br>`SGLANG_QSA_K21_TOPK_ZERO_STARTS=1`<br>`SGLANG_QSA_K6_VERIFY_TOPK_WIDE=onepass`<br>`SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS=256`<br>`SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS=1024` | bitwise (split table: Q2) | solis/k-qsa-verify2 |
| K21b | V6b kernels | Verify union work-split pool (K6 split table, K6c WS4, K21b rescale threshold 2^64) | `srt/layers/attention/qsa/pool_union_ws.py` | `SGLANG_QSA_K6_WS_SPLITS_BY_REQ=0:2,54:3,71:1,107:2,140:1`<br>`SGLANG_QSA_K6C_WS4=1`<br>`SGLANG_QSA_K6B_UNION_BM=1`<br>`SGLANG_QSA_K21B_WS_RESCALE_LOG2=64` | Q2 (merge order) | solis/k-qsa-verify3 @ f099fec |
| K31 | V6b kernels | Bounded QSA prefill pack (chunked by PACK_MAX_MB); builds on the K14 version of the backend | `srt/layers/attention/qwen_sparse_attn_backend.py` † | `SGLANG_QSA_PREFILL_PACK_MAX_MB=2048` | bitwise | solis/qsa-pack-bounded |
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
| K46 | V6c K46 | Five bitwise prefill items: fused PLE tail (model file), QSA block-index expand kernel (prefill select), cuBLASLt pins for router / shared down at M=16384 (BF16 pin table), MTP FP8 MoE tactic (128, 7) (MoE runner), skip of the per-layer RoPE-cache length sync in target prefill (indexer) | `srt/layers/moe/tactic_pins/qwen38next_bf16_vr200_gemm_pins.json.py` (K29r pin table + 2 K46 pins)<br>`srt/layers/attention/qsa/prefill_select.py` † (K10 file + K46 expand)<br>`srt/models/qwen4_exp.py` (K14 + C6b hooks + K46 PLE tail)<br>`srt/layers/moe/moe_runner/flashinfer_trtllm.py` (K5b runner + K46 MTP tactic hook)<br>`srt/layers/attention/qsa/qsa_indexer.py` (a89019e + K46 RoPE sync skip) | `SGLANG_K46_PLE_TAIL=1`<br>`SGLANG_K46_EXPAND=1`<br>`SGLANG_K46_MTP_FP8_TACTIC=128,7`<br>`SGLANG_K46_QSA_ROPE_NOSYNC=1`<br>(pins: no env; via `SGLANG_BF16_GEMM_PIN_FILE`) | bitwise | none (single-file overrides on the V6b files; qsa_indexer.py on a89019e) |

## Optional: shared PLE table (not included)

A further +2.4–2.8% tok/s/GPU was measured at CONC 256 when the servers on a node share one compressed PLE table in `/dev/shm` instead of each pinning its own copy (one creator server plus attachers; the freed host memory goes to HiCache). It needs multi-server orchestration on each node (creation order, table lifetime and cleanup), so it is not part of this branch or recipe.

## Boot check (2026-12-01)

A server was started on one VR200 GPU from the `sglang-qwen38-fn-rubin-a89019e` image with this branch's 78 python files bind-mounted read-only over their paths. That is every python file that differs from a89019e: 55 V6c, 28 upstream, 5 shared. The mounts did not include the interim ring fix or #54413. The server used the args and env above, with `--hicache-size 100` (smaller for a shared node) and without the synthetic-acceptance vars, so the probes below were verified for real.

- **Mounted files:** `sha256sum -c SOLIS_V6C_RUBIN.sha256` inside the container printed OK for 78/78.
- **Import smoke:** before the server started, all 69 changed python modules imported with 0 failures. The other 9 files are `.cuh`, the `.so` and the 3 pin tables.
- **Startup:** 22:23:15Z start, 22:37:56Z ready, about 15 minutes. The target weights took 258 s to load from shared storage.
- **Weight-load memory:** equal to the measured run and to the a89019e boot: target 73.81 GB (203.90 GB available after load), MTP 4.89 GB.
- **Optimization log lines, all present:**
  - K38v3 / K46 flags read as on by the module: `fb=True compact=True` and the expand flag. The upstream onepass knobs read `ctas=2 unroll=4`, the defaults.
  - K46: `K46 PLE tail fused: first call live=16384`, `K46 QSA prefill RoPE-cache sync skipped`, `BF16 GEMM pin engaged: M=16384` for N=512 and N=2560, and `K46 MTP FP8 MoE tactic (128, 7) at 16384 tokens`.
  - K37: `HC boundary KS on (K37 variant 3114, KS_V4 10)`.
  - K4: `HC prefill rstd boundary on: rows >= 1024`. K18f: `HC fused first projection on (K18): rows >= 1024`.
  - K39: `K39 die-local MoE`, experts 0-255 on LD 0 and 256-511 on LD 1.
  - K19: `QSA prefill K19 floor select: on`. K3b: `QSA union prefill: row-tile pass on`. K14: `QSA K14 MTP pool decode: fused path engaged`, plus the draft-extend prune and selected-row attention lines.
  - K7: `SGLANG_GDN_PREFILL_SM107`. K9: `SGLANG_GDN_CP_K9 on`. K5b: `SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM engaged`.
  - GDN u-cache: rings by request row, with `k_ring=torch.float16`. This means upstream's decode-time track snapshots stay off.
  - C6b: PLE table 47.68 GiB to 40.57 GiB.
  - S11: Rust TreeCore loaded with sha256 `f838581f` and tree value epochs bound. C4: compressed HiCache host pool (×1.182).
- **Log comparison with the a89019e boot of `solis/v6c`:** each log had its timestamps stripped and its digits replaced, giving 240 distinct line shapes on both sides. The only differences are 2 nondeterministic `leaked function` names in a shutdown report.
- **Probes:** an arithmetic prompt (17 × 23 = 391, 0.32 s) and a 26,491-token passkey prompt (48213, 0.67 s) were both answered correctly.
- **Tracebacks:** the only ones are 3 at startup from the image's optional `msa` plugin (`No module named 'sglang.srt.monokernels'`), the same 3 as in the a89019e boots and the measured runs.

This was a boot and smoke check, not a throughput run.

## Verify

```bash
sha256sum -c SOLIS_V6C_RUBIN.sha256   # 78 python files that differ from a89019e, all must print OK
```
