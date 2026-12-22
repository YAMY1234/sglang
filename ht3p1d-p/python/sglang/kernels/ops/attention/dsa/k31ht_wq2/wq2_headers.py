# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""K31HT_DSA_LOGITS CUDA sources as text, so the package is Python only.

HEADERS[path] is the exact text of one header that a launcher writes to a content-addressed directory before it
compiles: dg_logits.cuh (the K3.1 verify index-logits kernel) and, under dg_include/deep_gemm/, unmodified copies of the sgl-deep-gemm
0.2.3.post2 headers it includes (https://github.com/sgl-project/DeepGEMM, a fork of https://github.com/deepseek-ai/DeepGEMM;
MIT License, Copyright (c) 2025 DeepSeek). SHA256[path] is each file's sha256; the launcher refuses a
written tree whose bytes differ. Generated file; do not edit by hand."""

SHA256 = {
    'dg_logits.cuh': '4478fbc767b4ec2602e7376ccfb6d5216640a164be94b6849ede660ac637eceb',
    'dg_include/deep_gemm/common/compile.cuh': 'a13373053608b286c1ac39ce771cdd6ab133f44ec4f016bd6fcbc5032132a1a9',
    'dg_include/deep_gemm/common/cute_tie.cuh': '872af0b873a9b367c01eaf68c321ddcd9d0f3c26ce7b8d3abfc8a66d89b8ad65',
    'dg_include/deep_gemm/common/exception.cuh': 'ab6b2bd75c06c054fbbe97d5897efa7909d380ad531620770c031b3debdf2123',
    'dg_include/deep_gemm/common/math.cuh': '809b3d5e162f01b2d72248fd1040b2392eb4a9577b9776acd10b7b8ca5b29a4f',
    'dg_include/deep_gemm/common/packing.cuh': '7b216c4a4f94e6691e2f553b204f697257eac1312b71fd7d24e7b420815c67b8',
    'dg_include/deep_gemm/common/ring_pipeline.cuh': 'd231e0ceb5e41d3128a82b3e326b6cfc5c46b58013edf0bfd48bf1704859711e',
    'dg_include/deep_gemm/common/tma_copy.cuh': '56d1da681f345a9fe59a850f35ad580bcb6b4defab695e42e50d0ed919ba5daa',
    'dg_include/deep_gemm/common/types.cuh': '8b1fc343a774f3025855249eecf3bf9402ccd6e688b285a1956e320e8e2faeb2',
    'dg_include/deep_gemm/common/utils.cuh': '55e53fc49a096c6b24774b0c99ce947dbb3f81a55ccf61a20581ed78a9c98702',
    'dg_include/deep_gemm/epilogue/clean_logits.cuh': '06331e5023fa6209c8a6c903ac0bd296308def4278ec53ad93ca60786314620d',
    'dg_include/deep_gemm/layout/mqa_logits.cuh': '151de0f8dfb2d9e8a7b587c9fb5bedbbcb34fc885aa1d297a656281ab5d0c4f2',
    'dg_include/deep_gemm/mma/sm100.cuh': '439c57d8aa4914c01dcb55a874ace4fdaecec4682ea1099ba36e3cb8b23f41ab',
    'dg_include/deep_gemm/ptx/ld_st.cuh': '9d5238875771a171521bd5ea2d1d46f599623dceb2da75419d4fbe9c0b9a55c3',
    'dg_include/deep_gemm/ptx/tcgen05.cuh': '69a3f9a8c6291aa44b16ab5e3c8fee9a66c64bab569561ad3cbc860ab53aae53',
    'dg_include/deep_gemm/ptx/utils.cuh': '8a9d5e03afdeb20f53b1027e9f6f3a2ef45bb33152dba2b61d778684e1716412',
    'dg_include/deep_gemm/scheduler/sm100_mqa_logits.cuh': '07aadc4c093521d1d3fc5ea8c4da2417db8aa9b4010fc1ea62fbf826fe297a74',
    'dg_include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh': '7b594c493abf8d21d2512a93d93c5abd1d8bac8485ea434b8630131c86e53b5a',
}

HEADERS = {}

HEADERS['dg_logits.cuh'] = r'''// SPDX-License-Identifier: MIT
// Vendored from sgl-deep-gemm 0.2.3.post2 (deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh; DeepGEMM, MIT License,
// Copyright (c) 2025 DeepSeek). Four additions, marked "K3.1:"; the first two serve the verify index logits launched with PDL:
//  - the two TMA producer warps execute fence.proxy.async.global after the grid-dependency wait: the index query, head gates
//    and new index-K rows they read with TMA (async proxy) were written by the preceding kernels with plain stores (generic proxy);
//  - thread 0 triggers the dependent launch right after the wait, so the next kernel (top-k, which itself waits for this
//    grid to complete before reading the logits) is scheduled while the logits run. A fence.acq_rel.gpu precedes the trigger
//    in the same asm block: the top-k reads its row lengths before its own wait, so the trigger has to release the stores
//    this grid's wait observed (the row lengths' writer completed before that wait returned). Only a CTA's first trigger has
//    an effect, so one thread suffices; no thread stores to global memory between the CTA barrier before the wait and the
//    trigger. A __syncwarp then reconverges warp 0 before its register reconfiguration.
//  - qk_dtype_t == cutlass::detail::float_e2m1_unpacksmem_t selects an FP8 (e4m3) query against MXFP4
//    index-K (the indexer-cache-FP4 form of the verify logits): the index-K TMA map is the 4-bit padded type (16U4_ALIGN16B,
//    .b4x16_p64), so 64 B rows land as 128 B FP8-layout smem rows, and the block-scaled MMA takes A = e2m1 index-K, B = e4m3
//    query (MXF8F6F4, UMMA_K 32), as DeepGEMM's sm100_fp8_fp4_gemm_1d1d does for its FP4 operand; that copy's transaction
//    count is the packed global bytes (the same rule as sm100_fp8_fp4_gemm_1d1d). MX scales only. FP8 and FP4 instantiations
//    compile unchanged (their smem / MMA types equal qk_dtype_t).
// Apart from the lines these additions touch, the file is unchanged; the common DeepGEMM headers come from dg_include/.
// K3.1 WQ form (k31_paged_mqa_logits_wq; a host build option, default off): the paged FP8 core with ONE
// query block per request (BLOCK_Q = the verify width Q, UMMA_N = 32 Q) instead of 128 / 32 = 4 rows, so each request's
// index-K pages are loaded and multiplied once instead of ceil(Q / 4) times; two TMEM stages where three would pass 512
// columns, head gates read from the Q stage's shared rows at use. Two defaulted core parameters (kNumTmemStagesArg = 3,
// kWeightsFromSmem = false) select it; every other instantiation compiles the expressions it had before.
// K3.1 WQ row split (kMathRowSplit = 2): 4 math warpgroups, two per
// 128-key TMEM half, each reducing half of the Q rows (same per-(row, key) operations and order: bitwise); the math chain, which
// sets the per-request slope at the owner shapes, halves. kMathRowSplit = 1 keeps every expression of the 2-warpgroup form.
// K3.1 index-K evict-first (compile-time K31_DG_KV_EF, default 0 = the lines above, unchanged; 2 = also the FP32 logits stores): the index-K pages and their FP32 scales
// are TMA-loaded with an L2 evict_first policy (createpolicy.fractional.L2::evict_first, as for weights streamed once), so the
// ~B x ctx x 132 B per layer they stream at long context stop pushing normal-priority lines (other kernels' code) out of L2.
// Cache policy only: the bytes loaded, the barriers and every instruction order are as with 0, so the logits are bitwise equal.
#pragma once

#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/epilogue/clean_logits.cuh>
#include <deep_gemm/layout/mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/sm100_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_paged_mqa_logits.cuh>

// Shared SM100 MQA logits core plus contiguous-KV and paged entries
// Both entries use the same q / sf_q / kv / sf_kv / weights TMA signature

namespace deep_gemm {

// Convert runtime valid-token count to `cute::Int` so token loops stay compile-time constant
template <uint32_t kBlockQ, uint32_t kCandidate = kBlockQ, typename Fn>
CUTLASS_DEVICE void dispatch_num_block_tokens(const uint32_t& num_block_tokens, Fn&& fn) {
    if constexpr (kCandidate <= 1) {
        fn(cute::Int<1>{});
    } else if (num_block_tokens >= kCandidate) {
        fn(cute::Int<kCandidate>{});
    } else {
        dispatch_num_block_tokens<kBlockQ, kCandidate - 1>(num_block_tokens, static_cast<Fn&&>(fn));
    }
}

#ifndef K31_DG_KV_EF
#define K31_DG_KV_EF 0
#endif
// K3.1 WQ test hooks: test-only mutants override these (unset = the expressions the WQ form serves)
#ifndef K31_DG_WQ_WROW
#define K31_DG_WQ_WROW(i, n) (i)
#endif
#ifndef K31_DG_WQ_TCOL
#define K31_DG_WQ_TCOL(i) (i)
#endif
#ifndef K31_DG_WQ_RLO
#define K31_DG_WQ_RLO(g, r) ((g) * (r))
#endif

// K3.1: the 3D, single-CTA, swizzle-0 path of DeepGEMM's tma copy with the caller's L2 cache hint (that path of the
// installed helper hard-codes EVICT_NORMAL). Same atoms, smem offsets and coordinates as that path.
template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER, typename dtype_t>
CUTLASS_DEVICE void k31_kv_load_3d_hint(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
                                        dtype_t* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
                                        const uint32_t& batch_idx, const uint64_t& cache_hint) {
    constexpr uint32_t kPackFactor = get_smem_pack_factor<dtype_t>();
    DG_STATIC_ASSERT(kPackFactor == 1 or sizeof(dtype_t) == 1, "Packing expects a 1-byte storage type");
    constexpr uint32_t kAtomStorage = tma::get_inner_block_atom_size<BLOCK_INNER, 0, kPackFactor, dtype_t>();
    constexpr uint32_t kAtomLogical = kAtomStorage * kPackFactor;
    DG_STATIC_ASSERT(BLOCK_INNER % kAtomLogical == 0, "TMA inner block must contain whole atoms");
    #pragma unroll
    for (uint32_t i = 0; i < BLOCK_INNER / kAtomLogical; ++ i)
        cute::SM90_TMA_LOAD_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr), cache_hint,
                                    smem_ptr + i * BLOCK_OUTER * kAtomStorage, inner_idx + i * kAtomLogical, outer_idx, batch_idx);
}

// Load heads using power-of-two TMEM chunks.
template <uint32_t kNumHeads, uint32_t kNumLoaded = 0>
CUTLASS_DEVICE void load_tmem_heads_decomposed(const uint32_t& tmem_col, float* accum) {
    constexpr uint32_t kNumRemaining = kNumHeads - kNumLoaded;
    if constexpr (kNumRemaining > 0) {
        constexpr uint32_t kChunk = kNumRemaining >= 64 ? 64
                                  : kNumRemaining >= 32 ? 32
                                  : kNumRemaining >= 16 ? 16
                                  : kNumRemaining >= 8  ? 8
                                  : 4;
        ptx::tmem_load_32dp32b<kChunk>(tmem_col + kNumLoaded, reinterpret_cast<uint32_t*>(accum + kNumLoaded));
        load_tmem_heads_decomposed<kNumHeads, kNumLoaded + kChunk>(tmem_col, accum);
    }
}

// Keep these helpers outside the core so existing local lambda types retain
// their identities and excluded templates preserve their generated code.
template <typename scheduler_t, bool kIsMXSF, uint32_t kNumHeads, uint32_t kHeadDim,
          typename logits_dtype_t, typename reduce_dtype_t>
CUTLASS_HOST_DEVICE constexpr bool use_paged_wide_tmem_load() {
    if constexpr (scheduler_t::kIsPaged)
        return scheduler_t::kIsContextLens2DLayout and not scheduler_t::kIsVarlenLayout and
            scheduler_t::kTokensPerRequest == 6 and
            (scheduler_t::kPageKV == 64 or scheduler_t::kPageKV == 128) and
            not kIsMXSF and kNumHeads == 64 and kHeadDim == 32 and
            not cute::is_same_v<reduce_dtype_t, float> and
            cute::is_same_v<logits_dtype_t, cutlass::bfloat16_t>;
    return false;
}

// Keep long-lived math uses local to their register-reconfigured branch.
// Carrying the warp index across setmaxnreg spills with the wide TMEM load.
template <bool kPagedWideLoad, typename WarpIdx>
CUTLASS_DEVICE WarpIdx get_mqa_math_warp_idx(const WarpIdx& warp_idx) {
    if constexpr (kPagedWideLoad) {
        uint32_t thread_idx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread_idx));
        return static_cast<WarpIdx>(__shfl_sync(0xffffffff, thread_idx / 32, 0));
    }
    return warp_idx;
}

// Shared device core parameterized by dtype and scheduler geometry/addressing
template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsMXSF, bool kIsCompressedLogits, bool kCleanLogits,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename qk_dtype_t, typename logits_dtype_t, typename reduce_dtype_t, typename MakeScheduler,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128,
          uint32_t kNumTmemStagesArg = 3, bool kWeightsFromSmem = false, uint32_t kMathRowSplit = 1>
CUTLASS_DEVICE void sm100_mqa_logits_core_impl(const uint32_t logits_stride,
                                               logits_dtype_t* logits,
                                               const cute::TmaDescriptor& tensor_map_q,
                                               const cute::TmaDescriptor& tensor_map_sf_q,
                                               const cute::TmaDescriptor& tensor_map_kv,
                                               const cute::TmaDescriptor& tensor_map_sf_kv,
                                               const cute::TmaDescriptor& tensor_map_weights,
                                               const MakeScheduler& make_scheduler) {
    constexpr bool kIsFP4 = cute::is_same_v<qk_dtype_t, cutlass::float_e2m1_t>;
    // K3.1: FP8 query x MXFP4 index-K (see the header note); smem and the query keep FP8 types
    constexpr bool kIsFP8QFP4KV = cute::is_same_v<qk_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>;
    using smem_qk_dtype_t = cute::conditional_t<kIsFP8QFP4KV, cutlass::float_e4m3_t, qk_dtype_t>;
    DG_STATIC_ASSERT(not kIsFP8QFP4KV or kIsMXSF, "FP8 query x MXFP4 index-K needs MX scales");

    // For spilling cleaner/non-power-of-two families, keep contiguous CTA-ID reads
    // inside each register-reconfigured branch: carrying the index across setmaxnreg
    // makes NVCC spill it. Preserve other families' existing scheduler expression.
    const auto sm_idx = blockIdx.x;
    constexpr bool kReuseSchedulerIndex = decltype(make_scheduler(0))::kIsPaged or
        not (kCleanLogits or kNumHeads == 12 or kNumHeads == 20);
    using scheduler_t = decltype(make_scheduler(0));
    constexpr bool kPagedWideLoad = use_paged_wide_tmem_load<scheduler_t, kIsMXSF,
        kNumHeads, kHeadDim, logits_dtype_t, reduce_dtype_t>();
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    const auto kNegInf = -cute::numeric_limits<logits_dtype_t>::infinity();

    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    // K3.1 (WQ form): two TMEM stages where three would pass 512 columns (UMMA_N 192 / 224 / 256); every other form keeps 3
    static constexpr uint32_t kNumTmemStages = kNumTmemStagesArg;
    // K3.1 (WQ row split): math warpgroups per 128-key TMEM half; 1 = DeepGEMM's one warpgroup per half
    static constexpr uint32_t kNumKeyGroups = kNumMathWarpGroups / kMathRowSplit;
    DG_STATIC_ASSERT(kMathRowSplit == 1 or (kWeightsFromSmem and kNumMathWarpGroups % kMathRowSplit == 0), "WQ row split: WQ form only");
    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t BLOCK_QH = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_N = math::constexpr_align(BLOCK_QH, 8u);
    static constexpr uint32_t UMMA_K = kIsFP4 ? 64 : 32;
    static constexpr uint32_t kNumSFQ  = kIsMXSF ? math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems) : 0;
    static constexpr uint32_t kNumSFKV = kIsMXSF ? math::constexpr_align(SPLIT_KV, kNumUTCCPAlignedElems) : 0;
    static constexpr uint32_t kNumQKBytesPerToken = kIsFP4 ? (kHeadDim / 2) : kHeadDim;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_QH * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = SPLIT_KV * kNumQKBytesPerToken;
    // K3.1: bytes the index-K TMA copies count on the barrier (packed 4-bit for the padded FP4 map)
    static constexpr uint32_t TMA_KV_SIZE_PER_STAGE = kIsFP8QFP4KV ? SPLIT_KV * kHeadDim / 2 : SMEM_KV_SIZE_PER_STAGE;
    static constexpr uint32_t SMEM_SF_Q_SIZE_PER_STAGE = kIsMXSF ? (BLOCK_QH * sizeof(int)) : 0;
    static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = kIsMXSF ? (kNumSFKV * sizeof(int)) : (SPLIT_KV * sizeof(float));
    static constexpr uint32_t kNumWeightBytesPerRow = math::constexpr_align(
        kNumHeads * static_cast<uint32_t>(sizeof(reduce_dtype_t)), 16u);
    static constexpr uint32_t kNumWeightElementsPerRow =
        kNumWeightBytesPerRow / static_cast<uint32_t>(sizeof(reduce_dtype_t));
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumWeightBytesPerRow;

    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads % 128 == 0, "Invalid threads");
    DG_STATIC_ASSERT(SPLIT_KV == kNumKeyGroups * UMMA_M and SPLIT_KV % kNumUTCCPAlignedElems == 0, "Invalid `SPLIT_KV`");
    DG_STATIC_ASSERT(not (kIsCompressedLogits and kCleanLogits), "Compressed logits cannot be cleaned in-kernel");

    using SharedStorage = layout::MQALogitsSharedStorage<kNumHeads, kHeadDim, kIsMXSF, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kNumTmemStages, smem_qk_dtype_t, reduce_dtype_t>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFQ / 32 + kNumSFKV / 32>();
    constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumSFQ / 32;
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Too many tensor memory");

    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++ i) {
            smem.full_q_barriers[i].init(1);
            smem.empty_q_barriers[i].init(kNumMathThreads + 32);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++ i) {
            smem.full_kv_barriers[i].init(1);
            smem.empty_kv_barriers[i].init(kIsMXSF ? 1 : kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumTmemStages; ++i) {
            smem.full_tmem_barriers[i].init(1);
            smem.empty_tmem_barriers[i].init(128 * kMathRowSplit);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    if (warp_idx == kSpecWarpStart + 2)
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    __syncthreads();

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    // Only these cleaner families need 64 producer registers to avoid spills.
    // Rebalance math to 216 within the existing CTA pool; keep other tiles at 56/224.
    constexpr bool kMoreSpecializedRegisters = kCleanLogits and
        (kNumHeads == 12 or kNumHeads == 20 or
         (kIsMXSF and kNumHeads == 64 and not cute::is_same_v<reduce_dtype_t, float>));
    constexpr uint32_t kNumSpecializedRegisters = kMoreSpecializedRegisters ? 64 : 56;
    // Three math warpgroups split the CTA pool of 512 registers per thread-slot four ways
    constexpr uint32_t kNumEntryRegisters = (512 / (kNumMathWarpGroups + 1) / 8) * 8;
    constexpr uint32_t kNumMathRegisters = kNumMathWarpGroups == 2 ?
        (kMoreSpecializedRegisters ? 216 : 224) :
        ((kNumEntryRegisters * (kNumMathWarpGroups + 1) - kNumSpecializedRegisters) / kNumMathWarpGroups / 8) * 8;
    DG_STATIC_ASSERT(kNumMathRegisters * kNumMathWarpGroups + kNumSpecializedRegisters <= 512,
                     "Register reconfiguration exceeds the CTA pool");

    cudaGridDependencySynchronize();
    // K3.1: release the dependent launch at entry; dependents still wait for this grid's completion before reading the logits,
    // but read their own inputs (the top-k's row lengths) before that wait. Thread 0's fence orders what its wait made visible
    // before the trigger, so those early reads see it. Only the CTA's first trigger counts; no other thread triggers.
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;\n\tgriddepcontrol.launch_dependents;" ::: "memory");
    }
    __syncwarp();

    if (warp_idx == kSpecWarpStart) {
        // K3.1: order this warp's TMA (async proxy) reads after the predecessors' generic-proxy stores.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        if (cute::elect_one_sync()) {
            auto scheduler = make_scheduler(kReuseSchedulerIndex ? sm_idx : uint32_t(blockIdx.x));
            // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
            uint32_t q_block_idx, kv_base, num_kv_splits;
            while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);

                const uint32_t q_token_base = scheduler.get_q_tma_token_base(q_block_idx);
                tma::copy<kHeadDim, BLOCK_Q * kNumHeads, 0>(
                    &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_q[q_stage_idx], 0, q_token_base * kNumHeads);
                if constexpr (kIsMXSF)
                    tma::copy<BLOCK_Q * kNumHeads, 1, 0>(&tensor_map_sf_q, &smem.full_q_barriers[q_stage_idx], smem.smem_sf_q[q_stage_idx], 0, q_token_base);
                tma::copy<kNumWeightElementsPerRow, BLOCK_Q, 0>(&tensor_map_weights, &smem.full_q_barriers[q_stage_idx], smem.smem_weights[q_stage_idx], 0, q_token_base);
                smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_SF_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
            }
        }
        __syncwarp();
    } else if (warp_idx == kSpecWarpStart + 1) {
        // K3.1: order this warp's TMA (async proxy) reads after the predecessors' generic-proxy stores.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        auto scheduler = make_scheduler(kReuseSchedulerIndex ? sm_idx : uint32_t(blockIdx.x));
        uint32_t cached_kv_page_base = 0;
        uint32_t cached_kv_page_coord = 0;
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            cached_kv_page_base = cute::numeric_limits<uint32_t>::max();
            #pragma unroll 1
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                if constexpr (decltype(scheduler)::kIsPaged) {
                    constexpr uint32_t kPageKV = decltype(scheduler)::kPageKV;
                    constexpr uint32_t kNumPagesPerSplit = decltype(scheduler)::kNumPagesPerSplit;
                    DG_STATIC_ASSERT(kNumPagesPerSplit <= 32, "Split spans more pages than a warp can cache");

                    const uint32_t kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                    if (kv_page_base < cached_kv_page_base or kv_page_base + kNumPagesPerSplit > cached_kv_page_base + 32) {
                        cached_kv_page_base = (kv_page_base / 32) * 32;
                        cached_kv_page_coord = scheduler.get_kv_page_coord_by_page_offset(cached_kv_page_base + lane_idx);
                    }

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    if (cute::elect_one_sync())
                        smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                    __syncwarp();

                    int page_coords[kNumPagesPerSplit];
                    #pragma unroll
                    for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                        const auto src_lane = static_cast<int>(kv_page_base - cached_kv_page_base + page_idx);
                        page_coords[page_idx] = __shfl_sync(0xffffffff, cached_kv_page_coord, src_lane);
                    }

                    if (cute::elect_one_sync()) {
#if K31_DG_KV_EF
                        uint64_t kv_policy;
                        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kv_policy));
                        #pragma unroll
                        for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                            k31_kv_load_3d_hint<kHeadDim, kPageKV, smem_qk_dtype_t>(
                                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                                smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken,
                                0, 0, page_coords[page_idx], kv_policy);
                            tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                     smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV,
                                                     0, page_coords[page_idx], 1, 0, kv_policy);
                        }
#else
                        #pragma unroll
                        for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                            tma::copy<kHeadDim, kPageKV, 0, smem_qk_dtype_t, true>(
                                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                                smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken,
                                0, 0, 1, page_coords[page_idx]);
                            tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                     smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV,
                                                     0, page_coords[page_idx]);
                        }
#endif
                        smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(TMA_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                    }
                    __syncwarp();
                } else if (cute::elect_one_sync()) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);

                    const uint32_t kv_tma_offset = scheduler.get_kv_tma_offset(kv_base, kv_split_idx);
                    // A TMA box spans at most 256 rows
                    constexpr uint32_t kKVTmaTokens = SPLIT_KV % 256 == 0 ? 256 : 128;
                    #pragma unroll
                    for (uint32_t i = 0; i < SPLIT_KV / kKVTmaTokens; ++ i) {
                        tma::copy<kHeadDim, kKVTmaTokens, 0>(
                            &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_kv[kv_stage_idx] + i * kKVTmaTokens * kNumQKBytesPerToken,
                            0, kv_tma_offset + i * kKVTmaTokens);
                        tma::copy<kKVTmaTokens, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                      smem.smem_sf_kv[kv_stage_idx] + i * kKVTmaTokens,
                                                      kv_tma_offset + i * kKVTmaTokens, 0);
                    }
                    smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(TMA_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kSpecWarpStart + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);

        auto utccp_required_smem_warp_transpose = [&](const uint32_t* smem_ptr) {
            DG_STATIC_ASSERT(kNumUTCCPAlignedElems == 128, "Invalid aligned elements");
            uint32_t values[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++ i)
                values[i] = ptx::ld_shared(smem_ptr + i * 32 + lane_idx);
            __syncwarp();
            ptx::st_shared(smem_ptr + lane_idx * 4, values[0], values[1], values[2], values[3]);
        };

        auto sf_desc = mma::sm100::make_sf_desc(nullptr);

        auto scheduler = make_scheduler(kReuseSchedulerIndex ? sm_idx : uint32_t(blockIdx.x));
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            if constexpr (kIsMXSF) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++ i) {
                    auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                    utccp_required_smem_warp_transpose(smem_ptr);
                }
                cutlass::arch::fence_view_async_shared();
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++ i) {
                    auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                    mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                    if (cute::elect_one_sync())
                        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFQ + i * 4);
                    __syncwarp();
                }
            }

            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

                if constexpr (kIsMXSF) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++ i) {
                        auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                        utccp_required_smem_warp_transpose(smem_ptr);
                    }
                    cutlass::arch::fence_view_async_shared();
                }

                if (cute::elect_one_sync()) {
                    if constexpr (kIsMXSF) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++ i) {
                            auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                            mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                            cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFKV + i * 4);
                        }
                    }
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumKeyGroups; ++ i) {
                        CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N;

                        smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();

                        if constexpr (kIsMXSF) {
                            DG_STATIC_ASSERT((not kIsFP4 and kHeadDim == 32) or kHeadDim == 64 or kHeadDim == 128, "Invalid head dim");

                            constexpr uint32_t kPackFactor = get_smem_pack_factor<smem_qk_dtype_t>();
                            constexpr uint32_t kQKSwizzleMode = kHeadDim / kPackFactor;

                            using mma_op_t = cute::conditional_t<kIsFP4, ptx::SM100_MMA_MXF4_SS, ptx::SM100_MMA_MXF8F6F4_SS>;
                            // K3.1: A = index-K (qk_dtype_t: e2m1 padded for kIsFP8QFP4KV), B = query (smem_qk_dtype_t)
                            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<qk_dtype_t, smem_qk_dtype_t, float, cutlass::float_ue8m0_t,
                                                                                       UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                            #pragma unroll
                            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                                auto runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k * kPackFactor, k * kPackFactor);
                                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                                    smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
                                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                                    smem.smem_q[q_stage_idx], 0, k * UMMA_K);
                                mma_op_t::fma(
                                    a_desc, b_desc, tmem_addr, k, runtime_instr_desc,
                                    kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
                            }
                        } else {
                            auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                                            UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                            auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
                            #pragma unroll
                            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                    smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
                                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                    smem.smem_q[q_stage_idx], 0, k * UMMA_K);
                                ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
                            }
                        }

                        ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
                    }
                }
                __syncwarp();
                if constexpr (kIsMXSF)
                    cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&smem.empty_kv_barriers[kv_stage_idx]));
            }
            smem.empty_q_barriers[q_stage_idx].arrive();
        }
    } else if (warp_idx == kSpecWarpStart + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        if constexpr (kCleanLogits) {
            const auto cleaner = epilogue::LogitsCleaner<logits_dtype_t>(lane_idx);

            // Cleaning always runs grid-stride
            auto scheduler = make_scheduler(kReuseSchedulerIndex ? sm_idx : uint32_t(blockIdx.x)).make_cleaner(blockIdx.x);
            uint32_t q_block_idx, kv_base, num_kv_splits;
            while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
                const auto coverage_end = cute::min(kv_base + num_kv_splits * SPLIT_KV, logits_stride);
                #pragma unroll 1
                for (uint32_t i = 0; i < BLOCK_Q; ++ i) {
                    const auto row = logits + scheduler.get_logits_row(q_block_idx, i) * static_cast<uint64_t>(logits_stride);
                    cleaner.fill_row(row, 0, kv_base);
                    cleaner.fill_row(row, coverage_end, logits_stride);
                }
            }
        }
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
#if K31_DG_KV_EF >= 2
        // K3.1 (level 2): the logits rows are stored with an L2 evict_first policy too (they are read once, by the top-k next).
        uint64_t k31_out_policy;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(k31_out_policy));
#endif

        constexpr bool kLoadSeqBounds = kIsCompressedLogits or kCleanLogits;
        uint32_t seq_k_start[kLoadSeqBounds ? BLOCK_Q : 1];
        uint32_t seq_k_end[kLoadSeqBounds ? BLOCK_Q : 1];
        const auto local_math_warp_idx = get_mqa_math_warp_idx<kPagedWideLoad>(warp_idx);
        const auto math_warpgroup_idx = local_math_warp_idx / 4;
        // K3.1 (WQ row split): warpgroup g reduces keys of TMEM half g % kNumKeyGroups and rows of group g / kNumKeyGroups
        const auto math_key_group = kMathRowSplit == 1 ? math_warpgroup_idx : math_warpgroup_idx % kNumKeyGroups;
        const auto math_row_group = kMathRowSplit == 1 ? 0u : static_cast<uint32_t>(math_warpgroup_idx / kNumKeyGroups);
        const auto math_thread_idx = kMathRowSplit == 1 ? local_math_warp_idx * 32 + lane_idx
                                                        : (math_key_group * 4 + local_math_warp_idx % 4) * 32 + lane_idx;
        DG_STATIC_ASSERT(kNumKeyGroups <= kNumTmemStages, "Math warp groups exceed TMEM stages");
        tmem_pipeline.advance(math_key_group);

        constexpr bool kIsReduceBF16 = not cute::is_same_v<reduce_dtype_t, float>;
        constexpr bool kFenceWeightsEarly = kIsMXSF and not kIsFP4 and kIsCompressedLogits and
            kNumHeads == 32 and kHeadDim == 64 and kIsReduceBF16;
        DG_STATIC_ASSERT(kNumHeads % 4 == 0, "Head count must be a multiple of 4");
        DG_STATIC_ASSERT(8 <= UMMA_N and UMMA_N <= 256, "Invalid UMMA_N for MMA");
        using weights_reg_dtype_t = cute::conditional_t<kIsReduceBF16, nv_bfloat162, float>;
        constexpr uint32_t kNumWeightsRegPerToken = kIsReduceBF16 ? (kNumHeads / 2) : kNumHeads;
        // K3.1 (WQ form): the gates stay in the Q stage's shared rows (BLOCK_Q x 32 FP32 registers would spill)
        DG_STATIC_ASSERT(not kWeightsFromSmem or (not kIsReduceBF16 and not kIsMXSF and kNumHeads % 4 == 0), "WQ form: FP8 FP32-reduce only");
        weights_reg_dtype_t weights[kWeightsFromSmem ? 1 : BLOCK_Q][kNumWeightsRegPerToken];
        float accum[kNumHeads];

        auto scheduler = make_scheduler(kReuseSchedulerIndex ? sm_idx : uint32_t(blockIdx.x));
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.template next_q_block<kLoadSeqBounds>(
                q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            const auto process_q_block = [&](auto num_valid_tokens_t) {
                constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;

                #pragma unroll
                for (uint32_t i = 0; i < (kWeightsFromSmem ? 0 : kNumValidTokens); ++ i) {
                    const auto smem_weights_row = smem.smem_weights[q_stage_idx] + i * kNumWeightElementsPerRow;
                    if constexpr (kIsReduceBF16) {
                        // Load two bf16 weights at a time as one packed shared u32
                        const auto packed_row = reinterpret_cast<const uint32_t*>(smem_weights_row);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads / 2; ++ j) {
                            const auto packed = ptx::ld_shared(packed_row + j);
                            weights[i][j] = ptx::exchange(*reinterpret_cast<const nv_bfloat162*>(&packed), 0);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads; ++ j)
                            weights[i][j] = ptx::ld_shared(smem_weights_row + j);
                    }
                }

                // MX math performs no more generic shared data loads after these
                // Q-stage weights. Keep the proxy fence after their reads and before
                // the unchanged empty-Q arrival, outside the output-store critical path.
                if constexpr (kFenceWeightsEarly)
                    cutlass::arch::fence_view_async_shared();

                for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                    auto kv_offset = scheduler.get_logits_col(kv_base, kv_split_idx, math_thread_idx);

                    // FP8 consumes the KV pipeline directly to read per-KV scales;
                    // MXFP4 / MXFP8 folds its scale into the MX SF UMMA, no extra scale
                    reduce_dtype_t scale_kv = static_cast<reduce_dtype_t>(0.0f);
                    uint32_t kv_stage_idx = 0;
                    if constexpr (not kIsMXSF) {
                        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                        kv_stage_idx = kv_stage_idx_local;
                        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                        scale_kv = static_cast<reduce_dtype_t>(ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + math_thread_idx));
                    }

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumKeyGroups), tmem_stage_idx, tmem_phase);
                    smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                    ptx::tcgen05_after_thread_sync();

                    // Release KV smem only after UMMA commits TMEM; earlier release races TMA overwrite
                    if constexpr (not kIsMXSF) {
                        cutlass::arch::fence_view_async_shared();
                        smem.empty_kv_barriers[kv_stage_idx].arrive();
                    }

                    // K3.1 (WQ row split): this warpgroup's rows [lo, lo + kRowsPerGroup) of the block (all rows when kMathRowSplit = 1)
                    constexpr uint32_t kRowsPerGroup = (kNumValidTokens + kMathRowSplit - 1) / kMathRowSplit;
                    #pragma unroll
                    for (uint32_t ii = 0; ii < kRowsPerGroup; ++ ii) {
                        const uint32_t i = kMathRowSplit == 1 ? ii : K31_DG_WQ_RLO(math_row_group, kRowsPerGroup) + ii;
                        if (kMathRowSplit > 1 and i >= kNumValidTokens)
                            break;
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N + (kWeightsFromSmem ? K31_DG_WQ_TCOL(i) : i) * kNumHeads;
                        if constexpr (kNumHeads == 8) {
                            ptx::tmem_load_32dp32b<kNumHeads>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            cutlass::arch::fence_view_async_tmem_load();
                        } else if constexpr (kNumHeads == 16) {
                            ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr + kNumHeads / 2,
                                                                  reinterpret_cast<uint32_t*>(accum + kNumHeads / 2));
                            cutlass::arch::fence_view_async_tmem_load();
                        } else if constexpr (kPagedWideLoad) {
                            // Load both independent halves together in this measured paged
                            // BF16 family; the completion wait precedes all use/stage reuse.
                            ptx::tmem_load_32dp32b<64>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            cutlass::arch::fence_view_async_tmem_load();
                        } else if constexpr (kNumHeads == 32 or kNumHeads == 64) {
                            ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            cutlass::arch::fence_view_async_tmem_load();
                            ptx::tmem_load_32dp32b<kNumHeads / 2>(tmem_addr + kNumHeads / 2,
                                                                  reinterpret_cast<uint32_t*>(accum + kNumHeads / 2));
                            cutlass::arch::fence_view_async_tmem_load();
                        } else {
                            load_tmem_heads_decomposed<kNumHeads>(tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                        }

                        if (kMathRowSplit == 1 ? i == kNumValidTokens - 1 : (ii == kRowsPerGroup - 1 or i == kNumValidTokens - 1)) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                        }

                        reduce_dtype_t reduced;
                        if constexpr (kIsReduceBF16) {
                            auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
                            auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
                            const auto transform = [&](const uint32_t& j, const nv_bfloat162& sum) {
                                const auto a = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1]));
                                const auto b = weights[i][j / 2];
                                return __hfma2(a, b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __hadd2_rn(sum_0, sum_1);
                            reduced = __hadd_rn(sum.x, sum.y);
                        } else if constexpr (kWeightsFromSmem) {
                            // K3.1 (WQ form): the register form below with its gates read from the Q stage's shared row at use
                            // (same values, same operations in the same order: bitwise equal logits)
                            const auto w_row = smem.smem_weights[q_stage_idx] + K31_DG_WQ_WROW(i, kNumValidTokens) * kNumWeightElementsPerRow;
                            auto sum_0 = make_float2(0, 0);
                            auto sum_1 = make_float2(0, 0);
                            const auto transform = [&](const uint32_t& j, const float2& b, const float2& sum) {
                                auto a_0 = make_float2(accum[j], accum[j + 1]);
                                auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                                return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                const float4 w = *reinterpret_cast<const float4*>(w_row + j);
                                sum_0 = transform(j, make_float2(w.x, w.y), sum_0);
                                sum_1 = transform(j + 2, make_float2(w.z, w.w), sum_1);
                            }

                            auto sum = __fadd2_rn(sum_0, sum_1);
                            reduced = (sum.x + sum.y) / 2;
                        } else {
                            auto sum_0 = make_float2(0, 0);
                            auto sum_1 = make_float2(0, 0);
                            const auto transform = [&](const uint32_t& j, const float2& sum) {
                                auto a_0 = make_float2(accum[j], accum[j + 1]);
                                auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                                auto b = make_float2(weights[i][j], weights[i][j + 1]);
                                return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __fadd2_rn(sum_0, sum_1);
                            reduced = (sum.x + sum.y) / 2;
                        }
                        auto result = static_cast<logits_dtype_t>(kIsMXSF ? reduced : reduced * scale_kv);
                        const auto q_offset = scheduler.get_logits_row(q_block_idx, i) * static_cast<uint64_t>(logits_stride);
                        if constexpr (kIsCompressedLogits) {
                            const uint32_t rel_kv = kv_offset - seq_k_start[i];
                            const uint32_t len = seq_k_end[i] - seq_k_start[i];
                            if (rel_kv < len)
                                logits[q_offset + rel_kv] = result;
                        } else if constexpr (kCleanLogits) {
                            const uint32_t rel_kv = kv_offset - seq_k_start[i];
                            const uint32_t len = seq_k_end[i] - seq_k_start[i];
                            logits[q_offset + kv_offset] = rel_kv < len ? result : kNegInf;
                        } else {
#if K31_DG_KV_EF >= 2
                            if constexpr (cute::is_same_v<logits_dtype_t, float>) {
                                asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;"
                                             :: "l"(logits + q_offset + kv_offset), "f"(result), "l"(k31_out_policy) : "memory");
                            } else {
                                logits[q_offset + kv_offset] = result;
                            }
#else
                            logits[q_offset + kv_offset] = result;
#endif
                        }
                    }
                }
            };

            if constexpr (decltype(scheduler)::kHasPartialBlock)
                dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), process_q_block);
            else
                process_q_block(cute::Int<BLOCK_Q>{});

            if constexpr (not kFenceWeightsEarly)
                cutlass::arch::fence_view_async_shared();
            smem.empty_q_barriers[q_stage_idx].arrive();
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if (get_mqa_math_warp_idx<kPagedWideLoad>(warp_idx) == 0)
            cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
}

// Unified contiguous-KV entry for FP8 / MXFP4 / MXFP8.
template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsMXSF, bool kIsCompressedLogits, bool kCleanLogits,
          bool kUseSchedule,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename qk_dtype_t, typename logits_dtype_t, typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_mqa_logits(const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
                      const uint32_t logits_stride,
                      const uint32_t* cu_seq_len_k_start,
                      const uint32_t* cu_seq_len_k_end,
                      const uint32_t* schedule_meta,
                      logits_dtype_t* logits,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    const auto make_scheduler = [&](const uint32_t& sm_idx) {
        return sched::SM100MQALogitsScheduler<BLOCK_Q, SPLIT_KV, kNumSMs, kUseSchedule>(
            sm_idx, num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end, schedule_meta);
    };

    sm100_mqa_logits_core_impl<kNumHeads, kHeadDim, kIsMXSF, kIsCompressedLogits, kCleanLogits,
                               BLOCK_Q, SPLIT_KV,
                               kNumQStages, kNumKVStages, kNumSMs,
                               kNumSpecializedThreads, kNumMathThreads, qk_dtype_t, logits_dtype_t,
                               reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

// Long H8/BF16 reduction benefits from the original fully unrolled span scan.
// A separate entry preserves the default kernel symbol and codegen for other modes.
template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsMXSF, bool kIsCompressedLogits, bool kCleanLogits,
          bool kUseSchedule,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename qk_dtype_t, typename logits_dtype_t, typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_mqa_logits_unrolled(const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
                      const uint32_t logits_stride,
                      const uint32_t* cu_seq_len_k_start,
                      const uint32_t* cu_seq_len_k_end,
                      const uint32_t* schedule_meta,
                      logits_dtype_t* logits,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    const auto make_scheduler = [&](const uint32_t& sm_idx) {
        constexpr bool kRematerializeSpan = not kUseSchedule and kNumHeads == 8 and kHeadDim == 128 and
            kIsMXSF and not kIsCompressedLogits and not kCleanLogits and BLOCK_Q == 16 and SPLIT_KV == 256 and
            kNumQStages == 3 and kNumKVStages == 5 and kNumSpecializedThreads == 128 and kNumMathThreads == 256 and
            kNumMathWarpGroups == 2 and cute::is_same_v<qk_dtype_t, cutlass::float_e4m3_t> and
            cute::is_same_v<logits_dtype_t, cutlass::bfloat16_t> and cute::is_same_v<reduce_dtype_t, __nv_bfloat16>;
        return sched::SM100MQALogitsScheduler<BLOCK_Q, SPLIT_KV, kNumSMs, kUseSchedule, 16, kRematerializeSpan>(
            sm_idx, num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end, schedule_meta);
    };

    sm100_mqa_logits_core_impl<kNumHeads, kHeadDim, kIsMXSF, kIsCompressedLogits, kCleanLogits,
                               BLOCK_Q, SPLIT_KV,
                               kNumQStages, kNumKVStages, kNumSMs,
                               kNumSpecializedThreads, kNumMathThreads, qk_dtype_t, logits_dtype_t,
                               reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

#if K31_DG_PREMETA
// K3.1 PREMETA (compile-time K31_DG_PREMETA, default 0 = nothing in this block compiles and both paged entries keep the lines
// above; nothing in this package sets it). With K31_DG_PREMETA=1 the two paged FP8
// entries (DeepGEMM's 4-row form and the WQ form; non-varlen, 2D context lengths) read this SM's schedule range, its first
// request's context length and the first 32 page-table entries of its first task BEFORE the grid-dependency wait, so the three
// dependent round trips the scheduler pays after the wait overlap the predecessor.
// Same values, same schedule walk, same TMA coordinates: bitwise equal logits.
// Loads: generic ld.relaxed.gpu (never .nc / __ldg / ld.proxy::readonly / TMA), each an asm volatile with a memory clobber, so
// they stay before the wait and are served by the gpu-scope coherence point, not a stale L1 line from an earlier replay. Warp 0
// alone loads them into a shared SMeta (load_smem); the core's prologue __syncthreads publishes it to every warp.
// MEMORY-MODEL CONDITION: every writer of these bytes must be complete before this grid starts, through an edge the CUDA
// memory model credits. A host that launches the K31_DG_PREMETA=1 build must establish, for every launch path into this grid:
//  (a) the immediate predecessor executes griddepcontrol.wait, then a release fence, then launch_dependents (one thread);
//  (b) every writer of the schedule, the context lengths and the page table is ordered before that predecessor's wait: along
//      the stream, each grid in between waits before it completes or is a non-PDL launch;
//  (c) nothing rewrites those bytes until the next forward's writers, which the graph-launch boundary (captured) or stream
//      order (eager) puts after this grid.
// A captured cudaStreamWaitEvent into a PDL launch can become a programmatic edge: with an early-triggering writer as its only
// primary, the loads above can observe stale bytes, so an event join alone does not establish (a) and (b). A launch path that
// cannot be shown to satisfy (a)-(c) uses the K31_DG_PREMETA=0 build, whose loads follow the wait.
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
namespace k31_premeta {

CUTLASS_DEVICE uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// This SM's schedule range [start, end), the first request's context length and the 32 page-table entries of the first 32-page window the
// index-K producer reads for the first task (0 past the request's pages, as the scheduler returns), in SHARED memory: warp 0
// alone loads them before the grid-dependency wait (lane 0 the scalars, lane i window entry i) and stores them; the core's
// prologue __syncthreads publishes them; each warp's scheduler then reads 6 words from shared memory after the wait. Holding
// them in registers of every thread across setmaxnreg instead (every thread loading them, ld.relaxed.gpu to L2) slowed the WQ
// form's register-limited math warps.
struct SMeta {
    uint32_t start_q, start_split, end_q, end_split, context_len, page_base;
    uint32_t page_coord[32];
};
template <uint32_t kNextN, bool kIsContextLens2D, uint32_t SPLIT_KV, uint32_t PAGE_KV>
CUTLASS_DEVICE void load_smem(SMeta& s, const uint32_t& sm_idx, const uint32_t* context_lens, const uint32_t* schedule_meta,
                              const uint32_t* block_table, const uint32_t& block_table_stride, const uint32_t& num_q_tokens_total) {
    constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    if (threadIdx.x >= 32)
        return;
    const uint32_t lane = threadIdx.x;
    uint32_t sq = 0, ss = 0, eq = 0, es = 0;
    if (lane == 0) {
        sq = ld_relaxed_gpu(schedule_meta + sm_idx * 2);
        ss = ld_relaxed_gpu(schedule_meta + sm_idx * 2 + 1);
        eq = ld_relaxed_gpu(schedule_meta + sm_idx * 2 + 2);
        es = ld_relaxed_gpu(schedule_meta + sm_idx * 2 + 3);
    }
    sq = __shfl_sync(0xffffffffu, sq, 0);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const uint32_t base = (ss * kNumPagesPerSplit / 32) * 32;
    const bool done = (sq >= num_q_tokens_total) or (sq == __shfl_sync(0xffffffffu, eq, 0) and ss >= __shfl_sync(0xffffffffu, es, 0));
    uint32_t cl = 0;
    if (not done and lane == 0)
        cl = ld_relaxed_gpu(context_lens + (kIsContextLens2D ? sq + kNextN - 1 : sq / kNextN));
    cl = __shfl_sync(0xffffffffu, cl, 0);
    uint32_t coord = 0;
    if (not done and base + lane < math::ceil_div(cl, PAGE_KV))
        coord = ld_relaxed_gpu(block_table + (sq / kNextN) * static_cast<uint64_t>(block_table_stride) + base + lane);
    s.page_coord[lane] = coord;
    if (lane == 0) {
        s.start_q = sq; s.start_split = ss; s.end_q = eq; s.end_split = es; s.context_len = cl; s.page_base = base;
    }
}
// sched::SM100PagedMQALogitsScheduler (dg_include, non-varlen) with two changes: the constructor takes the schedule range and the
// first request's context length from SMeta (shared memory) instead of loading them, and get_kv_page_coord_by_page_offset returns the
// pre-loaded entry for any page of the first request's first window. Every other line is the stock scheduler's.
template <uint32_t kNextN, bool kIsContextLens2D,
          uint32_t kNumHeads, uint32_t SPLIT_KV, uint32_t PAGE_KV, uint32_t kSplitsPerChunk>
struct Scheduler {
    static constexpr bool kIsPaged = true;
    static constexpr bool kIsVarlenLayout = false;
    static constexpr bool kIsContextLens2DLayout = kIsContextLens2D;
    static constexpr uint32_t kTokensPerRequest = kNextN;
    static constexpr bool kHasPartialBlock = true;
    static constexpr uint32_t kPageKV = PAGE_KV;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;

    using Info = sched::RequestInfo<kNextN, kIsContextLens2D, false, BLOCK_Q, SPLIT_KV, PAGE_KV>;

    const uint32_t* context_lens;
    const uint32_t* block_table;
    uint32_t block_table_stride;
    uint32_t num_q_tokens_total;

    Info cur;
    uint32_t cur_kv_split_base;
    uint32_t cur_q_block_in_request;
    uint32_t end_q_token_idx, end_kv_split_idx;
    bool done;

    uint32_t cur_block_table_row;
    uint32_t cur_q_block_token_base;
    uint32_t cur_num_block_tokens;
    uint32_t cur_request_num_kv_pages;

    // K3.1: the pre-loaded window (first request's block-table row, window base; entries in shared memory)
    uint32_t pre_row, pre_base;
    const SMeta* meta;

    CUTLASS_DEVICE const uint32_t* get_indices() const { return nullptr; }

    CUTLASS_DEVICE Scheduler(const SMeta& m, const uint32_t* context_lens, const uint32_t* block_table,
                             const uint32_t& block_table_stride, const uint32_t& num_q_tokens_total) {
        this->context_lens = context_lens;
        this->block_table = block_table;
        this->block_table_stride = block_table_stride;
        this->num_q_tokens_total = num_q_tokens_total;

        end_q_token_idx = m.end_q;
        end_kv_split_idx = m.end_split;

        cur_kv_split_base = m.start_split;
        cur_q_block_in_request = 0;
        done = (m.start_q >= num_q_tokens_total) or
               (m.start_q == end_q_token_idx and m.start_split >= end_kv_split_idx);
        if (not done)
            cur = Info(m.start_q, kNextN, m.context_len);

        cur_block_table_row = 0;
        cur_q_block_token_base = 0;
        cur_num_block_tokens = 1;
        cur_request_num_kv_pages = 0;

        pre_row = m.start_q / kNextN;
        pre_base = m.page_base;
        meta = &m;
    }

    CUTLASS_DEVICE uint32_t get_cur_kv_split_upper() const {
        return (cur.q_token_start == end_q_token_idx) ? end_kv_split_idx : cur.num_kv_splits;
    }

    template <bool kIsCompressedLogits = false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_split_base, uint32_t& num_kv_splits,
                                     uint32_t* = nullptr, uint32_t* = nullptr) {
        q_block_idx = 0;
        if (done)
            return false;

        const uint32_t upper = get_cur_kv_split_upper();
        cur_block_table_row = cur.get_block_table_row();
        uint32_t q_block_token_offset, q_block_num_tokens;
        cur.get_q_block_span(cur_q_block_in_request, q_block_token_offset, q_block_num_tokens);
        cur_q_block_token_base = cur.q_token_start + q_block_token_offset;
        cur_num_block_tokens = q_block_num_tokens;
        cur_request_num_kv_pages = cur.num_kv_pages;
        kv_split_base = cur_kv_split_base;
        const uint32_t remaining = upper - cur_kv_split_base;
        num_kv_splits = (cur.num_q_blocks == 1) ? remaining
                                               : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);

        ++ cur_q_block_in_request;
        if (cur_q_block_in_request == cur.num_q_blocks) {
            cur_q_block_in_request = 0;
            cur_kv_split_base += num_kv_splits;
            if (cur_kv_split_base >= upper) {
                if (cur.q_token_start == end_q_token_idx) {
                    done = true;
                } else {
                    const uint32_t next_q_token = cur.q_token_start + cur.num_q_tokens;
                    cur_kv_split_base = 0;
                    if (next_q_token >= num_q_tokens_total)
                        done = true;
                    else {
                        cur = Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, get_indices());
                        if (cur.q_token_start == end_q_token_idx and end_kv_split_idx == 0)
                            done = true;
                    }
                }
            }
        }
        return true;
    }

    CUTLASS_DEVICE uint32_t get_num_block_tokens(const uint32_t&) const { return cur_num_block_tokens; }

    CUTLASS_DEVICE uint32_t get_q_tma_token_base(const uint32_t&) const { return cur_q_block_token_base; }

    CUTLASS_DEVICE static uint32_t get_kv_tma_offset(const uint32_t& kv_split_base, const uint32_t& kv_split_idx) {
        return (kv_split_base + kv_split_idx) * SPLIT_KV;
    }

    CUTLASS_DEVICE uint32_t get_kv_page_coord_by_page_offset(const uint32_t& page_offset) const {
        if (page_offset >= cur_request_num_kv_pages)
            return 0;
        // K3.1: the first request's first window was loaded before the wait (same bytes, shared memory)
        const uint32_t w = page_offset - pre_base;
        if (cur_block_table_row == pre_row and w < 32u)
            return meta->page_coord[w & 31u];
        const auto block_table_offset = cur_block_table_row * static_cast<uint64_t>(block_table_stride);
        return block_table[block_table_offset + page_offset];
    }

    CUTLASS_DEVICE uint32_t get_logits_row(const uint32_t&, const uint32_t& token_idx) const {
        return cur_q_block_token_base + token_idx;
    }

    CUTLASS_DEVICE uint32_t get_logits_col(const uint32_t& kv_split_base,
                                           const uint32_t& kv_split_idx,
                                           const uint32_t& math_thread_idx) const {
        return (kv_split_base + kv_split_idx) * SPLIT_KV + math_thread_idx;
    }
};

} // namespace k31_premeta
#endif

// Unified paged entry for FP8 / MXFP4 / MXFP8.
// Paged scheduler walks (Q-block, chunk) tasks.
template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsMXSF, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename qk_dtype_t, typename logits_dtype_t, typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_logits(const uint32_t num_q_tokens_total,
                            const uint32_t logits_stride, const uint32_t block_table_stride,
                            const uint32_t* context_lens, logits_dtype_t* logits,
                            const uint32_t* block_table, const uint32_t* indices,
                            const uint32_t* schedule_meta,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");

#if K31_DG_PREMETA
    // K3.1 PREMETA (see the block above): this SM's schedule, first context length and first page window, before the wait
    DG_STATIC_ASSERT(not kIsVarlen and kIsContextLens2D, "K31_DG_PREMETA: non-varlen 2D context lengths only");
    __shared__ k31_premeta::SMeta k31_pm_smem;  // published to every warp by the core's prologue __syncthreads
    k31_premeta::load_smem<kTokensPerRequest, kIsContextLens2D, SPLIT_KV, PAGE_KV>(
        k31_pm_smem, blockIdx.x, context_lens, schedule_meta, block_table, block_table_stride, num_q_tokens_total);
    const auto make_scheduler = [&](const uint32_t&) {
        return k31_premeta::Scheduler<kTokensPerRequest, kIsContextLens2D, kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk>(
            k31_pm_smem, context_lens, block_table, block_table_stride, num_q_tokens_total);
    };
#else
    const auto make_scheduler = [&](const uint32_t& sm_idx) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk>(
            sm_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };
#endif

    // Paged uses `kNumSMs = 0`; schedule meta drives the grid stride
    sm100_mqa_logits_core_impl<kNumHeads, kHeadDim, kIsMXSF, false, false,
                               BLOCK_Q, SPLIT_KV,
                               kNumQStages, kNumKVStages, 0,
                               kNumSpecializedThreads, kNumMathThreads, qk_dtype_t, logits_dtype_t,
                               reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

// K3.1 WQ form (see the header note): DeepGEMM's paged FP8 entry with BLOCK_Q = kTokensPerRequest. The paged scheduler is
// reused unchanged: its only use of the head count is BLOCK_Q = 128 / kNumHeads, so it is instantiated with 128 / Q "heads"
// (asserted); the per-SM schedule from get_paged_mqa_logits_metadata partitions (request, split) work and does not depend on
// BLOCK_Q. The instantiation unit (dg_logits.py source_wq) wraps this in an extern "C" kernel with the paged entry's arguments.
template <uint32_t kTokensPerRequest, uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumTmemStages, uint32_t kMathRowSplit = 1>
CUTLASS_DEVICE void k31_paged_mqa_logits_wq(const uint32_t num_q_tokens_total,
                                            const uint32_t logits_stride, const uint32_t block_table_stride,
                                            const uint32_t* context_lens, float* logits,
                                            const uint32_t* block_table, const uint32_t* schedule_meta,
                                            const cute::TmaDescriptor& tensor_map_q,
                                            const cute::TmaDescriptor& tensor_map_sf_q,
                                            const cute::TmaDescriptor& tensor_map_kv,
                                            const cute::TmaDescriptor& tensor_map_sf_kv,
                                            const cute::TmaDescriptor& tensor_map_weights) {
    constexpr uint32_t kNumHeads = 32, kHeadDim = 128, PAGE_KV = 64, SPLIT_KV = 256, kSplitsPerChunk = 16;
#if K31_DG_PREMETA
    // K3.1 PREMETA (see the block above): this SM's schedule, first context length and first page window, before the wait
    using scheduler_t = k31_premeta::Scheduler<kTokensPerRequest, true, 128 / kTokensPerRequest, SPLIT_KV, PAGE_KV, kSplitsPerChunk>;
    DG_STATIC_ASSERT(scheduler_t::BLOCK_Q == kTokensPerRequest and 4 < kTokensPerRequest and kTokensPerRequest <= 8,
                     "WQ form: one query block of Q = 5..8 rows per request");
    __shared__ k31_premeta::SMeta k31_pm_smem;  // published to every warp by the core's prologue __syncthreads
    k31_premeta::load_smem<kTokensPerRequest, true, SPLIT_KV, PAGE_KV>(
        k31_pm_smem, blockIdx.x, context_lens, schedule_meta, block_table, block_table_stride, num_q_tokens_total);
    const auto make_scheduler = [&](const uint32_t&) {
        return scheduler_t(k31_pm_smem, context_lens, block_table, block_table_stride, num_q_tokens_total);
    };
#else
    using scheduler_t = sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, true, false, 128 / kTokensPerRequest,
                                                            SPLIT_KV, PAGE_KV, kSplitsPerChunk>;
    DG_STATIC_ASSERT(scheduler_t::BLOCK_Q == kTokensPerRequest and 4 < kTokensPerRequest and kTokensPerRequest <= 8,
                     "WQ form: one query block of Q = 5..8 rows per request");
    const auto make_scheduler = [&](const uint32_t& sm_idx) {
        return scheduler_t(sm_idx, context_lens, schedule_meta, nullptr, block_table, block_table_stride, num_q_tokens_total);
    };
#endif
    sm100_mqa_logits_core_impl<kNumHeads, kHeadDim, false, false, false,
                               kTokensPerRequest, SPLIT_KV,
                               kNumQStages, kNumKVStages, 0,
                               128, 256 * kMathRowSplit, cutlass::float_e4m3_t, float, float,
                               decltype(make_scheduler), 2 * kMathRowSplit, kNumTmemStages, true, kMathRowSplit>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

} // namespace deep_gemm
'''

HEADERS['dg_include/deep_gemm/common/compile.cuh'] = r'''#pragma once

#include <cutlass/detail/helper_macros.hpp>

#if defined(__NVCC__) or (defined(__clang__) and defined(__CUDA__)) or defined(__CUDACC_RTC__) or defined(__CLION_IDE__)
#define DG_IN_CUDA_COMPILATION
#endif

#if defined(__NVCC__) || (defined(__clang__) and defined(__CUDA__))
#define CUTLASS_HOST_DEVICE_NOINLINE  __device__ __host__
#define CUTLASS_DEVICE_NOINLINE __device__
#elif defined(__CUDACC_RTC__)
#define CUTLASS_HOST_DEVICE_NOINLINE __device__
#define CUTLASS_DEVICE_NOINLINE __device__
#else
#define CUTLASS_HOST_DEVICE_NOINLINE
#define CUTLASS_DEVICE_NOINLINE
#endif
'''

HEADERS['dg_include/deep_gemm/common/cute_tie.cuh'] = r'''#pragma once

#include <cute/int_tuple.hpp>

namespace cute {

struct ignore_t {
    template <typename T>
    constexpr const ignore_t& operator=(T&&) const noexcept {
        return *this;
    }
};

inline constexpr ignore_t ignore{};

} // namespace cute

#define CUTE_TIE_CONCAT_IMPL(A, B) A##B
#define CUTE_TIE_CONCAT(A, B) CUTE_TIE_CONCAT_IMPL(A, B)

#define CUTE_TIE_GET_NTH_ARG(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, N, ...) N
#define CUTE_TIE_COUNT_ARGS(...) \
    CUTE_TIE_GET_NTH_ARG(__VA_ARGS__, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)

#define CUTE_TIE_OP_DECL(I, TUPLE, VAR) auto VAR = ::cute::get<I>(TUPLE)
#define CUTE_TIE_OP_ASSIGN(I, TUPLE, VAR) VAR = ::cute::get<I>(TUPLE)

#define CUTE_TIE_APPLY_OP_1(OP, T, V1) OP(0, T, V1);
#define CUTE_TIE_APPLY_OP_2(OP, T, V1, V2) OP(0, T, V1); OP(1, T, V2);
#define CUTE_TIE_APPLY_OP_3(OP, T, V1, V2, V3) OP(0, T, V1); OP(1, T, V2); OP(2, T, V3);
#define CUTE_TIE_APPLY_OP_4(OP, T, V1, V2, V3, V4) OP(0, T, V1); OP(1, T, V2); OP(2, T, V3); OP(3, T, V4);
#define CUTE_TIE_APPLY_OP_5(OP, T, V1, V2, V3, V4, V5) OP(0, T, V1); OP(1, T, V2); OP(2, T, V3); OP(3, T, V4); OP(4, T, V5);

#define CUTE_TIE_DECL(TUPLE_EXPR, ...) \
    auto&& CUTE_TIE_CONCAT(cute_tie__temp_tuple_, __LINE__) = (TUPLE_EXPR); \
    CUTE_TIE_CONCAT(CUTE_TIE_APPLY_OP_, CUTE_TIE_COUNT_ARGS(__VA_ARGS__)) ( \
        CUTE_TIE_OP_DECL, \
        CUTE_TIE_CONCAT(cute_tie__temp_tuple_, __LINE__), \
        __VA_ARGS__ \
    )

#define CUTE_TIE(TUPLE_EXPR, ...) \
    do { \
        auto&& CUTE_TIE_CONCAT(cute_tie__temp_tuple_, __LINE__) = (TUPLE_EXPR); \
        CUTE_TIE_CONCAT(CUTE_TIE_APPLY_OP_, CUTE_TIE_COUNT_ARGS(__VA_ARGS__)) ( \
            CUTE_TIE_OP_ASSIGN, \
            CUTE_TIE_CONCAT(cute_tie__temp_tuple_, __LINE__), \
            __VA_ARGS__ \
        ); \
    } while (0)
'''

HEADERS['dg_include/deep_gemm/common/exception.cuh'] = r'''#pragma once

#include <cuda/std/cstdint>
#include <deep_gemm/common/compile.cuh>

#ifdef __CLION_IDE__

CUTLASS_HOST_DEVICE void host_device_printf(const char* format, ...) {
    asm volatile("trap;");
}

#define printf host_device_printf
#endif

#ifndef DG_DEVICE_ASSERT
#define DG_DEVICE_ASSERT(cond) \
do { \
    if (not (cond)) { \
        printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
        asm("trap;"); \
    } \
} while (0)
#endif

#ifndef DG_TRAP_ONLY_DEVICE_ASSERT
#define DG_TRAP_ONLY_DEVICE_ASSERT(cond) \
do { \
    if (not (cond)) \
        asm("trap;"); \
} while (0)
#endif

#ifndef DG_STATIC_ASSERT
#define DG_STATIC_ASSERT(cond, ...) static_assert(cond, __VA_ARGS__)
#endif

#ifndef DG_UNIFIED_ASSERT
#ifdef DG_IN_CUDA_COMPILATION
#define DG_UNIFIED_ASSERT(cond) DG_DEVICE_ASSERT(cond)
#else
#define DG_UNIFIED_ASSERT(cond) DG_HOST_ASSERT(cond)
#endif
#endif
'''

HEADERS['dg_include/deep_gemm/common/math.cuh'] = r'''#pragma once

#include <cute/numeric/math.hpp>
#include <cuda/std/cstdint>
#include <cuda_fp8.h>
#include <cutlass/numeric_types.h>
#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::math {

/// Pointer operations
template <typename dtype_t = void>
CUTLASS_HOST_DEVICE dtype_t* advance_ptr(void* ptr, const uint64_t num_bytes) {
    return reinterpret_cast<dtype_t*>(static_cast<uint8_t*>(ptr) + num_bytes);
}

/// Math functions
template <typename T>
CUTLASS_HOST_DEVICE T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T, bool kDoCeilAlignment = true>
CUTLASS_HOST_DEVICE T align(T a, T b) {
    return (kDoCeilAlignment ? ceil_div(a, b) : (a / b)) * b;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_align(T a, T b) {
    return constexpr_ceil_div(a, b) * b;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_gcd(T a, T b) {
    return b == 0 ? a : constexpr_gcd(b, a % b);
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_min(T a, T b) {
    return a < b ? a : b;
}

template <typename T>
CUTLASS_DEVICE void swap(T& a, T& b) {
    T temp = a;
    a = b;
    b = temp;
}

#ifdef DG_IN_CUDA_COMPILATION
CUTLASS_DEVICE float2 fma2(const float2& a, const float2& b, const float2& c) {
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)
    return __ffma2_rn(a, b, c);
#else
    return make_float2(
        __fmaf_rn(a.x, b.x, c.x),
        __fmaf_rn(a.y, b.y, c.y)
    );
#endif
}

CUTLASS_HOST_DEVICE float fast_rcp(const float& x) {
    float ret;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(ret) : "f"(x));
    return ret;
}

/// Casting
template <typename old_t>
CUTLASS_DEVICE nv_bfloat162 cast_into_bf16x2(old_t& x, old_t& y) {
    return __float22bfloat162_rn({*reinterpret_cast<float*>(&x), *reinterpret_cast<float*>(&y)});
}

template <typename old_t>
CUTLASS_DEVICE int cast_into_bf16_and_pack(old_t& x, old_t& y) {
    auto bf16x2 = cast_into_bf16x2(x, y);
    return *reinterpret_cast<int*>(&bf16x2);
}

/// Packed BF16 quantization
// Tree-reduce the amax of packed BF16 pairs (HMNMX2)
template <uint32_t kNumPacked>
CUTLASS_DEVICE nv_bfloat16 get_packed_bf16_amax(const nv_bfloat162 (&values)[kNumPacked]) {
    DG_STATIC_ASSERT(kNumPacked >= 2 and (kNumPacked & (kNumPacked - 1)) == 0,
                     "The tree requires a power-of-two size");
    nv_bfloat162 tree[kNumPacked / 2];
    #pragma unroll
    for (uint32_t i = 0; i < kNumPacked / 2; ++ i)
        tree[i] = __hmax2(__habs2(values[i]), __habs2(values[i + kNumPacked / 2]));
    #pragma unroll
    for (uint32_t stride = kNumPacked / 4; stride > 0; stride /= 2) {
        #pragma unroll
        for (uint32_t i = 0; i < stride; ++ i)
            tree[i] = __hmax2(tree[i], tree[i + stride]);
    }
    return __hmax(tree[0].x, tree[0].y);
}

// Scale two BF16 pairs by power-of-two BF16 sf_invs (exact) and pack into four FP8 bytes
CUTLASS_DEVICE uint32_t scale_bf16x2_into_fp8x4(const nv_bfloat162& lower, const nv_bfloat162& upper,
                                                const nv_bfloat162& sf_inv_lower, const nv_bfloat162& sf_inv_upper) {
    return __nv_fp8x4_e4m3(__hmul2(lower, sf_inv_lower), __hmul2(upper, sf_inv_upper)).__x;
}

// Select a power-of-two UE8M0 SF mapping `amax` into the finite range of `quant_dtype_t`:
// the carry of the integer addition performs the exponent ceiling (carry iff the amax
// mantissa exceeds the max finite value's mantissa)
template <typename quant_dtype_t = cutlass::float_e4m3_t, typename dtype_t>
CUTLASS_DEVICE uint32_t get_ue8m0_sf_exp(const dtype_t& amax) {
    constexpr bool kIsFP32 = cute::is_same_v<dtype_t, float>;
    DG_STATIC_ASSERT((kIsFP32 or cute::is_same_v<dtype_t, nv_bfloat16>), "The input type must be FP32 or BF16");
    DG_STATIC_ASSERT((cute::is_same_v<quant_dtype_t, cutlass::float_e4m3_t> or cute::is_same_v<quant_dtype_t, cutlass::float_e2m1_t>),
                     "The quantized type must be E4M3 or E2M1");
    constexpr bool kIsFP8 = cute::is_same_v<quant_dtype_t, cutlass::float_e4m3_t>;
    constexpr uint32_t kMantissaBits = kIsFP32 ? 23 : 7;
    constexpr uint32_t kMantissaMask = (1u << kMantissaBits) - 1;
    constexpr uint32_t kQuantMaxMantissa = (kIsFP8 ? 0x60u : 0x40u) << (kMantissaBits - 7);   // mantissa(1.75) or mantissa(1.5)
    constexpr uint32_t kQuantMaxExponent = kIsFP8 ? 8 : 2;                                    // 448 = 1.75 * 2 ^ 8, 6 = 1.5 * 2 ^ 2
    // The exponent floors match the per-token cast kernel's amax clamps:
    // `max(amax, 1e-4)` for E4M3 (2 ^ -22), `max(amax, 6 * 2 ^ -126)` for E2M1 (2 ^ -126)
    constexpr uint32_t kMinSFExponent = kIsFP8 ? 105 : 1;
    uint32_t amax_bits;
    if constexpr (kIsFP32)
        amax_bits = __float_as_uint(amax);
    else
        amax_bits = __bfloat16_as_ushort(amax);
    const auto rounded_exp = (amax_bits + kMantissaMask - kQuantMaxMantissa) >> kMantissaBits;
    return cute::max(rounded_exp, kMinSFExponent + kQuantMaxExponent) - kQuantMaxExponent;
}

// The `dtype_t` sf_inv of a UE8M0 SF exponent (reciprocal biased exponents sum to 254):
// a power of two, exact in both output formats
template <typename dtype_t>
CUTLASS_DEVICE auto get_ue8m0_sf_inv(const uint32_t& sf_exp) {
    if constexpr (cute::is_same_v<dtype_t, float>) {
        return __uint_as_float((254u - sf_exp) << 23);
    } else {
        DG_STATIC_ASSERT((cute::is_same_v<dtype_t, nv_bfloat16>), "The output type must be FP32 or BF16");
        return __ushort_as_bfloat16((254u - sf_exp) << 7);
    }
}

CUTLASS_DEVICE float fast_pow2(const int& x) {
    uint32_t bits_x = (x + 127) << 23;
    return *reinterpret_cast<float*>(&bits_x);
}

CUTLASS_DEVICE int fast_log2_ceil(float x) {
    const auto bits = *reinterpret_cast<uint32_t*>(&x);
    const auto exp = bits >> 23;
    const auto man = bits & ((1 << 23) - 1);
    return exp - 127 + (man != 0);
}

template <bool kUseUE8M0 = true>
CUTLASS_DEVICE void get_e4m3_sf_and_sf_inv(const float2& amax, float2& sf, float2& sf_inv) {
    DG_STATIC_ASSERT(kUseUE8M0, "Must use UE8M0");
    const float2 finfo_factor = {1.0 / 448.0, 1.0 / 448.0};
    const auto scaled = __fmul2_rn(amax, finfo_factor);
    const auto exp_x = fast_log2_ceil(scaled.x);
    const auto exp_y = fast_log2_ceil(scaled.y);
    sf.x = fast_pow2(exp_x), sf_inv.x = fast_pow2(-exp_x);
    sf.y = fast_pow2(exp_y), sf_inv.y = fast_pow2(-exp_y);
}

// E2M1 (FP4) variant: divisor is finfo_max=6 instead of 448. Same UE8M0
// SF protocol; only the per-element clipping range and dtype differ.
// 1/6 = 0x3E2AAAAB exactly in FP32 RN.
template <bool kUseUE8M0 = true>
CUTLASS_DEVICE void get_e2m1_sf_and_sf_inv(const float2& amax, float2& sf, float2& sf_inv) {
    DG_STATIC_ASSERT(kUseUE8M0, "Must use UE8M0");
    const float2 finfo_factor = {1.0f / 6.0f, 1.0f / 6.0f};
    const auto scaled = __fmul2_rn(amax, finfo_factor);
    const auto exp_x = fast_log2_ceil(scaled.x);
    const auto exp_y = fast_log2_ceil(scaled.y);
    sf.x = fast_pow2(exp_x), sf_inv.x = fast_pow2(-exp_x);
    sf.y = fast_pow2(exp_y), sf_inv.y = fast_pow2(-exp_y);
}

CUTLASS_DEVICE void get_nvfp4_sf_and_sf_inv(const float2& amax, float2& sf, float2& sf_inv, uint2& sf_bits) {
    constexpr float kInvMax = 1.0f / 6.0f;
    const __nv_fp8_e4m3 qx(amax.x * kInvMax), qy(amax.y * kInvMax);
    sf_bits = {qx.__x, qy.__x};
    sf = {static_cast<float>(qx), static_cast<float>(qy)};
    sf_inv.x = sf.x > 0.0f ? __frcp_rn(sf.x) : 0.0f;
    sf_inv.y = sf.y > 0.0f ? __frcp_rn(sf.y) : 0.0f;
}

// Built with `__frcp_rn`, so a lookup is bit-identical to computing the reciprocal.
constexpr uint32_t kNumNVFP4SFInvLutEntries = 256;

CUTLASS_DEVICE void init_nvfp4_sf_inv_lut(float* lut, const uint32_t& lane_idx) {
    #pragma unroll
    for (uint32_t b = lane_idx; b < kNumNVFP4SFInvLutEntries; b += 32) {
        __nv_fp8_e4m3 q;
        q.__x = static_cast<__nv_fp8_storage_t>(b);
        const float sf = static_cast<float>(q);
        lut[b] = sf > 0.0f ? __frcp_rn(sf) : 0.0f;
    }
}

CUTLASS_DEVICE void get_nvfp4_sf_inv_from_lut(const float2& amax, const float* lut,
                                              float2& sf_inv, uint2& sf_bits) {
    constexpr float kInvMax = 1.0f / 6.0f;
    const __nv_fp8_e4m3 qx(amax.x * kInvMax), qy(amax.y * kInvMax);
    sf_bits = {qx.__x, qy.__x};
    sf_inv = {lut[qx.__x], lut[qy.__x]};
}

CUTLASS_DEVICE uint32_t cast_into_e2m1x2_pairs(const float2& lower, const float2& upper) {
    uint32_t packed;
    asm volatile(
        "{\n\t"
        ".reg .b8 byte0;\n\t"
        ".reg .b8 byte1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %3, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %2;\n\t"
        "mov.b32 %0, {byte0, byte1, byte0, byte1};\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(lower.x), "f"(lower.y), "f"(upper.x), "f"(upper.y));
    return packed;
}

// Pack two FP32 values into one FP4 (E2M1) byte: lower nibble = a, upper = b.
// Matches PTX `cvt.rn.satfinite.e2m1x2.f32 d, b, a` (b → upper, a → lower).
CUTLASS_DEVICE uint32_t cvt_pack_f32_to_e2m1x2(const float& a, const float& b) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.u32.u8 %0, byte0;\n"
        "}"
        : "=r"(out) : "f"(a), "f"(b));
    return out;
}

// Pack four FP32 values into one uint16 (FP4 nibbles, 4 elements / 2 bytes).
// Layout: bits[0:4]=a, [4:8]=b, [8:12]=c, [12:16]=d. Compatible with
// `cvt.rn.satfinite.e2m1x2.f32` whose output is "low nibble = first arg".
CUTLASS_DEVICE uint32_t cvt_pack_f32x4_to_e2m1x4(
        const float& a, const float& b, const float& c, const float& d) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        ".reg .b16 hword;\n"
        "mov.b16 hword, {byte0, byte1};\n"
        "cvt.u32.u16 %0, hword;\n"
        "}"
        : "=r"(out) : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

/// Reduction
template <typename T>
CUTLASS_DEVICE T warp_inclusive_sum(T value, const uint32_t lane_idx) {
    #pragma unroll
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const T synced = __shfl_up_sync(0xffffffff, value, offset);
        if (lane_idx >= offset)
            value += synced;
    }
    return value;
}

// Block-wide prefix sum. Synchronize the block before reusing `warp_sums`.
template <uint32_t kNumThreads, typename T>
CUTLASS_DEVICE T cta_exclusive_sum(const T value, T* warp_sums, T& total) {
    constexpr uint32_t kNumWarps = kNumThreads / 32;
    DG_STATIC_ASSERT(kNumThreads >= 32 and kNumThreads % 32 == 0 and kNumWarps <= 32, "Invalid CTA scan shape");

    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const T lane_sum = warp_inclusive_sum(value, lane_idx);
    if (lane_idx == 31)
        warp_sums[warp_idx] = lane_sum;
    __syncthreads();

    const T warp_total = lane_idx < kNumWarps ? warp_sums[lane_idx] : 0;
    const T warp_sum = warp_inclusive_sum(warp_total, lane_idx);
    total = ptx::exchange(warp_sum, kNumWarps - 1);
    return lane_sum - value + ptx::exchange(warp_sum - warp_total, warp_idx);
}

template <uint32_t kNumThreads, typename T>
CUTLASS_DEVICE T cta_exclusive_sum(const T value, T* warp_sums) {
    T total;
    return cta_exclusive_sum<kNumThreads>(value, warp_sums, total);
}

// Operation functors
// NOTES: `fmaxf`/`fminf` lower to single `FMNMX` instructions; the generic float ternaries
//        cannot (mismatched NaN semantics) and lower to `FSETP + FSEL` pairs instead,
//        doubling both the instruction count and the dependency chain latency
template <typename T> struct ReduceSum { CUTLASS_DEVICE T operator()(T a, T b) const { return a + b; } };
template <typename T> struct ReduceMax { CUTLASS_DEVICE T operator()(T a, T b) const { return a > b ? a : b; } };
template <typename T> struct ReduceMin { CUTLASS_DEVICE T operator()(T a, T b) const { return a < b ? a : b; } };
template <> struct ReduceMax<float> { CUTLASS_DEVICE float operator()(float a, float b) const { return fmaxf(a, b); } };
template <> struct ReduceMin<float> { CUTLASS_DEVICE float operator()(float a, float b) const { return fminf(a, b); } };
template <> struct ReduceMax<nv_bfloat16> { CUTLASS_DEVICE nv_bfloat16 operator()(nv_bfloat16 a, nv_bfloat16 b) const { return __hmax(a, b); } };
template <> struct ReduceMax<nv_bfloat162> { CUTLASS_DEVICE nv_bfloat162 operator()(nv_bfloat162 a, nv_bfloat162 b) const { return __hmax2(a, b); } };
template <typename T> struct ReduceAnd { CUTLASS_DEVICE T operator()(T a, T b) const { return a & b; } };
template <typename T> struct ReduceOr  { CUTLASS_DEVICE T operator()(T a, T b) const { return a | b; } };

// Unified reduction function
template <uint32_t kNumLanesPerGroup, bool kIntergroupReduce, typename T, typename Op>
CUTLASS_DEVICE T warp_reduce(T value, Op op) {
    DG_STATIC_ASSERT(kNumLanesPerGroup == 32 or kNumLanesPerGroup == 16 or kNumLanesPerGroup == 8 or
                     kNumLanesPerGroup ==  4 or kNumLanesPerGroup == 2  or kNumLanesPerGroup == 1,
                     "Invalid number of lanes");
    constexpr uint32_t mask = 0xffffffff;
    if constexpr (kIntergroupReduce) {
        if constexpr (kNumLanesPerGroup <=  1) value = op(value, __shfl_xor_sync(mask, value,  1));
        if constexpr (kNumLanesPerGroup <=  2) value = op(value, __shfl_xor_sync(mask, value,  2));
        if constexpr (kNumLanesPerGroup <=  4) value = op(value, __shfl_xor_sync(mask, value,  4));
        if constexpr (kNumLanesPerGroup <=  8) value = op(value, __shfl_xor_sync(mask, value,  8));
        if constexpr (kNumLanesPerGroup <= 16) value = op(value, __shfl_xor_sync(mask, value, 16));
    } else {
        if constexpr (kNumLanesPerGroup >= 32) value = op(value, __shfl_xor_sync(mask, value, 16));
        if constexpr (kNumLanesPerGroup >= 16) value = op(value, __shfl_xor_sync(mask, value,  8));
        if constexpr (kNumLanesPerGroup >=  8) value = op(value, __shfl_xor_sync(mask, value,  4));
        if constexpr (kNumLanesPerGroup >=  4) value = op(value, __shfl_xor_sync(mask, value,  2));
        if constexpr (kNumLanesPerGroup >=  2) value = op(value, __shfl_xor_sync(mask, value,  1));
    }
    return value;
}

// Convenience aliases
template <uint32_t kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
CUTLASS_DEVICE T warp_reduce_sum(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceSum<T>{});
}

template <uint32_t kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
CUTLASS_DEVICE T warp_reduce_max(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceMax<T>{});
}

#endif

} // namespace deep_gemm
'''

HEADERS['dg_include/deep_gemm/common/packing.cuh'] = r'''#pragma once

#include <cute/util/type_traits.hpp>
#include <cutlass/float_subbyte.h>

namespace deep_gemm {

template <typename dtype_t>
constexpr CUTLASS_HOST_DEVICE uint32_t get_smem_pack_factor() {
    // Packed FP4 stores two logical elements per byte in shared memory.
    return cute::is_same_v<dtype_t, cutlass::float_e2m1_t> ? 2 : 1;
}

} // namespace deep_gemm
'''

HEADERS['dg_include/deep_gemm/common/ring_pipeline.cuh'] = r'''#pragma once

#include <cstdint>

#include <cutlass/cutlass.h>

#include <cute/container/tuple.hpp>

#include <deep_gemm/common/exception.cuh>

namespace deep_gemm {

template <uint32_t kNumStages>
struct RingPipeline {
    DG_STATIC_ASSERT(kNumStages > 0, "Ring pipeline must contain at least one stage");

    uint32_t stage_idx = 0;
    uint32_t phase = 0;

    // Callers advance by at most one full ring, so the phase toggles at most once.
    CUTLASS_DEVICE cute::tuple<uint32_t, uint32_t> advance(const uint32_t step = 1) {
        const uint32_t current_stage_idx = stage_idx;
        const uint32_t current_phase = phase;
        const uint32_t next_stage_idx = stage_idx + step;
        // Modulo and division by a power of two lower to bit operations.
        if constexpr ((kNumStages & (kNumStages - 1)) == 0) {
            stage_idx = next_stage_idx % kNumStages;
            phase ^= next_stage_idx / kNumStages;
        } else {
            stage_idx = next_stage_idx;
            if (stage_idx >= kNumStages) {
                stage_idx -= kNumStages;
                phase ^= 1u;
            }
        }
        return cute::tuple<uint32_t, uint32_t>(current_stage_idx, current_phase);
    }
};

} // namespace deep_gemm
'''

HEADERS['dg_include/deep_gemm/common/tma_copy.cuh'] = r'''#pragma once

#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/packing.cuh>

namespace deep_gemm::tma {

template <uint32_t BLOCK_INNER, uint32_t kSwizzleMode, uint32_t kPackFactor, typename dtype_t>
constexpr uint32_t get_inner_block_atom_size() {
    return kSwizzleMode == 0 ? BLOCK_INNER / kPackFactor : kSwizzleMode / sizeof(dtype_t);
}

template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode,
          typename dtype_t, bool kIs3DTMA = false,
          uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL)>
CUTLASS_DEVICE void
copy(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     dtype_t* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1, const uint32_t& batch_idx = 0,
     const uint64_t& cache_hint = kCacheHint) {
    DG_STATIC_ASSERT(static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL) ==
                     static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL), "Invalid cache hint");
    constexpr uint32_t kPackFactor = get_smem_pack_factor<dtype_t>();
    // NOTES: for sub-byte packed types, the SMEM atom stride stays in
    //        bytes (`sizeof(dtype_t) == 1`), while the GMEM index and loop count run over logical elements
    DG_STATIC_ASSERT(kPackFactor == 1 or sizeof(dtype_t) == 1, "Packing expects a 1-byte storage type");
    constexpr uint32_t BLOCK_INNER_ATOM_STORAGE = get_inner_block_atom_size<BLOCK_INNER, kSwizzleMode, kPackFactor, dtype_t>();
    constexpr uint32_t BLOCK_INNER_ATOM_LOGICAL = BLOCK_INNER_ATOM_STORAGE * kPackFactor;
    DG_STATIC_ASSERT(BLOCK_INNER % BLOCK_INNER_ATOM_LOGICAL == 0, "TMA inner block must contain whole atoms");

    if constexpr (not kIs3DTMA) {
        if (num_tma_multicast == 1) {
            #pragma unroll
            for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                cute::SM90_TMA_LOAD_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                             cache_hint,
                                             smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                             inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx);
            }
        } else {
            #if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
                // 2-CTA function will send signals to the leader CTA only
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                    cute::SM100_TMA_2SM_LOAD_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                      cache_hint,
                                                      smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                                      inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx);
                }
            #elif (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
                if (cute::block_rank_in_cluster() == 0) {
                    #pragma unroll
                    for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                        cute::SM90_TMA_LOAD_MULTICAST_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                               (1 << num_tma_multicast) - 1, cache_hint,
                                                               smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                                               inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx);
                    }
                }
            #endif
        }
    } else {
        if (num_tma_multicast == 1) {
            #pragma unroll
            for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                cute::SM90_TMA_LOAD_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                            static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                            smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                            inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx, batch_idx);
            }
        } else {
            #if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
                // 2-CTA function will send signals to the leader CTA only
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                    cute::SM100_TMA_2SM_LOAD_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                      static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                                      smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                                      inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx, batch_idx);
                }
            #elif (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
                if (cute::block_rank_in_cluster() == 0) {
                    #pragma unroll
                    for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                        cute::SM90_TMA_LOAD_MULTICAST_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                               (1 << num_tma_multicast) - 1, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                               smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                                               inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_idx, batch_idx);
                    }
                }
            #endif
        }
    }
}

} // namespace deep_gemm::tma
'''

HEADERS['dg_include/deep_gemm/common/types.cuh'] = r'''#pragma once

#include <cute/arch/mma_sm100_desc.hpp>

namespace deep_gemm {

enum class MmaKind {
    BF16        = 0,
    MXFP8FP4    = 1,
    MXFP4       = 2,
    MXF4        = MXFP4,
    NVFP4       = 3,
};

constexpr CUTLASS_HOST_DEVICE int get_element_size(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::BF16:     return 2;
        case MmaKind::MXFP8FP4: return 1;
        case MmaKind::MXFP4:    return 1;
        case MmaKind::NVFP4:    return 1;
        default: return 0;
    }
}

constexpr CUTLASS_HOST_DEVICE int get_element_bits(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::BF16:     return 16;
        case MmaKind::MXFP8FP4: return 8;
        case MmaKind::MXFP4:    return 4;
        case MmaKind::NVFP4:    return 4;
        default: return 0;
    }
}

constexpr CUTLASS_HOST_DEVICE int get_sf_gran_k(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::MXFP8FP4: return 32;
        case MmaKind::MXFP4:    return 32;
        case MmaKind::NVFP4:    return 16;
        default: return 0;
    }
}

enum class GemmType {
    Normal                              = 0,
    MGroupedContiguous                  = 1,
    MGroupedMasked                      = 2,
    KGroupedContiguous                  = 3,
    Batched                             = 4,
    MGroupedContiguousWithPsumLayout    = 5,
    KGroupedContiguousWithPsumLayout    = 6,
};

constexpr CUTLASS_HOST_DEVICE bool is_m_grouped_contiguous(const GemmType& gemm_type) {
    switch (gemm_type) {
        case GemmType::MGroupedContiguous:                  return true;
        case GemmType::MGroupedContiguousWithPsumLayout:    return true;
        default: return false;
    }
}

constexpr CUTLASS_HOST_DEVICE bool is_k_grouped_contiguous(const GemmType& gemm_type) {
    switch (gemm_type) {
        case GemmType::KGroupedContiguous:                  return true;
        case GemmType::KGroupedContiguousWithPsumLayout:    return true;
        default: return false;
    }
}

enum class KernelType {
    Kernel1D1D = 0,
    Kernel1D2D = 1,
    KernelNoSF = 2
};

// Host-visible runtime state of the `epilogue::transform` operators, which derive from
// this struct without adding members, so the host fully determines the operator on launch.
// Only the fields consumed by the selected epilogue type are meaningful
struct EpilogueArgs {
    uint32_t* sfd = nullptr;
    uint32_t sfd_stride = 0;
    uint32_t shape_m = 0, shape_n = 0;
    float alpha = 1.0f;
};

} // namespace deep_gemm
'''

HEADERS['dg_include/deep_gemm/common/utils.cuh'] = r'''#pragma once

#include <utility>

#include <cuda/std/cstdint>

#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::utils {

template <typename FuncT>
struct PatternVisitor {
    FuncT func;

    CUTLASS_HOST_DEVICE
    explicit PatternVisitor(FuncT&& func): func(std::forward<FuncT>(func)) {}

    CUTLASS_HOST_DEVICE
    auto operator [](const uint32_t& i) const {
        return func(i);
    }
};

template <uint32_t kNumValid, uint32_t... kIdx, typename FuncT>
CUTLASS_DEVICE void for_each_static_until(std::integer_sequence<uint32_t, kIdx...>,
                                          FuncT&& func) {
    ((kIdx < kNumValid ? func.template operator()<kIdx>() : void()), ...);
}

template <uint32_t... kIdx, typename FuncT>
CUTLASS_DEVICE void for_each_static_prefix(std::integer_sequence<uint32_t, kIdx...>,
                                           const uint32_t& num_valid,
                                           FuncT&& func) {
    using seq_t = std::integer_sequence<uint32_t, kIdx...>;
    constexpr uint32_t kNumIndices = sizeof...(kIdx);
    if constexpr (kNumIndices <= 4) {
        switch (num_valid) {
            case 0: break;
            case 1: for_each_static_until<1>(seq_t(), func); break;
            case 2: for_each_static_until<2>(seq_t(), func); break;
            case 3: for_each_static_until<3>(seq_t(), func); break;
            default: for_each_static_until<kNumIndices>(seq_t(), func); break;
        }
    } else {
        ((kIdx < num_valid ? func.template operator()<kIdx>() : void()), ...);
    }
}

template <uint32_t kNumBytes>
struct Vectorized {
    static auto zeros() {
        // TODO: add `ulonglong4` for SM100 once `__ldg` support this
        if constexpr (kNumBytes > 0 and kNumBytes % 16 == 0) {
            return make_uint4(0, 0, 0, 0);
        } else if constexpr (kNumBytes > 0 and kNumBytes % 8 == 0) {
            return make_uint2(0, 0);
        } else if constexpr (kNumBytes > 0 and kNumBytes % 4 == 0) {
            return 0;
        } else {
            DG_STATIC_ASSERT(kNumBytes > 0 and kNumBytes % 4 == 0, "Invalid vectorization");
        }
    }

    using vec_t = decltype(zeros());
};

template <uint32_t kNumCols>
CUTLASS_DEVICE constexpr uint32_t get_num_aligned_tmem_cols() {
    DG_STATIC_ASSERT(kNumCols <= 512, "Too many tensor memory columns");
    if constexpr (kNumCols <=  32) return  32;
    if constexpr (kNumCols <=  64) return  64;
    if constexpr (kNumCols <= 128) return 128;
    if constexpr (kNumCols <= 256) return 256;
    return 512;
}

} // namespace deep_gemm::utils
'''

HEADERS['dg_include/deep_gemm/epilogue/clean_logits.cuh'] = r'''#pragma once

#include <cute/util/type_traits.hpp>

#include <deep_gemm/common/math.cuh>

namespace deep_gemm::epilogue {

// Warp-cooperative `-inf` filler for out-of-coverage logits columns.
// The aligned interior of `[start_col, end_col)` is filled with 16-byte vectorized
// stores, while the misaligned head/tail (and too-short ranges) fall back to scalar stores.
// `kNumLanes` cooperating lanes may span multiple warps; `lane_idx` must be in `[0, kNumLanes)`.
template <typename logits_dtype_t, uint32_t kNumLanes = 32>
struct LogitsCleaner {
    static constexpr uint32_t kNumElemsPerInt4 = static_cast<uint32_t>(sizeof(int4) / sizeof(logits_dtype_t));

    logits_dtype_t neg_inf;
    int4 neg_inf_int4;
    uint32_t lane_idx;

    CUTLASS_DEVICE explicit LogitsCleaner(const uint32_t& lane_idx): lane_idx(lane_idx) {
        neg_inf = -cute::numeric_limits<logits_dtype_t>::infinity();
        const auto neg_inf_elems = reinterpret_cast<logits_dtype_t*>(&neg_inf_int4);
        #pragma unroll
        for (uint32_t i = 0; i < kNumElemsPerInt4; ++ i)
            neg_inf_elems[i] = neg_inf;
    }

    CUTLASS_DEVICE void fill_row(logits_dtype_t* row, const uint32_t& start_col, const uint32_t& end_col) const {
        const auto aligned_start = math::align(start_col, kNumElemsPerInt4);
        const auto aligned_end = math::align<uint32_t, false>(end_col, kNumElemsPerInt4);
        if (aligned_start >= aligned_end) {
            for (uint32_t j = start_col + lane_idx; j < end_col; j += kNumLanes)
                row[j] = neg_inf;
            __syncwarp();
            return;
        }
        for (uint32_t j = start_col + lane_idx; j < aligned_start; j += kNumLanes)
            row[j] = neg_inf;
        for (uint32_t j = aligned_end + lane_idx; j < end_col; j += kNumLanes)
            row[j] = neg_inf;
        __syncwarp();
        for (uint32_t j = aligned_start + lane_idx * kNumElemsPerInt4; j < aligned_end; j += kNumLanes * kNumElemsPerInt4)
            *reinterpret_cast<int4*>(row + j) = neg_inf_int4;
        __syncwarp();
    }
};

} // namespace deep_gemm::epilogue
'''

HEADERS['dg_include/deep_gemm/layout/mqa_logits.cuh'] = r'''#pragma once

#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm::layout {

template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsMXSF,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumTmemStages,
          typename qk_dtype_t, typename reduce_dtype_t = float>
struct MQALogitsSharedStorage {
    static constexpr bool kIsFP4 = cute::is_same_v<qk_dtype_t, cutlass::float_e2m1_t>;

    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using sf_dtype_t = cute::conditional_t<kIsMXSF, uint32_t, float>;

    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t kQKBytesPerElem = sizeof(qk_dtype_t);
    static constexpr uint32_t kNumQKBytesPerToken = kIsFP4 ? (kHeadDim / 2) : kHeadDim;
    static constexpr uint32_t BLOCK_QH = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_N = math::constexpr_align(BLOCK_QH, 8u);
    // Align to one 8-row Q/K swizzle tile: FP4 uses head_dim / 2 bytes, FP8 use head_dim bytes per token
    static constexpr uint32_t kSwizzleAlignment = 8 * kNumQKBytesPerToken;
    static constexpr uint32_t kNumSFQ = math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumSFKV = math::constexpr_align(SPLIT_KV, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumQBytesPerStage = UMMA_N * kNumQKBytesPerToken;
    static constexpr uint32_t kNumKVBytesPerStage = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t kNumQElementsPerStage = kNumQBytesPerStage / kQKBytesPerElem;
    static constexpr uint32_t kNumKVElementsPerStage = kNumKVBytesPerStage / kQKBytesPerElem;
    // MX SF formats store per-block scale factors; FP8 stores one per-KV scale and no Q scale
    static constexpr uint32_t kNumScaleQ = kIsMXSF ? kNumSFQ : 1;
    static constexpr uint32_t kNumScaleKV = kIsMXSF ? kNumSFKV : SPLIT_KV;
    // TMA destinations in shared memory must be 128-byte aligned.
    static constexpr uint32_t kTmaAlignment = 128;
    static constexpr uint32_t kNumWeightBytesPerRow = math::constexpr_align(
        kNumHeads * static_cast<uint32_t>(sizeof(reduce_dtype_t)), 16u);
    static constexpr uint32_t kNumWeightElementsPerRow =
        kNumWeightBytesPerRow / static_cast<uint32_t>(sizeof(reduce_dtype_t));
    static constexpr uint32_t kNumWeightBytesPerStage = math::constexpr_align(
        BLOCK_Q * kNumWeightBytesPerRow, kTmaAlignment);
    static constexpr uint32_t kNumWeightElementsPerStage =
        kNumWeightBytesPerStage / static_cast<uint32_t>(sizeof(reduce_dtype_t));

    DG_STATIC_ASSERT(kNumQBytesPerStage % kSwizzleAlignment == 0, "Unaligned TMA swizzling");
    DG_STATIC_ASSERT(kNumKVBytesPerStage % kSwizzleAlignment == 0, "Unaligned TMA swizzling");
    DG_STATIC_ASSERT(kSwizzleAlignment % 128 == 0, "TMA destination must be 128-byte aligned");
    DG_STATIC_ASSERT(kTmaAlignment % 128 == 0, "TMA destination must be 128-byte aligned");
    DG_STATIC_ASSERT(kNumWeightBytesPerStage % kTmaAlignment == 0, "Unaligned weight TMA stage");

    alignas(kSwizzleAlignment) qk_dtype_t smem_q[kNumQStages][kNumQElementsPerStage];
    alignas(kSwizzleAlignment) qk_dtype_t smem_kv[kNumKVStages][kNumKVElementsPerStage];
    alignas(kTmaAlignment) sf_dtype_t smem_sf_q[kNumQStages][kNumScaleQ];
    alignas(kTmaAlignment) sf_dtype_t smem_sf_kv[kNumKVStages][kNumScaleKV];
    alignas(kTmaAlignment) reduce_dtype_t smem_weights[kNumQStages][kNumWeightElementsPerStage];
    // Barriers require 8-byte alignment, already guaranteed by the preceding TMA-aligned arrays.
    Barrier full_q_barriers[kNumQStages];
    Barrier empty_q_barriers[kNumQStages];
    Barrier full_kv_barriers[kNumKVStages];
    Barrier empty_kv_barriers[kNumKVStages];
    Barrier full_tmem_barriers[kNumTmemStages];
    Barrier empty_tmem_barriers[kNumTmemStages];
    uint32_t tmem_ptr_in_smem;
};

} // namespace deep_gemm::layout
'''

HEADERS['dg_include/deep_gemm/mma/sm100.cuh'] = r'''#pragma once

#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/arch/mma_sm100_umma.hpp>

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/tma_copy.cuh>

namespace deep_gemm::mma::sm100 {

/// Shared memory descriptor
CUTLASS_DEVICE
cute::UMMA::SmemDescriptor make_smem_desc(cute::UMMA::LayoutType layout, void* smem_ptr,
                                          const uint32_t& stride_byte_offset, const uint32_t& leading_byte_offset) {
    cute::UMMA::SmemDescriptor desc;

    // Set the version for SM100
    desc.version_ = 1;

    // Legacy mode
    desc.lbo_mode_ = 0;

    // Layout
    desc.layout_type_ = static_cast<uint8_t>(layout);

    // Start address
    const auto uint_ptr = cute::cast_smem_ptr_to_uint(smem_ptr);
    desc.start_address_ = static_cast<uint16_t>(uint_ptr >> 4);

    // Base offset
    desc.base_offset_ = 0;

    // SBO and LBO
    desc.stride_byte_offset_ = stride_byte_offset >> 4;
    desc.leading_byte_offset_ = leading_byte_offset >> 4;

    return desc;
}

CUTLASS_DEVICE
cute::UMMA::SmemDescriptor make_sf_desc(void* smem_ptr) {
    // NOTES: the UTCCP layout is K-major by default
    // Atom size: 8 x 128 bits
    // {SBO, LBO} means the byte stride between atoms on {MN, K}
    // Since the UTCCP we used is 128b-wide (only 1 atom on K), so LBO can be zero
    return make_smem_desc(cute::UMMA::LayoutType::SWIZZLE_NONE, smem_ptr, 8 * 16, 0);
}

CUTLASS_DEVICE
void replace_smem_desc_addr(cute::UMMA::SmemDescriptor& desc, const void* smem_ptr) {
    const auto uint_ptr = cute::cast_smem_ptr_to_uint(smem_ptr);
    desc.start_address_ = static_cast<uint16_t>(uint_ptr >> 4);
}

CUTLASS_DEVICE
static uint32_t get_atom_base(const cute::UMMA::LayoutType& layout_type) {
    return layout_type == cute::UMMA::LayoutType::SWIZZLE_128B_BASE32B ? 32 : 16;
}

/// UMMA descriptors
// ReSharper disable once CppNotAllPathsReturnValue
template <cute::UMMA::Major kMajorMode, uint32_t kSwizzleMode, bool kUseBase32, typename dtype_t>
constexpr static cute::UMMA::LayoutType to_umma_layout_type() {
    DG_STATIC_ASSERT(kSwizzleMode == 0 or kSwizzleMode == 16 or
                     kSwizzleMode == 32 or kSwizzleMode == 64 or
                     kSwizzleMode == 128, "Invalid swizzling mode");
    // A special case
    if constexpr ((cute::is_same_v<dtype_t, float> and kMajorMode == cute::UMMA::Major::MN) or kUseBase32) {
        DG_STATIC_ASSERT(kUseBase32, "Invalid swizzling base");
        return cute::UMMA::LayoutType::SWIZZLE_128B_BASE32B;
    }

    // Normal cases
    if constexpr (kSwizzleMode == 0)   return cute::UMMA::LayoutType::SWIZZLE_NONE;
    if constexpr (kSwizzleMode == 16)  return cute::UMMA::LayoutType::SWIZZLE_NONE;
    if constexpr (kSwizzleMode == 32)  return cute::UMMA::LayoutType::SWIZZLE_32B;
    if constexpr (kSwizzleMode == 64)  return cute::UMMA::LayoutType::SWIZZLE_64B;
    if constexpr (kSwizzleMode == 128) return cute::UMMA::LayoutType::SWIZZLE_128B;
}

template <cute::UMMA::Major kMajorMode, uint32_t BLOCK_MN, uint32_t kSwizzleMode, typename dtype_t>
CUTLASS_DEVICE
constexpr uint32_t get_umma_desc_stride_k() {
    return kMajorMode == cute::UMMA::Major::K ? 1 : tma::get_inner_block_atom_size<BLOCK_MN, kSwizzleMode, 1, dtype_t>();
}

template <cute::UMMA::Major kMajorMode, uint32_t BLOCK_MN, uint32_t kSwizzleMode, typename dtype_t>
CUTLASS_DEVICE
uint32_t advance_umma_desc_lo(const uint32_t& base, const uint32_t& offset, const uint32_t& k_idx) {
    constexpr uint32_t kPackFactor = get_smem_pack_factor<dtype_t>();
    const uint32_t byte_offset = (offset + k_idx * get_umma_desc_stride_k<kMajorMode, BLOCK_MN, kSwizzleMode, dtype_t>())
                                 * static_cast<uint32_t>(sizeof(dtype_t)) / kPackFactor;
    return base + (byte_offset >> 4u);
}

template <cute::UMMA::Major kMajorMode, uint32_t BLOCK_MN, uint32_t BLOCK_K, uint32_t kSwizzleMode,
          bool kUseBase32 = false, typename dtype_t>
CUTLASS_DEVICE
cute::UMMA::SmemDescriptor make_umma_desc(dtype_t* base_smem_ptr, uint32_t mn_idx, uint32_t k_idx) {
    // NOTES: `base_smem_ptr` must use the logical SMEM element type used by UMMA descriptors.
    constexpr uint32_t kPackFactor = get_smem_pack_factor<dtype_t>();
    DG_STATIC_ASSERT(kPackFactor == 1 or sizeof(dtype_t) == 1, "Packing expects a 1-byte storage type");
    const uint32_t stride_k = get_umma_desc_stride_k<kMajorMode, BLOCK_MN, kSwizzleMode, dtype_t>();
    const auto layout_type = to_umma_layout_type<kMajorMode, kSwizzleMode, kUseBase32, dtype_t>();
    const auto num_non_contiguous = 128 / get_atom_base(layout_type);
    if constexpr (kMajorMode == cute::UMMA::Major::K) {
        // NOTES: for K-major layout, the swizzle must be the same as `BLOCK_K` elements in bytes
        // also, atom index must be 0, so that each block has exactly one swizzle atom on the K axis
        DG_STATIC_ASSERT(kSwizzleMode * kPackFactor == BLOCK_K * sizeof(dtype_t), "Unexpected value");

        // Atom size: 8 x `kSwizzleMode` (in bytes, on K)
        // {SBO, LBO} means the byte stride between atoms on {MN, K}
        // NOTES: on K, there is only 1 atom as asserted previously, so LBO can be 0
        const uint32_t stride_byte_offset = num_non_contiguous * BLOCK_K * sizeof(dtype_t) / kPackFactor;
        const uint32_t leading_byte_offset = 0;
        const auto byte_ptr = reinterpret_cast<uint8_t*>(base_smem_ptr) +
                              (mn_idx * BLOCK_K + k_idx * stride_k) * sizeof(dtype_t) / kPackFactor;
        return make_smem_desc(layout_type, byte_ptr, stride_byte_offset, leading_byte_offset);
    } else {
        DG_STATIC_ASSERT(kPackFactor <= 1, "Packing only supports K-major");
        constexpr uint32_t BLOCK_MN_ATOM = tma::get_inner_block_atom_size<BLOCK_MN, kSwizzleMode, 1, dtype_t>();

        // Must have no in-atom MN-idx
        // NOTES: no worries for the runtime assert, the `mn_idx` are constants at compilation time
        DG_DEVICE_ASSERT(mn_idx % BLOCK_MN_ATOM == 0);
        DG_STATIC_ASSERT(kSwizzleMode > 0, "Invalid swizzling");

        // Atom size: `kSwizzleMode` (in bytes, on MN) x 8
        // NOTES: `kSwizzleMode == 16` mean non-swizzling but interleaving
        // {SBO, LBO} means the byte stride between atoms on {K, MN} for swizzling
        // {SBO, LBO} means the byte stride between atoms on {MN, K} for non-swizzling
        uint32_t stride_byte_offset = num_non_contiguous * BLOCK_MN_ATOM * sizeof(dtype_t);
        uint32_t leading_byte_offset = BLOCK_K * BLOCK_MN_ATOM * sizeof(dtype_t);
        if constexpr (kSwizzleMode == 16)
            math::swap(stride_byte_offset, leading_byte_offset);
        return make_smem_desc(layout_type,
                              base_smem_ptr + mn_idx * BLOCK_K + k_idx * stride_k,
                              stride_byte_offset, leading_byte_offset);
    }
}

CUTLASS_DEVICE uint64_t make_runtime_instr_desc_with_sf_id(
    cute::UMMA::InstrDescriptorBlockScaled desc, const uint32_t& sfa_id, const uint32_t& sfb_id) {
    desc.a_sf_id_ = sfa_id, desc.b_sf_id_ = sfb_id;
    return static_cast<uint64_t>(static_cast<uint32_t>(desc)) << 32;
}

CUTLASS_DEVICE void update_instr_desc_with_umma_n(
    cute::UMMA::InstrDescriptorBlockScaled& desc, const uint32_t& umma_n) {
    desc.n_dim_ = umma_n >> 3;
}

CUTLASS_DEVICE void update_instr_desc_with_umma_n(
    cute::UMMA::InstrDescriptor& desc, const uint32_t& umma_n) {
    desc.n_dim_ = umma_n >> 3;
}

} // namespace deep_gemm::mma::sm100
'''

HEADERS['dg_include/deep_gemm/ptx/ld_st.cuh'] = r'''#pragma once

#include <cuda/std/cstdint>
#include <cuda_bf16.h>

#include <deep_gemm/common/exception.cuh>

#if defined(DG_IN_CUDA_COMPILATION)
namespace deep_gemm::ptx {

// Compatibility: 256 bits LD/ST instructions
#if defined(CUDART_VERSION) and CUDART_VERSION >= 13000
using longlong4_t = longlong4_32a;
#define make_longlong4_t make_longlong4_32a
#else
struct alignas(32) longlong4_t { long long x, y, z, w; };
CUTLASS_HOST_DEVICE longlong4_t make_longlong4_t(
    const long long& x, const long long& y, const long long& z, const long long& w) {
    return {x, y, z, w};
}
#endif

/// LD/ST matrix
// TODO: remove `struct`
struct SM90_U32x2_LDSM_N {
    CUTLASS_DEVICE static void
    copy(uint32_t& dst_0, uint32_t& dst_1, void* smem_src) {
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(dst_0), "=r"(dst_1)
                     : "l"(__cvta_generic_to_shared(smem_src)));
    }
};

struct SM90_U32x4_LDSM_N {
    CUTLASS_DEVICE static void
    copy(uint32_t& dst_0, uint32_t& dst_1, uint32_t& dst_2, uint32_t& dst_3, void* smem_src) {
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(dst_0), "=r"(dst_1), "=r"(dst_2), "=r"(dst_3)
                     : "l"(__cvta_generic_to_shared(smem_src)));
    }
};

template <typename dtype_t>
struct SM90_U32x2_STSM_N {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, dtype_t src_1, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1)};
        asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)), "r"(src[0]), "r"(src[1]));
    }
};

template <typename dtype_t>
struct SM90_U32x2_STSM_T {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, dtype_t src_1, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1)};
        asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16.trans [%0], {%1, %2};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)),
                        "r"(src[0]), "r"(src[1]));
    }
};

template <typename dtype_t>
struct SM90_U32x4_STSM_T {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, dtype_t src_1, dtype_t src_2, dtype_t src_3, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src[4] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1),
                                 *reinterpret_cast<uint32_t*>(&src_2), *reinterpret_cast<uint32_t*>(&src_3)};
        asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16.trans [%0], {%1, %2, %3, %4};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)),
                        "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]));
    }
};

template <typename dtype_t>
struct SM100_U8x4_STSM_T {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src = *reinterpret_cast<uint32_t*>(&src_0);
        asm volatile("stmatrix.sync.aligned.m16n8.x1.trans.shared.b8 [%0], {%1};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)), "r"(src));
    }
};

template <typename dtype_t>
struct SM100_U8x8_STSM_T {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, dtype_t src_1, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1)};
        asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.shared.b8 [%0], {%1, %2};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)), "r"(src[0]), "r"(src[1]));
    }
};

/// Shared memory
CUTLASS_DEVICE uint32_t ld_shared(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ret) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE float2 ld_shared(const float2* ptr) {
    float2 ret;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ret.x), "=f"(ret.y) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE float4 ld_shared(const float4* ptr) {
    float4 ret;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE uint4 ld_shared(const uint4* ptr) {
    uint4 ret;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE float ld_shared(const float* ptr) {
    float ret;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(ret) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE void st_shared(const float* ptr, float val) {
    asm volatile("st.shared.f32 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "f"(val));
}

CUTLASS_DEVICE void st_shared(const float2* ptr, float2 val) {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "l"(__cvta_generic_to_shared(ptr)), "f"(val.x), "f"(val.y));
}

CUTLASS_DEVICE void st_shared(const uint32_t* ptr, uint32_t val) {
    asm volatile("st.shared.u32 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "r"(val));
}

CUTLASS_DEVICE void st_shared(const void* ptr, uint32_t x, uint32_t y) {
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "l"(__cvta_generic_to_shared(ptr)), "r"(x), "r"(y));
}

CUTLASS_DEVICE void st_shared(const void* ptr, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(__cvta_generic_to_shared(ptr)), "r"(x), "r"(y), "r"(z), "r"(w));
}

CUTLASS_DEVICE void st_shared(const __int128_t* ptr, __int128_t val) {
    asm volatile("st.shared.b128 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "q"(val));
}

template <uint32_t kNumL2PrefetchBytes>
CUTLASS_DEVICE void cp_async_cg(const uint4* global_ptr, uint4* shared_ptr) {
    DG_STATIC_ASSERT(kNumL2PrefetchBytes == 64 or kNumL2PrefetchBytes == 256, "Invalid L2 prefetch size");
    if constexpr (kNumL2PrefetchBytes == 64) {
        asm volatile("cp.async.cg.shared::cta.global.L2::64B [%0], [%1], 16;" ::
            "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared_ptr))), "l"(global_ptr));
    } else {
        asm volatile("cp.async.cg.shared::cta.global.L2::256B [%0], [%1], 16;" ::
            "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared_ptr))), "l"(global_ptr));
    }
}

CUTLASS_DEVICE uint32_t mapa_shared(const uint32_t& ptr, const uint32_t& dst_cta_idx) {
    uint32_t mapped;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(ptr), "r"(dst_cta_idx));
    return mapped;
}

template <class T, class Barrier>
CUTLASS_DEVICE void st_async_cluster(T* dst, const T& src, const uint32_t& dst_cta_idx, Barrier& barrier) {
    DG_STATIC_ASSERT(sizeof(T) % 16 == 0, "Invalid cluster shared store size");

    // Map address
    const auto mapped_barrier_ptr = mapa_shared(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier)), dst_cta_idx);
    const auto mapped_dst_ptr = mapa_shared(static_cast<uint32_t>(__cvta_generic_to_shared(dst)), dst_cta_idx);

    // Move
    const auto u32_view = reinterpret_cast<const uint32_t*>(&src);
    for (int i = 0; i < sizeof(T) / 16; ++ i) {
        asm volatile(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32.v4 [%0], {%1, %2, %3, %4}, [%5];" ::
            "r"(mapped_dst_ptr + i * 16),
            "r"(u32_view[i * 4]), "r"(u32_view[i * 4 + 1]), "r"(u32_view[i * 4 + 2]), "r"(u32_view[i * 4 + 3]),
            "r"(mapped_barrier_ptr)
        );
    }
}

CUTLASS_DEVICE void st_shared_bulk(void* smem_ptr, const uint32_t& num_bytes) {
    // `size` must be 64-bit before PTX ISA 9.0
    DG_DEVICE_ASSERT(num_bytes % 8 == 0);
    asm volatile("st.bulk.weak.shared::cta [%0], %1, 0;" ::
                 "l"(__cvta_generic_to_shared(smem_ptr)), "l"(static_cast<uint64_t>(num_bytes)));
}

/// Global memory
constexpr uint64_t kEvictFirstCacheHint = 0x12f0000000000000;

CUTLASS_DEVICE uint4 ld_evict_first(const uint4* ptr) {
    uint4 value;
    asm volatile("ld.weak.global.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(ptr), "l"(kEvictFirstCacheHint));
    return value;
}

CUTLASS_DEVICE float ld_global(const float* ptr) {
    float ret;
    asm volatile("ld.weak.global.f32 %0, [%1];" : "=f"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE float4 ld_global(const float4* ptr) {
    float4 ret;
    asm volatile("ld.weak.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w)
                 : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE void st_global(float* ptr, const float& value) {
    asm volatile("st.weak.global.f32 [%0], %1;" :: "l"(ptr), "f"(value) : "memory");
}

CUTLASS_DEVICE uint64_t ld_volatile(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.volatile.global.b64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint32_t ld_volatile(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint32_t ld_acq(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE uint64_t ld_acq_sys(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE void st_relaxed_sys(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("st.L1::no_allocate.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(value));
}

/// Atomics
CUTLASS_DEVICE uint32_t atomic_add(const uint32_t* ptr, const uint32_t& value) {
    uint32_t ret;
    asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value));
    return ret;
}

CUTLASS_DEVICE uint64_t atomic_add(const uint64_t* ptr, const uint64_t& value) {
    uint64_t ret;
    asm volatile("atom.global.add.u64 %0, [%1], %2;" : "=l"(ret) : "l"(ptr), "l"(value));
    return ret;
}

CUTLASS_DEVICE uint64_t atomic_add_sys(const uint64_t* ptr, const uint64_t& value) {
    uint64_t ret;
    asm volatile("atom.sys.global.add.u64 %0, [%1], %2;" : "=l"(ret) : "l"(ptr), "l"(value));
    return ret;
}

CUTLASS_DEVICE uint32_t atomic_add_rel(const uint32_t* ptr, const uint32_t& value) {
    uint32_t ret;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value) : "memory");
    return ret;
}

CUTLASS_DEVICE void st_rel(const uint64_t* ptr, const uint64_t value) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

CUTLASS_DEVICE void red_add(const int* ptr, const int& value) {
    asm volatile("red.gpu.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(value));
}

CUTLASS_DEVICE void red_add(const uint32_t* ptr, const uint32_t& value) {
    asm volatile("red.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(value));
}

CUTLASS_DEVICE void red_or_rel_sys(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.sys.global.or.b64 [%0], %1;" :: "l"(ptr), "l"(value));
}

CUTLASS_DEVICE void red_or_rel_gpu(uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.gpu.global.or.b64 [%0], %1;" :: "l"(ptr), "l"(value));
}

CUTLASS_DEVICE void red_xor_rel(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.gpu.global.xor.b64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

CUTLASS_DEVICE void st_rel_sys(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

CUTLASS_DEVICE void red_add_rel(const uint32_t* ptr, const uint32_t& value) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(value));
}

CUTLASS_DEVICE void red_add_rel(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

CUTLASS_DEVICE void red_async_inc_rel(const uint64_t* ptr) {
    asm volatile("red.async.release.gpu.global.add.u64 [%0], 1;" :: "l"(ptr) : "memory");
}

CUTLASS_DEVICE void red_add_rel_sys(const int* ptr, const int& value) {
    asm volatile("red.release.sys.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(value));
}

CUTLASS_DEVICE void red_add_sys(const float* ptr, const float& value) {
    asm volatile("red.sys.global.add.f32 [%0], %1;" :: "l"(ptr), "f"(value));
}

CUTLASS_DEVICE int ld_acq_sys(const int* ptr) {
    int ret;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint32_t ld_acq_sys(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint64_t ld_acq_gpu(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
    return ret;
}

/// Predicated loads
CUTLASS_DEVICE longlong4_t ld_gez_pred(const longlong4_t* ptr, const int& pred) {
    longlong4_t ret = make_longlong4_t(0, 0, 0, 0);
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  setp.ge.s32 p, %5, 0;\n\t"
        "  @p ld.global.L2::256B.v4.s64 {%0, %1, %2, %3}, [%4];\n\t"
        "}"
        : "+l"(ret.x), "+l"(ret.y), "+l"(ret.z), "+l"(ret.w)
        : "l"(ptr), "r"(pred)
        : "memory");
    return ret;
}

/// Prefetch
CUTLASS_DEVICE void prefetch_l1(void *ptr) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

// Store the low 16 bits of a packed pair: the `.b16` store truncates a 32-bit source register
CUTLASS_DEVICE void st_global_low_bf16(nv_bfloat16* ptr, const nv_bfloat162& value) {
    asm volatile("st.global.b16 [%0], %1;" :: "l"(ptr), "r"(*reinterpret_cast<const uint32_t*>(&value)));
}

} // namespace deep_gemm::ptx
#endif
'''

HEADERS['dg_include/deep_gemm/ptx/tcgen05.cuh'] = r'''#pragma once

#include <cutlass/arch/barrier.h>

#include <cute/arch/copy_sm100.hpp>

#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::ptx {

/// UMMA versions with relaxed assertions
struct SM100_MMA_F16BF16_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; \n\t"
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c));
    }
};

struct SM100_MMA_F16BF16_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; \n\t"
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c));
    }
};

struct SM100_MMA_MXF8F6F4_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
          "{\n\t"
          ".reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p; \n\t"
          "}\n"
          :
          : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
            "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

struct SM100_MMA_MXF8F6F4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
          "{\n\t"
          ".reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p; \n\t"
          "}\n"
          :
          : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
            "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

struct SM100_MMA_F8F6F4_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc) {
        asm volatile(
          "{\n\t"
          ".reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; \n\t"
          "}\n"
          :
          : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c));
    }
};

struct SM100_MMA_F8F6F4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc) {
        asm volatile(
          "{\n\t"
          ".reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p; \n\t"
          "}\n"
          :
          : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c));
    }
};

struct SM100_MMA_MXF4_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#else
            "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

// Stream A0.5: cta_group::2 (cluster) variant of kind::mxf4 for the
// mega_moe 2-CTA path. Mirrors `SM100_MMA_MXF8F6F4_2x1SM_SS` shape — the
// only differences vs the 1-CTA `SM100_MMA_MXF4_SS` above are the
// `cta_group::2` qualifier and the (caller-side) requirement that:
//   - operands are K-major (kind::mxf4 hardware restriction)
//   - smem A/B use the dense FP4 layout (`_ALIGN8B`, 2 nibbles/byte)
//   - SF TMEM address top-2 bits encode HALF-WORD offsets {0, 2} for
//     scale_vec::2X (use `(k_block * 2) << 30`, NOT `k_block << 30`)
struct SM100_MMA_MXF4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#else
            "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

struct SM100_MMA_MXF4NVF4_2x1SM_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc,
        uint32_t const& tmem_sfa,
        uint32_t const& tmem_sfb) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#else
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p; \n\t"
#endif
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c),
               "r"(tmem_sfa), "r"(tmem_sfb));
    }
};

struct SM100_MMA_F16BF16_WS_SS {
    CUTLASS_DEVICE static void
    fma(uint64_t const& desc_a,
        uint64_t const& desc_b,
        uint32_t const& tmem_c,
        uint32_t const& scale_c,
        uint64_t const& desc) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p; \n\t"
            "}\n"
            :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(static_cast<uint32_t>(desc >> 32)), "r"(scale_c));
    }
};

/// Tensor memory operations
template <uint32_t kNumValues>
CUTLASS_DEVICE void tmem_load_32dp32b(const uint32_t tmem_addr, uint32_t* values) {
    DG_STATIC_ASSERT(kNumValues == 4 or kNumValues == 8 or kNumValues == 16 or
                     kNumValues == 32 or kNumValues == 64 or kNumValues == 128,
                     "Invalid TMEM load width");
    using Loader = cute::conditional_t<kNumValues == 4, cute::SM100_TMEM_LOAD_32dp32b4x,
                   cute::conditional_t<kNumValues == 8, cute::SM100_TMEM_LOAD_32dp32b8x,
                   cute::conditional_t<kNumValues == 16, cute::SM100_TMEM_LOAD_32dp32b16x,
                   cute::conditional_t<kNumValues == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                   cute::conditional_t<kNumValues == 64, cute::SM100_TMEM_LOAD_32dp32b64x,
                                                               cute::SM100_TMEM_LOAD_32dp32b128x>>>>>;
    [&]<size_t... Is>(cute::index_sequence<Is...>) {
        Loader::copy(tmem_addr, values[Is]...);
    }(cute::make_index_sequence<kNumValues>{});
}

CUTLASS_DEVICE void umma_arrive_no_elect(cutlass::arch::ClusterTransactionBarrier& barrier) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::
                 "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&barrier))));
}

CUTLASS_DEVICE void tcgen05_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;");
}

CUTLASS_DEVICE void tcgen05_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;");
}

} // namespace deep_gemm::ptx
'''

HEADERS['dg_include/deep_gemm/ptx/utils.cuh'] = r'''#pragma once

#include <cuda/std/cstdint>
#include <cuda_bf16.h>

#include <deep_gemm/common/exception.cuh>

#if defined(DG_IN_CUDA_COMPILATION)
namespace deep_gemm::ptx {

CUTLASS_DEVICE uint32_t get_sm_idx() {
    uint32_t sm_idx;
    asm ("mov.u32 %0, %%smid;" : "=r"(sm_idx));
    return sm_idx;
}

CUTLASS_DEVICE uint32_t get_lane_idx() {
    uint32_t lane_id;
    asm ("mov.u32 %0, %%laneid;" : "=r"(lane_id));
    return lane_id;
}

CUTLASS_DEVICE uint64_t get_grid_idx() {
    uint64_t grid_idx;
    asm volatile("mov.u64 %0, %%gridid;" : "=l"(grid_idx));
    return grid_idx;
}

CUTLASS_DEVICE void sync_aligned(const uint32_t& num_threads, const uint32_t& barrier_idx) {
    asm volatile("bar.sync %0, %1;" : : "r"(barrier_idx), "r"(num_threads));
}

CUTLASS_DEVICE void sync_unaligned(const uint32_t& num_threads, const uint32_t& barrier_idx) {
    asm volatile("barrier.sync %0, %1;" : : "r"(barrier_idx), "r"(num_threads));
}

template <typename dtype_t>
CUTLASS_DEVICE dtype_t exchange(dtype_t ptr, const uint32_t& src_lane_idx) {
    DG_STATIC_ASSERT(sizeof(dtype_t) % sizeof(uint32_t) == 0, "");
    const auto send_int_values = reinterpret_cast<uint32_t*>(&ptr);
    dtype_t recv_dtype;
    auto recv_int_values = reinterpret_cast<uint32_t*>(&recv_dtype);
    #pragma unroll
    for (uint32_t i = 0; i < sizeof(dtype_t) / sizeof(uint32_t); ++ i)
        recv_int_values[i] = __shfl_sync(0xffffffff, send_int_values[i], static_cast<int>(src_lane_idx));
    return recv_dtype;
}

CUTLASS_DEVICE float reduce_max_sync(const float& value) {
    float ret;
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(ret) : "f"(value));
    return ret;
}

CUTLASS_DEVICE nv_bfloat162 cvt_relu_bf16x2_f32(const float2& v) {
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)
    uint32_t packed;
    asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;\n" : "=r"(packed) : "f"(v.y), "f"(v.x));
    return *reinterpret_cast<const nv_bfloat162*>(&packed);
#else
    return __floats2bfloat162_rn(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f));
#endif
}

CUTLASS_DEVICE void accumulate(float2& a, nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)
    // Use `add.rn.f32.bf16` instruction to perform fused (cast + add) operation on SM100
    asm("add.rn.f32.bf16 %0, %1, %0;\n" : "+f"(a.x) : "h"(*reinterpret_cast<uint16_t*>(&b.x)));
    asm("add.rn.f32.bf16 %0, %1, %0;\n" : "+f"(a.y) : "h"(*reinterpret_cast<uint16_t*>(&b.y)));
#else
    const auto [x, y] = __bfloat1622float2(b);
    a.x += x, a.y += y;
#endif
}

CUTLASS_DEVICE void accumulate_square(float2& a, nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)
    // Accumulate BF16 squares directly into FP32 without separate conversion instructions.
    asm("fma.rn.f32.bf16 %0, %1, %1, %0;\n" : "+f"(a.x) : "h"(*reinterpret_cast<uint16_t*>(&b.x)));
    asm("fma.rn.f32.bf16 %0, %1, %1, %0;\n" : "+f"(a.y) : "h"(*reinterpret_cast<uint16_t*>(&b.y)));
#else
    const float2 b_f32 = __bfloat1622float2(b);
    a.x += b_f32.x * b_f32.x;
    a.y += b_f32.y * b_f32.y;
#endif
}

} // namespace deep_gemm::ptx
#endif
'''

HEADERS['dg_include/deep_gemm/scheduler/sm100_mqa_logits.cuh'] = r'''#pragma once

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>

// SM100 contiguous-KV scheduler; translates row bounds into core task geometry
// Two scheduler modes:
// - Grid-stride: SM `s` owns Q blocks `s`, `s + kNumSMs`, never split K
// - With metadata: consumes metadata prebuilt by sm100_mqa_logits_metadata,
//   may split K to equalize workload among SMs. Metadata workspace layout, count as int32:
//  [0, 2 * kNumSMs)                    per-SM start points, uint2 = (q_block_idx, split_offset)
//  [2 * kNumSMs, 3 * kNumSMs)          per-SM split counts
//  [3 * kNumSMs, kMetaSpanWordOffset)  pad kMetaSpanWordOffset to 8-byte aligned
//  [kMetaSpanWordOffset, ...)          per-block MQALogitsKVSpan

namespace deep_gemm::sched {

// KV range one Q block must visit, cover all [ks, ke)
// precomputed by metadata kernel, consumed by (Q TMA, KV TMA, UMMA, math)
struct MQALogitsKVSpan {
    uint32_t kv_token_base; // min k_start over rows, rounded down to 4 tokens
    uint32_t num_kv_splits; // ceil((max k_end - kv_token_base) / SPLIT_KV)
};

// NOTE: Out-of-range rows are clamped to the last valid row
template <uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t kNumSpanUnrolls = 8, bool kRematerializeSpan = false>
CUTLASS_DEVICE MQALogitsKVSpan get_mqa_logits_kv_span(const uint32_t& q_block_idx,
                                                      const uint32_t& num_q_tokens, const uint32_t& num_kv_tokens,
                                                      const uint32_t* cu_seq_len_k_start,
                                                      const uint32_t* cu_seq_len_k_end) {
    uint32_t start = cute::numeric_limits<uint32_t>::max();
    uint32_t end = cute::numeric_limits<uint32_t>::min();
    #pragma unroll kNumSpanUnrolls
    for (uint32_t token_idx = 0; token_idx < BLOCK_Q; ++ token_idx) {
        auto row_idx = cute::min(q_block_idx * BLOCK_Q + token_idx, num_q_tokens - 1);
        // Keep each row index local to its load pair in the fully unrolled scan.
        if constexpr (kRematerializeSpan)
            asm volatile("mov.b32 %0, %1;" : "=r"(row_idx) : "r"(row_idx));
        const auto k_start = cute::min(cu_seq_len_k_start[row_idx], num_kv_tokens);
        const auto k_end = cute::min(cu_seq_len_k_end[row_idx], num_kv_tokens);
        start = cute::min(start, k_start);
        end = cute::max(end, k_end);
    }
    const uint32_t kv_token_base = start / 4 * 4;
    return {kv_token_base, math::ceil_div(end - kv_token_base, SPLIT_KV)};
}

template <uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t kNumSMs,
          bool kUseSchedule = false, uint32_t kNumSpanUnrolls = 8, bool kRematerializeSpan = false>
struct SM100MQALogitsScheduler {
    static constexpr bool kIsPaged = false;
    static constexpr bool kHasPartialBlock = false;
    static constexpr uint32_t kPageKV = 0;
    static constexpr uint32_t kMetaSpanWordOffset = (3 * kNumSMs + 1) / 2 * 2;

    uint32_t current_q_block_idx;
    uint32_t num_q_blocks;
    uint32_t num_q_tokens;
    uint32_t num_kv_tokens;
    const uint32_t* cu_seq_len_k_start;
    const uint32_t* cu_seq_len_k_end;
    uint32_t current_split_offset = 0;
    uint32_t remaining_splits = 0;
    const MQALogitsKVSpan* kv_spans = nullptr;

    CUTLASS_DEVICE SM100MQALogitsScheduler(const uint32_t& sm_idx,
                                           const uint32_t& num_q_tokens,
                                           const uint32_t& num_kv_tokens,
                                           const uint32_t* cu_seq_len_k_start,
                                           const uint32_t* cu_seq_len_k_end,
                                           const uint32_t* schedule_meta = nullptr):
            current_q_block_idx(sm_idx),
            num_q_blocks(math::ceil_div(num_q_tokens, BLOCK_Q)),
            num_q_tokens(num_q_tokens),
            num_kv_tokens(num_kv_tokens),
            cu_seq_len_k_start(cu_seq_len_k_start),
            cu_seq_len_k_end(cu_seq_len_k_end) {
        DG_STATIC_ASSERT(kNumSMs > 0, "Invalid SM count");
        if constexpr (kUseSchedule) {
            const auto start = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx];
            current_q_block_idx = start.x;
            current_split_offset = start.y;
            remaining_splits = schedule_meta[2 * kNumSMs + sm_idx];
            kv_spans = reinterpret_cast<const MQALogitsKVSpan*>(schedule_meta + kMetaSpanWordOffset);
        }
    }

    CUTLASS_DEVICE auto make_cleaner(const uint32_t& sm_idx) const {
        return SM100MQALogitsScheduler<BLOCK_Q, SPLIT_KV, kNumSMs>(
            sm_idx, num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end);
    }

    template <bool kLoadSeqBounds = false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base, uint32_t& num_kv_splits,
                                     uint32_t* seq_k_start = nullptr, uint32_t* seq_k_end = nullptr) {
        if constexpr (kUseSchedule) {
            while (remaining_splits > 0 and current_q_block_idx < num_q_blocks) {
                const auto span = kv_spans[current_q_block_idx];
                const auto split_offset = current_split_offset;
                current_split_offset = 0;
                if (split_offset < span.num_kv_splits) {
                    if constexpr (kLoadSeqBounds) {
                        #pragma unroll
                        for (uint32_t token_idx = 0; token_idx < BLOCK_Q; ++ token_idx) {
                            const auto row_idx = cute::min(current_q_block_idx * BLOCK_Q + token_idx, num_q_tokens - 1);
                            seq_k_start[token_idx] = cute::min(cu_seq_len_k_start[row_idx], num_kv_tokens);
                            seq_k_end[token_idx] = cute::min(cu_seq_len_k_end[row_idx], num_kv_tokens);
                        }
                    }
                    q_block_idx = current_q_block_idx;
                    kv_token_base = span.kv_token_base + split_offset * SPLIT_KV;
                    num_kv_splits = cute::min(span.num_kv_splits - split_offset, remaining_splits);
                    remaining_splits -= num_kv_splits;
                    ++ current_q_block_idx;
                    return true;
                }
                ++ current_q_block_idx;
            }
            return false;
        } else {
            if (current_q_block_idx >= num_q_blocks)
                return false;
            q_block_idx = current_q_block_idx;
            current_q_block_idx += kNumSMs;
            if constexpr (kLoadSeqBounds) {
                uint32_t start = cute::numeric_limits<uint32_t>::max();
                uint32_t end = cute::numeric_limits<uint32_t>::min();
                #pragma unroll
                for (uint32_t token_idx = 0; token_idx < BLOCK_Q; ++ token_idx) {
                    const auto row_idx = cute::min(q_block_idx * BLOCK_Q + token_idx, num_q_tokens - 1);
                    const auto k_start = cute::min(cu_seq_len_k_start[row_idx], num_kv_tokens);
                    const auto k_end = cute::min(cu_seq_len_k_end[row_idx], num_kv_tokens);
                    seq_k_start[token_idx] = k_start;
                    seq_k_end[token_idx] = k_end;
                    start = cute::min(start, k_start);
                    end = cute::max(end, k_end);
                }
                kv_token_base = start / 4 * 4;
                num_kv_splits = math::ceil_div(end - kv_token_base, SPLIT_KV);
            } else {
                const auto span = get_mqa_logits_kv_span<BLOCK_Q, SPLIT_KV, kNumSpanUnrolls, kRematerializeSpan>(q_block_idx, num_q_tokens, num_kv_tokens,
                                                                            cu_seq_len_k_start, cu_seq_len_k_end);
                kv_token_base = span.kv_token_base;
                num_kv_splits = span.num_kv_splits;
            }
            return true;
        }
    }

    CUTLASS_DEVICE uint32_t get_q_tma_token_base(const uint32_t& q_block_idx) const {
        return q_block_idx * BLOCK_Q;
    }

    CUTLASS_DEVICE static uint32_t get_kv_tma_offset(const uint32_t& kv_token_base, const uint32_t& kv_split_idx) {
        return kv_token_base + kv_split_idx * SPLIT_KV;
    }

    CUTLASS_DEVICE static uint32_t get_logits_row(const uint32_t& q_block_idx, const uint32_t& token_idx) {
        return q_block_idx * BLOCK_Q + token_idx;
    }

    CUTLASS_DEVICE static uint32_t get_logits_col(const uint32_t& kv_token_base,
                                                  const uint32_t& kv_split_idx,
                                                  const uint32_t& math_thread_idx) {
        return kv_token_base + kv_split_idx * SPLIT_KV + math_thread_idx;
    }
};

} // namespace deep_gemm::sched
'''

HEADERS['dg_include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh'] = r'''#pragma once

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/ptx/utils.cuh>

// SM100 paged scheduler: metadata emits per-SM (q_token_idx, kv_split_idx) starts
// Device traversal walks chunk-outer / Q-block-inner tasks

namespace deep_gemm::sched {

// Per-request geometry accessor; this is where varlen and non-varlen diverge
template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV, uint32_t PAGE_KV>
struct RequestInfo {
    uint32_t q_token_start;       // request_q_token_start
    uint32_t num_q_tokens;        // request_num_q_tokens
    uint32_t num_q_blocks;        // request_num_q_blocks
    uint32_t num_kv_splits;       // request_num_kv_splits  = ceil(context_len / SPLIT_KV)
    uint32_t num_kv_pages;        // = ceil(context_len / PAGE_KV); page-level bound for the last partial split

    CUTLASS_DEVICE RequestInfo() = default;

    CUTLASS_DEVICE RequestInfo(const uint32_t& q_token_start, const uint32_t& num_q_tokens,
                               const uint32_t& context_len)
        : q_token_start(q_token_start), num_q_tokens(num_q_tokens),
          num_q_blocks(math::ceil_div(num_q_tokens, BLOCK_Q)),
          num_kv_splits(math::ceil_div(context_len, SPLIT_KV)),
          num_kv_pages(math::ceil_div(context_len, PAGE_KV)) {}

    // Resolve the request that starts at `q_token_idx`
    CUTLASS_DEVICE static RequestInfo from_q_token(const uint32_t& q_token_idx,
                                                   const uint32_t& num_q_tokens_total,
                                                   const uint32_t* context_lens,
                                                   const uint32_t* indices) {
        if constexpr (kIsVarlen) {
            // Varlen request = maximal run of equal `indices`
            const uint32_t request_id = indices[q_token_idx];
            uint32_t t = q_token_idx;
            while (t + 1 < num_q_tokens_total and indices[t + 1] == request_id)
                ++ t;
            return RequestInfo(q_token_idx, t - q_token_idx + 1, context_lens[t]);
        } else {
            // Regular grid: request = q_token_idx / next_n, next_n tokens each
            const uint32_t lens_idx = kIsContextLens2D ? q_token_idx + kNextN - 1 : q_token_idx / kNextN;
            return RequestInfo(q_token_idx, kNextN, context_lens[lens_idx]);
        }
    }

    // Average q-token partition across Q-blocks; returns both offset and count
    CUTLASS_DEVICE void get_q_block_span(const uint32_t& q, uint32_t& token_offset, uint32_t& num_tokens) const {
        const uint32_t base = num_q_tokens / num_q_blocks, rem = num_q_tokens % num_q_blocks;
        token_offset = q * base + (q < rem ? q : rem);
        num_tokens = base + (q < rem ? 1 : 0);
    }

    // block_table row for this request: request id for non-varlen, token row for varlen
    CUTLASS_DEVICE uint32_t get_block_table_row() const {
        if constexpr (kIsVarlen)
            return q_token_start;
        else
            return q_token_start / kNextN;
    }
};

inline constexpr uint32_t kNumMetadataThreads = 1024;
inline constexpr uint32_t kNumMetadataWarps = kNumMetadataThreads / 32;
DG_STATIC_ASSERT(kNumMetadataWarps <= 32 and kNumMetadataThreads % 32 == 0, "Invalid metadata thread count");

// Inclusive prefix sum
CUTLASS_DEVICE void metadata_prefix_scan(const uint32_t thread_idx, const uint32_t num_items,
                                         uint32_t* values, uint32_t* warp_sums) {
    const uint32_t num_items_per_thread = math::ceil_div(num_items, kNumMetadataThreads) | 1u;
    const uint32_t item_begin_idx = cute::min(thread_idx * num_items_per_thread, num_items);
    const uint32_t item_end_idx = cute::min(item_begin_idx + num_items_per_thread, num_items);
    uint32_t even_sum = 0, odd_sum = 0;
    uint32_t item_idx = item_begin_idx;
    for (; item_idx + 2 <= item_end_idx; item_idx += 2) {
        even_sum += values[item_idx];
        values[item_idx] = even_sum + odd_sum;
        odd_sum += values[item_idx + 1];
        values[item_idx + 1] = odd_sum + even_sum;
    }
    if (item_idx < item_end_idx) {
        even_sum += values[item_idx];
        values[item_idx] = even_sum + odd_sum;
    }
    const uint32_t thread_offset = math::cta_exclusive_sum<kNumMetadataThreads>(even_sum + odd_sum, warp_sums);
    for (item_idx = item_begin_idx; item_idx < item_end_idx; ++item_idx)
        values[item_idx] += thread_offset;
    __syncthreads();
}

// Balance work across SMs by request prefix sum
template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t SPLIT_KV, uint32_t kNumSMs>
CUTLASS_GLOBAL __launch_bounds__(kNumMetadataThreads, 1)
void sm100_paged_mqa_logits_metadata(const uint32_t num_requests,
                                     const uint32_t num_q_tokens_total,
                                     const uint32_t* context_lens,
                                     const uint32_t* indices,
                                     uint32_t* schedule_meta) {
    const uint32_t thread_idx = threadIdx.x;
    DG_DEVICE_ASSERT(blockDim.x == kNumMetadataThreads);
    cudaGridDependencySynchronize();  // wait for the primary kernel (CDP launch)

    extern __shared__ uint32_t smem[];
    const auto request_q_token_start_idx = smem;                            // [num_requests], varlen only
    const auto request_work_prefix = smem + (kIsVarlen ? num_requests : 0); // [num_requests]
    const auto warp_sums = request_work_prefix + num_requests;              // [kNumMetadataWarps]
    const auto num_logical_requests_shared = warp_sums + kNumMetadataWarps;

    uint32_t num_logical_requests;
    if constexpr (kIsVarlen) {
        // Extract request starts
        DG_DEVICE_ASSERT(reinterpret_cast<uintptr_t>(indices) % 8 == 0);
        const uint32_t num_tokens_per_thread = (math::ceil_div(num_q_tokens_total, kNumMetadataThreads * 2) | 1u) * 2;
        const uint32_t lo = cute::min(thread_idx * num_tokens_per_thread, num_q_tokens_total);
        const uint32_t hi = cute::min(lo + num_tokens_per_thread, num_q_tokens_total);
        uint32_t num_request_starts = 0;
        uint32_t prev_id = lo > 0 and lo < hi ? indices[lo - 1] : 0u;
        const auto indices_vec2 = reinterpret_cast<const uint2*>(indices);
        uint32_t token_idx = lo;
        for (; token_idx + 2 <= hi; token_idx += 2) {
            const uint2 ids = indices_vec2[token_idx / 2];
            const bool is_x_start = (token_idx == 0) or (ids.x != prev_id);
            const bool is_y_start = ids.y != ids.x;
            num_request_starts += is_x_start + is_y_start;
            prev_id = ids.y;
        }
        if (token_idx < hi) {
            const bool is_request_start = (token_idx == 0) or (indices[token_idx] != prev_id);
            num_request_starts += is_request_start;
        }
        uint32_t request_idx = math::cta_exclusive_sum<kNumMetadataThreads>(num_request_starts, warp_sums);
        prev_id = lo > 0 and lo < hi ? indices[lo - 1] : 0u;
        token_idx = lo;
        for (; token_idx + 2 <= hi; token_idx += 2) {
            const uint2 ids = indices_vec2[token_idx / 2];
            const bool is_x_start = (token_idx == 0) or (ids.x != prev_id);
            const bool is_y_start = ids.y != ids.x;
            if (is_x_start)
                request_q_token_start_idx[request_idx ++] = token_idx;
            if (is_y_start)
                request_q_token_start_idx[request_idx ++] = token_idx + 1;
            prev_id = ids.y;
        }
        if (token_idx < hi) {
            const bool is_request_start = (token_idx == 0) or (indices[token_idx] != prev_id);
            if (is_request_start)
                request_q_token_start_idx[request_idx ++] = token_idx;
        }
        if (thread_idx == kNumMetadataThreads - 1)
            *num_logical_requests_shared = request_idx;
        __syncthreads();
        num_logical_requests = *num_logical_requests_shared;
    } else {
        num_logical_requests = num_requests;
    }

    const auto get_request_info = [&](const uint32_t& request_idx,
                                      uint32_t& q_token_start_idx,
                                      uint32_t& num_q_tokens,
                                      uint32_t& context_len) {
        if constexpr (kIsVarlen) {
            q_token_start_idx = request_q_token_start_idx[request_idx];
            const uint32_t q_token_end_idx = request_idx + 1 < num_logical_requests ?
                                                 request_q_token_start_idx[request_idx + 1] : num_q_tokens_total;
            num_q_tokens = q_token_end_idx - q_token_start_idx;
            context_len = context_lens[q_token_end_idx - 1];
        } else {
            q_token_start_idx = request_idx * kNextN;
            num_q_tokens = kNextN;
            const uint32_t lens_idx = kIsContextLens2D ? request_idx * kNextN + kNextN - 1 : request_idx;
            context_len = context_lens[lens_idx];
        }
    };

    // Compute per-request work
    for (uint32_t request_idx = thread_idx; request_idx < num_logical_requests; request_idx += kNumMetadataThreads) {
        uint32_t q_token_start_idx, num_q_tokens, context_len;
        get_request_info(request_idx, q_token_start_idx, num_q_tokens, context_len);
        request_work_prefix[request_idx] = math::ceil_div(context_len, SPLIT_KV) * num_q_tokens;
    }
    __syncthreads();

    if (num_logical_requests > 0) {
        metadata_prefix_scan(thread_idx, num_logical_requests, request_work_prefix, warp_sums);
    }
    const uint32_t num_total_work = num_logical_requests > 0 ? request_work_prefix[num_logical_requests - 1] : 0u;

    // Partition work across SMs
    const uint32_t q = num_total_work / kNumSMs;
    const uint32_t rem = num_total_work % kNumSMs;
    for (uint32_t sm_idx = thread_idx; sm_idx <= kNumSMs; sm_idx += kNumMetadataThreads) {
        const uint32_t w = sm_idx * q + cute::min(sm_idx, rem);
        // Find the request containing `w`
        uint32_t lo = 0, hi = num_logical_requests;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (request_work_prefix[mid] <= w)
                lo = mid + 1;
            else
                hi = mid;
        }
        const uint32_t request_idx = lo;
        uint32_t q_token_idx, kv_split_idx;
        if (request_idx < num_logical_requests) {
            const uint32_t w_in_request = w - (request_idx == 0 ? 0u : request_work_prefix[request_idx - 1]);
            uint32_t q_token_start_idx, num_q_tokens, context_len;
            get_request_info(request_idx, q_token_start_idx, num_q_tokens, context_len);
            // Align SM starts to request/split boundaries
            q_token_idx = q_token_start_idx;
            kv_split_idx = w_in_request / num_q_tokens;
        } else {
            // Tail sentinel: one-past-the-end
            q_token_idx = num_q_tokens_total;
            kv_split_idx = 0;
        }
        schedule_meta[sm_idx * 2] = q_token_idx;
        schedule_meta[sm_idx * 2 + 1] = kv_split_idx;
    }
}

// Device scheduler walks this SM's schedule range and implements SchedulerConcept
// All specialized warps instantiate it and advance through the same task sequence
template <bool kHasIndices> struct SM100IndicesStorage { const uint32_t* indices; };
template <> struct SM100IndicesStorage<false> {};

template <uint32_t kNextN, bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumHeads, uint32_t SPLIT_KV, uint32_t PAGE_KV, uint32_t kSplitsPerChunk>
struct SM100PagedMQALogitsScheduler : SM100IndicesStorage<kIsVarlen> {
    // SchedulerConcept descriptors
    static constexpr bool kIsPaged = true;
    static constexpr bool kIsVarlenLayout = kIsVarlen;
    static constexpr bool kIsContextLens2DLayout = kIsContextLens2D;
    static constexpr uint32_t kTokensPerRequest = kNextN;
    static constexpr bool kHasPartialBlock = true;
    static constexpr uint32_t kPageKV = PAGE_KV;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;

    using Info = RequestInfo<kNextN, kIsContextLens2D, kIsVarlen, BLOCK_Q, SPLIT_KV, PAGE_KV>;

    const uint32_t* context_lens;
    const uint32_t* block_table;
    uint32_t block_table_stride;
    uint32_t num_q_tokens_total;

    // Walk state
    Info cur;                           // current request geometry
    uint32_t cur_kv_split_base;         // current chunk start (request-internal split)
    uint32_t cur_q_block_in_request;    // current Q-block within the request
    uint32_t end_q_token_idx, end_kv_split_idx;
    bool done;

    // Geometry stashed by `next_q_block` for the accessors below
    uint32_t cur_block_table_row;       // request's block-table row
    uint32_t cur_q_block_token_base;    // global first-token row of this Q-block
    uint32_t cur_num_block_tokens;      // valid tokens in this Q-block
    uint32_t cur_request_num_kv_pages;  // ceil(context_len / PAGE_KV); bound for last partial split

    CUTLASS_DEVICE const uint32_t* get_indices() const {
        if constexpr (kIsVarlen)
            return this->indices;
        return nullptr;
    }

    CUTLASS_DEVICE SM100PagedMQALogitsScheduler(const uint32_t& sm_idx,
                                                const uint32_t* context_lens,
                                                const uint32_t* schedule_meta,
                                                const uint32_t* indices,
                                                const uint32_t* block_table,
                                                const uint32_t& block_table_stride,
                                                const uint32_t& num_q_tokens_total) {
        this->context_lens = context_lens;
        this->block_table = block_table;
        this->block_table_stride = block_table_stride;
        this->num_q_tokens_total = num_q_tokens_total;
        if constexpr (kIsVarlen)
            this->indices = indices;

        const auto start = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx];
        const auto end = reinterpret_cast<const uint2*>(schedule_meta)[sm_idx + 1];
        end_q_token_idx = end.x;
        end_kv_split_idx = end.y;

        cur_kv_split_base = start.y;
        cur_q_block_in_request = 0;
        done = (start.x >= num_q_tokens_total) or
               (start.x == end_q_token_idx and start.y >= end_kv_split_idx);
        if (not done)
            cur = Info::from_q_token(start.x, num_q_tokens_total, context_lens, get_indices());

        cur_block_table_row = 0;
        cur_q_block_token_base = 0;
        cur_num_block_tokens = 1;
        cur_request_num_kv_pages = 0;
    }

    // Exclusive split bound for the current request, clamped at the next SM start
    CUTLASS_DEVICE uint32_t get_cur_kv_split_upper() const {
        return (cur.q_token_start == end_q_token_idx) ? end_kv_split_idx : cur.num_kv_splits;
    }

    // Emit the next (Q-block, chunk) task and stash its addressing geometry
    template <bool kIsCompressedLogits = false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_split_base, uint32_t& num_kv_splits,
                                     uint32_t* = nullptr, uint32_t* = nullptr) {
        q_block_idx = 0;  // addressing uses stashed state
        if (done)
            return false;

        // Capture emitted task geometry before advancing state
        const uint32_t upper = get_cur_kv_split_upper();
        cur_block_table_row = cur.get_block_table_row();
        uint32_t q_block_token_offset, q_block_num_tokens;
        cur.get_q_block_span(cur_q_block_in_request, q_block_token_offset, q_block_num_tokens);
        cur_q_block_token_base = cur.q_token_start + q_block_token_offset;
        cur_num_block_tokens = q_block_num_tokens;
        cur_request_num_kv_pages = cur.num_kv_pages;
        kv_split_base = cur_kv_split_base;
        const uint32_t remaining = upper - cur_kv_split_base;   // upper > cur_kv_split_base (guarded by `done`)
        num_kv_splits = (cur.num_q_blocks == 1) ? remaining
                                               : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);

        // Advance in Q-block, chunk, request order
        ++ cur_q_block_in_request;
        if (cur_q_block_in_request == cur.num_q_blocks) {
            cur_q_block_in_request = 0;
            cur_kv_split_base += num_kv_splits;
            if (cur_kv_split_base >= upper) {
                if (cur.q_token_start == end_q_token_idx) {
                    // Reached the next SM's start
                    done = true;
                } else {
                    // Move to next request owned from split 0
                    const uint32_t next_q_token = cur.q_token_start + cur.num_q_tokens;
                    cur_kv_split_base = 0;
                    if (next_q_token >= num_q_tokens_total)
                        done = true;
                    else {
                        cur = Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, get_indices());
                        // The new request may already be this SM's end
                        if (cur.q_token_start == end_q_token_idx and end_kv_split_idx == 0)
                            done = true;
                    }
                }
            }
        }
        return true;
    }

    CUTLASS_DEVICE uint32_t get_num_block_tokens(const uint32_t&) const {
        return cur_num_block_tokens;
    }

    CUTLASS_DEVICE uint32_t get_q_tma_token_base(const uint32_t&) const {
        return cur_q_block_token_base;
    }

    CUTLASS_DEVICE static uint32_t get_kv_tma_offset(const uint32_t& kv_split_base, const uint32_t& kv_split_idx) {
        return (kv_split_base + kv_split_idx) * SPLIT_KV;
    }

    CUTLASS_DEVICE uint32_t get_kv_page_coord_by_page_offset(const uint32_t& page_offset) const {
        if (page_offset >= cur_request_num_kv_pages)
            return 0;
        const auto block_table_offset = cur_block_table_row * static_cast<uint64_t>(block_table_stride);
        return block_table[block_table_offset + page_offset];
    }

    CUTLASS_DEVICE uint32_t get_logits_row(const uint32_t&, const uint32_t& token_idx) const {
        return cur_q_block_token_base + token_idx;
    }

    CUTLASS_DEVICE uint32_t get_logits_col(const uint32_t& kv_split_base,
                                           const uint32_t& kv_split_idx,
                                           const uint32_t& math_thread_idx) const {
        return (kv_split_base + kv_split_idx) * SPLIT_KV + math_thread_idx;
    }
};

} // namespace deep_gemm::sched
'''
