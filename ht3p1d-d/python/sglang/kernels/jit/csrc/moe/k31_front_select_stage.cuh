// wcore fe6 (WCORER218.14, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0 EXPLORATORY; QUESTION_FE6.md).
// FE-GRAPH side branch: the served stage-fold epilogue's select blocks only (route_radix.cuh, R28 1e285774,
// fused_front_epilogue_stage_kernel: fgt_select_topk<.., kStage = true> + the dead-row blocks), reading a router-only
// FP32 matrix [M, 896] (logits_stride 896; the select reads only the gate slice). The latent stage (x, x_sf data columns,
// routed bf16) is written by the latent GEMM's epilogue (kit/fe5 cg2stage.py) on the other branch; this kernel also zeroes
// the scale pad columns [latent / 32, sf_cols) that the served stage_latent zeroes, so the two branches write disjoint bytes.
// Sync: PDLWaitPrimary first, then (kEarlyTrigger) PDLTriggerSecondary: the served placement (route_radix.cuh l.729-732);
// the select's own barriers are the served ones. No flags, no new edge (kernel-sync-audit: copied pattern, served precedent).
// kMut 1 (test only): the dead-row blocks write nothing, so the bitwise check against the served stage can fail.
// wexp ECFG v0.1 (ECOUNT v0.1.3, WEXPR349.14, 12-08 PST, Claude Code; VR200 internal; RIG ONLY): kCount + run_mapped_counted
// (params.id_map, sp.cnt: route_radix fgt_select_topk's mapped + counted logic); kCount false, nullptr / nullptr = the served code.
#pragma once

#include "moe/route_radix.cuh"

namespace sglang {
namespace wcore_fe6 {

template <bool kUsePDL, uint32_t kBlockSize, bool kEarlyTrigger, int kMut, bool kCount = false>  // wexp ECFG: kCount
__global__ __launch_bounds__(kBlockSize) void front_select_stage_kernel(
    const __grid_constant__ MoEFrontParams params, const __grid_constant__ MoEFrontStageParams sp, const int sf_from) {
  using namespace device;
  using T = MoEFrontTrait<kBlockSize>;
  __shared__ typename T::Smem smem;
  const uint32_t tx = threadIdx.x;
  const int m = (int)blockIdx.x;

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) PDLTriggerSecondary<kUsePDL>();

  if (m >= params.M) {  // served l.737-745 (dead rows [M, capacity) get -1 ids)
    if constexpr (kMut != 1) {
      const long long base = (long long)params.M + (long long)(m - params.M) * kStageDeadRows;
      for (int i = (int)tx; i < kStageDeadRows * (int)T::kTopK; i += (int)kBlockSize) {
        const long long row = base + i / (int)T::kTopK;
        if (row < (long long)sp.capacity) sp.idx[row * T::kTopK + i % (int)T::kTopK] = -1;
      }
    }
    return;
  }
  for (int c = sf_from + (int)tx; c < sp.sf_cols; c += (int)kBlockSize) sp.x_sf[(long long)m * sp.sf_stride + c] = 0;
  fgt_select_topk<kUsePDL, T, true, kCount>(params, smem, m, tx, tx / 32, tx % 32, &sp);  // wexp ECFG: kCount
}

template <bool kUsePDL, bool kEarlyTrigger>
struct FrontSelectStage {
  static void
  run_impl(const tvm::ffi::TensorView router,       // [M, 896] fp32, row-dense
      const tvm::ffi::TensorView bias,         // [896] fp32
      const tvm::ffi::TensorView out_w,        // [M, 16] fp32
      const tvm::ffi::TensorView out_i,        // [M, 16] int32
      const tvm::ffi::TensorView x_sf,         // [C, sf_cols] uint8
      const tvm::ffi::TensorView topk_idx,     // [C, 16] int32, row-dense
      const tvm::ffi::TensorView staged_w,     // [C, 16] fp32, row-dense
      const tvm::ffi::TensorView route_error,  // [2] int64
      const tvm::ffi::TensorView pad,          // [M] uint8 when has_pad
      bool has_pad,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      int64_t block_size,
      int64_t latent,
      int64_t num_experts,
      int64_t mode,
      const int32_t* ecfg_id_map,  // wexp ECFG
      int32_t* ecfg_cnt) {
    using namespace host;
    auto M_ = SymbolicSize{"num_tokens"};
    auto E_ = SymbolicSize{"num_experts"};
    auto K_ = SymbolicSize{"topk"};
    auto C_ = SymbolicSize{"capacity"};
    auto SF_ = SymbolicSize{"sf_cols"};
    auto R2_ = SymbolicSize{"route_error_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, E_}).with_dtype<fp32_t>().with_device(device).with_strides({-1, 1}).verify(router);
    TensorMatcher({E_}).with_dtype<fp32_t>().with_device(device).verify(bias);
    TensorMatcher({M_, K_}).with_dtype<fp32_t>().with_device(device).verify(out_w);
    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(out_i);
    TensorMatcher({C_, SF_}).with_dtype<uint8_t>().with_device(device).with_strides({-1, 1}).verify(x_sf);
    TensorMatcher({C_, K_}).with_dtype<int32_t>().with_device(device).with_strides({-1, 1}).verify(topk_idx);
    TensorMatcher({C_, K_}).with_dtype<fp32_t>().with_device(device).with_strides({-1, 1}).verify(staged_w);
    TensorMatcher({R2_}).with_dtype<int64_t>().with_device(device).verify(route_error);
    if (has_pad) TensorMatcher({M_}).with_dtype<uint8_t>().with_device(device).with_strides({1}).verify(pad);
    const int M = static_cast<int>(M_.unwrap());
    const int C = static_cast<int>(C_.unwrap());
    RuntimeCheck(E_.unwrap() == kFGTNumExperts && K_.unwrap() == kFGTTopK, "fe6 select: E=896, topk=16");
    RuntimeCheck(router.stride(0) % 8 == 0, "fe6 select: router row stride must be a multiple of 8");
    RuntimeCheck(topk_idx.stride(0) == kFGTTopK && staged_w.stride(0) == kFGTTopK, "fe6 select: staged routes row-dense");
    RuntimeCheck(R2_.unwrap() == 2 && C >= M && num_experts > 0, "fe6 select: route_error [2], C >= M, num_experts > 0");
    RuntimeCheck(latent % 256 == 0 && static_cast<int>(SF_.unwrap()) >= latent / 32, "fe6 select: latent / sf_cols");
    RuntimeCheck(mode == 0 || mode == 1, "fe6 select: mode 0 or 1");
    if (M == 0) return;

    auto params = MoEFrontParams{};
    params.bias = static_cast<const fp32_t*>(bias.data_ptr());
    params.logits = static_cast<fp32_t*>(router.data_ptr());
    params.out_w = static_cast<fp32_t*>(out_w.data_ptr());
    params.out_i = static_cast<int32_t*>(out_i.data_ptr());
    params.M = M;
    params.out_w_stride = static_cast<long long>(out_w.stride(0));
    params.out_i_stride = static_cast<long long>(out_i.stride(0));
    params.routed_scaling_factor = static_cast<float>(routed_scaling_factor);
    params.renormalize = renormalize ? 1 : 0;
    params.apply_scale = apply_scale ? 1 : 0;
    params.logits_stride = static_cast<int>(router.stride(0));
    params.routed_out = nullptr;
    params.latent = static_cast<int>(latent);
    params.routed_stride = 0;
    params.id_map = ecfg_id_map;  // wexp ECFG (nullptr = served)

    auto sp = MoEFrontStageParams{};
    sp.x = nullptr;
    sp.x_sf = static_cast<uint8_t*>(x_sf.data_ptr());
    sp.idx = static_cast<int32_t*>(topk_idx.data_ptr());
    sp.sw = static_cast<fp32_t*>(staged_w.data_ptr());
    sp.err = static_cast<int64_t*>(route_error.data_ptr());
    sp.pad = has_pad ? static_cast<const uint8_t*>(pad.data_ptr()) : nullptr;
    sp.x_stride = 0;
    sp.sf_stride = static_cast<long long>(x_sf.stride(0));
    sp.sf_cols = static_cast<int>(SF_.unwrap());
    sp.capacity = C;
    sp.num_experts = static_cast<int>(num_experts);
    sp.cnt = ecfg_cnt;  // wexp ECFG (nullptr = served)

    const int grid = M + (C - M + kStageDeadRows - 1) / kStageDeadRows;
    const int sf_from = static_cast<int>(latent / 32);
    RuntimeCheck(block_size == 224 || block_size == 448, "fe6 select: block_size 224 or 448");
#define WCORE_FE6_LAUNCH(BS, MUT) \
  if (ecfg_cnt != nullptr) { \
    LaunchKernel(grid, BS, device.unwrap()) \
        .enable_pdl(kUsePDL)(front_select_stage_kernel<kUsePDL, BS, kEarlyTrigger, MUT, true>, params, sp, sf_from); \
  } else \
    LaunchKernel(grid, BS, device.unwrap()) \
        .enable_pdl(kUsePDL)(front_select_stage_kernel<kUsePDL, BS, kEarlyTrigger, MUT>, params, sp, sf_from)
    if (block_size == 448) {
      if (mode == 0) {
        WCORE_FE6_LAUNCH(448, 0);
      } else {
        WCORE_FE6_LAUNCH(448, 1);
      }
    } else {
      if (mode == 0) {
        WCORE_FE6_LAUNCH(224, 0);
      } else {
        WCORE_FE6_LAUNCH(224, 1);
      }
    }
#undef WCORE_FE6_LAUNCH
  }
  // wexp ECFG v0.1: the served entry (no map, no count).
  static void
  run(const tvm::ffi::TensorView router,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::TensorView x_sf,
      const tvm::ffi::TensorView topk_idx,
      const tvm::ffi::TensorView staged_w,
      const tvm::ffi::TensorView route_error,
      const tvm::ffi::TensorView pad,
      bool has_pad,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      int64_t block_size,
      int64_t latent,
      int64_t num_experts,
      int64_t mode) {
    run_impl(router, bias, out_w, out_i, x_sf, topk_idx, staged_w, route_error, pad, has_pad, routed_scaling_factor, renormalize,
             apply_scale, block_size, latent, num_experts, mode, nullptr, nullptr);
  }
  // wexp ECFG v0.1: as run, with ids = id_map[logical id] (returned and staged) and cnt[logical id] += 1 for every live row's valid slot
  // (cnt caller-owned [E] int32, accumulates across calls and graph replays; ECOUNT's row).
  static void
  run_mapped_counted(const tvm::ffi::TensorView router,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::TensorView x_sf,
      const tvm::ffi::TensorView topk_idx,
      const tvm::ffi::TensorView staged_w,
      const tvm::ffi::TensorView route_error,
      const tvm::ffi::TensorView pad,
      bool has_pad,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      int64_t block_size,
      int64_t latent,
      int64_t num_experts,
      int64_t mode,
#ifdef SGLANG_K31_ONLINE_EPLB
      const tvm::ffi::TensorView id_map) {
    using namespace host;
    auto E_ = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(id_map);
    RuntimeCheck(E_.unwrap() == kFGTNumExperts, "Online select needs 896 entries");
    run_impl(router, bias, out_w, out_i, x_sf, topk_idx, staged_w, route_error, pad, has_pad, routed_scaling_factor, renormalize,
             apply_scale, block_size, latent, num_experts, mode, static_cast<const int32_t*>(id_map.data_ptr()), nullptr);
#else
      const tvm::ffi::TensorView id_map,
      const tvm::ffi::TensorView cnt) {
    using namespace host;
    auto E_ = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(id_map);
    TensorMatcher({E_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(cnt);
    RuntimeCheck(E_.unwrap() == kFGTNumExperts, "ECFG select: id_map / cnt must have 896 entries");
    run_impl(router, bias, out_w, out_i, x_sf, topk_idx, staged_w, route_error, pad, has_pad, routed_scaling_factor, renormalize,
             apply_scale, block_size, latent, num_experts, mode, static_cast<const int32_t*>(id_map.data_ptr()), static_cast<int32_t*>(cnt.data_ptr()));
#endif
  }
};

}  // namespace wcore_fe6
}  // namespace sglang
