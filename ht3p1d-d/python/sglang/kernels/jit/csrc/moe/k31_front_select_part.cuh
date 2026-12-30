// K3.1 FRONT_GRAPH RPART v0.1 (wcore WCORER331.3, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; NVIDIA-private, rule 25).
// The RPART select: the served FRONT_GRAPH select stage (k31_front_select_stage.cuh 20715664, front_select_stage_kernel) reading the
// partials router's plane-interleaved workspace: row m's S planes sit at logits + m x logits_stride + p x 896 (logits_stride >= S x 896).
// After PDLWaitPrimary each thread loads its own 896 / kBlockSize logits from every plane, sums them in fixed order
// ((p0 + p1) + p2) + .. (at S = 4 this is the served cg2 owner + peer 1 + peer 2 + peer 3 order), stores the sums to its own slots of a
// shared row buffer and runs the served fgt_select_topk unchanged on that buffer (a params copy with logits = the buffer, stride 0).
// Dead-row blocks, the scale pad columns and the pad rows are the served select's. Planes 1, 2, 4 or 8.
// Sync: the served placement (PDLWaitPrimary first, then the early trigger); the row buffer is written and read by the same thread
// (the select's own AlignedVector slot tx), so it adds no edge; the select's own barriers are the served ones.
// wexp ECFG v0.1 (ECOUNT v0.1.3, WEXPR349.14, 12-08 PST, Claude Code; VR200 internal; RIG ONLY): kCount + run_mapped_counted
// (params.id_map, sp.cnt: route_radix fgt_select_topk's mapped + counted logic); kCount false, nullptr / nullptr = the served code.
#pragma once

#include "moe/route_radix.cuh"

namespace sglang {
namespace wcore_rpart {

template <bool kUsePDL, uint32_t kBlockSize, bool kEarlyTrigger, int kPlanes, bool kCount = false>  // wexp ECFG: kCount
__global__ __launch_bounds__(kBlockSize) void front_select_stage_part_kernel(
    const __grid_constant__ MoEFrontParams params, const __grid_constant__ MoEFrontStageParams sp, const int sf_from) {
  using namespace device;
  using T = MoEFrontTrait<kBlockSize>;
  using V = AlignedVector<fp32x2_t, T::kVecSize / 2>;
  __shared__ typename T::Smem smem;
  __shared__ alignas(16) fp32_t rowbuf[T::kNumExperts];
  const uint32_t tx = threadIdx.x;
  const int m = (int)blockIdx.x;

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) PDLTriggerSecondary<kUsePDL>();

  if (m >= params.M) {  // served dead-row blocks
    const long long base = (long long)params.M + (long long)(m - params.M) * kStageDeadRows;
    for (int i = (int)tx; i < kStageDeadRows * (int)T::kTopK; i += (int)kBlockSize) {
      const long long row = base + i / (int)T::kTopK;
      if (row < (long long)sp.capacity) sp.idx[row * T::kTopK + i % (int)T::kTopK] = -1;
    }
    return;
  }
  for (int c = sf_from + (int)tx; c < sp.sf_cols; c += (int)kBlockSize) sp.x_sf[(long long)m * sp.sf_stride + c] = 0;

  const fp32_t* row = params.logits + (long long)m * params.logits_stride;
  V pv[kPlanes];
#pragma unroll
  for (int p = 0; p < kPlanes; ++p) pv[p].load(row + p * (int)T::kNumExperts, tx);
  V acc = pv[0];
#pragma unroll
  for (int p = 1; p < kPlanes; ++p) {
#pragma unroll
    for (uint32_t i = 0; i < T::kVecSize / 2; ++i) {
      acc[i].x = acc[i].x + pv[p][i].x;
      acc[i].y = acc[i].y + pv[p][i].y;
    }
  }
  acc.store(rowbuf, tx);
#ifdef SGLANG_K31_ONLINE_EPLB
  // The logical lane may read a physical slot written by another warp.
  __syncthreads();
#endif

  MoEFrontParams q = params;
  q.logits = rowbuf;
  q.logits_stride = 0;
  fgt_select_topk<kUsePDL, T, true, kCount>(q, smem, m, tx, tx / 32, tx % 32, &sp);  // wexp ECFG: kCount  // row m's outputs; its logits load reads rowbuf
}

template <bool kUsePDL, bool kEarlyTrigger>
struct FrontSelectStagePart {
  static void
  run_impl(const tvm::ffi::TensorView router,       // [M, 896] fp32 view of plane 0; row stride >= planes x 896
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
      int64_t planes,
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
    RuntimeCheck(E_.unwrap() == kFGTNumExperts && K_.unwrap() == kFGTTopK, "RPART select: E=896, topk=16");
    RuntimeCheck(router.stride(0) % 8 == 0, "RPART select: router row stride must be a multiple of 8");
    RuntimeCheck(router.stride(0) >= planes * (int64_t)kFGTNumExperts, "RPART select: row stride below planes x 896");
    RuntimeCheck(topk_idx.stride(0) == kFGTTopK && staged_w.stride(0) == kFGTTopK, "RPART select: staged routes row-dense");
    RuntimeCheck(R2_.unwrap() == 2 && C >= M && num_experts > 0, "RPART select: route_error [2], C >= M, num_experts > 0");
    RuntimeCheck(latent % 256 == 0 && static_cast<int>(SF_.unwrap()) >= latent / 32, "RPART select: latent / sf_cols");
    RuntimeCheck(mode == 0, "RPART select: mode 0 only");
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
    RuntimeCheck(block_size == 224 || block_size == 448, "RPART select: block_size 224 or 448");
#define WCORE_RPART_LAUNCH(BS, P) \
  if (ecfg_cnt != nullptr) { \
    LaunchKernel(grid, BS, device.unwrap()) \
        .enable_pdl(kUsePDL)(front_select_stage_part_kernel<kUsePDL, BS, kEarlyTrigger, P, true>, params, sp, sf_from); \
  } else \
    LaunchKernel(grid, BS, device.unwrap()) \
        .enable_pdl(kUsePDL)(front_select_stage_part_kernel<kUsePDL, BS, kEarlyTrigger, P>, params, sp, sf_from)
#define WCORE_RPART_BS(P)         \
  if (block_size == 448) {       \
    WCORE_RPART_LAUNCH(448, P);   \
  } else {                       \
    WCORE_RPART_LAUNCH(224, P);   \
  }
    switch (planes) {
      case 1:
        WCORE_RPART_BS(1);
        break;
      case 2:
        WCORE_RPART_BS(2);
        break;
      case 4:
        WCORE_RPART_BS(4);
        break;
      case 8:
        WCORE_RPART_BS(8);
        break;
      default:
        RuntimeCheck(false, "RPART select: planes must be 1, 2, 4 or 8");
    }
#undef WCORE_RPART_BS
#undef WCORE_RPART_LAUNCH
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
      int64_t mode,
      int64_t planes) {
    run_impl(router, bias, out_w, out_i, x_sf, topk_idx, staged_w, route_error, pad, has_pad, routed_scaling_factor, renormalize,
             apply_scale, block_size, latent, num_experts, mode, planes, nullptr, nullptr);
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
      int64_t planes,
#ifdef SGLANG_K31_ONLINE_EPLB
      const tvm::ffi::TensorView id_map) {
    using namespace host;
    auto E_ = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(id_map);
    RuntimeCheck(E_.unwrap() == kFGTNumExperts, "Online select needs 896 entries");
    run_impl(router, bias, out_w, out_i, x_sf, topk_idx, staged_w, route_error, pad, has_pad, routed_scaling_factor, renormalize,
             apply_scale, block_size, latent, num_experts, mode, planes, static_cast<const int32_t*>(id_map.data_ptr()), nullptr);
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
             apply_scale, block_size, latent, num_experts, mode, planes, static_cast<const int32_t*>(id_map.data_ptr()), static_cast<int32_t*>(cnt.data_ptr()));
#endif
  }
};

}  // namespace wcore_rpart
}  // namespace sglang
