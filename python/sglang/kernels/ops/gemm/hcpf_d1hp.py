"""D1 2b (opt-in): hcpf_finalize<4u> with the helper push, and the helper's reader.

D1 = C1 on 8 GPUs: mains 0-3 run every layer, helpers 4-7 hold the terminal fold, final norm and lm_head vocab/8.
main m (finalize_fold_hp): the served hcpf_finalize kernel (MoE finalize + shared gate + TP4 push all-reduce + HC
  fold), and right after its own push to the 4 mains, the same staged vector P_m to HR-P[par][m] on the 4 helpers.
helper (helper_fold): polls HR-P[par][0..3], reduce_vec in src order (bitwise the mains' y), then the served fold
  on its own residual / part / norm (the HP pre-feed), and zeroes its slots.
HR-P per helper: bf16 [2 parity][4 src mains][MAXR 8][2560]; zero = not ready (the push protocol's +0.0 sentinel: P_m
carries -0.0 for +0.0). par = *par & 1: a pass counter that advances once per pass on mains and helpers alike
(the SDS8 epoch word in D1). Both kernels are derived from hcpf_kern._CUDA's served kernel text at import, so the
finalize, exchange and fold arithmetic is the served source.
"""
from __future__ import annotations

import hashlib
import os

import torch

from sglang.kernels.ops.gemm import hcpf_kern as K

MAXR = 8
_SLOT = K.H * 2  # bytes per row


def _cut(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def _derive() -> str:
    c = K._CUDA
    k0 = c.index("template <\n    uint32_t kWorldSize,\n    uint32_t kHiddenDim,")
    k1 = c.index("template <\n    uint32_t kWorldSize,", k0 + 10)
    k2 = c.index("\n};\n", c.index("struct HcpfFinalize {")) + 1
    kern, host = c[k0:k1], c[k1:k2]
    sig = "const __grid_constant__ HcpfParams<kWorldSize, WeightT> p) {\n"
    push = "    ptx::st_relaxed_16B(staged, push_ptrs[i], vid);\n  }\n"
    main = _cut(_cut(kern, "void hcpf_finalize_kernel(", "void hcpf_finalize_hp_kernel("),
                sig, "const __grid_constant__ HcpfHpParams<kWorldSize, WeightT> q) {\n  const auto& p = q.p;\n")
    main = _cut(main, push, push + (
        "  {  // D1 2b: the same P_m to HR-P[par][r] on the 4 helpers\n"
        "    const int64_t hoff = static_cast<int64_t>(((static_cast<uint32_t>(*q.hp.par) & 1u) * 4u + r) * kD1MaxR) * kRowVecs;\n"
        "#pragma unroll\n"
        "    for (uint32_t i = 0; i < 4; ++i) ptx::st_relaxed_16B(staged, q.hp.base[i], hoff + vid);\n"
        "  }\n"))
    hlp = _cut(_cut(kern, "void hcpf_finalize_kernel(", "void hcpf_helper_fold_kernel("),
               sig, "const __grid_constant__ HcpfHpParams<kWorldSize, WeightT> q) {\n  const auto& p = q.p;\n")
    b0 = hlp.index("  if (row_idx == params.num_tokens) {")
    b1 = hlp.index("  const uint32_t vid = row_idx * kRowVecs + hvec;")
    hlp = hlp[:b0] + hlp[b1:]
    f0 = hlp.index("  StageVec staged = finalize_vec<")
    f1 = hlp.index("  barrier_cluster_arrive_relaxed();")
    hlp = hlp[:f0] + "  PDLTriggerSecondary<kUsePDL>();\n" + hlp[f1:]
    hlp = _cut(hlp, "    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);\n",
               "    poll_ptrs[i] = static_cast<uint8_t*>(q.hp.base[0]) + static_cast<int64_t>(((static_cast<uint32_t>("
               "*q.hp.par) & 1u) * 4u + i) * kD1MaxR) * kRowVecs * 16;\n")
    hlp = _cut(hlp, "  if (cluster_rank == 0) epoch.flip();\n", "")
    assert "epoch" not in hlp and "staged" not in hlp, "helper kernel still touches the push workspace"
    hs = _cut(host, "struct HcpfFinalize {", "struct HcpfD1Hp {")
    hs = _cut(hs, "      TensorView ss) {", "      TensorView ss,\n      int64_t hp0,\n      int64_t hp1,\n"
              "      int64_t hp2,\n      int64_t hp3,\n      TensorView par) {")
    hs = _cut(hs, "  run(CommunicatorRef ref,", "  run_main(CommunicatorRef ref,")
    hs = _cut(hs, "(hcpf_finalize_kernel<kWorldSize, kHiddenDim, kTopK, kClusterSize, kUsePDL, WeightT, kNpin, kGateEarly>, p);",
              "(hcpf_finalize_hp_kernel<kWorldSize, kHiddenDim, kTopK, kClusterSize, kUsePDL, WeightT, kNpin, kGateEarly>,\n"
              "            HcpfHpParams<kWorldSize, WeightT>{p, HcpfHelper{{reinterpret_cast<void*>(hp0), reinterpret_cast<void*>(hp1),\n"
              "            reinterpret_cast<void*>(hp2), reinterpret_cast<void*>(hp3)}, static_cast<const int32_t*>(par.data_ptr())}});")
    hs += r"""
  static void run_helper(
      TensorView out,
      TensorView residual,
      TensorView part,
      TensorView norm_weight,
      TensorView combined,
      TensorView yw,
      TensorView ss,
      TensorView hrp,
      TensorView par) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHiddenDim}).with_strides({kHiddenDim, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(out);
    TensorMatcher({T, 4 * kHiddenDim}).with_strides({4 * kHiddenDim, 1}).with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device).verify(residual).verify(combined).verify(yw);
    TensorMatcher({T, kNpin * 4}).with_strides({kNpin * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(part);
    TensorMatcher({T, kNpp * 4}).with_strides({kNpp * 4, 1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device)
        .verify(ss);
    TensorMatcher({4 * kHiddenDim}).with_strides({1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device)
        .verify(norm_weight);
    TensorMatcher({2, 4, kD1MaxR, kHiddenDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(hrp);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(par);
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens > 0 && num_tokens <= kD1MaxR);
    HcpfHpParams<kWorldSize, WeightT> q{};
    q.p.base.out = static_cast<bf16_t*>(out.data_ptr());
    q.p.base.num_tokens = num_tokens;
    q.p.hc = HcpfFold{
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(part.data_ptr()),
        static_cast<const bf16_t*>(norm_weight.data_ptr()),
        static_cast<bf16_t*>(combined.data_ptr()),
        static_cast<bf16_t*>(yw.data_ptr()),
        static_cast<float*>(ss.data_ptr()),
    };
    q.hp = HcpfHelper{{hrp.data_ptr(), nullptr, nullptr, nullptr}, static_cast<const int32_t*>(par.data_ptr())};
    LaunchKernel(dim3(num_tokens, kClusterSize), Trait::kBlockSize, out.device())
        .enable_pdl(kUsePDL)(hcpf_helper_fold_kernel<kWorldSize, kHiddenDim, kTopK, kClusterSize, kUsePDL, WeightT, kNpin, kGateEarly>, q);
  }
};
"""
    pre = r"""
namespace sglang {

constexpr uint32_t kD1MaxR = 8;

struct HcpfHelper {
  void* base[4];       // main: HR-P on helpers 4-7 (peer pointers); helper: base[0] = its own HR-P
  const int32_t* par;  // pass counter; parity = *par & 1
};

template <uint32_t kWorldSize, typename WeightT>
struct HcpfHpParams {
  HcpfParams<kWorldSize, WeightT> p;
  HcpfHelper hp;
};

"""
    return pre + main + "\n" + hlp + "\n" + hs + "\n}  // namespace sglang\n"


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    hdr = KERNEL_PATH / "csrc" / "distributed" / "all_reduce_fusion.cuh"
    data = (f'#include "{hdr}"\n' + K._CUDA + _derive()).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"hcpf_d1hp-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


_MODS: dict = {}


def _module(world: int, top_k: int, wdtype: torch.dtype, npin: int, ge: bool = True):
    key = (world, top_k, wdtype, npin, ge)
    mod = _MODS.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
        from sglang.kernels.ops.communication.all_reduce_fusion import default_cluster_size

        cluster = default_cluster_size(K.H)
        assert cluster * 2 == K.NPP, cluster
        args = make_cpp_args(world, K.H, top_k, cluster, is_arch_support_pdl(), wdtype, npin, ge)
        mod = load_jit("hcpf_d1hp", *args, cuda_files=[_source_path()],
                       cuda_wrappers=[("run_main", f"HcpfD1Hp<{args}>::run_main"),
                                      ("run_helper", f"HcpfD1Hp<{args}>::run_helper")])
        _MODS[key] = mod
    return mod


def build_hrp(group=None, world: int = 8):
    """Collective over the D1 group: this rank's HR-P (zeroed) and every rank's base address (rank order)."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    group = group or dist.group.WORLD
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = symm_mem.empty((2, 4, MAXR, K.H), dtype=torch.bfloat16, device=dev)
    buf.zero_()
    hdl = symm_mem.rendezvous(buf, group=getattr(group, "group_name", group))
    peers = [int(hdl.get_buffer(p, buf.shape, buf.dtype).data_ptr()) for p in range(world)]
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)
    return buf, peers


def finalize_fold_hp(gemm2_out, idx, weights, shared, gate, comm, res, part, normw, helpers, par):
    """Main m: K.finalize_fold (same bits) + P_m to HR-P[par][m] on the 4 helpers (helpers = 4 base addresses)."""
    rows = shared.shape[0]
    y = torch.empty_like(shared)
    comb = torch.empty((rows, K.HC * K.H), dtype=torch.bfloat16, device=shared.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, K.NPP * K.HC), dtype=torch.float32, device=shared.device)
    _module(comm.world_size, weights.shape[1], weights.dtype, part.shape[1] // K.HC, True).run_main(
        comm, y, gemm2_out, idx, weights, shared, gate, res, part, normw, comb, yw, ss, *[int(h) for h in helpers], par)
    return y, comb, yw, ss


def helper_fold(hrp, par, res, part, normw, top_k=10, wdtype=torch.bfloat16):
    """Helper: y = sum of HR-P[par][0..3] (src order) + the served fold; zeroes the slots it read."""
    rows = res.shape[0]
    y = torch.empty((rows, K.H), dtype=torch.bfloat16, device=res.device)
    comb = torch.empty((rows, K.HC * K.H), dtype=torch.bfloat16, device=res.device)
    yw = torch.empty_like(comb)
    ss = torch.empty((rows, K.NPP * K.HC), dtype=torch.float32, device=res.device)
    _module(4, top_k, wdtype, part.shape[1] // K.HC, True).run_helper(y, res, part, normw, comb, yw, ss, hrp, par)
    return y, comb, yw, ss
