"""Exact served SiTU+MXFP8 vector and CTA sizing sweep."""
from kda_cases import _randn


def make_cases(torch, device):
    from sglang.kernels.ops.activation.kimi_k3_situ_and_mul import situ_and_mul_mxfp8
    from sglang.kernels.jit.utils import load_jit, make_cpp_args, is_arch_support_pdl, get_activation_cuda_cflags
    x = _randn(torch, (16384, 12288), device, seed=121011)
    beta, linear_beta = 4.0, 25.0
    ref = situ_and_mul_mxfp8(x, beta, linear_beta)
    size = 16384 * 6144 * (4 + 1 + 1/32)
    base = dict(name="shared_situ_mxfp8", fn=lambda: situ_and_mul_mxfp8(x, beta, linear_beta),
                bytes=int(size), sol_ms=size/14.4e9, layers_stage=12,
                shape="T16384,D6144,BF16 dense gate/up; beta4,linear_beta25", note="Served default Vec16,CTA256")
    yield base
    for vec in (4, 8, 16, 32):
        for block in (128, 256, 512):
            if vec == 16 and block == 256:
                continue
            args = make_cpp_args(vec, is_arch_support_pdl(), block)
            module = load_jit("kdanorm_situ_tuning", *args, cuda_files=["kimi_k3/situ_and_mul.cuh"],
                              cuda_wrappers=[("run", f"SituAndMulMxfp8Kernel<{args}>::run")],
                              extra_cuda_cflags=get_activation_cuda_cflags())
            q = torch.empty((16384, 6144), dtype=torch.uint8, device=device)
            sf = torch.empty((16384*6144//32,), dtype=torch.uint8, device=device)
            def run(module=module, q=q, sf=sf):
                module.run(x, q, sf, beta, linear_beta, True)
                return q.view(torch.float8_e4m3fn), sf
            def check(fn=run):
                q, sf = fn()
                return dict(q_mismatch=int((q.view(torch.uint8) != ref[0].view(torch.uint8)).sum().item()),
                            scale_mismatch=int((sf != ref[1]).sum().item()), q_elements=q.numel(), scale_elements=sf.numel())
            yield {**base, "name": f"situ_vec{vec}_block{block}", "fn":run, "check":check,
                   "note":"Same served math and PDL, only vector width and CTA size changed"}
