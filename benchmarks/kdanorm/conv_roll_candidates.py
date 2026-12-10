"""Roll8/16 batch preloads, retaining served scalar tap arithmetic."""
from kda_cases import make_conv


def make_cases(torch, device):
    import sglang.kernels.ops.mamba.causal_conv1d_triton as mod
    from conv_roll_impl import conv_roll8, conv_roll16

    base = make_conv(torch, device)
    reference = base["fn"]().clone()
    yield base
    for roll, kernel in ((8,conv_roll8), (16,conv_roll16)):
        for bm, bn, warps in ((32,256,4), (64,256,4), (64,512,4), (128,512,4), (64,1024,4)):
            def run(kernel=kernel, bm=bm, bn=bn, warps=warps):
                old_kernel, old_launch = mod._causal_conv1d_fwd_kernel, mod.FWD_WIDE_LAUNCH
                try:
                    mod._causal_conv1d_fwd_kernel = kernel
                    mod.FWD_WIDE_LAUNCH = bm,bn,warps,True
                    return base["fn"]()
                finally:
                    mod._causal_conv1d_fwd_kernel, mod.FWD_WIDE_LAUNCH = old_kernel, old_launch

            def check(fn=run):
                out=fn()
                diff=(out.float()-reference.float()).abs()
                return dict(bitwise=bool(torch.equal(out,reference)), max_abs=diff.max().item(),
                            max_rel=(diff/reference.float().abs().clamp_min(1e-6)).max().item())

            yield {**{k:v for k,v in base.items() if k not in ("graph","results","timed_calls")},
                   "name":f"conv_roll{roll}_m{bm}_n{bn}_w{warps}","fn":run,"check":check,
                   "note":"Served AK code cloned with batch8/16 preloads and identical ordered four-tap math; shared prefix-state barrier retained"}
