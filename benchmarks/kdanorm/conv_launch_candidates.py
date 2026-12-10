"""Same AK arithmetic, alternative serial-token launch geometry."""

from kda_cases import make_conv


def make_cases(torch, device):
    import sglang.kernels.ops.mamba.causal_conv1d_triton as mod

    base = make_conv(torch, device)
    reference = base["fn"]().clone()
    yield base
    for bm, bn, warps in [(16,512,4), (32,512,4), (128,512,4), (256,512,4),
                          (32,256,4), (64,256,4), (128,256,4),
                          (32,1024,4), (64,1024,4), (128,1024,4),
                          (64,512,8), (64,1024,8)]:
        def run(bm=bm, bn=bn, warps=warps):
            previous = mod.FWD_WIDE_LAUNCH
            try:
                mod.FWD_WIDE_LAUNCH = (bm, bn, warps, True)
                return base["fn"]()
            finally:
                mod.FWD_WIDE_LAUNCH = previous

        def check(fn=run):
            out = fn()
            d = (out.float()-reference.float()).abs()
            return dict(bitwise=bool(torch.equal(out, reference)), max_abs=d.max().item(),
                        max_rel=(d/reference.float().abs().clamp_min(1e-6)).max().item())

        yield {**{k:v for k,v in base.items() if k not in ("graph", "results", "timed_calls")},
               "name":f"conv_launch_m{bm}_n{bn}_w{warps}", "fn":run, "check":check,
               "note":"Identical served AK kernel; only block geometry differs; serial roll4 retained"}
