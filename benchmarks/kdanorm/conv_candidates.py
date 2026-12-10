"""Same-input AK convolution versus token-parallel Triton tiles."""

from kda_cases import make_conv, WIDTH, SEQ_LENS


def make_cases(torch, device):
    from conv_tile_impl import conv_tile

    base = make_conv(torch, device)
    inputs = base["inputs"]
    reference = base["fn"]().clone()
    state_ref = inputs["states"].clone()
    yield base
    for bt, bc, warps in [(8,128,4), (8,256,4), (16,128,4), (16,256,4),
                          (16,512,8), (32,128,4), (32,256,8)]:
        def run(bt=bt, bc=bc, warps=warps):
            return conv_tile(inputs["qkv"].T, inputs["weight"], inputs["states"],
                             inputs["cache_indices"], inputs["has_initial"], inputs["starts"],
                             SEQ_LENS, WIDTH, bt=bt, bc=bc, warps=warps)

        def check(fn=run):
            out = fn()
            diff = (out.float() - reference.float()).abs()
            return dict(bitwise=bool(torch.equal(out, reference)),
                        state_bitwise=bool(torch.equal(inputs["states"], state_ref)),
                        max_abs=diff.max().item(),
                        max_rel=(diff / reference.float().abs().clamp_min(1e-6)).max().item())

        case = dict(base)
        case.update(name=f"conv_tile_t{bt}_c{bc}_w{warps}", fn=run, check=check,
                    note="token-parallel same tap order and AK ex2ftz SiLU; logical traffic excludes redundant L1 tap loads")
        yield case
