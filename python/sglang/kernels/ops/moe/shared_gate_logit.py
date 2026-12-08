"""L49: the shared-expert gate logit per row, dot(hidden[row], w) in fp32 (the reduction of
`_fused_gate_sigmoid_mul_add_kernel` at H 2560: one program a row, BLOCK 4096, 16 warps), stored bf16 for
the fused RS (`rs_inject.run_fin(..., sp_gate=)` applies the sigmoid)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_logit_kernel(h_ptr, w_ptr, out_ptr, H: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    h = tl.load(h_ptr + pid * H + offs, mask=mask, other=0.0).to(tl.float32)
    tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + pid, tl.sum(h * w, axis=0).to(tl.bfloat16))


def shared_gate_logit(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty(hidden.shape[0], dtype=torch.bfloat16, device=hidden.device)
    _gate_logit_kernel[(hidden.shape[0],)](hidden, weight, out, H=hidden.shape[1], BLOCK=4096, num_warps=16,
                                           launch_pdl=True)
    return out
