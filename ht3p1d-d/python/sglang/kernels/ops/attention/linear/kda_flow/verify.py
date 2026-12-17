# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/kda/sp.py (SpKdaCore._operands /
# prepare_caches / run, decode_conv_weight) and .../specialized_decode/recoverssm/context.py (allocate_records).
# wkda WKDAR153.6 KFP step 2 (Claude Code, 11-30 PST; VR200 internal; rule 25 internal only): KdaFlow verify on OUR target-verify
# tensors, no packed in-projection and no SpKdaCore / vLLM layer object:
#   x      = mixed_qkv [R, 9216] (any row stride; KDAMX: a view of the [R, 12288] q|k|v|g GEMM)
#   gate   = the o_norm gate [R, 3072] (_k3_onorm_gate: the g view of that GEMM)
#   f_a    = forget_gate under defer_f_b [R, 128]; beta = raw beta [R, 24] (KDAMX: a view of the side GEMM, row stride 256)
#   conv   = mamba conv[0] per layer [slots, 9216, W] dim-first (SGLANG_K31_KDA_CONV_DS_WINDOW = W >= q + 2, KFP step 1)
#   state  = mamba temporal per layer [slots, 24, 128, 128] FP32 (ours: [HV, V, K]; KdaFlow reads the same orientation, U-KFP2 checks)
#   slots  = the batch's mamba cache indices as [n, 1] int32 (slot 0 = our dummy slot = KdaFlow's null slot: never loaded or stored)
#   record_rows = the same mamba cache indices [n] int32 (record slot = mamba slot); pending = kda_fold_pending (per slot, int32)
#   accepted = ones [n] int32 (deferred RecoverSSM: the commit's conv compaction is folded into the window offset pending - 1)
# Commit after sampling under the word: pending[slot] = accept_lens (incl. the bonus token), no state fold, no conv rollback
# (record_kda_pending, which our PENDING_FOLD commit already runs). Admission: pending[slot] = 0 (reset_kda_pending).
import torch

K = 128


def kflow_modules():
    """(flow, sp, host) of KdaFlow: the vendored copy in our tree once it lands, else vLLM's module path (unit kits: vshim)."""
    try:
        from sglang.kernels.ops.attention.linear.kda_flow import flow, host, sp  # vendored (KFP step 2b)
    except ImportError:
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import host
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import flow, sp
    return flow, sp, host


def allocate_kfp_records(num_slots, heads, q, device):
    """KdaFlow records of one layer indexed by record slot (= mamba slot 0..num_slots-1): correction [slot, H, q, 128] FP32 and
    key + raw gate [slot, H, q, 256] BF16, each a view one row into its allocation (row -1: scratch, as vLLM's allocate_records)."""
    shape = (1 + num_slots, heads, q)
    return (
        torch.empty((*shape, K), dtype=torch.float32, device=device)[1:],
        torch.empty((*shape, 2 * K), dtype=torch.bfloat16, device=device)[1:],
    )


def decode_conv_weight(conv_weights):
    """[3 * D, 4] (our layer.conv_weights, FP32) -> KdaFlow's [3, 4, D] (Q, K, V) decode layout."""
    width = conv_weights.shape[-1]
    return conv_weights.detach().reshape(3, -1, width).transpose(1, 2).contiguous()


def _no_growth_in_capture(name, size):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"KfpVerify: {name} buffer too small for {size} during CUDA graph capture (size it before capture)")


class KfpVerify:
    """One KDA layer's KdaFlow verify (deferred RecoverSSM, q = 2..8, 24 heads, FP32 state) over our tensors. Compiles one
    executable per operand-layout set (sp.executable caches by specs); compile before graph capture (warmup)."""

    def __init__(self, *, q, conv_weights, A_log, dt_bias, f_b_weight, norm_weight, norm_eps, lower_bound, records, mx_out=False,
                 accepted=None, staged=None):
        flow, sp, host = kflow_modules()
        self.flow, self.sp, self.host = flow, sp, host
        self.q = q
        self.heads = heads = A_log.numel()
        self.dim = heads * K
        dev = dt_bias.device
        self.device = dev
        if q not in flow.FLOW_TOKENS:
            raise ValueError(f"KdaFlow serves q {flow.FLOW_TOKENS}, not {q}")
        if tuple(conv_weights.shape) != (3 * self.dim, 4) or conv_weights.dtype != torch.float32:
            raise ValueError(f"conv weights {tuple(conv_weights.shape)} {conv_weights.dtype}: [3 D, 4] FP32 only")
        if tuple(f_b_weight.shape) != (self.dim, K) or f_b_weight.dtype != torch.bfloat16:
            raise ValueError(f"f_b weight {tuple(f_b_weight.shape)} {f_b_weight.dtype}: [D, 128] BF16 only")
        if lower_bound is None:
            raise ValueError("KdaFlow needs a bounded gate (lower_bound)")
        corr, kg = records
        if tuple(corr.shape[1:]) != (heads, q, K) or tuple(kg.shape[1:]) != (heads, q, 2 * K):
            raise ValueError(f"records {tuple(corr.shape)} / {tuple(kg.shape)}")
        self.records = (corr, kg)
        a_log = A_log.detach().reshape(-1)
        dt = dt_bias.detach().reshape(-1)
        # (conv_w, bias placeholder (unread: no conv bias), F_B, A_log, dt_bias, FP32 o_norm weight), as SpKdaCore.weights
        self.weights = (decode_conv_weight(conv_weights), dt, f_b_weight.detach(), a_log, dt,
                        norm_weight.detach().float().contiguous())
        import cutlass

        self.scalars = tuple(cutlass.Float32(v) for v in (float(lower_bound), 128 ** -0.5, float(norm_eps)))
        self.mx_out = mx_out
        # accepted (ones, int32) and the staged BF16 output of the MX path: buffers the backend owns and shares across layers,
        # sized once before graph capture (v0.2; Y-8: no buffer may be reallocated while a CUDA graph is captured).
        self.staged = staged
        self.accepted = accepted
        self._checked = set()

    def _scratch(self, rows):
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        if not self.flow.split_for(self.q, self.heads * (rows // self.q), sms, rows // self.q):  # KFNS v0.1: requests
            return ()
        # One per device and q, shared by all layers (sp.SpKdaCore._scratch).
        key = (str(self.device), self.q)
        bank = self.sp._SPLIT_SCRATCH
        if key not in bank:
            bank[key] = torch.empty((self.flow.split_rows(sms), self.flow.split_words(self.q)), dtype=torch.float32,  # KFSA
                                    device=self.device)
        return (bank[key],)

    def operands(self, *, x, gate, f_a, beta, conv, state, slots, accepted, record_rows, pending, out, mx=()):
        """Kernel tensors in launch order (SpKdaCore._operands): 13 before the scalars, then F_B, accepted, the records,
        record rows, pending, (mx) MXFP8 bytes + scales, (phase split) scratch."""
        w, bias, fb, a_log, dt, norm = self.weights
        ops = (x, w, bias, conv, f_a, beta, a_log, dt, slots, state, out, gate, norm)
        if getattr(self.flow, "FUSED_SWZ", False):  # wkda KFSB v0.1: a fused build reads F_B rows rotated (flow.fb_operand)
            fb = self.flow.fb_operand(self, fb, self.q, self.heads, x.shape[0], self.device)
        tail = (fb, accepted, *self.records, record_rows, pending, *mx, *self._scratch(x.shape[0]))
        if getattr(self.flow, "PAGE_SEG", 0):  # wkda KFPSW v0.1: the state pool's page map (TMA descriptor), after every operand
            tail = tail + (self.flow.page_map_operand(state, self.device),)
        return ops + tail

    def run(self, *, x, gate, f_a, beta, conv, state, cache_indices, pending, out=None, mx=None, record_rows=None):
        """Verify R = n q rows. ``out`` [R, D] BF16 (o_norm-gated o_proj input) or ``mx`` = (E4M3 bytes [R, D] uint8 view, F8_128x4
        scales uint8) with the BF16 output staged in self.staged. ``cache_indices`` [>= n] int32 mamba slots (record slot = mamba
        slot)."""
        rows = x.shape[0]
        n = rows // self.q
        if rows % self.q or rows <= 0:
            raise ValueError(f"{rows} rows are not whole requests of q {self.q}")
        idx = cache_indices[:n]
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        slots = idx.reshape(n, 1)
        if self.accepted is None or self.accepted.shape[0] < n:
            _no_growth_in_capture("accepted", n)
            self.accepted = torch.ones(max(n, 256), dtype=torch.int32, device=self.device)
        mxt: tuple = ()
        mxf = False  # wkda KFMX4 v0.1: the executable's mx (True = MXFP8 bytes [R, D], 4 = MXFP4 bytes [R, D / 2])
        target = out
        if mx is not None:
            if self.staged is None or self.staged.shape[0] < rows:
                _no_growth_in_capture("staged", rows)
                self.staged = torch.empty((max(rows, 512), self.dim), dtype=torch.bfloat16, device=self.device)
            target = self.staged[:rows]
            mxt = (mx[0], mx[1])
            mxf = True
            if mx[0].dim() == 2 and mx[0].shape[-1] * 2 == self.dim:  # wkda KFMX4 v0.1: packed E2M1 bytes = MXFP4 output
                if not getattr(self.flow, "MX4", 0):
                    raise ValueError("KfpVerify: MXFP4 output buffers need SGLANG_K31_KDA_KFLOW_MX4")
                mxf = 4
        tensors = self.operands(x=x, gate=gate, f_a=f_a, beta=beta, conv=conv, state=state, slots=slots,
                                accepted=self.accepted[:n], record_rows=idx if record_rows is None else record_rows[:n],
                                pending=pending, out=target, mx=mxt)  # record_rows: unit mutants only
        specs = tuple(map(self.host.layout, tensors))
        if specs not in self._checked:
            self.sp.check_conv_cache(conv, self.dim, True, "KfpVerify")  # sp.py imports it from window.py
            self._checked.add(specs)
        kernel = self.sp.executable(specs, "flow", self.heads, self.q, True, False, self.device.index, mxf)
        views = tuple(self.host.to_cute(t, 16) for t in tensors)
        kernel(*views[:13], *self.scalars, *views[13:], self.host.stream(self.device))
        return target
