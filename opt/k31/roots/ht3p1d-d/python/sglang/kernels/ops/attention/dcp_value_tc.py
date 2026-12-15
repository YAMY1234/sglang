# SPDX-License-Identifier: Apache-2.0
# wattn P7b (NVIDIA, 12-01-2026, K3.1 internal; Claude Code): SGLang adapter for vLLM's DcpValue. The kernel is vendored unchanged
# under k31v/ (Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/dcp_value.py); the call
# below follows wzhao18/vllm eafa84b50 .../cutedsl/dsa/dcp_stage.py run_value ("proj" partials, tcgen05 projection).
# Modified by NVIDIA (wattn WATTNR319.4 apply_b2s_v02, 12-09-2026, K3.1 internal): SGLANG_K31_DCPV_B2 host side (B2Host, the armed
# run and its gates at the end of this file; default off: dcp_value.B2 == 0 leaves every served path unchanged).
"""Knob SGLANG_K31_DCP_VALUE_TC (wattn P7b; "0" / unset = off = the served path unchanged).

"1": forward_mla's DSA DCP decode tail at ROWS_MIN..CAP rows on the V pre-projection path runs vLLM's DcpValue in place of
W_UV bmm -> push-combine (v3 / v3g, GCOMB gate, P7a counts): one kernel projects every gathered head's local latent rows through
W_UV on tcgen05, bulk-pushes the BF16 value rows and the LSEs to the head owner's Lamport mailbox (torch symmetric-memory peers,
no multicast), merges the owner's heads over the DCP sources (FP32 source weights exp2(lse - max) / sum, one BF16 rounding) and
multiplies by sigmoid(gate) in FP32. A row whose local count is 0 (P7a counts) or whose LSE is -inf / NaN (the served fixup, DP
padding rows) sends only an empty LSE.
"2": "1", and dsa_backend hands the trtllm-gen output and LSE with their 128 padded heads as views (no head-slice copy) when no DP
padding rows follow and the rows are in range; forward_mla copies them as before when the kernel does not take the batch.

Read once at import, the same on every rank; any other value raises. Setup is collective over the DCP group and runs outside CUDA
graph capture only (the DCP ranks attend the same rows, so every rank reaches it in the same call): one mailbox per device
(DcpMailbox "proj", [2, DCP, H, CAP, 128] BF16 + LSE), one gathered W_UV per layer ([DCP * H, 128, 512] BF16, latent
contiguous, DcpBox.gather_heads), one compiled kernel per (rows, head pitch, LSE base). Parity = the layer's DSA ordinal % 2
(ordinals in first-call order; vLLM providers.py: runtime.dsa_layers % 2). Logs on stderr: one 'SGLANG_K31_DCP_VALUE_TC ENGAGE'
line per compiled kernel, one 'SGLANG_K31_DCP_VALUE_TC FALLBACK <reason>' line per (process, reason)."""

import os
import sys

import torch

_WORD = os.environ.get("SGLANG_K31_DCP_VALUE_TC", "0")
if _WORD not in ("0", "1", "2"):
    raise ValueError(f"SGLANG_K31_DCP_VALUE_TC must be '0', '1' or '2', got {_WORD!r}")
WORD = int(_WORD)
ENABLED = WORD != 0
# Largest row count the mailbox holds (rows = attention rows of one DCP group, DP padding included); above it: the served tail.
CAP = int(os.environ.get("SGLANG_K31_DCP_VALUE_TC_CAP", "512"))
# dcp_value.TC_ROWS + 1: the tcgen05 projection (vLLM DSA_PARTIALS serves "proj" from 17 rows); below: the served tail.
ROWS_MIN = 17
LATENT, HEAD_DIM = 512, 128
# Unit plants only (wattn dcpv1; 0 = none, the only value a server uses): 1 gate zeroed, 2 LSE base flipped, 3 per-row counts
# ignored (all ones), 4 gathered W_UV head blocks rotated by one rank. Read at every call.
_PLANT = int(os.environ.get("SGLANG_K31_DCP_VALUE_TC_PLANT", "0"))
CALLS = [0]  # host-side kernel launches (eager calls + graph captures), for path checks
ZC_CALLS = [0]  # wattn P7a v3: launches that took P7a's per-row KV counts (SGLANG_K31_DCP_ZERO_IN_COMBINE; the served fixup skipped)
HANDED = [False]  # word 2: dsa_backend handed padded-head views for the batch forward_mla is about to read
_DEV = {}
_ORD = [0]
_LOGGED = set()


def _log(kind: str, text: str) -> None:
    if (kind, text) in _LOGGED:
        return
    _LOGGED.add((kind, text))
    print(f"SGLANG_K31_DCP_VALUE_TC {kind} {text} pid={os.getpid()}", file=sys.stderr, flush=True)


def _zlog(rows: int) -> None:
    # wattn P7a v3 proof line, once per process per row count: this launch took P7a's per-row KV counts.
    key = ("ZEROC", rows)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    print(f"SGLANG_K31_DCP_ZERO_IN_COMBINE ENGAGE form=dcpv rows={rows} pid={os.getpid()}", file=sys.stderr, flush=True)


def takes_rows(rows: int) -> bool:
    return ENABLED and ROWS_MIN <= rows <= CAP


def inplace_heads(rows: int, padding_rows: int) -> bool:
    """Word 2: whether dsa_backend may hand this batch's padded-head output and LSE as views (forward_mla reads them)."""
    return WORD == 2 and padding_rows == 0 and takes_rows(rows)


def take_handed() -> bool:
    handed = HANDED[0]
    HANDED[0] = False
    return handed


class _Device:
    """One device's mailbox (both parities), the all-ones totals, a never-read q mailbox (rearm=False) and compiled kernels."""

    def __init__(self, group, device: torch.device, size: int, heads: int):
        import torch.distributed._symmetric_memory as symm_mem

        from .k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import dcp_value as dv

        try:
            symm_mem.enable_symm_mem_for_group(group.group_name)
        except Exception:  # noqa: BLE001 (newer torch registers groups itself)
            pass
        self.dv, self.size, self.heads = dv, size, heads
        self.mail = dv.DcpMailbox(group, device, size, CAP, heads, dv.PROJECTED)
        self.totals = torch.ones(CAP, dtype=torch.int32, device=device)
        self.lens = torch.ones(CAP, dtype=torch.int32, device=device)
        self.qmail = torch.zeros(CAP * 128 * 576, dtype=torch.uint8, device=device)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.compiled = {}
        # SGLANG_K31_DCPV_B2 (wattn): the core's ready counters for this device (word on only; set up here, outside capture)
        self.b2host = B2Host(device, dv) if dv.B2 else None

    def kernel(self, rows: int, pitch: int, base_e: bool, device: torch.device):
        key = (rows, pitch, base_e)
        if key not in self.compiled:
            dv = self.dv
            gathered = self.size * self.heads
            self.compiled[key] = dv.compile_value(
                self.heads, self.size, rows, CAP, ((gathered, LATENT, HEAD_DIM),), self.heads * HEAD_DIM, device.index,
                sms=self.sms, q=1, dsa_heads=pitch, dsa_bf16=False, lse_base_e=base_e, partials=dv.PROJECTED,
                preprojected=False, rearm=False,
            )
            _log("ENGAGE", f"rows={rows} pitch_heads={pitch} base_e={int(base_e)} world={self.size} heads={self.heads} cap={CAP} "
                 f"sms={self.sms} layers={_ORD[0]}")
            if dv.B2 and dv.b2_takes(rows):
                print(f"SGLANG_K31_DCPV_B2 ENGAGE word={dv.B2} rows={rows} pitch_heads={pitch} base_e={int(base_e)} "
                      f"stride={dv.B2_STRIDE} pid={os.getpid()}", file=sys.stderr, flush=True)
        return self.compiled[key]


def _lens(st: _Device, zero_counts, rows: int) -> torch.Tensor:
    """Per-row local KV counts (P7a) for every row; without P7a all ones (the served fixup already gave empty rows -inf LSE)."""
    if zero_counts is None or _PLANT == 3:
        return st.totals[:rows]
    counts = zero_counts[0]
    n = counts.shape[0]
    if counts.dtype != torch.int32 or counts.dim() != 1 or n > rows:
        raise RuntimeError(f"SGLANG_K31_DCP_VALUE_TC: counts {tuple(counts.shape)} {counts.dtype} for {rows} rows")
    if n == rows and counts.is_contiguous():
        return counts
    if counts.is_contiguous() and counts.untyped_storage().nbytes() >= (counts.storage_offset() + rows) * 4:
        # DP padding rows after the counts read what follows in the buffer: their LSE is -inf, so they send the empty LSE.
        return counts.as_strided((rows,), (1,))
    st.lens[:n].copy_(counts)
    st.lens[n:rows].fill_(1)
    return st.lens[:rows]


def run_for_module(module, attn_output, lse, zero_counts, cp_group, *, base_e: bool, attention_output_gate=None):
    """forward_mla's DSA DCP decode tail under the word: ``attn_output`` [rows, DCP * H, 512] BF16 latent rows (head pitch P =
    stride(0) / 512: DCP * H for the served slice copy, 128 for word 2's views), ``lse`` [rows, DCP * H] FP32 with the same pitch,
    ``zero_counts`` P7a's (counts, cu_seqlens) or None. Returns this rank's gated heads [rows, H * 128] BF16, or None for the served
    path (then nothing was consumed: the layer's pending gate is taken only once the kernel will run)."""
    rows = attn_output.shape[0]
    if not takes_rows(rows):
        return None
    size, heads = cp_group.world_size, module.num_local_heads
    gathered = size * heads
    if attention_output_gate is not None or getattr(module, "_dcpv_take_gate", None) is None:
        _log("FALLBACK", "no_gate_hook")
        return None
    if (
        attn_output.dim() != 3
        or tuple(attn_output.shape[1:]) != (gathered, LATENT)
        or attn_output.dtype != torch.bfloat16
        or attn_output.stride(2) != 1
        or attn_output.stride(1) != LATENT
        or attn_output.stride(0) % LATENT
    ):
        _log("FALLBACK", f"latent_layout shape={tuple(attn_output.shape)} stride={attn_output.stride()}")
        return None
    pitch = attn_output.stride(0) // LATENT
    if (
        pitch < gathered
        or lse is None
        or lse.dtype != torch.float32
        or tuple(lse.shape) != (rows, gathered)
        or lse.stride() != (pitch, 1)
    ):
        _log("FALLBACK", f"lse_layout pitch={pitch}")
        return None
    w_vc = module.w_vc
    if tuple(w_vc.shape) != (heads, LATENT, HEAD_DIM) or w_vc.dtype != torch.bfloat16:
        _log("FALLBACK", f"w_vc {tuple(w_vc.shape)} {w_vc.dtype}")
        return None
    device = attn_output.device
    capturing = torch.cuda.is_current_stream_capturing()
    st = _DEV.get(device.index)
    if st is None:
        if capturing:
            _log("FALLBACK", "setup_under_capture")
            return None
        st = _DEV[device.index] = _Device(cp_group.device_group, device, size, heads)
    w_uv = getattr(module, "_dcpv_w_uv", None)
    if w_uv is None:
        if capturing:
            _log("FALLBACK", "weights_under_capture")
            return None
        w_uv = st.dv.gather_heads(w_vc, size, cp_group.device_group)  # [DCP * H, 512, 128] view, latent contiguous
        if _PLANT == 4:
            w_uv = torch.roll(w_uv.transpose(1, 2), heads, 0).contiguous().transpose(1, 2)
        module._dcpv_w_uv = w_uv
        module._dcpv_parity = _ORD[0] % 2
        _ORD[0] += 1
    plant_base = (not base_e) if _PLANT == 2 else base_e
    key = (rows, pitch, plant_base)
    if key not in st.compiled and capturing:
        _log("FALLBACK", f"compile_under_capture rows={rows} pitch={pitch}")
        return None
    kernel = st.kernel(rows, pitch, plant_base, device)
    gate = module._dcpv_take_gate(rows, heads * HEAD_DIM)
    if gate is None:
        _log("FALLBACK", "no_pending_gate")
        return None
    if _PLANT == 1:
        gate = torch.zeros_like(gate)
    import cutlass

    from .k31v.models.common.ops.moe_tail_fusion.primitives import to_cute
    from .k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import stream as cstream

    lens = _lens(st, zero_counts, rows)
    zc = zero_counts is not None and _PLANT != 3
    out = torch.empty((rows, heads * HEAD_DIM), dtype=torch.bfloat16, device=device)
    latent = attn_output.as_strided((rows, 1, gathered, LATENT), (pitch * LATENT, 0, LATENT, 1))
    lse_v = lse.as_strided((rows, 1, gathered), (pitch, 0, 1))
    parity = module._dcpv_parity
    mail = st.mail
    qmail = st.qmail[: CAP * pitch * 576].view(CAP, pitch, 576)
    args = (
        to_cute(latent), to_cute(lse_v, 4), to_cute(lens, 4), to_cute(mail.partial[parity]), to_cute(mail.lse[parity], 4),
        to_cute(mail.peers, 8), to_cute(mail.lse_peers, 8), to_cute(qmail), to_cute(w_uv), to_cute(gate),
        to_cute(st.totals[:rows], 4), to_cute(out), cutlass.Int32(parity), cutlass.Int32(cp_group.rank_in_group),
        cstream(device),
    )
    if st.dv.B2 and st.dv.b2_takes(rows):  # SGLANG_K31_DCPV_B2: an armable instance takes args[14]; 0 = not armed
        args = args[:-1] + (cutlass.Int64(0), args[-1])
    kernel(*args)
    CALLS[0] += 1
    if zc:
        ZC_CALLS[0] += 1
        _zlog(rows)
    return out

# ---- SGLANG_K31_DCPV_B2 host side (wattn WATTNR319.4 apply_b2s_v02) ----
# Form B2 host side v0.5 (wattn WATTNR320.3, 12-09 PST: v0.4 + one host-side counter for b2boot3's T_CALLS: with
# SGLANG_K31_DCPV_B2_LOG_CALLS=N > 0, every armed launch also counts into B2_ROWS[(rows, capture)] and prints one
# 'SGLANG_K31_DCPV_B2 ROWS rows=R capture=C armed=K rank=r pid=p' line when that bucket's count K is 1, 2, 4, 8, ... (unsampled:
# every (rows, capture) bucket that ever arms prints at least its first armed launch). No other change; nothing with the word off.)
# Form B2 host side v0.4 (wattn WATTNR319.6, 12-09 PST: v0.3 + K-3 path-proof lines only: one 'SGLANG_K31_DCPV_B2 ENGAGE' line per process
# when the word is on, and with SGLANG_K31_DCPV_B2_LOG_CALLS=N one 'SGLANG_K31_DCPV_B2 CALL' line for each of the first N armed launches of
# a process and every 1024th after (host side: eager calls and graph captures; replays run no Python). No other change.)
# Form B2 host side v0.3 (wattn WATTNR319.4; v0.2 + wcore's served core interface of 12-09 17:23:35: b2_ready = (mine, other, armed_rows)
# and the core's arm pre-check b2_refusal before the gate is taken; v0.2 = v0.1 + F3 / F4 wiring + LEAD 17:08:29 (iii)): the MLA core releases per-row-block ready
# counters and DcpValue acquires them instead of waiting for the whole core grid. Nothing below runs while B2_ON is False.
# Per DCP layer of a forward (forward_mla, dsa_backend):
#   1. forward_mla, before the core, when the DcpValue call-site predicate holds: b2_offer(module, forward_batch, device). The first
#      offer of a forward opens a window (a forward); a forward arms only when the previous window that started at the same layer
#      closed clean with an even, non-zero offer count (all or none, review N-4; a layer without W_UV never arms, and an odd armed
#      count is repaired at the close: zeroed in eager, a raise for a captured window).
#   2. dsa_backend._forward_prims_ts, right before the core launch: b2_take_offer(layer, rows, padding_rows, device, core_refusal)
#      -> (mine, other, rows) for PrimsTSSparseMLA.forward(b2_ready=...), or None. It asks the core first (core_refusal() =
#      prims_ts.b2_refusal(rows=, heads=, width=): None = the core can arm this shape), then takes the layer's gate HERE (g_proj /
#      alt-stream join / GQF1 copy run before the core, review R-3 b) and arms.
#   3. forward_mla, after the core: b2_after_core(module, device) -> True when this layer's core ran armed; then
#      run_for_module_armed(...) right away (nothing launched in between, review R-3), which raises rather than fall back (C5).
#   4. dsa_backend, before every CUDA graph capture or replay (outside the graph): b2_before_graph(device) closes the open window and
#      zeroes the counters if an eager forward left them dirty (review R-4).
# Rig harnesses without forward_mla: b2_offer with any token object, then b2_arm(module, device, rows, heads) + the producer, then
# run_for_module_armed(..., gate=...).

import weakref  # noqa: E402 (SGLANG_K31_DCPV_B2: forward windows hold their forward batch weakly)

B2_WORD = int(os.environ.get("SGLANG_K31_DCPV_B2", "0") or "0")  # the same parse as dcp_value.B2 (B2Host asserts they agree)
B2_ON = ENABLED and B2_WORD != 0
B2_CALLS = [0]  # armed DcpValue launches (eager calls + graph captures), for path checks and the boot log's counter
import sys  # noqa: E402 (SGLANG_K31_DCPV_B2 path-proof lines go to stderr, as the served _log does)

B2_LOG = int(os.environ.get("SGLANG_K31_DCPV_B2_LOG_CALLS", "0") or "0")  # K-3 per-call lines: first N armed launches, then every 1024th
B2_ROWS = {}  # v0.5: (rows, capture) -> armed launches of this process (counted only when B2_LOG > 0)


def _b2_line(kind: str, text: str) -> None:
    print(f"SGLANG_K31_DCPV_B2 {kind} {text} pid={os.getpid()}", file=sys.stderr, flush=True)


if B2_ON:
    _b2_line("ENGAGE", f"word={B2_WORD} log_calls={B2_LOG}")


class B2Host:
    """Form B2 host state for one device and one stream.

    ``buf``: the ready counters, u32 [2 sets][16 blocks] (``stride`` words between blocks), zeroed at allocation. Within a window
    (one forward) armed calls alternate sets starting at set 0: core i gets (mine = set s, other = set 1 - s) and zeroes ``other`` at
    its start (P1); DcpValue i acquires ``mine``. A window closes CLEAN when no armed call is pending and the armed count is even: then
    the last armed core (set 1) zeroed set 0, which the next window's first core uses as ``mine``. Any other close zeroes both sets
    on the current stream (after the aborted forward's kernels in stream order); it raises when the closing window was captured (the
    graph replays it), when it is closed under capture, or when a new window opens while an armed call waits for its DcpValue (two
    forwards overlap, e.g. two-batch overlap)."""

    def __init__(self, device, dv):
        assert dv.B2 == B2_WORD, (dv.B2, B2_WORD)
        self.dv = dv
        self.stride = dv.B2_STRIDE
        assert self.stride == 1, f"SGLANG_K31_DCPV_B2_STRIDE={self.stride}: the core increments mine + 4 m (review N-1)"
        self.buf = torch.zeros(2 * 16 * self.stride, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)  # N-2: the zero lands before any forward stream uses the buffer
        self.s, self.count, self.pending, self.stream = 0, 0, None, None
        self.win = None  # open window: the forward batch (weak), its forward mode, capturing, first / last layer id, offers, may_arm
        self.hist = {}  # first layer id of a window -> offers of the last window that closed clean from there
        self.offer = None  # one slot: (module, base_e) from forward_mla, taken by dsa_backend right before the core
        self.dirty_resets = 0

    def ptr(self, s):
        return self.buf.data_ptr() + 4 * 16 * self.stride * s

    def close(self, at):
        w, self.win, self.offer = self.win, None, None
        if w is None:
            return
        if self.pending is None and self.count % 2 == 0:
            self.hist[w["first"]] = w["offers"]
        else:
            self.hist.pop(w["first"], None)
            why = f"pending={self.pending is not None} count={self.count}"
            if w["captured"]:
                raise RuntimeError(f"SGLANG_K31_DCPV_B2: a captured forward ended unclean ({why}); its graph cannot replay")
            if at == "window" and self.pending is not None:
                raise RuntimeError("SGLANG_K31_DCPV_B2: a forward began while an armed core waits for its DcpValue (overlapping forwards)")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"SGLANG_K31_DCPV_B2: counters dirty ({why}) at a graph capture")
            self.buf.zero_()
            self.dirty_resets += 1
            _log("B2", f"dirty_reset {why} at={at}")
        self.s, self.count, self.pending, self.stream = 0, 0, None, None

    def window(self, layer_id, fb, capturing):
        """The window of this offer: a new one when the forward batch object (held weakly, so a freed batch's reused id cannot
        continue an old window), its forward mode or the capture state changed, or the layer id did not increase."""
        w = self.win
        mode = getattr(fb, "forward_mode", None)
        if w is None or w["fb"]() is not fb or w["mode"] != mode or w["captured"] != capturing or layer_id <= w["last"]:
            self.close("window")
            h = self.hist.get(layer_id)
            may = h is not None and h > 0 and h % 2 == 0
            try:
                ref = weakref.ref(fb)
            except TypeError:  # an object without weakref support: held strongly until the window closes
                ref = (lambda o: lambda: o)(fb)
            self.win = w = dict(fb=ref, mode=mode, first=layer_id, last=layer_id, offers=0, captured=capturing, may_arm=may)
        w["last"] = layer_id
        return w

    def before_graph(self):
        """R-4: before a graph capture or replay (outside the graph): end the open window; an unclean eager one is zeroed."""
        self.close("graph")

    def arm(self, module, rows, heads, gate):
        if getattr(module, "_dcpv_w_uv", None) is None:  # LEAD 17:08:29 (iii): a layer's first call (the W_UV gather) never arms
            raise RuntimeError("SGLANG_K31_DCPV_B2: arm without the layer's gathered W_UV (review R-3 a)")
        if not self.dv.b2_takes(rows):
            raise RuntimeError(f"SGLANG_K31_DCPV_B2: rows={rows} not takeable (unit rows {self.dv.b2_unit_rows(rows)})")
        if self.pending is not None:
            raise RuntimeError("SGLANG_K31_DCPV_B2: armed twice without a DcpValue call")
        if self.win is None:
            raise RuntimeError("SGLANG_K31_DCPV_B2: arm outside a forward window (b2_offer first)")
        stream = torch.cuda.current_stream(self.buf.device).cuda_stream
        if self.stream is None:
            self.stream = stream
        elif stream != self.stream:
            raise RuntimeError("SGLANG_K31_DCPV_B2: one stream per forward (forwards are serialized per device)")
        out = torch.empty((rows, heads * HEAD_DIM), dtype=torch.bfloat16, device=self.buf.device)
        mine, other = self.ptr(self.s), self.ptr(1 - self.s)
        self.pending = (rows, heads, mine, out, module, gate)
        self.s ^= 1
        self.count += 1
        return mine, other

    def take(self, module, rows, heads):
        if self.pending is None:
            raise RuntimeError("SGLANG_K31_DCPV_B2: DcpValue call without an armed core")
        prow, pheads, mine, out, pmod, gate = self.pending
        self.pending = None
        if (prow, pheads) != (rows, heads) or pmod is not module:
            raise RuntimeError(f"SGLANG_K31_DCPV_B2: armed for rows={prow} heads={pheads}, called with rows={rows} heads={heads} "
                               f"(same module: {pmod is module})")
        return mine, out, gate


def _b2_state(device):
    idx = device if isinstance(device, int) else device.index
    st = _DEV.get(idx)
    return None if st is None or st.b2host is None else st


def b2_armable(module, rows: int, pitch: int, base_e: bool, padding_rows: int, st) -> bool:
    """Every run_for_module fallback that is decidable before the core launch (review R-3 a, C5): the word, the row range and an
    armable instance, no DP padding rows (their restore and the LSE cat would run between the core and DcpValue), device state, the
    layer's gathered W_UV (its first call runs unarmed), the compiled kernel under capture, a gate hook, no unit plant."""
    if not B2_ON or padding_rows != 0 or _PLANT != 0 or not takes_rows(rows) or not st.dv.b2_takes(rows):
        return False
    if getattr(module, "_dcpv_take_gate", None) is None or getattr(module, "_dcpv_w_uv", None) is None:
        return False
    w_vc = module.w_vc
    if tuple(w_vc.shape) != (module.num_local_heads, LATENT, HEAD_DIM) or w_vc.dtype != torch.bfloat16:
        return False
    if (rows, pitch, base_e) not in st.compiled and torch.cuda.is_current_stream_capturing():
        return False
    return True


def b2_offer(module, forward_batch, device, *, base_e: bool = True, attention_output_gate=None) -> None:
    """forward_mla, before the DCP decode core of a layer that passes the DcpValue call-site predicate (_dcpv_site_ok)."""
    st = _b2_state(device)
    if st is None or attention_output_gate is not None:
        return
    h = st.b2host
    w = h.window(module.layer_id, forward_batch, torch.cuda.is_current_stream_capturing())
    if h.pending is not None:
        raise RuntimeError("SGLANG_K31_DCPV_B2: an armed core's DcpValue did not run before the next layer")
    w["offers"] += 1
    h.offer = (module, base_e) if w["may_arm"] else None


def b2_take_offer(layer, rows: int, padding_rows: int, device, core_refusal=None):
    """dsa_backend._forward_prims_ts, right before the core launch: (mine, other, rows) for an armed core, else None (the served call).
    core_refusal: a callable returning None when the core can arm this call (wcore's PrimsTSSparseMLA.b2_refusal), else the reason;
    asked after every host-side check and before the gate is taken, so a refused layer keeps its gate for the served call."""
    st = _b2_state(device)
    if st is None:
        return None
    h = st.b2host
    o, h.offer = h.offer, None
    if o is None:
        return None
    module, base_e = o
    if getattr(layer, "layer_id", None) != module.layer_id:
        _log("B2_FALLBACK", "layer_mismatch")
        return None
    heads = module.num_local_heads
    if not b2_armable(module, rows, st.size * heads, base_e, padding_rows, st):
        return None
    why = core_refusal() if core_refusal is not None else None
    if why is not None:
        _log("B2_FALLBACK", f"core_refusal {why}")
        return None
    gate = module._dcpv_take_gate(rows, heads * HEAD_DIM)  # review R-3 b: the gate work runs before the core
    if gate is None:
        _log("B2_FALLBACK", "no_pending_gate")
        return None
    mine, other = h.arm(module, rows, heads, gate)
    return mine, other, rows  # wcore 17:23:35: the core checks armed_rows == its batch rows


def b2_after_core(module, device) -> bool:
    """forward_mla, right after the core: True when this layer's core ran armed (run_for_module_armed must follow)."""
    st = _b2_state(device)
    if st is None:
        return False
    h = st.b2host
    h.offer = None  # the trtllm route and unarmed calls leave it untaken
    return h.pending is not None and h.pending[4] is module


def b2_before_graph(device) -> None:
    st = _b2_state(device)
    if st is not None:
        st.b2host.before_graph()


def b2_arm(module, device, rows: int, heads: int, gate=None):
    """Rig harnesses: (mine, other) for the next core launch; raises without the layer's gathered W_UV (LEAD 17:08:29 (iii))."""
    st = _b2_state(device)
    if st is None:
        raise RuntimeError("SGLANG_K31_DCPV_B2: b2_arm without device state")
    return st.b2host.arm(module, rows, heads, gate)


def run_for_module_armed(module, attn_output, lse, zero_counts, cp_group, *, base_e: bool, gate=None):
    """run_for_module for an ARMED call (the core was launched with the armed pointers, nothing launched since): the same arguments
    and kernel, plus args[14] = the armed set, the output allocated at arm time (R2) and the gate taken before the core (R-3 b; a rig
    may pass ``gate`` when it armed without one). Every served fallback raises instead (C5), and so does the lens copy path."""
    import cutlass

    from .k31v.models.common.ops.moe_tail_fusion.primitives import to_cute
    from .k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import stream as cstream

    def fail(why):
        raise RuntimeError(f"SGLANG_K31_DCPV_B2 armed call cannot run: {why}")

    rows = attn_output.shape[0]
    device = attn_output.device
    st = _b2_state(device)
    if st is None:
        fail("device state missing (set up outside capture first)")
    if not takes_rows(rows) or not st.dv.b2_takes(rows):
        fail(f"rows={rows}")
    assert st.dv.B2_STRIDE == 1, "review N-1"
    size, heads = cp_group.world_size, module.num_local_heads
    gathered = size * heads
    mine, out, pgate = st.b2host.take(module, rows, heads)
    if gate is not None and pgate is not None:
        fail("two gates (one taken before the core and one passed)")
    gate = pgate if gate is None else gate
    if gate is None:
        fail("no gate (the armed path takes it before the core)")
    if (
        attn_output.dim() != 3
        or tuple(attn_output.shape[1:]) != (gathered, LATENT)
        or attn_output.dtype != torch.bfloat16
        or attn_output.stride(2) != 1
        or attn_output.stride(1) != LATENT
        or attn_output.stride(0) % LATENT
    ):
        fail(f"latent_layout shape={tuple(attn_output.shape)} stride={attn_output.stride()}")
    pitch = attn_output.stride(0) // LATENT
    if pitch < gathered or lse is None or lse.dtype != torch.float32 or tuple(lse.shape) != (rows, gathered) or lse.stride() != (pitch, 1):
        fail(f"lse_layout pitch={pitch}")
    w_vc = module.w_vc
    if tuple(w_vc.shape) != (heads, LATENT, HEAD_DIM) or w_vc.dtype != torch.bfloat16:
        fail(f"w_vc {tuple(w_vc.shape)} {w_vc.dtype}")
    w_uv = getattr(module, "_dcpv_w_uv", None)
    if w_uv is None:
        fail("no gathered W_UV (a layer's first call runs unarmed; R-3 a)")
    key = (rows, pitch, base_e)
    if key not in st.compiled and torch.cuda.is_current_stream_capturing():
        fail(f"compile_under_capture rows={rows}")
    kernel = st.kernel(rows, pitch, base_e, device)
    if zero_counts is None:
        lens = st.totals[:rows]
    else:
        counts = zero_counts[0]
        n = counts.shape[0]
        if counts.dtype != torch.int32 or counts.dim() != 1 or n > rows or not counts.is_contiguous():
            fail(f"counts {tuple(counts.shape)} {counts.dtype}")
        if n == rows:
            lens = counts
        elif counts.untyped_storage().nbytes() >= (counts.storage_offset() + rows) * 4:
            lens = counts.as_strided((rows,), (1,))
        else:
            fail("lens copy path (a kernel between the core and DcpValue)")
    latent = attn_output.as_strided((rows, 1, gathered, LATENT), (pitch * LATENT, 0, LATENT, 1))
    lse_v = lse.as_strided((rows, 1, gathered), (pitch, 0, 1))
    parity = module._dcpv_parity
    mail = st.mail
    qmail = st.qmail[: CAP * pitch * 576].view(CAP, pitch, 576)
    args = (
        to_cute(latent), to_cute(lse_v, 4), to_cute(lens, 4), to_cute(mail.partial[parity]), to_cute(mail.lse[parity], 4),
        to_cute(mail.peers, 8), to_cute(mail.lse_peers, 8), to_cute(qmail), to_cute(w_uv), to_cute(gate),
        to_cute(st.totals[:rows], 4), to_cute(out), cutlass.Int32(parity), cutlass.Int32(cp_group.rank_in_group),
        cutlass.Int64(mine), cstream(device),
    )
    kernel(*args)
    B2_CALLS[0] += 1
    if B2_LOG and (B2_CALLS[0] <= B2_LOG or B2_CALLS[0] % 1024 == 0):
        _b2_line("CALL", f"n={B2_CALLS[0]} layer={module.layer_id} rows={rows} set={int(mine == st.b2host.ptr(1))} "
                 f"capture={int(torch.cuda.is_current_stream_capturing())} rank={cp_group.rank_in_group} "
                 f"resets={st.b2host.dirty_resets}")
    if B2_LOG:  # v0.5: per-(rows, capture) armed count, a line at counts 1, 2, 4, ... (every bucket prints its first)
        cap = int(torch.cuda.is_current_stream_capturing())
        c = B2_ROWS[(rows, cap)] = B2_ROWS.get((rows, cap), 0) + 1
        if c & (c - 1) == 0:
            _b2_line("ROWS", f"rows={rows} capture={cap} armed={c} rank={cp_group.rank_in_group}")
    return out
