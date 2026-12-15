# K31HT_QBREP_MXFP8 (default off): MXFP8 W8A8 for the replicated decode q_b (--dcp-replicate-q-proj with a BF16 q_b_proj).
# At load, the full-head q_b weight that the replicate path gathers is cast once to MXFP8 (E4M3 values, one UE8M0 scale per 32
# along K) by the K3.1 basis-B load-time cast (mxfp8_quantize_modelopt, ModelOpt MXFP8QTensor numerics), and the decode q_b runs
# through the same Fp8LinearMethod MXFP8 path as the basis-B linears: FlashInfer MXFP8 activation quantize + FlashInfer mm_mxfp8,
# BF16 out. The module this file builds is installed as the attention layer's q_b_proj_qrep, so the existing replicated forward
# (q_b_proj_replicated_forward: quant_method.apply, then the head view) takes it unchanged, on the same stream and at the same
# place in the decode chain. The BF16 full-head copy is not kept.
# Word: K31HT_QBREP_MXFP8=1 (served form) | rig (rigs only) | 0 / unset (off); anything else raises at import. Gate: the word AND
# compute capability 10.7, one ENGAGED / DECLINED line with the device name and cc; the draft model's runner is never cast
# (model_runner). Path proof: 'K31HT_QBREP_MXFP8 prepared ...' once at load (model_runner) and the per-forward counter
# 'K31HT_QBREP_MXFP8 stats rank=<r> pid=<p> tick=<n>: mx_calls=<forwards>' (k31ht_word_stats; one 1-element add on the q_b stream
# after the anchor layer's GEMM).
# One model (v1.1; campaign rule 7, MUSTREAD P-1): the prefill serves q_b as K31PO_BBX token qb, i.e. the basis-B MXFP8 cast of the
# checkpoint q_b, and a decode with K31PO_BBX token qb:w holds exactly those values in BF16. Under '1' every replicated q_b_proj must
# carry the qb:w tag AND its gathered full-head values must lie on the MXFP8 grid (dequant(cast(W)) == W bitwise, which the replica's
# bytes then decode to), else load raises: the replica holds the prefill's weight values. 'rig' skips that requirement (no one-model
# claim; prints a RIG ONLY line) for rigs on the plain checkpoint.
# Precision: dense linear in MXFP8 (W8A8, dynamic per-32 activation scales); weights stay BF16 in the checkpoint.
import os

import torch

_WORD = "K31HT_QBREP_MXFP8"
_v = os.environ.get(_WORD, "").strip()
if _v not in ("", "0", "1", "rig"):
    raise ValueError(f"{_WORD} must be unset, 0, 1 or rig, got {_v!r}")
_ON = _v in ("1", "rig")
_RIG = _v == "rig"
_FIELDS = ("mx_calls",)
_SAID = set()
_CLS = [None]


def _once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        from sglang.srt.layers.attention import k31ht_word_stats as _ws

        head, sep, tail = msg.partition(":")
        print(f"{head} {_ws.rank_pid()}{sep}{tail}", flush=True)


def enabled() -> bool:
    return _ON


def gate(device) -> bool:
    """The word AND compute capability 10.7 on this device; logs one ENGAGED / DECLINED line."""
    if not _ON:
        return False
    cc = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if tuple(cc) != (10, 7):
        _once(f"{_WORD} DECLINED: device {name} cc {cc[0]}.{cc[1]} (needs 10.7); the replicated q_b stays BF16")
        return False
    _once(f"{_WORD} ENGAGED: device {name} cc 10.7: the replicated q_b runs as an MXFP8 W8A8 GEMM")
    return True


def _method_cls():
    if _CLS[0] is None:
        from sglang.srt.layers.attention import k31ht_word_stats as _ws
        from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8LinearMethod

        class _QbRepMxfp8Method(_BasisBMxfp8LinearMethod):
            """The basis-B MXFP8 linear method plus the word's per-forward counter (anchor layer only)."""

            def apply(self, layer, x, bias=None):
                out = super().apply(layer, x, bias=bias)
                _ws.bump(_WORD, layer.k31_stats_key, 0, _FIELDS)
                return out

        _CLS[0] = _QbRepMxfp8Method
    return _CLS[0]


def make_replica(weight: torch.Tensor, prefix: str, key) -> torch.nn.Module:
    """weight: the full-head BF16 q_b weight [N, K] on this device (consumed: its storage is replaced by the MXFP8 copy).
    Returns the module the replicated forward takes (quant_method.apply(module, x) -> [rows, N] BF16)."""
    from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8Config

    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(f"{_WORD}: expected a 2-D BF16 weight, got {tuple(weight.shape)} {weight.dtype}")
    n, k = weight.shape
    if k % 32 or n < 128:
        raise ValueError(f"{_WORD}: weight {n} x {k} needs K % 32 == 0 and N >= 128")
    m = torch.nn.Module()
    m.weight = torch.nn.Parameter(weight.contiguous(), requires_grad=False)
    m.orig_dtype = weight.dtype
    m.input_size_per_partition = k
    m.output_size_per_partition = n
    m.deepgemm_mxfp8_input = False
    m.keep_plain_weight_layout = False
    m.prefix = prefix
    m.k31_stats_key = key
    m.quant_method = _method_cls()(_BasisBMxfp8Config())
    m.quant_method.process_weights_after_loading(m)
    if m.weight.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{_WORD}: the post-load step left the weight as {m.weight.dtype}")
    return m


def mode() -> str:
    return "RIG" if _RIG else "one-model"


def off_grid_cells(w: torch.Tensor, rows_per_chunk: int = 4096) -> int:
    """Cells of a 2-D BF16 weight that the basis-B MXFP8 cast does not reproduce: dequant(cast(w)) != w, bitwise."""
    from sglang.srt.layers.quantization.fp8_utils import mxfp8_quantize_modelopt

    n, k = w.shape
    bad = 0
    for r0 in range(0, n, rows_per_chunk):
        blk = w[r0 : r0 + rows_per_chunk]
        q, s = mxfp8_quantize_modelopt(blk)
        d = q.float().view(-1, k // 32, 32) * torch.exp2(s.float() - 127.0).unsqueeze(-1)
        d = d.view(-1, k).to(torch.bfloat16)
        bad += int((d.view(torch.int16) != blk.contiguous().view(torch.int16)).sum().item())
    return bad


def check_one_model(qp: torch.nn.Module, full: torch.Tensor, name: str) -> int:
    """Rule 7 one model (see the header). Returns the off-grid cell count of the gathered full-head weight; under '1' raises unless
    qp carries K31PO_BBX qb:w and that count is 0."""
    if full.dim() != 2 or full.dtype != torch.bfloat16:
        raise ValueError(f"{_WORD}: {name}: expected a 2-D BF16 full-head q_b, got {tuple(full.shape)} {full.dtype}")
    tag = getattr(qp, "k31po_bbx_w", None)
    bad = off_grid_cells(full)
    if _RIG:
        _once(
            f"{_WORD} RIG ONLY: the replicated q_b is cast without the one-model check (qb:w tag {tag!r}, {name} "
            f"off-grid cells {bad}); not for served or booked kits"
        )
        return bad
    if tag != "qb:w":
        raise ValueError(
            f"{_WORD}=1 needs K31PO_BBX qb:w (or mla:w) on this decode: {name} q_b_proj has tag {tag!r}. Rule 7 one model: the "
            "prefill serves q_b as K31PO_BBX qb (MXFP8), so the decode replica must hold the same values. Set K31PO_BBX with qb:w "
            f"here and qb on the prefill, or use {_WORD}=rig in rigs"
        )
    if bad:
        raise ValueError(
            f"{_WORD}=1: {name}: {bad} cells of the gathered q_b are off the MXFP8 grid although tagged qb:w (the ':w' values "
            "did not load, or the cast differs): the replica would not hold the prefill's values"
        )
    return 0


def backend_name(m: torch.nn.Module) -> str:
    b = getattr(m.quant_method, "mxfp8_dense_backend", None)
    return getattr(b, "name", str(b))
