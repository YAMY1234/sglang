# K31PF QB8 v0.1 (prefill-k PFKG152.1, 11-27 PST, Claude Code; K3.1 campaign, VR200 internal). Default OFF (K31PF_QB8=1 enables).
# v0.2 (prefill-k PFKG182.1, 11-28): + fused_pair() = QB8-QR, the same kernel for Q-ROW's row-owner q build (k31_pf_qrow.compute_own,
# mode prebuilt), where forward_mla's plain-bmm stage is never reached; kernel text unchanged; unit-only host mutants hoff / tail / roph.
# Born-FP8 q for the DSA trtllm / Prims-TS prefill q path. The served pair is forward_mla's plain absorbed bmm (torch.bmm q_nope x w_kc ->
# BF16 q_nope_out, nvjet) + DeepseekSparseAttnBackend._trtllm_q_fp8 (concat_and_cast_q_fp8_heads: [q_nope_out | q_rope] BF16 -> FP8).
# QB8 replaces both with ONE Triton TMA kernel (form TF_128x64x128x4x2 = qb8s2's best at MID: grid (M tiles, heads); the q_nope tile is
# loaded once and used for every 64-wide N block of W_UK; FP32 accumulate -> BF16 round -> FP8 store; the rope columns cast to FP8) that
# writes _trtllm_q_fp8's out directly. Bitwise == the served pair (units qb8u / qb8s2: 11 cases x 5 forms, real W_UK; qb8w through this file).
# Protocol (Q-ROW form, pdep): forward_mla's plain-bmm branch calls stage() -> a NaN placeholder q_nope_out [H, M, 512] (expand view of one
# 512-element NaN row: zero memory; any other reader sees NaN). The DSA backend consumes it in _trtllm_q_fp8 (take() + run()), or
# materialize() computes the served bmm wherever another backend path would read q, or drop() discards it in the autotune dummy run that
# returns zeros. A stage never consumed raises RuntimeError at the next stage (fail closed). No collective: no rank-uniformity need (C-15 n/a).
# Declines (counted; first one per reason logged): word off (no count), toggle off (k31_toggle word 'QB8', per forward), graph capture /
# capture mode / BCG / full prefill graph / torch.compile, autotune dummy run, not cc 10.7 (K-16), not an EXTEND forward (target verify,
# draft extend), DCP decode phase, LoRA, dtype / shape (BF16 q_nope [M, H, 128], BF16 w_kc [H, 128, 512]), M = 0, DSA backend not hooked.
# Per-call K-3 line: the first K31PF_QB8_LOG_FIRST (default 3) kernel calls of each process print 'K31PF QB8 call ...'; a stats line every
# K31PF_QB8_STATS_EVERY (default 512) stages and after each of the first LOG_FIRST kernel calls. K31PF_QB8_CHECK=N: every Nth kernel call also runs the served pair into scratch and compares
# the bytes (RuntimeError on any difference). Unit-only: K31PF_QB8_MUT=kswap|nobf16 (needs K31PF_QB8_UNIT=1, else import raises).
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

VER = "v0.2"


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "off", "false")


_ON = _flag("K31PF_QB8")
_UNIT = _flag("K31PF_QB8_UNIT")
_MUT = os.environ.get("K31PF_QB8_MUT", "").strip().lower()
if _MUT not in ("", "kswap", "nobf16", "hoff", "tail", "roph"):
    raise RuntimeError(f"K31PF QB8: K31PF_QB8_MUT={_MUT!r} is not one of kswap / nobf16 / hoff / tail / roph")
if _MUT and not _UNIT:
    raise RuntimeError("K31PF QB8: K31PF_QB8_MUT is a unit-only word (K31PF_QB8_UNIT=1 is not set)")
_MUTC = {"": 0, "kswap": 1, "nobf16": 2, "hoff": 0, "tail": 0, "roph": 0}[_MUT]  # hoff / tail / roph: host-side (QB8-QR, v0.2)
_CHECK = int(os.environ.get("K31PF_QB8_CHECK", "0") or 0)
_LOG_FIRST = int(os.environ.get("K31PF_QB8_LOG_FIRST", "3") or 0)
_STATS_EVERY = int(os.environ.get("K31PF_QB8_STATS_EVERY", "512") or 0)
_TOGGLE_WORD = "QB8"
NOPE, ROPE, KVR = 128, 64, 512
BM, BN, BK, WARPS, STAGES = 128, 64, 128, 4, 2  # TF_128x64x128x4x2 (qb8s2: MID 1.096x nvjet, 0.475x the served pair, cold)
FORM = "TF_%dx%dx%dx%dx%d" % (BM, BN, BK, WARPS, STAGES)

_S = {"staged": 0, "taken": 0, "kernel": 0, "fallback": 0, "materialized": 0, "dropped": 0, "checked": 0, "toggle_off": 0,
      "qr_kernel": 0, "qr_checked": 0, "qr_fallback": 0}
_D: dict = {}  # decline reason -> count
_PEND = [None]  # the one staged layer (eager DSA layers run one at a time on one stream)
_HOOK = [False]  # set by the patched dsa_backend at import: the consumer exists
_PH: dict = {}  # device -> 512-element NaN BF16 row
_WD: dict = {}  # w_kc descriptor cache (weights are persistent)
_CC: dict = {}  # device index -> (ok, cc, name)
_FN: dict = {}  # cached graph-state probes
_TG = [None]  # k31_toggle module, False when unavailable
_ONCE: set = set()


class _Stage:
    __slots__ = ("q_nope", "w_kc", "H", "M", "ph", "layer")


def hook_backend() -> None:
    """Called by the patched dsa_backend at import: the QB8 consumer (take / run / materialize / drop) is present."""
    _HOOK[0] = True


def enabled() -> bool:
    return _ON


def stats() -> dict:
    d = dict(_S)
    d["declined"] = dict(_D)
    return d


def _rank() -> int:
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return -1


def _once(key, msg, *args) -> None:
    if key not in _ONCE:
        _ONCE.add(key)
        logger.warning(msg, *args)


def _decline(reason: str) -> None:
    _D[reason] = _D.get(reason, 0) + 1
    _once(("d", reason), "K31PF QB8 %s decline reason=%s (first; counted after) pid=%d rank=%d", VER, reason, os.getpid(), _rank())


def _stats_line(force: bool = False) -> None:
    n = _S["staged"] + _S["qr_kernel"] + sum(_D.values())
    if force or (_STATS_EVERY > 0 and n > 0 and n % _STATS_EVERY == 0):
        logger.warning("K31PF QB8 stats pid=%d rank=%d staged=%d taken=%d kernel=%d fallback=%d materialized=%d dropped=%d checked=%d "
                       "toggle_off=%d qr_kernel=%d qr_checked=%d qr_fallback=%d declined=%s", os.getpid(), _rank(), _S["staged"], _S["taken"], _S["kernel"], _S["fallback"],
                       _S["materialized"], _S["dropped"], _S["checked"], _S["toggle_off"], _S["qr_kernel"], _S["qr_checked"], _S["qr_fallback"],
                       ",".join("%s:%d" % kv for kv in sorted(_D.items())) or "none")


def _toggle_on() -> bool:
    m = _TG[0]
    if m is None:
        try:
            from sglang.srt import k31_toggle as m  # noqa: N813
        except Exception:  # noqa: BLE001
            m = False
        _TG[0] = m
    return True if m is False else bool(m.on(_TOGGLE_WORD))


def _probe(key, modname, fname):
    f = _FN.get(key)
    if f is None:
        try:
            mod = __import__(modname, fromlist=[fname])
            f = getattr(mod, fname)
        except Exception:  # noqa: BLE001
            f = False
        _FN[key] = f
    return f


def _graph_state():
    if torch.cuda.is_current_stream_capturing():
        return "graph_capture"
    if torch.compiler.is_compiling():
        return "torch_compile"
    for key, mod, fn in (("cap", "sglang.srt.model_executor.runner", "get_is_capture_mode"),
                         ("bcg", "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context", "is_in_breakable_cuda_graph"),
                         ("fpg", "sglang.srt.model_executor.runner_utils.prefill_graph", "is_in_full_prefill_graph"),
                         ("atd", "sglang.srt.layers.logits_processor", "get_in_autotune_dummy_run")):
        f = _probe(key, mod, fn)
        if f is not False and f():
            return {"cap": "capture_mode", "bcg": "breakable_graph", "fpg": "full_prefill_graph", "atd": "autotune_dummy"}[key]
    return None


def _cc_ok(dev: torch.device) -> bool:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    r = _CC.get(i)
    if r is None:
        cc = torch.cuda.get_device_capability(i)
        name = torch.cuda.get_device_name(i)
        r = (tuple(cc) == (10, 7), cc, name)
        _CC[i] = r
        if r[0]:
            logger.warning("K31PF QB8 %s ENGAGED device_name=%s cc=%d.%d form=%s check=%d mut=%s pid=%d rank=%d", VER, name, cc[0], cc[1],
                           FORM, _CHECK, _MUT or "none", os.getpid(), _rank())
        else:
            logger.warning("K31PF QB8 %s DECLINED device_name=%s cc=%d.%d (needs 10.7) pid=%d rank=%d", VER, name, cc[0], cc[1],
                           os.getpid(), _rank())
    return r[0]


def stage(module, q_nope: torch.Tensor, forward_batch, lora: bool):
    """forward_mla, plain absorbed-bmm branch: a NaN placeholder q_nope_out [H, M, KVR] (pre-transpose layout of the served bmm output)
    when QB8 takes the layer, else None (the served torch.bmm runs). Raises when an earlier staged layer was never consumed."""
    if _PEND[0] is not None:
        st, _PEND[0] = _PEND[0], None
        raise RuntimeError(f"K31PF QB8: layer {st.layer}'s staged q never reached the DSA backend (fail closed)")
    if not _ON:
        return None
    if not _toggle_on():
        _S["toggle_off"] += 1
        return None
    why = _graph_state()
    if why is not None:
        _decline(why)
        return None
    if not _HOOK[0] or not getattr(module, "use_dsa", False):
        _decline("dsa_backend_not_hooked")
        return None
    if lora:
        _decline("lora")
        return None
    fm = forward_batch.forward_mode
    try:
        bad_mode = (not fm.is_extend()) or fm.is_target_verify() or fm.is_draft_extend_v2()
    except Exception:  # noqa: BLE001
        bad_mode = True
    if bad_mode:
        _decline("not_extend")
        return None
    try:
        if module.is_dcp_mla_decode_phase(forward_batch):
            _decline("dcp_decode")
            return None
    except AttributeError:
        pass
    w = getattr(module, "w_kc", None)
    H = getattr(module, "num_local_heads", -1)
    if (w is None or w.dtype != torch.bfloat16 or q_nope.dtype != torch.bfloat16 or q_nope.dim() != 3 or tuple(q_nope.shape[1:]) != (H, NOPE)
            or q_nope.stride(-1) != 1 or tuple(w.shape) != (H, NOPE, KVR) or getattr(module, "kv_lora_rank", -1) != KVR
            or getattr(module, "qk_rope_head_dim", -1) != ROPE or not q_nope.is_cuda):
        _decline("dtype_shape")
        return None
    M = q_nope.shape[0]
    if M == 0:
        _decline("m0")
        return None
    if not _cc_ok(q_nope.device):
        _decline("cc")
        return None
    ph = _PH.get(q_nope.device)
    if ph is None:
        ph = torch.full((KVR,), float("nan"), dtype=torch.bfloat16, device=q_nope.device)
        _PH[q_nope.device] = ph
    st = _Stage()
    st.q_nope, st.w_kc, st.H, st.M, st.layer = q_nope, w, H, M, getattr(module, "layer_id", None)
    st.ph = ph.as_strided((H, M, KVR), (0, 0, 1))  # strides 0 on BOTH leading dims for every M (an expand keeps 512 on a size-1 dim)
    _PEND[0] = st
    _S["staged"] += 1
    _stats_line()
    return st.ph


def _is_ph(q: torch.Tensor, st) -> bool:
    return (q.data_ptr() == st.ph.data_ptr() and q.dim() == 3 and tuple(q.shape) == (st.M, st.H, KVR) and q.stride(0) == 0
            and q.stride(1) == 0)


def _served_bmm(st) -> torch.Tensor:
    return torch.bmm(st.q_nope.transpose(0, 1), st.w_kc).transpose(0, 1)  # forward_mla's served bmm + transpose


def materialize(q: torch.Tensor, why: str) -> torch.Tensor:
    """A backend path other than the q_prebuilt fp8 cast reads q: return the served BF16 q_nope_out (bitwise the served bmm)."""
    st = _PEND[0]
    if st is None:
        return q
    _PEND[0] = None
    if not _is_ph(q, st):
        raise RuntimeError(f"K31PF QB8: layer {st.layer}'s staged q reached the DSA backend as another tensor ({why})")
    _S["materialized"] += 1
    _once(("m", why), "K31PF QB8 %s materialized (served bmm) path=%s (first; counted after) pid=%d rank=%d", VER, why, os.getpid(), _rank())
    return _served_bmm(st)


def drop(q: torch.Tensor, why: str) -> None:
    """A backend early return that never reads q (autotune dummy run): discard the stage."""
    st = _PEND[0]
    if st is not None and _is_ph(q, st):
        _PEND[0] = None
        _S["dropped"] += 1
        _once(("x", why), "K31PF QB8 %s dropped path=%s (first; counted after) pid=%d rank=%d", VER, why, os.getpid(), _rank())


def take(q_nope: torch.Tensor):
    """_trtllm_q_fp8 entry: the stage when q_nope is this layer's placeholder, else None (served concat-cast)."""
    st = _PEND[0]
    if st is None:
        return None
    _PEND[0] = None
    if not _is_ph(q_nope, st):
        raise RuntimeError(f"K31PF QB8: layer {st.layer}'s _trtllm_q_fp8 q is not the staged placeholder (shape {tuple(q_nope.shape)})")
    _S["taken"] += 1
    return st


@triton.jit
def _qb8_tf(a_d, r_d, w_d, o_d, orp_d, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KMAJ: tl.constexpr, MUT: tl.constexpr):
    # grid (M tiles, heads): the A tile is loaded once and used for every N block. MUT (unit only): 1 = K halves in reverse order
    # (BK 64 descriptors), 2 = FP32 -> FP8 without the BF16 round.
    pm = tl.program_id(0)
    h = tl.program_id(1)
    m0 = pm * BM
    if MUT == 1:
        a0 = a_d.load([m0, h, 64]).reshape(BM, 64)
        a1 = a_d.load([m0, h, 0]).reshape(BM, 64)
    else:
        a0 = a_d.load([m0, h, 0]).reshape(BM, BK)
    for nb in tl.static_range(512 // BN):
        if MUT == 1:
            if KMAJ:
                b0 = w_d.load([h, nb * BN, 64]).reshape(BN, 64)
                b1 = w_d.load([h, nb * BN, 0]).reshape(BN, 64)
                acc = tl.dot(a0, b0.T)
                acc = tl.dot(a1, b1.T, acc)
            else:
                b0 = w_d.load([h, 64, nb * BN]).reshape(64, BN)
                b1 = w_d.load([h, 0, nb * BN]).reshape(64, BN)
                acc = tl.dot(a0, b0)
                acc = tl.dot(a1, b1, acc)
        else:
            if KMAJ:
                b0 = w_d.load([h, nb * BN, 0]).reshape(BN, BK)
                acc = tl.dot(a0, b0.T)
            else:
                b0 = w_d.load([h, 0, nb * BN]).reshape(BK, BN)
                acc = tl.dot(a0, b0)
        if MUT == 2:
            o_d.store([m0, h, nb * BN], acc.to(tl.float8e4nv).reshape(BM, 1, BN))
        else:
            o_d.store([m0, h, nb * BN], acc.to(tl.bfloat16).to(tl.float8e4nv).reshape(BM, 1, BN))
    r = r_d.load([m0, h, 0]).reshape(BM, 64)
    orp_d.store([m0, h, 0], r.to(tl.float8e4nv).reshape(BM, 1, 64))


def _tma_ok(t: torch.Tensor) -> bool:
    es = t.element_size()
    return (t.data_ptr() % 16 == 0 and t.stride(-1) == 1 and all((s * es) % 16 == 0 for s in t.stride()[:-1]))


def _served_pair(st, out: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads

    return concat_and_cast_q_fp8_heads(out, _served_bmm(st), q_rope)


def run(st, out: torch.Tensor, q_rope: torch.Tensor, num_heads: int) -> torch.Tensor:
    """_trtllm_q_fp8 with a stage: write out[:, :H, :] (FP8 [rows, >= H, KVR + ROPE]) exactly as the served pair would; return out."""
    H, M = num_heads, st.M
    q_rope = q_rope.view(-1, H, ROPE)
    if (H != st.H or out.dtype != torch.float8_e4m3fn or out.dim() != 3 or out.shape[0] != M or out.shape[1] < H
            or out.shape[2] != KVR + ROPE or q_rope.shape[0] != M or q_rope.dtype != torch.bfloat16):
        _S["fallback"] += 1
        _once(("f", "shape"), "K31PF QB8 %s fallback=shape (served pair) pid=%d rank=%d", VER, os.getpid(), _rank())
        return _served_pair(st, out, q_rope)
    o = out[:, :H, :]
    o_nope, o_rope = o[..., :KVR], o[..., KVR:]
    w = st.w_kc
    kmaj = w.stride(1) == 1
    wt = w.transpose(1, 2) if kmaj else w
    if not all(_tma_ok(t) for t in (st.q_nope, q_rope, wt, o_nope, o_rope)):
        _S["fallback"] += 1
        _once(("f", "tma_align"), "K31PF QB8 %s fallback=tma_align (served pair) pid=%d rank=%d", VER, os.getpid(), _rank())
        return _served_pair(st, out, q_rope)
    from triton.tools.tensor_descriptor import TensorDescriptor as TD

    bk = 64 if _MUTC == 1 else BK
    a_d = TD(st.q_nope, list(st.q_nope.shape), list(st.q_nope.stride()), [BM, 1, bk])
    r_d = TD(q_rope, list(q_rope.shape), list(q_rope.stride()), [BM, 1, ROPE])
    wkey = (wt.data_ptr(), tuple(wt.shape), tuple(wt.stride()), kmaj, bk)
    w_d = _WD.get(wkey)
    if w_d is None:
        w_d = TD(wt, list(wt.shape), list(wt.stride()), [1, BN, bk] if kmaj else [1, bk, BN])
        _WD[wkey] = w_d
    o_d = TD(o_nope, list(o_nope.shape), list(o_nope.stride()), [BM, 1, BN])
    orp_d = TD(o_rope, list(o_rope.shape), list(o_rope.stride()), [BM, 1, ROPE])
    _qb8_tf[(triton.cdiv(M, BM), H)](a_d, r_d, w_d, o_d, orp_d, BM=BM, BN=BN, BK=bk, KMAJ=kmaj, MUT=_MUTC, num_warps=WARPS,
                                     num_stages=STAGES)
    _S["kernel"] += 1
    n = _S["kernel"]
    if n <= _LOG_FIRST:
        logger.warning("K31PF QB8 call n=%d pid=%d rank=%d layer=%s M=%d H=%d out_heads=%d form=%s kmaj=%d mut=%s", n, os.getpid(), _rank(),
                       st.layer, M, H, out.shape[1], FORM, int(kmaj), _MUT or "none")
    if _CHECK > 0 and n % _CHECK == 0:
        ref = torch.empty((M, H, KVR + ROPE), dtype=torch.float8_e4m3fn, device=out.device)
        _served_pair(st, ref, q_rope)
        nd = int((o.view(torch.uint8) != ref.view(torch.uint8)).sum())
        _S["checked"] += 1
        if nd:
            raise RuntimeError(f"K31PF QB8 CHECK: {nd} bytes differ from the served pair (layer {st.layer}, M {M}, H {H}, call {n})")
        if _S["checked"] <= _LOG_FIRST:
            logger.warning("K31PF QB8 CHECK ok n=%d pid=%d rank=%d layer=%s M=%d bytes_equal=%d", n, os.getpid(), _rank(), st.layer, M,
                           o.numel())
    if n <= _LOG_FIRST:
        _stats_line(force=True)  # after this call's CHECK: kernel and checked counts agree on the line
    return out


def fused_pair(q_nope: torch.Tensor, q_pe: torch.Tensor, w_kc: torch.Tensor, out, site: str):
    """QB8-QR (v0.2): Q-ROW's row-owner q build (k31_pf_qrow.compute_own, mode 'prebuilt'). Writes the FP8 q [M, H, KVR + ROPE] that
    concat_and_cast_q_fp8_heads(out, torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1), q_pe) writes, with the one QB8 kernel
    (_qb8_tf, unchanged). q_nope [M, H, NOPE] / q_pe [M, H, ROPE] BF16 (strided views of the q_b output), w_kc [H, NOPE, KVR] BF16, out an
    FP8 [M, H, KVR + ROPE] view or None (allocated here). Returns out, or None on a decline (nothing written; the caller runs the served pair)."""
    if not _ON:
        return None
    if not _toggle_on():
        _S["toggle_off"] += 1
        return None
    why = _graph_state()
    if why is not None:
        _decline("qr_" + why)
        return None
    if (q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16 or w_kc.dtype != torch.bfloat16 or q_nope.dim() != 3
            or q_pe.dim() != 3 or w_kc.dim() != 3 or q_nope.shape[2] != NOPE or q_pe.shape[2] != ROPE
            or tuple(q_pe.shape[:2]) != tuple(q_nope.shape[:2]) or tuple(w_kc.shape) != (q_nope.shape[1], NOPE, KVR) or not q_nope.is_cuda):
        _decline("qr_dtype_shape")
        return None
    M, H = q_nope.shape[0], q_nope.shape[1]
    if M == 0:
        _decline("qr_m0")
        return None
    if out is not None and (out.dtype != torch.float8_e4m3fn or tuple(out.shape) != (M, H, KVR + ROPE)):
        _decline("qr_out_shape")
        return None
    if not _cc_ok(q_nope.device):
        _decline("cc")
        return None
    kmaj = w_kc.stride(1) == 1
    wt = w_kc.transpose(1, 2) if kmaj else w_kc
    qr = q_pe
    if _MUT == "hoff":  # unit-only: W_UK heads rotated by 8 (a head-offset bug in an all-heads build)
        wt = torch.roll(wt, 8, dims=0).contiguous()
    if _MUT == "roph":  # unit-only: rope columns taken from the next head
        qr = torch.roll(q_pe, 1, dims=1).contiguous()
    o = out if out is not None else torch.empty((M, H, KVR + ROPE), dtype=torch.float8_e4m3fn, device=q_nope.device)
    o_nope, o_rope = o[..., :KVR], o[..., KVR:]
    if not all(_tma_ok(x) for x in (q_nope, qr, wt, o_nope, o_rope)):
        _S["qr_fallback"] += 1
        _decline("qr_tma_align")
        return None
    from triton.tools.tensor_descriptor import TensorDescriptor as TD

    bk = 64 if _MUTC == 1 else BK
    a_d = TD(q_nope, list(q_nope.shape), list(q_nope.stride()), [BM, 1, bk])
    r_d = TD(qr, list(qr.shape), list(qr.stride()), [BM, 1, ROPE])
    wkey = (wt.data_ptr(), tuple(wt.shape), tuple(wt.stride()), kmaj, bk)
    w_d = None if _MUT else _WD.get(wkey)
    if w_d is None:
        w_d = TD(wt, list(wt.shape), list(wt.stride()), [1, BN, bk] if kmaj else [1, bk, BN])
        if not _MUT:
            _WD[wkey] = w_d
    o_d = TD(o_nope, list(o_nope.shape), list(o_nope.stride()), [BM, 1, BN])
    orp_d = TD(o_rope, list(o_rope.shape), list(o_rope.stride()), [BM, 1, ROPE])
    gm = triton.cdiv(M, BM)
    if _MUT == "tail":  # unit-only: the last M tile is never launched (only a poisoned output shows it)
        gm -= 1
    if gm > 0:
        _qb8_tf[(gm, H)](a_d, r_d, w_d, o_d, orp_d, BM=BM, BN=BN, BK=bk, KMAJ=kmaj, MUT=_MUTC, num_warps=WARPS, num_stages=STAGES)
    _S["qr_kernel"] += 1
    n = _S["qr_kernel"]
    if n <= _LOG_FIRST:
        logger.warning("K31PF QB8 QR call n=%d pid=%d rank=%d site=%s M=%d H=%d form=%s kmaj=%d mut=%s", n, os.getpid(), _rank(), site, M,
                       H, FORM, int(kmaj), _MUT or "none")
    if _CHECK > 0 and n % _CHECK == 0:
        from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads

        ref = torch.empty((M, H, KVR + ROPE), dtype=torch.float8_e4m3fn, device=q_nope.device)
        concat_and_cast_q_fp8_heads(ref, torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1), q_pe)
        nd = int((o.view(torch.uint8) != ref.view(torch.uint8)).sum())
        _S["qr_checked"] += 1
        if nd:
            raise RuntimeError(f"K31PF QB8 QR CHECK: {nd} bytes differ from the served pair (site {site}, M {M}, H {H}, call {n})")
        if _S["qr_checked"] <= _LOG_FIRST:
            logger.warning("K31PF QB8 QR CHECK ok n=%d pid=%d rank=%d site=%s M=%d bytes_equal=%d", n, os.getpid(), _rank(), site, M,
                           o.numel())
    if n <= _LOG_FIRST:
        _stats_line(force=True)
    return o
