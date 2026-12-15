# SGLANG_K31_QUERY_UK (wattn WATTNR163.14, 12-01 PST, Claude Code; K3.1 campaign, VR200 internal; RIG ONLY until its unit passes; default off).
# Adapter for vLLM's QueryUK kernel (Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/query_uk.py,
# vendored unchanged under sglang/kernels/ops/attention/k31v): the decode absorb W_UK bmm and the FP8 query cast in one tcgen05 kernel, the
# BF16 latent never leaves the SM. Replaces, at the forward_mla raw-FP8 DSA alt-stream branch, torch.bmm(q_nope^T, w_kc) + the K31HT_QCAST_SIDE
# cast (concat_and_cast_q_fp8_heads into the backend's pre-zeroed _trtllm_q_pad_graph). Same arithmetic as that pair (vLLM's docstring: the K
# order of the 128-term dot may differ; the quk1 rig read 0 differing bytes in 7,077,888 at r16 on 4 ranks); q_scale 1.0 (the served cast has none).
# Word: SGLANG_K31_QUERY_UK = unset / 0 (off: served path, nothing here runs) | 1 (engage); any other value raises at import.
# SGLANG_K31_QUERY_UK_CAP (default 512): the largest row count it takes. Engages only when K31HT_QCAST_SIDE is on, the backend pad buffer holds
# the call (heads 128, rows <= its rows), w_kc is BF16 [H, 128, 512], q_nope / q_pe are the [rows, H, 128 | 64] column views of one row-major
# q [rows, H x 192]; otherwise returns None and the served bmm + cast run. Under CUDA graph capture it declines (served path, logged
# 'FALLBACK compile_under_capture' / 'uk_t_under_capture') for a row count or weight it has not seen eagerly, so nothing compiles or
# allocates persistent tensors inside a capture. W_UK_T K-major: w_kc.transpose(1, 2).contiguous() once per weight (no copy when w_kc is
# already the K-major view, as the model's own w_kc; w_kc_qrep, the gathered full-head weight, is row-major: one 12.6 MB copy a DSA layer).
# Returns a shape-only BF16 placeholder in the served bmm output's exact layout ([H, rows, 512] storage viewed [rows, H, 512]); the
# backend's K31HT_QCAST_SIDE take() matches it by pointer and returns the FP8 q this kernel wrote. The placeholder is never read: take()
# raises if it declines a QueryUK stash, and the next issue raises if a QueryUK stash was never taken (fail closed, no silent wrong q).
# Proof: stderr 'SGLANG_K31_QUERY_UK ENGAGE rank=<r> pid=<p>: rows=<R> heads=<H> pad=<P> ...' once per row count; declines once per reason.
# Host counter CALLS. Unit: lanes/wattn/kit/quk1u (rule frozen before data). Plain ASCII.
# v2 (wattn WATTNR305.2, 12-08 PST; HT D form): SGLANG_K31_QUERY_UK_NOPAD = unset / 0 (off: as v1) | 1: when the backend has no pad buffer
# and the call needs no head padding (target heads == heads, e.g. the prims_ts decode backend at HT), QueryUK writes a FRESH fp8 buffer
# [rows, heads, 576] allocated on this (side) stream with record_stream(consumer), the buffer form of K31HT_QCAST_SIDE v3 (every byte of
# it is written: heads == the kernel's gathered heads). Any other value raises at import. maybe_run(.., key=None): the stats key passed to
# stash_prebuilt (K31HT_QTAIL passes the layer id so the word's counter bumps once a forward, not in every layer). Unit: kit/qukh.
# v2.1 (WATTNR305.2): the weight-cache key is 'wkey'; v2 named it 'key' and so overwrote the stats key (qukh run e055 K check: 6 bumps
# for keys 3 7 11 3 7 11 on one weight; expected 2).
import os

import torch

_WORD = "SGLANG_K31_QUERY_UK"
_v = os.environ.get(_WORD, "").strip()
if _v not in ("", "0", "1"):
    raise ValueError(f"{_WORD} must be unset, 0 or 1, got {_v!r}")
_ON = _v == "1"
_CAP = int(os.environ.get(_WORD + "_CAP", "512"))
_vn = os.environ.get(_WORD + "_NOPAD", "").strip()
if _vn not in ("", "0", "1"):
    raise ValueError(f"{_WORD}_NOPAD must be unset, 0 or 1, got {_vn!r}")
_NOPAD = _vn == "1"
NOPAD_CALLS = 0
_MUT = os.environ.get(_WORD + "_MUT", "")  # unit plants only: 'scale2' | 'rot' | 'skip'
_UKT = {}
_ONE = {}
_COMPILED = set()
_SAID = set()
CALLS = 0
DECLINES = 0
NOPE, ROPE, LATENT = 128, 64, 512


def enabled() -> bool:
    return _ON


def _say(msg: str) -> None:
    if msg in _SAID:
        return
    _SAID.add(msg)
    try:
        from sglang.srt.layers.attention import k31ht_word_stats as _ws

        tag = _ws.rank_pid()
    except Exception:  # noqa: BLE001
        tag = f"pid={os.getpid()}"
    head, sep, tail = msg.partition(":")
    print(f"{head} {tag}{sep}{tail}", flush=True)


def _decline(why: str):
    global DECLINES
    DECLINES += 1
    _say(f"{_WORD} FALLBACK: {why}")
    return None


def maybe_run(q, q_nope, q_pe, w_kc, consumer_stream, decode_backend, key=None):
    """On the alt stream (the current stream): QueryUK into the backend pad buffer, stash it for the backend's take(); return the placeholder
    to use as q_nope_out. None = not engaged (the caller runs the served bmm + cast)."""
    global CALLS
    if not _ON:
        return None
    from sglang.srt.layers.attention import k31ht_qcast_side as qcs

    if not qcs.enabled():
        return _decline("K31HT_QCAST_SIDE is off (the backend would cast the placeholder)")
    if q_nope.dim() != 3 or q_pe.dim() != 3:
        return _decline(f"q shapes {tuple(q_nope.shape)} / {tuple(q_pe.shape)}")
    rows, heads = q_nope.shape[0], q_nope.shape[1]
    if rows < 1 or rows > _CAP:
        return _decline(f"rows {rows} outside 1..{_CAP}")
    if (q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16 or w_kc is None or w_kc.dtype != torch.bfloat16
            or tuple(w_kc.shape) != (heads, NOPE, LATENT) or q_nope.shape[2] != NOPE or q_pe.shape[2] != ROPE):
        return _decline(f"dtype / shape: q_nope {tuple(q_nope.shape)} {q_nope.dtype}, w_kc "
                        f"{None if w_kc is None else (tuple(w_kc.shape), w_kc.dtype)}")
    qk = NOPE + ROPE
    esz = q_nope.element_size()
    if (q is None or q.data_ptr() != q_nope.data_ptr() or q_pe.data_ptr() != q_nope.data_ptr() + NOPE * esz
            or q_nope.stride(1) != qk or q_nope.stride(2) != 1 or q_pe.stride() != q_nope.stride()
            or q_nope.stride(0) < heads * qk):
        return _decline(f"q_nope / q_pe are not column views of one row-major q (strides {q_nope.stride()} / {q_pe.stride()})")
    q2 = torch.as_strided(q_nope, (rows, heads * qk), (q_nope.stride(0), 1))
    tgt = qcs.pad_target(heads, decode_backend)
    if tgt < heads:
        return _decline(f"pad target {tgt} < heads {heads}")
    buf = qcs._pad_buffer(rows, tgt, LATENT + ROPE, q_nope.device)
    nopad = buf is None and _NOPAD and tgt == heads  # v2: fresh side-stream buffer, no pad heads to keep zero
    if buf is None and not nopad:
        return _decline(f"no backend pad buffer for rows {rows} x {tgt}")
    capturing = torch.cuda.is_current_stream_capturing()
    dev = q_nope.device
    wkey = (w_kc.data_ptr(), tuple(w_kc.shape), tuple(w_kc.stride()), str(dev))  # v2.1: was 'key', which shadowed the stats key
    ukt = _UKT.get(wkey)
    if ukt is None:
        if capturing:
            return _decline("uk_t_under_capture (weight first seen inside a graph capture)")
        ukt = w_kc.transpose(1, 2).contiguous()
        if _MUT == "rot":
            ukt = torch.roll(ukt, 1, 0).contiguous()  # PLANT: heads rotated by one
        _UKT[wkey] = ukt
        _say(f"{_WORD} uk_t: weight {tuple(w_kc.shape)} stride {tuple(w_kc.stride())} -> K-major "
             f"{'view (no copy)' if ukt.data_ptr() == w_kc.data_ptr() else 'copy %.1f MB' % (ukt.numel() * 2 / 1e6)}")
    one = _ONE.get(str(dev))
    if one is None:
        if capturing:
            return _decline("scale_under_capture")
        one = torch.full((1,), 2.0 if _MUT == "scale2" else 1.0, dtype=torch.float32, device=dev)
        _ONE[str(dev)] = one
    ck = (rows, heads, tgt, q2.stride(0), dev.index)
    if ck not in _COMPILED and capturing:
        return _decline(f"compile_under_capture rows={rows}")
    if nopad:
        global NOPAD_CALLS
        out = torch.empty((rows, tgt, LATENT + ROPE), dtype=torch.float8_e4m3fn, device=dev)  # on the side (producer) stream
        out.record_stream(consumer_stream)
        NOPAD_CALLS += 1
    else:
        out = buf[:rows]
    if _MUT != "skip":  # PLANT 'skip': the kernel never runs (stale output)
        from sglang.kernels.ops.attention.k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.query_uk import query_uk

        query_uk(q2, ukt, one, out)
    if ck not in _COMPILED:
        _COMPILED.add(ck)
        _say(f"{_WORD} ENGAGE: rows={rows} heads={heads} pad={tgt} q_stride={q2.stride(0)} cap={_CAP} nopad={int(nopad)}")
    ph = torch.empty((heads, rows, LATENT), dtype=torch.bfloat16, device=dev).transpose(0, 1)  # served bmm-output layout, never read
    qcs.stash_prebuilt(ph, q_pe, out, key)
    CALLS += 1
    return ph
