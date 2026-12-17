# K31HT_QCAST_SIDE (wattn WATTNR17.11, 11-23 PST, Claude Code; K3.1 campaign, VR200 internal; default off). DESIGN_HTDSA s30.
# The decode MLA q fp8 concat-cast (concat_and_cast_q_fp8_heads: q_nope (absorbed) | q_rope -> fp8 [rows, H, 576]) is issued on the side
# stream right after the absorb bmm under the indexer (forward_mla raw-FP8 branch), instead of on the main stream after the join. The backend's
# q_prebuilt branch takes the stashed fp8 q when its own views of q / q_rope are exactly the stashed sources (data_ptr, shape, stride) and the
# Prims-TS path needs no head padding; otherwise it casts as before. Same kernel, same inputs, same bytes (bitwise); only the stream changes.
# The output buffer is allocated on the main stream (the consumer's), so its lifetime follows the consumer; the cast is ordered before the
# consumer by the existing join (current.wait_stream(alt)). No collective, no rank-dependent decision.
# Word: K31HT_QCAST_SIDE=1 (engage) | 0 / unset (off). Path proof: 'K31HT_QCAST_SIDE engaged rank=<r> pid=<p>: ..' once per process at the
# first stash use; declines print 'K31HT_QCAST_SIDE declined rank=<r> pid=<p>: <why>' once per reason.
# v2 (WATTNR17.13, 11-23): rank= / pid= on every line (path_proof attribution); per-call proof: each issued cast also bumps the word's
# k31ht_word_stats counter once a forward (anchor = the first layer id; one 1-element add on the side stream after the cast), printed as
# 'K31HT_QCAST_SIDE stats rank=<r> pid=<p> tick=<n>: side_casts=<forwards> declined_takes=<forwards>' by the backend's per-iteration tick
# (QCAST v2 dsa_backend edit); a take that declines an issued cast counts declined_takes (on main, decline path only). Per-call path proof:
# side_casts > 0 and declined_takes = 0 on every rank.
# v3 (WATTNR17.14, 11-23, after wexp's k131y5 4-node DP4 crash 'illegal memory access' with QCAST-SIDE DP4 + G-FOLD DP4): the fp8 output
# is allocated on the SIDE stream (the producer; v1 / v2 allocated it on the consumer stream inside the side branch, so the caching
# allocator could hand the side cast a block that main had freed AFTER the fork and that main kernels issued after the fork still read)
# and record_stream(consumer) marks the consumer's use (freed blocks are not reused before it; deferred to capture end under graph
# capture); q_pe (read on the side stream) gets record_stream(side). 0-row calls decline. Merges the DP4 port's head padding
# (target_heads; trtllm-gen pads 64 < H < 128 to 128) with the capH v2 per-call stats: one module for both trees.
# v3.1 (WATTNR17.18, 11-23): on the DP4 tree (trtllm-gen, heads 96 -> 128) v3 zeroed the 32 pad heads of a FRESH buffer every call
# ('out[:, heads:].zero_()': a strided fp8 fill, 10,080 CTAs, 12.1 us a MLA layer on the side stream, co-running with GvrMain / HIST; MEASURED
# in wexp's k131y9 Q / F / Y traces, absent in X; wattn LEDGER WATTN-1123-qcv31). The served _trtllm_q_fp8 instead casts into the backend's
# _trtllm_q_pad_graph (pad heads zeroed once at allocation, never written). v3.1 casts into that same buffer when it holds the call
# (rows <= its rows, same heads / dim / dtype / device): no fill, no allocation, the same bytes the served path builds. Otherwise (no backend
# buffer, or an eager batch larger than it) the v3 path runs (fresh side-stream buffer + pad zeroing), logged once. Ordering: the buffer is
# shared by every MLA layer as in the served path; layer L+1's side cast runs on the alt stream only after alt waited on main at layer L+1's
# indexer fork, i.e. after main issued layer L's core (its last reader). capH (Prims-TS, no padding) never reaches this branch.
import os

import torch

_WORD = "K31HT_QCAST_SIDE"
_v = os.environ.get(_WORD, "").strip()
if _v not in ("", "0", "1"):
    raise ValueError(f"{_WORD} must be unset, 0 or 1, got {_v!r}")
_ON = _v == "1"
_STASH = [None]
_FIELDS = ("side_casts", "declined_takes")
_SAID = set()
uses = 0


def _once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        from sglang.srt.layers.attention import k31ht_word_stats as _ws

        head, sep, tail = msg.partition(":")
        print(f"{head} {_ws.rank_pid()}{sep}{tail}", flush=True)


def enabled() -> bool:
    return _ON


def pad_target(num_heads: int, decode_backend) -> int:
    """Head count of the fp8 q the backend's _trtllm_q_fp8 builds: trtllm-gen pads 64 < H < 128 to 128; Prims-TS does not pad."""
    if str(decode_backend) != "prims_ts" and 64 < num_heads < 128:
        return 128
    return num_heads


def _check_no_pending_prebuilt(where: str) -> None:
    # K31>>> QUERY-UK (wattn WATTNR163.14): a QueryUK stash that nobody took means the backend built q from the placeholder: fail closed
    st = _STASH[0]
    if st is not None and len(st) > 8 and st[8]:
        _STASH[0] = None
        raise RuntimeError(f"SGLANG_K31_QUERY_UK: the previous QueryUK fp8 q was never taken by the backend ({where}); "
                           "its q_nope_out placeholder would have been read. Turn SGLANG_K31_QUERY_UK off for this form.")
    # K31<<< QUERY-UK


def stash_prebuilt(q_src: torch.Tensor, q_pe: torch.Tensor, out: torch.Tensor, key=None) -> None:
    """K31>>> QUERY-UK (wattn WATTNR163.14): ``out`` already holds the fp8 q (SGLANG_K31_QUERY_UK wrote heads 0..H-1 into the backend pad
    buffer); ``q_src`` is the shape-only placeholder the caller passes on as q_nope_out. Stashed like issue() with a prebuilt flag."""
    _check_no_pending_prebuilt("stash_prebuilt")
    from sglang.srt.layers.attention import k31ht_word_stats as _ws

    _ws.bump(_WORD, key, 0, _FIELDS)
    _STASH[0] = (q_src.data_ptr(), tuple(q_src.shape), tuple(q_src.stride()), q_pe.data_ptr(), tuple(q_pe.shape), tuple(q_pe.stride()), out,
                 key, True)


def issue(q_nope: torch.Tensor, q_pe: torch.Tensor, consumer_stream: torch.cuda.Stream, target_heads=None, key=None) -> None:
    """On the side stream (the current stream here): cast q_nope [rows, H, NOPE] | q_pe [rows, H, ROPE] into a fresh fp8 buffer
    [rows, target_heads, NOPE + ROPE] allocated on THIS (side) stream, pad heads zeroed here; record the consumer's use; stash."""
    from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads

    _check_no_pending_prebuilt("issue")  # K31 QUERY-UK

    if q_nope.dim() != 3 or q_pe.dim() != 3 or q_nope.shape[:2] != q_pe.shape[:2]:
        _STASH[0] = None
        _once(f"{_WORD} declined: q shapes {tuple(q_nope.shape)} / {tuple(q_pe.shape)}")
        return
    rows, heads = q_nope.shape[0], q_nope.shape[1]
    if rows == 0:
        _STASH[0] = None
        _once(f"{_WORD} declined: 0 rows (idle batch)")
        return
    tgt = heads if target_heads is None else int(target_heads)
    if tgt < heads:
        _STASH[0] = None
        _once(f"{_WORD} declined: target heads {tgt} < {heads}")
        return
    side = torch.cuda.current_stream()
    dim = q_nope.shape[2] + q_pe.shape[2]
    buf = _pad_buffer(rows, tgt, dim, q_nope.device) if tgt > heads else None
    if buf is not None:
        out = buf[:rows]  # v3.1: the backend's pre-zeroed pad buffer (persistent; pad heads never written)
    else:
        out = torch.empty((rows, tgt, dim), dtype=torch.float8_e4m3fn, device=q_nope.device)  # on the side stream
        out.record_stream(consumer_stream)
        if tgt > heads:
            out[:, heads:].zero_()
    if q_pe.device.type == "cuda":
        q_pe.record_stream(side)
    concat_and_cast_q_fp8_heads(out, q_nope, q_pe)
    from sglang.srt.layers.attention import k31ht_word_stats as _ws

    _ws.bump(_WORD, key, 0, _FIELDS)
    _STASH[0] = (q_nope.data_ptr(), tuple(q_nope.shape), tuple(q_nope.stride()), q_pe.data_ptr(), tuple(q_pe.shape), tuple(q_pe.stride()), out,
                 key)


pad_buf_uses = 0
pad_fill_fallbacks = 0
_MUT = os.environ.get("K31HT_QCAST_SIDE_MUT", "")  # unit mutants only: 'fill' = zero the pads of the backend buffer anyway


def _backend_pad_graph():
    """The served backend's _trtllm_q_pad_graph (or its full_attn_backend's), or None."""
    try:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        be = get_attn_backend()
    except Exception:
        return None
    for b in (be, getattr(be, "full_attn_backend", None)):
        t = getattr(b, "_trtllm_q_pad_graph", None) if b is not None else None
        if isinstance(t, torch.Tensor):
            return t
    return None


def _pad_buffer(rows: int, tgt: int, dim: int, device):
    """v3.1: the backend's pre-zeroed pad buffer when it holds [rows, tgt, dim] fp8 on this device; else None (v3 fill path, logged)."""
    global pad_buf_uses, pad_fill_fallbacks
    t = _backend_pad_graph()
    ok = (t is not None and t.dtype == torch.float8_e4m3fn and t.dim() == 3 and t.shape[0] >= rows and t.shape[1] == tgt
          and t.shape[2] == dim and t.device == device and t.is_contiguous())
    if not ok:
        pad_fill_fallbacks += 1
        why = "no backend pad buffer" if t is None else f"backend pad buffer {tuple(t.shape)} {t.dtype} does not hold rows {rows} x {tgt} x {dim}"
        _once(f"{_WORD} pad fill fallback (v3 path): {why}")
        return None
    pad_buf_uses += 1
    if _MUT == "fill":
        t[:rows][:, tgt * 3 // 4:].zero_()  # MUTANT: a pad fill on the persistent buffer (the unit's no-fill check must catch it)
    _once(f"{_WORD} pad buffer: the backend's pre-zeroed _trtllm_q_pad_graph {tuple(t.shape)} (no per-call pad fill)")
    return t


def take(q: torch.Tensor, q_rope: torch.Tensor, num_heads: int, nope_dim: int, rope_dim: int, target_heads=None):
    """Backend side: the stashed fp8 q if the backend's own views (as _trtllm_q_fp8 makes them) are the stashed sources and its head count
    is the one the backend would build (target_heads; None = num_heads, no padding); else None."""
    global uses
    st = _STASH[0]
    _STASH[0] = None
    if st is None:
        _once(f"{_WORD} declined: no stash (the absorb branch did not issue the cast)")
        return None
    qn = q.view(-1, num_heads, nope_dim)
    qr = q_rope.view(-1, num_heads, rope_dim)
    tgt = num_heads if target_heads is None else int(target_heads)
    if (qn.data_ptr(), tuple(qn.shape), tuple(qn.stride()), qr.data_ptr(), tuple(qr.shape), tuple(qr.stride())) != st[:6] or st[6].shape[1] != tgt:
        if len(st) > 8 and st[8]:  # K31 QUERY-UK: never fall back to casting the placeholder
            raise RuntimeError("SGLANG_K31_QUERY_UK: the backend's q views / head padding differ from the QueryUK stash; the fallback cast "
                               "would read the q_nope_out placeholder. Turn SGLANG_K31_QUERY_UK off for this form.")
        _once(f"{_WORD} declined: backend q views / head padding differ from the stashed cast")
        from sglang.srt.layers.attention import k31ht_word_stats as _ws

        _ws.bump(_WORD, st[7], 1, _FIELDS)  # the issued cast was not used (main stream; decline path only)
        return None
    uses += 1
    _once(f"{_WORD} engaged: fp8 q cast on the side stream (rows {qn.shape[0]}, heads {num_heads} -> {tgt}, dim {nope_dim + rope_dim})")
    return st[6]
