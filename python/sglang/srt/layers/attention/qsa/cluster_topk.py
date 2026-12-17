"""QSA decode block top-k through TensorRT-LLM's cluster top-k + expansion kernel
(kernels/ops/trtllm_cute/qsa_topk_expand_cluster.py); only its block output is used.
Selects the same top-k block set as fast_topk.

TOPK1 (`SGLANG_TOPK1_FAST=1`, q38_ab key): rows <= 12 take qsa_topk_fast instead, one launch with two cluster
barriers and no token output; the same ids in the same columns (ties to the higher block, -1 padded)."""
import logging
import os

import torch

from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as _kernel

# Rows of at most this many blocks take a launch compiled for a view this wide; longer rows the
# full-width one. Each launch skips the other class on the device, so there is no host sync.
_SPLIT_WIDTH = 32768
_TOPK1 = os.environ.get("SGLANG_TOPK1_FAST", "0") == "1"
#: QSA8 build bits for the SBI kernel (q38_ab key): 2 = BX bulk cluster exchange, 4 = NW one-warp narrows.
_TOPK1_OPT = int(os.environ.get("SGLANG_TOPK1_OPT", "0") or 0)
_TOPK1_LOGGED: set = set()
logger = logging.getLogger(__name__)
#: QSA9 capture (default off): rank 0 keeps a device ring of the last SGLANG_QSA9_CAP_SLOTS 4-row calls (logits, lengths,
#: block ids, call site), written only inside CUDA graphs. The ring is allocated at the first eager call; the dump thread
#: makes no CUDA call until no Python-level call has come for 20 s (all graph captures done), then dumps the ring to
#: SGLANG_QSA9_CAP_DIR whenever the call counter has stood still for >= 0.5 s (the server is between requests).
_QSA9_CAP = os.environ.get("SGLANG_QSA9_CAP_DIR", "")
_QSA9 = {}


def _qsa9_dump_loop():
    import time

    st = _QSA9
    while time.monotonic() - st["last_py"] < 20.0 or not st["sites"]:
        time.sleep(1.0)
    logger.info("QSA9 capture thread live sites=%d", len(st["sites"]))
    s = torch.cuda.Stream(device=st["lg"].device)
    last, seen, still = 0, -1, 0
    while True:
        time.sleep(0.25)
        with torch.cuda.stream(s):
            c = int(st["ctr"].item())
        still = still + 1 if c == seen else 0
        seen = c
        if still < 2 or c == last:
            continue
        with torch.cuda.stream(s):
            d = {k: st[k].cpu() for k in ("lg", "ln", "out", "site")}
        d["ctr"] = c
        d["sites"] = dict(st["sites"])
        os.makedirs(_QSA9_CAP, exist_ok=True)
        torch.save(d, os.path.join(_QSA9_CAP, f"ring_{c:09d}.pt"))
        last = c
        logger.info("QSA9 capture ring dumped ctr=%d sites=%d", c, len(d["sites"]))


def _qsa9_cap(logits, lens, out):
    import time

    st = _QSA9
    capturing = torch.cuda.is_current_stream_capturing()
    if not st:
        if capturing:
            logger.warning("QSA9 capture: first call is inside a graph capture; waiting for an eager call")
            return
        st["off"] = not (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0)
        if st["off"]:
            return
        S = int(os.environ.get("SGLANG_QSA9_CAP_SLOTS", "104"))
        dev = logits.device
        st["lg"] = torch.zeros(S, 4, logits.shape[1], device=dev)
        st["ln"] = torch.zeros(S, 4, dtype=torch.int32, device=dev)
        st["out"] = torch.zeros(S, 4, out.shape[1], dtype=torch.int32, device=dev)
        st["site"] = torch.full((S,), -1, dtype=torch.int64, device=dev)
        st["ctr"] = torch.zeros(1, dtype=torch.int64, device=dev)
        st["S"], st["sites"], st["last_py"] = S, {}, time.monotonic()
        import threading

        threading.Thread(target=_qsa9_dump_loop, daemon=True).start()
    st["last_py"] = time.monotonic()
    if st["off"] or not capturing or logits.shape[0] != 4 or logits.shape[1] != st["lg"].shape[2]:
        return
    site = len(st["sites"])
    st["sites"][site] = [logits.data_ptr(), True]
    idx = st["ctr"] % st["S"]
    st["lg"].index_copy_(0, idx, logits.unsqueeze(0).float())
    st["ln"].index_copy_(0, idx, lens.view(1, -1).to(torch.int32))
    st["out"].index_copy_(0, idx, out.unsqueeze(0))
    st["site"].index_fill_(0, idx, site)
    st["ctr"].add_(1)


def _topk1(logits, lens, k):
    from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as _fast

    if not _fast.supports(logits, k):
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    _fast.launch(logits, n, out, opt=_TOPK1_OPT)
    key = (tuple(logits.shape), _TOPK1_OPT)
    if key not in _TOPK1_LOGGED:
        _TOPK1_LOGGED.add(key)
        logger.info("TOPK1 fast top-k engaged rows=%d width=%d opt=%d", logits.shape[0], logits.shape[1], _TOPK1_OPT)
    return out


def block_topk(logits, lens, k, ratio=4):
    """[rows, k] int32 block indices, or None when the shape is outside the kernel's range."""
    if _TOPK1:
        out = _topk1(logits, lens, k)
        if out is not None:
            if _QSA9_CAP:
                _qsa9_cap(logits, lens, out)
            return out
    if (
        logits.dtype != torch.float32
        or logits.stride(1) != 1
        or not _kernel.supports(logits, _kernel.PAIR_MAX_ROWS)
    ):
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    # The token output is discarded, so its positions and lengths need no kernels of their own.
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    sel = torch.empty(logits.shape[0], k * ratio + ratio - 1, dtype=torch.int32, device=logits.device)
    if logits.shape[1] > _SPLIT_WIDTH:
        _kernel.launch(logits[:, :_SPLIT_WIDTH], n, n, n, out, ratio, k * ratio, out=sel, cls=1, lim=_SPLIT_WIDTH)
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel, cls=2, lim=_SPLIT_WIDTH)
    else:
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel)
    return out
