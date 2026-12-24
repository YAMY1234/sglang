"""QSA decode block top-k through TensorRT-LLM's cluster top-k + expansion kernel
(kernels/ops/trtllm_cute/qsa_topk_expand_cluster.py); only its block output is used.
Selects the same top-k block set as fast_topk."""
import torch

from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as _kernel

# Rows of at most this many blocks take the code path compiled for a view this wide; longer rows the
# full-width one. One launch holds both and picks per row on the device, so there is no host sync.
_SPLIT_WIDTH = 32768
_ONE_LAUNCH_SEEN = set()


def block_topk(logits, lens, k, ratio=4):
    """[rows, k] int32 block indices, or None when the shape is outside the kernel's range."""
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
    c = _kernel.cluster_size(logits.shape[0])
    if logits.shape[1] > _SPLIT_WIDTH and _kernel.geometry(logits.shape[1], c)[0] == _kernel.geometry(_SPLIT_WIDTH, c)[0]:
        if logits.shape not in _ONE_LAUNCH_SEEN:
            _ONE_LAUNCH_SEEN.add(logits.shape)
            print(f"LEVER1_ONELAUNCH_ENGAGED rows={logits.shape[0]} width={logits.shape[1]}", flush=True)
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel, cls=3, lim=_SPLIT_WIDTH)
    elif logits.shape[1] > _SPLIT_WIDTH:  # the two classes' CTA sizes differ: one launch each
        _kernel.launch(logits[:, :_SPLIT_WIDTH], n, n, n, out, ratio, k * ratio, out=sel, cls=1, lim=_SPLIT_WIDTH)
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel, cls=2, lim=_SPLIT_WIDTH)
    else:
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel)
    return out
