"""Benchmark adapter for the base overlay's die-local expert-half schedule.

This reuses cutedsl_a4w4_prefill.py's existing driver shim and exact FC kernels.
The ordinary prepared weights remain alive and unchanged for the served arm.
No runtime environment switch is installed by this benchmark-only adapter.
"""

_original_weights = None
_localized_weights = None
_top_k = None


def _runtime():
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill

    return cutedsl_a4w4_prefill


def _candidate(weights):
    if _localized_weights is None:
        raise RuntimeError("die-local arm needs prepare_raw before setup/run")
    if weights is not _original_weights and weights is not _localized_weights:
        raise ValueError("die-local arm received weights outside its prepared pair")
    return _localized_weights


def prepare_raw(w13, s13, w2, s2, weights):
    """Copy already prepared NVFP4 bytes into localized storage; return the copy.

    Raw checkpoint arguments are accepted to match other backend adapters. This
    arm deliberately uses the served prepared representation, so those raw
    tensors are not read or converted again. Both the original or returned
    weight object may be passed to setup/run/fc1_snapshot.
    """
    global _original_weights, _localized_weights
    a4w4 = _runtime()
    if _localized_weights is not None:
        return _candidate(weights)
    _original_weights = weights
    localized = a4w4._dl_localize(weights)
    st = a4w4._DL_STATE
    if localized is weights or st["declined"] is not None:
        raise RuntimeError(f"die-local weight placement failed: {st['declined']}")
    if any(
        getattr(localized, name).data_ptr() == getattr(weights, name).data_ptr()
        for name in a4w4._DL_FIELDS
    ):
        raise RuntimeError("die-local arm did not retain separate weight storage")
    _localized_weights = localized
    return localized


def setup(weights, top_k=16):
    """Initialize partitions and warm kernels after the served table is loaded.

    The inherited grid hook is neutral while _DL_STATE['die'] is false. Its
    per-partition cache is only selected inside _dl_run, which restores the
    original cache references in finally. The global dispatch switch is restored
    immediately so ordinary a4w4.run calls continue on the served path.
    """
    global _top_k
    a4w4 = _runtime()
    localized = _candidate(weights)
    if a4w4._table is None or not a4w4._table.tactics:
        raise RuntimeError("die-local setup requires the loaded served tactic table")
    previous = a4w4._DL
    try:
        a4w4._DL = {"min_rows": 16384}
        a4w4._get_workspace(localized, top_k)
        a4w4._dl_engage(localized, top_k)
    finally:
        a4w4._DL = previous
    st = a4w4._DL_STATE
    if not st["ready"] or st["declined"] is not None:
        raise RuntimeError(f"die-local setup failed: {st['declined']}")
    _top_k = top_k
    return status()


def status():
    """JSON-safe evidence that placement/split succeeded rather than fell back."""
    a4w4 = _runtime()
    st = a4w4._DL_STATE
    recs = (
        st["halves"][_localized_weights.w13.data_ptr()]["recs"]
        if _localized_weights is not None
        else []
    )
    return dict(
        ready=st["ready"],
        declined=st["declined"],
        sm_parts=st.get("parts"),
        localized_bytes=st["loc_bytes"],
        misplaced_bytes=st["misplaced"],
        calls=st["calls"],
        global_dispatch_enabled=a4w4._DL is not None,
        original_and_candidate_distinct=_localized_weights is not _original_weights,
        placement=[
            dict(field=r["tag"], bytes=r["nb"], domains=r["ords"],
                 copy_bitwise=r["copy_ok"], misplaced_bytes=r["misplaced"])
            for r in recs
        ],
    )


def _params(a4w4, num_tokens):
    from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    table = a4w4._table
    tactic = table.tactics[map_to_hybrid_bucket(num_tokens, table.max_tokens)]
    return _extract_tactic_params(tactic)


def run(weights, x, ids, route_w, output):
    """Run only the localized candidate; setup/placement failures never fall back."""
    a4w4 = _runtime()
    localized = _candidate(weights)
    if _top_k is None:
        raise RuntimeError("die-local arm needs setup before run")
    if ids.shape[1] != _top_k:
        raise ValueError("die-local top-k differs from setup")
    return a4w4._dl_run(
        localized, x, ids, route_w, output,
        _params(a4w4, x.shape[0]), a4w4._workspace,
    )


def fill_fc1_sentinel():
    """Fill both candidate FC1 workspaces outside a correctness call."""
    a4w4 = _runtime()
    for ws in (a4w4._workspace, a4w4._DL_STATE["ws1"]):
        ws.fc1.fill_(0x5A)
        ws.fc1_sf.fill_(0x5A)


def fc1_snapshot(weights, ids):
    """Return both halves' valid FP4 bytes/scales in token/top-k order.

    Call immediately after run, before a served call overwrites workspace zero.
    The scale unshuffle is identical to the copied baseline harness. Each EP
    sort maps only its own expert half, so invalid entries from the other half
    are never indexed. The diagnostic e2p uses disjoint half-workspace offsets;
    equality of that map with the served global sort is not expected.
    """
    import torch
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens

    a4w4 = _runtime()
    localized = _candidate(weights)
    num_tokens, top_k = ids.shape
    tile = _params(a4w4, num_tokens)["tile_size"]
    experts, inter = localized.num_experts, localized.inter
    perm = get_max_num_permuted_tokens(num_tokens, top_k, experts, tile)
    cols = a4w4._fc1_sf_cols(inter)
    routes = num_tokens * top_k
    data = torch.empty((routes, inter // 2), device=ids.device, dtype=torch.uint8)
    sf = torch.empty((routes, cols), device=ids.device, dtype=torch.uint8)
    e2p = torch.empty((routes,), device=ids.device, dtype=torch.int64)
    flat_ids = ids.reshape(-1)
    half = experts // 2
    padded_rows = 0
    for h, ws in enumerate((a4w4._workspace, a4w4._DL_STATE["ws1"])):
        selected = (flat_ids >= h * half) & (flat_ids < (h + 1) * half)
        mapping = ws.expanded_to_permuted[:routes].long()[selected]
        if mapping.numel() and (int(mapping.min()) < 0 or int(mapping.max()) >= perm):
            raise RuntimeError(f"die-local half {h} FC1 map is outside its buffer")
        values = ws.fc1[: perm * inter // 2].view(perm, inter // 2)
        scales = ws.fc1_sf[: perm * cols].view(perm // 128, cols // 4, 32, 4, 4)
        scales = scales.permute(0, 3, 2, 1, 4).reshape(perm, cols)
        data[selected] = values[mapping]
        sf[selected] = scales[mapping]
        e2p[selected] = mapping + h * perm
        padded_rows += int(ws.total_padded.item())
    return dict(e2p=e2p, data=data, sf=sf, padded_rows=padded_rows)
