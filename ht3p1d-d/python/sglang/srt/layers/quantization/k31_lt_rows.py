"""Kimi-K3.1 per-row cuBLASLt word (default off).

SGLANG_K31_LT_ROWS = "NxK:rows;NxK:rows", rows = a comma list of row counts m or lo-hi ranges, for example
"7168x3072:544,576;5344x7168:256,320,352;4096x1536:288,320,512;2272x7168:416,448". A bias-free cuBLAS fallback GEMM
whose weight is (N, K) and whose input has exactly a listed m rows runs with torch's BLAS preference set to
cuBLASLt for that one call, restored after it (also when the call raises). Unset or empty: no call changes.
A malformed value raises at import, so a kit with a typo fails at boot instead of running without the word.

Call sites (each checks lt_rows_take first): unquant._bf16_gemm_dispatch_impl's F.linear fallback,
UnquantizedLinearMethod.apply's final F.linear, UnquantizedLinearMethod.apply_into's final torch.mm, and
dsa_indexer.Indexer.qkva_fold_run's two torch.mm (qkf1 N 2272 / gqf1 N 5344).
Rows: wcore gemmlt / gemmlt2 (VR200, CUDA graph, chained cold weights): cuBLASLt faster than cuBLAS and bitwise
equal to it at each listed row. A row outside those measurements is the caller's responsibility.
The preference is process-global: the switch is safe only because the model's GEMMs are issued from one host
thread, and CUDA graph capture records the cuBLASLt kernel picked at capture time.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENV = "SGLANG_K31_LT_ROWS"
_MAX_SPAN = 65536


def parse_lt_rows(spec):
    """Parse the word into {(n, k): frozenset(rows)}; '' or None -> {}; malformed -> ValueError."""
    table = {}
    spec = (spec or "").strip()
    if not spec:
        return table
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        shape, sep, rows = part.partition(":")
        if not sep:
            raise ValueError(f"{ENV}: '{part}' has no ':' between NxK and the rows")
        n_s, x, k_s = shape.strip().lower().partition("x")
        if not x:
            raise ValueError(f"{ENV}: shape '{shape.strip()}' is not NxK")
        n, k = int(n_s), int(k_s)
        if n <= 0 or k <= 0:
            raise ValueError(f"{ENV}: shape {n}x{k} must be positive")
        ms = set()
        for tok in rows.split(","):
            tok = tok.strip()
            if not tok:
                continue
            lo_s, dash, hi_s = tok.partition("-")
            lo = int(lo_s)
            hi = int(hi_s) if dash else lo
            if lo <= 0 or hi < lo or hi - lo > _MAX_SPAN:
                raise ValueError(f"{ENV}: bad rows '{tok}' for {n}x{k}")
            ms.update(range(lo, hi + 1))
        if not ms:
            raise ValueError(f"{ENV}: shape {n}x{k} lists no rows")
        table.setdefault((n, k), set()).update(ms)
    return {key: frozenset(v) for key, v in table.items()}


LT_ROWS = parse_lt_rows(os.environ.get(ENV, ""))
_SEEN = set()
if LT_ROWS:
    logger.info(
        "K31_LT_ROWS table %s",
        "; ".join(f"{n}x{k}: {len(r)} rows {min(r)}-{max(r)}" for (n, k), r in sorted(LT_ROWS.items())),
    )


def lt_rows_take(m, n, k):
    """True when weight (n, k) at m rows is a listed row of the word."""
    if not LT_ROWS:
        return False
    rows = LT_ROWS.get((n, k))
    if rows is None or m not in rows:
        return False
    key = (n, k, m)
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info("K31_LT_ROWS ENGAGED n %d k %d m %d", n, k, m)
    return True


def lt_call(fn, *args, **kwargs):
    """fn(*args, **kwargs) with torch's BLAS preference set to cuBLASLt, restored after."""
    blas = torch.backends.cuda
    prev = blas.preferred_blas_library()
    blas.preferred_blas_library("cublaslt")
    try:
        return fn(*args, **kwargs)
    finally:
        blas.preferred_blas_library(prev)
