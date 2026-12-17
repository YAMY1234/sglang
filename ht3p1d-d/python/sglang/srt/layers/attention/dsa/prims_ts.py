"""FlashInfer Prims-TS sparse MLA for the DSA backend (``prims_ts``).

The kernel reads the raw FP8 MLA cache rows that the ``trtllm`` DSA backend writes
(576 B/token: 512 NoPE + 64 RoPE E4M3, one per-tensor scale) with an E4M3 query
and FP8 QK/PV MMA, and returns BF16 output with a natural-log LSE. It shares the
``trtllm`` route's query preparation, KV store, top-k transforms and DCP slot
localization; only the attention kernel differs.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import logging
import sys
# K31HT>>> PREFILL_JIT_WARM
import os
import time
# K31HT<<<
from pathlib import Path
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_vendored import load_vendored

logger = logging.getLogger(__name__)

# K31>>> PTS_TAILFLAG (K31_PTS_TAILFLAG, default off; wattn WATTNR168.24): in-bounds tail rows for the FlashInfer prims_ts
# throughput_2cta FP8 kernel (k31_pts_tailflag.py). 0 = off (nothing imported or patched), 1 = on.
_K31_PTS_TAILFLAG = os.environ.get("K31_PTS_TAILFLAG", "0").strip()
if _K31_PTS_TAILFLAG not in ("0", "1"):
    raise ValueError(f"K31_PTS_TAILFLAG must be '0' or '1', got {_K31_PTS_TAILFLAG!r}")
# K31<<<
# K31>>> PTS_B2 (SGLANG_K31_PTS_B2, default off; wcore WCORER351.6, Modified by NVIDIA 12-09-2026): the Form B2 core
# (kernel_b2v2 / tasks_b2v2 / mla_decode_b2g), vendored beside this module and armed per call only through
# PrimsTSSparseMLA.forward(b2_ready=...). Off: no file loads and no extra argument.
_K31_PTS_B2 = os.environ.get("SGLANG_K31_PTS_B2", "0").strip()
if _K31_PTS_B2 not in ("0", "1"):
    raise ValueError(f"SGLANG_K31_PTS_B2 must be '0' or '1', got {_K31_PTS_B2!r}")
_K31_PTS_B2_DIR = Path(__file__).with_name("flashinfer_prims_ts_k31b2")
# module under flashinfer.attention.prims_ts: its git blob (mla_decode replaces the 784bfaf5 one)
_K31_PTS_B2_FILES = {
    "mla_decode": "b97092c17ae2c361a2893f1c12f77cec1b10bba4",  # wcore B2G v0.4 (apply_pts_pin_v04)
    "kernels.mla_decode.throughput_2cta.kernel": "80d9868f696f1b376a95bbcc3af891766d699def",
    "kernels.mla_decode.throughput_2cta.tasks": "7ac33bed0ecebea6ac928a282c548702a072e518",
}


def _k31_pts_b2_files(package: str) -> dict:
    """The vendored B2 core modules for load_vendored ({} with the word off)."""
    if _K31_PTS_B2 != "1":
        return {}
    logger.info(f"SGLANG_K31_PTS_B2 ENGAGE: B2 core files from {_K31_PTS_B2_DIR}")
    return {
        f"{package}.{name}": (_K31_PTS_B2_DIR.joinpath(*name.split(".")).with_suffix(".py"), blob)
        for name, blob in _K31_PTS_B2_FILES.items()
    }
# K31<<<

# SGLANG_ENABLE_PRIMS_TS_SM107 runs FlashInfer prims_ts at 784bfaf5 (#8186). The
# image overlays main 26bb6dc9's prims_ts/ (docker/k31-image); 784bfaf5 differs in
# three files, vendored verbatim beside this module and loaded under their own names.
_FI_784BFAF5_DIR = Path(__file__).with_name("flashinfer_prims_ts_784bfaf5")
# module under flashinfer.attention.prims_ts: its git blob at 784bfaf5
_FI_784BFAF5_FILES = {
    "mla_decode": "8101912f87e572cca263092e8d69d40cb2a49532",
    "kernels.mla_decode.helpers.nvfp4_kv": "194d608e0901e483f61aa74ef653a4182deb3887",
    "kernels.mla_decode.throughput_2cta.nvfp4_kv_load": (
        "12befbaebb3b1d74ce2ef6c48f2e0b411b8eca56"
    ),
}
# sha256 over every *.py (relative path, NUL, bytes; sorted), as the image's marker
_PRIMS_TS_TREES = {
    "31ce036cc1e27ab7c4372b2b07bb0755a63d7590e579931df28cc6b84de15633": "26bb6dc9",
    "ac72191a4a6db76cdaa8768e758ba87683f938e5021f1cbc62bc56a0d1fa0d97": "784bfaf5",
}


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


@functools.cache
def _use_flashinfer_prims_ts_784bfaf5() -> str:
    """Make flashinfer.attention.prims_ts FlashInfer 784bfaf5; returns the tree."""
    package = "flashinfer.attention.prims_ts"
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"SGLANG_ENABLE_PRIMS_TS_SM107: {package} is not installed")
    root = Path(next(iter(spec.submodule_search_locations)))
    tree = _PRIMS_TS_TREES.get(_tree_sha256(root))
    if tree == "784bfaf5" and _K31_PTS_B2 != "1":  # K31 PTS_B2: the B2 files load over either tree
        return tree
    if tree not in ("26bb6dc9", "784bfaf5"):  # K31 PTS_B2: was tree != "26bb6dc9" (the same with the word off)
        raise RuntimeError(
            "SGLANG_ENABLE_PRIMS_TS_SM107 needs FlashInfer prims_ts at 26bb6dc9 (the "
            "vendored 784bfaf5 files replace three of them) or 784bfaf5; "
            f"{root} is neither"
        )
    if package in sys.modules:
        raise RuntimeError(
            f"SGLANG_ENABLE_PRIMS_TS_SM107: {package} (26bb6dc9) was imported before "
            "the 784bfaf5 files could be loaded"
        )
    load_vendored(
        {
            f"{package}.{name}": (
                _FI_784BFAF5_DIR.joinpath(*name.split(".")).with_suffix(".py"),
                blob,
            )
            for name, blob in _FI_784BFAF5_FILES.items()
            if tree == "26bb6dc9"  # K31 PTS_B2: always true with the word off
        }
        | _k31_pts_b2_files(package)  # K31 PTS_B2: {} with the word off
    )
    logger.info(f"FlashInfer prims_ts: 784bfaf5 (#8186 files from {_FI_784BFAF5_DIR})")
    return tree


def _flashinfer_prims_ts():
    if envs.SGLANG_ENABLE_PRIMS_TS_SM107.get():
        _use_flashinfer_prims_ts_784bfaf5()
    elif _K31_PTS_B2 == "1":  # K31 PTS_B2: the B2 files load only with the 784bfaf5 set
        raise RuntimeError("SGLANG_K31_PTS_B2=1 needs SGLANG_ENABLE_PRIMS_TS_SM107")
    import flashinfer.attention.prims_ts as prims_ts

    # K31>>> PTS_TAILFLAG: patch before any plan compiles (idempotent; a DECLINED line means stock kernels)
    if _K31_PTS_TAILFLAG == "1":
        from sglang.srt.layers.attention.dsa import k31_pts_tailflag

        k31_pts_tailflag.apply()
    # K31<<<
    return prims_ts


# Decode/verify graphs plan their exact row count; eager batches above this share
# power-of-two capacity plans, so prefill chunks do not plan one kernel per size.
_EXACT_PLAN_MAX_ROWS = 1024


def _plan_capacity(rows: int) -> Optional[int]:
    """None plans exactly ``rows`` fixed rows; otherwise the packed row capacity."""
    if rows <= _EXACT_PLAN_MAX_ROWS:
        return None
    return 1 << (rows - 1).bit_length()


def check_prims_ts_sparse_mla_support(
    *, device: torch.device, num_heads: int, kv_lora_rank: int, qk_rope_head_dim: int
) -> None:
    """Fail at startup, not at the first forward, when the installed FlashInfer
    cannot plan the D576 native-E4M3 sparse MLA this backend needs."""
    if (kv_lora_rank, qk_rope_head_dim) != (512, 64):
        raise ValueError(
            "--dsa-*-backend prims_ts supports D576 MLA "
            f"(kv_lora_rank 512, qk_rope_head_dim 64); got {kv_lora_rank}, "
            f"{qk_rope_head_dim}."
        )
    allowed = ((10, 0), (10, 3))
    if envs.SGLANG_ENABLE_PRIMS_TS_SM107.get():
        allowed += ((10, 7),)
    if torch.cuda.get_device_capability(device) not in allowed:
        raise ValueError(
            "Prims-TS sparse MLA requires SM100 or SM103 "
            "(SM107 with SGLANG_ENABLE_PRIMS_TS_SM107=1)."
        )
    try:
        _flashinfer_prims_ts().get_prims_ts_sparse_mla_decode_workspace_size(
            device,
            1,
            num_heads,
            max_topk=2048,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_cache_format="native",
            return_lse=True,
        )
    except (ImportError, TypeError, ValueError, NotImplementedError) as exc:
        raise RuntimeError(
            "--dsa-*-backend prims_ts needs FlashInfer Prims-TS with D576 native-FP8 "
            "sparse MLA (flashinfer-ai/flashinfer#7410 and #7984; SM107 also #8186): "
            f"{exc}"
        ) from exc


class PrimsTSSparseMLA:
    """Planned Prims-TS sparse MLA launches, keyed by row plan, heads and top-k width.

    Plans compile and allocate, so they are made on eager calls; the CUDA graph
    runner's eager warmups plan every captured row count before its capture.
    """

    def __init__(self, device: torch.device):
        # Plans compare tensor devices with this one, so it carries the index.
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._plans: dict[tuple[int, int, int, bool], object] = {}
        # packed plans' [0, rows] query offsets, keyed like _plans
        self._qo_indptr: dict[tuple[int, int, int, bool], torch.Tensor] = {}

    def _wrapper(self, *, rows: int, heads: int, width: int):
        BatchSparseMLADecodePagedTSWrapper = (
            _flashinfer_prims_ts().BatchSparseMLADecodePagedTSWrapper
        )
        capacity = _plan_capacity(rows)
        packed = capacity is not None
        key = (capacity if packed else rows, heads, width, packed)
        wrapper = self._plans.get(key)
        if wrapper is not None:
            return wrapper, self._qo_indptr.get(key)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Prims-TS sparse MLA has no plan for {rows} rows x {heads} heads; "
                "graph capture must follow an eager run of the same shape."
            )
        # K31HT>>> PREFILL_JIT_WARM: time new plans after the warm-up (None when it is off or not done)
        t_plan = time.perf_counter() if _k31_warm_state["done"] else None
        # K31HT<<<
        wrapper = BatchSparseMLADecodePagedTSWrapper()
        wrapper.plan(
            self.device,
            1 if packed else rows,
            heads,
            max_topk=width,
            max_q_len=capacity if packed else 1,
            packed_query=packed,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format="native",
            return_lse=True,
        )
        self._plans[key] = wrapper
        # K31HT>>> PREFILL_JIT_WARM
        if t_plan is not None:
            _k31_warm_note_slow_plan(key, time.perf_counter() - t_plan)
        # K31HT<<<
        if packed:
            self._qo_indptr[key] = torch.zeros(2, dtype=torch.int32, device=self.device)
        return wrapper, self._qo_indptr.get(key)

    # K31>>> PTS_B2
    def b2_refusal(self, *, rows: int, heads: int, width: int) -> Optional[str]:
        """Why an armed call of this shape would be refused (None = it arms). Host only and makes no plan, so the first
        eager call of a shape runs unarmed (and plans); the core-side guard in run() applies the same test."""
        if _K31_PTS_B2 != "1":
            return "SGLANG_K31_PTS_B2 off"
        if rows <= 0 or _plan_capacity(rows) is not None:
            return f"rows {rows}: empty or packed plan"
        wrapper = self._plans.get((rows, heads, width, False))
        if wrapper is None:
            return "no plan for this shape yet"
        return wrapper.k31_b2_refusal(rows)
    # K31<<<

    def forward(
        self,
        *,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        sm_scale: float,
        kv_scale: float,
        b2_ready: Optional[tuple] = None,  # K31 PTS_B2: (mine, other, armed_rows) from B2Host.arm, or None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q [rows, H, 576] E4M3; kv_cache raw rows viewable as [N, 576] E4M3;
        indices [rows, K] int32 cache rows (-1 holes); lengths [rows] int32 <= K.
        Returns BF16 [rows, H, 512] and natural-log LSE [rows, H] (-inf, zero
        output for a row with no keys)."""
        rows, heads, head_dim = q.shape
        # K31>>> PTS_B2: an armed call needs the word and exactly one fixed-row core launch
        if b2_ready is not None and (
            _K31_PTS_B2 != "1" or rows == 0 or _plan_capacity(rows) is not None
        ):
            raise RuntimeError(
                f"SGLANG_K31_PTS_B2: refused an armed call (word {_K31_PTS_B2}, rows {rows})"
            )
        # K31<<<
        out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=q.device)
        lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
        if rows == 0:
            return out, lse
        width = indices.shape[1]
        wrapper, qo_indptr = self._wrapper(rows=rows, heads=heads, width=width)
        kv_rows = kv_cache.view(torch.float8_e4m3fn).view(-1, head_dim)
        # K31>>> PTS_TAILFLAG: bit 30 must be free (< 2**30 pool rows); host only, once per pool
        if _K31_PTS_TAILFLAG == "1":
            from sglang.srt.layers.attention.dsa import k31_pts_tailflag

            k31_pts_tailflag.check_pool(kv_rows, head_dim)
        # K31<<<
        # The per-tensor KV descale multiplies both the QK logits and the
        # weighted V sum; the query is cast unscaled.
        kwargs = dict(
            softmax_scale=sm_scale * kv_scale,
            output_scale=kv_scale,
            validate=False,
        )
        if b2_ready is not None:  # K31 PTS_B2 (None: the wrapper call is byte for byte today's)
            kwargs["k31_b2"] = tuple(int(v) for v in b2_ready)
        if qo_indptr is not None:
            qo_indptr[1:].fill_(rows)
            wrapper.run(
                q,
                kv_rows,
                indices,
                lengths,
                qo_indptr=qo_indptr,
                out=out,
                lse=lse,
                **kwargs,
            )
        else:
            wrapper.run(
                q.view(rows, 1, heads, head_dim),
                kv_rows,
                indices,
                lengths,
                out=out.view(rows, 1, heads, 512),
                lse=lse.view(rows, 1, heads),
                **kwargs,
            )
        return out, lse


# K31HT>>> PREFILL_JIT_WARM (SGLANG_K31_PREFILL_JIT_WARM, default off; wattn WATTNR140.1: the prims_ts part of the MID tree's warm-up)
# Startup build of every Prims-TS sparse-MLA compile spec a prefill extend can reach (exact plans of 1..1024 rows, packed power-of-two
# capacities up to max_rows), so no P step compiles or disk-loads a kernel while serving (first plan in a process measured 7.2-10.0 s
# cold, 1.05 s from the disk cache). Discovery runs each plan as served with the compile replaced by a recorder (nothing compiles);
# each distinct spec is then built once through the stock path (FlashInfer's locked build, persisted on disk; functools-cached in this
# process). After the warm-up a plan that takes >= 1 s logs a MISS line. Every rank warms itself (PP x TP1 ranks share no TP group).
K31_JIT_WARM_ENV = "SGLANG_K31_PREFILL_JIT_WARM"
K31_JIT_WARM_WIDTHS_ENV = "SGLANG_K31_PREFILL_JIT_WARM_WIDTHS"  # comma list of top-k widths; default: the index top-k padded to 4
K31_JIT_WARM_MAX_ROWS_ENV = "SGLANG_K31_PREFILL_JIT_WARM_MAX_ROWS"  # override of the largest prefill extend (rows) to warm
_K31_WARM_TAG = "K31 PREFILL JIT WARM"
_K31_WARM_SLOW_PLAN_S = 1.0  # a cached plan takes milliseconds, a disk load about 1 s, a CuTe compile 7-40 s
_k31_warm_state = {"done": False, "misses": 0, "specs": 0, "info": None}


def k31_jit_warm_enabled() -> bool:
    return os.environ.get(K31_JIT_WARM_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def _k31_warm_note_slow_plan(key, seconds: float) -> None:
    if seconds >= _K31_WARM_SLOW_PLAN_S:
        _k31_warm_state["misses"] += 1
        logger.warning(
            "%s MISS #%d: Prims-TS plan (rows/cap, heads, width, packed)=%s took %.1f s after the warm-up",
            _K31_WARM_TAG, _k31_warm_state["misses"], key, seconds,
        )


def _k31_pow2_caps(max_rows: int) -> list[int]:
    """Packed plan capacities (powers of two above the exact-plan limit) that a prefill of <= max_rows rows can use."""
    caps, cap = [], 2 * _EXACT_PLAN_MAX_ROWS
    while cap // 2 < max_rows:
        caps.append(cap)
        cap *= 2
    return caps


def k31_warm_shapes(*, heads: int, index_topk: int, max_rows: int, widths_env: str = "") -> list[tuple[int, int, int]]:
    """(rows, heads, width) for every PrimsTSSparseMLA._wrapper key a prefill extend of <= max_rows rows can reach."""
    if widths_env.strip():
        widths = sorted({int(w) for w in widths_env.split(",") if w.strip()})
    else:
        widths = [((index_topk + 3) // 4) * 4]
    shapes = []
    for width in widths:
        shapes += [(r, heads, width) for r in range(1, min(max_rows, _EXACT_PLAN_MAX_ROWS) + 1)]
        shapes += [(cap, heads, width) for cap in _k31_pow2_caps(max_rows)]
    return shapes


def _k31_mla_decode_module():
    _flashinfer_prims_ts()  # loads the vendored 784bfaf5 files first under SGLANG_ENABLE_PRIMS_TS_SM107
    import flashinfer.attention.prims_ts.mla_decode as fi_mla

    return fi_mla


def _k31_discover_specs(device: torch.device, shapes) -> tuple[list, float]:
    """Run each plan exactly as served with the compile replaced by a recorder; return the distinct compile specs."""
    fi_mla = _k31_mla_decode_module()
    real = fi_mla._get_compiled_mla_decode
    specs: dict = {}

    def record(spec):
        specs.setdefault(spec, None)
        return None

    probe = PrimsTSSparseMLA(device)
    t0 = time.perf_counter()
    fi_mla._get_compiled_mla_decode = record
    try:
        for rows, heads, width in shapes:
            probe._wrapper(rows=rows, heads=heads, width=width)
            probe._plans.clear()
            probe._qo_indptr.clear()
    finally:
        fi_mla._get_compiled_mla_decode = real
    return list(specs), time.perf_counter() - t0


def k31_prefill_jit_warm(*, device: torch.device, heads: int, index_topk: int, max_rows: int) -> dict:
    """Build every prefill compile spec on this rank (once a process); returns the counts and times it logs."""
    if _k31_warm_state["done"]:
        return dict(_k31_warm_state["info"] or {}, repeat=True)
    t0 = time.perf_counter()
    env_rows = os.environ.get(K31_JIT_WARM_MAX_ROWS_ENV, "").strip()
    if env_rows:
        max_rows = int(env_rows)
    shapes = k31_warm_shapes(
        heads=heads, index_topk=index_topk, max_rows=max_rows, widths_env=os.environ.get(K31_JIT_WARM_WIDTHS_ENV, "")
    )
    specs, t_discover = _k31_discover_specs(device, shapes)
    fi_mla = _k31_mla_decode_module()
    failed, t1 = 0, time.perf_counter()
    for spec in specs:
        try:
            fi_mla._get_compiled_mla_decode(spec)
        except Exception as exc:  # the served path builds it lazily, as without the warm-up
            failed += 1
            logger.warning("%s: build failed (%s: %s)", _K31_WARM_TAG, type(exc).__name__, exc)
    info = dict(
        shapes=len(shapes), specs=len(specs), failed=failed, max_rows=max_rows, heads=heads,
        widths=sorted({w for _, _, w in shapes}), caps=_k31_pow2_caps(max_rows),
        t_discover=round(t_discover, 2), t_build=round(time.perf_counter() - t1, 2), t_total=round(time.perf_counter() - t0, 2),
    )
    _k31_warm_state.update(done=True, specs=len(specs), info=info)
    logger.info("%s done: %s", _K31_WARM_TAG, info)
    return info


def k31_warm_max_rows(model_runner) -> int:
    """Largest prefill extend: max of chunked_prefill_size and max_prefill_tokens when the runner carries them, else 16384."""
    sa = getattr(model_runner, "server_args", None)
    vals = [getattr(sa, n, None) for n in ("chunked_prefill_size", "max_prefill_tokens")]
    vals = [int(v) for v in vals if isinstance(v, int) and v > 0]
    return max(vals) if vals else 16384


# K31HT<<<
