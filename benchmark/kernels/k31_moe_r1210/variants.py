"""Bench-only scheduler arms for the installed FlashInfer W4A4 MoE core.

Call ``set_variant`` outside compilation, warmup and timing windows. This module
patches two Python globals in one process; concurrent MoE calls are unsupported.
It does not edit FlashInfer, SGLang runtime code, tactic tables, or quantization.
The stock wrappers specialize their compile caches on ``raster_along_m``.
Rubin swizzle/grid arms additionally have separate cache dictionaries and
subclasses that change only ``_compute_grid``; no kernel body is copied or edited.
"""

from functools import partial
from importlib import import_module

VARIANTS = (
    "served",
    "fc1_m_fast",
    "both_m_fast",
    "fc1_swizzle4",
    "fc1_swizzle8",
    "both_g128",
    "both_g160",
    "both_g192",
)

_originals = None
_gather_state = None
_finalize_state = None
_swizzle_classes = {}
_swizzle_caches = {}
_grid_classes = {}
_grid_caches = {}


def _make_grid_cap_class(stock_cls, grid_cap, role):
    """Limit persistent clusters through the stock grid builder.

    Source: the Rubin FC1/FC2 ``_compute_grid`` methods and CUTLASS
    ``StaticPersistentTileScheduler.get_grid_shape``. Preserve tile order,
    logical dimensions, and all kernel math. The served tactics use cluster
    (1, 1), so each persistent cluster is one CTA; this is not an SM affinity
    or SM-count setting. The stock builder also clips to the problem size.
    """

    class GridCapped(stock_cls):
        @staticmethod
        def _compute_grid(
            c,
            cta_tile_shape_mnk,
            cluster_shape_mn,
            max_active_clusters,
            raster_along_m=False,
        ):
            return stock_cls._compute_grid(
                c,
                cta_tile_shape_mnk,
                cluster_shape_mn,
                min(max_active_clusters, grid_cap),
                raster_along_m=raster_along_m,
            )

    GridCapped.__name__ = f"R1210{role}Grid{grid_cap}"
    GridCapped.__qualname__ = GridCapped.__name__
    return GridCapped


def _make_swizzle_class(stock_cls, swizzle_size):
    """Use the stock grid geometry and the DSL's bounded-M layout.

    Source: CUTLASS ``utils/static_persistent_tile_scheduler.py``,
    ``PersistentTileSchedulerParams.__init__``. With raster False and swizzle
    G, its linear order is M%G, N, M//G. It rounds the *schedule's* M extent
    up to G, while preserving the original logical tile shape.

    The kernel's raster flag must remain True: its False branch stops at the
    first invalid M, which is unsafe when M revisits a group after padding.
    The True branch skips invalid tiles and continues. The scheduler Params
    independently receive False to select the bounded-M swizzle.
    """
    utils = import_module("cutlass.utils")

    class SwizzledGather(stock_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Set the stored flag after construction so a positional raster
            # argument cannot collide with a keyword. The stock constructor
            # only stores this flag; grid/kernel specialization happens later.
            self.raster_along_m = True

        @staticmethod
        def _compute_grid(
            c,
            cta_tile_shape_mnk,
            cluster_shape_mn,
            max_active_clusters,
            raster_along_m=False,
        ):
            stock_params, grid = stock_cls._compute_grid(
                c,
                cta_tile_shape_mnk,
                cluster_shape_mn,
                max_active_clusters,
                raster_along_m=False,
            )
            params = utils.PersistentTileSchedulerParams(
                stock_params.problem_shape_ntile_mnl,
                (*cluster_shape_mn, 1),
                swizzle_size=swizzle_size,
                raster_along_m=False,
            )
            # Keep exactly the stock persistent grid, including the active
            # cluster cap. Rounded schedule entries only add skipped work;
            # they do not allocate or dereference extra tensor rows.
            return params, grid

    SwizzledGather.__name__ = f"R1210Fc1Swizzle{swizzle_size}"
    SwizzledGather.__qualname__ = SwizzledGather.__name__
    return SwizzledGather


def set_variant(name: str) -> None:
    """Select one serial benchmark arm, restoring both stock callables first.

    ``fc1_m_fast`` changes only FC1's persistent tile traversal. The original
    unpermuted NVFP4 input is small enough to make L2 reuse plausible at the
    requested shapes. ``both_m_fast`` is a diagnostic: FC2 reads an expanded
    intermediate, so sweeping all M tiles per N tile may increase its traffic.
    ``served`` reinstates the exact callable objects saved on the first call.
    """
    if name not in VARIANTS:
        raise ValueError(f"Unknown MoE variant {name!r}; choose from {VARIANTS}")

    global _originals, _gather_state, _finalize_state
    core = import_module("flashinfer.fused_moe.cute_dsl.fused_moe")
    if _originals is None:
        _originals = (
            core.blockscaled_contiguous_gather_grouped_gemm_act_fusion,
            core.blockscaled_contiguous_grouped_gemm_finalize_fusion,
        )

    fc1, fc2 = _originals
    core.blockscaled_contiguous_gather_grouped_gemm_act_fusion = fc1
    core.blockscaled_contiguous_grouped_gemm_finalize_fusion = fc2
    if _gather_state is not None:
        gather, stock_factory, stock_cache = _gather_state
        gather._sm107_swiglu_kernel_cls = stock_factory
        gather._gather_kernel_cache = stock_cache
    if _finalize_state is not None:
        finalize, stock_factory, stock_cache = _finalize_state
        finalize._sm107_finalize_kernel_cls = stock_factory
        finalize._finalize_kernel_cache = stock_cache
    if name in ("fc1_m_fast", "both_m_fast"):
        core.blockscaled_contiguous_gather_grouped_gemm_act_fusion = partial(
            fc1, raster_along_m=True
        )
    if name == "both_m_fast":
        core.blockscaled_contiguous_grouped_gemm_finalize_fusion = partial(
            fc2, raster_along_m=True
        )
    if name.startswith("fc1_swizzle") or name.startswith("both_g"):
        if _gather_state is None:
            gather = import_module(
                "flashinfer.fused_moe.cute_dsl."
                "blockscaled_contiguous_gather_grouped_gemm_act_fusion"
            )
            _gather_state = (
                gather,
                gather._sm107_swiglu_kernel_cls,
                gather._gather_kernel_cache,
            )
    if name in ("fc1_swizzle4", "fc1_swizzle8"):
        gather, stock_factory, _ = _gather_state
        if name not in _swizzle_classes:
            _swizzle_classes[name] = _make_swizzle_class(
                stock_factory(), int(name.removeprefix("fc1_swizzle"))
            )
            _swizzle_caches[name] = {}
        gather._sm107_swiglu_kernel_cls = lambda: _swizzle_classes[name]
        gather._gather_kernel_cache = _swizzle_caches[name]
        core.blockscaled_contiguous_gather_grouped_gemm_act_fusion = partial(
            fc1, raster_along_m=True
        )
    if name.startswith("both_g"):
        if _finalize_state is None:
            finalize = import_module(
                "flashinfer.fused_moe.cute_dsl."
                "blockscaled_contiguous_grouped_gemm_finalize_fusion"
            )
            _finalize_state = (
                finalize,
                finalize._sm107_finalize_kernel_cls,
                finalize._finalize_kernel_cache,
            )
        gather, gather_factory, _ = _gather_state
        finalize, finalize_factory, _ = _finalize_state
        if name not in _grid_classes:
            cap = int(name.removeprefix("both_g"))
            _grid_classes[name] = (
                _make_grid_cap_class(gather_factory(), cap, "Fc1"),
                _make_grid_cap_class(finalize_factory(), cap, "Fc2"),
            )
            _grid_caches[name] = ({}, {})
        fc1_class, fc2_class = _grid_classes[name]
        gather._sm107_swiglu_kernel_cls = lambda: fc1_class
        finalize._sm107_finalize_kernel_cls = lambda: fc2_class
        gather._gather_kernel_cache, finalize._finalize_kernel_cache = _grid_caches[name]
