"""Narrow H28 NVFP4 MLA -> native FP8 PD bridge; existing kernels/transport.

Only target/draft KV rows are converted. DSA indexer state and request metadata
retain the original byte-copy paths. No new quantizer or decode kernel is used.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
CAPABILITY = "dsa_nvfp4_to_fp8_unit_v1"
# Both ends store TensorRT-LLM NVFP4 rows at a 368-byte stride: pages move as plain bytes.
TRTROW_CAPABILITY = "dsa_nvfp4_trtrow368_v1"
TRTROW_ROW = 368
# SGLANG_DSA_D576_INPLACE decode: 352-byte nvfp4.fp8rope records; a TRTROW_CAPABILITY prefill
# converts its rows at send time (kv_transfer_converter = FP8ROPE_CAPABILITY).
FP8ROPE_CAPABILITY = "dsa_nvfp4_fp8rope352_v1"
FP8ROPE_ROW = 352
# Converter marker of a SGLANG_DSA_P_RECORDS prefill, whose own pool holds FP8ROPE records
# (kv_row_capability = FP8ROPE_CAPABILITY): pages arrive as plain bytes, no conversion.
FP8ROPE_NATIVE_CAPABILITY = "dsa_nvfp4_fp8rope352_native_v1"
# Prefill (kv_row_capability, kv_transfer_converter) pairs an FP8ROPE_CAPABILITY decode accepts.
FP8ROPE_PREFILL_PAIRS = {
    (TRTROW_CAPABILITY, FP8ROPE_CAPABILITY): "psend",
    (FP8ROPE_CAPABILITY, FP8ROPE_NATIVE_CAPABILITY): "native",
}
# Poisoned transfer handles can outlive their manager during a role switch.
# Keep allocation/pool ownership until process exit; never recycle these buffers.
_QUARANTINED_SENDERS = []
PAGE_SIZE = 64
PACKED_ROWS = (360, 368)  # NVFP4 MLA row strides (nvfp4_mla_row360_layout.SUPPORTED_ROW_STRIDES)
FP8_ROW = 576


def effective_unit_scales(attention_layers):
    """Match DSA's None -> 1 scale rule; verify loaded layers, not config guesses."""
    manifest = []
    for layer in attention_layers:
        scales = tuple(
            1.0 if getattr(layer, name, None) is None else float(getattr(layer, name))
            for name in ("k_scale_float", "v_scale_float")
        )
        if scales != (1.0, 1.0):
            raise ValueError(
                f"H28 mixed PD requires effective unit FP8 scales, "
                f"layer={layer.layer_id}, k/v={scales}"
            )
        manifest.append((int(layer.layer_id), *scales))
    if not manifest:
        raise ValueError("H28 mixed PD could not identify loaded attention layers")
    return manifest


def _pool_entries(target, draft, total_layers, pointers, *, nvfp4):
    """Bind actual registered pointers to owning pool and local/global layer IDs."""
    entries = {}
    for is_draft, pool in ((False, target), (True, draft)):
        if pool is None:
            continue
        if (
            pool.page_size != PAGE_SIZE
            or pool.kv_lora_rank + pool.qk_rope_head_dim != FP8_ROW
        ):
            raise ValueError("H28 mixed PD supports 64-token, 576-wide MLA only")
        ptrs, lengths, strides = pool.get_contiguous_buf_infos()
        if len(ptrs) != pool.layer_num or len(pool.kv_buffer) != len(ptrs):
            raise ValueError("H28 mixed PD requires one KV buffer per layer")
        for i, (ptr, length, stride, tensor) in enumerate(
            zip(ptrs, lengths, strides, pool.kv_buffer)
        ):
            row = pool.kv_cache_dim if nvfp4 else FP8_ROW
            if nvfp4 and row not in PACKED_ROWS:
                raise ValueError("H28 mixed PD NVFP4 row stride must be 360 or 368")
            expected = PAGE_SIZE * row
            if ptr != tensor.data_ptr() or stride != expected or length % expected:
                raise ValueError("H28 mixed PD KV pointer/stride layout mismatch")
            layer_id = int(pool.start_layer + i)
            wire_id = total_layers + i if is_draft else layer_id
            if ptr in entries:
                raise ValueError("H28 mixed PD encountered aliased KV entries")
            entries[ptr] = (pool, layer_id, wire_id, length // expected)
    if len(entries) != len(pointers) or set(entries) != set(pointers):
        raise ValueError(
            "H28 mixed PD descriptors do not cover registered target/draft KV"
        )
    return [entries[ptr] for ptr in pointers]


def trtrow368_capability(target, draft):
    """TRTROW_CAPABILITY when the target and draft pools hold 368-byte TRT rows;
    FP8ROPE_CAPABILITY when both are SGLANG_DSA_D576_INPLACE record pools."""
    from sglang.srt.mem_cache.memory_pool import DSAFp8RopeRecordTokenToKVPool

    pools = [pool for pool in (target, draft) if pool is not None]
    if all(pool.kv_cache_dim == TRTROW_ROW for pool in pools):
        return TRTROW_CAPABILITY
    if all(
        isinstance(pool, DSAFp8RopeRecordTokenToKVPool)
        and pool.kv_cache_dim == FP8ROPE_ROW
        for pool in pools
    ):
        return FP8ROPE_CAPABILITY
    return None


def decode_peer_refusal(decode_capability, prefill_capability, prefill_converter):
    """None when a decode with ``decode_capability`` may take this prefill's KV pages, else why not.

    An FP8ROPE_CAPABILITY (SGLANG_DSA_D576_INPLACE) decode takes a TRT-row prefill with the
    FP8ROPE converter (PSEND) or a records prefill (SGLANG_DSA_P_RECORDS); nothing else."""
    if decode_capability == FP8ROPE_CAPABILITY:
        if (prefill_capability, prefill_converter) in FP8ROPE_PREFILL_PAIRS:
            return None
        return (
            f"KV row capability mismatch: decode stores {decode_capability} records and needs "
            f"a prefill with {TRTROW_CAPABILITY} rows + the {FP8ROPE_CAPABILITY} converter "
            f"(P SGLANG_DSA_D576_PSEND=1) or {FP8ROPE_CAPABILITY} records + "
            f"{FP8ROPE_NATIVE_CAPABILITY} (P SGLANG_DSA_P_RECORDS=1), but prefill advertises "
            f"{prefill_capability} / {prefill_converter}."
        )
    if decode_capability is not None and prefill_capability != decode_capability:
        return (
            f"KV row capability mismatch: decode stores {decode_capability} "
            f"rows, but prefill advertises {prefill_capability}."
        )
    return None


def validate_trtrow_peer(source_strides, destination_capability, destination_strides):
    """Plain row copy only between two 368-byte TRT-row pools of 64-token pages."""
    if destination_capability != TRTROW_CAPABILITY:
        raise ValueError("TRT-row PD peer does not advertise " + TRTROW_CAPABILITY)
    stride = TRTROW_ROW * PAGE_SIZE
    if any(s != stride for s in source_strides) or any(
        s != stride for s in destination_strides
    ):
        raise ValueError("TRT-row PD page stride is not 368 x 64 on both ends")


class WireLog:
    """SGLANG_NVFP4_PD_WIRE_LOG=<N> (proof only): the bytes P hands the transfer engine, split by
    source buffer into main MLA KV (pool or bridge scratch) vs. state (index-K, ...) vs. aux,
    logged every N KV sends. Off when unset."""

    MODES = ("main", "state", "aux")

    def __init__(self, kv_args, every):
        import threading

        import numpy as np

        self.np = np
        self.every = every
        self.page_size = kv_args.page_size
        self.layers = len(kv_args.kv_data_ptrs)
        self.row_stride = kv_args.kv_item_lens[0] // kv_args.page_size
        other = [(-1, 0, 0)] + [
            (p, n, 1)
            for ptrs, lens in zip(kv_args.state_data_ptrs, kv_args.state_data_lens)
            for p, n in zip(ptrs, lens)
        ] + [(p, n, 2) for p, n in zip(kv_args.aux_data_ptrs, kv_args.aux_data_lens)]
        other.sort()
        self.starts = np.array([o[0] for o in other], dtype=np.int64)
        self.ends = np.array([o[0] + o[1] for o in other], dtype=np.int64)
        self.kinds = np.array([o[2] for o in other], dtype=np.int64)
        self.lock = threading.Lock()
        self.bytes = [0, 0, 0]
        self.sends = self.pages = 0
        self.modes = set()

    def add(self, src_addrs, lengths):
        """Account one batch exactly as handed to batch_transfer_sync."""
        np = self.np
        src = np.asarray(src_addrs, dtype=np.int64)
        n = np.asarray(lengths, dtype=np.int64)
        i = np.searchsorted(self.starts, src, side="right") - 1
        kind = np.where(src < self.ends[i], self.kinds[i], 0)
        with self.lock:
            for k in range(3):
                self.bytes[k] += int(n[kind == k].sum())

    @staticmethod
    def mode(kv_args, info):
        if getattr(kv_args, "nvfp4_pd_sources", None) is not None and info.nvfp4_pd is not None:
            return "fp8_bridge"
        row_capability = getattr(kv_args, "kv_row_capability", None)
        if row_capability is not None and info.kv_row_capability == row_capability:
            return "trtrow368_copy"
        return "plain"

    def negotiated(self, session, kv_args, info, mismatch):
        peer_caps = [c for c in (info.kv_row_capability, (info.nvfp4_pd or {}).get("capability")) if c]
        logger.info(
            "NVFP4_PD_CAPABILITY peer=%s mode=%s peer_caps=%s row_stride_bytes=%d "
            "dst_row_stride_bytes=%s mismatch=%s",
            session,
            self.mode(kv_args, info),
            ",".join(peer_caps) or "none",
            self.row_stride,
            info.dst_kv_item_lens[0] // self.page_size if info.dst_kv_item_lens else "unknown",
            mismatch,
        )

    def sent(self, pages, kv_args, info):
        """One KV send finished; every N sends log the window. State/aux of a request's last
        chunk go out after its KV, so they can land in the next window."""
        with self.lock:
            self.sends += 1
            self.pages += pages
            self.modes.add(self.mode(kv_args, info))
            if self.sends % self.every:
                return
            (main, state, aux), tokens, modes = self.bytes, self.pages * self.page_size, self.modes
            self.bytes, self.pages, self.modes = [0, 0, 0], 0, set()
        logger.info(
            "NVFP4_PD_WIRE sends=%d tokens=%d main_bytes=%d bytes_per_token_layer=%.1f "
            "bytes_per_token=%.1f row_stride=%d mode=%s state_bytes=%d aux_bytes=%d",
            self.sends,
            tokens,
            main,
            main / max(tokens * self.layers, 1),
            main / max(tokens, 1),
            self.row_stride,
            "+".join(sorted(modes)),
            state,
            aux,
        )


def bind_source(args, target, draft, total_layers):
    from sglang.srt.mem_cache.memory_pool import DSANVFP4TokenToKVPool

    # Advertised next to the FP8 conversion: each decode peer picks one path.
    args.kv_row_capability = trtrow368_capability(target, draft)
    if not isinstance(target, DSANVFP4TokenToKVPool):
        return
    if draft is not None and not isinstance(draft, DSANVFP4TokenToKVPool):
        raise ValueError("H28 mixed PD requires target/draft NVFP4 KV on prefill")
    args.nvfp4_pd_sources = _pool_entries(
        target, draft, total_layers, args.kv_data_ptrs, nvfp4=True
    )
    logger.info(
        "H28 mixed PD prefill source: target/draft KV entries=%s; packed row=%s; indexer/state unchanged",
        [(entry[2], entry[3]) for entry in args.nvfp4_pd_sources],
        target.kv_cache_dim,
    )


def bind_destination(args, target, draft, total_layers, models):
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    args.kv_row_capability = trtrow368_capability(target, draft)
    if args.kv_row_capability == FP8ROPE_CAPABILITY:
        item_len = FP8ROPE_ROW * PAGE_SIZE
        if any(length != item_len for length in args.kv_item_lens):
            raise ValueError(
                f"{FP8ROPE_CAPABILITY} destination needs {item_len}-byte KV pages, "
                f"got {sorted(set(args.kv_item_lens))}"
            )
        logger.info(
            "DSA_D576_INPLACE capability %s item_len=%d", FP8ROPE_CAPABILITY, item_len
        )
        return
    if args.kv_row_capability is not None:
        logger.info("TRT-row PD decode destination: %s", args.kv_row_capability)
        return
    if args.kv_cache_dtype_str not in ("fp8_e4m3", "fp8_e4m3fn") or not isinstance(
        target, DSATokenToKVPool
    ):
        return
    if draft is not None and not isinstance(draft, DSATokenToKVPool):
        return
    layers = [
        module
        for model in models
        for module in model.modules()
        if isinstance(module, RadixAttention)
    ]
    try:
        scales = effective_unit_scales(layers)
        entries = _pool_entries(
            target, draft, total_layers, args.kv_data_ptrs, nvfp4=False
        )
    except ValueError as error:
        # Ordinary FP8 peers remain valid; mixed-dtype bootstrap stays rejected.
        args.nvfp4_pd_unsupported = str(error)
        logger.info("H28 mixed PD destination unsupported: %s", error)
        return
    args.nvfp4_pd_destination = {
        "capability": CAPABILITY,
        "dtype": args.kv_cache_dtype_str,
        "ids": [entry[2] for entry in entries],
        "page_capacities": [entry[3] for entry in entries],
        "page_size": PAGE_SIZE,
        "row_bytes": FP8_ROW,
        "effective_unit_scales": True,
    }
    logger.info(
        "H28 mixed PD native FP8 destination loaded scales verified: %s; entries=%s",
        scales,
        args.nvfp4_pd_destination["ids"],
    )


def validate_peer(
    sources, source_strides, destination, destination_ptrs, destination_strides
):
    """No general dtype/layout bypass: allow this exact conversion domain only."""
    if (
        not destination
        or destination.get("capability") != CAPABILITY
        or destination.get("dtype") not in ("fp8_e4m3", "fp8_e4m3fn")
        or destination.get("page_size") != PAGE_SIZE
        or destination.get("row_bytes") != FP8_ROW
        or destination.get("effective_unit_scales") is not True
    ):
        raise ValueError("H28 mixed PD peer lacks native unit-scale FP8 capability")
    ids = destination.get("ids", [])
    capacities = destination.get("page_capacities", [])
    if (
        len(ids) != len(destination_ptrs)
        or len(capacities) != len(ids)
        or len(destination_strides) != len(ids)
        or len(set(ids)) != len(ids)
        or len(sources) != len(source_strides)
        or any(type(n) is not int or n <= 0 for n in capacities)
    ):
        raise ValueError("H28 mixed PD peer entry lists are inconsistent")
    by_id = {layer_id: i for i, layer_id in enumerate(ids)}
    pairs = []
    for i, (pool, _, wire_id, _) in enumerate(sources):
        j = by_id.get(wire_id)
        if (
            j is None
            or pool.kv_cache_dim not in PACKED_ROWS
            or source_strides[i] != pool.kv_cache_dim * PAGE_SIZE
            or destination_strides[j] != FP8_ROW * PAGE_SIZE
        ):
            raise ValueError("H28 mixed PD target/draft layer or page stride mismatch")
        pairs.append((i, j))
    return pairs


def plan_page_blocks(
    source_pages, destination_pages, source_capacity, destination_capacity
):
    """Dense scratch page ordinal -> real destination page; numpy integers allowed."""
    import operator

    try:
        src = [operator.index(p) for p in source_pages]
        dst = [operator.index(p) for p in destination_pages]
    except TypeError as error:
        raise ValueError("H28 mixed PD page IDs must be integers") from error
    if (
        len(src) != len(dst)
        or any(p < 0 or p >= source_capacity for p in src)
        or any(p < 0 or p >= destination_capacity for p in dst)
    ):
        raise ValueError("H28 mixed PD page vector exceeds registered KV buffer")
    blocks = []
    stride = PAGE_SIZE * FP8_ROW
    for ordinal, page in enumerate(dst):
        start = ordinal * stride
        end = page * stride
        if (
            blocks
            and blocks[-1][0] + blocks[-1][2] == start
            and blocks[-1][1] + blocks[-1][2] == end
        ):
            old = blocks[-1]
            blocks[-1] = (old[0], old[1], old[2] + stride)
        else:
            blocks.append((start, end, stride))
    return src, blocks


class NVFP4PDSender:
    """One transfer worker owns this scratch until transport has settled.

    Failed/unsettled sends quarantine this object in its manager until process
    teardown. They cannot reuse/deregister scratch or claim a successful ACK.
    """

    def __init__(self, manager):
        import torch
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
        from sglang.srt.disaggregation.common.staging_handler import (
            _get_custom_mem_pool,
        )
        from sglang.srt.runtime_context import get_schedule

        self.manager = manager
        self.sources = manager.kv_args.nvfp4_pd_sources
        tokens = get_schedule().chunked_prefill_size
        if tokens is None or tokens <= 0 or tokens % PAGE_SIZE:
            raise ValueError(
                "H28 mixed PD requires positive page-aligned chunked prefill size"
            )
        self.max_pages = tokens // PAGE_SIZE
        self.rows = tokens
        self.bytes_per_layer = tokens * FP8_ROW
        device = f"cuda:{manager.kv_args.gpu_id}"
        pool, pool_type = _get_custom_mem_pool(device)
        if pool is None or pool_type != "NVLINK":
            raise ValueError("H28 mixed PD requires the configured NVLINK custom pool")
        self.buffer = StagingBuffer(
            self.bytes_per_layer * len(self.sources),
            device,
            manager.kv_args.gpu_id,
            custom_mem_pool=pool,
        )
        self.output = self.buffer.buffer.view(torch.float8_e4m3fn).view(
            len(self.sources), tokens, 1, FP8_ROW
        )
        self.indices = torch.empty((1, tokens), dtype=torch.int32, device=device)
        self.offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.poisoned = False
        self._logged_send = False
        if (
            manager.engine.batch_register(
                [self.buffer.get_ptr()], [self.buffer.get_size()]
            )
            != 0
        ):
            raise RuntimeError("H28 mixed PD scratch registration failed")
        logger.info(
            "H28 mixed PD registered worker scratch: GPU=%s bytes=%s entries=%s; MNNVL/NVLINK",
            manager.kv_args.gpu_id,
            self.buffer.get_size(),
            len(self.sources),
        )

    def send(
        self,
        session,
        source_pages,
        destination_ptrs,
        destination_pages,
        destination_strides,
        destination,
        executor,
        bootstrap_room,
    ):
        import torch
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360 import gather_dequant

        if self.poisoned:
            raise RuntimeError(
                "H28 mixed PD worker scratch is quarantined after an unsettled send"
            )
        pairs = validate_peer(
            self.sources,
            self.manager.kv_args.kv_item_lens,
            destination,
            destination_ptrs,
            destination_strides,
        )
        if len(source_pages) != len(destination_pages):
            raise ValueError("H28 mixed PD source/destination vector length mismatch")
        try:
            for begin in range(0, len(source_pages), self.max_pages):
                src_pages = source_pages[begin : begin + self.max_pages]
                dst_pages = destination_pages[begin : begin + self.max_pages]
                page_count = len(src_pages)
                plans = []
                for i, j in pairs:
                    _, blocks = plan_page_blocks(
                        src_pages,
                        dst_pages,
                        self.sources[i][3],
                        destination["page_capacities"][j],
                    )
                    plans.append((i, j, blocks))
                rows = page_count * PAGE_SIZE
                with torch.cuda.stream(self.stream):
                    pages = torch.as_tensor(
                        src_pages, dtype=torch.int32, device=self.output.device
                    )
                    slots = (pages[:, None] * PAGE_SIZE + self.offsets).reshape(1, rows)
                    self.indices[:, :rows].copy_(slots)
                    for i, _, _ in plans:
                        pool, layer_id, _, _ = self.sources[i]
                        packed, scale = pool.get_nvfp4_mla_buffers(layer_id)
                        gather_dequant(
                            packed, self.indices[:, :rows], scale, self.output[i, :rows]
                        )
                self.stream.synchronize()
                layer_blocks = []
                for i, j, blocks in plans:
                    base = self.buffer.get_ptr() + i * self.bytes_per_layer
                    layer_blocks.append(
                        [
                            (base + src, destination_ptrs[j] + dst, size)
                            for src, dst, size in blocks
                        ]
                    )
                # Preserve the existing configured number of NVLINK layer batches.
                count = min(
                    max(1, self.manager.nvlink_layer_batches), len(layer_blocks)
                )
                groups = [[] for _ in range(count)]
                for i, blocks in enumerate(layer_blocks):
                    groups[i * count // len(layer_blocks)].extend(blocks)
                futures = [
                    executor.submit(self.manager._transfer_data, session, group)
                    for group in groups
                ]
                status = self.manager._await_transfer_futures(futures)
                if status != 0:
                    self._quarantine(bootstrap_room)
                    return status
        except BaseException:
            self._quarantine(bootstrap_room)
            raise
        if not self._logged_send and len(source_pages):
            logger.info(
                "H28 mixed PD sent target/draft KV: pages=%s entries=%s; %s->576; state/aux unchanged",
                len(source_pages),
                len(pairs),
                self.sources[0][0].kv_cache_dim,
            )
            self._logged_send = True
        return 0

    def _quarantine(self, bootstrap_room):
        if not self.poisoned:
            self.poisoned = True
            _QUARANTINED_SENDERS.append(self)
        self.manager._poison_unsettled_send(bootstrap_room)

    def close(self):
        if self.poisoned:
            return
        self.stream.synchronize()
        self.manager.engine.batch_deregister([self.buffer.get_ptr()])
        self.output = None
        self.buffer = None
