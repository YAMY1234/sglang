"""GLM target KV writes for a skipped PP prefill forward."""

import torch
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


class GLMWarmupKV:
    def __init__(self, runner):
        pool = runner.token_to_kv_pool
        if (
            type(pool) is not DSATokenToKVPool
            or pool.dtype != torch.float8_e4m3fn
            or pool.index_page_size != pool.page_size
            or pool.use_fp4_indexer
            or torch.version.hip is not None
        ):
            raise ValueError(
                "Warmup fill requires plain FP8 MLA/DSA token-addressed KV on NVIDIA"
            )

        self.pool = pool
        self.page_size = pool.page_size
        self.layers = []
        key_bytes = self.page_size * pool.index_key_bytes_per_token
        for kv, index in zip(
            pool.kv_buffer, pool.index_k_with_scale_buffer, strict=True
        ):
            # Same physical layout as IndexKeyCache.move. The page holds all
            # token keys, then all token scales. Skip-topk layers own no index.
            planes = ()
            if index.shape[0]:
                planes = (
                    index[:, :key_bytes].view(index.shape[0], self.page_size, -1),
                    index[:, key_bytes:].view(index.shape[0], self.page_size, -1),
                )
            self.layers.append((kv.view(torch.uint8), planes))

    def zero(self, forward_batch):
        loc = forward_batch.out_cache_loc.long()
        pages = loc // self.page_size
        offsets = loc % self.page_size
        # Atrium installs its counter on this pool and sets its consumer before
        # each target forward. Issue the same per-layer waits on the same stream.
        counter = self.pool.layer_transfer_counter
        for layer, (kv, planes) in enumerate(self.layers):
            if counter is not None:
                counter.wait_until(layer)
            kv.index_fill_(0, loc, 0)
            for plane in planes:
                plane[pages, offsets] = 0
