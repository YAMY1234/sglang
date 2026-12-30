"""Check a captured K3.1 draft metadata key against the unglued replay view."""

import torch


def check_glue(draft, fb, key, check):
    glue = draft._metadata_glue
    bs, width = fb.batch_size, draft.captured_req_width
    runner = draft.model_runner
    page = runner.page_size
    table = runner.req_to_token_pool.req_to_token
    pages = table[-bs:, : 2 * page]
    req, lens, host = fb.req_pool_indices, fb.seq_lens, fb.seq_lens_cpu
    pos, loc = fb.positions, fb.out_cache_loc
    device = req.device

    # The same per-key MLA buffers and host fields as dv2_dmglue._snapshot.
    meta = [
        md for b, _ in glue._states[key]["meta"]
        if (md := getattr(b, "decode_cuda_graph_metadata", {}).get(bs)) is not None
    ]
    names = ("global_seq_lens_k", "seq_lens_k", "block_kv_indices", "seq_lens_q", "cu_seqlens_q")
    attrs = ("max_seq_len_k", "max_seq_len_q", "sum_seq_lens_q")
    buffers = [(m, n) for m in meta for n in names if isinstance(getattr(m, n, None), torch.Tensor)]
    if not buffers:
        raise RuntimeError(f"No draft metadata buffers for {key}")
    scalars = [(m, n) for m in meta for n in attrs if hasattr(m, n)]
    bindings = [(m, n, getattr(m, n)) for m, n in buffers + scalars]

    def outputs():
        ints = [getattr(m, n) for m, n in scalars]
        return [getattr(m, n) for m, n in buffers] + [
            torch.tensor([-1 if v is None else v for v in ints], dtype=torch.int64, device=device)
        ]

    def reset():
        for m, n, value in bindings:
            if getattr(m, n) is not value:
                setattr(m, n, value)
        glue.reinstall(key)

    counters = glue.replays, glue.eager, fb.seq_lens_sum
    try:
        with check.saved(req, lens, host, pos, loc, pages), check.saved(
            *(getattr(m, n) for m, n in buffers)
        ) as restore:
            for trial in range(3):
                req.copy_(torch.randperm(bs, device=device) + table.shape[0] - bs)
                ids = torch.randperm(2 * bs, device=device) + 1
                pages.copy_((ids[:, None] * page + torch.arange(page, device=device)).view(bs, -1))
                # Device lengths exclude the verify block. The CPU bound includes it.
                span = (2 * page - width) // 3
                host.random_(1, span + 1).add_(trial * span)
                lens.copy_(host)
                host.add_(width)
                fb.seq_lens_sum = int(host.sum())
                pos.view(bs, width).copy_(lens[:, None] + torch.arange(width, device=device))
                loc.copy_(runner.draft_kv_ring.locs(req.repeat_interleave(width), pos))
                glue.replay(key)
                actual = [t.clone() for t in outputs()]
                restore()
                reset()
                draft._init_replay_attn_metadata_from_view(
                    fb, raw_bs=bs, bs=bs, num_tokens=bs * width, glue_key=None, attention_variant=None
                )
                check.compare(actual, outputs())
                restore()
                reset()
    finally:
        glue.replays, glue.eager, fb.seq_lens_sum = counters
        reset()
