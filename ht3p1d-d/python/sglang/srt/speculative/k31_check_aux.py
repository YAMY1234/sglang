"""Check one LEAN graph pair while its shared projection outputs are still live."""

import torch

from sglang.srt.speculative import dv2_auxearly as aux


def check_aux(w, hidden, e, outs_d, check):
    bs, block = e.shape2d
    req = torch.arange(bs, device=hidden.device)
    steps = torch.arange(block, device=hidden.device)
    limit = w._k31ht_ctxkv.rot.cos_sin_cache.shape[0] - block
    corr = w.corrector_context
    pool = w._k31ht_ctxkv.pool
    caches = [
        pool.kv_buffer[layer.self_attn.attn_mqa.layer_id - pool.start_layer].view(torch.uint8)
        for layer in w.draft_model.layers
    ]
    sink = e.loc.new_zeros(1)
    with check.saved(hidden, e.loc, e.pos, e.commit, e.corr, *outs_d):
        for _ in range(3):
            pos = torch.randint(1, limit + 1, (bs, 1), device=hidden.device) + steps
            e.pos.copy_(pos.flatten())
            e.loc.copy_(w.draft_kv_ring.locs(req[:, None], pos).flatten())
            e.commit.random_(1, block + 1)
            # CorrectorContext.verify_locs without triggering the DCTX serving log.
            window = corr.ring.locs(req[:, None], pos)
            end = e.commit[:, None]
            keep = (steps < end) & (steps >= end - corr.ring.span)
            e.corr.copy_(torch.where(keep, window, 0).flatten())
            # Duplicate writes to the discarded sink need identical values.
            hidden.normal_().masked_fill_(e.corr[:, None] == 0, 0)

            # Both configurations replicate draft KV. Include masked rows and
            # the sink, taking each corrector row once even for a short window.
            loc = torch.cat((sink, e.loc))
            writes = [(kv, loc) for kv in caches]
            writes.append((corr.kv, torch.cat((sink, window[:, :corr.ring.span].flatten()))))

            def snapshot():
                return [buf.index_select(0, rows) for buf, rows in writes]

            saved = snapshot()

            def restore():
                for (buf, rows), data in zip(writes, saved):
                    buf.index_copy_(0, rows, data)

            try:
                with check.saved(hidden):
                    e.gd.replay()
                    e.gbd.replay()
                    actual = [t.clone() for t in outs_d] + snapshot()
                restore()
                eager = aux._phase_a(w, hidden)
                aux._phase_b(w, e, eager)
                check.compare(actual, [*eager, *snapshot()])
            finally:
                restore()
