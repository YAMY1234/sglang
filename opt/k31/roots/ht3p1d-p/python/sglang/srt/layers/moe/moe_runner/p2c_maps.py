# prefill-moe PMOE112.1 P2C build step 1 (11-30 PST, Claude Code; VR200 internal; RIG ONLY until handed). DESIGN_P2C.md s1 (a) + s3a.
# Mixed tile map for the A4W4 prefill MoE body: same-expert 2-CTA pair tiles (region P, 256 rows a pair) + 128-row singles (region S).
#
# Input: the STOCK FlashInfer moe_sort outputs at tile 128 (expert-contiguous segments, each expert's rows padded to whole 128-row tiles):
#   tile_expert[i], tile_limit[i] (absolute permuted-row limit used by the kernels as 'row < limit'), perm2exp[q], count[0] (active tiles).
# For each expert segment with t_e tiles (local index j = 0..t_e-1): tiles 2k, 2k+1 form pair k; an odd t_e leaves its LAST tile as a
# single (the expert's tail, possibly partial); an even t_e puts its tail in the second half of its last pair. Region P = pairs in expert
# order at joint 128-tiles [0, 2P); region S = singles at joint 128-tiles [2P, 2P + S). 2P + S = count: no workspace growth.
# A joint tile keeps its source tile's 128 rows in order (tile-granular permutation), so per-row data never changes, only positions.
# Outputs (all device tensors, graph-safe; nothing written at or past an output's own count):
#   j_expert / j_limit [max_tiles]: the joint 128-row map (GEMM2 and K2 read it; K2 starts at s_start = 2P)
#   p_expert / p_limit [max_tiles // 2 + 1]: the 256-row pair map for K1 (2-CTA tactic at tile 256); p_limit = the pair's second tile's limit
#   perm2exp_out [max_tiles * 128]: perm2exp moved tile-wise to the joint layout
#   num_pairs[0] = P, s_start[0] = 2P (K2's first joint tile), count stays the stock count (joint tiles = stock tiles)
# G2V (PMOE114.1, K31PF_A4W4_P2C_G2V): with out['visit'] set, the kernel also writes visit[i] = newt[i] for every source tile i < count:
# the joint tile that holds stock tile i, so a GEMM2 that walks linear tiles 0..count-1 through visit[] visits them in stock (expert)
# order. visit lives right after the call's tile limits in one buffer ([limits (num_tiles) | visit (num_tiles)], 'jl2').
# Limits are remapped relative to their tile start: new_limit = new_tile * 128 + (limit - old_tile * 128); that is exact under either
# limit convention (segment end or per-tile end), because it preserves the valid-row count of every tile.
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only checks (desktop) use the torch reference
    triton = None

TILE = 128


def p2c_maps_reference(tile_expert, tile_limit, perm2exp, count, tile=TILE):
    """Vectorized torch reference of the same map (CPU or GPU). Returns a dict of new tensors (only active prefixes are meaningful)."""
    n = int(count)
    dev = tile_expert.device
    idx = torch.arange(n, device=dev)
    e = tile_expert[:n].long()
    lim = tile_limit[:n].long()
    is_first = torch.ones(n, dtype=torch.bool, device=dev)
    is_last = torch.ones(n, dtype=torch.bool, device=dev)
    if n > 1:
        is_first[1:] = e[1:] != e[:-1]
        is_last[:-1] = e[:-1] != e[1:]
    first = torch.cummax(torch.where(is_first, idx, torch.zeros_like(idx)), 0).values
    j = idx - first
    pf = (j % 2 == 0) & ~is_last
    sf = (j % 2 == 0) & is_last
    ps = j % 2 == 1
    pinc = torch.cumsum(pf.long(), 0)
    sinc = torch.cumsum(sf.long(), 0)
    P = int(pf.sum())
    u = pinc - 1
    s = sinc - 1
    newt = torch.where(pf, 2 * u, torch.where(ps, 2 * u + 1, 2 * P + s))
    out = {"num_pairs": P, "s_start": 2 * P, "count": n, "newt": newt}
    j_expert = torch.full((n,), -1, dtype=torch.long, device=dev)
    j_limit = torch.full((n,), -1, dtype=torch.long, device=dev)
    j_expert[newt] = e
    j_limit[newt] = newt * tile + (lim - idx * tile)
    p_expert = e[ps]
    p_limit = (newt * tile + (lim - idx * tile))[ps]
    rows = perm2exp[: n * tile].view(n, tile)
    p2e = torch.empty_like(rows)
    p2e[newt] = rows
    out.update(j_expert=j_expert, j_limit=j_limit, p_expert=p_expert, p_limit=p_limit, perm2exp=p2e.reshape(-1))
    return out


if triton is not None:

    @triton.jit
    def _cmax(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _p2c_maps_kernel(tile_expert_ptr, tile_limit_ptr, perm2exp_ptr, count_ptr,
                         j_expert_ptr, j_limit_ptr, p_expert_ptr, p_limit_ptr, perm2exp_out_ptr, num_pairs_ptr, s_start_ptr,
                         visit_ptr, TILE_C: tl.constexpr, BT: tl.constexpr, TPP: tl.constexpr, PLANT: tl.constexpr = 0,
                         VISIT: tl.constexpr = 0):
        # One program handles TPP source tiles; every program recomputes the (small) tile scan over all BT >= max_tiles tiles.
        pid = tl.program_id(0)
        count = tl.load(count_ptr)
        idx = tl.arange(0, BT)
        valid = idx < count
        e = tl.load(tile_expert_ptr + idx, mask=valid, other=-1)
        e_prev = tl.load(tile_expert_ptr + idx - 1, mask=valid & (idx > 0), other=-2)
        e_next = tl.load(tile_expert_ptr + idx + 1, mask=valid & (idx + 1 < count), other=-3)
        lim = tl.load(tile_limit_ptr + idx, mask=valid, other=0)
        is_first = valid & (e != e_prev)
        is_last = valid & (e != e_next)
        first = tl.associative_scan(tl.where(is_first, idx, 0), 0, _cmax)
        j = idx - first
        pf = valid & ((j % 2) == 0) & (~is_last)
        sf = valid & ((j % 2) == 0) & is_last
        ps = valid & ((j % 2) == 1)
        pf_i = pf.to(tl.int32)
        sf_i = sf.to(tl.int32)
        pinc = tl.cumsum(pf_i, 0)
        sinc = tl.cumsum(sf_i, 0)
        P = tl.sum(pf_i, 0)
        u = pinc - 1
        newt = tl.where(pf, 2 * u, tl.where(ps, 2 * u + 1, 2 * P + sinc - 1))
        if PLANT == 1:   # unit plant only (compiled out at 0): swap the two halves of every pair
            newt = tl.where(pf, 2 * u + 1, tl.where(ps, 2 * u, newt))
        if PLANT == 2:   # unit plant only: singles start one pair late (the #4526-style rounded count without its init)
            newt = tl.where(sf, newt + 2, newt)
        newl = newt * TILE_C + (lim - idx * TILE_C)
        # this program's TPP source tiles: masked scatter of the tile maps, then a row copy a tile (scalar extraction by masked sum;
        # Triton has no dynamic register indexing)
        mine = valid & ((idx // TPP) == pid)
        tl.store(j_expert_ptr + newt, e, mask=mine)
        tl.store(j_limit_ptr + newt, newl, mask=mine)
        tl.store(p_expert_ptr + u, e, mask=mine & ps)
        tl.store(p_limit_ptr + u, newl, mask=mine & ps)
        if VISIT:  # G2V: stock tile idx -> its joint tile
            vis = newt
            if PLANT == 3:  # unit plant only: visit[1] = visit[0] (joint tile visit[0] twice, the old visit[1] never)
                vis = tl.where(idx == 1, tl.sum(tl.where(idx == 0, newt, 0), 0), newt)
            tl.store(visit_ptr + idx, vis, mask=mine)
        r = tl.arange(0, TILE_C)
        for k in tl.static_range(TPP):
            t = pid * TPP + k
            tn = tl.sum(tl.where(idx == t, newt, 0), 0)
            ok = (r < TILE_C) & (t < count)
            v = tl.load(perm2exp_ptr + t * TILE_C + r, mask=ok)
            tl.store(perm2exp_out_ptr + tn * TILE_C + r, v, mask=ok)
        if pid == 0:
            tl.store(num_pairs_ptr, P)
            tl.store(s_start_ptr, 2 * P)


def p2c_maps_alloc(max_tiles, device, tile=TILE, visit=False):
    """Preallocated outputs (CUDA-graph safe: fixed addresses). visit=True (G2V): j_limit is the head of one 2 x max_tiles buffer
    'jl2'; a call with num_tiles tiles uses jl2[:num_tiles] as limits and jl2[num_tiles:2 num_tiles] as its visit map."""
    i32 = dict(dtype=torch.int32, device=device)
    jl2 = torch.empty((2 * max_tiles if visit else max_tiles,), **i32)
    return {
        "j_expert": torch.empty((max_tiles,), **i32), "j_limit": jl2[:max_tiles], **({"jl2": jl2} if visit else {}),
        "p_expert": torch.empty((max_tiles // 2 + 1,), **i32), "p_limit": torch.empty((max_tiles // 2 + 1,), **i32),
        "perm2exp": torch.empty((max_tiles * tile,), **i32),
        "num_pairs": torch.empty((1,), **i32), "s_start": torch.empty((1,), **i32),
    }


def p2c_maps(tile_expert, tile_limit, perm2exp, count, out, tpp=16, tile=TILE, plant=0):
    """One launch. tile_expert / tile_limit / perm2exp / count are moe_sort's tile-128 outputs (int32, device)."""
    max_tiles = int(out["j_expert"].numel())
    assert tile_expert.numel() >= max_tiles and perm2exp.numel() >= max_tiles * tile, ("stock buffers smaller than the P2C workspace",
                                                                                      tile_expert.numel(), perm2exp.numel(), max_tiles)
    bt = triton.next_power_of_2(max(max_tiles, 2))
    grid = (triton.cdiv(max_tiles, tpp),)
    _p2c_maps_kernel[grid](tile_expert, tile_limit, perm2exp, count,
                           out["j_expert"], out["j_limit"], out["p_expert"], out["p_limit"], out["perm2exp"],
                           out["num_pairs"], out["s_start"], out["visit"] if out.get("visit") is not None else out["j_limit"],
                           TILE_C=tile, BT=bt, TPP=tpp, PLANT=plant, VISIT=1 if out.get("visit") is not None else 0)
    return out
