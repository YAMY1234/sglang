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
# SFA producer write (12-20, K1 SFA TMA diagnostic; p2c_sfa_atom): after the map, one kernel writes A's scale factors for the pair rows
# (joint rows below 256 x num_pairs, the only rows K1 reads) in the permuted order and the block-scale atom layout K1 loads by TMA.
# Row R takes x_sf[perm2exp_out[R] // topk] when R is inside its pair's limit (R < p_limit[R // 256]) and its token id is in range;
# every other pair row is zero. Rows past the pairs are not written (K1 never reads them). The design follows a producer that writes
# block scales straight into the permuted layout (TensorRT-LLM moe_kernels.cu expandInputRowsKernel) instead of a later gather.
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


def p2c_sfa_atom_rows(perm2exp, p_limit, num_pairs, topk, sf_rows, pair_rows=2 * TILE):
    """torch reference of the producer write's row choice (CPU or GPU): (rows, valid) over the pair rows [0, pair_rows x num_pairs).
    The predicate is the act wrapper's pre-gather's (_k31_pregather_sfa) restricted to the rows K1 reads."""
    P = int(num_pairs.reshape(-1)[0])
    n = P * pair_rows
    dev = perm2exp.device
    r = torch.arange(n, device=dev, dtype=torch.int64)
    u = torch.div(r, pair_rows, rounding_mode="floor")
    nlim = p_limit.numel()
    lim = p_limit.index_select(0, u.clamp(max=max(nlim - 1, 0))).long() if n else torch.zeros_like(r)
    tok = perm2exp[:n].long()
    row = torch.div(tok, topk, rounding_mode="floor")
    valid = (u < nlim) & (r < lim) & (tok >= 0) & (row < sf_rows)
    return torch.where(valid, row, torch.zeros_like(row)), valid


if triton is not None:

    # sf_rows (the call's token count) and n_limit vary per call: no integer specialization, so a token count the warm-up did not
    # see reuses the warm-up's compiled kernel instead of compiling a new one while serving
    @triton.jit(do_not_specialize=["sf_rows", "n_limit"])
    def _p2c_sfa_atom_kernel(sf_ptr, perm2exp_ptr, p_limit_ptr, num_pairs_ptr, out_ptr, sf_rows, topk, n_limit,
                             SK4: tl.constexpr, KB: tl.constexpr, NKB: tl.constexpr, EVEN_K: tl.constexpr, PAIR: tl.constexpr):
        # One program: one 128-row atom block mt of the permuted rows, all SK4 4-byte scale-factor groups (int32 words) in NKB chunks
        # of KB. Atom layout in words: row mt 128 + 32 r1 + r0, group ka -> mt 128 SK4 + 128 ka + 4 r0 + r1 (the bytes
        # jk + 4 r1 + 16 r0 + 512 ka + ...). The tile is indexed by the destination word slot j = 4 r0 + r1 (row j // 4 + 32 (j % 4)),
        # so each group's 128 words are one contiguous 512-byte run along j: full-sector vector stores, where indexing by row puts
        # every 4-byte word 16 bytes from its neighbour. The row gather moves to the loads (whole 32-byte runs of one row).
        mt = tl.program_id(0)
        P = tl.load(num_pairs_ptr)
        j = tl.arange(0, 128)
        # K1 reads the pair rows only: one answer for the whole block (P x PAIR is a multiple of 128), so blocks past the pairs load
        # and write nothing. Built as a block (zeros + the block's first row) so the mask is constant along j and the stores stay
        # 16-byte vectors; a scalar compare splatted into a block mask is int32 data in the Triton interpreter
        on = (tl.zeros([128], dtype=tl.int32) + mt * 128) < P * PAIR
        R = mt * 128 + j // 4 + 32 * (j % 4)
        u = R // PAIR
        lim = tl.load(p_limit_ptr + u, mask=on & (u < n_limit), other=0)
        tok = tl.load(perm2exp_ptr + R, mask=on, other=-1)
        row = tok // topk
        valid = on & (u < n_limit) & (R < lim) & (tok >= 0) & (row < sf_rows)
        src = sf_ptr + row.to(tl.int64)[:, None] * SK4
        dst = out_ptr + mt.to(tl.int64) * (128 * SK4) + j[:, None]
        for c in tl.static_range(NKB):
            ka = c * KB + tl.arange(0, KB)
            if EVEN_K:
                v = tl.load(src + ka[None, :], mask=valid[:, None], other=0)
                tl.store(dst + ka[None, :] * 128, v, mask=on[:, None])
            else:
                kmask = ka < SK4
                v = tl.load(src + ka[None, :], mask=valid[:, None] & kmask[None, :], other=0)
                tl.store(dst + ka[None, :] * 128, v, mask=on[:, None] & kmask[None, :])


def p2c_sfa_atom(sf, perm2exp, p_limit, num_pairs, topk, out, pair_rows=2 * TILE, kb=None):
    """One launch on the current stream (graph-safe: the pair count stays on device). sf: A's scale factors, (orig_m, scale_k) one byte
    each (the act wrapper's a_scale); perm2exp / p_limit / num_pairs: p2c_maps' joint outputs; out: (permuted_m x scale_k) bytes,
    permuted_m = perm2exp.numel(). Writes out's rows [0, pair_rows x num_pairs) in K1's SFA TMA layout; other rows untouched.
    kb: words a chunk (a power of 2); default the largest of 8, 4, 2 that divides scale_k / 4, else 8 with a masked last chunk."""
    sk = sf.shape[-1]
    pm = perm2exp.numel()
    assert sk % 4 == 0 and pm % 128 == 0 and out.numel() == pm * sk and out.element_size() == 1 and out.is_contiguous(), (
        "p2c_sfa_atom: scale_k % 4, permuted_m % 128, out = permuted_m x scale_k bytes", sk, pm, out.numel())
    assert perm2exp.dtype == torch.int32 and p_limit.dtype == torch.int32 and num_pairs.dtype == torch.int32, (
        perm2exp.dtype, p_limit.dtype, num_pairs.dtype)
    assert pair_rows % 128 == 0, ("p2c_sfa_atom: pair_rows % 128", pair_rows)
    sk4 = sk // 4
    if kb is None:
        kb = next((k for k in (8, 4, 2) if sk4 % k == 0), 8)
    assert kb > 0 and kb & (kb - 1) == 0, ("p2c_sfa_atom: kb a power of 2", kb)
    sf32 = sf.contiguous().view(torch.uint8).reshape(-1, sk).view(torch.int32)
    out32 = out.view(torch.uint8).view(torch.int32)
    _p2c_sfa_atom_kernel[(pm // 128,)](sf32, perm2exp, p_limit, num_pairs, out32, sf32.shape[0], topk, p_limit.numel(),
                                       SK4=sk4, KB=kb, NKB=triton.cdiv(sk4, kb), EVEN_K=sk4 % kb == 0, PAIR=pair_rows)
    return out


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
