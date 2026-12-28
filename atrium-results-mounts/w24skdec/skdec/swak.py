"""SWAK: warp-specialized sliding-window verify attention (Gluon, sm_100/103).
Per (request, KV head) item: 64 query rows (8 tokens x 8 heads) x head_dim 64 against the window's whole pages.
One CTA = 1 load warp (Q + TMA K/V page ring) + 1 MMA warp (tcgen05) + 4 softmax warps; TMEM S 128 + O 64 + P 32 cols
fits 256, so 2 CTAs share an SM. QK of page i+1 is issued as soon as softmax has pulled S(i) into registers.
Persistent over items; optional NS-way window split (partials + combine) for small B."""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, fence_async_shared, tma, mbarrier, tcgen05_mma, tcgen05_commit,
    tensor_memory_descriptor_type)


@gluon.constexpr_function
def _tmem_reg_layout(shape, layout, num_warps):
    return tensor_memory_descriptor_type(gl.float32, shape, layout, shape).get_reg_layout(num_warps=num_warps)


@gluon.jit
def _bounds(u, SL, WIN: gl.constexpr, QL: gl.constexpr, HKV: gl.constexpr, PAGE: gl.constexpr, NS: gl.constexpr,
            PPS: gl.constexpr):
    s = u % NS
    bh = u // NS
    h = bh % HKV
    b = bh // HKV
    L = gl.load(SL + b)
    lo = gl.maximum(L - QL - WIN, 0)
    p0 = lo // PAGE + s * PPS
    p1 = gl.minimum(p0 + PPS, (L - 1) // PAGE + 1)
    return b, h, s, L, p0, p1


@gluon.jit
def _swak_load(Q, kd, vd, BT, SL, bt_stride, n_units, q_smem, k_smem, v_smem, q_ready, q_empty, k_ready, v_ready,
               kv_empty, WIN: gl.constexpr, QL: gl.constexpr, G: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
               PAGE: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr, NST: gl.constexpr):
    R: gl.constexpr = QL * G
    ql: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [1, 1], [1, 0])
    rows = gl.arange(0, R, layout=gl.SliceLayout(1, ql))
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, ql))
    tok = rows // G
    g = rows % G
    pidx = gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))
    kv_cnt = 0
    it = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        qb = it % 2
        mbarrier.wait(q_empty.index(qb), ((it // 2) & 1) ^ 1)
        q = gl.load(Q + ((b * QL + tok)[:, None] * (HKV * G) + h * G + g[:, None]) * D + cols[None, :])
        q_smem.index(qb).store(q)
        fence_async_shared()
        mbarrier.arrive(q_ready.index(qb), count=1)
        bt_row = BT + b.to(gl.int64) * bt_stride
        n = p1 - p0
        pg_all = gl.load(bt_row + p0 + pidx, mask=pidx < n, other=0)   # one load for the unit's page ids
        for j in range(0, n):
            slot = kv_cnt % NST
            ph = (kv_cnt // NST) & 1
            page = gl.sum(gl.where(pidx == j, pg_all, 0), 0)
            mbarrier.wait(kv_empty.index(slot), ph ^ 1)
            mbarrier.expect(k_ready.index(slot), kd.nbytes_per_cta)
            tma.async_load(kd, [page * PAGE, h * D], k_ready.index(slot), k_smem.index(slot))
            mbarrier.expect(v_ready.index(slot), vd.nbytes_per_cta)
            tma.async_load(vd, [page * PAGE, h * D], v_ready.index(slot), v_smem.index(slot))
            kv_cnt += 1
        it += 1


@gluon.jit
def _swak_cvt(SL, n_units, v_smem, v16_smem, v_ready, v16_ready, v16_empty, WIN: gl.constexpr, QL: gl.constexpr,
              HKV: gl.constexpr, PAGE: gl.constexpr, D: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr,
              NST: gl.constexpr, NV16: gl.constexpr):
    # V page fp8 -> fp16 copy in smem, so P can stay fp16 (kind::f16 PV MMA)
    cl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [2, 1], [1, 0])
    c = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        for j in range(0, p1 - p0):
            slot = c % NST
            s16 = c % NV16
            mbarrier.wait(v_ready.index(slot), (c // NST) & 1)
            mbarrier.wait(v16_empty.index(s16), ((c // NV16) & 1) ^ 1)
            v = v_smem.index(slot).load(cl)
            v16_smem.index(s16).store(v.to(gl.float16))
            fence_async_shared()
            mbarrier.arrive(v16_ready.index(s16), count=1)
            c += 1


@gluon.jit
def _pv(p_tmem, pl_tmem, v, o_tmem, use_acc, pv_done, kv_empty, HL: gl.constexpr, CV: gl.constexpr, v16_empty):
    if CV:
        tcgen05_mma(p_tmem, v, o_tmem, use_acc=use_acc, mbarriers=[pv_done, kv_empty, v16_empty])
    elif HL:   # P = hi + lo, both fp8: two MMAs into one accumulator, one commit covers both
        tcgen05_mma(p_tmem, v, o_tmem, use_acc=use_acc)
        tcgen05_mma(pl_tmem, v, o_tmem, use_acc=True, mbarriers=[pv_done, kv_empty])
    else:
        tcgen05_mma(p_tmem, v, o_tmem, use_acc=use_acc, mbarriers=[pv_done, kv_empty])


@gluon.jit
def _swak_mma(SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, pl_tmem, o_tmem, q_ready, q_empty, k_ready,
              v_ready, kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty,
              WIN: gl.constexpr, QL: gl.constexpr, HKV: gl.constexpr, PAGE: gl.constexpr, NS: gl.constexpr,
              PPS: gl.constexpr, NST: gl.constexpr, HL: gl.constexpr, CV: gl.constexpr, NV16: gl.constexpr):
    kv_cnt = 0
    it = 0
    t = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        n = p1 - p0
        qb = it % 2
        mbarrier.wait(q_ready.index(qb), (it // 2) & 1)
        for j in range(0, n):
            c = kv_cnt + j
            slot = c % NST
            mbarrier.wait(k_ready.index(slot), (c // NST) & 1)
            mbarrier.wait(s_free, ((t + j) & 1) ^ 1)
            tcgen05_mma(q_smem.index(qb), k_smem.index(slot).permute((1, 0)), s_tmem, use_acc=False,
                        mbarriers=[s_ready])
            if j > 0:
                cp = c - 1
                pslot = cp % NST
                mbarrier.wait(p_ready, (t + j - 1) & 1)
                if CV:
                    mbarrier.wait(v16_ready.index(cp % NV16), (cp // NV16) & 1)
                    _pv(p_tmem, pl_tmem, v16_smem.index(cp % NV16), o_tmem, j > 1, pv_done, kv_empty.index(pslot),
                        HL, CV, v16_empty.index(cp % NV16))
                else:
                    mbarrier.wait(v_ready.index(pslot), (cp // NST) & 1)
                    _pv(p_tmem, pl_tmem, v_smem.index(pslot), o_tmem, j > 1, pv_done, kv_empty.index(pslot), HL, CV,
                        pv_done)
        tcgen05_commit(q_empty.index(qb))
        cp = kv_cnt + n - 1
        pslot = cp % NST
        mbarrier.wait(p_ready, (t + n - 1) & 1)
        if CV:
            mbarrier.wait(v16_ready.index(cp % NV16), (cp // NV16) & 1)
            _pv(p_tmem, pl_tmem, v16_smem.index(cp % NV16), o_tmem, n > 1, pv_done, kv_empty.index(pslot), HL, CV,
                v16_empty.index(cp % NV16))
        else:
            mbarrier.wait(v_ready.index(pslot), (cp // NST) & 1)
            _pv(p_tmem, pl_tmem, v_smem.index(pslot), o_tmem, n > 1, pv_done, kv_empty.index(pslot), HL, CV, pv_done)
        kv_cnt += n
        t += n
        it += 1


@gluon.jit
def _swak_softmax(SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, pl_tmem, o_tmem, s_ready, s_free, p_ready,
                  pv_done, WIN: gl.constexpr, QL: gl.constexpr, G: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
                  PAGE: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr, PSHIFT: gl.constexpr,
                  s_layout: gl.constexpr, o_layout: gl.constexpr, HL: gl.constexpr, TH: gl.constexpr,
                  CV: gl.constexpr, TR: gl.constexpr):
    R: gl.constexpr = QL * G
    rows = gl.arange(0, R, layout=gl.SliceLayout(1, s_layout))
    kcol = gl.arange(0, PAGE, layout=gl.SliceLayout(0, s_layout))
    tok = rows // G
    orows = gl.arange(0, R, layout=gl.SliceLayout(1, o_layout))
    ocol = gl.arange(0, D, layout=gl.SliceLayout(0, o_layout))
    otok = orows // G
    og = orows % G
    t = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        n = p1 - p0
        pos = L - QL + tok
        full_lo = L - 1 - WIN
        full_hi = L - QL
        m_i = gl.full([R], float('-inf'), gl.float32, gl.SliceLayout(1, s_layout))
        l_i = gl.zeros([R], gl.float32, gl.SliceLayout(1, s_layout))
        for j in range(0, n):
            mbarrier.wait(s_ready, t & 1)
            t0 = (p0 + j) * PAGE
            if TR:   # TMEM load with the row-max reduction (sm_103); edge pages redo it after the mask
                sc, mx = s_tmem.load_max(s_layout)
                mbarrier.arrive(s_free, count=1)
                mx = gl.convert_layout(mx, gl.SliceLayout(1, s_layout))
                if (t0 < full_lo) | (t0 + PAGE - 1 > full_hi):
                    kt = t0 + kcol
                    ok = (kt[None, :] >= pos[:, None] - WIN) & (kt[None, :] <= pos[:, None])
                    sc = gl.where(ok, sc, float('-inf'))
                    mx = gl.max(sc, 1)
            else:
                sc = s_tmem.load(s_layout)
                mbarrier.arrive(s_free, count=1)
                if (t0 < full_lo) | (t0 + PAGE - 1 > full_hi):
                    kt = t0 + kcol
                    ok = (kt[None, :] >= pos[:, None] - WIN) & (kt[None, :] <= pos[:, None])
                    sc = gl.where(ok, sc, float('-inf'))
                mx = gl.max(sc, 1)
            m_cand = gl.maximum(m_i, mx * qk_scale)
            if TH > 0:   # lazy rescale: keep the stale max unless a row grows by more than 2^TH
                upd = m_cand > m_i + TH
                m_new = gl.where(upd, m_cand, m_i)
                any_upd = gl.max(upd.to(gl.int32), 0)
            else:
                m_new = m_cand
                any_upd = 1
            m_safe = gl.where(m_new == float('-inf'), 0.0, m_new)
            p = gl.exp2(sc * qk_scale - (m_safe - PSHIFT)[:, None])
            alpha = gl.exp2(m_i - m_safe)
            l_i = l_i * alpha + gl.sum(p, 1)
            if j > 0:
                mbarrier.wait(pv_done, (t - 1) & 1)
                if TH > 0:
                    if any_upd > 0:
                        o = o_tmem.load(o_layout)
                        o = o * gl.convert_layout(alpha, gl.SliceLayout(1, o_layout))[:, None]
                        o_tmem.store(o)
                else:
                    o = o_tmem.load(o_layout)
                    o = o * gl.convert_layout(alpha, gl.SliceLayout(1, o_layout))[:, None]
                    o_tmem.store(o)
            if CV:
                p_tmem.store(p.to(gl.float16))
            elif HL:
                ph8 = p.to(gl.float8e4nv)
                p_tmem.store(ph8)
                pl_tmem.store((p - ph8.to(gl.float32)).to(gl.float8e4nv))
            else:
                p_tmem.store(p.to(gl.float8e4nv))
            mbarrier.arrive(p_ready, count=1)
            m_i = m_new
            t += 1
        mbarrier.wait(pv_done, (t - 1) & 1)
        o = o_tmem.load(o_layout)
        if NS == 1:
            l_o = gl.convert_layout(l_i, gl.SliceLayout(1, o_layout))
            o = o * (o_scale / gl.where(l_o == 0.0, 1.0, l_o))[:, None]   # fully masked rows -> 0, not NaN
            gl.store(O + ((b * QL + otok)[:, None] * (HKV * G) + h * G + og[:, None]) * D + ocol[None, :],
                     o.to(gl.bfloat16))
        else:
            w = (b * HKV + h) * NS + s
            # partials in the _swa_combine format: m in log2 units, l and O unnormalized (both carry 2^PSHIFT)
            gl.store(Mws + w * R + rows, m_i)
            gl.store(Lws + w * R + rows, l_i)
            gl.store(Ows + (w * R + orows)[:, None] * D + ocol[None, :], o)


@gluon.jit
def _pv2(p_tmem, v_src, v_bar, o_tmem, use_acc, cp0, has2, pv_done, kv_empty, v16_empty, PAGE: gl.constexpr,
         NST: gl.constexpr, CV: gl.constexpr, NV16: gl.constexpr):
    cp1 = cp0 + 1
    if CV:
        mbarrier.wait(v_bar.index(cp0 % NV16), (cp0 // NV16) & 1)
        tcgen05_mma(p_tmem.slice(0, PAGE), v_src.index(cp0 % NV16), o_tmem, use_acc=use_acc)
        mbarrier.wait(v_bar.index(cp1 % NV16), (cp1 // NV16) & 1, pred=has2)
        tcgen05_mma(p_tmem.slice(PAGE, PAGE), v_src.index(cp1 % NV16), o_tmem, use_acc=True, pred=has2)
        tcgen05_commit(v16_empty.index(cp0 % NV16))
        tcgen05_commit(v16_empty.index(cp1 % NV16), pred=has2)
    else:
        mbarrier.wait(v_bar.index(cp0 % NST), (cp0 // NST) & 1)
        tcgen05_mma(p_tmem.slice(0, PAGE), v_src.index(cp0 % NST), o_tmem, use_acc=use_acc)
        mbarrier.wait(v_bar.index(cp1 % NST), (cp1 // NST) & 1, pred=has2)
        tcgen05_mma(p_tmem.slice(PAGE, PAGE), v_src.index(cp1 % NST), o_tmem, use_acc=True, pred=has2)
    tcgen05_commit(kv_empty.index(cp0 % NST))
    tcgen05_commit(kv_empty.index(cp1 % NST), pred=has2)
    tcgen05_commit(pv_done)


@gluon.jit
def _swak_mma2(SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, o_tmem, q_ready, q_empty, k_ready, v_ready,
               kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty, WIN: gl.constexpr,
               QL: gl.constexpr, HKV: gl.constexpr, PAGE: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr,
               NST: gl.constexpr, CV: gl.constexpr, NV16: gl.constexpr):
    # two pages per softmax step: S = [Q K0^T | Q K1^T], O += P0 V0 + P1 V1
    kv_cnt = 0
    it = 0
    t = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        n = p1 - p0
        npair = (n + 1) // 2
        qb = it % 2
        mbarrier.wait(q_ready.index(qb), (it // 2) & 1)
        for jp in range(0, npair):
            c0 = kv_cnt + 2 * jp
            c1 = c0 + 1
            has2 = 2 * jp + 1 < n
            mbarrier.wait(k_ready.index(c0 % NST), (c0 // NST) & 1)
            mbarrier.wait(s_free, ((t + jp) & 1) ^ 1)
            tcgen05_mma(q_smem.index(qb), k_smem.index(c0 % NST).permute((1, 0)), s_tmem.slice(0, PAGE), use_acc=False)
            mbarrier.wait(k_ready.index(c1 % NST), (c1 // NST) & 1, pred=has2)
            tcgen05_mma(q_smem.index(qb), k_smem.index(c1 % NST).permute((1, 0)), s_tmem.slice(PAGE, PAGE),
                        use_acc=False, pred=has2)
            tcgen05_commit(s_ready)
            if jp > 0:
                mbarrier.wait(p_ready, (t + jp - 1) & 1)
                if CV:
                    _pv2(p_tmem, v16_smem, v16_ready, o_tmem, jp > 1, c0 - 2, True, pv_done, kv_empty, v16_empty, PAGE,
                         NST, CV, NV16)
                else:
                    _pv2(p_tmem, v_smem, v_ready, o_tmem, jp > 1, c0 - 2, True, pv_done, kv_empty, v16_empty, PAGE,
                         NST, CV, NV16)
        tcgen05_commit(q_empty.index(qb))
        cl0 = kv_cnt + 2 * (npair - 1)
        mbarrier.wait(p_ready, (t + npair - 1) & 1)
        if CV:
            _pv2(p_tmem, v16_smem, v16_ready, o_tmem, npair > 1, cl0, cl0 + 1 < kv_cnt + n, pv_done, kv_empty,
                 v16_empty, PAGE, NST, CV, NV16)
        else:
            _pv2(p_tmem, v_smem, v_ready, o_tmem, npair > 1, cl0, cl0 + 1 < kv_cnt + n, pv_done, kv_empty, v16_empty,
                 PAGE, NST, CV, NV16)
        kv_cnt += n
        t += npair
        it += 1


@gluon.jit
def _swak_softmax2(SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, o_tmem, s_ready, s_free, p_ready, pv_done,
                   WIN: gl.constexpr, QL: gl.constexpr, G: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
                   PAGE: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr, PSHIFT: gl.constexpr,
                   s_layout: gl.constexpr, o_layout: gl.constexpr, TH: gl.constexpr, CV: gl.constexpr):
    R: gl.constexpr = QL * G
    BN: gl.constexpr = 2 * PAGE
    rows = gl.arange(0, R, layout=gl.SliceLayout(1, s_layout))
    kcol = gl.arange(0, BN, layout=gl.SliceLayout(0, s_layout))
    tok = rows // G
    orows = gl.arange(0, R, layout=gl.SliceLayout(1, o_layout))
    ocol = gl.arange(0, D, layout=gl.SliceLayout(0, o_layout))
    otok = orows // G
    og = orows % G
    t = 0
    for u in range(gl.program_id(0), n_units, gl.num_programs(0)):
        b, h, s, L, p0, p1 = _bounds(u, SL, WIN, QL, HKV, PAGE, NS, PPS)
        n = p1 - p0
        npair = (n + 1) // 2
        tend = p1 * PAGE
        pos = L - QL + tok
        full_lo = L - 1 - WIN
        full_hi = L - QL
        m_i = gl.full([R], float('-inf'), gl.float32, gl.SliceLayout(1, s_layout))
        l_i = gl.zeros([R], gl.float32, gl.SliceLayout(1, s_layout))
        for jp in range(0, npair):
            mbarrier.wait(s_ready, t & 1)
            sc = s_tmem.load(s_layout)
            mbarrier.arrive(s_free, count=1)
            t0 = (p0 + 2 * jp) * PAGE
            if (t0 < full_lo) | (t0 + BN - 1 > full_hi) | (t0 + BN > tend):
                kt = t0 + kcol
                ok = (kt[None, :] >= pos[:, None] - WIN) & (kt[None, :] <= pos[:, None]) & (kt[None, :] < tend)
                sc = gl.where(ok, sc, float('-inf'))
            m_cand = gl.maximum(m_i, gl.max(sc, 1) * qk_scale)
            if TH > 0:
                upd = m_cand > m_i + TH
                m_new = gl.where(upd, m_cand, m_i)
                any_upd = gl.max(upd.to(gl.int32), 0)
            else:
                m_new = m_cand
                any_upd = 1
            m_safe = gl.where(m_new == float('-inf'), 0.0, m_new)
            p = gl.exp2(sc * qk_scale - (m_safe - PSHIFT)[:, None])
            alpha = gl.exp2(m_i - m_safe)
            l_i = l_i * alpha + gl.sum(p, 1)
            if jp > 0:
                mbarrier.wait(pv_done, (t - 1) & 1)
                if TH > 0:
                    if any_upd > 0:
                        o = o_tmem.load(o_layout)
                        o = o * gl.convert_layout(alpha, gl.SliceLayout(1, o_layout))[:, None]
                        o_tmem.store(o)
                else:
                    o = o_tmem.load(o_layout)
                    o = o * gl.convert_layout(alpha, gl.SliceLayout(1, o_layout))[:, None]
                    o_tmem.store(o)
            if CV:
                p_tmem.store(p.to(gl.float16))
            else:
                p_tmem.store(p.to(gl.float8e4nv))
            mbarrier.arrive(p_ready, count=1)
            m_i = m_new
            t += 1
        mbarrier.wait(pv_done, (t - 1) & 1)
        o = o_tmem.load(o_layout)
        if NS == 1:
            l_o = gl.convert_layout(l_i, gl.SliceLayout(1, o_layout))
            o = o * (o_scale / gl.where(l_o == 0.0, 1.0, l_o))[:, None]   # fully masked rows -> 0, not NaN
            gl.store(O + ((b * QL + otok)[:, None] * (HKV * G) + h * G + og[:, None]) * D + ocol[None, :],
                     o.to(gl.bfloat16))
        else:
            w = (b * HKV + h) * NS + s
            gl.store(Mws + w * R + rows, m_i)
            gl.store(Lws + w * R + rows, l_i)
            gl.store(Ows + (w * R + orows)[:, None] * D + ocol[None, :], o)


@gluon.jit
def swak_kernel(Q, kd, vd, BT, SL, O, Mws, Lws, Ows, bt_stride, n_units, qk_scale, o_scale,
                WIN: gl.constexpr, QL: gl.constexpr, G: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
                PAGE: gl.constexpr, NS: gl.constexpr, PPS: gl.constexpr, NST: gl.constexpr, PSHIFT: gl.constexpr,
                LOAD_REGS: gl.constexpr, MMA_REGS: gl.constexpr, HL: gl.constexpr, TH: gl.constexpr,
                CV: gl.constexpr, NV16: gl.constexpr, CVT_REGS: gl.constexpr, PP: gl.constexpr, TR: gl.constexpr):
    R: gl.constexpr = QL * G
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([R, D], gl.float8e4nv)
    q_smem = gl.allocate_shared_memory(gl.float8e4nv, [2, R, D], q_layout)
    k_smem = gl.allocate_shared_memory(kd.dtype, [NST, PAGE, D], kd.layout)
    v_smem = gl.allocate_shared_memory(vd.dtype, [NST, PAGE, D], vd.layout)
    s_tl: gl.constexpr = TensorMemoryLayout((R, PP * PAGE), col_stride=1)
    o_tl: gl.constexpr = TensorMemoryLayout((R, D), col_stride=1)
    p_tl: gl.constexpr = TensorMemoryLayout((R, PP * PAGE), col_stride=1)
    s_tmem = allocate_tensor_memory(gl.float32, [R, PP * PAGE], s_tl)
    o_tmem = allocate_tensor_memory(gl.float32, [R, D], o_tl)
    if CV:
        p_tmem = allocate_tensor_memory(gl.float16, [R, PP * PAGE], p_tl)
        v16_smem = gl.allocate_shared_memory(gl.float16, [NV16, PAGE, D],
                                             gl.NVMMASharedLayout.get_default_for([PAGE, D], gl.float16))
    else:
        p_tmem = allocate_tensor_memory(gl.float8e4nv, [R, PP * PAGE], p_tl)
        v16_smem = v_smem
    pl_tmem = allocate_tensor_memory(gl.float8e4nv, [R, PAGE], p_tl) if HL else p_tmem
    s_layout: gl.constexpr = _tmem_reg_layout([R, PP * PAGE], s_tl, 4)
    o_layout: gl.constexpr = _tmem_reg_layout([R, D], o_tl, 4)

    q_ready = mbarrier.allocate_mbarrier(batch=2)
    q_empty = mbarrier.allocate_mbarrier(batch=2)
    k_ready = mbarrier.allocate_mbarrier(batch=NST)
    v_ready = mbarrier.allocate_mbarrier(batch=NST)
    kv_empty = mbarrier.allocate_mbarrier(batch=NST)
    s_ready = mbarrier.allocate_mbarrier()
    s_free = mbarrier.allocate_mbarrier()
    p_ready = mbarrier.allocate_mbarrier()
    pv_done = mbarrier.allocate_mbarrier()
    v16_ready = mbarrier.allocate_mbarrier(batch=NV16)
    v16_empty = mbarrier.allocate_mbarrier(batch=NV16)
    for i in gl.static_range(NV16):
        mbarrier.init(v16_ready.index(i), count=1)
        mbarrier.init(v16_empty.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(q_ready.index(i), count=1)
        mbarrier.init(q_empty.index(i), count=1)
    for i in gl.static_range(NST):
        mbarrier.init(k_ready.index(i), count=1)
        mbarrier.init(v_ready.index(i), count=1)
        mbarrier.init(kv_empty.index(i), count=1)
    mbarrier.init(s_ready, count=1)
    mbarrier.init(s_free, count=1)
    mbarrier.init(p_ready, count=1)
    mbarrier.init(pv_done, count=1)

    if PP == 2:
        if CV:
            gl.warp_specialize([
                (_swak_softmax2, (SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, o_tmem, s_ready, s_free,
                                  p_ready, pv_done, WIN, QL, G, HKV, D, PAGE, NS, PPS, PSHIFT, s_layout, o_layout, TH,
                                  CV)),
                (_swak_mma2, (SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, o_tmem, q_ready, q_empty, k_ready,
                              v_ready, kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty,
                              WIN, QL, HKV, PAGE, NS, PPS, NST, CV, NV16)),
                (_swak_load, (Q, kd, vd, BT, SL, bt_stride, n_units, q_smem, k_smem, v_smem, q_ready, q_empty, k_ready,
                              v_ready, kv_empty, WIN, QL, G, HKV, D, PAGE, NS, PPS, NST)),
                (_swak_cvt, (SL, n_units, v_smem, v16_smem, v_ready, v16_ready, v16_empty, WIN, QL, HKV, PAGE, D, NS,
                             PPS, NST, NV16)),
            ], [1, 1, 2], [MMA_REGS, LOAD_REGS, CVT_REGS])
        else:
            gl.warp_specialize([
                (_swak_softmax2, (SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, o_tmem, s_ready, s_free,
                                  p_ready, pv_done, WIN, QL, G, HKV, D, PAGE, NS, PPS, PSHIFT, s_layout, o_layout, TH,
                                  CV)),
                (_swak_mma2, (SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, o_tmem, q_ready, q_empty, k_ready,
                              v_ready, kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty,
                              WIN, QL, HKV, PAGE, NS, PPS, NST, CV, NV16)),
                (_swak_load, (Q, kd, vd, BT, SL, bt_stride, n_units, q_smem, k_smem, v_smem, q_ready, q_empty, k_ready,
                              v_ready, kv_empty, WIN, QL, G, HKV, D, PAGE, NS, PPS, NST)),
            ], [1, 1], [MMA_REGS, LOAD_REGS])
    elif CV:
        gl.warp_specialize([
            (_swak_softmax, (SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, pl_tmem, o_tmem, s_ready, s_free,
                             p_ready, pv_done, WIN, QL, G, HKV, D, PAGE, NS, PPS, PSHIFT, s_layout, o_layout, HL, TH, CV, TR)),
            (_swak_mma, (SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, pl_tmem, o_tmem, q_ready, q_empty, k_ready,
                         v_ready, kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty,
                         WIN, QL, HKV, PAGE, NS, PPS, NST, HL, CV, NV16)),
            (_swak_load, (Q, kd, vd, BT, SL, bt_stride, n_units, q_smem, k_smem, v_smem, q_ready, q_empty, k_ready,
                          v_ready, kv_empty, WIN, QL, G, HKV, D, PAGE, NS, PPS, NST)),
            (_swak_cvt, (SL, n_units, v_smem, v16_smem, v_ready, v16_ready, v16_empty, WIN, QL, HKV, PAGE, D, NS, PPS,
                         NST, NV16)),
        ], [1, 1, 2], [MMA_REGS, LOAD_REGS, CVT_REGS])
    else:
        gl.warp_specialize([
            (_swak_softmax, (SL, O, Mws, Lws, Ows, n_units, qk_scale, o_scale, s_tmem, p_tmem, pl_tmem, o_tmem, s_ready, s_free,
                             p_ready, pv_done, WIN, QL, G, HKV, D, PAGE, NS, PPS, PSHIFT, s_layout, o_layout, HL, TH, CV, TR)),
            (_swak_mma, (SL, n_units, q_smem, k_smem, v_smem, s_tmem, p_tmem, pl_tmem, o_tmem, q_ready, q_empty, k_ready,
                         v_ready, kv_empty, s_ready, s_free, p_ready, pv_done, v16_smem, v16_ready, v16_empty,
                         WIN, QL, HKV, PAGE, NS, PPS, NST, HL, CV, NV16)),
            (_swak_load, (Q, kd, vd, BT, SL, bt_stride, n_units, q_smem, k_smem, v_smem, q_ready, q_empty, k_ready,
                          v_ready, kv_empty, WIN, QL, G, HKV, D, PAGE, NS, PPS, NST)),
        ], [1, 1], [MMA_REGS, LOAD_REGS])


# ------------------------------------------------------------------ host side
ALIASES = {
    'swk2': 'gk_cv1_th4_sh4_st3_nv1',                              # 2 CTAs/SM
    'swk3': 'gk_cv1_th4_sh4_o3_r80_lr32_mr24_cr48_st3_nv1',        # 3 CTAs/SM
    'swk3s': 'gk_cv1_th4_sh4_o3_r80_lr32_mr24_cr48_st3_nv1_ns2',   # 3 CTAs/SM, half-window split + combine
}


def parse(var):
    """gk[_ns<N>][_st<stages>][_o<ctas per SM>][_r<maxnreg>][_sh<PSHIFT>][_hl<0|1>][_th<lazy threshold, 0 = off>]"""
    var = ALIASES.get(var, var)
    kw = dict(ns=1, st=4, o=2, r=128, sh=8, lr=64, mr=32, hl=0, th=0, cv=0, nv=2, cr=96, pp=1, tr=0)
    for part in var.split('_')[1:]:
        for key in ('ns', 'st', 'o', 'r', 'sh', 'lr', 'mr', 'hl', 'th', 'cv', 'nv', 'cr', 'pp', 'tr'):
            if part.startswith(key) and part[len(key):].isdigit():
                kw[key] = int(part[len(key):])
    return kw


def _nhd2d(x):
    if x.shape[1] != 128:
        x = x.permute(0, 2, 1, 3)
    assert x.is_contiguous()
    return x.reshape(x.shape[0] * x.shape[1], x.shape[2] * x.shape[3]), x.shape[1], x.shape[2], x.shape[3]


_SMS = {}
_WS = {}


def make_runner(var, q, k, v, bt, sl, out, B, win, scale, ql, g):
    kw = parse(var)
    k2, page, hkv, d = _nhd2d(k)
    v2, _, _, _ = _nhd2d(v)
    lay = gl.NVMMASharedLayout.get_default_for([page, d], gl.float8e4nv)
    kd = TensorDescriptor.from_tensor(k2, [page, d], lay)
    vd = TensorDescriptor.from_tensor(v2, [page, d], lay)
    ns = kw['ns']
    npages = triton.cdiv(win + ql - 1, page) + 1
    pps = triton.cdiv(npages, ns)
    R = ql * g
    dev = q.device
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    n_units = B * hkv * ns
    grid = min(n_units, kw['o'] * _SMS[dev])
    if ns > 1:
        key = (B, hkv, ns, R, d, dev)
        if key not in _WS:
            nw = B * hkv * ns
            _WS[key] = (torch.empty(nw * R, dtype=torch.float32, device=dev),
                        torch.empty(nw * R, dtype=torch.float32, device=dev),
                        torch.empty(nw * R * d, dtype=torch.float32, device=dev))
        ws = _WS[key]
        from swakern import _swa_combine
    else:
        ws = (out, out, out)
    qk_scale = scale * 1.4426950408889634

    def fn():
        swak_kernel[(grid,)](q, kd, vd, bt, sl, out, ws[0], ws[1], ws[2], bt.stride(0), n_units, qk_scale, 1.0,
                             WIN=win, QL=ql, G=g, HKV=hkv, D=d, PAGE=page, NS=ns, PPS=pps, NST=kw['st'],
                             PSHIFT=float(kw['sh']), LOAD_REGS=kw['lr'], MMA_REGS=kw['mr'], HL=bool(kw['hl']),
                             TH=float(kw['th']), CV=bool(kw['cv']), NV16=kw['nv'], CVT_REGS=kw['cr'],
                             PP=kw['pp'], TR=bool(kw['tr']),
                             num_warps=4, maxnreg=kw['r'])
        if ns > 1:
            _swa_combine[(hkv, B)](out, ws[0], ws[1], ws[2], QL=ql, G=g, HKV=hkv, D=d, NS=ns, num_warps=4)
    return fn


# ------------------------------------------------------------------ production entry (D verify, sliding-window layers)
class SwakRunner:
    """One per device. run() returns `out`, or None when the call is not eligible (the caller then uses trtllm-gen).
    Dispatch measured on GB300 (runs/f1, 3 rounds): B <= 9 stays on trtllm-gen (one-wave regime, +10-17 % here);
    up to 2 items per SM -> 'swk2' (2 CTAs/SM); more -> 'swk3' (3 CTAs/SM)."""

    def __init__(self, device, min_b=10):
        self.device = torch.device(device)
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.min_b = min_b
        self._desc = {}

    def _descs(self, k_cache, v_cache):
        key = (k_cache.data_ptr(), v_cache.data_ptr(), tuple(k_cache.shape), tuple(k_cache.stride()))
        d = self._desc.get(key)
        if d is None:
            k2, page, hkv, dd = _nhd2d(k_cache)
            v2, _, _, _ = _nhd2d(v_cache)
            lay = gl.NVMMASharedLayout.get_default_for([page, dd], gl.float8e4nv)
            d = (TensorDescriptor.from_tensor(k2, [page, dd], lay), TensorDescriptor.from_tensor(v2, [page, dd], lay),
                 page, hkv, dd)
            self._desc[key] = d
        return d

    def eligible_layout(self, k_cache):
        """NHD pool memory seen through the [pages, H, page, D] view (what the trtllm backend passes)."""
        x = k_cache.permute(0, 2, 1, 3) if k_cache.shape[1] != 128 else k_cache
        return x.shape[1] == 128 and x.is_contiguous()

    def run(self, q, k_cache, v_cache, block_tables, seq_lens, out, bmm1_scale, bmm2_scale, window_left, q_len=8):
        B = seq_lens.shape[0]
        if B < self.min_b:
            return None
        kd, vd, page, hkv, d = self._descs(k_cache, v_cache)
        g = q.shape[1] // hkv
        kw = parse('swk3' if B * hkv > 2 * self.sms else 'swk2')
        n_units = B * hkv
        npages = triton.cdiv(window_left + q_len - 1, page) + 1
        swak_kernel[(min(n_units, kw['o'] * self.sms),)](
            q, kd, vd, block_tables, seq_lens, out, out, out, out, block_tables.stride(0), n_units,
            float(bmm1_scale) * 1.4426950408889634, float(bmm2_scale),
            WIN=window_left, QL=q_len, G=g, HKV=hkv, D=d, PAGE=page, NS=1, PPS=npages, NST=kw['st'],
            PSHIFT=float(kw['sh']), LOAD_REGS=kw['lr'], MMA_REGS=kw['mr'], HL=False, TH=float(kw['th']), CV=True,
            NV16=kw['nv'], CVT_REGS=kw['cr'], PP=1, TR=False, num_warps=4, maxnreg=kw['r'])
        return out
