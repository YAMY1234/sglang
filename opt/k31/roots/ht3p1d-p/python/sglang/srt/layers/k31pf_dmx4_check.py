# k31pf_dmx4_check.py v0.1 (prefill-k PFKG350.2, 12-06 PST; Claude Code; plain ASCII; K3.1 campaign, VR200 internal; TEST-ONLY).
# Served target file: python/sglang/srt/layers/k31pf_dmx4_check.py (new file; imported by kimi_k3_basisb.py only when
# K31PF_DMX4_CHECK > 0, which a timed arm never sets: MUSTREAD C-6).
#
# What it checks (MUSTREAD C-3 (4)(a) for the K31PF_DENSE_MXFP4 cast, on the tensors of the boot that runs it):
#  CAST  the MXFP4 token cast AS RUN (the q / scale bytes mm_fp4 consumed: wkda mx4_quantize at >= 2048 rows, flashinfer
#        fp4_quantize below) against an independent FP64 emulation written from mx4_quantize's source (k31_konfp4.py v0.2
#        8efb1adb, _mx4_tail with the served flags ROUND 1, DENFTZ 1, ZMODE 0, SIGNZ 1, CVT 1, MULM 1, OSCM 0):
#          amax per 32 along K; s = fp32 RN(amax * fp32(1/6)); byte = 0 when s < 2^-126, else the smallest b with
#          2^(b - 127) >= s, capped at 254; v = y * 2^(127 - byte) (0 when byte 0; inputs under 2^-126 flushed to signed 0);
#          code = E2M1 nearest of |v| with ties to the even code, saturating at 6; nibble = code | sign(y) << 3;
#          element 2k in the low nibble; scales in the 128x4 swizzled layout.
#        Every row and every byte is compared (q bytes; scale bytes of the real rows).
#  WCAST the weight cast at load (fp4_quantize ue8m0, swizzled scales), once for the first K31PF_DMX4_CHECK_W MXFP4 layers a
#        process (their BF16 weight is kept until that layer's first checked call, then dropped).
#  GEMM  on K31PF_DMX4_CHECK_ROWS sampled rows (all rows when fewer), every output column: the kernel's BF16 output against the
#        FP64 product of the dequantized operand bytes the kernel consumed. Per row: d2 = sum (out - emu)^2 and f2 = sum
#        (bf16_rn(emu) - emu)^2, the correct-rounding floor of any BF16-output kernel. D/F = sqrt(sum d2 / sum f2) bounds C-3's
#        D/S from above (the served MXFP8 kernel's own error S is at least F), so D/F within the bar implies D/S within it.
#  PLANTS (on comparison copies only; the served output is never touched): PS = one as-run scale byte + 1 (the comparator must
#        count exactly 1); PN = the emulation with the nibble order swapped (must mismatch when any byte has two different
#        nibbles); PG = the output moved by one BF16 ulp on every 100th sampled cell (its D/F must read above the bar).
# Output: one 'K31PF_DMX4_CHECK v0.1 CALL' line and one 'ROWS' line (per-row d2 / f2 for the reader's bootstrap) per checked
# call; one 'WCAST' line per kept layer. No GPU-side synchronization of its own beyond .item() reads; no PDL, no memory-sync code.
import logging
import os
import struct
import time

import torch

logger = logging.getLogger(__name__)
VERSION = "v0.1"
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
INV6_F32 = struct.unpack("<f", struct.pack("<I", 0x3E2AAAAB))[0]  # fp32(1/6) as an exact Python float
_TWO_M126 = 2.0 ** -126
_CHUNK_ROWS = 128  # cast chunk (FP64 temporaries about 60 MB at K 7168)
_CHUNK_COLS = 1024  # GEMM chunk of weight rows (FP64 dequant about 60 MB at K 7168)


def e2m1_codes(v: torch.Tensor) -> torch.Tensor:
    """E2M1 code 0..7 of |v| (float64): nearest grid value, ties to the even code, saturating at 6 (code 7)."""
    a = v.abs()
    grid = torch.tensor(_E2M1, dtype=torch.float64, device=v.device)
    d = (a.unsqueeze(-1) - grid).abs()
    dmin = d.amin(dim=-1, keepdim=True)
    codes = torch.arange(8, device=v.device)
    score = torch.where(d == dmin, (codes % 2) * 16 + codes, torch.full_like(codes, 99))
    return score.argmin(dim=-1)


def ue8m0_bytes(amax: torch.Tensor) -> torch.Tensor:
    """Scale byte of a block amax (float64, finite, >= 0) by the source rule (int64)."""
    s = (amax * INV6_F32).to(torch.float32).to(torch.float64)  # amax (8 bits) x fp32(1/6) (24 bits) is exact in FP64
    m, e = torch.frexp(s)  # s = m 2^e, m in [0.5, 1)
    e = e.to(torch.int64)
    b = torch.where(m == 0.5, e + 126, e + 127)
    b = torch.where(s < _TWO_M126, torch.zeros_like(b), b)
    return b.clamp(max=254)


def mx4_emulate(y: torch.Tensor, swap_nibbles: bool = False):
    """FP64 emulation of the cast of a 2-D BF16 tensor: (q uint8 [R, K/2], scale bytes uint8 [R, K/32], nonfinite count)."""
    yf = y.to(torch.float64)
    rows, k = yf.shape
    blk = yf.view(rows, k // 32, 32)
    nonfinite = int((~torch.isfinite(blk)).sum().item())
    amax = blk.abs().amax(dim=-1)
    b = ue8m0_bytes(amax)
    osc = torch.where(b == 0, torch.zeros_like(amax), torch.exp2((127 - b).to(torch.float64)))
    yz = torch.where(blk.abs() < _TWO_M126, torch.zeros_like(blk), blk)  # mul.ftz: inputs under 2^-126 count as 0
    code = e2m1_codes(yz * osc.unsqueeze(-1))
    sign = torch.signbit(blk).to(torch.int64)
    nib = (code | (sign << 3)).reshape(rows, k)
    lo, hi = nib[:, 0::2], nib[:, 1::2]
    if swap_nibbles:  # TEST-ONLY plant PN
        lo, hi = hi, lo
    return (lo | (hi << 4)).to(torch.uint8), b.to(torch.uint8), nonfinite


def swz_index(rows: torch.Tensor, ncol: int) -> torch.Tensor:
    """Byte offsets [len(rows), ncol] of the scales of the given rows in the 128x4 swizzled layout (ncol = K / 32)."""
    nkt = (ncol + 3) // 4
    r = rows.to(torch.int64).view(-1, 1)
    c = torch.arange(ncol, device=rows.device, dtype=torch.int64).view(1, -1)
    return ((r // 128) * nkt + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)


def mx4_dequant(q: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    """FP64 values [R, K] of E2M1 bytes q [R, K/2] (low nibble = even element) with UE8M0 scale bytes sb [R, K/32]."""
    rows = q.shape[0]
    qi = q.to(torch.int64)
    nib = torch.stack((qi & 15, qi >> 4), dim=-1).reshape(rows, -1)
    mag = torch.tensor(_E2M1, dtype=torch.float64, device=q.device)[nib & 7]
    val = torch.where((nib & 8) != 0, -mag, mag)
    scale = torch.exp2(sb.to(torch.float64) - 127.0)
    return (val.view(rows, -1, 32) * scale.unsqueeze(-1)).reshape(rows, -1)


def bf16_rn(v: torch.Tensor) -> torch.Tensor:
    """The nearest BF16 value (ties to even) of float64 v, as float64 (normal range)."""
    m, e = torch.frexp(v)
    return torch.ldexp(torch.round(m * 256.0) / 256.0, e)


def bf16_ulp(v: torch.Tensor) -> torch.Tensor:
    _, e = torch.frexp(v)
    return torch.exp2(e.to(torch.float64) - 8.0)


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8) if t.element_size() == 1 else t.contiguous().view(torch.uint8).view(-1)


def cast_compare(y: torch.Tensor, q_run: torch.Tensor, s_run: torch.Tensor, plant_scale: bool = False):
    """Byte mismatches of an as-run cast against the emulation over every row: (q_mis, s_mis, nonfinite, pad_nonzero, pn_mis)."""
    rows, k = y.shape
    ncol = k // 32
    sflat = _flat(s_run)
    if plant_scale:  # TEST-ONLY plant PS: one as-run scale byte + 1 on a comparison copy
        sflat = sflat.clone()
        sflat[int(swz_index(torch.zeros(1, dtype=torch.int64, device=y.device), ncol)[0, 0])] += 1
    q_mis = s_mis = nonfinite = pn_mis = 0
    for r0 in range(0, rows, _CHUNK_ROWS):
        r1 = min(rows, r0 + _CHUNK_ROWS)
        qe, se, nf = mx4_emulate(y[r0:r1])
        nonfinite += nf
        q_mis += int((qe != q_run[r0:r1]).sum().item())
        idx = swz_index(torch.arange(r0, r1, device=y.device), ncol)
        s_mis += int((se != sflat[idx]).sum().item())
        if not plant_scale:
            qs, _, _ = mx4_emulate(y[r0:r1], swap_nibbles=True)
            pn_mis += int((qs != q_run[r0:r1]).sum().item())
    pad_nz = 0
    tp = (rows + 127) // 128 * 128
    if tp > rows and sflat.numel() >= tp * ((ncol + 3) // 4) * 4:
        pad_nz = int((sflat[swz_index(torch.arange(rows, tp, device=y.device), ncol)] != 0).sum().item())
    return q_mis, s_mis, nonfinite, pad_nz, pn_mis


def gemm_rows(xdeq: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, out: torch.Tensor, n: int):
    """Per sampled row: d2, f2, PG d2 (plant), cells over 1 / 2 ulp, sum emu^2, sum (out - emu)^2 relative pieces."""
    rs, k = xdeq.shape
    ncol = k // 32
    wflat = _flat(w_s)
    d2 = torch.zeros(rs, dtype=torch.float64, device=xdeq.device)
    f2 = torch.zeros_like(d2)
    p2 = torch.zeros_like(d2)
    e2 = torch.zeros_like(d2)
    u1 = u2 = cells = 0
    for c0 in range(0, n, _CHUNK_COLS):
        c1 = min(n, c0 + _CHUNK_COLS)
        wd = mx4_dequant(w_q[c0:c1], wflat[swz_index(torch.arange(c0, c1, device=xdeq.device), ncol)])
        emu = xdeq @ wd.t()
        o = out[:, c0:c1].to(torch.float64)
        err = o - emu
        d2 += (err * err).sum(dim=1)
        fl = bf16_rn(emu) - emu
        f2 += (fl * fl).sum(dim=1)
        e2 += (emu * emu).sum(dim=1)
        ulp = bf16_ulp(emu)
        u1 += int((err.abs() > ulp).sum().item())
        u2 += int((err.abs() > 2 * ulp).sum().item())
        cells += err.numel()
        flat_i = torch.arange(err.numel(), device=err.device).view(err.shape) + c0 * rs
        pe = torch.where(flat_i % 100 == 0, err + ulp, err)  # TEST-ONLY plant PG on a copy
        p2 += (pe * pe).sum(dim=1)
    return d2, f2, p2, e2, u1, u2, cells


def _ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    sb = float(b.sum().item())
    return float("nan") if sb == 0.0 else (float(a.sum().item()) / sb) ** 0.5


def installed(n: int, rows: int, w: int) -> None:
    logger.info(f"K31PF_DMX4_CHECK {VERSION} installed n={n} rows={rows} w={w} pid={os.getpid()} TEST-ONLY")


def check_weight(layer, role: str, cls, w16: torch.Tensor) -> None:
    t0 = time.time()
    q_mis, s_mis, nf, pad_nz, pn_mis = cast_compare(w16, layer.weight.data, layer.k31pf_dmx4_weight_scale)
    logger.info(
        f"K31PF_DMX4_CHECK {VERSION} WCAST role={role} class={cls} n={w16.shape[0]} k={w16.shape[1]} w_q_mis={q_mis} "
        f"w_s_mis={s_mis} nonfinite={nf} pad_s_nz={pad_nz} PN={pn_mis} ms={(time.time() - t0) * 1e3:.0f} pid={os.getpid()}"
    )


def check_call(layer, role: str, cls, kind: str, i: int, x2: torch.Tensor, y: torch.Tensor, xq: torch.Tensor,
               xs: torch.Tensor, srows: int) -> None:
    t0 = time.time()
    rows, k = x2.shape
    n = int(y.shape[-1])
    y2 = y.reshape(rows, n)
    q_mis, s_mis, nf, pad_nz, pn_mis = cast_compare(x2, xq, xs)
    ps_mis = cast_compare(x2[:1], xq[:1], _flat(xs), plant_scale=True)[1]
    if rows <= srows:
        idx = torch.arange(rows, device=x2.device)
    else:
        idx = torch.unique(torch.linspace(0, rows - 1, srows, device=x2.device).round().to(torch.int64))
    xdeq = mx4_dequant(xq[idx], _flat(xs)[swz_index(idx, k // 32)])
    d2, f2, p2, e2, u1, u2, cells = gemm_rows(xdeq, layer.weight.data, layer.k31pf_dmx4_weight_scale, y2[idx], n)
    df, pg = _ratio(d2, f2), _ratio(p2, f2)
    rel = _ratio(d2, e2)
    keep = f2 > 0
    dfr = float((d2[keep] / f2[keep]).sqrt().max().item()) if bool(keep.any()) else float("nan")
    logger.info(
        f"K31PF_DMX4_CHECK {VERSION} CALL role={role} class={cls} kind={kind} i={i} rows={rows} k={k} n={n} "
        f"cast_q_mis={q_mis} cast_s_mis={s_mis} nonfinite={nf} pad_s_nz={pad_nz} srows={int(idx.numel())} D_F={df:.6f} "
        f"DF_row_max={dfr:.6f} ulp1={u1} ulp2={u2} cells={cells} relL2={rel:.3e} PS={ps_mis} PN={pn_mis} PG_D_F={pg:.6f} "
        f"ms={(time.time() - t0) * 1e3:.0f} pid={os.getpid()}"
    )
    logger.info(
        f"K31PF_DMX4_CHECK {VERSION} ROWS role={role} kind={kind} i={i} pid={os.getpid()} "
        f"d2={','.join(f'{v:.6e}' for v in d2.tolist())} f2={','.join(f'{v:.6e}' for v in f2.tolist())} "
        f"p2={','.join(f'{v:.6e}' for v in p2.tolist())}"
    )
