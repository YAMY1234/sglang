"""SKEW2 probe (probe only, default off): profiler-off rank-skew stamps at the finred and ARD sites.

SGLANG_SKEW2_STAMP=<dir> (boot): allocate the finred_w record ring (hcpf_finred.STAMP) and the HCK4 ARD ring
(hcpf_ard.HK_RING, unless SGLANG_SKEW2_ARD=0) in an eager call before any capture, and start a thread that copies them,
compacted on the device, to <dir> at wall-clock multiples of SGLANG_SKEW2_PERIOD s (the same grid on every rank of the
node, so the 4 ranks' rings cover the same calls), once the finred call counter passes SGLANG_SKEW2_START, at most
SGLANG_SKEW2_DUMPS times. SGLANG_SKEW2_ON=1 / SGLANG_SKEW2_ARD_ON=1 (read per call, q38_ab keys) select the stamped finred / ARD (v3: ring points 0, 1, 15 only) for that call.
"""
from __future__ import annotations

import ctypes
import json
import os
import threading
import time

import torch

_S = None


def setup(dev) -> None:
    global _S
    d = os.environ.get("SGLANG_SKEW2_STAMP", "")
    if not d or _S is not None or torch.cuda.is_current_stream_capturing():
        return
    from sglang.kernels.ops.gemm import hcpf_ard as A
    from sglang.kernels.ops.gemm import hcpf_finred as FR

    dev = torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
    n = int(os.environ.get("SGLANG_SKEW2_N", "2048"))
    assert n > 0 and n & (n - 1) == 0
    fctr = torch.zeros(4, dtype=torch.int32, device=dev)
    fring = torch.zeros(n * FR.STAMP_REC, dtype=torch.int64, device=dev)
    FR.STAMP = (fring, fctr)
    ard = actr = None
    if os.environ.get("SGLANG_SKEW2_ARD", "1") == "1":
        actr = torch.zeros(16, dtype=torch.int32, device=dev)
        ard = torch.zeros(A.HK_N * A.HK_CTAS * A.HK_PTS * 2, dtype=torch.int64, device=dev)
        A.HK_RING, A.HK_CTR = ard.data_ptr(), actr.data_ptr()
    torch.cuda.synchronize(dev)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    _S = (dev, fring, fctr, ard, actr, d, rank)
    os.makedirs(d, exist_ok=True)
    threading.Thread(target=_loop, args=_S, daemon=True).start()
    print(f"SKEW2_STAMP rank={rank} dir={d} n={n} fin={fring.numel() * 8 >> 20}MB "
          f"ard={0 if ard is None else ard.numel() * 8 >> 20}MB", flush=True)


def _compact_fin(fring, n):
    """[n, 176] int64: hdr 8, tids 20, src ready max / min over the 10 groups [4 rows][14], warp exit max [4][4],
    all-sources max / min [4], poll start min [4], groups whose entry carries this call's seq [4], block entry min [4].
    Groups tagged with another call's seq are dropped (zeroed) first."""
    from sglang.kernels.ops.gemm import hcpf_finred as FR

    r = fring.view(n, FR.STAMP_REC)
    b = r[:, 28:988].view(n, 4, 10, 24)
    big = torch.iinfo(torch.int64).max
    b = torch.where((b[..., 20:21] == r[:, 3].view(n, 1, 1, 1)), b, 0)  # entries of another call (seq tag) -> missing
    src = b[..., :14]
    smax = src.amax(2)
    smin = torch.where(src > 0, src, big).amin(2)
    wex = b[..., 14:18].amax(2)
    dmax = b[..., 18].amax(2)
    dmin = torch.where(b[..., 18] > 0, b[..., 18], big).amin(2)
    pst = torch.where(b[..., 19] > 0, b[..., 19], big).amin(2)
    nvalid = (b[..., 20] > 0).sum(2)
    ent = torch.where(b[..., 21] > 0, b[..., 21], big).amin(2)
    return torch.cat([r[:, :28], smax.reshape(n, -1), smin.reshape(n, -1), wex.reshape(n, -1), dmax, dmin, pst, nvalid,
                      ent], 1)


def _compact_ard(ard):
    """[HK_N, 7] int64 over the 80 CTAs: wait return min / median / max, last poll return min / median / max,
    CTA start min (globaltimer)."""
    from sglang.kernels.ops.gemm import hcpf_ard as A

    g = ard.view(A.HK_N, A.HK_CTAS, A.HK_PTS, 2)[..., 0]
    w, p, s = g[:, :, 0], g[:, :, 1], g[:, :, 15]
    return torch.stack([w.amin(1), w.median(1).values, w.amax(1), p.amin(1), p.median(1).values, p.amax(1),
                        s.amin(1)], 1)


def _loop(dev, fring, fctr, ard, actr, d, rank):
    from sglang.kernels.ops.gemm import hcpf_finred as FR

    m = ctypes.c_int(2)  # CU_STREAM_CAPTURE_MODE_RELAXED for this thread: its copies and syncs never break a capture
    rc = ctypes.CDLL("libcuda.so.1").cuThreadExchangeStreamCaptureMode(ctypes.byref(m))
    print(f"SKEW2_STAMP rank={rank} loop capture mode relaxed rc={rc}", flush=True)
    torch.cuda.set_device(dev)
    st = torch.cuda.Stream(dev)
    n = fring.numel() // FR.STAMP_REC
    hf = torch.empty((n, 176), dtype=torch.int64, pin_memory=True)
    ha = torch.empty((4096, 7), dtype=torch.int64, pin_memory=True) if ard is not None else None
    hc = torch.empty(20, dtype=torch.int32, pin_memory=True)
    start = int(os.environ.get("SGLANG_SKEW2_START", "3000"))
    ndump = int(os.environ.get("SGLANG_SKEW2_DUMPS", "120"))
    period = float(os.environ.get("SGLANG_SKEW2_PERIOD", "5"))
    ctrs = [fctr] + ([actr] if actr is not None else [])

    def read_ctr():
        with torch.cuda.stream(st):
            hc[:4].copy_(fctr, non_blocking=True)
            if actr is not None:
                hc[4:20].copy_(actr, non_blocking=True)
        st.synchronize()
        return [int(hc[0]), int(hc[4]) if actr is not None else 0]

    nd, last, tg = 0, None, (int(time.time() / period) + 1) * period
    while nd < ndump:
        while tg < time.time():
            tg += period
        while (dt := tg - time.time()) > 0:
            time.sleep(dt if dt < 0.002 else min(dt - 0.001, 0.5))
        t0 = time.time()
        c0 = read_ctr()
        if c0[0] < start or c0 == last:  # warmup, or no stamped call since the last dump (an OFF arm)
            continue
        with torch.cuda.stream(st):
            hf.copy_(_compact_fin(fring, n), non_blocking=True)
            if ard is not None:
                ha.copy_(_compact_ard(ard), non_blocking=True)
        st.synchronize()
        c1 = read_ctr()
        hf.numpy().tofile(os.path.join(d, f"sk2-r{rank}-d{nd:03d}-fin.bin"))
        if ha is not None:
            ha.numpy().tofile(os.path.join(d, f"sk2-r{rank}-d{nd:03d}-ard.bin"))
        with open(os.path.join(d, f"sk2-r{rank}-d{nd:03d}.json"), "w") as f:
            json.dump({"rank": rank, "t": t0, "tg": tg, "ctr_before": c0, "ctr_after": c1, "n_fin": n,
                       "copy_s": time.time() - t0}, f)
        last = c1
        nd += 1
    del ctrs
