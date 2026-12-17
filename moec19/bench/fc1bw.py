#!/usr/bin/env python3
"""MOEC19 fc1bw: FC1 weight-stream bandwidth vs SM count (S2 small-cluster reopen gate; REVIEW3 12:21, CLOSED B row
"MOEC18 S2"). One GPU, seconds. CuTe DSL kernel + inline PTX; no sglang import.

Each CTA (1 per SM: smem padded to the served FceTep 209,696 B) streams U 64-row FC1 halves of real-layout NVFP4 W13
(1280 rows x 1280 B per expert) with the served engine's TMA form: 3D box (64 B, 64 rows, 5 chunks) = 20 KB per K
stage, SW64, L2 256 B promotion, evict_first, plus the 128-row block's 5 KB scale atoms per stage (bulk copy), all on
one mbarrier per stage (FceTep._issue_fc1). Forms:
  job  : sfdup, every half loads its block's 4 scale stages (served; 100 KB per half)
  pair : the two halves of one 128-row block on one CTA, scales once (S2 "10 CTAs x 2 chunks": 180 KB per CTA)
  ring : nslot < 4U stage slots refilled as each lands (consumer = instant), i.e. the S2 form inside the served
         100 KB a1 + sfa1 smem; nslot = 4U issues everything at once.
Expert sets rotate through a 512-expert pool (~944 MB) so every launch reads cold HBM (hot arms reuse one set).
Stamps per CTA (globaltimer): entry t0, all-issued t_iss, first landing t_l0, last landing t_end, smid.
Prints RIG_SERVED, per-arm RESULT json lines and a summary; --out writes the json.
usage: fc1bw.py --out F.json [--reps 48] [--arms a,b,...] [--list]"""
import argparse
import json
import os
import statistics
import sys
import time

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

H, I = 2560, 640
ROWS_E = 2 * I                 # W13 rows per expert
KB = H // 2                    # NVFP4 bytes per W13 row
SF_ROW = H // 16               # scale bytes per W13 row
A_STAGE = 5 * 64 * 64          # one K stage of a 64-row half: 64 rows x 5 chunks x 64 B
SF_STAGE = 10 * 512            # one stage's scale atoms (128-row block)
PAD = 209_696                  # served FceTep smem at M 4 (moec18/README.md §6): forces 1 CTA per SM
POOL = 512                     # experts in the rotating pool
SPIN_NS = 2_000_000_000
NW = 8                         # stamp words per CTA


def _i32(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def gtimer(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %globaltimer_lo;", "=r", loc, ip))


@dsl_user_op
def smid(*, loc=None, ip=None):
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc, ip))


@dsl_user_op
def ld_u32(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.u32 $0, [$1];", "=r,l,~{memory}", loc, ip))


@dsl_user_op
def st_u32(addr, v, *, loc=None, ip=None):
    _asm(None, [_i64(addr, loc, ip), _i32(v, loc, ip)], "st.global.u32 [$0], $1;", "l,r,~{memory}", loc, ip)


@dsl_user_op
def trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "~{memory}", loc, ip)


EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def tma_3d(dst, tmap, x, y, z, mbar, *, loc=None, ip=None):
    """FceTep / q38fce_tcg_moe tma_3d with evict_first (served FC1 form)."""
    args = [_i32(dst, loc, ip), _i64(tmap, loc, ip)] + [_i32(v, loc, ip) for v in (x, y, z, mbar)]
    args.append(_i64(EVICT_FIRST, loc, ip))
    _asm(None, args, "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
         " [$0], [$1, {$2, $3, $4}], [$5], $6;", "r,l,r,r,r,r,l,~{memory}", loc, ip)


@dsl_user_op
def bulk_g2s(dst, src, nbytes, mbar, *, loc=None, ip=None):
    args = [_i32(dst, loc, ip), _i64(src, loc, ip), _i32(nbytes, loc, ip), _i32(mbar, loc, ip),
            _i64(EVICT_FIRST, loc, ip)]
    _asm(None, args, "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
         " [$0], [$1], $2, [$3], $4;", "r,l,r,r,l,~{memory}", loc, ip)


class Fc1Bw:
    """G CTAs (cluster C), U 64-row halves each (plan[b * U + k] = first W13 row of half k, or -1 = idle CTA)."""

    def __init__(self, G, U, nslot, sfdup, C=1):
        assert U >= 1 and 1 <= nslot <= 4 * U and (sfdup or U % 2 == 0) and G % C == 0
        self.G, self.U, self.nslot, self.sfdup, self.C = G, U, nslot, sfdup, C
        self.nst = 4 * U
        self.sf_off = nslot * A_STAGE
        self.bar_off = self.sf_off + nslot * SF_STAGE
        self.smem = max(PAD, self.bar_off + nslot * 8 + 64)
        assert self.smem <= 232_448, self.smem

    def _bar(self, base, s):
        return cute.make_ptr(Int64, base + self.bar_off + s * 8, cute.AddressSpace.smem, assumed_align=8)

    @cute.jit
    def _wait(self, bar, parity, t0):
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            if gtimer() - t0 > Int32(SPIN_NS):
                trap()

    @cute.jit
    def __call__(self, tmap: Int64, sf: Int64, plan: Int64, tsb: Int64, stream: cuda.CUstream):
        if cutlass.const_expr(self.C > 1):
            self.kernel(tmap, sf, plan, tsb).launch(grid=[self.G, 1, 1], block=[128, 1, 1], cluster=[self.C, 1, 1],
                                                    smem=self.smem, stream=stream)
        else:
            self.kernel(tmap, sf, plan, tsb).launch(grid=[self.G, 1, 1], block=[128, 1, 1], smem=self.smem,
                                                    stream=stream)

    @cute.kernel
    def kernel(self, tmap: Int64, sf: Int64, plan: Int64, tsb: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, self.smem // 4, byte_alignment=1024)
        base = smem.toint()
        if tidx == 0:
            t0 = gtimer()
            for s in cutlass.range_constexpr(self.nslot):
                cute.arch.mbarrier_init(self._bar(base, s), 1)
            cute.arch.mbarrier_init_fence()
            pb = plan + Int64(bidx) * Int64(4 * self.U)
            r0 = ld_u32(pb)
            t_iss = t0
            t_l0 = t0
            t_end = t0
            if r0 >= 0:
                for i in cutlass.range_constexpr(self.nst):
                    k = i // 4
                    q = i % 4
                    s = i % self.nslot
                    use = i // self.nslot
                    bar = self._bar(base, s)
                    if cutlass.const_expr(use >= 1):
                        self._wait(bar, (use - 1) & 1, t0)
                        if cutlass.const_expr(i == self.nslot):      # the first wait of a ring = first landing
                            t_l0 = gtimer()
                    row0 = ld_u32(pb + Int64(4 * k))
                    blk0 = row0 & Int32(-128)
                    if cutlass.const_expr(self.sfdup or k % 2 == 0):
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, A_STAGE + SF_STAGE)
                        tma_3d(base + s * A_STAGE, tmap, Int32(0), row0, Int32(5 * q), bar.toint())
                        bulk_g2s(base + self.sf_off + s * SF_STAGE, sf + Int64(blk0) * Int64(SF_ROW) + Int64(q * SF_STAGE),
                                 Int32(SF_STAGE), bar.toint())
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, A_STAGE)
                        tma_3d(base + s * A_STAGE, tmap, Int32(0), row0, Int32(5 * q), bar.toint())
                    if cutlass.const_expr(i == min(self.nslot, self.nst) - 1):
                        t_iss = gtimer()
                for s in cutlass.range_constexpr(min(self.nslot, self.nst)):
                    last = (self.nst - 1 - s) // self.nslot
                    self._wait(self._bar(base, s), last & 1, t0)
                    if cutlass.const_expr(s == 0 and self.nslot >= self.nst):   # all-at-once: slot 0 = first stage
                        t_l0 = gtimer()
                t_end = gtimer()
            ob = tsb + Int64(bidx) * Int64(4 * NW)
            st_u32(ob, smid())
            st_u32(ob + 4, t0)
            st_u32(ob + 8, t_iss)
            st_u32(ob + 12, t_l0)
            st_u32(ob + 16, t_end)
            st_u32(ob + 20, r0)


def tensor_map(w: torch.Tensor, rows_box: int, chunks_box: int) -> torch.Tensor:
    """q38fce_tcg_moe.tensor_map (served FC1 map: rows_box 64, chunks_box 5, SW64, L2 256 B promotion)."""
    kb = w.shape[-1]
    rows = w.numel() // kb
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, w.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(rows), cuda.cuuint64_t(kb // 64)],
        [cuda.cuuint64_t(kb), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(rows_box), cuda.cuuint32_t(chunks_box)],
        [cuda.cuuint32_t(1)] * 3, cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    words = [int(v) for v in tmap.opaque]
    return torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in words], dtype=torch.int64, device=w.device)


# arm: (name, nv, G, form, U, nslot, C, hot). job: half j of expert v -> CTA (20 v + j) % G (served j % G, nv <= 10);
# pair: 128-row block jb of expert v -> CTA 10 v + jb (U = 2 halves of the same block).
ARMS = [
    # served form, 1 half (100 KB) per CTA: per-SM-count series for the latency + rate fit
    ("job.n5.g100", 5, 100, "job", 1, 4, 1, False),
    ("job.n6.g120", 6, 120, "job", 1, 4, 1, False),
    ("job.n8.g160", 8, 160, "job", 1, 4, 1, False),
    ("job.n10.g212", 10, 212, "job", 1, 4, 1, False),     # = served at nv 10 (CTAs 200-211 idle)
    # S2 pair form, 180 KB per CTA, all stages issued at once
    ("pair.n5.g50", 5, 50, "pair", 2, 8, 1, False),
    ("pair.n10.g100", 10, 100, "pair", 2, 8, 1, False),
    ("pair.n12.g120", 12, 120, "pair", 2, 8, 1, False),
    ("pair.n14.g140", 14, 140, "pair", 2, 8, 1, False),
    ("pair.n16.g160", 16, 160, "pair", 2, 8, 1, False),
    ("pair.n21.g210", 21, 210, "pair", 2, 8, 1, False),    # full chip at 180 KB per SM (HBM-bound check)
    # S2 pair inside the served 100 KB a1 + sfa1 ring (4 slots refilled as each lands)
    ("pair.r4.n10.g100", 10, 100, "pair", 2, 4, 1, False),
    ("pair.r4.n14.g140", 14, 140, "pair", 2, 4, 1, False),
    # S2 as clusters of 10 (one expert per cluster): GPC model predicts 14 co-resident at 1 CTA/SM
    ("pair.c10.n10.g100", 10, 100, "pair", 2, 8, 10, False),
    ("pair.c10.n14.g140", 14, 140, "pair", 2, 8, 10, False),
    ("pair.c10.n16.g160", 16, 160, "pair", 2, 8, 10, False),
    # L2-hot: the per-SM ingest ceiling without HBM (same expert set every launch)
    ("pair.hot.n10.g100", 10, 100, "pair", 2, 8, 1, True),
    ("job.hot.n10.g212", 10, 212, "job", 1, 4, 1, True),
]


def plan_for(nv, G, form, U, experts):
    p = torch.full((G * U,), -1, dtype=torch.int32)
    if form == "job":
        for v, e in enumerate(experts):
            for j in range(20):
                c = (20 * v + j) % G
                assert p[c * U] < 0, "job form expects <= 1 half per CTA"
                p[c * U] = e * ROWS_E + (j // 2) * 128 + (j % 2) * 64
    else:
        for v, e in enumerate(experts):
            for jb in range(10):
                c = 10 * v + jb
                p[c * U] = e * ROWS_E + jb * 128
                p[c * U + 1] = e * ROWS_E + jb * 128 + 64
    return p


def wrap(d):
    return ((d + (1 << 31)) % (1 << 32)) - (1 << 31)


def occupancy(compiled, C, smem):
    """Best effort: cuOccupancyMaxActiveClusters on the compiled kernel (None if the handle is not reachable)."""
    try:
        mods = getattr(compiled, "cuda_modules", None)
        if mods is None:
            for a in dir(compiled):
                o = getattr(compiled, a, None)
                if hasattr(o, "cuda_modules"):
                    mods = o.cuda_modules
                    break
        k = mods[0].kernel
        err, f = cuda.cuKernelGetFunction(k)
        cfg = cuda.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = C, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
        cfg.sharedMemBytes = smem
        at = cuda.CUlaunchAttribute()
        at.id = cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = C, 1, 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        err2, n = cuda.cuOccupancyMaxActiveClusters(f, cfg)
        return int(n) if err2 == cuda.CUresult.CUDA_SUCCESS else f"err {err2}"
    except Exception as ex:  # noqa: BLE001
        return f"n/a ({type(ex).__name__})"


def run_arm(arm, w13, s13, tmap, reps, comp_cache):
    name, nv, G, form, U, nslot, C, hot = arm
    key = (G, U, nslot, form == "job", C)
    if key not in comp_cache:
        k = Fc1Bw(G, U, nslot, form == "job", C)
        dummy = torch.full((G * U,), -1, dtype=torch.int32, device="cuda")
        tsb = torch.zeros(G * NW, dtype=torch.int32, device="cuda")
        args = [Int64(tmap.data_ptr()), Int64(s13.data_ptr()), Int64(dummy.data_ptr()), Int64(tsb.data_ptr())]
        t0 = time.time()
        comp = cute.compile(k, *args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        comp_cache[key] = (k, comp, round(time.time() - t0, 1))
    k, comp, ct = comp_cache[key]
    tsb = torch.zeros(G * NW, dtype=torch.int32, device="cuda")
    hbm_bytes = nv * (ROWS_E * KB + ROWS_E * SF_ROW)
    smem_bytes = nv * 20 * (4 * A_STAGE) + (nv * 20 if form == "job" else nv * 10) * 4 * SF_STAGE
    spans, streams, per_cta, iss, l0s, waves = [], [], [], [], [], []
    off = sum(map(ord, name)) * 7 % POOL
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for r in range(reps + 2):
        base = off if hot else (off + r * nv) % POOL
        experts = [(base + i) % POOL for i in range(nv)]
        plan = plan_for(nv, G, form, U, experts).cuda()
        tsb.zero_()
        torch.cuda.synchronize()
        comp(Int64(tmap.data_ptr()), Int64(s13.data_ptr()), Int64(plan.data_ptr()), Int64(tsb.data_ptr()), stream)
        torch.cuda.synchronize()
        if r < 2:
            continue                                   # warm (first touches, clocks)
        t = tsb.view(G, NW).cpu().tolist()
        act = [row for row in t if row[5] >= 0]
        ref = act[0][1]
        t0 = [wrap(row[1] - ref) for row in act]
        ti = [wrap(row[2] - ref) for row in act]
        tl = [wrap(row[3] - ref) for row in act]
        te = [wrap(row[4] - ref) for row in act]
        m0 = min(t0)
        spans.append((max(te) - m0) / 1000.0)
        streams.append(max(e - a for e, a in zip(te, ti)) / 1000.0)
        per_cta.append(statistics.median(e - a for e, a in zip(te, t0)) / 1000.0)
        iss.append(statistics.median(a - b for a, b in zip(ti, t0)) / 1000.0)
        l0s.append(statistics.median(a - b for a, b in zip(tl, t0)) / 1000.0)
        if C > 1:   # clusters whose CTAs all entered before the first CTA finished = first wave
            fe = min(te)
            starts = {}
            for idx, row in enumerate(t):
                if row[5] >= 0:
                    starts.setdefault(idx // C, []).append(wrap(row[1] - ref))
            waves.append(sum(1 for v in starts.values() if max(v) < fe))
        last_smids = sorted(row[0] for row in act)
    med = statistics.median
    sp = med(spans)
    res = {"arm": name, "nv": nv, "G": G, "form": form, "U": U, "nslot": nslot, "C": C, "hot": hot,
           "smem": k.smem, "compile_s": ct, "reps": reps, "hbm_MB": round(hbm_bytes / 1e6, 3),
           "l2sm_KB_per_cta": round(smem_bytes / (nv * (20 if form == "job" else 10)) / 1024, 1),
           "span_us": round(sp, 3), "span_p10": round(sorted(spans)[len(spans) // 10], 3),
           "span_p90": round(sorted(spans)[(9 * len(spans)) // 10], 3),
           "stream_max_us": round(med(streams), 3), "cta_med_us": round(med(per_cta), 3),
           "issue_med_us": round(med(iss), 3), "first_land_med_us": round(med(l0s), 3),
           "agg_TBps": round(hbm_bytes / (sp * 1e-6) / 1e12, 2),
           "per_sm_GBps": round(smem_bytes / max(1, nv * (20 if form == "job" else 10)) / (med(per_cta) * 1e-6) / 1e9, 1),
           "distinct_smids": len(set(last_smids))}
    if C > 1:
        res["first_wave_clusters_med"] = med(waves)
        res["first_wave_clusters_min"] = min(waves)
        res["occ_api_max_active_clusters"] = occupancy(comp, C, k.smem)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=48)
    ap.add_argument("--arms", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    arms = [x for x in ARMS if not a.arms or x[0] in a.arms.split(",")]
    if a.list:
        for x in arms:
            print(x)
        return 0
    print("RIG_SERVED arm=job.n10.g212 form=served FceTep FC1 issue at nv 10 (_issue_fc1: 4 x tma_3d 64x5-chunk SW64 "
          "evict_first + 4 x 5 KB scale bulks, one CTA per SM at 209,696 B smem; sglang q38fn-rubin-moec18 c4ce4ddb)",
          flush=True)
    props = torch.cuda.get_device_properties(0)
    print(f"INFO gpu {props.name} sms {props.multi_processor_count} smem_optin {props.shared_memory_per_block_optin} "
          f"l2 {getattr(props, 'L2_cache_size', '?')} cutlass {getattr(cutlass, '__version__', '?')}", flush=True)
    torch.manual_seed(0)
    w13 = torch.randint(0, 256, (POOL * ROWS_E, KB), dtype=torch.uint8, device="cuda")
    s13 = torch.randint(0, 256, (POOL * ROWS_E, SF_ROW), dtype=torch.uint8, device="cuda")
    tmap = tensor_map(w13, 64, 5)
    cache, out = {}, []
    for arm in arms:
        t0 = time.time()
        try:
            r = run_arm(arm, w13, s13, tmap, a.reps, cache)
        except Exception as ex:  # noqa: BLE001
            r = {"arm": arm[0], "error": f"{type(ex).__name__}: {ex}"[:400]}
        r["wall_s"] = round(time.time() - t0, 1)
        print("RESULT " + json.dumps(r), flush=True)
        out.append(r)
    with open(a.out, "w") as f:
        json.dump({"results": out, "gpu": props.name}, f, indent=1)
    print(f"{'arm':22s} {'span':>7s} {'p90':>7s} {'cta':>7s} {'iss':>6s} {'land0':>6s} {'TB/s':>6s} {'GB/s/SM':>8s} waves")
    for r in out:
        if "error" in r:
            print(f"{r['arm']:22s} ERROR {r['error']}")
            continue
        print(f"{r['arm']:22s} {r['span_us']:7.3f} {r['span_p90']:7.3f} {r['cta_med_us']:7.3f} {r['issue_med_us']:6.3f} "
              f"{r['first_land_med_us']:6.3f} {r['agg_TBps']:6.2f} {r['per_sm_GBps']:8.1f} "
              f"{r.get('first_wave_clusters_med', '')} {r.get('occ_api_max_active_clusters', '')}")
    return 0 if all("error" not in r for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
