# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""K31HT_DRAFT_ARNORM (default off; with K31HT_DRAFT_SITE_EPI=1): one kernel per DFlash draft-layer site does the projection's
all-reduce (two-shot over column owners, the stock push / reduce / remap), the conv finish (side 1) and the fused add-RMSNorm
(k31ht_draft_arnorm2.cuh, v2: gate / sleep switches, grid cap). Bit-identical to the served chain (stock all_reduce_2shot_push_kernel ->
k31ht_draft_site_epi_kernel).
The plane is its own symmetric allocation (partial slots + gathered-x slots, two parities) and a rank-local parity / ticket word.
dv2 wiring v2 (DV2R129.16, Claude Code; v1 DV2R129.15): models/dflash.py _k31ht_site calls site() when K31HT_DRAFT_ARNORM=1 with
K31HT_DRAFT_SITE_EPI=1 and K31HT_DRAFT_AR_LEAN set; it engages exactly where the LEAN route would run the stock 2shot_push kernel.
v2.1 (DV2R132.34): second engage band K31HT_DRAFT_ARNORM_BAND2=lo..hi (default unset = off), see band2().
v2.2 (DV2R354.11): K31HT_DRAFT_ARNORM_GRID2 (default '0' = off), see grid2(): rows above the SM count on the literal-barrier
form k31ht_draft_arnorm2l.cuh (2 CTAs a SM) at grid min(rows, 2 x SMs); same arithmetic, bit-identical.
v3 (DV2R332.13): K31HT_DRAFT_ARNORM_V3=1 (default off) runs the same site with k31ht_draft_arnorm3.cuh (operand prefetch PF3 / PF2 and
the start ticket ST; same arithmetic, bit-identical), see v3(). Unset: every call and log line is v2.1's.
union ut2d (trtht draft v0.2): with both set, GRID2 (lit at 2 x SMs) runs rows above the SM count and V3 rows <= SMs."""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

logger = logging.getLogger(__name__)

HIDDEN = 7168
ROW_VECS = HIDDEN // 8


_IN_TREE = "distributed/k31ht_draft_arnorm2.cuh"
_IN_TREE_LIT = "distributed/k31ht_draft_arnorm2l.cuh"  # v2.2 (GRID2)
_IN_TREE3 = "distributed/k31ht_draft_arnorm3.cuh"


def _cuh_path() -> str:
    if os.environ.get("K31HT_DRAFT_ARNORM_CUH"):
        return os.environ["K31HT_DRAFT_ARNORM_CUH"]
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    if (KERNEL_PATH / "csrc" / _IN_TREE).exists():
        return _IN_TREE  # beside the in-tree custom_all_reduce.cuh / k31ht_draft_ar_site.cuh it includes
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31ht_draft_arnorm2.cuh")


def _cuh_path_lit() -> str:
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    if (KERNEL_PATH / "csrc" / _IN_TREE_LIT).exists():
        return _IN_TREE_LIT
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31ht_draft_arnorm2l.cuh")


def _cuh3_path() -> str:
    if os.environ.get("K31HT_DRAFT_ARNORM3_CUH"):
        return os.environ["K31HT_DRAFT_ARNORM3_CUH"]
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    if (KERNEL_PATH / "csrc" / _IN_TREE3).exists():
        return _IN_TREE3
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31ht_draft_arnorm3.cuh")


@cache_once
def _module3(world_size: int, plant: int, gate: bool, sleep: bool, var: int):
    args = make_cpp_args(world_size, is_arch_support_pdl(), plant, bool(gate), bool(sleep), int(var))
    return load_jit(
        f"k31ht_draft_arnorm3_g{int(gate)}s{int(sleep)}p{plant}v{int(var)}",
        *args,
        cuda_files=[_cuh3_path()],
        cuda_wrappers=[("run", f"k31ht_arnorm3::DraftArNorm<{args}>::run"),
                       ("info", f"k31ht_arnorm3::DraftArNorm<{args}>::info")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _module(world_size: int, plant: int, gate: bool, sleep: bool, lit: bool = False):
    args = make_cpp_args(world_size, is_arch_support_pdl(), plant, bool(gate), bool(sleep))
    if lit:  # v2.2 literal-barrier form (GRID2); the served module below is unchanged
        return load_jit(
            f"k31ht_draft_arnorm2l_g{int(gate)}s{int(sleep)}p{plant}",
            *args,
            cuda_files=[_cuh_path_lit()],
            cuda_wrappers=[("run", f"k31ht_arnorm2l::DraftArNorm<{args}>::run"),
                           ("info", f"k31ht_arnorm2l::DraftArNorm<{args}>::info")],
            extra_cuda_cflags=["-O3"],
        )
    return load_jit(
        f"k31ht_draft_arnorm2_g{int(gate)}s{int(sleep)}p{plant}",
        *args,
        cuda_files=[_cuh_path()],
        cuda_wrappers=[("run", f"k31ht_arnorm2::DraftArNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _flag(name: str, default: str) -> bool:
    v = os.environ.get(name, default).strip()
    if v not in ("0", "1"):
        raise ValueError(f"{name} must be '0' or '1', got {v!r}")
    return v == "1"


def form():
    """(gate, sleep, max_rows) from K31HT_DRAFT_ARNORM_{GATE,SLEEP,MAX_ROWS}; fail-closed parse. Defaults = the v2 unit's read
    (lanes/dv2/kit/arnorm2, gpool rhea 20261201-010426-dv2-arnorm2-2c2f, M): gate and sleep both cost time (gate +0.3..+0.6 us,
    sleep about +1 us a site), so both default off; engage only up to 212 rows (one row a CTA, one wave: at 280 / 288 rows the
    fused site lost +0.7 us). The grid is always capped at the SM count: the kernel's occupancy is 1 CTA a SM (M,
    cudaOccupancyMaxActiveBlocksPerMultiprocessor), so the kernel default min(rows, 2 x SMs) is not co-resident above 212 rows:
    resident CTAs wait on CTAs not yet resident and progress relies on early CTAs exiting (v1's +6.6..+12.8 us loss). v2.2: the
    literal-barrier form (grid2()) reads 2 CTAs a SM and lifts the cap to 2 x SMs above the SM count; the served form keeps it."""
    gate = _flag("K31HT_DRAFT_ARNORM_GATE", "0")
    sleep = _flag("K31HT_DRAFT_ARNORM_SLEEP", "0")
    max_rows = int(os.environ.get("K31HT_DRAFT_ARNORM_MAX_ROWS", "212"))
    return gate, sleep, max_rows


def band2():
    """K31HT_DRAFT_ARNORM_BAND2 = 'lo..hi' (rows, 1 <= lo <= hi): the fused site also engages at lo <= rows <= hi, beside rows <= the
    MAX_ROWS bound. Unset or '' = off (the default). Fail-closed parse. Reason (ARL2 unit, gpool rhea 20261202-020208-dv2-arl2-13a8, M):
    with a draft-shape GEMM before each site the fused site (grid capped at the SM count) beats the chain at 368 rows (-1.5..-1.9 us a
    site) but loses at 256 (+0.6), so a single upper bound cannot take 368 without 256; the HT value is 296..384 (crossover about 285, I)."""
    v = os.environ.get("K31HT_DRAFT_ARNORM_BAND2", "").strip()
    if v == "":
        return None
    parts = v.split("..")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"K31HT_DRAFT_ARNORM_BAND2 must be 'lo..hi' (two integers), got {v!r}")
    lo, hi = int(parts[0]), int(parts[1])
    if not 1 <= lo <= hi:
        raise ValueError(f"K31HT_DRAFT_ARNORM_BAND2 needs 1 <= lo <= hi, got {v!r}")
    return lo, hi


def grid2() -> bool:
    """K31HT_DRAFT_ARNORM_GRID2 ('0' default = off, '1' = on; fail-closed parse). On: an engaged site with rows > the SM count runs
    the literal-barrier form (k31ht_draft_arnorm2l.cuh) at grid min(rows, 2 x SMs) when that form's occupancy reads >= 2 CTAs a SM
    (checked once a (world, gate, sleep), eagerly at plane build); rows <= SMs, and any declined check, run the served form at grid
    SMs as before. Reason (ARBAR unit, gpool hecate 20261208-001354-dv2-arbar-c78a, M, 212 SMs, GEMM before each site): literal form
    at 2 x SMs - served F1c -0.7 (336 rows) / -1.1 (432) / -1.5..-1.6 (528) / -1.7..-1.8 (600) us a site, 0 words differ; the literal
    form at grid SMs packs 2 CTAs on half the SMs and loses +1.0..+2.0, so it never runs at grid SMs."""
    return _flag("K31HT_DRAFT_ARNORM_GRID2", "0")


_LIT_CTAS: dict = {}
_GRID2_DECLINED: set = set()


def _grid2_decline(reason: str) -> None:
    if reason not in _GRID2_DECLINED:
        _GRID2_DECLINED.add(reason)
        logger.info("K31HT_DRAFT_ARNORM_GRID2 declined (served form at grid SMs runs): %s", reason)


def _lit_ok(world: int, gate: bool, sleep: bool) -> bool:
    """True when the literal-barrier form of (world, gate, sleep) is loaded and reads >= 2 CTAs a SM. Loads it (JIT) and reads
    its occupancy on the first eager call; under graph capture an unloaded form declines (the served form runs)."""
    key = (int(world), bool(gate), bool(sleep))
    n = _LIT_CTAS.get(key)
    if n is None:
        if torch.cuda.is_current_stream_capturing():
            _grid2_decline("literal-barrier form not loaded before graph capture")
            return False
        t = torch.zeros(4, dtype=torch.int64)
        _module(key[0], 0, key[1], key[2], True).info(t)
        n = _LIT_CTAS[key] = int(t[3])
        logger.info("K31HT_DRAFT_ARNORM_GRID2 literal-barrier form loaded: world %d gate %d sleep %d: %d CTAs a SM (regs %d, smem %d)",
                    key[0], int(key[1]), int(key[2]), n, int(t[0]), int(t[2]))
    if n < 2:
        _grid2_decline(f"literal-barrier form reads {n} CTA a SM (needs 2)")
        return False
    return True


def grid_plan(rows: int, sms: int, world: int, gate: bool, sleep: bool):
    """(grid_cap, lit) for an engaged site: (2 x sms, True) when grid2() and rows > sms and _lit_ok(), else (sms, False)."""
    if grid2() and rows > sms and _lit_ok(world, gate, sleep):
        return 2 * sms, True
    return sms, False


V3_VARS = {1: "PF3", 2: "PF2", 3: "PF3+PF2", 8: "ST", 9: "PF3+ST", 10: "PF2+ST", 11: "PF3+PF2+ST"}


def v3() -> int:
    """0 = off (v2 kernel), else the v3 kernel's kVar. K31HT_DRAFT_ARNORM_V3 unset / '' / '0' = off, '1' = on with
    K31HT_DRAFT_ARNORM_V3_VAR (default '11' = PF3 + PF2 + ST, the served v3; other values only for leave-one-out arms: 1, 2, 3, 8, 9,
    10). Fail-closed parse. Reason (ARTRACE2, gpool rhea 20261205-191340-dv2-artrace2-573b, M): kVar 11 is bitwise to v2 and -1.47 us
    a site behind the draft GEMM at 192 rows."""
    v = os.environ.get("K31HT_DRAFT_ARNORM_V3", "").strip()
    if v in ("", "0"):
        return 0
    if v != "1":
        raise ValueError(f"K31HT_DRAFT_ARNORM_V3 must be unset, '', '0' or '1', got {v!r}")
    w = os.environ.get("K31HT_DRAFT_ARNORM_V3_VAR", "11").strip()
    if not w.isdigit() or int(w) not in V3_VARS:
        raise ValueError(f"K31HT_DRAFT_ARNORM_V3_VAR must be one of {sorted(V3_VARS)}, got {w!r}")
    return int(w)


class ArNormPlane:
    """Symmetric workspace for one TP group: per parity, [W sources][cap rows][C vectors] partial slots (Lamport +0 marker,
    zero-filled) and [W owners][cap rows][C vectors] gathered-x slots (0xFFFFFFFF marker). All ranks construct it in the same
    order (one rendezvous)."""

    def __init__(self, cpu_group, device: torch.device, cap_rows: int):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import _allocate_symmetric_memory

        self.world = dist.get_world_size(group=cpu_group)
        self.rank = dist.get_rank(group=cpu_group)
        if ROW_VECS % self.world or (ROW_VECS // self.world) % 32:
            raise ValueError(f"K31HT_DRAFT_ARNORM needs W in (2, 4), got {self.world}")
        self.cap_rows = int(cap_rows)
        chunk = ROW_VECS // self.world
        region_bytes = self.world * self.cap_rows * chunk * 16
        self.nbytes = 4 * region_bytes  # 2 parities x (partial, x)
        self._region_bytes = region_bytes
        self._group = cpu_group
        self._device = device
        self._tensor, symm = _allocate_symmetric_memory(self.nbytes, device=device, group=cpu_group)
        self._slabs = [symm.get_buffer(i, [self.nbytes], torch.uint8) for i in range(self.world)]
        self.ptrs = torch.tensor([s.data_ptr() for s in self._slabs], dtype=torch.int64)
        self.ctl = torch.zeros(2, dtype=torch.int32, device=device)
        self.rearm()

    def rearm(self):
        """Every rank: all markers back to empty and parity 0. Only with no plane kernel in flight on any rank (it
        synchronizes and barriers on both sides)."""
        torch.cuda.synchronize(self._device)
        dist.barrier(group=self._group)
        rb = self._region_bytes
        loc = self._slabs[self.rank]
        for par in (0, 1):
            loc[(2 * par) * rb : (2 * par + 1) * rb].zero_()
            loc[(2 * par + 1) * rb : (2 * par + 2) * rb].fill_(0xFF)
        self.ctl.zero_()
        torch.cuda.synchronize(self._device)
        dist.barrier(group=self._group)

    def run(self, partial, delta, base1, residual, weight, eps: float, block_size: int, plant: int = 0, gate: bool = True,
            sleep: bool = False, grid_cap: int = 0, lit: bool = False, var: int = 0, out=None):
        """``partial`` unreduced projection rows; returns the normed rows, ``residual`` updated in place (as the epilogue).
        ``lit`` (v2.2) runs the literal-barrier form; it needs grid_cap = 2 x SMs to pay (grid2()).
        ``var`` 0 = the v2 kernel; else the v3 kernel with that kVar (both keep ctl as parity + zero ticket between calls).
        ``out``: a view like ``partial`` to write (SGLANG_K31_GRAPH_SHARED_OUT)."""
        if out is None:
            out = torch.empty_like(partial)
        if var and lit:
            raise ValueError("K31HT_DRAFT_ARNORM: lit (GRID2) and var (V3) are exclusive")
        if var:
            mod = _module3(self.world, int(plant), bool(gate), bool(sleep), int(var))
        elif lit:
            mod = _module(self.world, int(plant), bool(gate), bool(sleep), True)
        else:
            mod = _module(self.world, int(plant), bool(gate), bool(sleep))
        mod.run(
            partial, delta, base1, residual, weight, out, self.ctl, self.ptrs,
            self.rank, self.cap_rows, float(eps), int(block_size), int(grid_cap),
        )
        return out


_PLANES: dict = {}
_DECLINED: set = set()
_ENGAGED: set = set()
_ENGAGED3: set = set()


def requested() -> bool:
    """K31HT_DRAFT_ARNORM=1 (default off = the LEAN + epilogue chain); fail-closed parse."""
    v = os.environ.get("K31HT_DRAFT_ARNORM", "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"K31HT_DRAFT_ARNORM must be unset, '', '0' or '1', got {v!r}")


def _cap_rows() -> int:
    return int(os.environ.get("K31HT_DRAFT_ARNORM_CAP", "512"))


def _decline(reason: str) -> None:
    if reason not in _DECLINED:
        _DECLINED.add(reason)
        logger.info("K31HT_DRAFT_ARNORM declined (LEAN + epilogue chain runs): %s", reason)


# ARNORM band check (cliffs 12-17, default off; RIG ONLY). K31HT_DRAFT_ARNORM_CHECK=1: an engaged site at rows >= CHECK_FROM
# (default 601, the rows a wider BAND2 / CAP adds) made eagerly (graph warm-up) also runs the LEAN + epilogue chain on a copy of its
# inputs and compares out and residual bit for bit; the verdict is a MAX over the TP group (gloo), so every rank refuses together.
# A refused row count keeps the chain for good (eager and captured) and the site returns the chain's words. The first call made
# under capture closes the row count; one that reaches capture unchecked is refused. Off: every call and line is the base's.
_CHECK = os.environ.get("K31HT_DRAFT_ARNORM_CHECK", "0").strip() == "1"
_CHECK_FROM = int(os.environ.get("K31HT_DRAFT_ARNORM_CHECK_FROM", "601"))
_CHK: dict = {}


def _chk_state(rows: int) -> dict:
    return _CHK.setdefault(rows, {"checks": 0, "mismatched": 0, "closed": False, "refused": False})


def _check_site(k31ht_site, linear, p0, res0, out, residual, kernel, conv, norm, q, rows):
    group = k31ht_site.stock_group_for(linear)
    res_c = res0.clone()
    y = k31ht_site.lean_all_reduce(group, p0, k31ht_site.k31ht_draft_ar_lean_threads())
    out_c = k31ht_site.draft_site_epilogue(y, kernel, conv.base_kernel[1], res_c, norm.weight, norm.variance_epsilon, q)
    nd_o = int((out.view(torch.int16) != out_c.view(torch.int16)).sum().item())
    nd_r = int((residual.view(torch.int16) != res_c.view(torch.int16)).sum().item())
    flag = torch.tensor([1 if nd_o or nd_r else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.cpu_group)
    st = _chk_state(rows)
    st["checks"] += 1
    bad = int(flag.item())
    if bad:
        st["mismatched"] += 1
        st["refused"] = True
        out.copy_(out_c)
        residual.copy_(res_c)
    if bad or st["checks"] == 1:
        logger.warning("K31HT_DRAFT_ARNORM CHECK rows=%d equal=%d out_diff=%d res_diff=%d group_equal=%d check=%d%s", rows,
                       int(nd_o == 0 and nd_r == 0), nd_o, nd_r, int(not bad), st["checks"], " REFUSED" if bad else "")
    return out


def site(k31ht_site, linear, partial, conv, kernel, residual, norm, out=None):
    """The fused site, or None (caller runs the LEAN + epilogue chain). Engages only where lean_all_reduce would run the
    stock 2shot_push kernel (same route checks), so the outputs are those of the chain bit for bit. The plane is built on the
    first eager call (one rendezvous on the group's CPU group, every TP rank in the same forward); a first call under graph
    capture declines."""
    group = k31ht_site.stock_group_for(linear)
    reason = k31ht_site.site_route(group, partial)
    if reason is None:
        algo = k31ht_site.stock_push_algo(group.ca_comm, partial)
        if algo != "2shot_push":
            reason = f"stock algo {algo}"
    rows, q = int(partial.shape[0]), int(conv.block_size)
    if reason is None and (q > 8 or rows % q):
        reason = f"rows {rows} not whole blocks of {q} (or block > 8)"
    if reason is None and group.world_size not in (2, 4):
        reason = f"world {group.world_size}"
    plane = None
    if reason is None:
        plane = _PLANES.get(id(group))
        if plane is None:
            if torch.cuda.is_current_stream_capturing():
                reason = "plane not built before graph capture"
            else:
                plane = _PLANES[id(group)] = ArNormPlane(group.cpu_group, partial.device, _cap_rows())
                logger.info("K31HT_DRAFT_ARNORM plane built: world %d, cap %d rows, %d bytes", plane.world, plane.cap_rows, plane.nbytes)
                if grid2():  # v2.2: load the literal-barrier form eagerly (before any graph capture) and read its occupancy
                    g2, s2, _ = form()
                    _lit_ok(plane.world, g2, s2)
        if plane is not None and rows > plane.cap_rows:
            reason = f"rows {rows} over the plane cap {plane.cap_rows} (K31HT_DRAFT_ARNORM_CAP)"
    gate, sleep, max_rows = form()
    band = band2()
    in_band = band is not None and band[0] <= rows <= band[1]
    if reason is None and rows > max_rows and not in_band:
        reason = (f"rows {rows} over the engage bound {max_rows} (K31HT_DRAFT_ARNORM_MAX_ROWS) and outside BAND2 "
                  f"{'off' if band is None else '%d..%d' % band}")
    chk = _CHECK and reason is None and rows >= _CHECK_FROM
    if chk:
        st = _chk_state(rows)
        if torch.cuda.is_current_stream_capturing() and not st["closed"]:
            st["closed"] = True
            st["refused"] = st["refused"] or st["checks"] == 0
            logger.warning("K31HT_DRAFT_ARNORM CHECK rows=%d checks=%d mismatched=%d engaged=%d closed=capture", rows, st["checks"],
                           st["mismatched"], int(not st["refused"]))
        if st["refused"]:
            reason = f"rows {rows} refused by K31HT_DRAFT_ARNORM_CHECK"
        chk = not st["closed"] and not torch.cuda.is_current_stream_capturing()
    if reason is not None:
        _decline(reason)
        return None
    if chk:
        p0, res0 = partial.clone(), residual.clone()
    var = v3()
    grid_cap, lit = grid_plan(rows, _sm_count(partial.device), plane.world, gate, sleep)
    if lit:  # union ut2d (trtht draft v0.2): GRID2 takes rows above the SM count, V3 keeps rows <= SMs (each where measured)
        var = 0
    if var:
        out = plane.run(partial, kernel, conv.base_kernel[1], residual, norm.weight, norm.variance_epsilon, q,
                        gate=gate, sleep=sleep, grid_cap=grid_cap, var=var, out=out)
        if rows not in _ENGAGED3:
            _ENGAGED3.add(rows)
            logger.info("K31HT_DRAFT_ARNORM V3 ENGAGED at %d rows: k31ht_draft_arnorm3.cuh kVar %d (%s)", rows, var, V3_VARS[var])
    else:
        out = plane.run(partial, kernel, conv.base_kernel[1], residual, norm.weight, norm.variance_epsilon, q,
                        gate=gate, sleep=sleep, grid_cap=grid_cap, lit=lit, out=out)
    if chk:
        out = _check_site(k31ht_site, linear, p0, res0, out, residual, kernel, conv, norm, q, rows)
    if rows not in _ENGAGED:
        _ENGAGED.add(rows)
        logger.info("K31HT_DRAFT_ARNORM ENGAGED at %d rows (block %d, world %d, gate %d, sleep %d, grid %d, bound %d, band2 %s): one "
                    "fused kernel a site (form %s)", rows, q, plane.world, int(gate), int(sleep), grid_cap, max_rows,
                    "off" if band is None else "%d..%d" % band, "v3" if var else "lit" if lit else "v2")
    return out


@cache_once
def _sm_count(device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)
