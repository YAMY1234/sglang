"""KdaFlow target verify: a dim-first conv window of q + 2 columns is bitwise the served window of 10.

The verify reads taps at window offset pending - 1 <= q - 1 (columns up to q + 1) and writes columns 0..q + 1, so
SGLANG_K31_KDA_CONV_DS_WINDOW = q + 2 should change nothing but the pool size. Chained verifies (pending 0, then
committed accept lengths 1..q) run on a W = 10 and a W = q + 2 window holding the same first q + 2 columns; outputs,
state, records and window columns 0..q + 1 must match bit for bit, and W = 10's columns q + 2.. must stay untouched.
A positive control changes column q + 1 of a pending-q slot and must change that request's output.

Landing: a P's standard conv wire landed by MambaPool.land_kda_conv_wire into W = 10 and W = q + 2 pools whose stale
windows differ, then the same chained verifies, compares the same tensors for the landed slots.

GPU (VR200 / GB300) with the served KdaFlow env words; run directly:
python test_kflow_conv_window_trim.py [n,..] [mx n,..] [landing n,..]
"""

import os
import sys
import time
import unittest

# Served decode KdaFlow words (HA-ES / HA-ESC decode role); flow.py reads them at import.
SERVED_KFLOW_ENV = {
    "SGLANG_K31_KDA_KFLOW": "1",
    "SGLANG_K31_KDA_KFLOW_BSUM_KX": "1",
    "SGLANG_K31_KDA_KFLOW_CONV_PF": "1",
    "SGLANG_K31_KDA_KFLOW_CONV_WPF": "1",
    "SGLANG_K31_KDA_KFLOW_CONV_X2": "1",
    "SGLANG_K31_KDA_KFLOW_EXIT_WAIT": "1",
    "SGLANG_K31_KDA_KFLOW_FB_FRAG": "1",
    "SGLANG_K31_KDA_KFLOW_FOLD_GUARD": "2",
    "SGLANG_K31_KDA_KFLOW_FOLD_TC": "1",
    "SGLANG_K31_KDA_KFLOW_FUSED_MAX_N": "26",
    "SGLANG_K31_KDA_KFLOW_FUSED_SWZ": "1",
    "SGLANG_K31_KDA_KFLOW_GDS": "1",
    "SGLANG_K31_KDA_KFLOW_GTAIL": "0",
    "SGLANG_K31_KDA_KFLOW_KEY_ROT": "1",
    "SGLANG_K31_KDA_KFLOW_ODD_DELAY": "5000",
    "SGLANG_K31_KDA_KFLOW_ODD_MAXODD": "1",
    "SGLANG_K31_KDA_KFLOW_ODD_MINCNT": "5",
    "SGLANG_K31_KDA_KFLOW_PAGE_SEG": "1",
    "SGLANG_K31_KDA_KFLOW_PEND_SEL": "15",
    "SGLANG_K31_KDA_KFLOW_PLOOP": "1",
    "SGLANG_K31_KDA_KFLOW_PLOOP_SITES": "6",
    "SGLANG_K31_KDA_KFLOW_PREP_CUT": "15",
    "SGLANG_K31_KDA_KFLOW_PREP_GR": "1",
    "SGLANG_K31_KDA_KFLOW_PREP_LAT": "3",
    "SGLANG_K31_KDA_KFLOW_PREP_SWZ": "1",
    "SGLANG_K31_KDA_KFLOW_PREP_X2": "1023",
    "SGLANG_K31_KDA_KFLOW_PRO_HOIST": "1",
    "SGLANG_K31_KDA_KFLOW_QO_FORM": "3",
    "SGLANG_K31_KDA_KFLOW_QO_GUARD": "1",
    "SGLANG_K31_KDA_KFLOW_REC_DIRECT": "1",
    "SGLANG_K31_KDA_KFLOW_ROLL": "239",
    "SGLANG_K31_KDA_KFLOW_SCAN_PF": "1",
    "SGLANG_K31_KDA_KFLOW_SCAN_RD": "1",
    "SGLANG_K31_KDA_KFLOW_SCAN_TC": "2",
    "SGLANG_K31_KDA_KFLOW_STAGE_LANES": "1",
    "SGLANG_K31_KDA_KFLOW_UNI": "1",
    "SGLANG_K31_KDA_KFLOW_W0OFF": "3",
}
for _k, _v in SERVED_KFLOW_ENV.items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

Q, HEADS, K = 6, 24, 128
DIM = HEADS * K
SERVED_W = 10
SLOTS = 129  # slot 0 = the null slot; requests use 1..128
STEPS = 4  # step 0 at pending 0 (admission), then committed accept lengths


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _same(a, b):
    return bool(torch.equal(_bits(a), _bits(b)))


def _weights(dev, g):
    r = lambda *s, dt=torch.float32: torch.randn(*s, generator=g, device=dev, dtype=torch.float32).to(dt)
    return dict(
        conv_weights=r(3 * DIM, 4) * 0.3,
        A_log=torch.log(torch.rand(HEADS, generator=g, device=dev) * 15 + 1),
        dt_bias=r(DIM) * 0.5,
        f_b_weight=r(DIM, K, dt=torch.bfloat16) * 0.05,
        norm_weight=1 + 0.1 * r(K),
        norm_eps=1e-5,
        lower_bound=-5.0,
    )


class _Arm:
    """One window width's caches and its KfpVerify (own records, accepted and staged buffers)."""

    def __init__(self, w, conv, state, weights, dev):
        from sglang.kernels.ops.attention.linear.kda_flow.verify import KfpVerify, allocate_kfp_records

        self.w = w
        self.conv = conv
        self.state = state
        self.records = allocate_kfp_records(SLOTS, HEADS, Q, dev)
        for t in self.records:
            t.zero_()
        self.core = KfpVerify(q=Q, records=self.records, **weights)

    def run(self, ops, idx, pending, mx):
        common = dict(x=ops["x"], gate=ops["gate"], f_a=ops["f_a"], beta=ops["beta"], conv=self.conv, state=self.state,
                      cache_indices=idx, pending=pending)
        rows = ops["x"].shape[0]
        if not mx:
            out = torch.zeros((rows, DIM), dtype=torch.bfloat16, device=idx.device)
            self.core.run(out=out, **common)
            return (out,)
        sf_rows, sf_cols = -(-rows // 128) * 128, -(-(DIM // 32) // 4) * 4
        buf = (torch.zeros((rows, DIM), dtype=torch.uint8, device=idx.device),
               torch.zeros((sf_rows * sf_cols,), dtype=torch.uint8, device=idx.device))
        staged = self.core.run(mx=buf, **common)
        return (staged.clone(), *buf)


def check(n, mx=False, seed=0, w_small=Q + 2, log=print):
    """Chained verifies of n requests on W = 10 and W = w_small; returns a list of failure strings (empty = bitwise)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1000 * seed + n)
    weights = _weights(dev, g)
    conv10 = torch.randn((SLOTS, 3 * DIM, SERVED_W), generator=g, device=dev).to(torch.bfloat16)
    tail0 = conv10[:, :, w_small:].clone()
    state = torch.randn((SLOTS, HEADS, K, K), generator=g, device=dev) * 0.05
    big = _Arm(SERVED_W, conv10, state.clone(), weights, dev)
    small = _Arm(w_small, conv10[:, :, :w_small].contiguous(), state.clone(), weights, dev)
    perm = torch.randperm(SLOTS - 1, generator=g, device=dev)[:n].to(torch.int32) + 1
    idx = perm.contiguous()
    pending = torch.zeros(SLOTS + 1, dtype=torch.int32, device=dev)
    fails = []
    rows = n * Q
    t0 = time.time()
    for step in range(STEPS + 1):
        control = step == STEPS
        y = torch.randn((rows, 12288 + 2 * K), generator=g, device=dev).to(torch.bfloat16)
        ops = dict(x=y[:, :9216], gate=y[:, 9216:12288], f_a=y[:, 12288:12288 + K], beta=y[:, 12288 + K:12288 + K + HEADS])
        if step:
            acc = torch.randint(1, Q + 1, (n,), generator=g, device=dev, dtype=torch.int32)
            acc[0] = Q  # one request reads the last needed column (q + 1)
            if n > 2:
                acc[1] = 0  # and one at pending 0
            pending[idx.long()] = acc
        if control:
            # Positive control: column q + 1 of request 0's slot (pending q reads it) differs in the small arm only.
            s = int(idx[0])
            small.conv[s, :, w_small - 1] += 1.0
        a = big.run(ops, idx, pending, mx)
        b = small.run(ops, idx, pending, mx)
        torch.cuda.synchronize()
        if control:
            r0 = slice(0, Q)
            moved = not _same(a[0][r0], b[0][r0])
            rest = _same(a[0][Q:], b[0][Q:])
            log(f"  n={n} mx={mx} control: request 0 output moved={moved}, other requests equal={rest}")
            if not moved:
                fails.append(f"n={n} mx={mx}: positive control did not change request 0 (column {w_small - 1} unread?)")
            if not rest:
                fails.append(f"n={n} mx={mx}: positive control changed other requests")
            break
        names = ["out"] if not mx else ["staged", "mx_bytes", "mx_scales"]
        for name, u, v in zip(names, a, b):
            if not _same(u, v):
                fails.append(f"n={n} mx={mx} step={step}: {name} differs")
        if not _same(big.state, small.state):
            fails.append(f"n={n} mx={mx} step={step}: state differs")
        for name, u, v in zip(("corr", "kg"), big.records, small.records):
            if not _same(u, v):
                fails.append(f"n={n} mx={mx} step={step}: records {name} differ")
        if not _same(big.conv[:, :, :w_small], small.conv):
            fails.append(f"n={n} mx={mx} step={step}: window columns 0..{w_small - 1} differ")
        if not _same(big.conv[:, :, w_small:], tail0):
            fails.append(f"n={n} mx={mx} step={step}: W=10 columns {w_small}.. were written")
        nz = int((a[0].float().abs().sum() > 0).item())
        log(f"  n={n} mx={mx} step={step} pend={pending[idx.long()][:4].tolist()} out_nonzero={nz} fails={len(fails)}")
    log(f"  n={n} mx={mx}: {'OK' if not fails else 'FAIL'} in {time.time() - t0:.1f}s")
    return fails


def _pool(w):
    """The decode MambaPool of the served KDA layout at window w: 2 layers, 24 heads a rank, KdaFlow, std conv wire."""
    from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape, Mamba2StateDType
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.memory_pool import MambaPool

    with envs.SGLANG_K31_KDA_KFLOW.override(True), envs.SGLANG_K31_KDA_CONV_DS_WINDOW.override(
        w
    ), envs.SGLANG_K31_KDA_CONV_STD_WIRE.override(True), envs.SGLANG_OPT_KDA_PENDING_FOLD.override(True):
        params = KimiLinearCacheParams(
            dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
            layers=[0, 1],
            shape=KimiLinearStateShape.create(tp_world_size=4, num_heads=4 * HEADS, head_dim=K, conv_kernel_size=4),
        )
        return MambaPool(size=SLOTS - 1, spec_state_size=SLOTS - 1, cache_params=params, mamba_layer_ids=[0, 1],
                         device="cuda", speculative_num_draft_tokens=Q, enable_linear_replayssm_spec=True,
                         linear_replayssm_cache_len=8)


def check_landing(n, mx=False, seed=0, w_small=Q + 2, control=False, log=print):
    """A P's standard conv wire landed (MambaPool.land_kda_conv_wire) into a W = 10 and a W = w_small pool whose windows
    and pending rows hold different stale values of a finished owner; admission resets pending, then chained verifies.
    Returns failure strings (empty = bitwise). control: tap 2 of request 0's wire differs in the small pool only."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7000 + 1000 * seed + n)
    weights = _weights(dev, g)
    idx = (torch.randperm(SLOTS - 1, generator=g, device=dev)[:n] + 1).to(torch.int32)
    s64 = idx.long()
    state0 = torch.randn((SLOTS, HEADS, K, K), generator=g, device=dev) * 0.05
    wire = torch.randn((2, SLOTS, 3, 3 * DIM), generator=g, device=dev).to(torch.bfloat16)
    pools, arms, tails, fails = {}, {}, {}, []
    for w in (SERVED_W, w_small):
        pool = pools[w] = _pool(w)
        mc = pool.mamba_cache
        assert tuple(mc.conv[0].shape) == (2, SLOTS, 3 * DIM, w), mc.conv[0].shape
        for conv in mc.conv:  # stale window of a finished owner
            conv.copy_(torch.randn(conv.shape, generator=g, device=dev).to(conv.dtype))
        pool.kda_fold_pending.copy_(torch.randint(1, Q + 1, pool.kda_fold_pending.shape, generator=g, device=dev,
                                                  dtype=torch.int32))
        mc.temporal[0].copy_(state0)
        pool.reset_kda_pending(idx)  # admission of a fresh slot (side stream)
        torch.cuda.synchronize()
        pool.kda_conv_wire[0].copy_(wire)  # the P's transfer into the landing buffer
        if control and w == w_small:
            pool.kda_conv_wire[0][0, int(idx[0]), 2] += 1.0
        pool.land_kda_conv_wire(idx)
        torch.cuda.synchronize()
        landed = mc.conv[0][:, s64, :, :3]
        if not _same(landed, pool.kda_conv_wire[0][:, s64].transpose(-1, -2)):
            fails.append(f"n={n} W={w}: landed columns 0..2 != wire")
        if int(pool.kda_fold_pending[s64].abs().sum().item()):
            fails.append(f"n={n} W={w}: pending not reset at admission")
        tails[w] = mc.conv[0][0, s64, :, w_small:].clone()
        arms[w] = _Arm(w, mc.conv[0][0], mc.temporal[0], weights, dev)
    big, small = arms[SERVED_W], arms[w_small]
    rows = n * Q
    for step in range(1 if control else STEPS):
        y = torch.randn((rows, 12288 + 2 * K), generator=g, device=dev).to(torch.bfloat16)
        ops = dict(x=y[:, :9216], gate=y[:, 9216:12288], f_a=y[:, 12288:12288 + K], beta=y[:, 12288 + K:12288 + K + HEADS])
        if step:
            acc = torch.randint(1, Q + 1, (n,), generator=g, device=dev, dtype=torch.int32)
            acc[0] = Q
            for pool in pools.values():
                pool.kda_fold_pending[s64] = acc
        a = big.run(ops, idx, pools[SERVED_W].kda_fold_pending, mx)
        b = small.run(ops, idx, pools[w_small].kda_fold_pending, mx)
        torch.cuda.synchronize()
        if control:
            moved, rest = not _same(a[0][:Q], b[0][:Q]), _same(a[0][Q:], b[0][Q:])
            log(f"  landing n={n} mx={mx} control: request 0 output moved={moved}, other requests equal={rest}")
            if not moved or not rest:
                fails.append(f"landing n={n} mx={mx}: control moved={moved} rest_equal={rest}")
            break
        for name, u, v in zip(["out"] if not mx else ["staged", "mx_bytes", "mx_scales"], a, b):
            if not _same(u, v):
                fails.append(f"landing n={n} mx={mx} step={step}: {name} differs")
        if not _same(big.state[s64], small.state[s64]):
            fails.append(f"landing n={n} mx={mx} step={step}: state differs")
        for name, u, v in zip(("corr", "kg"), big.records, small.records):
            if not _same(u[s64], v[s64]):
                fails.append(f"landing n={n} mx={mx} step={step}: records {name} differ")
        if not _same(big.conv[s64, :, :w_small], small.conv[s64]):
            fails.append(f"landing n={n} mx={mx} step={step}: window columns 0..{w_small - 1} differ")
        if not _same(big.conv[s64, :, w_small:], tails[SERVED_W]):
            fails.append(f"landing n={n} mx={mx} step={step}: W=10 columns {w_small}.. were written")
        log(f"  landing n={n} mx={mx} step={step} pend={pools[w_small].kda_fold_pending[s64][:4].tolist()} fails={len(fails)}")
    log(f"  landing n={n} mx={mx}{' control' if control else ''}: {'OK' if not fails else 'FAIL'}")
    return fails


class TestKflowConvWindowTrim(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10, "needs sm_100+")
    def test_window_q_plus_2_is_bitwise_served(self):
        fails = []
        for n in (1, 26, 27, 120):
            fails += check(n)
        fails += check(120, mx=True)
        self.assertEqual(fails, [])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10, "needs sm_100+")
    def test_landing_into_window_q_plus_2(self):
        fails = []
        for n in (1, 27, 120):
            fails += check_landing(n) + check_landing(n, control=True)
        fails += check_landing(120, mx=True)
        self.assertEqual(fails, [])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        bf = [int(v) for v in sys.argv[1].split(",") if v]
        mxs = [int(v) for v in sys.argv[2].split(",") if v] if len(sys.argv) > 2 else []
        print(f"device {torch.cuda.get_device_name()} sm{torch.cuda.get_device_capability()} q={Q} W {SERVED_W} vs {Q + 2}",
              flush=True)
        allf = []
        for n in bf:
            allf += check(n)
        for n in mxs:
            allf += check(n, mx=True)
        lands = [int(v) for v in sys.argv[3].split(",") if v] if len(sys.argv) > 3 else []
        for n in lands:
            allf += check_landing(n) + check_landing(n, control=True) + check_landing(n, mx=True)
        for f in allf:
            print("FAIL", f)
        print("ALL OK" if not allf else f"FAILED {len(allf)}", flush=True)
        sys.exit(1 if allf else 0)
    unittest.main()
