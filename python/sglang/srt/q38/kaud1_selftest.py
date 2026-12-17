# SPDX-License-Identifier: Apache-2.0
"""KAUD1 rung-0 selftest (one GPU): every stamped kernel compiles, gives the same output bits stamped and unstamped,
and leaves ordered stamps (entry <= after-wait <= end) in its ring slot. Also times the QKV split-K GEMM
(4, 3584, 2560) at ab_stages 6 (served) and 10 (all K tiles resident) in a PDL chain inside one CUDA graph.

usage: SGLANG_KAUD1_STAMP=<dir> python3 -m sglang.srt.q38.kaud1_selftest OUT.json
       or MB_PREFLIGHT='sglang.srt.q38.kaud1_selftest:run()' (checks only, no timing)."""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np
import torch

from sglang.srt.q38 import kaud1_stamp as ka

DEV = "cuda"


def _ring_check(name: str, launches: int) -> dict:
    """Counters and stamp order of site `name` after `launches` stamped launches."""
    sid, ctas = ka._sites[name]
    ring, ctr = ka._bufs[torch.cuda.current_device()]
    torch.cuda.synchronize()
    c = ctr[sid].cpu().numpy()
    r = ring[sid].cpu().numpy().view(np.uint32).astype(np.int64)
    used = c[:, 0] > 0
    n_cta = int(used.sum())
    slot = (int(c[used, 0].max()) - 1) % ka.SLOTS
    w = r[slot, used]
    d_wait = (w[:, 2] - w[:, 0]) % (1 << 32)
    d_end = (w[:, 3] - w[:, 0]) % (1 << 32)
    roles = [j for j in range(ka.ROLES) if c[:, j].any()]
    ok = bool(n_cta > 0 and (c[used][:, roles] == launches).all() and (w[:, 0] != 0).all() and (d_end < 10**8).all())
    return {"site": sid, "ctas_declared": ctas, "ctas_stamped": n_cta, "roles": roles,
            "ctr": sorted(set(c[used][:, roles].ravel().tolist())),
            "wait_after_entry_ns_med": float(np.median(d_wait)) if d_wait.max() < 10**8 else -1,
            "end_after_entry_ns_med": float(np.median(d_end)), "end_after_entry_ns_max": int(d_end.max()),
            "smids": len(set(w[:, 4].tolist())), "ok": ok}


def _toggle(on: bool) -> None:
    ka.ON = on


def t_dense(out: dict) -> None:
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk as sk
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk_pub as pub

    g = torch.Generator(device=DEV).manual_seed(1)
    for (n, k), tac in (((3584, 2560), (64, 8, 2, 6)), ((3584, 2560), (64, 8, 2, 10)), ((2560, 2560), (64, 8, 2, 10)),
                        ((640, 2560), (64, 8, 4, 11))):
        t = sk.SplitKTactic(*tac)
        x = torch.randn(4, k, device=DEV, dtype=torch.bfloat16, generator=g)
        w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
        o_s = torch.empty(4, n, device=DEV, dtype=torch.bfloat16)
        o_u = torch.empty_like(o_s)
        _toggle(True)
        for _ in range(3):
            sk.run_splitk_dense(x, w.T, None, o_s, True, t)
        _toggle(False)
        sk.run_splitk_dense(x, w.T, None, o_u, True, t)
        _toggle(True)
        ref = (x.float() @ w.float().T)
        name = sk._ka_args(x, w.T, t)["ka_name"]
        out[f"dense_{n}x{k}_{tac}"] = {"bitwise": bool(torch.equal(o_s, o_u)),
                                       "max_err_vs_fp32": float((o_s.float() - ref).abs().max()),
                                       **_ring_check(name, 3)}
    # publish GEMM (GDN out / QSA o_proj shape): peers are local tensors here
    t = sk.SplitKTactic(64, 8, 2, 6)
    x = torch.randn(4, 1536, device=DEV, dtype=torch.bfloat16, generator=g)
    w = torch.randn(2560, 1536, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    o_s, o_u = torch.empty(4, 2560, device=DEV, dtype=torch.bfloat16), torch.empty(4, 2560, device=DEV,
                                                                                    dtype=torch.bfloat16)
    peers = [torch.empty_like(o_s) for _ in range(3)]
    _toggle(True)
    for _ in range(2):
        pub.run_splitk_dense_pub(x, w.T, o_s, True, t, peers)
    _toggle(False)
    o_ref = torch.empty_like(o_s)
    pub.run_splitk_dense_pub(x, w.T, o_u, True, t, [torch.empty_like(o_s) for _ in range(3)])
    sk.run_splitk_dense(x, w.T, None, o_ref, True, t)
    _toggle(True)
    out["pub_2560x1536"] = {"bitwise": bool(torch.equal(o_s, o_u) and torch.equal(o_s, o_ref)),
                            "peers_eq": all(bool(torch.equal(p, o_s)) for p in peers),
                            **_ring_check(pub._ka_pub(x, w.T, t)["ka_name"], 2)}


def t_mtp(out: dict) -> None:
    from sglang.kernels.ops.speculative import q38_mtp_input_fused as mi

    g = torch.Generator(device=DEV).manual_seed(2)
    H = mi.H
    emb = torch.randn(4, H, device=DEV, dtype=torch.bfloat16, generator=g)
    hid = torch.randn(4, 4 * H, device=DEV, dtype=torch.bfloat16, generator=g)
    w_ne = torch.randn(H, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    w_nh = torch.randn(4 * H, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    w_e = torch.randn(H, H, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    w_h = torch.randn(H, H, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    _toggle(True)
    mi._compile_mma.cache_clear()
    for _ in range(2):
        o_s = mi.fused_input(emb, hid, w_ne, w_nh, w_e, w_h, 1e-6, 1e-6, impl="mma")
    _toggle(False)
    mi._compile_mma.cache_clear()
    o_u = mi.fused_input(emb, hid, w_ne, w_nh, w_e, w_h, 1e-6, 1e-6, impl="mma")
    _toggle(True)
    mi._compile_mma.cache_clear()
    out["mtpin_t4"] = {"bitwise": bool(torch.equal(o_s, o_u)), **_ring_check("mtpin_t4", 2)}


def t_pool(out: dict) -> None:
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as pd

    g = torch.Generator(device=DEV).manual_seed(3)
    rows, qh, ib, ratio, seq = 4, 6, 512, 4, 40000
    slots = seq + 64
    q = torch.randn(rows, qh * 256, device=DEV, dtype=torch.bfloat16, generator=g)
    k_cache = (torch.randn(slots, 1, 256, device=DEV, generator=g) * 0.5).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(slots, 1, 256, device=DEV, generator=g) * 0.5).to(torch.float8_e4m3fn)
    req_to_token = torch.arange(1, seq + 1, device=DEV, dtype=torch.int32).view(1, seq)
    row_requests = torch.zeros(rows, device=DEV, dtype=torch.int32)
    qpos = torch.arange(seq - rows, seq, device=DEV, dtype=torch.int32)
    seqlens = torch.full((rows,), seq, device=DEV, dtype=torch.int32)
    bi = torch.stack([torch.randperm((seq - 8) // ratio, device=DEV, generator=g)[:ib].sort().values
                      for _ in range(rows)]).to(torch.int32).contiguous()
    loc = (qpos + 1).to(torch.int64)
    gate = torch.randn(rows, qh, 256, device=DEV, dtype=torch.bfloat16, generator=g)
    args = (q, k_cache, v_cache, req_to_token, row_requests, bi, seqlens, qpos, loc, 0.0625)
    n_splits, _ = pd.plan(rows, 1, ib * ratio + ratio - 1)

    def run():
        return pd.sparse_decode_e4m3(*args, ratio=ratio, gate=gate, pdl=True).clone()

    _toggle(True)
    pd._compiled_splitk.cache_clear()
    pd._compiled_merge.cache_clear()
    for _ in range(2):
        o_s = run()
    _toggle(False)
    pd._compiled_splitk.cache_clear()
    pd._compiled_merge.cache_clear()
    o_u = run()
    _toggle(True)
    pd._compiled_splitk.cache_clear()
    pd._compiled_merge.cache_clear()
    out["pool"] = {"n_splits": n_splits, "bitwise": bool(torch.equal(o_s, o_u)),
                   "finite": bool(torch.isfinite(o_s.float()).all()),
                   "splitk": _ring_check(f"poolsk_r4_s{n_splits}_bi", 2),
                   "merge": _ring_check(f"merge_r4_s{n_splits}", 2)}


def t_topk(out: dict) -> None:
    from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as tk

    g = torch.Generator(device=DEV).manual_seed(4)
    rows, width, ratio, btop = 4, 10240, 4, 512
    scores = torch.randn(rows, width, device=DEV, generator=g)
    ends = torch.full((rows,), width - 16, device=DEV, dtype=torch.int32)
    qpos = torch.arange(width * ratio - 70, width * ratio - 66, device=DEV, dtype=torch.int64)
    slen = (qpos + 1).to(torch.int64)

    def run():
        ti = torch.full((rows, btop), -7, device=DEV, dtype=torch.int32)
        sel = tk.launch(scores, ends, qpos, slen, ti, ratio, btop * ratio)
        return ti, sel.clone()

    _toggle(True)
    tk._COMPILED.clear()
    for _ in range(2):
        ti_s, sel_s = run()
    _toggle(False)
    tk._COMPILED.clear()
    ti_u, sel_u = run()
    _toggle(True)
    tk._COMPILED.clear()
    name = f"topk_c{tk.cluster_size(rows)}_cls0_w{width}"
    out["topk"] = {"bitwise": bool(torch.equal(ti_s, ti_u) and torch.equal(sel_s, sel_u)), **_ring_check(name, 2)}


def t_time(out: dict) -> None:
    """QKV GEMM S6 vs S10 (unstamped): 64 PDL-chained launches in one graph, median of 15 replays, us/launch."""
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk as sk

    _toggle(False)
    g = torch.Generator(device=DEV).manual_seed(5)
    res = {}
    for (n, k) in ((3584, 2560), (2560, 2560)):
        x = torch.randn(4, k, device=DEV, dtype=torch.bfloat16, generator=g)
        w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
        o = torch.empty(4, n, device=DEV, dtype=torch.bfloat16)
        for st in (6, 10, 6, 10):
            t = sk.SplitKTactic(64, 8, 2, st)
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                for _ in range(3):
                    sk.run_splitk_dense(x, w.T, None, o, True, t)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=s):
                    for _ in range(64):
                        sk.run_splitk_dense(x, w.T, None, o, True, t)
            torch.cuda.synchronize()
            ts = []
            for _ in range(15):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                gr.replay()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000 / 64)
            res.setdefault(f"{n}x{k}_s{st}", []).append(round(float(np.median(ts)), 3))
    _toggle(True)
    out["time_us_per_launch"] = res


def run(path: str = "", timing: bool = False) -> dict:
    assert ka.ON, "set SGLANG_KAUD1_STAMP"
    ka.alloc()
    out: dict = {}
    for f in (t_dense, t_mtp, t_pool, t_topk) + ((t_time,) if timing else ()):
        try:
            f(out)
        except Exception:
            out[f.__name__ + "_error"] = traceback.format_exc()[-2000:]
    out["sites"] = {k: list(v) for k, v in ka._sites.items()}
    bad = [k for k, v in out.items() if k.endswith("_error") or (isinstance(v, dict) and (
        v.get("bitwise") is False or v.get("ok") is False or any(isinstance(x, dict) and x.get("ok") is False
                                                                for x in v.values())))]
    out["PASS"] = not bad
    out["bad"] = bad
    if path:
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
    print("KAUD1_SELFTEST", "PASS" if not bad else f"FAIL {bad}", flush=True)
    if not path:
        assert not bad, json.dumps({k: out[k] for k in bad})[:1500]
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "", timing=True)
