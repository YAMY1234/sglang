#!/usr/bin/env python3
"""nsys 的 sqlite 导出 → decode 阶段每轮（一次主模型 forward）的 GPU 时间分解：
  nsys_decode_breakdown.py <x.sqlite> [--win 1.5] [--skip 0.1] [--gdn-layers 48] [--phase decode|prefill]
decode 窗口 = 最后一个 prefill 专用 kernel 结束后 skip 秒起、长 win 秒（microbench 是先 prefill 再 decode）。
prefill 窗口 = 最长的一段连续 prefill（从第一个到最后一个 prefill 专用 kernel）。
轮数 = decode 的 GDN 状态更新 kernel 次数 / GDN 层数。输出每轮毫秒数：墙钟、kernel 合计、空闲，以及按类别的分解。"""
import argparse, sqlite3, re
from collections import defaultdict

GROUPS = [
    ("fp8 GEMM (deep_gemm)", r"deep_gemm|sm90_fp8_gemm"),
    ("W4A16 GEMM (marlin)", r"[Mm]arlin"),
    ("tiny bf16 GEMV (hopper_bf16_tiny_gemv)", r"hopper_bf16_tiny_gemv"),
    ("lm_head bf16 GEMM (nvjet 512x8)", r"nvjet_sm90_tst_512x8"),
    ("other bf16 GEMM (cuBLAS nvjet/splitK)", r"nvjet|splitKreduce|cublas|gemm"),
    ("attention (FA3)", r"flash::|FlashAttn|prepare_varlen"),
    ("act quant (per_token_group_quant)", r"per_token_group_quant"),
    ("norm (rmsnorm/layer_norm)", r"rmsnorm|RMSNorm|layer_norm"),
    ("GDN decode (delta rule/conv/gating)", r"delta_rule|DeltaRule|conv1d|gdn_|qkvzba|sigmoid|_recon_kernel|l2norm|gating"),
    ("MLP act (act_and_mul)", r"act_and_mul"),
    ("sampling / softmax / topk", r"sampling|SoftMax|softmax|topk|TopK|argmax|multinomial|sort|radix"),
    ("copy / index / elementwise", r"copy|index|elementwise|fill|cat|gather|scatter|where|arange|BinaryFunctor|UnaryFunctor|launch_clamp|reduce|memcpy|memset"),
]
PREFILL_ONLY = r"DeltaRulePrefill|gdn_prefill|MNPrecompute|TPrecompute|_causal_conv1d_fwd_kernel"
DECODE_GDN = "fused_sigmoid_gating_delta_rul"   # shortName 会被截断，按前缀匹配


def short(n):
    n = re.sub(r"^void ", "", n)
    m = re.match(r"(cutlass::device_kernel<)?([A-Za-z_0-9:]+)", n)
    head = n[:70]
    tile = re.search(r"\(unsigned int\)1, \(unsigned int\)(\d+), \(unsigned int\)(\d+)", n)
    return head + (f" [tile {tile.group(1)}x{tile.group(2)}]" if tile else "")


def group_of(name):
    for g, pat in GROUPS:
        if re.search(pat, name):
            return g
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db"); ap.add_argument("--win", type=float, default=1.5); ap.add_argument("--skip", type=float, default=0.1)
    ap.add_argument("--gdn-layers", type=int, default=48); ap.add_argument("--phase", default="decode"); ap.add_argument("--top", type=int, default=14)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    rows = con.execute("SELECT k.start, k.end, COALESCE(d.value, s.value) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id LEFT JOIN StringIds d ON k.demangledName = d.id ORDER BY k.start").fetchall()
    mem = con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
    pre = [(s, e) for s, e, n in rows if re.search(PREFILL_ONLY, n)]
    if a.phase == "decode":
        t0 = (pre[-1][1] if pre else rows[0][0]) + int(a.skip * 1e9); t1 = min(t0 + int(a.win * 1e9), rows[-1][1])
    else:
        # 最长的一段 prefill：相邻 prefill 专用 kernel 间隔 < 50 ms 算同一段
        segs, cur = [], [pre[0][0], pre[0][1]]
        for s, e in pre[1:]:
            if s - cur[1] < 50e6: cur[1] = e
            else: segs.append(cur); cur = [s, e]
        segs.append(cur); t0, t1 = max(segs, key=lambda x: x[1] - x[0])
    sel = [(s, e, n) for s, e, n in rows if s >= t0 and e <= t1]
    wall = (t1 - t0) / 1e9
    busy = sum(e - s for s, e, _ in sel) / 1e9
    memt = sum(e - s for s, e in mem if s >= t0 and e <= t1) / 1e9
    # 并集时间（kernel 可能有重叠）
    union, cur_e = 0, t0
    for s, e, _ in sel:
        if e > cur_e:
            union += e - max(s, cur_e); cur_e = e
    union /= 1e9
    byg, byk, cnt = defaultdict(float), defaultdict(float), defaultdict(int)
    for s, e, n in sel:
        byg[group_of(n)] += (e - s) / 1e9; byk[n] += (e - s) / 1e9; cnt[n] += 1
    # 墙钟归属：多个 stream 上的 kernel 重叠时（例如 GDN 的 in_proj_ba 在 alt stream 上和 qkvz 的 FP8 GEMM 并发），
    # 每一小段时间按当时在跑的 kernel 数平分。各组之和 = kernel 并集时间，这才是「去掉它能省多少墙钟」的上限。
    ev = []
    for i, (s, e, n) in enumerate(sel):
        ev.append((s, 1, i)); ev.append((e, 0, i))
    ev.sort()
    active, last, wall_g = set(), None, defaultdict(float)
    for t, kind, i in ev:
        if active and t > last:
            share = (t - last) / len(active) / 1e9
            for j in active:
                wall_g[group_of(sel[j][2])] += share
        last = t
        if kind: active.add(i)
        else: active.discard(i)
    rounds = sum(c for n, c in cnt.items() if DECODE_GDN in n) / a.gdn_layers if a.phase == "decode" else 0
    print(f"phase={a.phase} window={wall:.3f}s kernels={len(sel)} kernel_sum={busy:.3f}s kernel_union={union:.3f}s ({union/wall:.1%} of wall) memcpy={memt*1e3:.1f}ms")
    if rounds:
        print(f"rounds={rounds:.1f}  per round: wall {wall/rounds*1e3:.2f} ms, kernel union {union/rounds*1e3:.2f} ms, idle {(wall-union)/rounds*1e3:.2f} ms, kernel launches {len(sel)/rounds:.0f}")
    div = rounds if rounds else 1.0
    unit = "ms/round" if rounds else "s"
    scale = 1e3 if rounds else 1.0
    print(f"-- by group ({unit}: kernel sum | wall-attributed, overlap split evenly)")
    for g, t in sorted(byg.items(), key=lambda x: -x[1]):
        print(f"  {t/div*scale:8.3f}  {wall_g[g]/div*scale:8.3f}  {g}")
    print(f"-- top kernels ({unit}, launches per round, avg us)")
    for n, t in sorted(byk.items(), key=lambda x: -x[1])[: a.top]:
        print(f"  {t/div*scale:8.3f}  {cnt[n]/div:7.1f}  {t/cnt[n]*1e6:8.1f}  {group_of(n)[:18]:18s}  {short(n)}")


main()
