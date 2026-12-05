#!/usr/bin/env python3
"""主机层容量扫描的表：按「底座 × ratio」列出各档每一次回放（不求均值，方便看重复和同节点对照）。
  wtE_cap.py <collE.txt> [棵数...]      默认 32 64 96 128"""
import re, sys
PAT = re.compile(r"== (\S+)/(\S+)-c(\d+) POINT_DONE\s+:: e2e c=\d+ n=(\d+) .*?tput=([\d.]+) .*?i50=([\d.]+) i90=([\d.]+) t50=([\d.]+) t90=([\d.]+) hit=([\d.]+)/([\d.]+) inflight=([\d.]+)")
ARMS = [("x3", 2, "x3-spf-rssm"), ("x3", 3, "g23-x3-hicr3"), ("x3", 4, "g24-x3-hicr4"), ("x3", 5, "g27-x3-hicr5"),
        ("x4", 2, "o2-x3-full"), ("x5", 2, "o5-x5"), ("x5", 4, "o7-x5-hicr4"), ("x5", 5, "o8-x5-hicr5"), ("x5", "4+chunk4k", "o10-x5-hicr4-chunk4k"),
        ("x5", "KV4+状态7", "o12-x5-kv4-m7"), ("x5", "KV2+状态6", "o13-x5-kv2-m6"), ("x5", "4+cap2", "o14-x5-hicr4-cap2"),
        ("x5", "KV6+状态4", "o18-x5-kv6-m4"), ("x5", "KV5+状态6", "o21-x5-kv5-m6"), ("x5", 6, "o22-x5-hicr6"),
        ("低并发 o3", 2, "o3-x3-abcd"), ("低并发 o6", 2, "o6-x5-abcd"), ("低并发 o9", 4, "o9-x5-abcd-hicr4")]
rows = {}
for line in open(sys.argv[1]):
    m = PAT.match(line)
    if m and ".failed" not in m.group(2):
        rows.setdefault((m.group(2), int(m.group(3))), []).append((m.group(1),) + tuple(float(x) for x in m.groups()[3:]))
for c in [int(x) for x in sys.argv[2:]] or [32, 64, 96, 128]:
    print(f"--- {c} 棵：底座 ratio | round | 吞吐 | 1/TPOT p50 / p90 | TTFT p50 / p90 | 命中 / 理想 | 在飞")
    for base, ratio, arm in ARMS:
        for r in sorted(rows.get((arm, c), [])):
            print(f"  {base:<8} {str(ratio):<10} {r[0]:<4} | {r[2]:>6.0f} | {r[3]:>5.1f} / {r[4]:>5.1f} | {r[5]:.2f} / {r[6]:>5.2f} | {r[7]:.3f} / {r[8]:.3f} | {r[9]:.1f}")
