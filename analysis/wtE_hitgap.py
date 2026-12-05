#!/usr/bin/env python3
"""端到端回放里「缓存命中」和「理想命中」的差是哪类请求贡献的。
  wtE_hitgap.py <run_dir>/wtE.json ...
每个请求的差 = shared_len（和同一棵树里之前请求的最长公共前缀，客户端算的理想值）− cached_tokens（服务端报的命中）。
按差的大小分桶，给出每桶的请求数和占总输入 token 的百分点（各桶加起来 = 理想命中率 − 实测命中率）。"""
import json, sys
B = [(0, 0, "差 = 0"), (1, 64, "1–64"), (65, 512, "65–512"), (513, 4096, "513–4096"), (4097, 16384, "4097–16384"), (16385, 10**9, "> 16384")]
for p in sys.argv[1:]:
    lv = json.load(open(p))["levels"][0]
    rq = [r for r in lv["requests"] if r.get("ok")]
    tot = sum(r["prompt_tokens"] for r in rq)
    hit = sum(r["cached_tokens"] for r in rq); ideal = sum(r["shared_len"] for r in rq)
    print(f"== {p.split('/')[-2]}  n={len(rq)}  hit={hit/tot:.4f} ideal={ideal/tot:.4f} gap={100*(ideal-hit)/tot:.2f}pp")
    neg = [r for r in rq if r["cached_tokens"] > r["shared_len"]]
    if neg: print(f"   cached > shared: {len(neg)} 个请求，共 {sum(r['cached_tokens']-r['shared_len'] for r in neg)} token（跨树命中，例如共同的 system prompt）")
    for lo, hi, name in B:
        s = [r for r in rq if lo <= r["shared_len"] - r["cached_tokens"] <= hi]
        g = sum(r["shared_len"] - r["cached_tokens"] for r in s)
        full = sum(1 for r in s if r["cached_tokens"] == 0 and r["shared_len"] > 0)
        print(f"   {name:>12}: {len(s):5d} 个请求 ({100*len(s)/len(rq):5.1f}%)  差 {g:9d} token = {100*g/tot:5.2f}pp  其中完全没命中 {full}")
    for ch in sorted({r.get("chain", "?") for r in rq}):
        s = [r for r in rq if r.get("chain", "?") == ch]
        g = sum(max(0, r["shared_len"] - r["cached_tokens"]) for r in s)
        print(f"   chain={ch:>6}: {len(s):5d} 个请求  输入 {sum(r['prompt_tokens'] for r in s)/tot*100:5.1f}%  差 {100*g/tot:5.2f}pp")
    k0 = [r for r in rq if r.get("k") == 0]; kn = [r for r in rq if r.get("k", 0) > 0]
    for name, s in (("k=0（每条链的第一个请求）", k0), ("k>0", kn)):
        g = sum(max(0, r["shared_len"] - r["cached_tokens"]) for r in s)
        print(f"   {name}: {len(s)} 个请求  差 {100*g/tot:5.2f}pp  平均差 {g/max(1,len(s)):.0f} token")
