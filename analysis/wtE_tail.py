#!/usr/bin/env python3
"""端到端回放每个点的长尾：TTFT p99 / 最大值、等了超过 60 s / 120 s 的请求数、请求耗时 p99，以及命中差的三类来源。
  wtE_tail.py <runs 目录>/wE*/<arm>-c<N>/wtE.json ...   （在集群上跑；只读 POINT_DONE 的点）
命中差（理想命中 − 实测命中，百分点）按每个请求少命中的 token 数分三类：≤ 512（模板 / 对齐）、513–16384（部分命中）、> 16384（整段前缀没命中）。"""
import json, os, sys
def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
print("round/arm-cN | n | TTFT p50 p90 p99 max | >60s >120s | e2e p99 | hit ideal | 差 pp: ≤512 513–16K >16K")
for p in sys.argv[1:]:
    d = os.path.dirname(p)
    if not os.path.exists(os.path.join(d, "POINT_DONE")):
        continue
    rq = [r for r in json.load(open(p))["levels"][0]["requests"] if r.get("ok")]
    if not rq:
        continue
    t = [r["ttft"] for r in rq]; e = [r["e2e"] for r in rq]; tot = sum(r["prompt_tokens"] for r in rq)
    gap = [max(0, r["shared_len"] - r["cached_tokens"]) for r in rq]
    b = [sum(g for g in gap if g <= 512), sum(g for g in gap if 512 < g <= 16384), sum(g for g in gap if g > 16384)]
    name = "/".join(d.split("/")[-2:])
    print(f"{name} | {len(rq)} | {q(t,.5):.2f} {q(t,.9):.1f} {q(t,.99):.0f} {max(t):.0f} | {sum(x > 60 for x in t)} {sum(x > 120 for x in t)} | {q(e,.99):.0f} | "
          f"{sum(r['cached_tokens'] for r in rq)/tot:.3f} {sum(r['shared_len'] for r in rq)/tot:.3f} | {100*b[0]/tot:.2f} {100*b[1]/tot:.2f} {100*b[2]/tot:.2f}")
