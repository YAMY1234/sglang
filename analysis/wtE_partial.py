#!/usr/bin/env python3
"""把端到端回放里「部分命中」（差 = shared_len − cached_tokens 落在 513–16384）拆成机制。
  wtE_partial.py <trees.json.gz> <run_dir>/wtE.json ...
每个请求找同一次 play（tree, lane, pass）里更早发出、和它块级公共前缀最长的请求 src（含 primer）：
  inflight : 所有能给到 ≥ shared−512 的 src 在 r 发出时都还没出首 token（前缀还在 prefill，机制 2）
  lag      : src 是同一条链的上一轮，且 src 自己是部分命中、只用一个 chunk 算完（分叉点顶掉了它的 prompt 末尾 checkpoint，机制 1 的下一轮）
  fork     : r 和 src 的公共前缀停在 src 的 prompt 中间（只能从 src 在分叉点之前的 checkpoint 起算，机制 1 的分叉首轮）
  other    : 其余
CHUNK = 8192（x3/x5 的 chunked_prefill_size）。"""
import gzip, json, sys
from collections import defaultdict

CHUNK, BLK = 8192, 64


def r_post(cuts, x):
    return x - sum(max(0, min(b, x) - a) for a, b in cuts if a < x)


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    tf = json.load(gzip.open(sys.argv[1]))
    trees = {t["ti"]: {r["k"]: r for r in t["reqs"]} for t in tf["trees"]}
    for p in sys.argv[2:]:
        lv = json.load(open(p))["levels"][0]
        rows = [dict(r, primer=False) for r in lv["requests"]]
        groups = defaultdict(list)
        for r in rows:
            groups[(r["tree"], r["lane"], r["pass"])].append(r)
        # primer 没有 lane/pass：归到同一棵树、带 primer、第一个请求在它之后最早发出的 play
        for q in lv["primers"]:
            cand = [(min(r["t_send"] for r in groups[(x["tree"], x["lane"], x["pass"])]), x) for x in lv["plays"]
                    if x["tree"] == q["tree"] and x["primers"] and groups.get((x["tree"], x["lane"], x["pass"]))]
            cand = [c for c in cand if c[0] >= q["t_send"]]
            if cand:
                x = min(cand, key=lambda c: c[0])[1]
                groups[(x["tree"], x["lane"], x["pass"])].append(dict(q, chain="?", primer=True))
        tot = sum(r["prompt_tokens"] for r in rows if r.get("ok"))
        acc = defaultdict(lambda: [0, 0, 0])  # cls -> [n, gap tokens, recoverable tokens]
        for key, rs in groups.items():
            T = trees[key[0]]
            rs.sort(key=lambda r: r["t_send"])
            for i, r in enumerate(rs):
                if r["primer"] or not r.get("ok"):
                    continue
                g = r["shared_len"] - (r["cached_tokens"] or 0)
                if not 513 <= g <= 16384:
                    continue
                me = T[r["k"]]
                srcs = []
                for s in rs[:i]:
                    if not s.get("ok"):
                        continue
                    S = T[s["k"]]
                    m = lcp(me["h"], S["h"])
                    L = r_post(me["cuts"], min(m * BLK, me["in_trace"]))
                    srcs.append((L, s, S))
                good = [x for x in srcs if x[0] >= r["shared_len"] - 512]
                done = [x for x in good if x[1]["t_send"] + x[1]["ttft"] <= r["t_send"]]
                if good and not done:
                    cls, rec = "inflight", g
                    # 子类：在跑的来源会不会在 r 的公共前缀里留下 checkpoint（prompt 末尾或它自己的分叉点）
                    L, s, S = max(good, key=lambda x: x[0])
                    rc = r["cached_tokens"] or 0
                    if L >= s["prompt_tokens"] - BLK:
                        sub = "inflight 来源末尾在公共前缀内"
                    elif L >= s["shared_len"] // BLK * BLK >= rc + 1024:
                        sub = "inflight 来源分叉点在公共前缀内"
                    else:
                        sub = "inflight 公共前缀停在来源新算的部分中间"
                    acc[sub][0] += 1; acc[sub][1] += g
                elif done:
                    L, s, S = max(done, key=lambda x: (x[0], x[1]["t_send"]))
                    sp, sc = s["prompt_tokens"], s["cached_tokens"] or 0
                    s_branched = s["shared_len"] - sc >= BLK and sp - sc <= CHUNK
                    if (not s["primer"] and s.get("chain") == r.get("chain") and s_branched
                            and L >= sp - BLK):
                        cls = "lag"
                        rec = g - (r["shared_len"] - min(r["shared_len"], sp // BLK * BLK))
                    elif L < sp - BLK:
                        # 有更早发出、还在 prefill、也越过分叉点的请求：等它算完就能用它在分叉点的 checkpoint
                        busy = [x for x in srcs if x[0] >= L and x[1]["t_send"] + x[1]["ttft"] > r["t_send"]]
                        if busy:
                            cls, rec = "fork_wait", L // BLK * BLK - (r["cached_tokens"] or 0)
                        else:
                            cls, rec = "fork", 0
                            acc["fork 中命中落在 8192 倍数上"][0] += (r["cached_tokens"] or 0) % CHUNK == 0
                    else:
                        cls, rec = "other", 0
                else:
                    cls, rec = "other", 0
                a = acc[cls]; a[0] += 1; a[1] += g; a[2] += max(0, rec)
        name = p.split("/")[-3] + "/" + p.split("/")[-2]
        subs = {k: acc.pop(k) for k in list(acc) if k.startswith("inflight ")}
        allg = sum(v[1] for v in acc.values())
        print(f"   fork 里命中正好在 8192 倍数上的：{acc.pop('fork 中命中落在 8192 倍数上', [0])[0]}")
        print(f"== {name}  513–16K 差 {100*allg/tot:.2f}pp")
        for c in ("lag", "fork", "fork_wait", "inflight", "other"):
            n, gg, rr = acc[c]
            print(f"   {c:>8}: {n:5d} 个请求  差 {100*gg/tot:5.2f}pp  可回收（推算）{100*rr/tot:5.2f}pp  平均差 {gg/max(1,n):.0f}")
        for k, (n, gg, _) in sorted(subs.items()):
            print(f"      {k}: {n} 个请求  差 {100*gg/tot:5.2f}pp")


if __name__ == "__main__":
    main()
