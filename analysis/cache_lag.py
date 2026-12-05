#!/usr/bin/env python3
"""每轮缓存命中位置分类：cache_lag.py <run_dir> [...]
把同一个 conversation 的请求按开始时间排序，对每个非首轮请求，看它命中的缓存 token 数落在哪：
  hit_prev   命中上一轮的 prompt 末尾：cached >= floor64(上一轮 ISL) - 64
  hit_prev2  只命中再上一轮的位置：cached >= floor64(上上轮 ISL) - 64（「滞后一轮」）
  partial    命中了一部分，但比上上轮的位置还短（多半是缓存被挤出后剩下的公共前缀）
  zero       命中 0
首轮（每个 conversation 的第一个请求，客户端做了 cache bust）单独计数，不进分母。
再给：非首轮的命中份额（Σcached / ΣISL）和「如果都命中上一轮」的上限份额（Σfloor64(上一轮 ISL) / ΣISL，上一轮更长时取本轮 ISL）。
只算 profiling 阶段、未取消、无错误的请求。"""
import json, sys, os, glob
from collections import defaultdict


def mval(r, k, default=0):
    v = r["metrics"].get(k)
    return default if v is None else v["value"]


def one(run):
    f = os.path.join(run, "aiperf_artifacts", "profile_export.jsonl")
    convs = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        md = r["metadata"]
        if md.get("benchmark_phase") != "profiling" or r.get("error") or md.get("was_cancelled"):
            continue
        convs[md["conversation_id"]].append((md["request_start_ns"], mval(r, "input_sequence_length"), mval(r, "usage_prompt_cache_read_tokens")))
    cls = defaultdict(int)
    first = 0
    later_isl = later_cached = later_bound = 0
    first_cont = defaultdict(int)  # 第一个续轮（turn 1）单独看
    for rows in convs.values():
        rows.sort()
        for i, (_, isl, cached) in enumerate(rows):
            if i == 0:
                first += 1
                continue
            prev = rows[i - 1][1]
            prev2 = rows[i - 2][1] if i >= 2 else None
            bound = min(prev // 64 * 64, isl)
            later_isl += isl; later_cached += cached; later_bound += bound
            if cached == 0:
                c = "zero"
            elif cached >= min(prev, isl) // 64 * 64 - 64:
                c = "hit_prev"
            elif prev2 is not None and cached >= min(prev2, isl) // 64 * 64 - 64:
                c = "hit_prev2"
            else:
                c = "partial"
            cls[c] += 1
            if i == 1:
                first_cont[c] += 1
    n = sum(cls.values())
    share = lambda d, k, tot: round(d.get(k, 0) / tot, 3) if tot else None
    n1 = sum(first_cont.values())
    return dict(run=os.path.basename(run.rstrip("/")), convs=len(convs), first_turns=first, later_turns=n,
                hit_prev=share(cls, "hit_prev", n), hit_prev2=share(cls, "hit_prev2", n), partial=share(cls, "partial", n), zero=share(cls, "zero", n),
                turn1_hit_prev=share(first_cont, "hit_prev", n1), turn1_zero=share(first_cont, "zero", n1),
                later_cached_share=round(later_cached / max(later_isl, 1), 3), later_bound_share=round(later_bound / max(later_isl, 1), 3))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        for r in sorted(glob.glob(a)):
            try:
                d = one(r)
            except Exception as e:
                print(f"# skip {r}: {e}", file=sys.stderr); continue
            print(" ".join(f"{k}={v}" for k, v in d.items()))
