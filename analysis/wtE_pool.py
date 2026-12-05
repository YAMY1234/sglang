#!/usr/bin/env python3
"""状态池计数器（跑完时 metrics_post.txt 的累计值），每个 run 一行：
  wtE_pool.py <run_dir> ...
主机层 GDN 状态池占用 / 总量、写到主机层的 mamba 状态数、淘汰调用次数、从主机层读回的 mamba 状态数、淘汰掉的 KV token、主机 KV 占用。"""
import re, sys

KEYS = [("host_mamba", r'^sglang:hicache_host_mamba_used_states\{'), ("host_mamba_tot", r'^sglang:hicache_host_mamba_total_states\{'),
        ("mamba_backup", r'^sglang:hicache_backup_tokens_total\{.*pool="mamba"'), ("evict_calls", r'^sglang:eviction_duration_seconds_count\{'),
        ("mamba_loadback", r'^sglang:load_back_tokens_total\{.*pool="mamba"'), ("evicted_tok", r'^sglang:evicted_tokens_total\{'),
        ("host_kv_tok", r'^sglang:hicache_host_used_tokens\{')]
print("run | 主机状态池 | 写主机状态 | 淘汰调用 | 读回状态 | 淘汰 KV token | 主机 KV token")
for run in sys.argv[1:]:
    try:
        lines = open(run.rstrip("/") + "/metrics_post.txt").read().splitlines()
    except OSError:
        print(f"{run} | 没出"); continue
    v = {}
    for k, pat in KEYS:
        m = [l for l in lines if re.search(pat, l)]
        v[k] = float(m[0].rsplit(" ", 1)[1]) if m else float("nan")
    print(f"{'/'.join(run.rstrip('/').split('/')[-2:])} | {v['host_mamba']:.0f}/{v['host_mamba_tot']:.0f} | {v['mamba_backup']:.0f} | "
          f"{v['evict_calls']:.0f} | {v['mamba_loadback']:.0f} | {v['evicted_tok']/1e6:.2f}M | {v['host_kv_tok']/1e6:.2f}M")
