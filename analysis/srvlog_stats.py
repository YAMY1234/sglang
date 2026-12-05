#!/usr/bin/env python3
"""服务端日志统计：srvlog_stats.py <run_dir> [...]
从 server.log 的 "Decode batch" / "Prefill batch" 行算：KV 占用、GDN 状态槽占用、在跑请求数、排队数、
MTP 接受长度、prefill 的新 token 和命中缓存 token（命中份额）。只看客户端开始之后的行。"""
import re, sys, os, glob, datetime

DEC = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+)(?:, mamba num: (\d+), mamba usage: ([0-9.]+))?(?:, accept len: ([0-9.]+), accept rate: ([0-9.]+))?.*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)")
PRE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), full token usage: ([0-9.]+)(?:, mamba usage: ([0-9.]+))?, #running-req: (\d+), #queue-req: (\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def st(x):
    x = sorted(x)
    if not x:
        return None
    return dict(mean=round(sum(x) / len(x), 3), p50=x[len(x) // 2], p90=x[int(len(x) * 0.9)], max=x[-1])


def one(run):
    t0 = None
    p = os.path.join(run, "client_start_epoch")
    if os.path.exists(p):
        t0 = int(open(p).read().strip())
    tu, mu, rr, q, acc, new, cached, pq, zero_hit_big = [], [], [], [], [], 0, 0, [], 0
    npre = 0
    for line in open(os.path.join(run, "server.log"), errors="ignore"):
        line = ANSI.sub("", line)
        m = DEC.search(line)
        if m:
            ts = datetime.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp()
            if t0 and ts < t0:
                continue
            rr.append(int(m[2])); tu.append(float(m[4])); q.append(int(m[10]))
            if m[6]:
                mu.append(float(m[6]))
            if m[7]:
                acc.append(float(m[7]))
            continue
        m = PRE.search(line)
        if m:
            ts = datetime.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp()
            if t0 and ts < t0:
                continue
            npre += 1; new += int(m[3]); cached += int(m[4]); pq.append(int(m[8]))
    return dict(run=os.path.basename(run.rstrip("/")), decode_logs=len(tu), kv_usage=st(tu), mamba_usage=st(mu), running=st(rr), queue=st(q),
                accept_len_logged=st(acc), prefill_batches=npre, prefill_new_tokens=new, prefill_cached_tokens=cached,
                cached_share=round(cached / max(1, new + cached), 3))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        for r in sorted(glob.glob(a)):
            try:
                d = one(r)
            except Exception as e:
                print(f"# skip {r}: {e}", file=sys.stderr); continue
            print(d["run"])
            for k, v in d.items():
                if k != "run":
                    print(f"   {k}: {v}")
