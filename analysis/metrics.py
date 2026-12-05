#!/usr/bin/env python3
"""从 AgentX (aiperf) 的 profile_export.jsonl 重算每个点的指标：metrics.py <run_dir> [<run_dir> ...] [--json]

口径（和 agentx-benchmark skill 一致）：
  ITL            = full_response_inter_token_latency（流式全部 token，到 HTTP 完成）
  TPS/user p50   = 1 / p50(ITL)；p90 interactivity = 1 / p90(ITL)（最慢 10% 的请求）
  North Star     = 1 / p90(E2EL / OSL)，含 TTFT
  tok/s/GPU      = (ΣISL + ΣOSL) / 窗口 / GPU 数；另给输出 tok/s 和未命中缓存的输入 tok/s
只算 profiling 阶段、未取消的请求；窗口 = 这些请求的最早开始到最晚结束。
"""
import json, sys, os, re, glob


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mval(r, k, default=None):
    v = r["metrics"].get(k)
    return default if v is None else v["value"]


def spec_from_metrics(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        if line.startswith("#"):
            continue
        m = re.match(r"^sglang:(spec_accept_length|spec_accept_rate|num_requests_total|cache_hit_rate|token_usage|generation_tokens_total|prompt_tokens_total|cached_tokens_total)(\{[^}]*\})?\s+([0-9.eE+-]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return out


def one(run, ngpu=1):
    f = os.path.join(run, "aiperf_artifacts", "profile_export.jsonl")
    rows, nerr, ncancel, nwarm = [], 0, 0, 0
    for line in open(f):
        r = json.loads(line)
        md = r["metadata"]
        if md.get("benchmark_phase") != "profiling":
            nwarm += 1
            continue
        if r.get("error"):
            nerr += 1
            continue
        if md.get("was_cancelled"):
            ncancel += 1
            continue
        rows.append(r)
    t0 = min(r["metadata"]["request_start_ns"] for r in rows)
    t1 = max(r["metadata"]["request_end_ns"] for r in rows)
    win = (t1 - t0) / 1e9
    isl = [mval(r, "input_sequence_length", 0) for r in rows]
    osl = [mval(r, "output_sequence_length", 0) for r in rows]
    cached = [mval(r, "usage_prompt_cache_read_tokens", 0) for r in rows]
    itl = [mval(r, "full_response_inter_token_latency") for r in rows]
    itl = [x for x in itl if x is not None and x > 0]
    ttft = [mval(r, "time_to_first_token") for r in rows if mval(r, "time_to_first_token") is not None]
    e2e_per_tok = [mval(r, "request_latency") / o for r, o in zip(rows, osl) if o > 0]
    busy = sum(r["metadata"]["request_end_ns"] - r["metadata"]["request_start_ns"] for r in rows) / 1e9
    conv = {r["metadata"]["conversation_id"] for r in rows}
    kinds = {}
    for r in rows:
        kinds[r["metadata"]["source_kind"]] = kinds.get(r["metadata"]["source_kind"], 0) + 1
    post = spec_from_metrics(os.path.join(run, "metrics_post.txt"))
    d = dict(
        run=os.path.basename(run.rstrip("/")),
        n=len(rows), errors=nerr, cancelled=ncancel, warmup=nwarm, convs=len(conv), kinds=kinds,
        window_s=round(win, 1),
        isl_mean=round(sum(isl) / len(isl)), isl_p50=round(pct(isl, 50)), isl_p90=round(pct(isl, 90)), isl_max=round(max(isl)),
        osl_mean=round(sum(osl) / len(osl)), osl_p50=round(pct(osl, 50)), osl_p90=round(pct(osl, 90)),
        cached_share=round(sum(cached) / max(sum(isl), 1), 3),
        tps_user_p50=round(1000 / pct(itl, 50), 1), tps_user_p90=round(1000 / pct(itl, 90), 1),
        tps_user_mean_of_rates=round(sum(1000 / x for x in itl) / len(itl), 1),
        itl_p50_ms=round(pct(itl, 50), 2), itl_p90_ms=round(pct(itl, 90), 2),
        north_star=round(1000 / pct(e2e_per_tok, 90), 1),
        ttft_p50_s=round(pct(ttft, 50) / 1000, 2), ttft_p90_s=round(pct(ttft, 90) / 1000, 2), ttft_p99_s=round(pct(ttft, 99) / 1000, 2),
        tok_s_gpu=round((sum(isl) + sum(osl)) / win / ngpu), out_tok_s_gpu=round(sum(osl) / win / ngpu, 1),
        uncached_in_tok_s_gpu=round((sum(isl) - sum(cached)) / win / ngpu),
        req_s=round(len(rows) / win, 3), avg_inflight=round(busy / win, 2),
        spec_accept_length_last=post.get("spec_accept_length"),
    )
    # aiperf 自己汇总的 accept length（窗口内各次抓取的均值），用来交叉核对
    cons = os.path.join(run, "aiperf_artifacts", "profile_export_console.txt")
    if os.path.exists(cons):
        m = re.search(r"Accept Length\s*[│|]\s*([0-9.]+)", open(cons, errors="ignore").read())
        if m:
            d["accept_length_aiperf_mean"] = float(m.group(1))
    return d


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    runs = []
    for a in args:
        runs += sorted(glob.glob(a))
    cols = ["run", "n", "errors", "avg_inflight", "isl_mean", "osl_mean", "cached_share", "tps_user_p50", "tps_user_p90",
            "north_star", "ttft_p50_s", "ttft_p90_s", "tok_s_gpu", "out_tok_s_gpu", "uncached_in_tok_s_gpu", "accept_length_aiperf_mean"]
    out = []
    for r in runs:
        try:
            out.append(one(r))
        except Exception as e:  # 没跑完的点
            print(f"# skip {r}: {e}", file=sys.stderr)
    if as_json:
        for d in out:
            print(json.dumps(d))
    else:
        print("\t".join(cols))
        for d in out:
            print("\t".join(str(d.get(c, "")) for c in cols))
