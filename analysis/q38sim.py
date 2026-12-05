#!/usr/bin/env python3
"""Qwen3.8-27B 单卡 H100 的简化性能模拟（Roofline + 逐算子相加 + 调度回放）：
每个算子单独算时间，加起来得到一次前向的时间，再放进一个调度模拟器里回放同一份负载。

三层：
  1. 算子层：一次前向的每类算子的 FLOP 和读写字节 → Roofline 时间 = max(FLOP / 峰值算力, 字节 / 显存带宽)。
  2. 档案（profile）：每类算子换成不同的效率，得到 prefill 每 token 时间 t(p) 和 decode 每轮时间 r(B, L)。
       roof      数据手册上限（FP8 稠密 1,979 TFLOPS，HBM3 3.35 TB/s），算子之间没有任何开销
       roof_clk  同上，但算力按实测的持续频率打折（大 GEMM 连续跑时时钟降到约 78%）
       best      每类算子用 H100 上现有最快 kernel 的实测时间（results/kbench）
       cur       x6 现在用的 kernel 的实测时间（kbench + nsys 分解）
       meas      端到端时间账拟合出来的值（prefill 15.2K tok/s，decode 每轮 15.2 ms + 0.09 ms × 批）
  3. 系统层：用 harness 自己的纯调度器（scripts/wtR/replay.py 的 Replay）回放同一批会话树，服务端换成
     一个单 GPU 的调度模型（短 prefill 优先；x6 = 有 prefill 就先 prefill；x7 = prefill 每 1024 token 欠 decode 一轮）。

用法：q38sim.py ops                         # 打印算子层的表
      q38sim.py sim <trees.json.gz> <out.json> [levels]   # 跑系统层
"""
import gzip, json, os, sys

HW = {"fp8": 1979e12, "bf16": 989e12, "bw": 3.35e12, "clk": 0.78}
H, I, V = 5120, 17408, 248320
N_GDN, N_ATT, NL = 48, 16, 64
CHUNK = 8192

# ---------------------------------------------------------------------------------------- prefill 算子
# (名字, 层数, 每 token FLOP, 现在用的 DeepGEMM 实测 µs @M=8192, 现有最快（cuBLASLt 行列缩放）实测 µs)
# 实测取 results/kbench/gemm_ab_m8192.jsonl（两种后端交错测，同一时钟条件）
GEMM = [
    ("MLP gate+up", NL, 2 * H * 2 * I, 2206.1, 2045.9),
    ("MLP down", NL, 2 * I * H, 1154.8, 1070.3),
    ("GDN in_proj qkvz", N_GDN, 2 * H * 16384, 1085.0, 960.6),
    ("GDN out_proj", N_GDN, 2 * 6144 * H, 409.2, 365.6),
    ("attn qkv", N_ATT, 2 * H * 14336, 972.9, 886.8),
    ("attn o_proj", N_ATT, 2 * 6144 * H, 410.5, 365.3),
]
ATT_FLOP_PER_TOK_PER_POS = N_ATT * 4 * 6144      # 每个新 token、每个上下文位置：QK^T 和 PV 各 2·d
ATT_EFF_CUR = 0.472                              # trtllm fmha_v2 e4m3 实测到 FP8 峰值的 47%（kbench/attn2）
# 带宽受限的小算子：(名字, 每 chunk 次数, 现在实测 µs @M=8192, 按字节 / 3.35 TB/s 的下限 µs)，取 kbench/elem
SMALL = [
    ("RMSNorm + FP8 量化（已融合）", 2 * NL, 110.6, 88.0),
    ("out_proj 前的 FP8 量化", NL, 56.5, 45.5),
    ("SiLU·mul + FP8 量化（已融合）", NL, 235.1, 214.2),
    ("GDN 递推 / conv / l2norm", N_GDN, 821.0, 161.0),   # 实测取 nsys（0.165 s / 48 层 / 4.19 chunk）；下限按读写字节估，偏乐观
]
OTHER_CUR_US = 9800.0                            # 其余 bf16 小 GEMM、拷贝、KV 写入：nsys 0.041 s / 4.19 chunk


def prefill_tok_time(profile: str, pos: float) -> dict:
    """每个新算的 token 的时间（秒），按类别；pos = 这个 token 的平均上下文位置。"""
    peak = HW["fp8"] * (HW["clk"] if profile == "roof_clk" else 1.0)
    out = {}
    if profile in ("roof", "roof_clk"):
        out["GEMM"] = sum(n * f for _, n, f, _, _ in GEMM) / peak
        out["attention"] = ATT_FLOP_PER_TOK_PER_POS * pos / peak
        out["小算子"] = sum(n * lb for _, n, _, lb in SMALL) * 1e-6 / CHUNK
        out["其余"] = 0.0
    else:
        col = 3 if profile == "cur" else 4
        out["GEMM"] = sum(g[1] * g[col] for g in GEMM) * 1e-6 / CHUNK
        out["attention"] = ATT_FLOP_PER_TOK_PER_POS * pos / (HW["fp8"] * ATT_EFF_CUR)
        out["小算子"] = sum(n * cur for _, n, cur, _ in SMALL) * 1e-6 / CHUNK
        out["其余"] = OTHER_CUR_US * 1e-6 / CHUNK
    return out


# ----------------------------------------------------------------------------------------- decode 算子
W_FP8_GB = 24.33          # 目标模型 FP8 线性层权重，每轮读一遍
W_DRAFT_MS = 1.1          # DFlash2 草稿模型自己的 bf16 层（nsys 约 1.1 ms；按已到带宽上限处理，不算差距）
LM_NVFP4_GB = 0.72        # lm_head 的 NVFP4 副本，每轮 2 次（draft 1 次 + verify 1 次）
KV_BYTES_PER_TOK = N_ATT * 2048          # fp8 KV：每层每 token K、V 各 1024 字节
GDN_STATE_MB = 48 * 128 * 128 * 4 / 1e6 * 2   # 每层每请求的 fp32 状态读 + 写


def decode_round_time(profile: str, B: float, ctx_sum: float) -> dict:
    """一轮 decode（草稿出 8 个 token + 一次 verify）的时间（秒），按类别。B = 批里的请求数，ctx_sum = 它们的上下文长度之和。"""
    bw = HW["bw"]
    out = {}
    if profile in ("roof", "roof_clk"):
        peak = HW["fp8"] * (HW["clk"] if profile == "roof_clk" else 1.0)
        out["目标模型线性层"] = max(W_FP8_GB * 1e9 / bw, 2 * W_FP8_GB * 1e9 * 9 * B / peak)
        out["草稿模型"] = W_DRAFT_MS * 1e-3
        out["lm_head"] = 2 * LM_NVFP4_GB * 1e9 / bw
        out["attention"] = KV_BYTES_PER_TOK * ctx_sum / bw
        out["GDN 状态"] = N_GDN * GDN_STATE_MB * 1e6 * B / bw
        out["小算子和间隙"] = 0.0
    else:
        # cur：nsys 分解（DFlash2 + trtllm_mha + fp8 KV，B=1 / B=8）+ 两个已合入开关的实测差
        w = 8.99 + 0.03 * (B - 1)
        if profile == "best":
            w = W_FP8_GB / 2.88 + 0.03 * (B - 1)           # 现有 kernel 里读权重最快的是 cuBLAS bf16 GEMV：2.88 TB/s
        out["目标模型线性层"] = w * 1e-3
        out["草稿模型"] = W_DRAFT_MS * 1e-3
        out["lm_head"] = 2 * 0.297e-3
        att_bw = 0.80e12 if B < 1.5 else 1.72e12           # 单路 FA3 约 0.8 TB/s；多路 XQA 1.72 TB/s
        out["attention"] = KV_BYTES_PER_TOK * ctx_sum / att_bw
        out["GDN 状态"] = (0.65 + 0.27 * (B - 1)) * 1e-3
        out["小算子和间隙"] = (0.9 + 1.4 + 0.14 * (B - 1) + 0.3) * 1e-3   # in_proj_ba + norm/量化/采样 + host 间隙
    return out


def fmt_ops() -> dict:
    res = {"prefill": {}, "decode": {}, "e2e_resid": E2E_RESID, "sched": SCHED, "hw": HW}
    for prof in ("roof", "roof_clk", "best", "cur"):
        d = prefill_tok_time(prof, 15000)
        tot = sum(d.values())
        res["prefill"][prof] = {"per_tok_us": {k: round(v * 1e6, 2) for k, v in d.items()}, "tok_s": round(1 / tot)}
        for B, ctx in ((1, 16000), (8, 16000), (32, 16000)):
            r = decode_round_time(prof, B, B * ctx)
            res["decode"].setdefault(prof, {})[f"B{B}"] = {"ms": {k: round(v * 1e3, 2) for k, v in r.items()},
                                                          "round_ms": round(sum(r.values()) * 1e3, 2)}
    return res


# ------------------------------------------------------------------------------------------- 系统层
E2E_RESID, SCHED = 1.085, 1.03

class Server:
    """单 GPU 调度模型。prefill 一批最多 CHUNK 个新 token（短的先上，切到一半的请求下一批接着算）；
    没有等着 prefill 的请求时跑 decode。policy='x7' 时 prefill 每算 pdt 个 token 欠 decode 一轮（最多攒 8 轮）。"""

    def __init__(self, profile: str, policy: str, al: float, miss: float = 0.0, max_run: int = 48, pdt: int = 1024):
        self.profile, self.policy, self.al, self.miss, self.max_run, self.pdt = profile, policy, al, miss, max_run, pdt
        # 系统开销（只加在 meas / best_e2e 上）：E2E_RESID = 端到端前向时间比「kernel 逐个相加」多出来的部分
        # （各档都是 8%–9%，见 q38sim.py check）；SCHED = 选批、腾缓存的 CPU 段，占满时约 3%
        self.kern = {"meas": "cur", "best_e2e": "best"}.get(profile, profile)
        self.ovh = E2E_RESID * SCHED if profile in ("meas", "best_e2e") else 1.0

    def t_prefill(self, n_tok: float, pos: float) -> float:
        return n_tok * sum(prefill_tok_time(self.kern, pos).values()) * self.ovh

    def t_round(self, B: int, ctx_sum: float) -> float:
        return sum(decode_round_time(self.kern, B, ctx_sum).values()) * self.ovh


def simulate(trees, ids, lanes, run_id, dur, srv: Server, replay) -> dict:
    rp = replay.Replay(trees, ids, lanes, run_id)
    now = 0.0
    for p, k in rp.begin(now):
        s = p.note_sent(k)
        r = p.reqs[k]
        now += srv.t_prefill(r["input_len"] - s, (r["input_len"] + s) / 2)
    rp.go(now)
    t0, end = now, now + dur
    waiting, running, rows = [], [], []
    chunked = None
    owed = 0.0
    busy = {"prefill": 0.0, "decode": 0.0, "idle": 0.0}
    last_poll = now
    while True:
        nxt = None
        if now < end:
            due = {(id(p), k): t for p in rp.plays if p is not None for k, t in p.due.items()}
            sends, nxt = rp.poll(now)
            for p, k in sends:
                s = p.note_sent(k)
                r = p.reqs[k]
                new = min(r["input_len"], r["input_len"] - s + srv.miss * r["input_len"])
                ts = min(now, max(due.get((id(p), k), now), last_poll))
                waiting.append({"p": p, "k": k, "new": new, "new0": new, "in": r["input_len"], "out": r["output_len"],
                                "ts": ts, "ideal": s, "left": float(r["output_len"] - 1)})
            last_poll = now
        else:
            rp.close()
        if not waiting and not running and chunked is None:
            if now >= end:
                break
            t = min(nxt, end) if nxt is not None else end
            busy["idle"] += max(0.0, t - now)
            now = max(t, now + 1e-6)
            continue
        can_prefill = (chunked is not None or waiting) and len(running) + (chunked is not None) < srv.max_run
        do_decode = bool(running) and (not can_prefill or (srv.policy == "x7" and owed >= 1.0))
        if do_decode:
            dt = srv.t_round(len(running), sum(x["in"] for x in running))
            now += dt
            busy["decode"] += dt
            if srv.policy == "x7" and can_prefill:
                owed -= 1.0
            else:
                owed = 0.0
            for x in running:
                x["left"] -= srv.al
            for x in [x for x in running if x["left"] <= 0]:
                running.remove(x)
                rp.done(x["p"], x["k"], now)
                e2e, ttft = now - x["ts"], x["t1"] - x["ts"]
                rows.append({"tree": x["p"].tree["ti"], "k": x["k"], "t_send": x["ts"] - t0, "t_end": now - t0, "ttft": ttft, "e2e": e2e,
                             "tpot": (e2e - ttft) / max(1, x["out"] - 1), "in": x["in"], "out": x["out"],
                             "new": x["new0"], "ideal": x["ideal"]})
            continue
        if can_prefill:
            budget, batch, pos_w = float(CHUNK), [], 0.0
            if chunked is not None:
                batch.append(chunked)
                budget -= min(budget, chunked["new"])
                chunked = None
            waiting.sort(key=lambda x: x["new"])
            while waiting and budget > 0 and len(running) + len(batch) < srv.max_run:
                if batch and waiting[0]["new"] > budget:
                    break
                batch.append(waiting.pop(0))
                budget -= min(budget, batch[-1]["new"])
            budget, n_tok = float(CHUNK), 0.0
            for x in batch:
                take = min(budget, x["new"])
                pos_w += take * (x["in"] - x["new"] + take / 2)
                x["new"] -= take
                budget -= take
                n_tok += take
            dt = srv.t_prefill(n_tok, pos_w / max(n_tok, 1.0)) if n_tok > 0 else 1e-4
            now += dt
            busy["prefill"] += dt
            owed = min(owed + n_tok / srv.pdt, 8.0)
            for x in batch:
                if x["new"] <= 0:
                    x["t1"] = now
                    if x["left"] <= 0:
                        rp.done(x["p"], x["k"], now)
                        rows.append({"tree": x["p"].tree["ti"], "k": x["k"], "t_send": x["ts"] - t0, "t_end": now - t0, "ttft": now - x["ts"], "e2e": now - x["ts"],
                                     "tpot": 0.0, "in": x["in"], "out": x["out"], "new": x["new0"], "ideal": x["ideal"]})
                    else:
                        running.append(x)
                elif chunked is None:
                    chunked = x
                else:
                    waiting.append(x)
            continue
        # 有 running 但进不了上面两个分支的情况不存在；保险起见推进时间
        now += 1e-3
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))] if xs else None
    d = max((r["t_end"] for r in rows), default=dur)
    tp = [r["tpot"] for r in rows if r["out"] > 1]
    tot = sum(busy.values()) or 1.0
    return {"n": len(rows), "tput": sum(r["in"] + r["out"] for r in rows) / d, "out_tok_s": sum(r["out"] for r in rows) / d,
            "i50": 1 / q(tp, 0.5), "i90": 1 / q(tp, 0.9), "t50": q([r["ttft"] for r in rows], 0.5),
            "t90": q([r["ttft"] for r in rows], 0.9), "t99": q([r["ttft"] for r in rows], 0.99),
            "hit": 1 - sum(r["new"] for r in rows) / sum(r["in"] for r in rows),
            "busy": {k: round(v / tot, 3) for k, v in busy.items()}, "dur": round(d, 1), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1] == "ops":
        print(json.dumps(fmt_ops(), ensure_ascii=False, indent=1))
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, "..", "scripts", "wtR"))
        import replay
        tf = json.load(gzip.open(sys.argv[2], "rt"))
        levels = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,8,16,32,48,64,80,96,128").split(",")]
        cal = json.load(open(os.path.join(here, "..", "results", "q38sim-cal.json")))   # 每档实测的接受长度和命中缺口
        out = {}
        combos = [("meas", "x6"), ("meas", "x7"), ("best_e2e", "x6"), ("roof_clk", "x6"), ("roof", "x6"),
                  ("roof_clk", "x7"), ("roof", "x7")]
        if len(sys.argv) > 5:
            combos = [tuple(x.split("/")) for x in sys.argv[5].split(",")]
        for prof, pol in combos:
            for c in levels:
                k = cal.get(str(c), cal["128"])   # 128 棵以上没有实测，沿用 128 棵的接受长度和命中缺口
                miss = k["miss"] if prof in ("meas", "best_e2e") else 0.0
                r = simulate(tf["trees"], tf["measure"], c, f"c{c}-w300-d900", 900.0, Server(prof, pol, k["al"], miss), replay)
                r.pop("rows")
                out.setdefault(f"{prof}/{pol}", {})[str(c)] = r
                print(f"{prof}/{pol} c={c} n={r['n']} tput={r['tput']:.0f} i50={r['i50']:.1f} i90={r['i90']:.1f} "
                      f"t50={r['t50']:.2f} t90={r['t90']:.2f} hit={r['hit']:.3f} busy={r['busy']}", flush=True)
            json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
