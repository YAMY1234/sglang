#!/usr/bin/env python3
"""基线 vs 优化后的 Pareto 图（静态 PNG，给 Slack 用）：
  pareto_chart.py <points.json> <out.png>
points.json：{"title":…, "subtitle":…, "series":[{"name":…, "color":…, "points":[{"c":并发, "p50":…, "p90":…, "tput":…}, …]}, …],
              "labels": {"p50": {"<series>/<c>": [dx, dy]}, "p90": {...}}}（可选：某个点的并发标签的偏移，默认放右上）
两个小图共用 y 轴（tok/s/GPU），x 轴分别是 TPS/user p50 和 p90。同一并发的基线点和优化点之间画一条细箭头。
做法：生成内嵌 SVG 的 HTML，用 headless Chrome 截图（台式机没有 matplotlib）。配色用 dataviz skill 的前三个分类色（全配对校验通过）。"""
import json, sys, subprocess, os, tempfile, math

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
W, H = 1280, 660
PAN = dict(top=150, h=400, w=520, lefts=[90, 700])
YMAX, YT = 30000, [0, 5000, 10000, 15000, 20000, 25000, 30000]
XCFG = {"p50": dict(max=160, ticks=[0, 40, 80, 120, 160], label="TPS/user p50（每个用户的输出 token/s，中位数）"),
        "p90": dict(max=140, ticks=[0, 20, 40, 60, 80, 100, 120, 140], label="TPS/user p90（最慢 10% 请求的水平）")}


# 同一色相下的第二重编码（几条基线共用一个颜色时用）：series 里可选 "dash": "6 5"（虚线）和 "hollow": true（空心点）
def dash(se):
    return f' stroke-dasharray="{se["dash"]}"' if se.get("dash") else ""


def dot(se, cx, cy, r):
    if se.get("hollow"):
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r - 1:.1f}" fill="{SURF}" stroke="{se["color"]}" stroke-width="2"/>'
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{se["color"]}" stroke="{SURF}" stroke-width="2"/>'


def main():
    global YMAX, YT, H
    cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
    nfn = len(cfg["footnote"]) if isinstance(cfg.get("footnote"), list) else 1
    H = 660 + 18 * max(0, nfn - 2)   # 脚注超过两行时把画布加高
    # 可选覆盖：{"ymax": 35000, "yticks": [...], "x": {"p50": {"max": 240, "ticks": [...]}, "p90": {...}}, "arrows": ["base", "best"]}
    YMAX = cfg.get("ymax", YMAX); YT = cfg.get("yticks", YT)
    for k, v in cfg.get("x", {}).items(): XCFG.setdefault(k, {}).update(v)
    akeys = cfg.get("arrows", [cfg["series"][0]["key"], cfg["series"][1]["key"]])
    bykey = {se["key"]: se for se in cfg["series"]}
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Noto Sans CJK SC, Noto Sans, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="40" y="44" font-size="22" font-weight="600" fill="{INK}">{cfg["title"]}</text>',
         f'<text x="40" y="72" font-size="14" fill="{INK2}">{cfg["subtitle"]}</text>']
    # 图例（一行，线段 + 圆点 + 名字）
    x = 40
    for se in cfg["series"]:
        s.append(f'<line x1="{x}" y1="104" x2="{x+26}" y2="104" stroke="{se["color"]}" stroke-width="2" stroke-linecap="round"{dash(se)}/>')
        s.append(dot(se, x + 13, 104, 5))
        s.append(f'<text x="{x+34}" y="109" font-size="14" fill="{INK}">{se["name"]}</text>')
        x += 34 + sum(14 if ord(ch) > 0x2000 else 7.8 for ch in se["name"]) + 30   # 名字宽度：中文 14 px，ASCII 约 7.8 px
    s.append(f'<defs><marker id="ah" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0.5 L6,3.5 L0,6.5" fill="none" stroke="#9c9c9c" stroke-width="1"/></marker></defs>')
    for pi, key in enumerate(cfg.get("panels", ("p50", "p90"))):   # 可选 "panels"：两个小图各用点里的哪个字段当 x（默认 p50 / p90；TTFT 图用 t50 / t90）
        xc = XCFG[key]; L = PAN["lefts"][pi]; T = PAN["top"]; PW = PAN["w"]; PH = PAN["h"]
        if xc.get("log"):   # 对数横轴：x 配置里给 "log": true、"min"、"max"
            lo, hi = math.log10(xc["min"]), math.log10(xc["max"])
            fx = lambda v: L + (math.log10(max(v, xc["min"])) - lo) / (hi - lo) * PW
        else:
            fx = lambda v: L + v / xc["max"] * PW
        fy = lambda v: T + PH - v / YMAX * PH
        for t in YT:
            s.append(f'<line x1="{L}" y1="{fy(t):.1f}" x2="{L+PW}" y2="{fy(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
            if pi == 0 or True:
                s.append(f'<text x="{L-8}" y="{fy(t)+4:.1f}" font-size="12" fill="{INK2}" text-anchor="end">{("%dK" % (t // 1000)) if t else "0"}</text>')
        for t in xc["ticks"]:
            s.append(f'<line x1="{fx(t):.1f}" y1="{T}" x2="{fx(t):.1f}" y2="{T+PH}" stroke="{GRID}" stroke-width="1"/>')
            s.append(f'<text x="{fx(t):.1f}" y="{T+PH+18}" font-size="12" fill="{INK2}" text-anchor="middle">{t}</text>')
        s.append(f'<text x="{L+PW/2}" y="{T+PH+44}" font-size="13" fill="{INK}" text-anchor="middle">{xc["label"]}</text>')
        s.append(f'<text x="{L}" y="{T-12}" font-size="13" fill="{INK}">tok/s/GPU（输入 + 输出）</text>')
        # 同一并发：基线 → 优化 的细箭头（默认 series[0] → series[1]，json 的 "arrows" 可改成别的两条线）
        base = {p["c"]: p for p in bykey[akeys[0]]["points"]}; opt = {p["c"]: p for p in bykey[akeys[1]]["points"]}
        if key in cfg.get("no_arrows", []): base = {}   # 可选 "no_arrows": ["t50"]：这个小图不画箭头
        for c in sorted(set(base) & set(opt)):
            x1, y1, x2, y2 = fx(base[c][key]), fy(base[c]["tput"]), fx(opt[c][key]), fy(opt[c]["tput"])
            d = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            if d < 26: continue
            ux, uy = (x2 - x1) / d, (y2 - y1) / d
            s.append(f'<line x1="{x1+ux*9:.1f}" y1="{y1+uy*9:.1f}" x2="{x2-ux*10:.1f}" y2="{y2-uy*10:.1f}" stroke="#9c9c9c" stroke-width="1" marker-end="url(#ah)"/>')
        for se in cfg["series"]:
            pts = sorted(se["points"], key=lambda p: p["c"])
            if len(pts) > 1:
                s.append('<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"%s points="%s"/>' % (
                    se["color"], dash(se), " ".join(f'{fx(p[key]):.1f},{fy(p["tput"]):.1f}' for p in pts)))
            for p in pts:
                s.append(dot(se, fx(p[key]), fy(p["tput"]), 5.5))
                # 标签偏移：先看逐点覆盖（labels.<p50|p90>.<series>/<c>，null = 不标），再看 series 的 label_default（null = 整条不标）
                ov = cfg.get("labels", {}).get(key, {}); k = f'{se["key"]}/{p["c"]}'
                off = ov[k] if k in ov else se.get("label_default", [9, -9])
                if off is None: continue
                dx, dy = off
                anchor = "start" if dx >= 0 else "end"
                s.append(f'<text x="{fx(p[key])+dx:.1f}" y="{fy(p["tput"])+dy:.1f}" font-size="12" fill="{INK2}" text-anchor="{anchor}">{p.get("label", "并发 %d" % p["c"])}</text>')
    fn = cfg.get("footnote", ""); fn = fn if isinstance(fn, list) else [fn]   # 脚注可以是多行（列表），从底部往上排
    for i, line in enumerate(fn):
        s.append(f'<text x="40" y="{H-14-(len(fn)-1-i)*18}" font-size="12" fill="{INK2}">{line}</text>')
    s.append("</svg>")
    html = f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;background:{SURF}}}svg{{display:block}}</style></head><body>{"".join(s)}</body></html>'
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, dir=os.path.dirname(os.path.abspath(out))) as f:
        f.write(html); hp = f.name
    try:
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={W},{H}", f"--screenshot={os.path.abspath(out)}", "file://" + hp], check=True, capture_output=True, timeout=120)
    finally:
        os.unlink(hp)
    print("wrote", out)


main()
