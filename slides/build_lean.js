#!/usr/bin/env node
// 精简版讲解（用户 12-05 的要求）：自顶向下按优化栈分节，每节 1–2 页；讲方法，少放数字；图标出理想上界和拐点。
// 逐档表格和细数字在旧的 32 页里（build_deck.js → q38-27b-h100-walkthrough.pptx），那份只留作查数。
// 用法：NODE_PATH=<含 pptxgenjs 的 node_modules> node build_lean.js [输出路径]
const path = require("path"), fs = require("fs"), PptxGenJS = require("pptxgenjs");
const HERE = __dirname, ROOT = path.join(HERE, "..");
const OUT = process.argv[2] || path.join(HERE, "q38-27b-h100-overview.pptx");
const rdJ = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, f), "utf8"));
const wtE = rdJ("results/wtE-means.json");
const PTS = Object.fromEntries(rdJ("plots/pareto_points_wtE.json").series.map((x) => [x.key, x.points]));

// ---------- 版式和配色 ----------
const F = "Noto Sans CJK SC", FM = "Noto Sans Mono CJK SC";
const TXT = "333F48", MUTED = "6B7780", LINE = "9AA5AE", LIGHT = "F1F3F5", LIGHT2 = "DDE3E8", WHITE = "FFFFFF", HL = "2B3A55";
const OURS = "00B894", OURS_T = "DDF5EE", BASE = "F47230", BASE_T = "FDE8DC", OTHER = "257DE0", OTHER_T = "DCEBFB";
const K1 = "3D5A80", K2 = "7A8FA6", K3 = "A9BCCF", K4 = "D5DEE7";   // 中性色阶：层 / 显存分区

const pres = new PptxGenJS();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: F, bodyFontFace: F };
pres.title = "Qwen3.8-27B 单卡 H100：agentic serving 的优化栈";
let pageNo = 0;

function T(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, fontFace: o.font || F, fontSize: o.size || 12, color: o.color || TXT, bold: !!o.bold, align: o.align || "left",
    valign: o.valign || "middle", margin: o.margin ?? 0, isTextBox: true, lineSpacingMultiple: o.lsm || 1.0 });
}
function B(s, text, x, y, w, h, o = {}) {
  const opt = { shape: o.rect ? pres.shapes.RECTANGLE : pres.shapes.ROUNDED_RECTANGLE, x, y, w, h, fill: { color: o.fill || LIGHT },
    line: o.noline ? { type: "none" } : { color: o.line || LINE, width: o.lw || 0.75, dashType: o.dash || "solid" },
    fontFace: o.font || F, fontSize: o.size || 12, color: o.color || TXT, bold: !!o.bold, align: o.align || "center", valign: o.valign || "middle",
    margin: o.margin ?? 3, lineSpacingMultiple: o.lsm || 1.0 };
  if (!o.rect) opt.rectRadius = o.r ?? 0.06;
  s.addText(text, opt);
}
function R(s, x, y, w, h, o = {}) {
  s.addShape(o.ellipse ? pres.shapes.OVAL : pres.shapes.RECTANGLE, { x, y, w, h, fill: o.nofill ? { type: "none" } : { color: o.fill || LIGHT2 },
    line: o.line ? { color: o.line, width: o.lw || 0.75, dashType: o.dash || "solid" } : { type: "none" } });
}
function A(s, x1, y1, x2, y2, o = {}) {
  const line = { color: o.color || LINE, width: o.w || 1.25, dashType: o.dash || "solid" };
  if (!o.noarrow) line.endArrowType = "triangle";
  if (o.both) line.beginArrowType = "triangle";
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.max(Math.abs(x2 - x1), 0.001), h: Math.max(Math.abs(y2 - y1), 0.001), flipH: x2 < x1, flipV: y2 < y1, line });
}
const cw = (t, pt) => [...t].reduce((u, ch) => u + (ch.charCodeAt(0) > 255 ? 1 : 0.56), 0) * pt / 72;   // 估文字宽度（英寸）

// ---------- 顶部章节导航：当前一节高亮，标「第几页 / 本节共几页」----------
const SECTIONS = ["总览", "负载和评测", "前缀缓存", "内存管理", "调度", "Prefill", "Decode", "Speculative decoding", "Kernel", "精度和量化", "结果", "Roofline", "下一步"];
const NAV = [];
function drawNav() {
  const SZ = 9.5, cnt = SECTIONS.map((_, i) => NAV.filter(([, k]) => k === i).length), seen = SECTIONS.map(() => 0);
  NAV.forEach(([s, k]) => {
    seen[k] += 1;
    R(s, 0, 0, 13.333, 0.25, { fill: LIGHT });
    let x = 0.5;
    SECTIONS.forEach((n, i) => {
      if (i) T(s, "›", x - 0.19, 0.03, 0.14, 0.19, { size: SZ, color: LINE, align: "center" });
      const cur = i === k, label = cur && cnt[i] > 1 ? n + "  " + seen[k] + "/" + cnt[i] : n, w = cw(label, SZ) + (cur ? 0.26 : 0.08);
      if (cur) B(s, label, x, 0.03, w, 0.19, { fill: HL, noline: true, color: WHITE, size: SZ, bold: true, r: 0.095, margin: 0 });
      else T(s, label, x, 0.03, w, 0.19, { size: SZ, color: cnt[i] && i < k ? TXT : MUTED, align: "center" });
      x += w + 0.24;
    });
  });
}
// 一页的骨架：导航 + 标题（一句结论）+ 出处 + 页码
function page(secName, titleText, src) {
  const k = SECTIONS.indexOf(secName);
  if (k < 0) throw new Error("未知章节：" + secName);
  const s = pres.addSlide();
  NAV.push([s, k]);
  pageNo += 1;
  T(s, titleText, 0.5, 0.42, 12.33, 0.92, { size: 24, bold: true });
  if (src) T(s, src, 0.5, 7.08, 11.4, 0.28, { size: 9.5, color: MUTED });
  T(s, String(pageNo), 12.33, 7.08, 0.5, 0.28, { size: 10, color: MUTED, align: "right" });
  return s;
}
// 页底的一句话要点
function keyline(s, text, y = 6.3, h = 0.5) {
  R(s, 0.5, y, 12.33, h, { fill: LIGHT });
  R(s, 0.5, y, 0.07, h, { fill: HL });
  T(s, text, 0.74, y, 11.95, h, { size: 12.5, bold: true });
}
const kk = (v) => (v / 1000).toFixed(v >= 10000 ? 0 : 1) + "K";

// ---------- 取数 ----------
const OPS = JSON.parse(require("child_process").execFileSync("python3", [path.join(ROOT, "analysis/q38sim.py"), "ops"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }));
const LEVELS = ["1", "8", "16", "32", "48", "64", "80", "96", "128"];
const oursAt = (c) => (wtE["x6"] && wtE["x6"][c]) || (wtE["o8-x5-hicr5"] && wtE["o8-x5-hicr5"][c]) || null;
const baseAt = (c) => (wtE["b0-main-fp8-mtp"] || {})[c] || null;
// 命中差按类拆（analysis/wtE_tail.py 的输出）：≤512 / 513–16K / >16K，单位是百分点
const GAPS = {};
for (const f of ["results/wtE-tail-x7.txt", "results/wtE-tail-latest.txt"]) {
  if (!fs.existsSync(path.join(ROOT, f))) continue;
  for (const ln of fs.readFileSync(path.join(ROOT, f), "utf8").split("\n")) {
    const c = ln.split("|").map((x) => x.trim()), m = c.length === 7 && c[0].match(/^([^/]+)\/(x6|o8-x5-hicr5)-c(\d+)$/);
    if (!m) continue;
    const g = c[6].split(/\s+/).map(Number);
    ((GAPS[m[3]] ||= {})[m[1] + "/" + m[2]] = g);
  }
}
const gapAt = (c) => { const v = Object.values(GAPS[c] || {}); return v.length ? [0, 1, 2].map((i) => v.reduce((u, g) => u + g[i], 0) / v.length) : null; };

// ---------- Pareto 图：全篇只用这一种格式，和 analysis/pareto_chart.py（发给用户的那几张图）一致 ----------
// 左右两个小图共用 y 轴 = tok/s/GPU（输入 + 输出）；x 轴 = Interactivity p50（左）/ p90（右）；每个点是一档会话树数，越靠右上越好。
// 线型、颜色、哪些点标档位都读 plots/pareto_points_wtE.json；颜色跟着配置走（x6 绿、x7 紫、对照方蓝、基线橙）。
const PCFG = rdJ("plots/pareto_points_wtE.json"), PSER = Object.fromEntries(PCFG.series.map((se) => [se.key, se]));
const pcol = (k) => PSER[k].color.slice(1).toUpperCase();
function paretoChart(s, o) {
  const sz = o.size || 9, ml = 0.5, gap = o.gap ?? 0.75, mr = 0.1, PW = (o.w - ml - gap - mr) / 2, PH = o.h, YMAX = PCFG.ymax, U = 0.0105, out = {};
  const dashOf = (se) => (se.dash ? (se.dash.startsWith("2") ? "sysDot" : "dash") : "solid");
  const dot = (se, cx, cy) => { const r = 0.055, c = pcol(se.key);
    if (se.hollow) R(s, cx - r + 0.012, cy - r + 0.012, 2 * r - 0.024, 2 * r - 0.024, { ellipse: true, fill: WHITE, line: c, lw: 1.5 });
    else R(s, cx - r, cy - r, 2 * r, 2 * r, { ellipse: true, fill: c, line: WHITE, lw: 1 }); };
  // 图例（一行：线段 + 圆点 + 名字）
  let lx = o.x;
  o.keys.forEach((k) => { const se = PSER[k], name = (o.names || {})[k] || se.name;
    A(s, lx, o.legendY + 0.12, lx + 0.32, o.legendY + 0.12, { noarrow: true, color: pcol(k), w: 1.75, dash: dashOf(se) });
    dot(se, lx + 0.16, o.legendY + 0.12);
    T(s, name, lx + 0.4, o.legendY, 3.5, 0.24, { size: sz + 1 });
    lx += 0.4 + cw(name, sz + 1) + (o.legendGap ?? 0.3); });
  ["p50", "p90"].forEach((key, pi) => {
    const xc = PCFG.x[key], L = o.x + ml + pi * (PW + gap), Tp = o.y, fx = (v) => L + v / xc.max * PW, fy = (v) => Tp + PH - v / YMAX * PH;
    ((o.bands || {})[key] || []).forEach(([a, b, fill]) => R(s, fx(a), Tp, fx(b) - fx(a), PH, { fill }));
    PCFG.yticks.forEach((t) => { A(s, L, fy(t), L + PW, fy(t), { noarrow: true, color: "E6E6E6", w: 0.75 }); T(s, t ? t / 1000 + "K" : "0", L - 0.5, fy(t) - 0.1, 0.42, 0.2, { size: sz, color: MUTED, align: "right" }); });
    xc.ticks.forEach((t) => { A(s, fx(t), Tp, fx(t), Tp + PH, { noarrow: true, color: "E6E6E6", w: 0.75 }); T(s, String(t), fx(t) - 0.3, Tp + PH + 0.03, 0.6, 0.2, { size: sz, color: MUTED, align: "center" }); });
    T(s, (o.xlabel || {})[key] || xc.label, L - 0.4, Tp + PH + 0.24, PW + 0.8, 0.22, { size: sz + 0.5, align: "center" });
    T(s, "tok/s/GPU（输入 + 输出）", L, Tp - 0.25, 3, 0.2, { size: sz + 0.5 });
    if (o.arrows) {   // 同一档：从一条线到另一条线的细箭头
      const base = Object.fromEntries(PSER[o.arrows[0]].points.map((q) => [q.c, q])), opt = Object.fromEntries(PSER[o.arrows[1]].points.map((q) => [q.c, q]));
      Object.keys(base).filter((c) => opt[c]).forEach((c) => {
        const x1 = fx(base[c][key]), y1 = fy(base[c].tput), x2 = fx(opt[c][key]), y2 = fy(opt[c].tput), d = Math.hypot(x2 - x1, y2 - y1);
        if (d < 0.3) return;
        const ux = (x2 - x1) / d, uy = (y2 - y1) / d;
        A(s, x1 + ux * 0.09, y1 + uy * 0.09, x2 - ux * 0.1, y2 - uy * 0.1, { color: "9C9C9C", w: 0.75 });
      });
    }
    const sorted = (k) => [...PSER[k].points].sort((a, b) => a.c - b.c);
    o.keys.forEach((k) => sorted(k).forEach((q, i, a) => { if (i) A(s, fx(a[i - 1][key]), fy(a[i - 1].tput), fx(q[key]), fy(q.tput), { noarrow: true, color: pcol(k), w: 1.75, dash: dashOf(PSER[k]) }); }));
    o.keys.forEach((k) => sorted(k).forEach((q) => dot(PSER[k], fx(q[key]), fy(q.tput))));
    const ov = ((o.labels || PCFG.labels)[key]) || {}, lt = o.labelText || PCFG.label_text || {};
    o.keys.forEach((k) => sorted(k).forEach((q) => {
      const id = k + "/" + q.c, off = id in ov ? ov[id] : (o.labels ? null : ("label_default" in PSER[k] ? PSER[k].label_default : [9, -9]));
      if (!off) return;
      const [dx, dy] = off, w = 1.3, cx = fx(q[key]), cy = fy(q.tput);
      T(s, lt[id] || q.label, dx >= 0 ? cx + dx * U : cx + dx * U - w, cy + dy * U - 0.135, w, 0.18, { size: sz, color: MUTED, align: dx >= 0 ? "left" : "right" });
    }));
    out[key] = { fx, fy, L, PW, top: Tp, bottom: Tp + PH };
  });
  return out;
}

// =====================================================================================================
// 0 标题页
{
  const s = pres.addSlide();
  pageNo += 1;
  s.background = { color: "1F2A3C" };
  T(s, "Qwen3.8-27B 单卡 H100：agentic serving 的优化栈", 0.8, 1.6, 11.8, 0.8, { size: 30, bold: true, color: WHITE });
  T(s, "自顶向下：一个请求经过哪几层，每一层的瓶颈是什么，我们改了什么", 0.8, 2.45, 11.8, 0.6, { size: 20, color: "C9D3DB" });
  let x = 0.8, y = 3.75;
  SECTIONS.forEach((n) => {
    const w = cw(n, 12) + 0.36;
    if (x + w > 12.6) { x = 0.8; y += 0.5; }
    B(s, n, x, y, w, 0.36, { fill: "34445E", noline: true, color: WHITE, size: 12, r: 0.18 });
    x += w + 0.16;
  });
  T(s, "SGLang · 官方 FP8 权重 · 单张 H100 SXM 80 GB · 2026-12", 0.8, 5.5, 11.8, 0.4, { size: 14, color: "8A9BB0" });
  s.addNotes("结构：先看一个请求从进来到出去经过哪几站、模型和负载的特点（总览），再按站点一节一节讲：这一层在做什么、瓶颈在哪、我们改了什么。每节 1–2 页，数字只留关键的；逐档数据在另一份 32 页的备份里。");
}

// =====================================================================================================
// 1 总览（一）：请求的生命周期
{
  const s = page("总览", "一个请求经过六站：缓存决定算多少，prefill 和 decode 决定算多快", "模型结构读 checkpoint 配置；负载统计来自 64 棵会话树的一次回放（results/wtE-json）");
  const ST = [["入口", "HTTP、tokenizer"], ["调度", "排队，每一步决定跑谁"], ["前缀匹配", "查缓存：前面多少 token 已经算过"], ["Prefill", "把没算过的 token 算一遍"], ["Decode", "一轮一轮出 token（带 speculative decoding）"], ["写回缓存", "把这次算的留给下一轮"]];
  const bw = 1.82, gp = 0.28, y0 = 1.9;
  T(s, "优化集中在中间四站", 0.5 + (bw + gp), 1.5, 4 * bw + 3 * gp, 0.26, { size: 11, color: OURS, bold: true, align: "center" });
  A(s, 0.5 + (bw + gp), 1.8, 0.5 + 5 * bw + 4 * gp, 1.8, { noarrow: true, color: OURS, w: 1.5 });
  ST.forEach(([n, d], i) => {
    const x = 0.5 + i * (bw + gp), hot = i >= 1 && i <= 4;
    B(s, n, x, y0, bw, 0.6, { fill: hot ? OURS_T : LIGHT, line: hot ? OURS : LINE, size: 15, bold: true });
    T(s, d, x, y0 + 0.66, bw, 0.5, { size: 10.5, color: MUTED, align: "center", valign: "top" });
    if (i < 5) A(s, x + bw + 0.03, y0 + 0.3, x + bw + gp - 0.03, y0 + 0.3, { color: LINE });
  });
  // 两层资源
  const gy = 3.45, gb = 8.1 / 80;
  T(s, "GPU 显存 80 GB", 0.5, gy - 0.3, 3, 0.26, { size: 11, bold: true });
  let x = 0.5;
  [["权重（FP8）", 27, K1, WHITE], ["draft", 3.7, K2, WHITE], ["KV 池：attention 层给每个 token 存的缓存", 19.5, K3, TXT], ["状态池：GDN 层的快照", 12, K4, TXT], ["工作区和余量", 17.8, WHITE, MUTED]].forEach(([n, g, c, tc]) => {
    B(s, n, x, gy, g * gb - 0.03, 0.5, { fill: c, color: tc, size: n === "draft" ? 8 : 9.5, margin: n === "draft" ? 0 : 3, rect: true, line: LINE, noline: c !== WHITE, dash: "dash" });
    x += g * gb;
  });
  T(s, "主机内存", 9.2, gy - 0.3, 3, 0.26, { size: 11, bold: true });
  B(s, "第二层缓存（HiCache）", 9.2, gy, 3.63, 0.5, { fill: OTHER_T, line: OTHER, size: 10.5, rect: true });
  A(s, 8.63, gy + 0.25, 9.17, gy + 0.25, { both: true, color: OTHER });
  // 两张卡片：模型、负载
  const cy = 4.45, ch = 1.62, cw2 = 6.05;
  R(s, 0.5, cy, cw2, ch, { fill: WHITE, line: LIGHT2 });
  T(s, "模型：两类层混在一起", 0.68, cy + 0.08, 5.6, 0.3, { size: 13, bold: true });
  for (let i = 0; i < 64; i++) R(s, 0.68 + i * 0.088, cy + 0.46, 0.07, 0.2, { fill: i % 4 === 3 ? K1 : K3 });
  R(s, 0.68, cy + 0.78, 0.14, 0.12, { fill: K3 }); T(s, "48 层 GDN（线性注意力）：没有逐 token 的 KV，每个请求带一份固定大小的状态", 0.88, cy + 0.72, 5.55, 0.24, { size: 10 });
  R(s, 0.68, cy + 1.04, 0.14, 0.12, { fill: K1 }); T(s, "16 层全注意力：每个 token 存一份 KV", 0.88, cy + 0.98, 5.55, 0.24, { size: 10 });
  T(s, "每层后面接 MLP。不是 MoE。", 0.88, cy + 1.24, 5.55, 0.24, { size: 10, color: MUTED });
  const cx = 0.5 + cw2 + 0.23;
  R(s, cx, cy, cw2, ch, { fill: WHITE, line: LIGHT2 });
  T(s, "负载：agent 会话，上下文长，每轮只多一小段", cx + 0.18, cy + 0.08, 5.7, 0.3, { size: 13, bold: true });
  B(s, "和之前的请求重合的前缀：平均约 14K token", cx + 0.18, cy + 0.46, 4.1, 0.3, { fill: OURS_T, line: OURS, size: 10, rect: true });
  B(s, "新增约 5K", cx + 4.28, cy + 0.46, 1.45, 0.3, { fill: BASE_T, line: BASE, size: 10, rect: true });
  T(s, "命中缓存就只算新增的一段，所以缓存是第一杠杆。", cx + 0.18, cy + 0.86, 5.7, 0.24, { size: 10 });
  T(s, "每个请求输出约 250 token，输入是输出的几十倍：prefill 的量远大于 decode。", cx + 0.18, cy + 1.12, 5.7, 0.24, { size: 10 });
  keyline(s, "三个杠杆：少算（缓存命中）、算得快（kernel 和量化）、一轮多出几个 token（speculative decoding）；调度决定过载时谁先跑");
  s.addNotes([
    "这页回答：一个请求从进来到出去经过哪几站，优化要看哪里。六站：入口（HTTP、tokenizer）→ 调度（排队，每一步决定跑 prefill 还是 decode、跑谁）→ 前缀匹配（查前面多少 token 已经算过）→ prefill（把没算过的算一遍）→ decode（一轮一轮出 token）→ 写回缓存。",
    "两层资源：GPU 显存 80 GB 里放权重、draft 模型、KV 池和 GDN 状态池；主机内存做第二层缓存。",
    "模型：64 层，48 层是 GDN（线性注意力，带递推状态），16 层是全注意力（带 KV），每层后面接 MLP；不是 MoE。所以前缀缓存要同时管两种东西：逐 token 的 KV 和整份的状态快照。",
    "负载：Claude Code 会话的回放。64 棵会话树的一次回放里，平均上下文约 19K token（中位 22K，最长 41K），其中约 14K 是和之前请求重合的前缀，新增约 5K，输出约 250 token。",
  ].join("\n"));
}

// =====================================================================================================
// 2 总览（二）：优化地图（和上一页的站点对应）
{
  const s = page("总览", "优化地图：沿着请求的路径五个站点，加两件横跨全程的事", "效果的出处见各节；对照都在同一张卡、同一份负载上");
  const GOOD = "0B7A63";
  const o128 = PTS.ours.find((p) => p.c === 128), o32 = PTS.ours.find((p) => p.c === 32), b32 = PTS.b0.find((p) => p.c === 32), bsat = Math.max(...PTS.b0.map((p) => p.tput));
  const CARDS = [
    ["调度", "过载时长请求挡住所有人；prefill 连着跑，decode 拿不到轮次", "短 prefill 优先；prefill 每算一段就让 decode 一轮", "过载吞吐 +36%；最慢 10% 用户的速度 2–3 倍"],
    ["前缀缓存", "GDN 状态只能从有快照的位置接着算，默认的快照位置下一轮用不上", "decode 不留快照；prefill 每个 chunk 末尾留一份", "命中率贴着理想上界"],
    ["Prefill", "受算力限制，时间六成在 FP8 GEMM", "attention 直接读 fp8 的 KV；量化和激活并进相邻算子", "到功耗墙下上限的 68%"],
    ["Decode", "受显存带宽限制，每轮把 24 GB 权重读一遍", "先优化随路数涨的项；用 NVFP4 副本少读字节", "到带宽上限的 51%–57%"],
    ["Speculative decoding", "每轮时间基本固定，自带的 MTP 头每轮接受得少", "换成 DFlash2 draft 模型；verify 时状态只存输入", "每轮多接受约 0.8 个 token"],
  ];
  const gp = 0.14, cwd = (12.33 - 4 * gp) / 5, cy = 1.5, ch = 2.95;
  CARDS.forEach(([n, bn, how, eff], i) => {
    const x = 0.5 + i * (cwd + gp);
    R(s, x, cy, cwd, ch, { fill: WHITE, line: LIGHT2 });
    B(s, n, x, cy, cwd, 0.42, { fill: OURS_T, line: OURS, size: 12.5, bold: true, rect: true });
    T(s, "瓶颈", x + 0.14, cy + 0.52, 1, 0.2, { size: 9, bold: true, color: MUTED });
    T(s, bn, x + 0.14, cy + 0.72, cwd - 0.28, 0.72, { size: 10, valign: "top", lsm: 1.05 });
    T(s, "做法", x + 0.14, cy + 1.42, 1, 0.2, { size: 9, bold: true, color: MUTED });
    T(s, how, x + 0.14, cy + 1.62, cwd - 0.28, 0.6, { size: 10, valign: "top", lsm: 1.05 });
    T(s, eff, x + 0.14, cy + 2.28, cwd - 0.28, 0.56, { size: 10.5, bold: true, color: GOOD, valign: "top", lsm: 1.05 });
    if (i < 4) T(s, "›", x + cwd - 0.02, cy + 0.08, gp + 0.04, 0.26, { size: 12, color: LINE, align: "center" });
  });
  [["内存管理", "KV 池放不下几十棵会话树的上下文", "按位宽重新分显存，主机内存做第二层；GDN 状态按瓶颈管，不按越省越好", "KV 池 2.7 倍"],
   ["精度和量化", "H100 没有 FP4 乘法：NVFP4 权重 decode 快，prefill 慢 2.6 倍", "位宽按瓶颈选：FP8 prefill + NVFP4 decode 副本；精度分两级验证", "低并发每用户速度 +11%–15%，GSM8K 不变"]].forEach(([n, bn, how, eff], i) => {
    const y = cy + ch + 0.14 + i * 0.72;
    R(s, 0.5, y, 12.33, 0.62, { fill: WHITE, line: LIGHT2 });
    B(s, n, 0.5, y, 1.6, 0.62, { fill: OTHER_T, line: OTHER, size: 12, bold: true, rect: true });
    T(s, bn, 2.25, y, 3.3, 0.62, { size: 10, lsm: 1.05 });
    T(s, how, 5.7, y, 4.1, 0.62, { size: 10, lsm: 1.05 });
    T(s, eff, 9.95, y, 2.8, 0.62, { size: 10.5, bold: true, color: GOOD, lsm: 1.05 });
  });
  keyline(s, "合起来（同一张卡、同样的 FP8 权重，对 SGLang main 默认参数）：饱和吞吐 " + kk(bsat) + " → " + kk(o128.tput) + " tok/s；32 棵会话树时首 token 等待 p90 " + Math.round(b32.t90) + " s → " + o32.t90.toFixed(1) + " s", 6.3);
  s.addNotes([
    "这页是全篇的目录：上面五张卡片沿着请求的路径排（和上一页的站点对应），下面两条是横跨全程的事。后面每一节讲其中一格：瓶颈是什么，我们用什么做法，效果是多少。",
    "效果的出处：命中率见「前缀缓存」一节；KV 池 23.9 万 → 63.8 万 token；过载吞吐是 128 棵先到先服务 30.8K → 短 prefill 优先 41.8K，最慢 10% 用户的速度是 48 棵起 x7 对 x6 的 Interactivity p90 1.9–2.9 倍；prefill 端到端 17.1K tok/s 对功耗墙下的上限 25.2K；decode 每轮 15.8 / 21.1 ms 对上限 9.0 / 10.8 ms；DFlash2 每轮多接受约 0.8 个 token；低并发变体 1 / 8 / 16 棵 Interactivity p50 比 x6 高 11% / 12% / 15%。",
    "合起来：对照是 SGLang main、官方 FP8 权重 + 自带 MTP、默认参数（" + PTS.b0.map((p) => p.c + " 棵 " + p.tput).join("，") + " tok/s）；我们的 x6：" + PTS.ours.map((p) => p.c + " 棵 " + p.tput).join("，") + "。",
  ].join("\n"));
}

// =====================================================================================================
// 3 负载和评测
{
  const s = page("负载和评测", "评测：把录制的 agent 会话整棵回放，同时活着的会话树数就是负载档位", "回放 harness：scripts/wtR；数据集是 AgentX 的 Claude Code 会话轨迹");
  // 左：一棵会话树
  T(s, "一棵会话树", 0.5, 1.5, 4, 0.3, { size: 13, bold: true });
  const my = 2.35, nx = (i) => 1.0 + i * 1.25, dot = (x, y, c) => R(s, x - 0.13, y - 0.13, 0.26, 0.26, { fill: c, ellipse: true });
  for (let i = 0; i < 5; i++) { if (i < 4) A(s, nx(i) + 0.15, my, nx(i + 1) - 0.15, my, { color: K1 }); dot(nx(i), my, K1); }
  T(s, "主 agent：一轮接一轮，每轮的上下文 = 上一轮 + 新增的一小段", 0.6, my - 0.6, 6.6, 0.26, { size: 10.5 });
  const sy = 3.3;
  A(s, nx(1) + 0.08, my + 0.14, nx(1) + 0.55, sy - 0.14, { color: K2 });
  for (let i = 0; i < 3; i++) { const x = nx(1) + 0.65 + i * 0.95; if (i < 2) A(s, x + 0.15, sy, x + 0.8, sy, { color: K2 }); dot(x, sy, K2); }
  A(s, nx(1) + 0.65 + 2 * 0.95 + 0.1, sy - 0.14, nx(4) - 0.1, my + 0.15, { color: K2, dash: "dash" });
  T(s, "子 agent：从分叉点另起一段上下文，做完把结果交回", nx(1) + 0.4, sy + 0.2, 5.2, 0.26, { size: 10.5 });
  T(s, "请求按录制时的先后依赖和间隔发出，不是固定并发地压", 0.6, sy + 0.62, 6.6, 0.26, { size: 10.5, color: MUTED });
  // 左下：N 棵同时活着
  T(s, "负载档位 = 同时活着的会话树数", 0.5, 4.6, 6, 0.3, { size: 13, bold: true });
  [1, 8, 16, 32, 48, 64, 80, 96, 128].forEach((n, i) => B(s, String(n), 0.6 + i * 0.72, 5.0, 0.62, 0.36, { fill: n <= 64 ? OURS_T : BASE_T, line: n <= 64 ? OURS : BASE, size: 11, bold: true }));
  T(s, "64 棵以内 GPU 还有空闲", 0.6, 5.42, 4.2, 0.24, { size: 10, color: "0B7A63" });
  T(s, "80 棵起过载", 0.6 + 6 * 0.72, 5.42, 2.2, 0.24, { size: 10, color: BASE });
  // 右：三个指标
  const mx = 7.75, mw = 5.08;
  T(s, "看三个指标", mx, 1.5, 4, 0.3, { size: 13, bold: true });
  [["吞吐", "（输入 + 输出 token）÷ 时间 ÷ GPU 数", "这张卡能带多大的负载"],
   ["Interactivity", "1 ÷ 相邻两个输出 token 的间隔；看中位数（p50）和最慢 10%（p90）", "每个用户每秒看到几个 token"],
   ["TTFT", "从发出请求到第一个输出 token，包含排队", "用户等多久才开始出字"]].forEach(([n, d, w], i) => {
    const y = 1.95 + i * 1.12;
    R(s, mx, y, mw, 0.98, { fill: WHITE, line: LIGHT2 });
    R(s, mx, y, 0.07, 0.98, { fill: [OTHER, OURS, BASE][i] });
    T(s, n, mx + 0.22, y + 0.06, 2.2, 0.3, { size: 13, bold: true });
    T(s, w, mx + 0.22, y + 0.36, mw - 0.4, 0.26, { size: 11 });
    T(s, d, mx + 0.22, y + 0.64, mw - 0.4, 0.26, { size: 9.5, color: MUTED });
  });
  T(s, "每个结果都是三者一起看：吞吐上去了，如果首 token 要等一分钟，不算数。", mx, 5.35, mw, 0.5, { size: 10.5, valign: "top" });
  keyline(s, "每个点新起服务，预热 5 分钟 + 计分 15 分钟；所有对照在同一张卡上跑同一份负载");
  s.addNotes([
    "这页回答：结果是怎么量的。负载是 AgentX 数据集里录制的 Claude Code 会话：一棵会话树 = 一个主 agent 的多轮对话，中途会派出子 agent。回放时按录制的先后依赖和间隔发请求，N 棵同时活着，N 就是负载档位（1 到 128）。",
    "三个指标：吞吐（输入 + 输出 token 每秒每 GPU）、Interactivity（1 ÷ TPOT，每个用户的输出速度，看 p50 和 p90）、TTFT（首 token 等待，含排队）。",
    "协议：每个点新起服务，预热 5 分钟后计分 15 分钟。64 棵以内 GPU 还有空闲，80 棵起过载（所有请求都在排队）。",
  ].join("\n"));
}

// =====================================================================================================
// 4 前缀缓存（一）：设计取舍——GDN 状态快照留在哪、留几份
{
  const s = page("前缀缓存", "GDN 状态只能从有快照的位置接着算：快照留在哪、留几份，决定命中多少", "机制：读 SGLang main 的前缀缓存代码（notes/gdn-prefix-cache-lag.md）；实测：分窗口回放并发 8 / 16、端到端回放 64 棵（README）");
  B(s, [{ text: "KV（16 层全注意力）", options: { bold: true } }, { text: "：逐 token 存，公共前缀多长就能复用多长" }], 0.5, 1.48, 6.05, 0.4, { fill: LIGHT, line: LIGHT2, size: 11, align: "left", margin: 8 });
  B(s, [{ text: "GDN 状态（48 层）", options: { bold: true } }, { text: "：只有「算到某个位置为止」的整份快照；没有快照的位置要从更早的快照重算" }], 6.78, 1.48, 6.05, 0.4, { fill: LIGHT, line: LIGHT2, size: 11, align: "left", margin: 8 });
  const X0 = 3.25, PW = 3.6, OW = 0.7, H = 0.26, C1 = 7.95, C2 = 9.75, C3 = 11.75;
  const GOOD = "0B7A63";
  [["快照留在哪", 0.5, 2.6], ["一个请求留下的快照（▲）", X0, PW + OW], ["下一轮", C1, 1.7], ["分叉、共用前缀的请求", C2, 1.9], ["每条路径留几份", C3, 1.08]].forEach(([h, x, w]) => T(s, h, x, 2.08, w, 0.26, { size: 10, bold: true, color: MUTED }));
  A(s, 0.5, 2.37, 12.83, 2.37, { noarrow: true, color: LINE, w: 1 });
  const row = (y, head, sub, param, snaps, v1, v2, v3, final) => {
    if (final) { R(s, 0.5, y - 0.1, 12.33, 0.98, { fill: "F1FBF7", line: OURS, lw: 1.25 }); B(s, "最终配置", 0.62 + cw(head, 12) + 0.12, y + 0.01, 0.8, 0.22, { fill: OURS, noline: true, color: WHITE, size: 9, bold: true, r: 0.11, margin: 0 }); }
    T(s, head, 0.62, y - 0.03, 2.6, 0.3, { size: 12, bold: true });
    T(s, sub, 0.62, y + 0.27, 2.55, 0.24, { size: 10.5 });
    T(s, param, 0.62, y + 0.53, 2.6, 0.22, { size: 8.5, color: MUTED, font: FM });
    B(s, "prompt", X0, y + 0.08, PW - 0.02, H, { fill: K4, line: LINE, size: 9, rect: true, margin: 0 });
    B(s, "输出", X0 + PW, y + 0.08, OW - 0.02, H, { fill: WHITE, line: LINE, size: 9, rect: true, margin: 0, dash: "dash" });
    snaps.forEach((f) => T(s, "▲", X0 + f * PW - 0.12, y + 0.08 + H - 0.02, 0.24, 0.2, { size: 10, color: HL, align: "center" }));
    [[v1, C1, 1.7], [v2, C2, 1.9], [v3, C3, 1.08]].forEach(([v, x, w]) => T(s, v[1], x, y - 0.02, w, 0.72, { size: 10.5, bold: v[0] !== 0, color: v[0] > 0 ? GOOD : v[0] < 0 ? BASE : TXT, valign: "top", lsm: 1.05 }));
  };
  row(2.52, "默认", "decode 每 256 token 留一份", "level 2 · track interval 256", [1.085],
    [-1, "晚一轮：上一轮新增的那段要重算"], [-1, "接不上，GDN 从头算"], [0, "1 份\n在输出里"]);
  row(3.5, "只在 prompt 末尾留", "decode 不留", "--mamba-track-interval 1048576", [1.0],
    [1, "接得上：只算新增的一段"], [-1, "接不上：快照在分叉点后面"], [0, "1 份"]);
  row(4.48, "每个 chunk 末尾都留", "decode 不留", "再加 --hybrid-cache-checkpoints-level 3", [0.25, 0.5, 0.75, 1.0],
    [1, "接得上：只算新增的一段"], [1, "从最近的快照接上，最多重算一个 chunk"], [0, "每 8K token\n1 份"], true);
  T(s, [{ text: "为什么 decode 不留：", options: { bold: true } }, { text: "下一轮的 prompt 接的是 prompt 末尾，输出中间的快照谁也用不上。  " },
    { text: "为什么不止留 1 份：", options: { bold: true } }, { text: "agent 负载里子 agent 分叉、共用系统提示的请求，公共前缀停在别人 prompt 的中间。  " },
    { text: "代价：", options: { bold: true } }, { text: "一份状态 78 MB ≈ 2.4K token 的 KV，按 8K 一份留，只比同一段 KV 多占三成。" }], 0.5, 5.56, 12.33, 0.6, { size: 10, valign: "top", lsm: 1.08 });
  keyline(s, "实测：每条路径只留 1 份 → 每个 chunk 留一份，命中 0.70 → 0.78；限成 2 份少 1.5 个点。都是 SGLang main 现成的参数");
  s.addNotes([
    "这页回答：混合模型的前缀缓存难在哪，快照该怎么留。全注意力层的 KV 是逐 token 的，公共前缀多长就能复用多长。GDN 层的状态是一份「算到某个位置为止」的快照，下一个请求只能从有快照的位置接着算；没有快照的地方，KV 再全也得把 GDN 部分重算。所以设计问题是：快照留在哪、每条路径留几份。",
    "默认（checkpoint level 2 + track interval 256）：prompt 末尾的快照被推迟，请求结束时留下的是 decode 过程中每 256 token 的那个快照，位置在输出里。下一轮的公共前缀到不了输出里，用不上；它能用的只有更早一轮留下的，所以命中总是晚一轮。真实例子：某个会话第 0 轮上下文 35,310 token，默认配置下第 1 轮命中 0，第 2 轮命中 35,264。",
    "第二行：track interval 调到超过任何上下文，decode 不再产生快照，请求结束时留下的就是 prompt 末尾那一份。续轮接得上。但前缀只部分重合的请求（子 agent 分叉、不同会话共用系统提示和工具定义）公共前缀停在别人 prompt 的中间，末尾那份在分叉点后面，用不上。",
    "第三行是最终配置：再加 level 3，每个 prefill chunk（8192 token）末尾都留一份，每条路径不设上限。分叉的请求从最近的快照接上，最多重算一个 chunk。",
    "实测：分窗口回放并发 8 / 16，每条路径 1 份（level 2 + track interval）对 level 3，命中 0.707 / 0.696 对 0.785 / 0.780，吞吐 +18% / +22%（完整 AgentX 上 +3.5% / +5%）。端到端回放 64 棵，每条路径限 2 份（--mamba-max-states-per-path 2）命中 0.695，对不限的 0.710 少 1.5 个点。最终配置上严格限 1 份的整条曲线没有测。",
    "代价：一份状态（bf16）约 78 MB，fp8 的 KV 是每 token 32.8 KB，所以一份状态约等于 2.4K token 的 KV；8192 token 的 KV 是 269 MB，状态多占 29%。更密没有好处：chunk 降到 4096，64 棵的命中反而少 0.5 个点。",
    "回放里下一轮的 prompt 用的是录制的 assistant 输出，不是这次服务生成的，所以 decode 末尾的快照在回放里一定用不上；真实流量里如果客户端原样带回输出，decode 末尾留一份是有用的，那是另一种取舍。",
  ].join("\n"));
}

// =====================================================================================================
// 5 前缀缓存（二）：命中率对理想上界
{
  const pts = LEVELS.map((c) => [c, oursAt(c)]).filter(([, d]) => d);
  const gapOf = (d) => (d.ideal - d.hit) * 100, lo = pts.filter(([c]) => +c <= 32), hi = pts.filter(([c]) => +c >= 64);
  const rg = (v) => { const a = Math.min(...v), b = Math.max(...v); return Math.round(a) === Math.round(b) ? String(Math.round(a)) : Math.round(a) + "–" + Math.round(b); };
  const s = page("前缀缓存", "命中率贴着理想上界：32 棵以内只差 " + rg(lo.map(([, d]) => gapOf(d))) + " 个点，64 棵起多出来的是缓存被挤掉", "数据：端到端回放，单卡 H100，每点一到三次的均值（results/wtE-means.json、results/wtE-tail-*.txt）");
  // 左：命中率对理想上界
  T(s, "缓存命中率（命中的 token ÷ 输入 token）", 0.5, 1.5, 7.6, 0.3, { size: 13, bold: true });
  const px0 = 1.05, py0 = 2.0, pw = 6.95, ph = 3.55, YM = 0.9;
  const PX = (i) => px0 + pw * (i + 0.5) / LEVELS.length, PY = (v) => py0 + ph - ph * v / YM;
  const kneeX = (PX(LEVELS.indexOf("64")) + PX(LEVELS.indexOf("80"))) / 2;
  R(s, kneeX, py0, px0 + pw - kneeX, ph, { fill: "FFF6F0" });
  [0, 0.2, 0.4, 0.6, 0.8].forEach((v) => { A(s, px0, PY(v), px0 + pw, PY(v), { noarrow: true, color: v ? LIGHT2 : MUTED, w: 0.75 }); T(s, v ? v.toFixed(1) : "0", px0 - 0.5, PY(v) - 0.12, 0.42, 0.24, { size: 9.5, color: MUTED, align: "right" }); });
  LEVELS.forEach((c, i) => T(s, c, PX(i) - 0.3, py0 + ph + 0.04, 0.6, 0.24, { size: 9.5, color: MUTED, align: "center" }));
  T(s, "同时活着的会话树数", px0, py0 + ph + 0.28, pw, 0.24, { size: 9.5, color: MUTED, align: "center" });
  A(s, kneeX, py0, kneeX, py0 + ph, { noarrow: true, color: BASE, w: 1, dash: "dash" });
  T(s, "GPU 还有空闲", kneeX - 2.1, py0 + 0.02, 2.0, 0.24, { size: 9.5, color: "0B7A63", align: "right" });
  T(s, "过载", kneeX + 0.1, py0 + 0.02, 1.5, 0.24, { size: 9.5, color: BASE });
  const line = (arr, col, o = {}) => arr.forEach(([i, v], k) => {
    if (k) A(s, PX(arr[k - 1][0]), PY(arr[k - 1][1]), PX(i), PY(v), { noarrow: true, color: col, w: o.w || 2, dash: o.dash });
  });
  const dots = (arr, col, hollow) => arr.forEach(([i, v]) => R(s, PX(i) - 0.06, PY(v) - 0.06, 0.12, 0.12, { fill: hollow ? WHITE : col, line: col, lw: 1.25, ellipse: true }));
  const idl = pts.map(([c, d]) => [LEVELS.indexOf(c), d.ideal]), our = pts.map(([c, d]) => [LEVELS.indexOf(c), d.hit]);
  const bas = LEVELS.map((c) => [c, baseAt(c)]).filter(([, d]) => d).map(([c, d]) => [LEVELS.indexOf(c), d.hit]);
  line(bas, BASE); dots(bas, BASE);
  line(idl, HL, { dash: "dash", w: 1.5 });
  line(our, OURS, { w: 2.5 }); dots(our, OURS);
  T(s, "理想上界：和之前请求的最长公共前缀全部命中", PX(0) - 0.1, PY(0.9) + 0.02, 4.3, 0.24, { size: 10, bold: true, color: HL });
  T(s, "我们：一路贴着上界", PX(3) + 0.15, PY(0.66), 2.6, 0.24, { size: 10.5, bold: true, color: "0B7A63" });
  const b16 = baseAt("16"), b64 = baseAt("64");
  T(s, "main 默认：一开始就低 9–16 个点（快照晚一轮）；32 棵起 KV 池放不下，掉到接近 0", PX(0) - 0.1, PY(0.36), 2.15, 0.85, { size: 10, bold: true, color: BASE, valign: "top" });
  // 右：差距按来源拆
  const rx = 8.55, rw = 4.28;
  T(s, "没接上的 token 差在哪（占输入 token 的百分点）", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  const GL = ["1", "32", "64", "96", "128"].filter((c) => gapAt(c));
  const bx = rx + 0.75, bwid = 2.2, GM = 4.5, by0 = 2.3, brh = 0.5;
  R(s, rx, 1.9, 0.14, 0.12, { fill: K2 }); T(s, "只差一段（分叉等）", rx + 0.2, 1.84, 1.5, 0.24, { size: 9.5 });
  R(s, rx + 1.75, 1.9, 0.14, 0.12, { fill: BASE }); T(s, "整段前缀没接上（被挤出缓存）", rx + 1.95, 1.84, 2.3, 0.24, { size: 9.5 });
  GL.forEach((c, i) => {
    const g = gapAt(c), y = by0 + i * brh, a = g[0] + g[1], b = g[2];
    T(s, c + " 棵", rx, y, 0.7, 0.32, { size: 10.5, bold: true });
    R(s, bx, y + 0.03, bwid * a / GM, 0.26, { fill: K2 });
    if (b > 0.02) R(s, bx + bwid * a / GM + 0.02, y + 0.03, bwid * b / GM, 0.26, { fill: BASE });
    T(s, (a + b).toFixed(1), bx + bwid * (a + b) / GM + 0.1, y, 1.1, 0.32, { size: 10.5 });
  });
  const ty = by0 + GL.length * brh + 0.15;
  T(s, [{ text: "灰色约 1 个点，各档都一样：", options: { bold: true } }, { text: "子 agent 第一次分叉时，分叉点落在来源请求两个快照之间，只能从前一个快照重算。更密的快照和两个调度补丁都试过，没有拿回来。", options: { breakLine: true } },
    { text: "橙色随并发涨：", options: { bold: true, color: BASE } }, { text: "32 棵以内几乎没有，64 棵起会话树多到缓存放不下，早的前缀被挤掉。这一块靠容量解决，见下一节。", options: { breakLine: true } },
    { text: "逐请求统计；也有请求命中比树内的理想值高，所以左图的净差距比这里小。", options: { color: MUTED } }], rx, ty, rw, 1.95, { size: 10, valign: "top", lsm: 1.08 });
  keyline(s, "结论：缓存这一层基本到头（理想上界的 96%–98%）；再往上要靠容量和算力");
  s.addNotes([
    "这页回答：修好之后缓存离理想还有多远，差的部分是什么、会不会随负载变。理想上界 = 每个请求和这棵会话树里已经发过的请求的最长公共前缀全部命中；第一轮和新分叉出来的部分本来就没有可复用的，所以上界不是 1。",
    "我们（命中 / 理想）：" + pts.map(([c, d]) => c + " 棵 " + d.hit + " / " + d.ideal).join("，") + "。main 默认（FP8 权重 + MTP）：" + LEVELS.map((c) => [c, baseAt(c)]).filter(([, d]) => d).map(([c, d]) => c + " 棵 " + d.hit + " / " + d.ideal).join("，") + "。",
    "差距按「没命中的那段有多长」分三类（百分点；≤ 512 / 513–16K / > 16K）：" + GL.map((c) => c + " 棵 " + gapAt(c).map((v) => v.toFixed(2)).join(" / ")).join("，") + "。513–16K 那一类在 64 棵是 1.0–1.2 个点，其中子 agent 第一次分叉 0.66–0.69、同前缀的请求同时在跑 0.12–0.30、分叉后的下一轮 0.07–0.15。> 16K 是整段前缀都没命中，来自缓存被挤掉，随并发涨。",
    "试过的修法：prefill chunk 从 8192 降到 4096（快照更密）、在分叉点切 chunk、挡住同前缀的请求——64 棵的命中没有变好，不采用。",
  ].join("\n"));
}

// =====================================================================================================
// 6 内存管理
{
  const r2 = (wtE["o5-x5"] || {})["64"], r5 = (wtE["o8-x5-hicr5"] || {})["64"];
  const s = page("内存管理", "80 GB 显存重新分配：KV 池 2.7 倍；主机内存做第二层，接住被挤掉的前缀", "显存分区读服务启动日志；命中数据：端到端回放 64 棵（results/wtE-means.json）");
  const bx = 0.5, bw = 12.33, gb = bw / 80;
  const bar = (y, head, segs) => {
    T(s, head, bx, y, 9, 0.3, { size: 12, bold: true });
    let x = bx;
    segs.forEach(([n, g, c, tc, dash]) => { B(s, n, x, y + 0.34, g * gb - 0.03, 0.56, { fill: c, color: tc || TXT, size: 10, rect: true, noline: !dash, line: LINE, dash: dash ? "dash" : "solid" }); x += g * gb; });
  };
  bar(1.5, "main 默认", [["权重", 27, K1, WHITE], ["KV 池（bf16）：23.9 万 token", 15.6, K2, WHITE], ["GDN 状态（fp32）和其它缓冲", 18.5, K3], ["没分配 18.9 GB", 18.9, WHITE, MUTED, true]]);
  bar(2.6, "我们的配置", [["权重", 27, K1, WHITE], ["draft", 3.7, "5F7A99", WHITE], ["KV 池（fp8）：63.8 万 token", 19.5, OURS, WHITE], ["GDN 状态（bf16）", 12, K3], ["其它缓冲", 9.9, K4], ["余量 7.9", 7.9, WHITE, MUTED, true]]);
  A(s, 6.7, 3.52, 6.7, 5.2, { color: OTHER, dash: "dash", w: 1 });
  [["①  KV 从 bf16 改成 fp8", "同样的显存放两倍的 token"], ["②  GDN 状态从 fp32 改成 bf16", "每份快照小一半，腾给 KV 池"], ["③  显存占比 0.77 → 0.90", "把原来没分配的 11 GB 收回来"]].forEach(([h, d], i) => {
    const x = 0.5 + i * 4.16;
    R(s, x, 3.72, 4.0, 0.72, { fill: WHITE, line: LIGHT2 });
    T(s, h, x + 0.14, 3.76, 3.75, 0.3, { size: 11.5, bold: true });
    T(s, d, x + 0.14, 4.06, 3.75, 0.3, { size: 10, color: MUTED });
  });
  // 第二层：主机内存
  T(s, "第二层：主机内存（HiCache）", 0.5, 4.86, 6, 0.3, { size: 12, bold: true });
  B(s, "主机内存 194 GB：存被挤出显存的 KV 和 GDN 状态", 0.5, 5.22, 7.6, 0.56, { fill: OTHER_T, line: OTHER, size: 10.5, rect: true });
  T(s, "显存满了先挪到主机内存，再次用到时读回，比重算快；拷贝只占约 2% 的 GPU 时间。", 8.35, 5.22, 4.48, 0.56, { size: 10.5 });
  keyline(s, "先满的是 KV，不是 GDN 状态：状态池单独加到 3 倍命中不变" + (r2 && r5 ? "；主机缓存 78 → 194 GB，64 棵的命中 " + r2.hit.toFixed(3) + " → " + r5.hit.toFixed(3) : "") + "。容量只在拐点上起作用");
  s.addNotes([
    "这页回答：缓存放在哪、够不够放。显存里三样东西抢地方：权重、KV 池（全注意力层给每个 token 存的缓存）、GDN 状态池。默认配置下 KV 用 bf16、状态用 fp32、SGLang 自动取的显存占比是 0.77，还有 18.9 GB 没分配，KV 池只有 23.9 万 token，放不下几十棵会话树（每棵的上下文 2–4 万 token）。",
    "三个改动：KV 改 fp8（--kv-cache-dtype fp8_e4m3），GDN 状态改 bf16，显存占比提到 0.90（--mem-fraction-static 0.90）。KV 池到 63.8 万 token，是原来的 2.7 倍。",
    "第二层：HiCache 把被挤出显存的 KV 和状态放到主机内存（--enable-hierarchical-cache，--hicache-ratio 5，约 194 GB），再次用到时读回显存。两个主机池按同一个倍数给就配平，决定命中的是 KV 主机池。",
    "效果只在拐点上明显：64 棵时主机缓存 78 / 156 / 194 / 234 GB 的命中是 0.699 / 0.710 / 0.716 / 0.721。32 棵以内显存自己就放得下，96 棵以上过载、再大也不够。",
    "谁先满：每个配置里满的都是 KV 主机池（122 万 / 122 万 token）。把状态池单独加到 3 倍（961 槽），命中 0.699 对 0.698–0.699，只用了 336 槽。位宽对精度的影响见「精度和量化」一节。",
  ].join("\n"));
}

// =====================================================================================================
// 7 内存管理（二）：GDN 状态的内存，三个设计取舍
{
  const s = page("内存管理", "GDN 状态的内存：三个取舍，都按「瓶颈在哪」定，不按「越省越好」定", "实测：端到端回放 64 / 128 棵、decode 微基准、GSM8K 1319 题（README「128 棵」「ReplaySSM」「主机缓存」各段）");
  const GOOD = "0B7A63", cy = 1.5, ch = 4.6, cwd = 4.0;
  const card = (i, head, why, pick, meas) => {
    const x = 0.5 + i * 4.165;
    R(s, x, cy, cwd, ch, { fill: WHITE, line: LIGHT2 });
    R(s, x, cy, cwd, 0.06, { fill: HL });
    T(s, head, x + 0.16, cy + 0.14, cwd - 0.3, 0.34, { size: 12.5, bold: true });
    T(s, "第一性原理", x + 0.16, cy + 2.2, 2, 0.22, { size: 9, bold: true, color: MUTED });
    T(s, why, x + 0.16, cy + 2.44, cwd - 0.32, 0.86, { size: 10.5, valign: "top", lsm: 1.08 });
    T(s, "我们的选择", x + 0.16, cy + 3.3, 2, 0.22, { size: 9, bold: true, color: MUTED });
    T(s, pick, x + 0.16, cy + 3.52, cwd - 0.32, 0.46, { size: 11, bold: true, color: GOOD, valign: "top", lsm: 1.05 });
    T(s, meas, x + 0.16, cy + 4.02, cwd - 0.32, 0.5, { size: 9.5, color: MUTED, valign: "top", lsm: 1.05 });
    return x + 0.16;
  };
  const cell = (x, y, w, t, fill, tc, line) => B(s, t, x, y, w - 0.03, 0.28, { fill, color: tc || TXT, size: 8.5, rect: true, margin: 0, noline: !line, line });
  // ① 每个在跑的请求占几个状态槽
  {
    const x = card(0, "① 一个在跑的请求占几个状态槽",
      "多放请求进来不增加算力。过载时 GPU 已经满了，多跑的请求只是把等待从排队挪到 decode：吞吐不变，每个人更慢。",
      "保持每请求 5 个、32 个同时跑；排队交给调度（短 prefill 优先）",
      "128 棵实测，放到 48 个同时跑：吞吐并列，每用户速度 −25%，首 token 等待 p90 −35%");
    T(s, "现在：每请求 5 个，160 槽 → 32 个请求同时跑", x, cy + 0.6, 3.7, 0.22, { size: 9.5 });
    [["活动", K1, WHITE], ["缓存快照", K3], ["缓存快照", K3], ["tracking", K4], ["tracking", K4]].forEach(([t, c, tc], i) => cell(x + i * 0.735, cy + 0.85, 0.735, t, c, tc));
    T(s, "省槽的做法：每请求 2 个（或用到时再分配）→ 48 个", x, cy + 1.32, 3.7, 0.22, { size: 9.5 });
    [["活动", K1, WHITE], ["缓存快照", K3]].forEach(([t, c, tc], i) => cell(x + i * 0.735, cy + 1.57, 0.735, t, c, tc));
  }
  // ② verify 时状态怎么存：ReplaySSM × DFlash2
  {
    const x = card(1, "② verify 时 GDN 状态怎么存",
      "状态是输入的确定函数，存输入比存整份状态小得多。decode 受显存带宽限制，每轮少搬内存就是快。",
      "ReplaySSM 和 DFlash2 一起开：一个管状态怎么存，一个管谁出草稿",
      "8 路 decode 每轮 −8%，GSM8K 不变。省的是带宽；状态槽仍按每请求 5 个算");
    T(s, "默认：每个草稿位置存一整份状态", x, cy + 0.6, 3.7, 0.22, { size: 9.5 });
    for (let i = 0; i < 8; i++) cell(x + i * 0.46, cy + 0.85, 0.46, "状态", K2, WHITE);
    T(s, "ReplaySSM：只存每步的输入，接受几个就重放几步", x, cy + 1.32, 3.7, 0.22, { size: 9.5 });
    cell(x, cy + 1.57, 0.46, "状态", K2, WHITE);
    for (let i = 0; i < 8; i++) cell(x + 0.52 + i * 0.2, cy + 1.57, 0.2, "", OURS_T, TXT, OURS);
    T(s, "8 步的输入", x + 0.52 + 8 * 0.2 + 0.08, cy + 1.57, 1.2, 0.28, { size: 9, color: GOOD });
  }
  // ③ 容量先给谁
  {
    const x = card(2, "③ 容量先给谁：KV 还是状态",
      "同一段上下文，状态快照只有 KV 的三成，而且先满的是 KV 主机池。为了省状态少留快照，丢的是命中。",
      "快照份数不设上限；主机内存的两个池按同一个倍数给",
      "64 棵实测：状态池单独加到 3 倍，命中不变；每条路径限 2 份，命中少 1.5 个点");
    T(s, "同一段 8K token 的上下文占多少内存", x, cy + 0.6, 3.7, 0.22, { size: 9.5 });
    const full = 2.5;
    B(s, "KV（fp8）：269 MB", x, cy + 0.85, full, 0.28, { fill: OURS, color: WHITE, size: 9, rect: true, margin: 0, noline: true });
    B(s, "", x, cy + 1.3, full * 78 / 269, 0.28, { fill: K2, rect: true, noline: true });
    T(s, "一份状态快照（bf16）：78 MB", x + full * 78 / 269 + 0.08, cy + 1.3, 2.6, 0.28, { size: 9 });
  }
  keyline(s, "省槽的做法（每请求 2 槽、lazy 分配）都测过：换来首 token，丢的是每用户速度，没进最终配置");
  s.addNotes([
    "这页回答：GDN 状态这块内存怎么管。三个取舍，每个都先问瓶颈在哪。",
    "① 每个在跑的请求占几个状态槽。main 的算法是每请求 5 个（1 个活动 + 2 个缓存快照 + 2 个 tracking），160 个槽只够 32 个请求同时跑（服务日志：max_running_requests is capped to 32 by the mamba state cache）。省槽的做法有两个：prefill-only 状态缓存（--radix-cache-skip-decode-insert，每请求 2 槽，能放 48 个）和 lazy 分配（--mamba-radix-cache-strategy extra_buffer_lazy，并发上限 21 → 37）。实测：128 棵、都带短 prefill 优先，每请求 2 槽 42.1K 对 41.8K tok/s（并列），每用户速度 p50 / p90 14.7 / 7.4 对 19.6 / 9.8，TTFT p90 11.1 对 17.1 s；lazy 在 AgentX 并发 16 上 TTFT 减半，每用户速度 −4% / −10%，吞吐 −3%，命中 0.678 → 0.651。原因：饱和时 GPU 时间 prefill 76% / decode 20% / 空闲 1%，算力已经用满，多放请求只改变等在哪。看重首 token 的场景可以换。",
    "② verify 时状态怎么存。DFlash2 一次出 8 个草稿 token，目标模型 verify 时默认给每个草稿位置存一整份 GDN 状态；ReplaySSM 只存每步的输入（ring buffer），接受几个就重放几步。两者不冲突：DFlash2 决定谁出草稿，ReplaySSM 决定 verify 时状态怎么存，最终配置两个都开（日志：GDN ReplaySSM ring buffers allocated, record_len=16, slots=33）。实测：8 路 decode 每轮 22.9 → 21.1 ms，1 路并列；GSM8K 0.945 对 0.947；长序列检查 16 / 16 一致。要说明：它省的是每轮搬的内存，不是容量——main 上状态槽仍按每请求 5 个算，并发上限还是 32。",
    "③ 容量先给谁。一份 bf16 状态约 78 MB；fp8 的 KV 每 token 32.8 KB，8192 token 是 269 MB。每个配置里满的都是 KV 主机池；状态池单独加到 3 倍命中不变（0.699 对 0.698–0.699，只用了 336 / 961 槽）；每条路径限 2 份少 1.5 个点（0.695 对 0.710）。所以快照不设上限，容量给 KV。",
    "没测的：最终配置上每条路径严格限 1 份的整条曲线。",
  ].join("\n"));
}

// =====================================================================================================
// 8 调度（一）：两个决定
{
  const s = page("调度", "调度每一步只做两个决定：谁先 prefill，prefill 和 decode 怎么轮", "机制：读 SGLang main 的 get_next_batch_to_run；实测：端到端回放 128 棵（README「过载时最大的一项是调度」）");
  const GOOD = "0B7A63", cy = 1.5, ch = 4.6, cwd = 6.05;
  const card = (i, head, why, pick, meas) => {
    const x = 0.5 + i * 6.28;
    R(s, x, cy, cwd, ch, { fill: WHITE, line: LIGHT2 });
    R(s, x, cy, cwd, 0.06, { fill: HL });
    T(s, head, x + 0.18, cy + 0.14, cwd - 0.36, 0.34, { size: 13, bold: true });
    T(s, "第一性原理", x + 0.18, cy + 2.2, 2, 0.22, { size: 9, bold: true, color: MUTED });
    T(s, why, x + 0.18, cy + 2.44, cwd - 0.36, 0.84, { size: 10.5, valign: "top", lsm: 1.08 });
    T(s, "我们的选择", x + 0.18, cy + 3.3, 2, 0.22, { size: 9, bold: true, color: MUTED });
    T(s, pick, x + 0.18, cy + 3.52, cwd - 0.36, 0.3, { size: 11.5, bold: true, color: GOOD, valign: "top" });
    T(s, meas, x + 0.18, cy + 3.92, cwd - 0.36, 0.56, { size: 9.5, color: MUTED, valign: "top", lsm: 1.05 });
    return x + 0.18;
  };
  const blk = (x, y, w, t, fill, tc, line) => B(s, t, x, y, w - 0.03, 0.3, { fill, color: tc || TXT, size: 8.5, rect: true, margin: 0, noline: !line, line });
  {
    const x = card(0, "① 谁先 prefill",
      "总等待最短的顺序是短的先做。agent 负载里多数请求命中缓存后只差几百到几千 token，少数冷请求要算几万。续轮请求等久了，它的缓存还会被挤掉，短的也变成长的。",
      "按「没命中的 token 数」从小到大排（短 prefill 优先）",
      "128 棵实测：吞吐 30.8K → 41.8K tok/s，首 token 等待中位数 66 s → 1.6 s，命中 0.55 → 0.69。代价：冷的长请求被往后排（首 token 的 p99 变长）");
    T(s, "先到先服务：一个冷的长请求挡住后面所有人", x, cy + 0.6, 5.6, 0.22, { size: 9.5 });
    blk(x, cy + 0.85, 2.6, "冷请求：3 万 token", BASE_T, TXT, BASE);
    for (let i = 0; i < 6; i++) blk(x + 2.6 + i * 0.42, cy + 0.85, 0.42, "短", K4);
    T(s, "短 prefill 优先：短的先走，缓存还热着", x, cy + 1.32, 5.6, 0.22, { size: 9.5 });
    for (let i = 0; i < 6; i++) blk(x + i * 0.42, cy + 1.57, 0.42, "短", OURS_T, TXT, OURS);
    blk(x + 6 * 0.42, cy + 1.57, 2.6, "冷请求：3 万 token", K4);
  }
  {
    const x = card(1, "② prefill 和 decode 怎么轮",
      "一轮 decode 只要十几毫秒，却同时服务所有正在出字的请求；prefill 一个 chunk 要半秒，只服务一个请求。让出一小部分时间给 decode，受益的人多，受损的少。",
      "prefill 每算 1024 个 token，让 decode 一轮（份额可调）",
      "效果和代价见下一页。这是我们分支上的开关，默认关；不让份额的配置叫 x6，让的叫 x7");
    T(s, "默认：能组出 prefill 批就先 prefill，正在出字的请求一轮都拿不到", x, cy + 0.6, 5.7, 0.22, { size: 9.5 });
    for (let i = 0; i < 5; i++) blk(x + i * 1.0, cy + 0.85, 1.0, "prefill", K3);
    blk(x + 5.0, cy + 0.85, 0.3, "D", BASE_T, TXT, BASE);
    T(s, "留份额：prefill 切成小段，每段之后 decode 一轮", x, cy + 1.32, 5.7, 0.22, { size: 9.5 });
    for (let i = 0; i < 4; i++) { blk(x + i * 1.3, cy + 1.57, 1.0, "prefill", K3); blk(x + i * 1.3 + 1.0, cy + 1.57, 0.3, "D", OURS_T, TXT, OURS); }
  }
  keyline(s, "两个决定都只在接近过载时起作用：GPU 有空闲时怎么排都一样；过载时调度是最大的一项");
  s.addNotes([
    "这页回答：调度器在做什么，我们改了哪两个决定。调度器每一步要么跑一批 prefill，要么跑一轮 decode。",
    "① 谁先 prefill。默认先到先服务。过载时一个 3 万 token 的冷请求要算约 2 秒，后面几十个只差几百 token 的续轮请求都在等；等久了它们的前缀还会被挤出缓存，命中变差。换成按没命中的 token 数从小到大排（SGLang main 现成的短 prefill 优先）。128 棵：先到先服务 30.8K tok/s、命中 0.55、TTFT p50 66 s；只换短 prefill 优先 41.8K、命中 0.69、TTFT p50 1.6 s。代价在长尾：96 / 128 棵 TTFT p99 约 250 / 520 s。",
    "② prefill 和 decode 怎么轮。默认只要能组出 prefill 批就先跑 prefill；prefill 连着来时，正在出字的请求一轮都拿不到，这是过拐点后最慢 10% 用户的速度塌下去的原因。我们加了一个开关：prefill 每算 1024 个 token 就欠 decode 一轮（--prefill-decode-interval 8 + SGLANG_OPT_PREFILL_DECODE_TOKENS_PER_ROUND=1024）。一轮 decode 约 16–21 ms，同时服务所有在出字的请求。",
  ].join("\n"));
}

// =====================================================================================================
// 9 调度（二）：给 decode 留份额的效果和代价
{
  const L = ["16", "32", "48", "64", "80", "96", "128"];
  const P6 = Object.fromEntries(PTS.ours.map((p) => [String(p.c), p])), P7 = Object.fromEntries(PTS.x7.map((p) => [String(p.c), p]));
  const hi = L.filter((c) => +c >= 48), r = hi.map((c) => P7[c].p90 / P6[c].p90);
  const s = page("调度", "给 decode 留份额：最慢 10% 用户的速度 10 → 30，代价在首 token 长尾", "数据：端到端回放，单卡 H100，每点一到三次的均值（plots/pareto_points_wtE.json；T 的五档见 README）");
  T(s, "两种调度在同一份负载上的 Pareto 线（每个点是一档会话树数，越靠右上越好）", 0.5, 1.5, 7.9, 0.3, { size: 13, bold: true });
  const X7C = pcol("x7"), X7T = "6B3FB5";
  const pc = paretoChart(s, { x: 0.5, y: 2.5, w: 7.85, h: 2.95, legendY: 1.9, keys: ["ours", "x7"], names: { ours: "x6：有 prefill 就先 prefill", x7: "x7：给 decode 留份额" }, legendGap: 0.5,
    xlabel: { p50: "Interactivity p50 = 1 / (TPOT 的 p50)", p90: "Interactivity p90 = 1 / (TPOT 的 p90)" },
    labels: { p50: { "ours/1": [9, -9], "ours/16": [9, -9], "ours/32": [9, -9], "ours/48": [11, -8], "x7/64": [11, 4], "x7/96": [11, 4], "x7/128": [11, 4], "ours/128": [11, -8] },
              p90: { "ours/1": [9, -9], "ours/16": [9, -9], "x7/32": [11, 4], "x7/48": [11, 4], "x7/64": [11, 4], "x7/96": [11, 4], "x7/128": [11, 4], "ours/128": [11, -8] } } });
  T(s, "32 棵以内两条线重合", pc.p50.fx(150), pc.p50.fy(29000), 1.8, 0.22, { size: 9.5, color: MUTED });
  T(s, [{ text: "48 棵以上 x7 的点整体右移", options: { breakLine: true } }, { text: "最慢 10% 的速度 × " + Math.min(...r).toFixed(1) + "–" + Math.max(...r).toFixed(1), options: { breakLine: true } }, { text: "吞吐基本不掉" }], pc.p90.fx(74), pc.p90.fy(48000), 2.0, 0.6, { size: 9.5, bold: true, color: X7T, valign: "top", lsm: 1.05 });
  // 右：代价和旋钮
  const rx = 8.55, rw = 4.28;
  T(s, "代价", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  T(s, "prefill 让出了时间，冷的长请求更晚算完。64 棵时首 token 等待的 p99 从 20 s 涨到 68 s；过载档吞吐少 2%–8%。", rx, 1.86, rw, 0.82, { size: 10.5, valign: "top", lsm: 1.08 });
  T(s, "份额是旋钮（64 棵实测）", rx, 2.85, rw, 0.3, { size: 13, bold: true });
  const KN = [["不留", 13.3, 20], ["每 2048", 17.0, 37], ["每 1024", 31.3, 68], ["每 512", 52.4, 109]], kw = rw / 4;
  T(s, "最慢 10% 的速度", rx, 3.62, 1.4, 0.2, { size: 8.5, color: MUTED }); 
  KN.forEach(([n, v, t], i) => {
    const x = rx + i * kw, bh = 0.9 * v / 55;
    R(s, x + 0.2, 4.72 - bh, kw - 0.4, bh, { fill: i === 2 ? X7C : K3 });
    T(s, String(Math.round(v)), x, 4.72 - bh - 0.24, kw, 0.22, { size: 10.5, bold: true, align: "center" });
    T(s, n, x, 4.76, kw, 0.22, { size: 9.5, align: "center", color: i === 2 ? X7T : TXT, bold: i === 2 });
    T(s, "p99 " + t + " s", x, 4.98, kw, 0.22, { size: 9, align: "center", color: BASE });
  });
  T(s, "让得越多，慢的用户越快，首 token 的长尾（橙色）越长。按 SLA 选：看重吞吐和首 token 用 x6，看重每用户速度用 x7。", rx, 5.3, rw, 0.8, { size: 10.5, valign: "top", lsm: 1.08 });
  keyline(s, "按「一半用户的速度不低于 50 token/s」算能带的负载：不留份额是 64 棵，留份额是 96 棵");
  s.addNotes([
    "这页回答：给 decode 留份额换来什么、付出什么。左边是统一格式的 Pareto 图：纵轴是每张卡的吞吐，横轴是每用户速度（左图中位数，右图最慢 10%），每个点是一档会话树数。32 棵以内两条线重合（prefill 不连着来，开关不起作用）；48 棵起，同一档的吞吐差不多，x7 的点在 x6 右边：最慢 10% 的速度 x6 掉到 10–18，x7 保持在 27–35。",
    "逐档（x6 / x7 的 Interactivity p90）：" + L.map((c) => c + " 棵 " + P6[c].p90 + " / " + P7[c].p90).join("，") + "。p50：" + L.map((c) => c + " 棵 " + P6[c].p50 + " / " + P7[c].p50).join("，") + "。",
    "代价：TTFT p99 在 64 / 80 / 96 棵是 20 → 68 s、51 → 147 s、250 → 466 s；吞吐 64 棵不变、80 棵 −2%、96 棵 −8%、128 棵 −6%；128 棵时 TTFT p90 也输（11.5 → 32 s）。TTFT 中位数持平或更低。",
    "份额怎么定：prefill 每算 T 个 token 欠 decode 一轮。64 棵五档（不留 / 2048 / 1024 / 768 / 512）的 p90 是 13.3 / 17.0 / 31.3 / 39.6 / 52.4，TTFT p99 是 20 / 37 / 68 / 75 / 109 s。T=768 是先按经验式预测（39.6）再测的（39.6）。",
    "按 Interactivity p50 ≥ 50 算能带的负载：x6 是 64 棵（33.3K tok/s），x7 是 96 棵（36.8K）。",
  ].join("\n"));
}

// =====================================================================================================
// Prefill
{
  const P = OPS.prefill, E = OPS.e2e_resid, sum = (o) => Object.values(o).reduce((u, v) => u + v, 0);
  const cur = P.cur.per_tok_us, rc = P.roof_clk.per_tok_us, rf = P.roof.per_tok_us, curE = sum(cur) * E, pct = Math.round(100 * sum(rc) / curE);
  const s = page("Prefill", "Prefill 受算力限制：现在到了功耗墙下上限的 " + pct + "%，时间六成在 FP8 GEMM", "算子时间：每类 kernel 的微基准（results/kbench）乘层数相加，端到端系数 1.085（analysis/q38sim.py ops）；功耗墙按实测频率折算");
  const GOOD = "0B7A63";
  T(s, "算一个新 token 的时间（µs，越短越好）", 0.5, 1.5, 7.3, 0.3, { size: 13, bold: true });
  const lw = 1.75, bx = 0.5 + lw, sc = 4.3 / 62, COLS = { GEMM: K1, attention: BASE, "小算子": OURS, "其余": K3, e2e: K4 };
  const NAME = { GEMM: "FP8 GEMM", attention: "attention", "小算子": "小算子（norm、量化、激活）", "其余": "其余", e2e: "kernel 之外的开销" };
  let lx = 0.5;
  Object.keys(COLS).forEach((k) => { R(s, lx, 1.95, 0.14, 0.12, { fill: COLS[k] }); T(s, NAME[k], lx + 0.2, 1.89, 3.2, 0.24, { size: 9.5 }); lx += 0.5 + cw(NAME[k], 9.5) * 1.12; });
  const bar = (y, name, sub, segs, right, bold) => {
    T(s, name, 0.5, y, lw - 0.1, 0.26, { size: 11, bold: true });
    T(s, sub, 0.5, y + 0.26, lw - 0.1, 0.22, { size: 9, color: MUTED });
    let x = bx;
    segs.forEach(([k, v]) => { if (v > 0.05) { B(s, v * sc > 0.5 ? v.toFixed(1) : "", x, y + 0.02, v * sc - 0.02, 0.44, { fill: COLS[k], color: k === "e2e" || k === "其余" ? TXT : WHITE, size: 9, rect: true, margin: 0, noline: true }); x += v * sc; } });
    T(s, right, x + 0.1, y + 0.02, 1.6, 0.44, { size: 11, bold: true, color: bold ? GOOD : TXT });
    return x;
  };
  const xc = bar(2.45, "现在", "端到端实测", [["GEMM", cur.GEMM], ["attention", cur.attention], ["小算子", cur["小算子"]], ["其余", cur["其余"]], ["e2e", curE - sum(cur)]], kk(1e6 / curE) + " token/s");
  const x1 = bar(3.35, "功耗墙下的上限", "实测频率 78%", [["GEMM", rc.GEMM], ["attention", rc.attention], ["小算子", rc["小算子"]]], kk(P.roof_clk.tok_s) + " token/s", true);
  bar(4.25, "数据手册的上限", "1,979 TFLOPS", [["GEMM", rf.GEMM], ["attention", rf.attention], ["小算子", rf["小算子"]]], kk(P.roof.tok_s) + " token/s");
  A(s, x1, 2.35, x1, 3.9, { noarrow: true, color: OURS, w: 1, dash: "dash" });
  const gap = curE - sum(rc), g = [["GEMM kernel", cur.GEMM - rc.GEMM], ["小算子", cur["小算子"] - rc["小算子"]], ["kernel 之外的开销", curE - sum(cur)], ["attention", cur.attention - rc.attention]];
  T(s, [{ text: "离功耗墙下的上限还差 " + gap.toFixed(0) + " µs：", options: { bold: true } }, { text: g.map(([n, v]) => n + " " + Math.round(100 * v / gap) + "%").join("、") + "。" },
    { text: "功耗墙：H100 连续跑 FP8 GEMM 会顶到约 700 W，频率降到标称的 78%，这一段软件拿不到。", options: { breakLine: false } }], 0.5, 5.12, 7.3, 0.9, { size: 10.5, valign: "top", lsm: 1.08 });
  // 右：三个决定
  const rx = 8.2, rw = 4.63;
  T(s, "三个决定", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["chunk 定在 8192", "chunk 是快照的间隔，也决定一次 prefill 占 GPU 多久。官方配方的 32768 在 H100 上光预热就要 25 分钟；4096 快照更密，命中反而少 0.5 个点。"],
   ["attention 的 kernel 跟着 KV 位宽选", "KV 是 fp8 时用直接读 fp8 的 kernel（trtllm fmha），比先反量化再算的快 16%。"],
   ["量化和激活并进相邻算子", "FP8 GEMM 的输入要先量化，原来各是一个 kernel；并进前一个算子，prefill +3.6%（我们分支上的开关）。"]].forEach(([h, d], i) => {
    const y = 1.95 + i * 1.3;
    R(s, rx, y, rw, 1.18, { fill: WHITE, line: LIGHT2 });
    R(s, rx, y, 0.06, 1.18, { fill: HL });
    T(s, h, rx + 0.2, y + 0.08, rw - 0.35, 0.3, { size: 11.5, bold: true });
    T(s, d, rx + 0.2, y + 0.4, rw - 0.35, 0.74, { size: 10, valign: "top", lsm: 1.06 });
  });
  T(s, "没用上的：cuBLASLt 的 FP8 GEMM 快 8%–11%，但权重缩放格式不同，换了要重新验精度。", rx, 5.86, rw, 0.42, { size: 9.5, color: MUTED, valign: "top" });
  keyline(s, "FP8 GEMM 已经到功耗墙下峰值的 " + Math.round(100 * rc.GEMM / cur.GEMM) + "%：prefill 再往上主要靠少算（缓存命中），kernel 上只剩小算子和融合");
  s.addNotes([
    "这页回答：prefill 的时间花在哪，离硬件上限多远，我们做了哪几个决定。prefill 是算力受限的：每个 token 要做 48.7 GFLOP 的 FP8 GEMM。",
    "现在每个新 token " + curE.toFixed(1) + " µs（端到端 " + Math.round(1e6 / curE) + " tok/s）：GEMM " + cur.GEMM + "、attention " + cur.attention + "、小算子 " + cur["小算子"] + "、其余 " + cur["其余"] + "、kernel 之外的开销 " + (curE - sum(cur)).toFixed(1) + "。上限 = max(FLOP ÷ 峰值算力, 读写字节 ÷ 显存带宽)，算子之间没有开销：数据手册算力下 " + sum(rf).toFixed(1) + " µs（" + P.roof.tok_s + " tok/s），按实测频率折算（H100 连续跑 FP8 GEMM 顶在 680–700 W，频率约 1.43 GHz 对标称 1.83 GHz）是 " + sum(rc).toFixed(1) + " µs（" + P.roof_clk.tok_s + " tok/s）。",
    "三个决定：chunk 8192（cookbook 的 32768 让 DeepGEMM 预热约 25 分钟、CUDA graph 要 capture 106 个 shape；4096 在 64 棵命中 −0.5 个点）；attention 后端 trtllm_mha（fmha_v2 直接读 e4m3 的 KV，对 FA3 + fp8 KV prefill +16%）；两处融合（SiLU 和 norm 后的 FP8 量化并进相邻算子，冷 prefill 16.4K → 17.0K tok/s，+3.6%）。",
    "没用上的：cuBLASLt 的 FP8 GEMM 比 DeepGEMM 快 8%–11%，但官方 FP8 checkpoint 的权重是按块缩放的，换 kernel 要换缩放格式并过精度验证。megakernel 插件面向 Blackwell 和 MoE，这里用不上。",
  ].join("\n"));
}

// =====================================================================================================
// Decode
{
  const D = OPS.decode, E = OPS.e2e_resid, sum = (o) => Object.values(o).reduce((u, v) => u + v, 0);
  const c1 = D.cur.B1.ms, c8 = D.cur.B8.ms, r1 = D.roof.B1.round_ms, r8 = D.roof.B8.round_ms, t1 = sum(c1) * E, t8 = sum(c8) * E;
  const s = page("Decode", "Decode 受显存带宽限制：每轮把 24 GB 权重读一遍，多带几路几乎不加时间", "算子时间：nsys 分解和微基准相加，端到端系数 1.085（analysis/q38sim.py ops）；微基准实测 1 路 16.0 ms、8 路 20.2 ms");
  const GOOD = "0B7A63";
  T(s, "一轮 decode 的时间（ms）：draft 出 8 个 token + 目标模型 verify 一次", 0.5, 1.5, 7.3, 0.3, { size: 13, bold: true });
  const lw = 1.2, bx = 0.5 + lw, sc = 5.3 / 23;
  const KEYS = [["目标模型线性层", K1, "读权重"], ["草稿模型", "5F7A99", "draft 模型"], ["lm_head", K3, "lm_head"], ["attention", BASE, "attention"], ["GDN 状态", "8E5BD9", "GDN 状态"], ["小算子和间隙", OURS, "小算子和间隙"], ["e2e", K4, "kernel 之外"]];
  let lx = 0.5;
  KEYS.forEach(([k, c, n]) => { R(s, lx, 1.95, 0.14, 0.12, { fill: c }); T(s, n, lx + 0.2, 1.89, 2.2, 0.24, { size: 9.5 }); lx += 0.34 + cw(n, 9.5) * 1.08; });
  const bar = (y, name, ms, tot, roofv) => {
    T(s, name, 0.5, y, lw - 0.1, 0.5, { size: 12, bold: true });
    let x = bx;
    KEYS.forEach(([k, c]) => { const v = k === "e2e" ? tot - sum(ms) : ms[k]; if (v > 0.05) { B(s, v * sc > 0.36 ? v.toFixed(1) : "", x, y + 0.02, v * sc - 0.02, 0.46, { fill: c, color: k === "e2e" || k === "lm_head" ? TXT : WHITE, size: 9, rect: true, margin: 0, noline: true }); x += v * sc; } });
    T(s, tot.toFixed(1) + " ms", x + 0.1, y + 0.02, 1.2, 0.46, { size: 11.5, bold: true });
    A(s, bx + roofv * sc, y - 0.08, bx + roofv * sc, y + 0.58, { noarrow: true, color: GOOD, w: 1.5 });
    T(s, "上限 " + roofv.toFixed(1), bx + roofv * sc - 0.6, y + 0.58, 1.2, 0.2, { size: 9, color: GOOD, align: "center" });
  };
  bar(2.5, "1 路", c1, t1, r1);
  bar(3.6, "8 路", c8, t8, r8);
  const wx = bx + 7.26 * sc;
  A(s, wx, 2.3, wx, 4.5, { noarrow: true, color: K1, w: 1, dash: "dash" });
  T(s, "读一遍权重的下限 7.3 ms", wx - 1.9, 4.55, 3.8, 0.22, { size: 9.5, color: K1, align: "center" });
  T(s, [{ text: "8 路只比 1 路慢 " + Math.round(100 * (t8 / t1 - 1)) + "%。", options: { bold: true } }, { text: "读权重的时间和路数无关，随路数涨的只有 attention 读 KV 和 GDN 状态读写。所以批越大，每个 token 分摊的时间越少；过载时给 decode 让一轮，所有在出字的请求一起受益。" }], 0.5, 5.0, 7.3, 0.9, { size: 10.5, valign: "top", lsm: 1.08 });
  const rx = 8.2, rw = 4.63;
  T(s, "三个决定", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["优化随路数涨的那两项", "attention 换成直接读 fp8 KV 的 kernel（8 路每轮 −12%）；verify 时 GDN 状态只存输入（8 路 −8%）。"],
   ["每轮要读的字节，能少就少", "lm_head 和 draft 头走 NVFP4 副本；低并发时 MLP 和 GDN 投影也走，单路每轮 17.1 → 13.9 ms。"],
   ["megakernel 这条路在这里走不通", "Qwen3.5 的 megakernel 插件面向 Blackwell、MoE 和另一类推测解码。它要消掉的 kernel 间隙在这里是每轮 2.6 ms，是剩下最大的一块。"]].forEach(([h, d], i) => {
    const y = 1.95 + i * 1.3;
    R(s, rx, y, rw, 1.18, { fill: WHITE, line: LIGHT2 });
    R(s, rx, y, 0.06, 1.18, { fill: HL });
    T(s, h, rx + 0.2, y + 0.08, rw - 0.35, 0.3, { size: 11.5, bold: true });
    T(s, d, rx + 0.2, y + 0.4, rw - 0.35, 0.74, { size: 10, valign: "top", lsm: 1.06 });
  });
  keyline(s, "一轮 " + t1.toFixed(1) + " ms（1 路）/ " + t8.toFixed(1) + " ms（8 路），在上限的 " + Math.round(100 * r1 / t1) + "% / " + Math.round(100 * r8 / t8) + "%；剩下最大的一块是小算子和 kernel 之间的间隙");
  s.addNotes([
    "这页回答：一轮 decode 的时间花在哪，为什么说它受带宽限制，我们做了哪几个决定。一轮 = draft 模型出 8 个候选 + 目标模型 verify 一次。verify 要把 24.3 GB 的 FP8 权重读一遍，按 3.35 TB/s 的显存带宽，下限 7.3 ms。",
    "现在（算子相加 × 1.085）：1 路 " + t1.toFixed(1) + " ms = " + KEYS.filter(([k]) => k !== "e2e").map(([k, , n]) => n + " " + c1[k]).join("、") + "、kernel 之外 " + (t1 - sum(c1)).toFixed(1) + "；8 路 " + t8.toFixed(1) + " ms = " + KEYS.filter(([k]) => k !== "e2e").map(([k, , n]) => n + " " + c8[k]).join("、") + "、kernel 之外 " + (t8 - sum(c8)).toFixed(1) + "。上限 1 路 " + r1 + " ms、8 路 " + r8 + " ms。微基准实测 1 路 16.03 / 16.04 ms，8 路 20.06 / 20.31 ms。",
    "之前用回归把服务端忙时间拆成「decode 每轮 15 ms、不随路数变」，那个拆法不准（冷 token 数和路数一起随负载涨，回归分不开）；按算子拆是每轮 15.1 ms + 每路 0.75 ms。",
    "三个决定：trtllm_mha（8 路每轮对 FA3 −12%）和 ReplaySSM（8 路 22.9 → 21.1 ms）；NVFP4 副本（lm_head 每次读 2.54 GB 的 bf16 权重变成 0.72 GB；单路时 verify attention 走 FA3 FP8，−3.2%）；megakernel：运行时总开关叠在 DFlash2 上实测并列，插件只接 EAGLE 类推测解码、面向 MoE 和 Blackwell。",
  ].join("\n"));
}

// =====================================================================================================
// Speculative decoding
{
  const s = page("Speculative decoding", "Speculative decoding：一轮的时间基本固定，所以要让每一轮多出几个 token", "实测：decode 微基准、AgentX 并发 8、块大小扫描（README「draft 模型对 MTP」「DFlash2 block size 扫描」）");
  const GOOD = "0B7A63";
  T(s, "一轮 = draft 出候选 + 目标模型 verify 一次，接受前面连续猜对的", 0.5, 1.5, 7.5, 0.3, { size: 13, bold: true });
  const row = (y, name, sub, draftW, draftT, nCand, acc, good) => {
    T(s, name, 0.5, y + 0.02, 1.7, 0.28, { size: 12, bold: true });
    T(s, sub, 0.5, y + 0.3, 1.7, 0.4, { size: 9.5, color: MUTED, valign: "top" });
    B(s, draftT, 2.25, y, draftW, 0.5, { fill: good ? OURS_T : K4, line: good ? OURS : LINE, size: 9.5, rect: true, margin: 2 });
    B(s, "verify：读一遍 24 GB 权重", 2.25 + draftW + 0.04, y, 2.3, 0.5, { fill: K1, color: WHITE, size: 9.5, rect: true, noline: true, margin: 2 });
    const cx = 2.25 + draftW + 2.5;
    for (let i = 0; i < nCand; i++) R(s, cx + i * 0.2, y + 0.14, 0.16, 0.22, { fill: i < Math.round(acc) ? (good ? OURS : K2) : WHITE, line: good ? OURS : K2, lw: 0.75 });
    T(s, "接受 " + acc + " 个", cx + nCand * 0.2 + 0.1, y, 1.15, 0.5, { size: 11, bold: true, color: good ? GOOD : TXT });
  };
  row(2.1, "自带的 MTP 头", "一步出一个候选，连出 3 步", 1.25, "3 步，每步过一次 lm_head", 3, 2.5, false);
  row(3.1, "DFlash2 draft 模型", "5 层小模型，一次出 8 个候选", 0.7, "一次", 8, 3.3, true);
  T(s, [{ text: "第一性原理：", options: { bold: true } }, { text: "decode 受带宽限制，一次 verify 不管验几个位置，权重只读一遍，所以每轮的时间基本固定。", options: { breakLine: true } },
    { text: "每用户速度 = 每轮接受的 token 数 ÷ 每轮的时间。", options: { bold: true, color: GOOD, breakLine: true } },
    { text: "draft 要做的是：用很小的代价多给几个靠谱的候选。块再大也不行：12 和 16 每轮更慢，接受的 token 数不再涨。" }], 0.5, 4.1, 7.4, 1.5, { size: 10.5, valign: "top", lsm: 1.12 });
  const rx = 8.2, rw = 4.63;
  T(s, "三个决定", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["draft 换成 DFlash2，块大小 8", "每轮接受 2.5 → 3.3 个，每轮耗时相近；AgentX 并发 8 每用户速度 +30%。另一个候选 DSpark 是 +20%。"],
   ["verify 这一侧跟着改", "一次验 8 个位置，状态和 KV 的读写变多：GDN 状态只存输入（ReplaySSM），attention 用直接读 fp8 的 kernel。"],
   ["draft 的显存要算进账", "draft 模型占 3.7 GB，KV 池变小；所以和 KV 用 fp8、主机内存第二层一起配。"]].forEach(([h, d], i) => {
    const y = 1.95 + i * 1.3;
    R(s, rx, y, rw, 1.18, { fill: WHITE, line: LIGHT2 });
    R(s, rx, y, 0.06, 1.18, { fill: HL });
    T(s, h, rx + 0.2, y + 0.08, rw - 0.35, 0.3, { size: 11.5, bold: true });
    T(s, d, rx + 0.2, y + 0.4, rw - 0.35, 0.74, { size: 10, valign: "top", lsm: 1.06 });
  });
  keyline(s, "DFlash2 把分子（每轮接受的 token）从 2.5 提到 3.3，分母（每轮时间）不变；在 agent 负载上每轮约 4 个");
  s.addNotes([
    "这页回答：推测解码在这个系统里为什么有效，选了什么。一轮 decode = draft 出一串候选 token + 目标模型一次前向验证，接受前面连续猜对的那几个。",
    "原理：decode 受显存带宽限制，目标模型一次前向要把权重读一遍，验 1 个位置和验 8 个位置读的权重一样多。所以每轮时间基本固定（1 路约 16 ms），每轮接受几个 token 直接决定每用户速度。",
    "checkpoint 自带 MTP 头：一步出一个候选，连出 3 步，每步过一次 lm_head（bf16，2.54 GB，约 0.9 ms）。DFlash2：一个 5 层的 draft 模型，一次出 8 个候选。微基准（同一批填充文本）：每轮接受 2.5 → 3.3 个，每轮耗时相近。AgentX 并发 8：对 MTP 最优配置（65.7 / 33.5 / 23.6K），DFlash2 是每用户速度 p50 +30%、p90 +11%、吞吐 +10%；DSpark 是 +20% / +6% / +7%。端到端回放里 DFlash2 每轮接受约 4.1 个（1 棵时 4.6–4.9）。",
    "块大小扫描（--speculative-num-draft-tokens）：每轮耗时随块大小涨，接受长度到 8 以后不再涨；1 路各档每 token 耗时并列，8 路时 12 和 16 明显更差。保持 8。",
    "代价：draft 模型另占约 3.7 GB 显存。NVFP4 副本上 DFlash2 的接受长度没有掉。",
  ].join("\n"));
}

// =====================================================================================================
// Kernel（一）：借鉴了什么、哪些有用、为什么大多数用不上
{
  const s = page("Kernel", "借鉴：两个来源逐项审过，kernel 级有收益的是 GB300 配方里的两条路径", "逐项清单：notes/gb300-lowlatency-port-audit.md、notes/rubin-branch-inventory.md、notes/megakernel-path.md；实测：同卡微基准和 AgentX 并发 8（README）");
  const GOOD = "0B7A63";
  T(s, "做法：逐项列清单，分四类；开关就能用的先上微基准，超出噪声的才留", 0.5, 1.5, 7.2, 0.3, { size: 13, bold: true });
  const CL = [["已在用", K1, WHITE], ["开关就能用", OURS, WHITE], ["要改代码", K3, TXT], ["用不上", LIGHT2, TXT]];
  const bx = 0.5, bw = 7.1;
  const srcRow = (y, name, sub, counts, out) => {
    const tot = counts.reduce((u, v) => u + v, 0);
    T(s, name, bx, y, 4.6, 0.28, { size: 12, bold: true });
    T(s, "共 " + tot + " 项", bx + bw - 1.2, y, 1.2, 0.28, { size: 11, bold: true, align: "right" });
    T(s, sub, bx, y + 0.28, bw, 0.22, { size: 9.5, color: MUTED });
    let x = bx;
    counts.forEach((v, i) => { const w = v / tot * bw; B(s, w > 0.45 ? String(v) : "", x, y + 0.58, w - 0.03, 0.4, { fill: CL[i][1], color: CL[i][2], size: 10, bold: true, rect: true, noline: true, margin: 0 }); x += w; });
    let lx = bx;
    counts.forEach((v, i) => { const t = CL[i][0] + " " + v; R(s, lx, y + 1.1, 0.14, 0.12, { fill: CL[i][1] }); T(s, t, lx + 0.2, y + 1.04, 1.8, 0.24, { size: 10 }); lx += 0.5 + cw(t, 10) * 1.08; });
    T(s, out, bx, y + 1.36, bw, 0.5, { size: 10.5, valign: "top", lsm: 1.08 });
  };
  srcRow(1.95, "Qwen3.5 GB300 agg 提交", "SGLang 分支的 33 个提交 + 配方的参数和环境变量 + megakernel 插件启用的 81 个 slot", [14, 9, 5, 185],
    [{ text: "开关就能用的 9 项做成对照去测：kernel 级超出噪声的只有 ReplaySSM，其余并列。", options: { bold: true } }, { text: "要改代码的前三项移植后测过，prefill +1%，decode 不变。" }]);
  A(s, bx, 3.95, bx + bw, 3.95, { noarrow: true, color: LIGHT2, w: 0.75 });
  srcRow(4.08, "qwen38-fn-rubin 分支", "为 Qwen3.8-Flash-Next 和 Rubin 做的 90 项优化", [4, 35, 18, 33],
    [{ text: "整支换上去反而慢 3%–7%：缓存容量更小；它的开关开不开没有差别。", options: { bold: true } }, { text: "它收益最大的几项都在 Flash-Next 专有的模块上，27B 没有这些层。" }]);
  const rx = 7.95, rw = 4.88;
  T(s, "kernel 级有用的两项，都来自 GB300 的配方", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["attention 换成 trtllm 的 fmha kernel，KV 用 fp8", "直接读 fp8 的 KV，不先反量化。", "prefill +16%，8 路 decode 每轮 −12%"],
   ["verify 时 GDN 状态只存输入（ReplaySSM）", "不给每个 draft 位置存一整份状态。", "8 路 decode 每轮 −8%，1 路不变"]].forEach(([h, d, e], i) => {
    const y = 1.95 + i * 1.02;
    R(s, rx, y, rw, 0.92, { fill: "F1FBF7", line: OURS });
    R(s, rx, y, 0.06, 0.92, { fill: OURS });
    T(s, h, rx + 0.2, y + 0.07, rw - 0.35, 0.28, { size: 11.5, bold: true });
    T(s, d, rx + 0.2, y + 0.37, rw - 0.35, 0.24, { size: 10.5 });
    T(s, e, rx + 0.2, y + 0.61, rw - 0.35, 0.24, { size: 10.5, bold: true, color: GOOD });
  });
  T(s, "其余用不上，因为三样东西不同", rx, 4.08, rw, 0.3, { size: 13, bold: true });
  [["拓扑", "提交是 prefill / decode 分开、decode 8 卡并行，插件主要把跨卡通信融进相邻 kernel；我们是单卡"],
   ["模型", "GB300 提交是 MoE + NVFP4，Rubin 分支是稀疏注意力 + MoE；27B 是 dense，没有这些层"],
   ["硬件", "不少 kernel 用 Blackwell 才有的指令；插件只接 Blackwell 和 MTP 类推测解码，DFlash2 进不去"]].forEach(([k, d], i) => {
    const y = 4.48 + i * 0.52;
    B(s, k, rx, y + 0.03, 0.62, 0.4, { fill: LIGHT, noline: true, size: 10.5, bold: true, rect: true });
    T(s, d, rx + 0.74, y, rw - 0.74, 0.46, { size: 10, lsm: 1.04 });
  });
  keyline(s, "megakernel 插件的 81 个 slot 一个都没用上；配方里非 kernel 的开关还留下一项：短 prefill 优先（见调度）");
  s.addNotes([
    "这页回答：时间不够做完整的 kernel 优化时，怎么借鉴已有的两份工作，借到了什么，哪些有用。做法是逐项审计：把来源拆成一项一项，每项读代码判断在 27B + 单卡 H100 + DFlash2 上属于哪一类（已在用 / 开关就能用 / 要改代码 / 用不上），开关就能用的先上同卡微基准（先测噪声底：1 路 17.52–17.60 ms、8 路 22.64–22.99 ms、冷 prefill 16.07–16.23K tok/s），超出噪声的才进配置。",
    "GB300 Qwen3.5 agg 提交，共 213 项：SGLang 分支的 33 个提交、运行时总开关的 42 个子开关和 14 处读点、配方里其余 41 个参数和环境变量、总开关和 PD 开关 2 项、megakernel 插件在 TP8 低延迟点启用的 81 个 slot。对最终配置（DFlash2）：已在用 14、开关就能用 9、要改代码 5、用不上 185。",
    "开关就能用的 9 项：ReplaySSM 8 路每轮 22.9 → 21.1 ms（−8%），1 路并列，GSM8K 0.945 对 0.947；stream 优先级、GC 阈值、radix 树后端、PYTHONOPTIMIZE 都在噪声内；HiCache 写回策略没有增益；stream interval 在微基准上量不出来。短 prefill 优先不是 kernel 级的，在调度一节（128 棵吞吐 30.8K → 41.8K）。要改代码里排前三的提交（GDN prefill 的宽 tile、GPU 上生成位置编码、capture 流的优先级）有现成的移植，全开测过：prefill +1%，decode 不变，没放进最终配置。运行时总开关叠在 DFlash2 上每轮时间并列（它的 spec 子开关只在 MTP 的 worker 里读）；在 MTP + FA3 上是每轮 −2%–2.6%。",
    "attention 后端：GB300 配方用 trtllm_mha + fp8 KV。同卡微基准对 FA3 + fp8 KV：prefill +16%，8 路 decode 每轮 −12%，1 路 −3%。",
    "Rubin 分支 90 项：main 已有 4、代码路径在 27B + SM90 上能走到 35（这里记成「开关就能用」，tile 是按 Rubin 调的）、要改代码 18、用不了 33。整支换上去，AgentX 并发 8 比同参数的 main 慢 7% / 4% / 3%（状态槽 64 对 105，同时在跑的请求上限 12 对 21）；它的一组开关开不开在噪声内。同卡微基准里分支在 FA3 上比 main 快（prefill +15%，8 路每轮 −4.5%），但 main 换 trtllm_mha 后 8 路比它快 8%，分支再加 trtllm_mha 每轮耗时不变，所以叠不上去。没做的两项候选：HiCache 无损压缩、GDN prefill 稀疏快照（在 Flash-Next 上分别是 +5.4%、+1.6%，27B 上没测）。",
    "用不上的三个原因。拓扑：提交是 PD + prefill 2 卡流水 + decode TP8，插件的收益主要来自跨卡 all-reduce 和相邻 GEMM、norm 的融合；H100 上 TP2 实测跨卡通信只占每轮 4%。模型：插件只注册了 Qwen3.5 的 MoE 模型，27B 是 dense；Flash-Next 是稀疏注意力 + MoE + 另外几个专有模块。硬件：插件里 10 个文件用 tcgen05 / TMEM，FP4 乘法也要 Blackwell；插件的 ISA 检查拒绝 sm_90，推测解码只接 EAGLE（MTP）一类。",
  ].join("\n"));
}

// =====================================================================================================
// Kernel（二）：自己写的 kernel、试过不用的、还没动的
{
  const P = OPS.prefill.cur.per_tok_us, E = OPS.e2e_resid, sum = (o) => Object.values(o).reduce((u, v) => u + v, 0);
  const pT = sum(P) * E, d1 = OPS.decode.cur.B1.ms, dT = sum(d1) * E, sh = (v, t) => Math.round(100 * v / t);
  const s = page("Kernel", "借不到的自己写：四个小改动进了最终配置；占时间最多的两块要写新 kernel", "实测：单 kernel 微基准和同卡端到端微基准（notes/ 下 prefill-kernel-headroom、decode-attn-split-kv、hybrid-fp8-prefill-fp4-decode）；占比按算子时间");
  const GOOD = "0B7A63";
  const ST = { use: ["进了最终配置", OURS_T, OURS, GOOD], lo: ["低并发变体", OURS_T, OURS, GOOD], no: ["试过，不用", LIGHT, LINE, MUTED], todo: ["还没动", "FFF6F0", BASE, BASE] };
  const ROWS = [
    ["FP8 GEMM", sh(P.GEMM, pT), "换后端试过：现成的都更慢。最快的参照快 8%–11%，但权重缩放格式不同", "要写或改 kernel", "todo"],
    ["attention", sh(P.attention, pT), "kernel 是借来的 fmha；又试了 6 种编译期变体，都没更快", "现在到峰值的 47%", "todo"],
    ["norm、量化、激活", sh(P["小算子"], pT), "自己写：norm 和 SiLU×up 直接出 FP8，少读写一遍中间结果", "prefill +3.6%，输出逐位一致", "use"],
    ["读目标模型的权重", sh(d1["目标模型线性层"], dT), "已到带宽上限的 74%–81%。再少只能换位宽：MLP 和 GDN 投影加 NVFP4 副本", "1 路每轮 17.1 → 13.9 ms", "lo"],
    ["lm_head 和 draft 模型", sh(d1.lm_head + d1["草稿模型"], dT), "自己写：两个输出头在 decode 时改读 NVFP4 副本（2.5 GB → 0.7 GB）", "1 路每轮 −6.7%，8 路 −1.5%", "use"],
    ["attention（verify）", sh(d1.attention, dT), "自己接：单路时走 FA3 的 FP8 kernel，省掉借来的 kernel 每次调用的固定开销", "1 路每轮 −3.2%", "use"],
    ["GDN 的小投影", null, "写了 SM90 的小 GEMV 替 cuBLAS", "只在 1–2 行时更快，8 路变慢", "no"],
    ["小算子和 kernel 间隙", sh(d1["小算子和间隙"], dT), "megakernel 要消掉的就是这块。插件不支持 dense、H100 和 DFlash2，要重写", "约每轮 −1 ms（推算）", "todo"],
  ];
  const X = [0.5, 1.5, 4.15, 8.8, 11.33], y0 = 1.5, r0 = 1.88, rh = 0.54;
  ["", "算子（占这一阶段时间的比例）", "做了什么", "实测", "状态"].forEach((h, j) => { if (h) T(s, h, X[j], y0, 3.2, 0.3, { size: 11, bold: true, color: MUTED }); });
  A(s, 0.5, y0 + 0.33, 12.83, y0 + 0.33, { noarrow: true, color: LINE, w: 1 });
  [["Prefill", 0, 3], ["Decode\n（1 路）", 3, 5]].forEach(([g, i0, n]) => B(s, g, 0.5, r0 + i0 * rh + 0.03, 0.82, n * rh - 0.08, { fill: K4, noline: true, size: 11, bold: true, color: HL }));
  ROWS.forEach(([name, share, did, meas, st], i) => {
    const y = r0 + i * rh, [stT, stF, stL, stC] = ST[st];
    if (i && i !== 3) A(s, X[1], y, 12.83, y, { noarrow: true, color: LIGHT2, w: 0.5 });
    if (i === 3) A(s, 0.5, y, 12.83, y, { noarrow: true, color: LINE, w: 1 });
    T(s, name, X[1], y + 0.05, 2.5, 0.24, { size: 11, bold: true });
    if (share !== null) { R(s, X[1], y + 0.34, Math.max(0.04, share / 100 * 1.9), 0.09, { fill: st === "todo" ? BASE : K2 }); T(s, share + "%", X[1] + share / 100 * 1.9 + 0.08, y + 0.28, 0.6, 0.2, { size: 9, color: MUTED }); }
    const m = did.match(/^(自己[写接]：)(.*)$/);
    T(s, m ? [{ text: m[1], options: { bold: true, color: GOOD } }, { text: m[2] }] : did, X[2], y + 0.03, 4.45, rh - 0.06, { size: 10, lsm: 1.04 });
    T(s, meas, X[3], y + 0.03, 2.4, rh - 0.06, { size: 10.5, bold: st === "use" || st === "lo", color: st === "use" || st === "lo" ? GOOD : TXT });
    B(s, stT, X[4], y + 0.11, 1.5, 0.32, { fill: stF, line: stL, color: stC, size: 10, bold: true, r: 0.16, margin: 0, dash: st === "todo" ? "dash" : "solid" });
  });
  keyline(s, "借来的收益落在随路数涨的部分（attention、GDN 状态）；自己写的落在小算子和少读字节上；GEMM 已贴近硬件上限", 6.32, 0.46);
  s.addNotes([
    "这页回答：借不到的部分，kernel 级我们自己做了什么、试了什么没用、还剩什么。每行左边的小条是这个算子占这一阶段时间的比例（prefill 按每个新 token，decode 按 1 路一轮；算子时间相加 × 1.085）。橙色的行是还没动的。",
    "进了最终配置的四个改动（我们 fork 上的分支，默认关的开关）。① norm 直接出 1×128 FP8：新写的 CUDA kernel，162.8 → 110.6 µs，冷 prefill +1.07%。② MLP 的 SiLU×up 直接出 FP8：每层每个 chunk 428.7 → 235.1 µs，冷 prefill +2.4%。两项叠加 16.4K → 17.0K tok/s（+3.6%），输出和不融合的路径逐位一致。③ lm_head 和 draft 输出头的 NVFP4 副本（0.75 GB）：1 / 2 / 4 / 8 路每轮 −6.7% / −6.1% / −5.2% / −1.5%。④ 单路时 verify attention 走 FA3 的 FP8 kernel：16.05 → 15.54 ms（−3.2%），2 路和 8 路不变；借来的 fmha 在推测解码的形状上每次调用有约 40 µs 的固定开销。",
    "低并发变体：MLP 和 GDN 投影也加 NVFP4 副本（共 13 GB），1 路每轮 17.1 → 13.9 ms，代价是 KV 池少一半，只在 16 棵以内用。",
    "试过不用的：GDN in_proj_ba 的 SM90 小 GEMV，单独测在 1 行 2.5 µs、2 行 3.3 µs 比 cuBLAS 的 5.6–6.1 µs 快，4 行以上持平或更慢，8 路每轮变慢。fmha 的 6 种编译期变体都没更快（现在 8192 的 chunk 到 FP8 峰值的 47%，同形状 FA3 的 bf16 版本能到 bf16 峰值的 73%–76%）。FP8 GEMM 换后端：FlashInfer 的 SM90 blockscale 慢 23.5%，Triton 慢 1.7–1.9 倍；cuBLASLt 快 8%–11%，但它用行列缩放，官方 FP8 checkpoint 是 128×128 按块缩放，换了要重新验精度。",
    "还没动的（推算，没有实测）：GEMM 给 N = 5120 的形状加 tile 或换缩放格式，模拟的饱和吞吐 +6%；attention 的 FP8 prefill kernel 从峰值的 47% 提到 60%–75%，prefill 的 2%–4.6%；decode 的小算子和 kernel 间隙每轮 2.6 ms，按 dense + H100 重写 megakernel 式的融合估计能拿约 1 ms（约 7%）。megakernel 插件给 27B 打开会在参数解析阶段报错：只注册了 MoE 模型，ISA 检查拒绝 sm_90，推测解码只接 MTP 一类。",
  ].join("\n"));
}

// =====================================================================================================
// 精度和量化（一）：位宽按瓶颈选
{
  const s = page("精度和量化", "位宽按瓶颈选：prefill 要有原生乘法的位宽，decode 位宽越小越快", "实测：同卡微基准（notes/hybrid-fp8-prefill-fp4-decode.md）、nsys 分解和端到端回放（README）");
  const GOOD = "0B7A63";
  // 左：权重位宽 × 阶段
  T(s, "权重：两份官方 checkpoint，在 H100 上各有一头慢", 0.5, 1.5, 6.6, 0.3, { size: 13, bold: true });
  const mx = 0.5, my = 2.0, lw = 1.35, cwd = 2.6, rh = 1.25;
  ["Prefill：受算力限制", "Decode：受显存带宽限制"].forEach((h, j) => B(s, h, mx + lw + j * cwd, my, cwd - 0.06, 0.36, { fill: LIGHT, noline: true, size: 11, bold: true, rect: true }));
  [["FP8 权重", "24 GB"], ["NVFP4 权重", "12 GB"]].forEach(([h, d], i) => {
    T(s, h, mx, my + 0.46 + i * rh, lw - 0.1, 0.3, { size: 12, bold: true });
    T(s, d, mx, my + 0.76 + i * rh, lw - 0.1, 0.24, { size: 10, color: MUTED });
  });
  const cellM = (i, j, big, small, good) => {
    const x = mx + lw + j * cwd, y = my + 0.44 + i * rh;
    R(s, x, y, cwd - 0.06, rh - 0.08, { fill: good ? "F1FBF7" : "FFF6F0", line: good ? OURS : BASE, lw: good ? 1.5 : 0.75 });
    T(s, big, x + 0.14, y + 0.1, cwd - 0.34, 0.36, { size: 15, bold: true, color: good ? GOOD : BASE });
    T(s, small, x + 0.14, y + 0.5, cwd - 0.34, 0.6, { size: 10, valign: "top", lsm: 1.05 });
  };
  cellM(0, 0, "16K token/s", "H100 有原生的 FP8 乘法", true);
  cellM(0, 1, "17.1 ms / 轮", "每轮把 24 GB 权重读一遍", false);
  cellM(1, 0, "6K token/s", "H100 没有 FP4 乘法：展开成 16 位来算，算力上限减半", false);
  cellM(1, 1, "13.7 ms / 轮", "每轮只读 12 GB", true);
  T(s, [{ text: "我们的做法：两个绿格都要。", options: { bold: true, color: GOOD } }, { text: "服务加载 FP8 权重，prefill 全走 FP8；decode 时一部分层改走另外加载的 NVFP4 副本（我们分支上的开关，默认关）。" }], mx, my + 0.44 + 2 * rh + 0.04, 6.5, 0.62, { size: 10.5, valign: "top", lsm: 1.08 });
  // 右：其它张量
  const rx = 7.35, rw = 5.48;
  T(s, "其它张量也按同一个办法选", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["lm_head 和 draft 头", "bf16 → NVFP4 副本", "decode 每轮读两次、每次 2.5 GB；副本只占 0.75 GB，所有并发都开"],
   ["MLP 和 GDN 投影", "加 NVFP4 副本（只在低并发）", "多占 13 GB 显存、KV 池少一半；16 棵以内用不满 KV 池才开"],
   ["KV 缓存", "bf16 → fp8", "容量翻倍；attention 要换成直接读 fp8 的 kernel，否则反而变慢"],
   ["GDN 状态", "fp32 → bf16", "每份快照小一半；SM90 上要显式指定 GDN prefill 后端，否则退回慢路径"]].forEach(([n, c, why], i) => {
    const y = 2.0 + i * 0.98;
    R(s, rx, y, rw, 0.88, { fill: WHITE, line: LIGHT2 });
    R(s, rx, y, 0.06, 0.88, { fill: i < 2 ? OURS : K2 });
    T(s, n, rx + 0.2, y + 0.07, 2.3, 0.28, { size: 11.5, bold: true });
    T(s, c, rx + 2.5, y + 0.07, rw - 2.65, 0.28, { size: 11, bold: true, color: GOOD, align: "right" });
    T(s, why, rx + 0.2, y + 0.38, rw - 0.35, 0.46, { size: 10, color: TXT, valign: "top", lsm: 1.05 });
  });
  keyline(s, "H100（SM90）上用不上的：原生 FP4 GEMM、面向 Blackwell 的 megakernel 插件、官方 cookbook 的 NVFP4 配方");
  s.addNotes([
    "这页回答：每个张量用什么位宽，依据是什么。依据只有一条：看这个阶段受什么限制。prefill 受算力限制，位宽要有原生乘法；decode 受显存带宽限制，要读的字节越少越快。",
    "权重有两份官方 checkpoint。FP8：H100 有原生 FP8 乘法（稠密 1,979 TFLOPS），prefill 约 16K tok/s；decode 每轮读 24.3 GB，单路 17.1 ms。NVFP4：H100 没有 FP4 乘法，4 位权重展开成 16 位来乘（Marlin W4A16），16 位的算力上限是 FP8 的一半（989 TFLOPS），kernel 又只到上限的 33%，prefill 6.1K tok/s（慢 2.6 倍）；decode 只读 12 GB，单路 13.7 ms（快 20%），但 8 路时 24.7 ms 比 FP8 的 22.4 ms 慢。同卡微基准，每格三次。",
    "做法：加载 FP8 权重；另外从 NVFP4 checkpoint 只读需要的层做副本，decode / verify 前向、且批内行数不超过 32 时走副本。最终配置 x6 只带 lm_head 和 draft 头的副本（0.75 GB，单路每轮 −6.7%，8 路 −1.5%）；低并发变体再带 MLP 和 GDN 投影（共 13 GB，单路每轮 17.1 → 13.9 ms，KV 池 63.8 万 → 33.1 万 token），1 / 8 / 16 棵的每用户速度中位数比 x6 高 11% / 12% / 15%。",
    "KV：fp8 让 KV 池翻倍。FA3 读 fp8 KV 要先反量化，每层 288 µs，比读 bf16 的 258 µs 还慢；trtllm 的 fmha_v2 直接读 e4m3，prefill +16%、8 路 decode 每轮 −12%。GDN 状态：bf16 每份约 78 MB；SM90 上 FlashInfer 的 GDN prefill 默认只在 fp32 状态时启用，bf16 要加 --linear-attn-prefill-backend flashinfer，否则退回 Triton。",
    "SM90 上用不上的：原生 FP4 GEMM（要 Blackwell）；megakernel 插件（只接 EAGLE 类的推测解码，面向 MoE 和 Blackwell，我们用的 DFlash 走另一个 worker）；官方 cookbook 没有给 SM90 的 NVFP4 配方；FA4 的 decode 明显更慢。",
  ].join("\n"));
}

// =====================================================================================================
// 精度和量化（二）：精度怎么守
{
  const s = page("精度和量化", "精度分两级守：先用逐 token 分布对比筛，再对要交付的配置跑 GSM8K", "实测：GSM8K 1319 题、真实接受（README 各段）；逐 token 对比 400 条 prompt（notes/hybrid-fp8-prefill-fp4-decode.md）");
  const GOOD = "0B7A63";
  // 左：GSM8K 点图 + 噪声带
  T(s, "GSM8K 准确率：每加一项都在基线的噪声带内，纯 NVFP4 权重除外", 0.5, 1.5, 7.6, 0.3, { size: 13, bold: true });
  const ROWS = [["基线：main 默认（bf16 KV、fp32 状态、MTP）", 0.951, 0], ["KV 改 fp8", 0.947, 0], ["换 DFlash2 draft 和 trtllm attention", 0.948, 0], ["GDN 状态改 bf16", 0.947, 0], ["加 ReplaySSM", 0.945, 0],
    ["最终配置 x6（含 lm_head 的 NVFP4 副本）", 0.946, 1], ["低并发变体（MLP、GDN 也走 NVFP4 副本）", 0.945, 1], ["纯 NVFP4 权重", 0.933, -1]];
  const lx = 0.5, lw = 3.55, px0 = lx + lw + 0.1, pw = 3.85, py0 = 2.15, rh = 0.4, X0 = 0.925, X1 = 0.965, SE = 0.006, BASEV = ROWS[0][1];
  const PX = (v) => px0 + pw * (v - X0) / (X1 - X0), yb = py0 + ROWS.length * rh;
  R(s, PX(BASEV - 2 * SE), py0 - 0.05, PX(BASEV + 2 * SE) - PX(BASEV - 2 * SE), yb - py0 + 0.05, { fill: "E6F6F0" });
  A(s, PX(BASEV), py0 - 0.05, PX(BASEV), yb, { noarrow: true, color: OURS, w: 1, dash: "dash" });
  T(s, "基线 ± 2 个标准误（± 1.2 个点）", PX(BASEV - 2 * SE), py0 - 0.3, PX(BASEV + 2 * SE) - PX(BASEV - 2 * SE), 0.22, { size: 9, color: GOOD, align: "center" });
  [0.93, 0.94, 0.95, 0.96].forEach((v) => { A(s, PX(v), yb, PX(v), yb + 0.05, { noarrow: true, color: MUTED, w: 0.75 }); T(s, v.toFixed(2), PX(v) - 0.3, yb + 0.06, 0.6, 0.22, { size: 9.5, color: MUTED, align: "center" }); });
  A(s, px0, yb, px0 + pw, yb, { noarrow: true, color: MUTED, w: 0.75 });
  ROWS.forEach(([n, v, k], i) => {
    const y = py0 + i * rh, col = k < 0 ? BASE : k > 0 ? OURS : K1;
    if (i) A(s, lx, y, px0 + pw, y, { noarrow: true, color: LIGHT, w: 0.75 });
    T(s, n, lx, y, lw, rh, { size: 10, bold: k !== 0, color: k < 0 ? BASE : TXT });
    R(s, PX(v) - 0.07, y + rh / 2 - 0.07, 0.14, 0.14, { fill: col, ellipse: true });
    T(s, v.toFixed(3), PX(v) + (k < 0 ? 0.12 : -0.72), y, 0.6, rh, { size: 9.5, color: col, bold: true, align: k < 0 ? "left" : "right" });
  });
  T(s, "1319 题，一次的标准误约 0.6 个点：一个点以内的差，GSM8K 分不出来。", lx, yb + 0.34, 7.6, 0.26, { size: 10, color: MUTED });
  // 右：逐 token 分布对比
  const rx = 8.55, rw = 4.28;
  T(s, "逐 token 分布对比：几分钟，更灵敏", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  T(s, "同一批 400 条 prompt，贪心生成 16 个 token，逐个位置比 top-1 是否相同和 KL。先测同一配置跑两次的噪声底。", rx, 1.86, rw, 0.8, { size: 10.5, valign: "top", lsm: 1.08 });
  T(s, "和 FP8 对照的 top-1 一致率（第一个 decode 步）", rx, 2.74, rw, 0.24, { size: 9.5, color: MUTED });
  [["FP8 再跑一次（噪声底）", 1.0, K1], ["FP8 prefill + NVFP4 decode", 0.872, OURS], ["纯 NVFP4 权重", 0.679, BASE]].forEach(([n, v, c], i) => {
    const y = 3.04 + i * 0.5;
    T(s, n, rx, y, 2.15, 0.34, { size: 10 });
    R(s, rx + 2.2, y + 0.05, 1.5 * v, 0.24, { fill: c });
    T(s, v.toFixed(v === 1 ? 3 : 2), rx + 2.2 + 1.5 * v + 0.08, y, 0.5, 0.34, { size: 10.5, bold: true });
  });
  T(s, [{ text: "GSM8K 上并列的两个配置，这里能分出差别。", options: { bold: true, breakLine: true } },
    { text: "时间或算力紧时先用它筛，再对要交付的配置跑 GSM8K 和长输出检查。", options: { breakLine: true } },
    { text: "按客户要求调：", options: { bold: true } }, { text: "每个位宽都能单独退回，代价是明确的（KV 退回 bf16，KV 池减半；关掉 NVFP4 副本，低并发每用户速度少一成多）。" }], rx, 4.6, rw, 1.55, { size: 10.5, valign: "top", lsm: 1.08 });
  keyline(s, "现状：分布对比只在权重位宽这一组上跑过；KV、状态、ReplaySSM、DFlash2 这几项目前只有 GSM8K，分布对比待补");
  s.addNotes([
    "这页回答：改了这么多位宽，精度怎么保证。分两级。",
    "第一级，逐 token 分布对比：400 条 prompt（600–1000 token 的代码和文档片段），每条贪心生成 16 个 token，记录每个位置的 top-20 logprob；只比两边前缀完全相同的位置，看 top-1 一致率和 KL（在对照的 top-20 上算的近似值）。同一份 FP8 配置同卡再跑一次，top-1 一致率 1.000，这是噪声底。FP8 prefill + NVFP4 decode（MLP、GDN、lm_head 都走副本）：第一个 decode 步 0.872，之后各步 0.946；纯 NVFP4：0.679 和 0.935。KL 减去噪声底后，混合是纯 NVFP4 的约四成。",
    "第二级，GSM8K 1319 题（few-shot，真实接受），一次的标准误约 0.6 个点。图上的带是基线 ± 2 个标准误。逐项：基线 0.951；KV fp8 0.947；DFlash2 + trtllm attention 0.948；bf16 状态 0.947；ReplaySSM 0.945；最终配置 x6 0.946；低并发变体 0.945；FP8 prefill + NVFP4 decode 全开 0.946；纯 NVFP4 权重 0.933。另有长输出检查（长计数、倒数、照抄共 16 条，单条 650–4,391 token）：对照和带 ReplaySSM 的配置都是 16 / 16。",
    "图上各行不是严格逐项累加的同一条链，是各阶段的配置各测一次：KV fp8 = 基线 + KV fp8；第三行 = 再加 DFlash2、trtllm attention、显存 0.90、track interval；之后各行在此基础上加。",
    "按客户要求调：位宽都是独立的开关。要更保守可以把 KV 退回 bf16（KV 池减半，拐点提前）、关掉 NVFP4 副本（低并发每用户速度少 11%–15%）、状态退回 fp32。",
    "现状：分布对比目前只在权重这一组上跑过。KV fp8、bf16 状态、ReplaySSM、DFlash2 只有 GSM8K（都在噪声带内），分布对比待补。另外一个已知现象：命中缓存的请求和冷跑的输出不逐 token 相同，这是 prefill 切分不同带来的数值差，main 本身就这样，GSM8K 不受影响。",
  ].join("\n"));
}

// =====================================================================================================
// 结果
{
  const L = LEVELS, b0 = Object.fromEntries(PTS.b0.map((p) => [String(p.c), p])), o6 = Object.fromEntries(PTS.ours.map((p) => [String(p.c), p])), o7 = Object.fromEntries(PTS.x7.map((p) => [String(p.c), p]));
  const bsat = Math.max(...PTS.b0.map((p) => p.tput)), osat = o6["128"].tput;
  const s = page("结果", "合起来：同一张卡，饱和吞吐 " + kk(bsat) + " → " + kk(osat) + "，能带的负载从 16 棵到 64 棵", "数据：端到端回放，单卡 H100，官方 FP8 权重；每点新起服务，预热 5 分钟 + 计分 15 分钟（plots/pareto_points_wtE.json）");
  const GOOD = "0B7A63";
  T(s, "每个点是一档「同时活着的会话树数」，越靠右上越好。箭头：同一档从对照方最终配置（蓝）到我们的 x6（绿）。", 0.5, 1.4, 12.3, 0.22, { size: 9.5, color: MUTED });
  const SLA = 50;
  const pc = paretoChart(s, { x: 0.5, y: 2.22, w: 12.33, h: 2.8, legendY: 1.66, size: 8.5, keys: ["e0", "ck", "b0", "his", "ours", "x7", "lo"], arrows: ["his", "ours"],
    bands: { p50: [[SLA, PCFG.x.p50.max, "F3F8F6"]] } });
  // 读图的辅助：浅底色 = 一半用户不低于 50 token/s 的区域；每条线在这块里最靠上的点就是它能带的负载
  const g = pc.p50;
  T(s, "浅色区域：一半用户不低于 " + SLA + " token/s", g.L + g.PW - 3.1, g.top + 0.05, 3.0, 0.2, { size: 9.5, bold: true, color: HL, align: "right" });
  T(s, "区域里最靠上的点：x6 到 64 棵，x7 到 96 棵", g.fx(108), g.fy(o6["64"].tput) - 0.1, 3.4, 0.2, { size: 9.5, bold: true, color: GOOD });
  T(s, "基线到 16 棵为止", g.fx(60), g.fy(5600), g.fx(150) - g.fx(60), 0.2, { size: 9.5, bold: true, color: BASE, align: "right" });
  // 三个数（一行）
  [["饱和吞吐（基线 → x6）", kk(bsat) + " → " + kk(osat)],
   ["一半用户不低于 " + SLA + " token/s 时能带的负载", "16 棵 → 64 棵"],
   ["32 棵时首 token 等待 p90", Math.round(b0["32"].t90) + " s → " + o6["32"].t90.toFixed(1) + " s"]].forEach(([h, v], i) => {
    const x = 0.5 + i * 4.165, y = 5.62;
    R(s, x, y, 4.0, 0.56, { fill: WHITE, line: LIGHT2 });
    R(s, x, y, 0.06, 0.56, { fill: OURS });
    T(s, h, x + 0.2, y, 1.75, 0.56, { size: 9.5, color: MUTED, lsm: 1.02 });
    T(s, v, x + 1.95, y, 1.95, 0.56, { size: 16, bold: true, color: GOOD, align: "right" });
  });
  keyline(s, "两个最终配置按 SLA 选：x6 偏吞吐和首 token，x7（给 decode 留份额）偏每用户速度；低并发另有一个变体", 6.3, 0.46);
  s.addNotes([
    "这页回答：所有做法合起来，结果是什么。图是统一格式的 Pareto 图：纵轴是每张卡的吞吐（输入 + 输出），横轴是每用户速度（左图中位数，右图最慢 10%），每个点是一档会话树数，越靠右上越好。橙色三条是基线（main 不加参数、官方 cookbook 配置、main + 官方 FP8 权重 + 自带 MTP），蓝色是另一组的最终配置，绿色是我们的 x6，紫色是 x7，绿色虚线是低并发变体。标题里的「基线」指 main + FP8 + MTP。竖虚线是读图用的：一半用户不低于 50 token/s 时，基线只能带到 16 棵（9.4K tok/s），另一组到 48 棵（25.7K），x6 到 64 棵（33.3K），x7 到 96 棵（36.8K）。",
    "吞吐（tok/s）：main 默认 " + PTS.b0.map((p) => p.c + " 棵 " + p.tput).join("，") + "；x6 " + PTS.ours.map((p) => p.c + " 棵 " + p.tput).join("，") + "。负载轻时吞吐由负载决定，两条线重合；main 默认在 16 棵之后饱和并开始排队，x6 到 64 棵都跟着负载涨。",
    "每用户速度（Interactivity p50 / p90）：x6 " + PTS.ours.map((p) => p.c + " 棵 " + p.p50 + " / " + p.p90).join("，") + "；x7 " + PTS.x7.map((p) => p.c + " 棵 " + p.p50 + " / " + p.p90).join("，") + "。",
    "和另一组的最终配置比（同一份负载，1–2 次）：x6 的每用户速度中位数在 1–128 棵高 18%–62%（64 棵 2.7 倍），96 / 128 棵吞吐 +25% / +27%。和不加任何参数的 main（bf16 权重）比差距更大：32 棵 6.0K tok/s、TTFT p90 178 s。",
    "低并发变体（1–16 棵）：MLP 和 GDN 投影也走 NVFP4 副本，每用户速度中位数再高 11%–15%。精度：GSM8K x6 0.946、低并发变体 0.945（基线 0.951，标准误 0.6 个点）。",
  ].join("\n"));
}

// =====================================================================================================
// Roofline
{
  const LAD = Object.fromEntries(rdJ("results/q38sim-ladder.json").steps.map((x) => [x.key, x.tput]));
  const s = page("Roofline", "离硬件上限多远：饱和吞吐在功耗墙下上限的 " + Math.round(100 * PTS.ours.find((p) => p.c === 128).tput / LAD.roof_clk) + "%，软件还能拿的约三成", "模拟：算子时间放进调度模拟器回放同一批会话树（analysis/q38sim.py、results/q38sim-ladder.json）；吞吐对 18 个实测点的误差在 ±5% 以内");
  const GOOD = "0B7A63";
  T(s, "饱和吞吐的阶梯（千 token/s；除第一行外都是模拟）", 0.5, 1.5, 7.8, 0.3, { size: 13, bold: true });
  const ST = [["现在", LAD.meas, K1, "实测 128 棵 46K"], ["缓存命中补到理想值", LAD.hit, OURS], ["去掉 kernel 之外的开销", LAD.ovh, OURS], ["GEMM 换成现有最快的 kernel", LAD.best, OURS], ["所有 kernel 到功耗墙下的上限", LAD.roof_clk, K3], ["去掉功耗墙（数据手册算力）", LAD.roof, K4]];
  const lw = 2.75, bx = 0.5 + lw, sc = 4.3 / 110000, y0 = 2.0, rh = 0.56;
  ST.forEach(([n, v, c, extra], i) => {
    const y = y0 + i * rh, prev = i ? ST[i - 1][1] : 0;
    T(s, n, 0.5, y, lw - 0.1, 0.44, { size: 10.5, bold: i === 0 });
    if (i) R(s, bx, y + 0.06, prev * sc, 0.32, { fill: LIGHT });
    R(s, bx + (i ? prev * sc : 0), y + 0.06, (v - prev) * sc, 0.32, { fill: c });
    T(s, kk(v) + (i ? "（+" + Math.round(100 * (v / prev - 1)) + "%）" : "") + (extra ? "  " + extra : ""), bx + v * sc + 0.08, y, 2.3, 0.44, { size: 10.5, bold: true, color: i >= 1 && i <= 3 ? GOOD : TXT });
  });
  const yb = y0 + ST.length * rh + 0.05;
  [[1, 3, "软件能拿的：有依据", OURS], [4, 4, "理论值，现实里拿不满", K2], [5, 5, "硬件", MUTED]].forEach(([a, b, t, c]) => {
    const ya = y0 + a * rh + 0.04, yz = y0 + (b + 1) * rh - 0.06;
    A(s, 0.38, ya, 0.38, yz, { noarrow: true, color: c, w: 2.5 });
  });
  T(s, [{ text: "绿色三级加起来 " + kk(LAD.meas) + " → " + kk(LAD.best) + "（+" + Math.round(100 * (LAD.best / LAD.meas - 1)) + "%）", options: { bold: true, color: GOOD } }, { text: "：命中要改缓存策略，开销要先查清是什么，GEMM 要换权重缩放格式并重新验精度。蓝灰一级是 kernel 做到理论上限，GEMM 已经在 84%，能动的是小算子融合和 attention。" }], 0.5, yb, 7.8, 0.75, { size: 10.5, valign: "top", lsm: 1.08 });
  // 右：方法和一个结论
  const rx = 8.75, rw = 4.08;
  T(s, "怎么算的", rx, 1.5, rw, 0.3, { size: 13, bold: true });
  [["上限", "每类算子 = max(FLOP ÷ 峰值算力，读写字节 ÷ 显存带宽)，算子之间零开销"], ["现在", "每类 kernel 的实测时间乘层数相加；和服务端的忙时间只差一个固定系数"], ["系统", "放进调度模拟器，回放同一批会话树，输出同一套指标"]].forEach(([h, d], i) => {
    const y = 1.92 + i * 0.74;
    B(s, h, rx, y + 0.04, 0.62, 0.3, { fill: HL, noline: true, color: WHITE, size: 10, bold: true, r: 0.15, margin: 0 });
    T(s, d, rx + 0.74, y, rw - 0.74, 0.62, { size: 10, valign: "top", lsm: 1.05 });
  });
  R(s, rx, 4.25, rw, 1.8, { fill: "F1FBF7", line: OURS });
  T(s, "最慢 10% 用户的速度，差距不在 kernel", rx + 0.16, 4.33, rw - 0.3, 0.3, { size: 11.5, bold: true, color: GOOD });
  T(s, "把 kernel 都换成理论上限、调度不变，过了拐点最慢 10% 用户的速度还是塌到 20 左右；kernel 不变、只换调度，实测就回到 30。过载时先看调度，再看 kernel。", rx + 0.16, 4.66, rw - 0.3, 1.34, { size: 10.5, valign: "top", lsm: 1.1 });
  keyline(s, "Prefill 受算力限制，在上限的 68%；decode 受带宽限制，在上限的 51%–57%；功耗墙吃掉数据手册算力的 22%");
  s.addNotes([
    "这页回答：我们离硬件能做到的极限还有多远，差距在哪。做法是三层：Roofline（每类算子的下限）、算子相加（每类 kernel 的实测时间乘层数，和服务端指标的忙时间差一个 1.085 的固定系数，19 个实测点 ±4%）、系统模拟（单 GPU 调度模型 + harness 自己的发请求逻辑，回放同一批会话树）。",
    "阶梯（饱和吞吐，tok/s）：现在 " + LAD.meas + "（实测 128 棵 45.7K）→ 命中补到理想 " + LAD.hit + " → 去掉系统开销（前向比 kernel 相加多的 8.5%，加选批的 3%）" + LAD.ovh + " → GEMM 换 cuBLASLt " + LAD.best + " → 所有 kernel 到功耗墙下的 Roofline " + LAD.roof_clk + " → 数据手册算力 " + LAD.roof + "。",
    "功耗墙：H100 连续跑 FP8 GEMM 顶在 680–700 W，频率从标称 1.83 GHz 降到约 1.43 GHz，算力按 78 折算。这个数来自我们这张卡，换卡或换散热会变。",
    "模拟器的准确度：吞吐 18 个实测点全部在 ±5% 以内；每用户速度中位数多数在 ±25% 以内；x7 的 p90 在 48 棵以上高估 36%–58%；过载档的首 token 长尾低估 2–4 倍。所以容量和「时间花在哪」可以信，长尾只看方向。",
    "p90 的结论：Roofline 的 kernel 配 x6 的调度，64 棵以上 p90 是 17–22（x6 实测 10–13）；同样的 kernel 配 x7 的调度是 72–79（模拟器对 x7 的 p90 偏高约 1.5 倍）。",
  ].join("\n"));
}

// =====================================================================================================
// 下一步
{
  const s = page("下一步", "下一步：先拿有依据的三成，再验证两个结构性的方向", "预期收益来自模拟和微基准的推算，不是端到端实测");
  const GOOD = "0B7A63";
  const ROWS = [
    ["缓存", "子 agent 分叉处的命中缺口", "饱和吞吐 +6%", "分叉点落在两个快照之间。要在分叉点补快照，改缓存策略"],
    ["系统", "查清 kernel 之外的 8.5% 开销", "饱和吞吐 +14%", "前向时间比 kernel 相加多出的部分，还没定位是什么"],
    ["Prefill", "GEMM 换更快的 kernel", "饱和吞吐 +6%", "要换权重缩放格式，并重新过精度验证"],
    ["Decode", "小算子融合，消掉 kernel 间隙", "每轮 −2.6 ms 以内", "megakernel 的思路，要按 dense 模型和 H100 重做"],
    ["调度", "收回留份额带来的首 token 长尾", "p99 回到 x6 的水平", "给等得最久的冷请求设上限，或者把 prefill 分到另一张卡"],
    ["系统", "prefill 和 decode 分到不同的卡", "最慢 10% 的速度 +64%", "早期在另一种负载上测过，要在现在的回放上重测"],
    ["精度", "给其余几项补分布对比", "—", "KV、状态、ReplaySSM、DFlash2；以及每条路径只留 1 份快照的整条曲线"],
  ];
  const X = [0.5, 1.75, 5.6, 7.75], W = [1.2, 3.8, 2.1, 5.08], y0 = 1.55, rh = 0.6;
  ["方面", "做什么", "预期（推算）", "要先解决什么"].forEach((h, j) => T(s, h, X[j] + 0.1, y0, W[j], 0.3, { size: 11, bold: true, color: MUTED }));
  A(s, 0.5, y0 + 0.33, 12.83, y0 + 0.33, { noarrow: true, color: LINE, w: 1 });
  ROWS.forEach((r, i) => {
    const y = y0 + 0.4 + i * rh;
    if (i % 2 === 0) R(s, 0.5, y, 12.33, rh - 0.04, { fill: LIGHT });
    T(s, r[0], X[0] + 0.1, y, W[0], rh - 0.04, { size: 11, color: MUTED });
    T(s, r[1], X[1] + 0.1, y, W[1] - 0.15, rh - 0.04, { size: 11.5, bold: true });
    T(s, r[2], X[2] + 0.1, y, W[2] - 0.1, rh - 0.04, { size: 10.5, bold: true, color: GOOD });
    T(s, r[3], X[3] + 0.1, y, W[3] - 0.15, rh - 0.04, { size: 10.5 });
  });
  keyline(s, "前三行加起来是饱和吞吐 47K → 约 60K；kernel 做到理论上限的那一段（60K → 86K）不指望拿满", 6.25);
  s.addNotes([
    "这页回答：还有哪些空间，按什么顺序做。预期栏都是推算：前三行来自调度模拟器的阶梯，decode 那行来自算子分解里「小算子和 kernel 间隙」那一项，PD 那行来自 12-04 在完整 AgentX 上的 1P+1D 实测（等负载下吞吐不亏，p90 每用户速度 +64%，TTFT 中位数略差）。",
    "精度那行：逐 token 分布对比目前只在权重位宽上跑过；每条路径严格只留 1 份快照的配置只在分窗口回放上测过（命中 0.70 对 0.78），端到端回放上只测过限 2 份（−1.5 个点）。",
  ].join("\n"));
}

drawNav();
pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote " + f + "（" + pageNo + " 页）"));
