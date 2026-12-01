#!/usr/bin/env python3
"""mk_fvrT.py SRC_T6.cu T OUT.cu [--legacy163] (k31-kern-opmb 12-01): K31HT_KDA_FVR kernel at T verify rows from the T 6 source.

Re-derives the lost generator mk_fvr6.py (wkda WKDAR129.3: 'every T-dependent site is emitted by one generator whose T 5 output
equals v1.6.3 byte for byte'). Every rule is an exact-string rewrite of a T 6 site with an asserted occurrence count, so a source that
does not have the site fails loudly. Closed forms (P = T + 3 staging positions: 3 conv taps + T tokens):
  staging: q / k / v pos-major 768 P B, ga 256 T B, params 6,656 B; STB = 768 P + 256 T + 6656; XB + CB = 768 P + 256 T; NCH = STB / 16
  prep-out POB = 512 (T + 1) (512 B scalars + T x 128 FP32 v rows); B rows: W 0..2T-1, W_lo 2T..4T-1, zero rows 4T..23 (none at T 6)
  scalar dots (value order): kk[s] kk[t] (s < t), kk[s] qq[t] (s <= t), |k_t|^2, |q_t|^2: L = T^2 + 2T live values, KK0 = T^2
  reduce-scatter: strides 16 / 8 / 4 / 2 / 1, each keeps ceil(n / 2); the per-lane final value index walks the stages back
  BST copy list (v1.6.5): 3P q / k / v copies, T ga rows, 3 conv weights, 1 dt_bias; BST-T boxes (v1.6.6): mqkv (128, 3, T), ga (128, T)
--legacy163: the v1.6.3 input (no BST / BST-T sites) - used to check the rules against the T 5 original (md5 925730b1).
Binding SMEM per T (kda_fvr.py): used bytes at NS 2, VAR 0 + 2,576 (T 6: 230,528, T 5: 226,432, as the shipped bindings)."""
import argparse
import math
import sys


def fmt(n):
    return f"{n:,}"


def smem_for(T):
    P = T + 3
    stb = 768 * P + 256 * T + 6656
    pob = 512 * (T + 1)
    used = 2 * 65536 + 49152 + 2 * stb + 4 * pob + 2048 + 256 + 128 + 384 + 256 + 112
    return used + 2576


def rep(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"site count {n} != {count}: {old[:120]!r}")
    return s.replace(old, new)


def prod(a, b):  # aa[a] * ... * aa[b]
    return " * ".join(f"aa[{i}]" for i in range(a, b + 1))


def values(T):
    v = []
    for t in range(1, T):
        for s in range(t):
            v.append((f"kk[{s}] * kk[{t}] * ({prod(s + 1, t)})", t * 6 + s))
    for t in range(T):
        for s in range(t + 1):
            v.append((f"kk[{s}] * qq[{t}]" if s == t else f"kk[{s}] * qq[{t}] * ({prod(s + 1, t)})", 36 + t * 6 + s))
    for t in range(T):
        v.append((f"kk[{t}] * kk[{t}]", 72 + t))
    for t in range(T):
        v.append((f"qq[{t}] * qq[{t}]", 80 + t))
    assert len(v) == T * T + 2 * T
    return v


def stages(L):
    out, n = [], L
    for stride in (16, 8, 4, 2, 1):
        k = (n + 1) // 2
        out.append((stride, n, k))
        n = k
    return out


def gen(src, T, legacy163=False):
    P = T + 3
    QKVB, GAB = 768 * P, 256 * T
    POFF = QKVB + GAB
    STB = POFF + 6656
    XB = POFF - 2304
    NCH, POB = STB // 16, 512 * (T + 1)
    L = T * T + 2 * T
    s = src
    s = rep(s, "#define T 6\n", f"#define T {T}\n")
    s = rep(s, "#define KK0 36\n", f"#define KK0 {T * T}\n")
    s = rep(s, "#define STB 15104  // v1.6: 6,912 (q / k / v pos-major) + 1,536 (ga) + 6,656 (params)\n",
            f"#define STB {STB}  // v1.6: {fmt(QKVB)} (q / k / v pos-major) + {fmt(GAB)} (ga) + 6,656 (params)\n")
    s = rep(s, "#define XB 6144  // v1.6: XB + CB = 8,448 = the params offset (og rows dropped)\n",
            f"#define XB {XB}  // v1.6: XB + CB = {fmt(POFF)} = the params offset (og rows dropped)\n")
    s = rep(s, "#define NCH 944\n", f"#define NCH {NCH}\n")
    s = rep(s, "#define POB 3584\n", f"#define POB {POB}\n")
    s = rep(s, 'static_assert(NS != 2 || OFF_TSLOT + 112u <= 230528u, "T 6 NS 2 layout exceeds the binding SMEM");',
            f'static_assert(NS != 2 || OFF_TSLOT + 112u <= {smem_for(T)}u, "T {T} NS 2 layout exceeds the binding SMEM");')
    s = rep(s, "if (by < 6912) {  // v1.6 TL: [pos 0..8][vec q / k / v][128 BF16]; pos 0..2 = conv taps, 3..8 = tokens",
            f"if (by < {QKVB}) {{  // v1.6 TL: [pos 0..{P - 1}][vec q / k / v][128 BF16]; pos 0..2 = conv taps, 3..{P - 1} = tokens", 2)
    s = rep(s, "const int b2 = by - 6912, t = b2 >> 8, off = (b2 & 255) >> 1;", f"const int b2 = by - {QKVB}, t = b2 >> 8, off = (b2 & 255) >> 1;", 2)
    old_zero = ("  // T 6 (wkda WKDAR129.3): B rows 0-23 are all live every item (W 0-11, W_lo 12-23), written by the prep before its fence + b_full arrive;\n"
                "  // no zero rows, so no zero loop. The E12 fence stays (orders any setup generic store before an async-proxy read; costs one fence).\n"
                "  fence_async_smem();  // v1.3 (E12)\n")
    if T == 6:
        new_zero = old_zero
    else:
        Z = 24 - 4 * T
        lz = int(math.log2(Z))
        assert 1 << lz == Z, "zero rows must be a power of two"
        new_zero = (f"  for (u32 i = tid; i < 4u * 4u * {Z}u * 8u; i += 544u) {{  // zero B rows {4 * T}-23 of the 4 buffers\n"
                    f"    const u32 bb = i >> {5 + lz}, c = (i >> {3 + lz}) & 3u, rr = {4 * T}u + ((i >> 3) & {Z - 1}u), qq = i & 7u;\n"
                    "    sts4(sB0 + bb * 12288u + bswz(rr, c * 32u + qq * 4u), make_float4(0.f, 0.f, 0.f, 0.f));\n"
                    "  }\n"
                    f"  fence_async_smem();  // v1.3 (E12): order the setup's generic stores (B rows {4 * T}-23) before any async-proxy (MMA) read\n")
    s = rep(s, old_zero, new_zero)
    s = rep(s, "      float X[12];\n", f"      float X[{2 * T}];\n")
    s = rep(s, "for (int nn = 0; nn < 12; nn++) X[nn] = __uint_as_float(dv[nn]) + __uint_as_float(dv[12 + nn]) + __uint_as_float(dw[nn]);",
            f"for (int nn = 0; nn < {2 * T}; nn++) X[nn] = __uint_as_float(dv[nn]) + __uint_as_float(dv[{2 * T} + nn]) + __uint_as_float(dw[nn]);")
    s = rep(s, "yq[t] = X[6 + t] * iq[t];", f"yq[t] = X[{T} + t] * iq[t];")
    # per-lane scalar slot table
    vals = values(T)
    slots = [sl for _, sl in vals]
    chunks = [slots[i:i + 8] for i in range(0, L, 8)]
    words = []
    for ch in chunks:
        w = 0
        for k, b in enumerate(ch):
            w |= b << (8 * k)
        words.append(f"0x{w:016x}ull")
    expr = words[-1]
    for i in range(len(words) - 2, -1, -1):
        expr = f"(cc_ < {8 * (i + 1)}u ? {words[i]} : {expr})"
    expr = expr[1:-1]  # outermost without parentheses, as the source
    old_sw = ("    const unsigned long long sw_ = cc_ < 8u ? 0x19181413120d0c06ull : (cc_ < 16u ? 0x242221201f1e1b1aull : (cc_ < 24u ? 0x3837363231302b2aull : "
              "(cc_ < 32u ? 0x4342403f3e3d3c39ull : (cc_ < 40u ? 0x4b4a494847464544ull : 0x5554535251504d4cull))));\n"
              "    const int myslot = cc_ < 48u ? (int)((sw_ >> ((cc_ & 7u) * 8u)) & 0xFFull) : -1;\n")
    new_sw = (f"    const unsigned long long sw_ = {expr};\n"
              f"    const int myslot = cc_ < {L}u ? (int)((sw_ >> ((cc_ & 7u) * 8u)) & 0xFFull) : -1;\n")
    s = rep(s, old_sw, new_sw)
    # final value index of each lane after the reduce-scatter
    st = stages(L)
    kf = st[-1][2]
    old_rbi = "      int old = q;\n" + "".join(
        f"      old = (old < 0) ? -1 : old + ((pl & {sd}) ? {k} : 0);\n      if (old >= {n}) old = -1;\n"
        for sd, n, k in reversed(stages(48)))
    new_rbi = ("      int old = q;\n" if kf == 2 else f"      int old = q < {kf} ? q : -1;  // T {T}: the last stage keeps {kf} slot(s)\n") + "".join(
        f"      old = (old < 0) ? -1 : old + ((pl & {sd}) ? {k} : 0);\n      if (old >= {n}) old = -1;\n" for sd, n, k in reversed(st))
    s = rep(s, old_rbi, new_rbi)

    def rb_block(Lv):
        sts = stages(Lv)
        nsh = sum(k for _, _, k in sts)
        out = f"      // v1.4 rb: reduce-scatter over the {Lv} live values ({nsh} shuffles; pairing order 16 / 8 / 4 / 2 / 1 as v1.3, so the same sums)\n"
        for sd, n, k in sts:
            out += f"      {{  // RB stride {sd}: {n} slots -> {k} kept\n        const bool up = (pl & {sd}) != 0;\n"
            for i in range(k):
                if i + k < n:
                    out += (f"        {{ const float snd = up ? v[{i}] : v[{i + k}]; const float kee = up ? v[{i + k}] : v[{i}]; "
                            f"v[{i}] = kee + __shfl_xor_sync(0xffffffffu, snd, {sd}); }}\n")
                else:
                    out += (f"        {{ const float snd = up ? v[{i}] : 0.f; const float kee = up ? 0.f : v[{i}]; "
                            f"v[{i}] = kee + __shfl_xor_sync(0xffffffffu, snd, {sd}); }}\n")
            out += "      }\n"
        return out
    s = rep(s, rb_block(48), rb_block(L))
    s = rep(s, "      if (c < 48) {\n", f"      if (c < {L}) {{\n")
    s = rep(s, "xg[t] = bx[3456 + t * 128 + c];", f"xg[t] = bx[{QKVB // 2} + t * 128 + c];")
    s = rep(s, "sts1(sB + bswz((u32)(12 + t), (u32)c), wkv - hk);", f"sts1(sB + bswz((u32)({2 * T} + t), (u32)c), wkv - hk);")
    s = rep(s, "sts1(sB + bswz((u32)(12 + T + t), (u32)c), wqv - hq);", f"sts1(sB + bswz((u32)({2 * T} + T + t), (u32)c), wqv - hq);")

    def vblock(T_):
        out = "".join(f"        v[{i}] = {e};\n" for i, (e, _) in enumerate(values(T_)))
        return out + "".join(f"        v[{i}] = 0.f;\n" for i in range(T_ * T_ + 2 * T_, 64))
    s = rep(s, vblock(6), vblock(T))
    if not legacy163:
        NQB = 3 * P + T + 4
        s = rep(s, 'static_assert(27 * 256 + 6 * 256 + 3 * 2048 + 512 == STB && 6912 + 1536 == XB + CB, "BST copy list must cover the staging layout");',
                f'static_assert({3 * P} * 256 + {T} * 256 + 3 * 2048 + 512 == STB && {QKVB} + {GAB} == XB + CB, "BST copy list must cover the staging layout");')
        s = rep(s, "  // v1.6.5 BST: item staging as 37 cp.async.bulk copies onto BAR(3 + g_). Copy q: 0..26 = position q / 3 (0..2 conv taps, 3..8 tokens) x vector\n"
                   "  // q % 3 (q / k / v), 256 B; 27..32 = ga row q - 27, 256 B; 33..35 = conv weights w_q / w_k / w_v, 2,048 B; 36 = dt_bias, 512 B: the same bytes at the\n",
                f"  // v1.6.5 BST: item staging as {NQB} cp.async.bulk copies onto BAR(3 + g_). Copy q: 0..{3 * P - 1} = position q / 3 (0..2 conv taps, 3..{P - 1} tokens) x vector\n"
                f"  // q % 3 (q / k / v), 256 B; {3 * P}..{3 * P + T - 1} = ga row q - {3 * P}, 256 B; {3 * P + T}..{3 * P + T + 2} = conv weights w_q / w_k / w_v, 2,048 B; "
                f"{NQB - 1} = dt_bias, 512 B: the same bytes at the\n")
        s = rep(s, "      if (q < 27) {\n", f"      if (q < {3 * P}) {{\n")
        s = rep(s, "      } else if (q < 33) {\n        const int t = q - 27;\n        off = 6912u + (u32)t * 256u;\n",
                f"      }} else if (q < {3 * P + T}) {{\n        const int t = q - {3 * P};\n        off = {QKVB}u + (u32)t * 256u;\n")
        s = rep(s, "      } else if (q < 36) {\n        const int vv = q - 33;\n", f"      }} else if (q < {3 * P + T + 3}) {{\n        const int vv = q - {3 * P + T};\n")
        s = rep(s, "if (MODE == 8 && q == 36) return;", f"if (MODE == 8 && q == {NQB - 1}) return;")
        s = rep(s, "for (int q = 0; q < 37; q++) one(q);", f"for (int q = 0; q < {NQB}; q++) one(q);")
        s = rep(s, "if (c_ + 32 < 37) one(c_ + 32);", f"if (c_ + 32 < {NQB}) one(c_ + 32);")
        s = rep(s, "3 * 768 + 128 * 3 * T * 2 == 6912 && 6912 + 128 * T * 2 == XB + CB", f"3 * 768 + 128 * 3 * T * 2 == {QKVB} && {QKVB} + 128 * T * 2 == XB + CB")
        s = rep(s, "  // pos 3..8 (4,608 B); MODE 9 PLANT pmq: one row late", f"  // pos 3..{P - 1} ({fmt(768 * T)} B); MODE 9 PLANT pmq: one row late")
        s = rep(s, "tma2d(dst0 + 6912u, &MP->ga, bar, h_ * 128, bos_);  // ga rows (1,536 B)", f"tma2d(dst0 + {QKVB}u, &MP->ga, bar, h_ * 128, bos_);  // ga rows ({fmt(GAB)} B)")
        s = rep(s, "rows), box (128, 3, 6)", f"rows), box (128, 3, {T})")
        s = rep(s, "  // ga BF16 (qdim, rows), box (128, 6)", f"  // ga BF16 (qdim, rows), box (128, {T})")
    # entry names (code only)
    s = s.replace('__launch_bounds__(544, 1) fvr_t6_', f'__launch_bounds__(544, 1) fvr_t{T}_')
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("T", type=int)
    ap.add_argument("out")
    ap.add_argument("--legacy163", action="store_true")
    a = ap.parse_args()
    assert 4 <= a.T <= 6
    src = open(a.src).read()
    body = gen(src, a.T, a.legacy163)
    hdr = (f"// k31-kern-opmb 12-01: K31HT_KDA_FVR kernel at T {a.T} (DFlash2 K{a.T - 1}), generated by mk_fvrT.py from the T 6 source "
           f"(rules checked: the T 5 output of the v1.6.3 T 6 source equals v1.6.3 (925730b1) in every code line). Binding SMEM {smem_for(a.T)}.\n")
    open(a.out, "w").write(hdr + body if a.T != 6 else body)
    print(a.out, a.T, "smem", smem_for(a.T))


if __name__ == "__main__":
    main()
