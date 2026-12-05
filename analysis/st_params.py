#!/usr/bin/env python3
"""st_params.py <model_dir> : 只读 safetensors 头，按类别统计参数个数和字节数（不读权重本体）。"""
import sys, json, struct, glob, re, os
from collections import defaultdict
cat = defaultdict(lambda: [0, 0]); dt = defaultdict(int)
def kind(n):
    if "mtp" in n.lower() and "mlp" not in n: pre = "mtp."
    else: pre = ""
    if re.search(r"mlp\.(gate|up|down)_proj", n): return pre + "mlp"
    if "linear_attn" in n: return pre + "gdn_proj" if re.search(r"in_proj|out_proj", n) else pre + "gdn_other"
    if re.search(r"self_attn|\.attn\.", n): return pre + "attn_proj"
    if "lm_head" in n: return "lm_head"
    if "embed_tokens" in n: return "embed"
    if "visual" in n or "vision" in n: return "vision"
    return pre + "other"
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
    for name, m in hdr.items():
        if name == "__metadata__": continue
        cnt = 1
        for s in m["shape"]: cnt *= s
        nb = m["data_offsets"][1] - m["data_offsets"][0]
        k = kind(name); cat[k][0] += cnt; cat[k][1] += nb; dt[(k, m["dtype"])] += nb
tot = sum(v[1] for v in cat.values())
print(f"total {tot/1e9:.2f} GB")
for k in sorted(cat, key=lambda k: -cat[k][1]):
    d = ", ".join(f"{t}:{b/1e9:.2f}GB" for (kk, t), b in sorted(dt.items()) if kk == k)
    print(f"  {k:14s} elems {cat[k][0]/1e9:7.3f} B  bytes {cat[k][1]/1e9:6.2f} GB  [{d}]")
