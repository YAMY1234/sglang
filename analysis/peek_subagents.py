#!/usr/bin/env python3
"""Show the structure of subagent conversations in the AgentX corpus (lengths, prefix reuse, timing)."""
import json, sys, statistics as st
path = sys.argv[1]; cap = int(sys.argv[2]); shown = 0
def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
mono = nonmono = 0; first_isl = []; reuse = []; kept_len = []; kept_mean = []; types = {}
keys_seen = set(); trace_keys = set(); sub_keys = set()
with open(path) as f:
    for ln, line in enumerate(f):
        t = json.loads(line); trace_keys |= set(t.keys())
        for r in t["requests"]:
            if r.get("type") != "subagent": continue
            sub_keys |= set(r.keys()); types[r.get("subagent_type")] = types.get(r.get("subagent_type"), 0) + 1
            cs = [c for c in r["requests"] if c.get("type") in ("n", "s")]
            if not cs: continue
            keys_seen |= set(cs[0].keys())
            first_isl.append(cs[0]["in"])
            kept = []
            for c in cs:
                if c["in"] + max(c["out"], 1) > cap: break
                kept.append(c)
            kept_len.append(len(kept))
            if kept: kept_mean.append(st.mean(c["in"] for c in kept))
            for a, b in zip(cs, cs[1:]):
                if b["in"] >= a["in"]: mono += 1
                else: nonmono += 1
                if b["hash_ids"]: reuse.append(common_prefix(a["hash_ids"], b["hash_ids"]) / len(b["hash_ids"]))
            if shown < 3 and 6 <= len(cs) <= 14:
                shown += 1
                print(f"--- trace line {ln} id={t['id'][:12]} block_size={t['block_size']} subagent {r.get('agent_id')} type={r.get('subagent_type')} t={r.get('t')} dur_ms={r.get('duration_ms')} tool_tokens={r.get('tool_tokens')} system_tokens={r.get('system_tokens')} n_req={len(cs)}")
                prev = None
                for c in cs:
                    cp = common_prefix(prev["hash_ids"], c["hash_ids"]) if prev else 0
                    print(f"    t={c['t']:.1f} type={c['type']} in={c['in']} out={c['out']} n_hash={len(c['hash_ids'])} shared_prefix_blocks={cp} api_time={c.get('api_time')} think={c.get('think_time')} stop={c.get('stop')} in_types={c.get('input_types')} out_types={c.get('output_types')}")
                    prev = c
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
print("trace keys:", sorted(trace_keys)); print("subagent entry keys:", sorted(sub_keys)); print("child request keys:", sorted(keys_seen))
print("subagent types:", dict(sorted(types.items(), key=lambda kv: -kv[1])[:10]))
print(f"consecutive child requests: in non-decreasing {mono}, decreasing {nonmono}; prefix reuse fraction mean={st.mean(reuse):.3f} p10={pct(reuse,.1):.3f} p50={pct(reuse,.5):.3f}")
print(f"first-request ISL: mean={st.mean(first_isl):.0f} p10={pct(first_isl,.1)} p50={pct(first_isl,.5)} p90={pct(first_isl,.9)}")
print(f"leading turns under cap {cap}: groups={len(kept_len)} zero={sum(1 for k in kept_len if k==0)} mean={st.mean(kept_len):.1f} p50={pct(kept_len,.5)} p90={pct(kept_len,.9)} max={max(kept_len)}; >=3 turns: {sum(1 for k in kept_len if k>=3)}, >=5: {sum(1 for k in kept_len if k>=5)}, >=8: {sum(1 for k in kept_len if k>=8)}")
h = {}
for m in kept_mean: h[int(m // 5000 * 5000)] = h.get(int(m // 5000 * 5000), 0) + 1
print("per-group mean ISL of kept prefix (5K bins):", dict(sorted(h.items())))
