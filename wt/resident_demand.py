"""Resident-set demand of the e2e replay (toy server): every 10 s, the KV tokens and state checkpoints
needed so that every chain that will continue finds its last prompt cached (cap 1 = one checkpoint
per chain tail; level-3 uncapped adds one per 8k prefill chunk + one per 256 decode tokens)."""
import gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
from replay import _q
B = 64
tf = json.load(gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "workloads", "wR_cc256k_s0.trees.json.gz"), "rt"))
trees = tf["trees"]
orig = RP.Play.note_sent
def note_sent(self, k):
    self.__dict__.setdefault("last_sent", {})[self.reqs[k]["chain"]] = k
    return orig(self, k)
RP.Play.note_sent = note_sent

def run(N, dur=1200.0, dt=0.02, P=10_000.0, tpot=lambda n: 0.006 + 0.0018 * n):
    rp = RP.Replay(trees, tf["measure"], N, "sim")
    now = 0.0
    queue, dec, samples = [], [], []
    for p, k in rp.begin(now):
        p.note_sent(k)
    rp.go(now)
    nxt_sample = 0.0
    while now < dur:
        sends, _ = rp.poll(now)
        for p, k in sends:
            s = p.note_sent(k); r = p.reqs[k]
            queue.append([p, k, r["input_len"] - s, r["output_len"]])
        budget = P * dt
        while queue and budget > 0:
            take = min(budget, queue[0][2]); queue[0][2] -= take; budget -= take
            if queue[0][2] <= 0: dec.append(queue.pop(0))
        if dec:
            step = dt / tpot(len(dec))
            for it in dec: it[3] -= step
            for it in [x for x in dec if x[3] <= 0]:
                dec.remove(it); rp.done(it[0], it[1], now + dt)
        if now >= nxt_sample:
            nxt_sample += 10.0
            tok = ck1 = ck3 = 0
            for p in rp.plays:
                pend = set(p.due) | set(p.left) | p.inflight
                active = {p.reqs[k]["chain"] for k in pend}
                blocks = set()
                for c in active:
                    k = p.__dict__.get("last_sent", {}).get(c)
                    if k is None: continue
                    r = p.reqs[k]
                    blocks.update(r["h"][: r["in_trace"] // B])
                    ck1 += 1
                    ck3 += 1 + r["input_len"] // 8192 + r["output_len"] // 256
                tok += len(blocks) * B
            run_ = len(queue) + len(dec)
            samples.append((tok, ck1, ck3, run_))
        now += dt
    out = {}
    for i, name in enumerate(["resident_tokens", "ckpt_cap1", "ckpt_level3", "running"]):
        xs = [s[i] for s in samples]
        out[name] = (_q(xs, 0.5), _q(xs, 0.9), max(xs))
    return out

for N in (4, 16, 32, 64):
    o = run(N)
    print(f"N={N:>2} " + "  ".join(f"{k} p50/p90/max={v[0]}/{v[1]}/{v[2]}" for k, v in o.items()))
