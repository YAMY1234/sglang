"""Variant R, end-to-end replay (aiperf agentic-replay style): session trees, a pure scheduler, an
offline hit simulator (HitSim) and the async client that drives a live server.

Session tree (one per kept trace). A trace's requests come in streams: the main agent and one per
subagent entry. Inside a stream, requests are split into chains by hash-id prefix evidence, like
AgentX/aiperf flattened-agent detection: a request continues a chain when it extends the chain's tail
(or keeps only a prefix of it that is never touched again: compaction), the tail has finished and the
model is the same; otherwise it spawns a new chain. A chain is strictly serial. Each chain except the
main one has a parent chain (a subagent stream's first chain: the main chain; a spawned chain: the
chain it forked from). Only kept requests (workload.r_select) are replayed; their dependencies:

    chain predecessor  the previous kept request of the same chain
    spawn              a chain's first kept request waits for the parent chain's latest kept request
                       that finished (recorded) by the time the chain started
    join               the parent's first kept request after a child chain finished (recorded) waits
                       for that child's last kept request (children still running then are background)

A request is due once all its dependencies are done, at max over deps of done + recorded gap (the
recorded start minus the dependency's recorded end, >= 0). A request with no dependency (the main
chain's first, or a chain whose parent has no earlier kept request: "orphan", the parent turn was
filtered out by the length cap) runs on the tree's recorded clock.

Scheduler (Replay): `lanes` trees live at once; a lane takes the next tree (shuffled, every tree once
before any repeats) only when its tree has fully drained. Idle caps: when nothing is in flight anywhere
and the next timer is more than `idle_global` s away, every pending timer moves earlier by the excess;
when one tree has nothing in flight, its own timers move so it waits at most `idle_tree` s. The first
tree of a lane starts at a seeded t* in [0.25, 0.75] of its recorded span: requests before t* are not
sent, except each chain in progress at t* first sends its last request before t* (primer, unmeasured,
same marker) so the measured continuation finds its prefix cached. Each tree play gets a cache marker
(run id, recycle pass, lane, trace): prompt blocks are drawn from the pool at offsets keyed by it, so
plays never share cache with each other, with the warm-up set or with an earlier recycle of the tree.
"""
from __future__ import annotations

import hashlib
import random

from workload import R_BLOCK, _r_post

R_EPS = 0.5          # s: tolerance when comparing recorded start/end times
R_TSTAR = (0.25, 0.75)


# ----------------------------------------------------------------------------------------------- trees
def _lcp(a: list, b: list) -> int:
    """Longest common prefix length (binary search on slice equality: C-speed)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def r_chains(stream: list[dict], name: str) -> dict[int, tuple[str, str | None]]:
    """Split one stream (requests sorted by t) into chains. Returns flat index -> (chain id, parent
    chain id or None). The chain holding the stream's first request is `name`; spawned chains are
    `name:fa:NNN` with the chain they forked from (largest common prefix) as parent, `name` if none."""
    chains: list[dict] = []  # {"id", "parent", "tail", "model"}
    out: dict[int, tuple[str, str | None]] = {}
    for pos, r in enumerate(stream):
        h, full = r["h"], r["in"] // R_BLOCK
        free = [c for c in chains if c["model"] == r["model"] and c["tail"]["end"] <= r["t"] + R_EPS]
        best, best_n = None, -1
        for c in free:  # extension: r starts with every full block of the chain's tail
            tf = c["tail"]["in"] // R_BLOCK
            if tf and tf <= len(h) and h[:tf] == c["tail"]["h"][:tf] and tf > best_n:
                best, best_n = c, tf
        if best is None:  # join seam (compaction / context edit): keeps a prefix the tail's rest is never reused
            for c in free:
                m = _lcp(c["tail"]["h"], h)
                if m <= best_n or m == 0:
                    continue
                if all(_lcp(x["h"], c["tail"]["h"]) <= m for x in stream[pos + 1 :]):
                    best, best_n = c, m
        if best is None:
            par, pn = None, 0
            for c in chains:
                m = _lcp(c["tail"]["h"], h)
                if m > pn:
                    par, pn = c, m
            cid = name if not chains else f"{name}:fa:{len(chains) - 1:03d}"
            best = {"id": cid, "parent": (par["id"] if par else name) if chains else None, "tail": r,
                    "model": r["model"]}
            chains.append(best)
        best["tail"] = r
        out[r["i"]] = (best["id"], best["parent"])
        del full
    return out


def r_tree(flat: list[dict], kept: list[dict], trace_id: str, ti: int) -> dict:
    """The replay tree of one trace. flat: workload.r_flatten output (all requests); kept: this
    trace's workload.r_select requests (k, i, cuts, ...). Request times are relative to the trace's
    first request (s, ms precision)."""
    streams: dict[str, list[dict]] = {}
    for r in flat:
        streams.setdefault(r["ch"], []).append(r)
    chain_of: dict[int, str] = {}
    parent: dict[str, str | None] = {}
    first_t: dict[str, float] = {}
    last_end: dict[str, float] = {}
    for sname, reqs in streams.items():
        cname = "main" if sname == "main" else f"sa:{sname}"
        for i, (cid, par) in r_chains(reqs, cname).items():
            chain_of[i] = cid
            if cid not in parent:
                parent[cid] = par if par is not None else (None if sname == "main" else "main")
    for r in flat:  # recorded span of each chain (all requests, kept or not)
        c = chain_of[r["i"]]
        first_t.setdefault(c, r["t"])
        last_end[c] = max(last_end.get(c, 0.0), r["end"])
    if "main" not in first_t:  # every main request filtered at the source: subagent streams are roots
        for c, p in parent.items():
            if p == "main":
                parent[c] = None
    t0 = flat[0]["t"] if flat else 0.0
    by_chain: dict[str, list[dict]] = {}
    for r in kept:
        by_chain.setdefault(chain_of[r["i"]], []).append(r)
    deps: dict[int, list[int]] = {r["k"]: [] for r in kept}
    kind: dict[str, str] = {}
    for c, rs in by_chain.items():
        for a, b in zip(rs, rs[1:]):
            deps[b["k"]].append(a["k"])
        p = parent.get(c)
        prs = by_chain.get(p, []) if p else []
        if not prs:
            kind[c] = "root" if p is None or p not in first_t else "orphan"
            continue
        start = first_t[c]
        spawn = [x for x in prs if x["end"] <= start + R_EPS]
        if not spawn:
            kind[c] = "orphan"
        else:
            kind[c] = "child"
            deps[rs[0]["k"]].append(spawn[-1]["k"])
        lo = spawn[-1]["k"] if spawn else -1
        last = rs[-1]
        join = next((x for x in prs if x["k"] > lo and x["t"] > last["t"] and x["t"] + R_EPS >= last_end[c]), None)
        if join is not None:
            deps[join["k"]].append(last["k"])
    rows = []
    for r in kept:
        c = chain_of[r["i"]]
        rows.append({"k": r["k"], "chain": c, "t": round(r["t"] - t0, 3), "end": round(r["end"] - t0, 3),
                     "deps": sorted(set(deps[r["k"]])), "in_trace": r["in_trace"], "input_len": r["input_len"],
                     "output_len": r["output_len"], "cuts": r["cuts"], "h": r["h"], "model": r["model"],
                     "shared_len": r["shared_len"]})
    return {"ti": ti, "id": trace_id, "reqs": rows, "chains": {c: {"parent": parent.get(c), "kind": kind[c],
                                                                    "n": len(by_chain[c])} for c in by_chain}}


def r_trees(traces: list[dict], kept: list[dict]) -> list[dict]:
    """Replay trees of every kept trace (traces: workload.r_load, kept: workload.r_select)."""
    return [r_tree(traces[tr["ti"]]["reqs"], tr["reqs"], tr["id"], tr["ti"]) for tr in kept]


def r_split(trees: list[dict], seed: int, warm_frac: float = 0.15) -> tuple[list[int], list[int]]:
    """Seeded split of tree indices into a warm-up set and a measurement set (disjoint traces)."""
    idx = list(range(len(trees)))
    random.Random(seed + 23).shuffle(idx)
    nw = max(1, round(warm_frac * len(idx)))
    return sorted(idx[:nw]), sorted(idx[nw:])


# ---------------------------------------------------------------------------------------------- prompts
def marker(run_id: str, recycle_pass: int, traj_index: int, trace_id: str) -> str:
    return hashlib.sha256(f"{run_id}:{recycle_pass}:{traj_index}:{trace_id}".encode()).hexdigest()[:12]


def play_prompt(pool: list[int], seed: int, tree: dict, r: dict, mark: str) -> list[int]:
    """Prompt ids of request r of a tree in one play: a pool block per hash id at an offset keyed by
    (seed, trace, marker, hash), cut to the trace length, minus the shortened-history spans."""
    n = len(pool) - R_BLOCK
    key = f"{seed}:{tree['id']}|{mark}:"
    ids: list[int] = []
    for h in r["h"]:
        d = hashlib.blake2b(f"{key}{h}".encode(), digest_size=8).digest()
        o = int.from_bytes(d, "big") % n
        ids.extend(pool[o : o + R_BLOCK])
    ids = ids[: r["in_trace"]]
    for a, b in reversed(r["cuts"]):
        del ids[a:b]
    return ids


def ideal_shared(r: dict, seen: set) -> int:
    """Prompt tokens of r (shortened prompt) whose blocks an earlier request of the same play sent."""
    h, m = r["h"], 0
    while m < len(h) and h[m] in seen:
        m += 1
    return _r_post(r["cuts"], min(m * R_BLOCK, r["in_trace"]))


# -------------------------------------------------------------------------------------------- scheduler
class Play:
    """One tree replayed on one lane (from t* with primers, or from the start)."""

    def __init__(self, tree: dict, lane: int, recycle_pass: int, mark: str, t_star: float | None):
        self.tree, self.lane, self.recycle_pass, self.mark, self.t_star = tree, lane, recycle_pass, mark, t_star
        self.reqs = {r["k"]: r for r in tree["reqs"]}
        self.children: dict[int, list[int]] = {}
        for r in tree["reqs"]:
            for d in r["deps"]:
                self.children.setdefault(d, []).append(r["k"])
        self.done_at: dict[int, float] = {}   # k -> replay time the request finished (virtual for skipped)
        self.due: dict[int, float] = {}       # k -> replay time it may be sent (timer)
        self.inflight: set[int] = set()
        self.left: dict[int, int] = {}        # k -> deps not yet done
        self.seen: set = set()                # blocks this play has sent (ideal hit)
        self.primers: list[int] = []
        self.sent = 0
        self.started = False

    def drained(self) -> bool:
        return self.started and not self.due and not self.inflight and not self.left

    def plan(self) -> list[int]:
        """Requests before t* are not sent; the primers are each continuing chain's last one of them."""
        reqs = self.tree["reqs"]
        self.skip = {r["k"] for r in reqs if self.t_star is not None and r["t"] < self.t_star}
        last: dict[str, int] = {}
        cont: set[str] = set()
        for r in reqs:
            if r["k"] in self.skip:
                last[r["chain"]] = r["k"]
            else:
                cont.add(r["chain"])
        self.primers = sorted(k for c, k in last.items() if c in cont)
        return self.primers

    def start(self, now: float) -> None:
        """Start the replay clock: recorded time x maps to now + x - ref (ref = t*, or the first
        request). Skipped requests finished at their recorded end (primers: not before now)."""
        reqs = self.tree["reqs"]
        if not hasattr(self, "skip"):
            self.plan()
        ref = self.t_star if self.t_star is not None else min(r["t"] for r in reqs)
        self.origin = now - ref
        for k in self.skip:
            self.done_at[k] = self.origin + self.reqs[k]["end"]
        for k in self.primers:
            self.done_at[k] = max(self.done_at[k], now)
        for r in reqs:
            if r["k"] in self.skip:
                continue
            n = sum(d not in self.skip for d in r["deps"])
            if n:
                self.left[r["k"]] = n
            else:
                self._arm(r["k"])
        self.started = True

    def note_sent(self, k: int) -> int:
        """Ideal prefix hit of request k given what this play sent before (primers included); then
        record k's full blocks."""
        r = self.reqs[k]
        s = ideal_shared(r, self.seen)
        self.seen.update(r["h"][: r["in_trace"] // R_BLOCK])
        return s

    def _arm(self, k: int) -> None:
        r = self.reqs[k]
        if r["deps"]:
            self.due[k] = max(self.done_at[d] + max(0.0, r["t"] - self.reqs[d]["end"]) for d in r["deps"])
        else:
            self.due[k] = self.origin + r["t"]
        self.left.pop(k, None)

    def finish(self, k: int, now: float) -> None:
        self.inflight.discard(k)
        self.done_at[k] = now
        for c in self.children.get(k, []):
            if c in self.left:
                self.left[c] -= 1
                if self.left[c] == 0:
                    self._arm(c)

    def shift(self, dt: float) -> None:
        for k in self.due:
            self.due[k] -= dt
        self.origin -= dt


class Replay:
    """Pure scheduler shared by the live client and HitSim. Times are seconds on any monotonic clock.

        rp = Replay(trees, order, lanes, run_id, seed)
        rp.begin(now)            -> primer sends [(play, k)] (send them, unmeasured; then call go(now))
        rp.go(now)               -> start the recorded clocks (barrier passed)
        rp.poll(now)             -> (sends due now [(play, k)], next wake time or None)
        rp.done(play, k, now)    -> a request finished (ok or not)
    """

    def __init__(self, trees: list[dict], order: list[int], lanes: int, run_id: str, seed: int = 42,
                 idle_global: float = 10.0, idle_tree: float = 300.0, prime: bool = True):
        self.trees, self.order, self.n, self.run_id, self.seed = trees, list(order), lanes, run_id, seed
        self.idle_global, self.idle_tree, self.prime = idle_global, idle_tree, prime
        rng = random.Random(seed)
        self.order_q = self.order[:]
        rng.shuffle(self.order_q)
        self.cursor = 0
        self.passes: dict[int, int] = {}
        self.plays: list[Play | None] = [None] * lanes
        self.history: list[Play] = []
        self.closed = False  # deadline passed: no new sends, no new trees

    def _next_tree(self) -> int:
        ti = self.order_q[self.cursor % len(self.order_q)]
        self.cursor += 1
        return ti

    def _new_play(self, lane: int, now: float, at_t_star: bool) -> Play:
        ti = self._next_tree()
        tree = self.trees[ti]
        rp = self.passes.get(ti, 0)
        self.passes[ti] = rp + 1
        t_star = None
        if at_t_star:
            rng = random.Random(f"{self.seed}:{tree['id']}:{lane}")
            lo = min(r["t"] for r in tree["reqs"])
            hi = max(r["end"] for r in tree["reqs"])
            t_star = lo + rng.uniform(*R_TSTAR) * (hi - lo)
        p = Play(tree, lane, rp, marker(self.run_id, rp, ti, tree["id"]), t_star)
        self.history.append(p)
        if at_t_star:
            p.plan()
        else:
            p.start(now)
        return p

    def begin(self, now: float) -> list[tuple[Play, int]]:
        """Pick every lane's first tree and t*; returns the primer sends (unmeasured)."""
        for i in range(self.n):
            self.plays[i] = self._new_play(i, now, self.prime)
        return [(p, k) for p in self.plays for k in p.primers]

    def go(self, now: float) -> None:
        """Barrier passed: start every lane's recorded clock at now, then remove the common lead so
        the earliest pending request is due immediately."""
        for p in self.plays:
            if not p.started:
                p.start(now)
        self._shift_all(min((t for p in self.plays for t in p.due.values()), default=now) - now)

    def _shift_all(self, dt: float) -> None:
        if dt > 0:
            for p in self.plays:
                if p is not None:
                    p.shift(dt)

    def inflight(self) -> int:
        return sum(len(p.inflight) for p in self.plays if p is not None)

    def poll(self, now: float) -> tuple[list[tuple[Play, int]], float | None]:
        if self.closed:
            return [], None
        for i, p in enumerate(self.plays):  # recycle drained trees
            if p.drained():
                self.plays[i] = self._new_play(i, now, False)
        for p in self.plays:  # per-tree idle cap
            if not p.inflight and p.due:
                lead = min(p.due.values()) - now
                if lead > self.idle_tree:
                    p.shift(lead - self.idle_tree)
        if self.inflight() == 0:  # global idle cap
            lead = min((t for p in self.plays for t in p.due.values()), default=now) - now
            if lead > self.idle_global:
                self._shift_all(lead - self.idle_global)
        sends = []
        for p in self.plays:
            for k in sorted(k for k, t in p.due.items() if t <= now + 1e-9):
                del p.due[k]
                p.inflight.add(k)
                p.sent += 1
                sends.append((p, k))
        nxt = min((t for p in self.plays for t in p.due.values()), default=None)
        return sends, nxt

    def done(self, p: Play, k: int, now: float) -> None:
        p.finish(k, now)

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------------------------- HitSim
def _q(xs: list, p: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def r_row_stats(rows: list[dict]) -> dict:
    """rows: {"input_len", "output_len", "ideal"} of measured requests -> the workload-shape numbers."""
    if not rows:
        return {"requests": 0}
    ins = [r["input_len"] for r in rows]
    outs = [r["output_len"] for r in rows]
    tot = sum(ins)
    return {"requests": len(rows), "ideal_tokw": round(sum(r["ideal"] for r in rows) / tot, 4),
            "ideal_request_mean": round(sum(r["ideal"] / r["input_len"] for r in rows) / len(rows), 4),
            "zero_share": round(sum(r["ideal"] == 0 for r in rows) / len(rows), 4),
            "new_mean": round(sum(r["input_len"] - r["ideal"] for r in rows) / len(rows)),
            "input_p10": _q(ins, 0.1), "input_p50": _q(ins, 0.5), "input_p90": _q(ins, 0.9),
            "input_p99": _q(ins, 0.99), "output_p50": _q(outs, 0.5), "output_p90": _q(outs, 0.9),
            "output_p99": _q(outs, 0.99)}


def hitsim(trees: list[dict], warm_ids: list[int], meas_ids: list[int], lanes: int, run_id: str = "sim",
           warm_s: float = 300.0, dur_s: float = 1200.0, prefill_tok_s: float = 10_000.0,
           tpot=lambda n: 0.006 + 0.0018 * n, dt: float = 0.02, **kw) -> dict:
    """Offline replay against a toy server: FCFS prefill of the new (non-ideal-hit) tokens at
    prefill_tok_s, then decode at tpot(number decoding) s/token. Same scheduler as the live client,
    warm-up phase on warm_ids (own markers), primers, measured phase on meas_ids. Returns the
    measured requests' shape (ideal hit per play: marker isolation), in-flight distribution, etc."""

    def phase(ids: list[int], rid: str, dur: float, measured: bool) -> dict:
        rp = Replay(trees, ids, lanes, rid, **kw)
        now = 0.0
        queue: list[list] = []   # [play, k, new tokens left, output tokens left, t_send, ideal]
        dec: list[list] = []
        rows, prim = [], []
        for p, k in rp.begin(now):  # primers: prefill only, all at once
            s = p.note_sent(k)
            r = p.reqs[k]
            prim.append({"input_len": r["input_len"], "ideal": s})
            now += (r["input_len"] - s) / prefill_tok_s
        rp.go(now)
        t0, end = now, now + dur
        busy = {}
        while True:
            if now < end:
                sends, _ = rp.poll(now)
                for p, k in sends:
                    s = p.note_sent(k)
                    r = p.reqs[k]
                    queue.append([p, k, r["input_len"] - s, r["output_len"], now, s])
            elif not queue and not dec:
                break
            else:
                rp.close()
            n = len(queue) + len(dec)
            busy[n] = busy.get(n, 0) + dt
            budget = prefill_tok_s * dt  # FCFS prefill
            while queue and budget > 0:
                take = min(budget, queue[0][2])
                queue[0][2] -= take
                budget -= take
                if queue[0][2] <= 0:
                    it = queue.pop(0)
                    it.append(now)  # first token
                    dec.append(it)
            if dec:
                step = dt / tpot(len(dec))
                for it in dec:
                    it[3] -= step
                for it in [x for x in dec if x[3] <= 0]:
                    dec.remove(it)
                    p, k = it[0], it[1]
                    rp.done(p, k, now + dt)
                    r = p.reqs[k]
                    rows.append({"input_len": r["input_len"], "output_len": r["output_len"], "ideal": it[5],
                                 "t_send": it[4] - t0, "ttft": it[6] - it[4], "e2e": now + dt - it[4],
                                 "tree": p.tree["ti"], "lane": p.lane, "pass": p.recycle_pass})
            now += dt
        tot = sum(busy.values())
        return {"stats": r_row_stats(rows), "primers": len(prim), "primer_tokens": sum(x["input_len"] for x in prim),
                "plays": len(rp.history), "trees_started": len({p.tree["ti"] for p in rp.history}),
                "inflight_mean": round(sum(n * t for n, t in busy.items()) / tot, 2),
                "inflight_dist": {n: round(t / tot, 4) for n, t in sorted(busy.items())},
                "ttft_p50": _q([r["ttft"] for r in rows], 0.5), "ttft_p90": _q([r["ttft"] for r in rows], 0.9),
                "duration": round(now - t0, 1), "rows": rows}

    warm = phase(warm_ids, f"{run_id}:warmup", warm_s, False) if warm_s > 0 else None
    meas = phase(meas_ids, run_id, dur_s, True)
    if warm:
        warm.pop("rows")
    return {"lanes": lanes, "warmup": warm, "measure": meas}


# ------------------------------------------------------------------------------------------ tree file
def r_tree_file(traces_path: str, seed: int, lmin: int = 0, warm_frac: float = 0.15) -> dict:
    """Everything the end-to-end replay needs besides the token pool (which wR_cc256k_s{seed}.json
    already holds): the kept requests of every kept trace as trees, and the warm-up / measurement split."""
    import workload

    traces = workload.r_load(traces_path)
    kept, p = workload.r_select(traces, seed, lmin)
    trees = r_trees(traces, kept)
    warm, meas = r_split(trees, seed, warm_frac)
    kinds: dict[str, int] = {}
    for t in trees:
        for c in t["chains"].values():
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    return {"source": workload.R_SOURCE, "seed": seed, "lmin": lmin, "lmax": workload.R_LMAX,
            "band_keep_prob": [round(x, 4) for x in p], "trees": trees, "warm": warm, "measure": meas,
            "chain_kinds": kinds,
            "kept_stats": workload.r_stats([(r, r["shared_len"]) for tr in kept for r in tr["reqs"]])}


# ----------------------------------------------------------------------------------------- live client
async def _send(session, url: str, ids: list[int], max_new: int) -> dict:
    """One streaming /generate request; ignore_eos so it emits exactly max_new tokens. Lengths and
    the cache hit come from the server's meta_info."""
    import json
    import time

    payload = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "ignore_eos": True,
                                                     "temperature": 0.0}, "stream": True}
    t0 = time.perf_counter()
    ttft, last_n, meta = None, 0, {}
    try:
        async with session.post(f"{url}/generate", json=payload) as resp:
            if resp.status != 200:
                return {"ok": False, "status": resp.status, "error": (await resp.text())[:300],
                        "e2e": time.perf_counter() - t0}
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                meta = d.get("meta_info", meta)
                n = meta.get("completion_tokens", 0)
                if n > last_n:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    last_n = n
    except Exception as e:  # connection reset, timeout, server crash
        return {"ok": False, "status": None, "error": repr(e)[:300], "e2e": time.perf_counter() - t0}
    e2e = time.perf_counter() - t0
    return {"ok": True, "ttft": ttft, "e2e": e2e, "output_tokens": last_n, "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "spec_verify_ct": meta.get("spec_verify_ct"),
            "tpot": (e2e - ttft) / max(1, last_n - 1) if ttft else None}


def _over_context(res: dict) -> bool:
    e = (res.get("error") or "").lower()
    return res.get("status") == 400 and ("context" in e or "length" in e or "too long" in e)


class Aborted(RuntimeError):
    pass


async def run_phase(session, url: str, pool: list[int], seed: int, trees: list[dict], ids: list[int], lanes: int,
                    run_id: str, dur_s: float, measured: bool, max_fail: float = 0.10, log=print, **kw) -> dict:
    """One phase (warm-up or measurement) against a live server: primers (unmeasured, max_new 1, all
    at once; any failure aborts), barrier, then the scheduler until dur_s; after the deadline nothing
    new is sent and in-flight requests drain (and count). Request rows carry times relative to the
    barrier."""
    import asyncio
    import time

    clock = time.perf_counter
    T0 = clock()
    rp = Replay(trees, ids, lanes, run_id, **kw)

    async def one(p: Play, k: int, max_new: int) -> tuple[Play, int, dict, float, int]:
        r = p.reqs[k]
        prompt = play_prompt(pool, seed, p.tree, r, p.mark)
        ideal = p.note_sent(k)
        t_send = clock() - T0
        res = await _send(session, url, prompt, max_new)
        return p, k, res, t_send, ideal

    primers = rp.begin(clock() - T0)
    pres = await asyncio.gather(*(one(p, k, 1) for p, k in primers))
    bad = [x[2] for x in pres if not x[2]["ok"]]
    if bad:
        raise Aborted(f"{len(bad)}/{len(pres)} primer requests failed: {bad[0].get('error')}")
    t_go = clock() - T0
    rp.go(t_go)
    deadline = t_go + dur_s
    pending: set = set()
    rows: list[dict] = []
    fails = over = 0
    last_log = t_go
    while True:
        now = clock() - T0
        if now >= deadline and not rp.closed:
            rp.close()
        sends, nxt = rp.poll(now)
        for p, k in sends:
            pending.add(asyncio.ensure_future(one(p, k, p.reqs[k]["output_len"])))
        if rp.closed and not pending:
            break
        wake = [x for x in (nxt, None if rp.closed else deadline) if x is not None]
        timeout = max(0.0, min(wake) - now) if wake else None
        if not pending:
            await asyncio.sleep(timeout if timeout is not None else 0.05)
            continue
        done, _ = await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        for fut in done:
            pending.discard(fut)
            p, k, res, t_send, ideal = fut.result()
            t_end = clock() - T0
            rp.done(p, k, t_end)
            r = p.reqs[k]
            row = {"tree": p.tree["ti"], "k": k, "chain": r["chain"], "lane": p.lane, "pass": p.recycle_pass,
                   "t_send": round(t_send - t_go, 4), "t_end": round(t_end - t_go, 4), "input_len": r["input_len"],
                   "output_len": r["output_len"], "shared_len": ideal, "late": t_send >= deadline, **res}
            rows.append(row)
            if not res["ok"]:
                fails += 1
                over += _over_context(res)
        n = len(rows)
        if n >= max(lanes, 10) and fails > max_fail * n:
            for fut in pending:
                fut.cancel()
            raise Aborted(f"{fails}/{n} requests failed (> {max_fail:.0%}); last error: "
                          f"{next(r for r in reversed(rows) if not r['ok']).get('error')}")
        if now - last_log >= 60:
            last_log = now
            log(f"[{run_id}] t={now - t_go:6.0f}s done={n} in_flight={len(pending)} fails={fails} "
                f"plays={len(rp.history)}")
    return {"rows": rows, "primers": [{"tree": p.tree["ti"], "k": k, "t_send": round(ts, 3), "shared_len": idl, **res}
                                      for p, k, res, ts, idl in pres],
            "primer_s": round(t_go, 2), "dur_s": dur_s, "fails": fails, "over_context": over,
            "plays": [{"tree": p.tree["ti"], "lane": p.lane, "pass": p.recycle_pass, "t_star": p.t_star,
                       "mark": p.mark, "sent": p.sent, "primers": len(p.primers)} for p in rp.history]}


def _pcts(xs: list, name: str) -> dict:
    xs = [x for x in xs if x is not None]
    return {f"{name}_p{int(p * 100)}": _q(xs, p) for p in (0.5, 0.9, 0.99)} | (
        {f"{name}_mean": sum(xs) / len(xs)} if xs else {})


def e2e_summary(ph: dict) -> dict:
    """Metrics of a measured phase: latency percentiles (TTFT, ITL = per-request (e2e - ttft)/(out - 1),
    E2E), throughput over [barrier, last completion], measured vs ideal hit, new tokens per request,
    time-weighted in-flight distribution and a 1-second time series."""
    rows = ph["rows"]
    ok = [r for r in rows if r["ok"]]
    end = max((r["t_end"] for r in rows), default=ph["dur_s"])
    dur = max(end, 1e-9)
    prompt = sum(r["prompt_tokens"] or 0 for r in ok)
    cached = sum(r["cached_tokens"] or 0 for r in ok)
    out = sum(r["output_tokens"] for r in ok)
    s = {"requests": len(rows), "ok": len(ok), "failed": len(rows) - len(ok),
         "fail_rate": (len(rows) - len(ok)) / len(rows) if rows else None,
         "over_context_rate": ph["over_context"] / len(rows) if rows else None, "late_requests": 0,
         "duration_s": dur, "req_per_s": len(ok) / dur, "output_tok_per_s": out / dur,
         "input_tok_per_s": prompt / dur, "total_tok_per_s": (prompt + out) / dur,
         "uncached_input_tok_per_s": (prompt - cached) / dur,
         "cache_hit_rate": cached / prompt if prompt else None,
         "ideal_cache_hit_rate": sum(r["shared_len"] for r in ok) / sum(r["input_len"] for r in ok) if ok else None,
         "new_tokens_per_request": (prompt - cached) / len(ok) if ok else None,
         "ideal_new_tokens_per_request": sum(r["input_len"] - r["shared_len"] for r in ok) / len(ok) if ok else None,
         "prompt_len_mismatch": sum(r["prompt_tokens"] != r["input_len"] for r in ok),
         "output_len_mismatch": sum(r["output_tokens"] != r["output_len"] for r in ok),
         "plays": len(ph["plays"]), "primers": len(ph["primers"]), "primer_s": ph["primer_s"]}
    s.update(_pcts([r["ttft"] for r in ok], "ttft"))
    s.update(_pcts([r["tpot"] for r in ok], "itl"))
    s.update(_pcts([r["e2e"] for r in ok], "e2e"))
    sv = [r["spec_verify_ct"] for r in ok if r.get("spec_verify_ct")]
    if sv:
        s["spec_accept_len"] = out / sum(sv)
    s["tpot_p50"] = s.get("itl_p50")  # same name as the static-workload summaries
    s["shape"] = r_row_stats([{"input_len": r["input_len"], "output_len": r["output_len"], "ideal": r["shared_len"]}
                              for r in ok])
    ev = sorted([(r["t_send"], 1) for r in rows] + [(r["t_end"], -1) for r in rows])
    hist: dict[int, float] = {}
    cur, last = 0, 0.0
    for t, d in ev:
        t = max(t, 0.0)
        hist[cur] = hist.get(cur, 0.0) + (t - last)
        cur, last = cur + d, t
    tot = sum(hist.values()) or 1.0
    s["inflight_mean"] = sum(n * t for n, t in hist.items()) / tot
    s["inflight_dist"] = {n: round(t / tot, 4) for n, t in sorted(hist.items()) if t > 0}
    nsec = int(end) + 1
    ts = {"inflight": [0] * nsec, "done": [0] * nsec, "out_tok": [0.0] * nsec, "new_prompt_tok": [0.0] * nsec}
    for r in rows:
        for sec in range(max(0, int(r["t_send"])), min(nsec, int(r["t_end"]) + 1)):
            ts["inflight"][sec] += 1
        ts["done"][min(nsec - 1, int(r["t_end"]))] += 1
        if r["ok"] and r["ttft"] is not None:
            t1 = r["t_send"] + r["ttft"]
            ts["new_prompt_tok"][min(nsec - 1, max(0, int(t1)))] += (r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0)
            span = max(r["t_end"] - t1, 1e-6)
            a, b = max(0, int(t1)), min(nsec - 1, int(r["t_end"]))
            for sec in range(a, b + 1):
                lo, hi = max(t1, sec), min(r["t_end"], sec + 1)
                if hi > lo:
                    ts["out_tok"][sec] += r["output_tokens"] * (hi - lo) / span
    s["late_requests"] = sum(r["late"] for r in rows)
    s["timeseries_1s"] = {k: [round(x, 1) for x in v] for k, v in ts.items()}
    return s


async def run_e2e(url: str, w: dict, tf: dict, lanes: int, warm_s: float = 300.0, dur_s: float = 1200.0,
                  run_id: str | None = None, log=print, **kw) -> dict:
    """A full concurrency level on a fresh server: warm-up phase on the warm-up trees (own markers,
    unmeasured), then the measured phase on the measurement trees. w: the R workload (token pool and
    its seed), tf: the tree file (r_tree_file)."""
    import secrets

    import aiohttp

    run_id = run_id or secrets.token_hex(6)
    pool, seed, trees = w["pool"], w["spec"]["seed"], tf["trees"]
    out = {"concurrency": lanes, "run_id": run_id, "warm_s": warm_s, "dur_s": dur_s, "kw": kw}
    timeout = aiohttp.ClientTimeout(total=3600)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        if warm_s > 0:
            wp = await run_phase(s, url, pool, seed, trees, tf["warm"], lanes, f"{run_id}:warmup", warm_s, False,
                                 log=log, **kw)
            out["warmup"] = {k: v for k, v in e2e_summary(wp).items() if k != "timeseries_1s"}
        mp = await run_phase(s, url, pool, seed, trees, tf["measure"], lanes, run_id, dur_s, True, log=log, **kw)
    out["summary"] = e2e_summary(mp)
    out["requests"] = mp["rows"]
    out["primers"] = mp["primers"]
    out["plays"] = mp["plays"]
    return out
