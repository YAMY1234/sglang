# v6 = v5 eb339c39 + amendment REG-F2-EVENT-CHECK-A2 (written before run 3): E3 FAIL wins over NO READ; the run's args, E1's query offsets and launch-call time, and the spread's drift recorded; an E1 query 45 ms or more after the launch call began is void; one warm-up E2 trial (clean check yes, tested count no); a phase that raises reads NO READ with every later one; each Stage's control folder is removed. Nothing else changed.
"""F2-EVENT-CHECK (fence2/drafts/REG-F2-EVENT-CHECK-v1.md): the build's FreeHold, allocators and
F2Switch under real torch.cuda streams and events on one GPU. v1 f2_event_check.py 07d41cb2 timed
the process's first _sleep, whose lazy kernel load fell inside its events, so E1's forward ran
10.66 ms, not 50. v2 f9b83d95 (never run) fixed the calibration; v3 adds the check below.

Run inside the lane image, from this folder: python3 -I f2_event_check_v6.py --src <dir> --out <dir>
<dir> of --src holds python/sglang/srt/... of the build (the six files of upload-303e35f2ad); the
image's own sglang is never imported.

Streams: F = the forward stream, S = the schedule stream (the scheduler's current stream), D = the
load stream (stands in for Atrium's reads), C = the byte check. A forward is a calibrated
torch.cuda._sleep on F followed by a write of its marker into its pages and slots and a read of them.
A load follows Atrium's _DeviceIds rule: copy the ids to pinned memory on S and record an event; with
the fence also record an event on F; synchronize those events on the host, then write the load's
pattern into the pages and slots on D. D never waits on S or F: the host sync is its only order.
Every tensor a stream uses is made on that stream, so the caching allocator cannot reuse it early.
"""

import argparse
import ast
import importlib
import json
import logging
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
import types
from enum import Enum
from types import SimpleNamespace

import torch

PS = 64
W = 1024  # int32 per page row in the stand-in pool
SLOTS = 64  # rows in the stand-in state pool
DEV = torch.device("cuda", 0)


# ---------------------------------------------------------------- the build, with stub imports
def load_build(src):
    py = os.path.join(src, "python")
    srt = os.path.join(py, "sglang", "srt")
    tree = ast.parse(open(os.path.join(srt, "mem_cache", "hicache_storage.py")).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PoolName")
    members = {
        t.id: n.value.value
        for n in cls.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets
    }
    pool_name = Enum("PoolName", members, type=str)
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache", "sglang.srt.mem_cache.allocator",
                 "sglang.srt.managers"):
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(py, *name.split("."))]
        sys.modules[name] = m

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    stub("sglang.kernels.ops.memory.allocator", alloc_decode_kernel=None, alloc_extend_kernel=None)
    stub("sglang.srt.platforms",
         current_platform=SimpleNamespace(capabilities=SimpleNamespace(supports_triton=False)))
    stub("sglang.srt.utils", get_bool_env_var=lambda *a, **k: False, get_num_new_pages=None,
         is_hip=lambda: False, next_power_of_2=None)
    stub("sglang.srt.mem_cache.hicache_storage", PoolName=pool_name)
    stub("sglang.srt.runtime_context", get_parallel=lambda: SimpleNamespace(pp_rank=0))
    mods = {k: importlib.import_module(f"sglang.srt.{k}") for k in (
        "mem_cache.allocator.free_hold", "mem_cache.allocator.paged",
        "mem_cache.allocator.mamba", "managers.pp_f2_switch")}
    return pool_name, mods


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


# ---------------------------------------------------------------- GPU stand-ins
class GPU:
    def __init__(self, ms):
        self.F, self.S, self.D, self.C = (torch.cuda.Stream() for _ in range(4))
        self.pool = torch.zeros(4097, W, dtype=torch.int32, device=DEV)
        self.spool = torch.zeros(SLOTS + 1, W, dtype=torch.int32, device=DEV)
        self.base = torch.cuda.Event(enable_timing=True)
        self.base.record(self.S)
        torch.cuda.synchronize()
        self.cycles_per_ms = self.calibrate()
        self.ms = ms

    def calibrate(self):
        """Cycles per ms of torch.cuda._sleep, the median of 9 timed sleeps after 3 warm-up ones (A1).
        v1 timed the process's first _sleep, whose lazy kernel load fell inside its events
        (first run 09:35Z: a 50-ms forward ran 10.66 ms)."""
        n = 50_000_000
        with torch.cuda.stream(self.F):
            for _ in range(3):
                torch.cuda._sleep(n)
        torch.cuda.synchronize()
        self.rates = []
        for _ in range(9):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.F):
                a.record()
                torch.cuda._sleep(n)
                b.record()
            torch.cuda.synchronize()
            self.rates.append(n / a.elapsed_time(b))
        return statistics.median(self.rates)

    def t(self, ev):
        """GPU time of an event, ms after the base event."""
        return self.base.elapsed_time(ev)

    def forward(self, pages=(), marker=0, ms=None, slots=(), waits=()):
        """``pages`` / ``slots``: device id tensors made on S, as the scheduler hands them over.
        ``waits``: the byte checks of loads into these ids (a request runs after its load).
        Returns (done event, start event, end-of-sleep event, the read's result, expected,
        page index, slot index); the two indexes stay on the device until the end."""
        ms = self.ms if ms is None else ms
        st, mid, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        with torch.cuda.stream(self.F):
            self.F.wait_stream(self.S)  # the forward follows the schedule stream
            for e in waits:
                self.F.wait_event(e)
            idx = []
            for ts in (pages, slots):
                for t in ts:
                    t.record_stream(self.F)
                idx.append(torch.cat(list(ts)) if ts else None)
            st.record()
            torch.cuda._sleep(int(ms * self.cycles_per_ms))
            mid.record()
            out, n = None, 0
            for pool, ix in zip((self.pool, self.spool), idx):
                if ix is not None:
                    out = torch.zeros((), dtype=torch.int64, device=DEV) if out is None else out
                    pool[ix] = marker  # (W): the forward's late write
                    out += pool[ix].sum(dtype=torch.int64)  # (R): its read after it
                    n += ix.numel()
            done.record()
        return done, st, mid, out, marker * W * n, idx[0], idx[1]

    def load(self, page_ids, pattern, fence, slot_ids=None):
        """Atrium's rule on the current stream S: copy ids, event, (fence event), host waits, post on D."""
        hosts = []
        for t in (page_ids,) if slot_ids is None else (page_ids, slot_ids):
            h = torch.empty(t.shape, dtype=torch.int64, pin_memory=True)
            h.copy_(t, non_blocking=True)
            hosts.append(h)
        evs = [torch.cuda.Event()]
        evs[0].record()
        if fence:
            evs.append(torch.cuda.Event())
            evs[1].record(self.F)
        for e in evs:
            e.synchronize()
        ids = [h.tolist() for h in hosts] + [[]] * (2 - len(hosts))
        post, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.D):
            dst = [dev(x) if x else None for x in ids]
            post.record()
            for pool, d in zip((self.pool, self.spool), dst):
                if d is not None:
                    pool[d] = pattern
            done.record()
        return post, done, ids[0], ids[1]

    def check(self, pages, slots, pattern, done):
        """On C, after the load and every forward launched so far: rows of the load not holding
        its pattern (a GPU count, read at the end). Returns (count, event)."""
        pre, ev = torch.cuda.Event(), torch.cuda.Event()
        pre.record(self.F)
        with torch.cuda.stream(self.C):
            idx = [dev(x) if x else None for x in (pages, slots)]
            bad = torch.zeros((), dtype=torch.int64, device=DEV)
            self.C.wait_event(done)
            self.C.wait_event(pre)
            for pool, ix in zip((self.pool, self.spool), idx):
                if ix is not None:
                    bad += (pool[ix] != pattern).any(dim=1).sum()
            ev.record()
        return bad, ev


def dev(ids):
    """Host ids to the device on the current stream with no host sync (a plain H2D copy syncs)."""
    return torch.tensor(ids, dtype=torch.int64).pin_memory().to(DEV, non_blocking=True)


# ---------------------------------------------------------------- one stage: real allocators + switch
class Stage:
    def __init__(self, mods, pool_name, gpu, pages, slots, check=True):
        self.m, self.PoolName, self.g = mods, pool_name, gpu
        self.kv = mods["mem_cache.allocator.paged"].PagedTokenToKVPoolAllocator(
            pages * PS, PS, torch.int64, DEV, None, True)
        self.sl = mods["mem_cache.allocator.mamba"].MambaSlotAllocator(slots, DEV)
        self.core = SimpleNamespace(fence=gpu.F)
        self.wrapper = SimpleNamespace(cache_linker=SimpleNamespace(core=self.core), load_observer=None)
        self.sched = SimpleNamespace(
            tree_cache=SimpleNamespace(linker=self.wrapper), token_to_kv_pool_allocator=self.kv,
            req_to_token_pool=SimpleNamespace(mamba_allocator=self.sl), schedule_stream=gpu.S,
            forward_ct=0)
        self.ctl = os.path.join(tempfile.mkdtemp(prefix="f2ctl-"), "f2-ctl.txt")
        self.sw = mods["managers.pp_f2_switch"].F2Switch(self.ctl, self.sched, check=check)
        self.log = Lines()
        lg = logging.getLogger(mods["managers.pp_f2_switch"].__name__)
        lg.handlers[:] = [self.log]
        lg.setLevel(logging.INFO)
        lg.propagate = False
        self.forwards = []  # [fwd, start ev, done ev, page idx, out, expected, slot idx]

    def close(self):
        shutil.rmtree(os.path.dirname(self.ctl))

    def write(self, text):
        with open(self.ctl, "w") as f:
            f.write(text + "\n")
        self.sw._next_read = 0.0

    def launch(self, pages=(), marker=0, ms=None, slots=(), waits=()):
        fwd = self.sched.forward_ct + 1
        self.sw.begin_launch(fwd)
        self.sched.forward_ct += 1
        done, st, mid, out, expect, pidx, sidx = self.g.forward(pages, marker, ms, slots, waits)
        self.sw.end_launch(done, self.sched.forward_ct)
        self.forwards.append([fwd, st, done, pidx, out, expect, sidx])
        return fwd

    def to_b(self):
        self.launch()
        self.write("B check")
        self.launch()
        torch.cuda.synchronize()
        self.launch()
        assert self.sw.state == "B", self.sw.state

    def alloc_pages(self, n):
        toks = self.kv.alloc(n * PS)
        return None if toks is None else toks[::PS] // PS

    def free_pages(self, pages):
        self.kv.free_page_ids(pages)

    def load(self, n, pattern, slot=False):
        toks = self.kv.alloc(n * PS)
        assert toks is not None, "load alloc failed"
        tr = [SimpleNamespace(name=self.PoolName.KV, device_indices=toks)]
        st = None
        if slot:
            st = self.sl.alloc(1)
            assert st is not None, "load slot alloc failed"
            tr.append(SimpleNamespace(name=self.PoolName.MAMBA, device_indices=st))
        if self.wrapper.load_observer is not None:
            self.wrapper.load_observer(tr)
        admitted = self.sched.forward_ct
        pg = toks[::PS] // PS
        post, done, dest, sdest = self.g.load(pg, pattern, self.core.fence is not None, st)
        return SimpleNamespace(post=post, done=done, dest=dest, sdest=sdest, admitted=admitted,
                               free=self.core.fence is None, pattern=pattern, pg=pg, sl=st)

    def find(self, kind):
        return [l for l in self.log.lines if l.startswith(f"[k31-f2] {kind} ")]


def ids_of(f):
    """A forward's page and slot ids on the host (after a synchronize), cached in place."""
    for i in (3, 6):
        if not isinstance(f[i], set):
            f[i] = set() if f[i] is None else set(f[i].tolist())
    return f[3], f[6]


def raced(stage, ld):
    """Oracle on GPU timestamps: a forward launched before the load's admission touches a
    destination page or slot and ends after the load's first write was issued."""
    torch.cuda.synchronize()
    t_post = stage.g.t(ld.post)
    out = []
    for f in stage.forwards:
        if f[0] > ld.admitted:
            continue
        pg, sl = ids_of(f)
        if (pg & set(ld.dest) or sl & set(ld.sdest)) and stage.g.t(f[2]) > t_post:
            out.append(f[0])
    return out


def bytes_after(stage, ld):
    """The load's pages and slots after everything: how many rows do not hold its pattern."""
    torch.cuda.synchronize()
    n = 0
    for pool, ids in ((stage.g.pool, ld.dest), (stage.g.spool, ld.sdest)):
        if ids:
            rows = pool[torch.tensor(ids, dtype=torch.int64, device=DEV)]
            n += int((rows != ld.pattern).any(dim=1).sum())
    return n


# ---------------------------------------------------------------- the lines
def cal_check(gpu):
    """A second timed sleep of the calibrated forward length, before E1: off by more than 20 %
    ends the run as CALIBRATION NO READ, not as an E1 word (lead 09:41:38Z)."""
    st, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(gpu.F):
        st.record()
        torch.cuda._sleep(int(gpu.ms * gpu.cycles_per_ms))
        end.record()
    torch.cuda.synchronize()
    el = st.elapsed_time(end)
    return abs(el - gpu.ms) <= 0.2 * gpu.ms, {"elapsed_ms": round(el, 3), "calibrated_ms": gpu.ms}


def spread(gpu, n=99):
    """A1: n timed sleeps of the calibrated length, back to back on F; E1's bound is their min - 0.001 ms."""
    out = []
    for _ in range(n):
        st, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(gpu.F):
            st.record()
            torch.cuda._sleep(int(gpu.ms * gpu.cycles_per_ms))
            end.record()
        torch.cuda.synchronize()
        out.append(st.elapsed_time(end))
    return out


VOID_MS = 45.0  # A2: a query this long or longer after the launch call began is no test of the order


def e1(gpu, bound):
    tl = time.perf_counter()
    done, st, mid, _, _, _, _ = gpu.forward()
    t0 = time.perf_counter()
    seen, off = [], []
    for at in (1, 10, 40):
        time.sleep(max(0.0, at / 1e3 - (time.perf_counter() - t0)))
        off.append((time.perf_counter() - tl) * 1e3)
        seen.append(done.query())
    done.synchronize()
    el = st.elapsed_time(done)
    after = done.query()
    void = [x >= VOID_MS for x in off]
    order_fail = any(q and not v for q, v in zip(seen, void)) or not after
    order_void = any(q and v for q, v in zip(seen, void)) or bound < VOID_MS
    if order_fail or el < bound:
        word = "FAIL"
    else:
        word = "NO READ" if order_void else "PASS"
    return word, {"query_at_1_10_40ms": seen, "query_offset_from_launch_start_ms": off,
                  "launch_call_ms": (t0 - tl) * 1e3, "query_void": void, "void_ms": VOID_MS,
                  "after_sync": after, "order_half": None if order_void and not order_fail else not order_fail,
                  "elapsed_ms": el, "bound_ms": bound, "elapsed_half": el >= bound, "calibrated_ms": gpu.ms,
                  "E1_word": word}


def trial(mods, pool_name, gpu, hold, k):
    """A request's 4 pages and its slot: its forward runs; it yields at +1 ms; a new fence-free
    load gets the same pages and slot (each pool holds exactly them)."""
    s = Stage(mods, pool_name, gpu, pages=4, slots=1)
    s.to_b()
    if not hold:
        for h in (s.kv.hold, s.sl.hold):
            h.set(armed=False)
    pg, sl = s.alloc_pages(4), s.sl.alloc(1)
    s.launch([pg], marker=1000 + k, slots=[sl])
    time.sleep(1e-3)
    s.free_pages(pg)
    s.sl.free(sl)
    ld = s.load(4, pattern=7, slot=True)
    torch.cuda.synchronize()
    s.launch()
    torch.cuda.synchronize()
    s.launch()
    f = s.forwards[-3]
    s.close()
    return {
        "raced": bool(raced(s, ld)),
        "rows_not_load": bytes_after(s, ld),
        "read_ok": int(f[4]) == f[5],
        "same_ids": ids_of(f) == (set(ld.dest), set(ld.sdest)),
        "uaf": s.sw.uaf,
        "prot": s.sw.prot,
        "dprot": s.sw.dprot,
        "unsafe": len(s.find("UNSAFE")),
        "urgent_wait": s.kv.hold.urgent_wait + s.sl.hold.urgent_wait,
        "urgent_wait_page": s.kv.hold.urgent_wait,
        "urgent_wait_slot": s.sl.hold.urgent_wait,
    }


def e4(mods, pool_name, gpu, n_ops, seed):
    rnd = random.Random(seed)
    s = Stage(mods, pool_name, gpu, pages=256, slots=SLOTS)
    s.launch()
    cost = {"free": [], "load": [], "poll": []}
    sw = s.sw
    for name, key in (("_on_free", "free"), ("_on_load", "load"), ("poll", "poll")):
        f = getattr(sw, name)

        def timed(*a, _f=f, _k=key):
            t = time.perf_counter()
            r = _f(*a)
            cost[_k].append(time.perf_counter() - t)
            return r

        setattr(sw, name, timed)
    for h in (s.kv.hold, s.sl.hold):
        if h.watch is not None:
            h.watch = sw._on_free
    s.wrapper.load_observer = sw._on_load
    live, loads, checks, k, texts = [], [], [], 0, 0

    def drop(q):
        s.free_pages(q["pg"])
        if q["sl"] is not None:
            s.sl.free(q["sl"])

    for i in range(n_ops):
        if i % 150 == 10:
            texts += 1
            s.write(("B" if texts % 2 else "A") + f" e4-{texts}")
        for q in list(live):
            if q["done"] is not None and q["done"].query() and rnd.random() < 0.3:
                live = [x for x in live if x is not q]  # by identity: == on dicts compares tensors
                drop(q)
        if live and rnd.random() < 0.25:
            drop(live.pop(rnd.randrange(len(live))))  # a yield: its forward may still run
        for _ in range(rnd.randint(0, 2)):
            n = rnd.randint(1, 4)
            if s.kv.available_size() < n * PS:
                break
            slot = s.sl.available_size() >= 1 and rnd.random() < 0.5
            if rnd.random() < 0.6:
                k += 1
                ld = s.load(n, pattern=100000 + k, slot=slot)
                bad, ev = s.g.check(ld.dest, ld.sdest, ld.pattern, ld.done)
                loads.append(ld)
                checks.append(bad)
                live.append({"pg": ld.pg, "sl": ld.sl, "done": None, "wait": ev})
            else:
                live.append({"pg": s.alloc_pages(n), "sl": s.sl.alloc(1) if slot else None,
                             "done": None, "wait": None})
        waits = [q["wait"] for q in live if q["wait"] is not None]
        s.launch([q["pg"] for q in live], marker=1 + i, ms=rnd.choice((1.0, 3.0, 8.0)),
                 slots=[q["sl"] for q in live if q["sl"] is not None], waits=waits)
        done = s.forwards[-1][2]
        for q in live:
            q["done"], q["wait"] = done, None
        time.sleep(rnd.choice((0.0, 0.0005, 0.002)))
    torch.cuda.synchronize()
    s.launch()
    torch.cuda.synchronize()
    s.launch()
    torch.cuda.synchronize()
    races = sum(1 for ld in loads if ld.free and raced(s, ld))
    s.close()
    bad = [int(b) for b in checks]
    pct = lambda v, q: sorted(v)[int(q * (len(v) - 1))] * 1e6 if v else None
    return {
        "loads": len(loads),
        "fence_free_loads": sum(ld.free for ld in loads),
        "slot_loads": sum(ld.sl is not None for ld in loads),
        "races_fence_free": races,
        "rows_corrupted": sum(bad),
        "rows_corrupted_fence_free": sum(b for b, ld in zip(bad, loads) if ld.free),
        "uaf": sw.uaf, "prot": sw.prot, "dprot": sw.dprot, "exp": sw.exp, "hz": sw.hz,
        "acks": len(s.find("ACK")), "unsafe": len(s.find("UNSAFE")),
        "cost_us": {k2: {"n": len(v), "median": pct(v, 0.5), "p90": pct(v, 0.9)} for k2, v in cost.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", type=float, default=50.0)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--min-tested", type=int, default=20)
    ap.add_argument("--spread", type=int, default=99)
    ap.add_argument("--ops", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pool_name, mods = load_build(a.src)
    gpu = GPU(a.ms)
    res = {"args": vars(a), "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cycles_per_ms": round(gpu.cycles_per_ms), "calibration_rates": [round(r) for r in gpu.rates]}
    print(f"ARGS {json.dumps(vars(a))}", flush=True)
    try:
        # The scheduler thread's current stream is the schedule stream (scheduler.py:2204-2206).
        with torch.cuda.stream(gpu.S):
            run(a, pool_name, mods, gpu, res)
    except Exception as e:
        res["crash"] = {"phase": res["phase"], "error": f"{type(e).__name__}: {e}"}
        print(f"CRASH in {res['phase']}: {type(e).__name__}: {e}; {res['phase']} and every later line read NO READ",
              flush=True)
        dump(a, res)
        raise


def run(a, pool_name, mods, gpu, res):
    print(f"CAL cycles_per_ms {res['cycles_per_ms']} rates {res['calibration_rates']}", flush=True)
    res["phase"] = "CAL_CHECK"
    ok0, res["CAL_CHECK"] = cal_check(gpu)
    print(f"CAL_CHECK {'OK' if ok0 else 'OFF'} {res['CAL_CHECK']}", flush=True)
    if not ok0:
        print("CALIBRATION NO READ: the calibrated length is off by more than 20 %; no E line is read", flush=True)
        return dump(a, res)
    res["phase"] = "SPREAD"
    res["SPREAD"] = sp = spread(gpu, a.spread)
    bound = min(sp) - 0.001
    drift = statistics.median(sp[-10:]) - statistics.median(sp[:10])
    res["SPREAD_drift_ms"], res["SPREAD_argmin"] = drift, sp.index(min(sp))
    print(f"SPREAD n {len(sp)} min {min(sp):.6f} median {statistics.median(sp):.6f} max {max(sp):.6f} ms;"
          f" E1 bound {bound:.6f} ms; LABEL drift(last10-first10) {drift:.6f} ms argmin {sp.index(min(sp))}", flush=True)
    res["phase"] = "E1"
    w1, res["E1"] = e1(gpu, bound)
    ok1 = w1 == "PASS"
    print(f"E1 {w1} {res['E1']}", flush=True)
    res["phase"] = "E2"
    warm = [trial(mods, pool_name, gpu, True, -1 - j) for j in range(a.warmup)]
    t2 = [trial(mods, pool_name, gpu, True, k) for k in range(a.trials)]
    clean = [t["same_ids"] and not t["raced"] and t["rows_not_load"] == 0 and t["read_ok"]
             and t["uaf"] == 0 for t in warm + t2]
    tested = [t["urgent_wait_page"] >= 1 for t in t2]  # A2: the warm-up counts for clean, not for tested
    w2 = "FAIL" if not all(clean) else ("PASS" if sum(tested) >= a.min_tested else "NO READ")
    ok2 = w2 == "PASS"
    res["E2_warmup"] = warm
    res["E2"] = t2
    res["E2_word"] = w2
    print(f"E2 WARMUP {len(warm)} clean {sum(clean[:len(warm)])}/{len(warm)}"
          f" urgent_wait_page {[t['urgent_wait_page'] for t in warm]} (tested count: no)", flush=True)
    print(f"E2 {w2} tested {sum(tested)}/{a.trials} (min {a.min_tested}) clean {sum(clean)}/{len(clean)}"
          f" clean_tested {sum(c and x for c, x in zip(clean, tested))}/{sum(tested)}"
          f" untested_trials {[k for k, x in enumerate(tested) if not x]}"
          f" prot {sum(t['prot'] for t in t2)} dprot {sum(t['dprot'] for t in t2)}"
          f" urgent_wait {sum(t['urgent_wait'] for t in t2)}", flush=True)
    if not (ok1 and ok2):
        print("KILL: E1 or E2 not PASS", flush=True)
        return dump(a, res)
    res["phase"] = "E3"
    t3 = [trial(mods, pool_name, gpu, False, k) for k in range(a.trials)]
    hit = [t for t in t3 if t["rows_not_load"] >= 1]  # A1: raced = the late write landed
    oracle_only = sum(t["raced"] and t["rows_not_load"] == 0 for t in t3)
    same = all(t["same_ids"] for t in t3)
    # A2: FAIL wins; NO READ only without a FAIL (the planted reuse did not happen, or no race landed).
    miss = [t for t in hit if t["same_ids"] and not (t["unsafe"] >= 1 and t["uaf"] >= 1)]
    w3 = "FAIL" if miss else ("NO READ" if not same or not hit else "PASS")
    res["E3"] = t3
    res["E3_word"] = w3
    print(f"E3 {w3} raced {len(hit)}/{a.trials} flagged {sum(t['uaf'] >= 1 and t['unsafe'] >= 1 for t in hit)}/{len(hit)}"
          f" same_ids {sum(t['same_ids'] for t in t3)}/{a.trials} oracle_only {oracle_only}", flush=True)
    res["phase"] = "E4"
    r4 = e4(mods, pool_name, gpu, a.ops, 1)
    ok4 = (r4["uaf"] == 0 and r4["races_fence_free"] == 0 and r4["unsafe"] == 0
           and r4["rows_corrupted"] == 0)
    res["E4"] = r4
    res["E4_word"] = "PASS" if ok4 else "FAIL"
    print(f"E4 {'PASS' if ok4 else 'FAIL'} {json.dumps({k: v for k, v in r4.items() if k != 'cost_us'})}", flush=True)
    print(f"E5 LABEL host cost us {json.dumps(r4['cost_us'])}", flush=True)
    res["phase"] = "done"
    dump(a, res)


def dump(a, res):
    with open(os.path.join(a.out, "f2-event-check.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
