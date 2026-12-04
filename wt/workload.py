"""The PDF workload, made deterministic.

Spec (from the work-trial PDF):
  input tokens  p50 25k, p90 38k, p99 40k
  output tokens p50 250, p90 500, p99 600
  on average 80% of each request's input tokens are shared with other requests

Construction:
  * Lengths are drawn from a piecewise-linear inverse CDF through the given quantiles
    (plus chosen end points: input 10k..41k, output 50..640).
  * There are `num_families` long shared documents (real Wikipedia text, tokenized with the
    model's tokenizer). A request of length L in family f is
        doc_f[: round(0.8 * L)] + unique_suffix[: L - round(0.8 * L)]
    so exactly 80% of every request is a prefix shared with other requests of its family,
    and the suffix is unique real text (never shared).
  * The best achievable prefix-cache hit rate is therefore ~80% of input tokens once each
    family is warm (a little less: a request can only hit as far as the longest earlier
    prefix of its family).

Everything is seeded, and the built workload is stored as JSON on the results volume so
every configuration is measured on byte-identical requests.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import asdict, dataclass

INPUT_Q = [(0.0, 10_000), (0.5, 25_000), (0.9, 38_000), (0.99, 40_000), (1.0, 41_000)]
OUTPUT_Q = [(0.0, 50), (0.5, 250), (0.9, 500), (0.99, 600), (1.0, 640)]
SHARED_FRACTION = 0.8


def sample_quantiles(q: list[tuple[float, int]], u: float) -> int:
    ps = [p for p, _ in q]
    i = max(1, bisect.bisect_left(ps, u))
    (p0, v0), (p1, v1) = q[i - 1], q[i]
    return int(round(v0 + (v1 - v0) * (u - p0) / (p1 - p0)))


@dataclass
class Request:
    rid: int
    family: int
    input_len: int
    shared_len: int
    output_len: int
    suffix_offset: int  # where this request's unique suffix starts in the suffix pool


def make_requests(n: int, num_families: int, seed: int) -> list[Request]:
    rng = random.Random(seed)
    reqs, off = [], 0
    for i in range(n):
        L = sample_quantiles(INPUT_Q, rng.random())
        O = sample_quantiles(OUTPUT_Q, rng.random())
        S = round(SHARED_FRACTION * L)
        reqs.append(Request(i, rng.randrange(num_families), L, S, O, off))
        off += L - S
    return reqs


def build(tokenizer_path: str, corpus_texts: list[str], n: int, num_families: int, seed: int) -> dict:
    """Tokenize real text into family documents and a unique-suffix pool."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    reqs = make_requests(n, num_families, seed)
    doc_len = max(r.shared_len for r in reqs)
    suffix_need = sum(r.input_len - r.shared_len for r in reqs)

    texts = [t for t in corpus_texts if len(t) > 200]
    random.Random(seed + 1).shuffle(texts)
    stream: list[int] = []
    need = doc_len * num_families + suffix_need + 10_000
    for t in texts:
        stream.extend(tok.encode(t, add_special_tokens=False))
        if len(stream) >= need:
            break
    assert len(stream) >= need, f"corpus too small: {len(stream)} < {need}"

    docs = [stream[i * doc_len : (i + 1) * doc_len] for i in range(num_families)]
    pool = stream[num_families * doc_len : num_families * doc_len + suffix_need]
    return {
        "spec": {"input_q": INPUT_Q, "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION,
                 "n": n, "num_families": num_families, "seed": seed},
        "docs": docs,
        "suffix_pool": pool,
        "requests": [asdict(r) for r in reqs],
    }


def prompt_ids(w: dict, r: dict) -> list[int]:
    s = r["suffix_offset"]
    return w["docs"][r["family"]][: r["shared_len"]] + w["suffix_pool"][s : s + r["input_len"] - r["shared_len"]]


def summarize(w: dict) -> dict:
    import statistics as st

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))]

    ins = [r["input_len"] for r in w["requests"]]
    outs = [r["output_len"] for r in w["requests"]]
    return {
        "n": len(ins),
        "input": {"p50": q(ins, 0.5), "p90": q(ins, 0.9), "p99": q(ins, 0.99), "mean": st.mean(ins)},
        "output": {"p50": q(outs, 0.5), "p90": q(outs, 0.9), "p99": q(outs, 0.99), "mean": st.mean(outs)},
        "shared_fraction": sum(r["shared_len"] for r in w["requests"]) / sum(ins),
    }


# =====================================================================================
# Workload variants B and C + theoretical prefix-hit analysis (see notes/workload_realism.md).
# Everything above this line is variant A and is intentionally left unchanged.
#
#   A  random boundaries      prompt = doc_f[:0.8L] + unique           (existing, w256_f4_s0.json)
#   B  fixed prefixes          prompt = sys + doc_f (fixed per family) + unique
#   C  multi-turn agentic      turn n = turn n-1 prompt + turn n-1 output + tool result;
#                              compaction restarts from sys + summary; plus cold one-shot calls
# =====================================================================================

BLOCK = 64     # SGLang mamba checkpoint grid on this model: lcm(FLA chunk 64, page_size 1)
CHUNK = 8192   # chunked_prefill_size on H100 -> level-3 publishes a state per prefill chunk
TRACK = 256    # --mamba-track-interval default: decode-time state tracking

# ---- variant B ----------------------------------------------------------------------
B_SYS_LEN = 4096        # system prompt + tool schemas shared by every family
B_MIN_UNIQUE = 1024     # every request carries at least this many unique tokens


def _b_assign(lens: list[int], fam_len: list[int]) -> list[int]:
    """Family whose fixed prefix is closest to 0.8 L while leaving >= B_MIN_UNIQUE unique tokens."""
    out = []
    for L in lens:
        ok = [f for f, s in enumerate(fam_len) if s <= L - B_MIN_UNIQUE]
        out.append(min(ok, key=lambda f: abs(fam_len[f] - SHARED_FRACTION * L)))
    return out


def make_requests_b(n: int, num_families: int, seed: int) -> tuple[list[Request], list[int]]:
    """Variant B: every request of family f shares exactly the same prefix sys + doc_f.

    Family prefix lengths sit at scale * quantile midpoints of the input-length distribution;
    `scale` is chosen so that the token-weighted shared fraction is 0.80."""
    rng = random.Random(seed)
    lens = [sample_quantiles(INPUT_Q, rng.random()) for _ in range(n)]
    outs = [sample_quantiles(OUTPUT_Q, rng.random()) for _ in range(n)]
    mids = [sample_quantiles(INPUT_Q, (i + 0.5) / num_families) for i in range(num_families)]

    def build_fams(scale):
        fl = [max(B_SYS_LEN + BLOCK, int(scale * m)) for m in mids]
        fl[0] = min(fl[0], min(lens) - B_MIN_UNIQUE)  # the smallest prefix must fit every request
        fams = _b_assign(lens, fl)
        return fl, fams, sum(fl[f] for f in fams) / sum(lens)

    # not monotone in `scale` (assignments jump between families): scan and keep the closest
    best = min((i / 500 for i in range(250, 651)), key=lambda sc: abs(build_fams(sc)[2] - SHARED_FRACTION))
    fam_len, fams, _ = build_fams(best)
    reqs, off = [], 0
    for i, (L, O, f) in enumerate(zip(lens, outs, fams)):
        S = fam_len[f]
        reqs.append(Request(i, f, L, S, O, off))
        off += L - S
    return reqs, fam_len


def build_b(tokenizer_path: str, corpus_texts: list[str], n: int, num_families: int, seed: int, tok=None) -> dict:
    """Same JSON schema as variant A (docs / suffix_pool / requests), so `prompt_ids`,
    `bench_client.run_level`, `warmup` and `prefix_probe` work on it unchanged.
    docs[f] = sys + doc_f, and every request of family f has shared_len == len(docs[f])."""
    reqs, fam_len = make_requests_b(n, num_families, seed)
    need = sum(fam_len) - (num_families - 1) * B_SYS_LEN + sum(r.input_len - r.shared_len for r in reqs)
    stream = _token_stream(tokenizer_path, corpus_texts, seed + 101, need=need + 10_000, tok=tok)
    sys_ids = stream.take(B_SYS_LEN)
    docs = [sys_ids + stream.take(fl - B_SYS_LEN) for fl in fam_len]
    pool = stream.take(sum(r.input_len - r.shared_len for r in reqs))
    return {
        "spec": {"variant": "B", "input_q": INPUT_Q, "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION,
                 "n": n, "num_families": num_families, "seed": seed, "sys_len": B_SYS_LEN, "family_prefix_len": fam_len,
                 "arrival": "closed-loop, same as A (bench_client.run_level); requests in rid order, families interleaved"},
        "docs": docs,
        "suffix_pool": pool,
        "requests": [asdict(r) for r in reqs],
    }


# ---- variant C ----------------------------------------------------------------------
C_SYS_LEN = 6144                 # shared system prompt + tool schemas (start of every segment, every session)
C_TASK = (3072, 6144)            # unique task text / compaction summary at a segment start (uniform)
C_TOOL = (900, 1.0, 8192)        # tool result per turn: lognormal(median, sigma), capped
C_CAP = (38_500, 41_000)         # per-segment context limit; exceeding it triggers compaction (uniform)
C_ITEMS = 40                     # items (turns + cold calls) per session
C_LEVEL_TURNS = {1: 12, 4: 8, 8: 8, 16: 6}   # concurrency -> measured items per lane (one session per lane)
C_GLUE = {  # chat-template glue around new content (tokenized at build time; ~10-20 tokens each)
    "start_open": "<|im_start|>user\n", "start_close": "<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "tool_open": "<|im_end|>\n<|im_start|>user\n<tool_response>\n",
    "tool_close": "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
}


def make_sessions_c(num_sessions: int, seed: int, p_cold: float, glue_len: dict | None = None,
                    items_per_session: int = C_ITEMS) -> list[dict]:
    """Session skeletons (lengths only). Item kinds:
      start: sys + task (fresh context: session start or after compaction)
      turn : previous context-bearing item's prompt + its output + tool result
      cold : one-shot request with no shared prefix (utility call / other agent), length ~ INPUT_Q
    shared_len  = prefix shared with other requests if the previous output is resent token-exactly (D+)
    shared_len_prompt = same but the previous output counts as new (D-: skip-decode-insert / re-rendered)."""
    g = glue_len or {k: 0 for k in C_GLUE}
    rng = random.Random(seed)
    sessions, rid = [], 0
    for s in range(num_sessions):
        items, ctx, ctx_len, ctx_out, cap = [], -1, 0, 0, 0
        while True:  # a session ends at the first compaction after `items_per_session` items
            O = sample_quantiles(OUTPUT_Q, rng.random())
            full = len(items) >= items_per_session
            if rng.random() < p_cold and not full:
                L = sample_quantiles(INPUT_Q, rng.random())
                items.append({"kind": "cold", "new_len": L, "input_len": L, "output_len": O, "shared_len": 0,
                              "shared_len_prompt": 0, "ctx": -1})
                continue
            tool = max(16, min(C_TOOL[2], int(round(C_TOOL[0] * math.exp(C_TOOL[1] * rng.gauss(0, 1))))))
            nxt = ctx_len + ctx_out + g["tool_open"] + tool + g["tool_close"]
            if ctx < 0 or nxt > cap:  # fresh context: session start or compaction
                if full:
                    break
                task = rng.randint(*C_TASK)
                cap = rng.randint(*C_CAP)
                L = C_SYS_LEN + g["start_open"] + task + g["start_close"]
                it = {"kind": "start", "new_len": g["start_open"] + task + g["start_close"], "input_len": L,
                      "output_len": O, "shared_len": C_SYS_LEN, "shared_len_prompt": C_SYS_LEN, "ctx": -1}
            else:
                L = nxt
                it = {"kind": "turn", "new_len": g["tool_open"] + tool + g["tool_close"], "input_len": L,
                      "output_len": O, "shared_len": ctx_len + ctx_out, "shared_len_prompt": ctx_len, "ctx": ctx}
            items.append(it)
            ctx, ctx_len, ctx_out = len(items) - 1, L, O
        for i, it in enumerate(items):
            it.update(rid=rid, sid=s, idx=i)
            rid += 1
        sessions.append({"sid": s, "items": items})
    return sessions


def _c_shared(sessions, key="shared_len"):
    its = [it for s in sessions for it in s["items"]]
    return sum(it[key] for it in its) / sum(it["input_len"] for it in its)


def calibrate_c(num_sessions: int, seed: int, glue_len: dict | None = None) -> float:
    """Cold-request probability that makes the token-weighted shared fraction (D+) exactly 0.80."""
    lo, hi = 0.0, 0.6
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _c_shared(make_sessions_c(num_sessions, seed, mid, glue_len)) > SHARED_FRACTION else (lo, mid)
    # the session generator is not monotone at fine scale: pick the closest value near the bisection point
    cands = [round(lo + d / 1000, 4) for d in range(-20, 21) if lo + d / 1000 > 0]
    return min(cands, key=lambda p: abs(_c_shared(make_sessions_c(num_sessions, seed, p, glue_len)) - SHARED_FRACTION))


def _plan_items(sessions: list[dict], lanes: list[dict]) -> list[dict]:
    return [it for l in lanes for it in sessions[l["sid"]]["items"][l["start"] : l["start"] + l["n"]]]


def c_plan_stats(sessions: list[dict], lanes: list[dict]) -> dict:
    """Shared fraction (D+ / D-) and mean input of the items one concurrency level replays."""
    its = _plan_items(sessions, lanes)
    tot = sum(it["input_len"] for it in its)
    return {"requests": len(its), "ideal_dplus": round(sum(it["shared_len"] for it in its) / tot, 4),
            "ideal_dminus": round(sum(it["shared_len_prompt"] for it in its) / tot, 4),
            "input_mean": round(tot / len(its))}


def c_level_plan(sessions: list[dict], seed: int, level_turns: dict = C_LEVEL_TURNS, tries: int = 400) -> dict:
    """Disjoint sessions per concurrency level, one per lane; each lane replays a window of
    consecutive items starting at a seeded random position (like AgentX's trajectory start t*).
    A level only measures 12-96 requests, so a single random draw can land far from the workload's
    averages (one c=1 draw had a 0.96 shared fraction). Of `tries` seeded draws per level, keep the one
    whose shared fraction and mean input are closest to SHARED_FRACTION and the input p50 (25k)."""
    rng = random.Random(seed + 7)
    free = list(range(len(sessions)))
    plan = {}
    for c, m in sorted(level_turns.items()):
        best, best_score = None, None
        for _ in range(tries):
            sids = rng.sample(free, c)
            lanes = [{"sid": s, "start": rng.randint(1, len(sessions[s]["items"]) - m), "n": m} for s in sids]
            st = c_plan_stats(sessions, lanes)
            score = abs(st["ideal_dplus"] - SHARED_FRACTION) + 0.25 * abs(st["input_mean"] / 25_000 - 1)
            if best_score is None or score < best_score:
                best, best_score = lanes, score
        plan[str(c)] = best
        used = {l["sid"] for l in best}
        free = [s for s in free if s not in used]
    return plan


def build_c(tokenizer_path: str, corpus_texts: list[str], num_sessions: int, seed: int, tok=None) -> dict:
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_path)
    glue = {k: tok.encode(v, add_special_tokens=False) for k, v in C_GLUE.items()}
    glue_len = {k: len(v) for k, v in glue.items()}
    p_cold = calibrate_c(num_sessions, seed, glue_len)
    sessions = make_sessions_c(num_sessions, seed, p_cold, glue_len)
    colds = [it for s in sessions for it in s["items"] if it["kind"] == "cold"]
    step = 1031
    need = (C_SYS_LEN + step * len(colds) + max([it["input_len"] for it in colds] + [0])
            + sum(it["output_len"] + (it["new_len"] if it["kind"] != "cold" else 0) for s in sessions for it in s["items"]))
    stream = _token_stream(tokenizer_path, corpus_texts, seed + 202, need=need + 10_000, tok=tok)
    pool: list[int] = []
    sys_ids = stream.take(C_SYS_LEN)

    def put(ids):
        pool.extend(ids)
        return [len(pool) - len(ids), len(ids)]

    # cold prompts are windows into one shared text region with distinct start offsets:
    # no two of them (and no session prompt) share a first block, so they never prefix-hit.
    cold_region = put(stream.take(step * len(colds) + max([it["input_len"] for it in colds] + [0])))
    for j, it in enumerate(colds):
        it["new"] = [cold_region[0] + j * step, it["input_len"]]
    for s in sessions:
        for it in s["items"]:
            if it["kind"] == "start":
                task = it["new_len"] - glue_len["start_open"] - glue_len["start_close"]
                it["new"] = put(glue["start_open"] + stream.take(task) + glue["start_close"])
            elif it["kind"] == "turn":
                tool = it["new_len"] - glue_len["tool_open"] - glue_len["tool_close"]
                it["new"] = put(glue["tool_open"] + stream.take(tool) + glue["tool_close"])
            it["stub"] = put(stream.take(it["output_len"]))  # stand-in output (stub mode / offline analysis)
            del it["new_len"]
    w = {
        "spec": {"variant": "C", "input_q": INPUT_Q, "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION,
                 "num_sessions": num_sessions, "seed": seed, "sys_len": C_SYS_LEN, "task": C_TASK, "tool": C_TOOL,
                 "cap": C_CAP, "items_per_session": C_ITEMS, "p_cold": p_cold, "glue_len": glue_len,
                 "level_turns": C_LEVEL_TURNS,
                 "arrival": "closed loop over sessions: `concurrency` lanes, each replays one session window "
                            "turn by turn (next turn sent when the previous finishes, think time 0); a lane whose "
                            "window starts mid-segment first replays the preceding turn unmeasured (AgentX-style warmup)"},
        "sys": sys_ids,
        "pool": pool,
        "sessions": sessions,
        "plan": c_level_plan(sessions, seed),
    }
    w["requests"] = [{k: it[k] for k in ("rid", "sid", "idx", "kind", "input_len", "output_len", "shared_len",
                                         "shared_len_prompt")} | {"family": it["sid"]}
                     for s in sessions for it in s["items"]]
    return w


def c_prompt(w: dict, sid: int, idx: int, outputs: dict | None = None) -> list[int]:
    """Prompt token ids of item `idx` of session `sid`. `outputs` maps item idx -> generated ids
    (live mode); items without an entry use their stub output."""
    items = w["sessions"][sid]["items"]
    pool = w["pool"]
    chain, i = [], idx
    while True:
        it = items[i]
        chain.append(it)
        if it["kind"] != "turn":
            break
        i = it["ctx"]
    ids: list[int] = []
    for k, it in enumerate(reversed(chain)):
        o, n = it["new"]
        if it["kind"] == "start":
            ids = list(w["sys"]) + pool[o : o + n]
        elif it["kind"] == "cold":
            ids = pool[o : o + n]
        else:
            ids = ids + pool[o : o + n]
        if k < len(chain) - 1:  # this item is the context of the next one: append its output
            if outputs is not None and it["idx"] in outputs:
                ids = ids + list(outputs[it["idx"]])
            else:
                so, sn = it["stub"]
                ids = ids + pool[so : so + sn]
    return ids


def c_stub_output(w: dict, sid: int, idx: int) -> list[int]:
    so, sn = w["sessions"][sid]["items"][idx]["stub"]
    return w["pool"][so : so + sn]


# ---- shared helpers -----------------------------------------------------------------
class _Stream:
    def __init__(self, ids: list[int]):
        self.ids, self.pos = ids, 0

    def take(self, n: int) -> list[int]:
        assert self.pos + n <= len(self.ids), f"corpus too small: need {self.pos + n}, have {len(self.ids)}"
        out = self.ids[self.pos : self.pos + n]
        self.pos += n
        return out


def _token_stream(tokenizer_path, corpus_texts, seed, need, tok=None) -> _Stream:
    """Tokenize shuffled real text into one long id stream (deterministic for a seed)."""
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_path)
    texts = [t for t in corpus_texts if len(t) > 200]
    random.Random(seed + 1).shuffle(texts)
    ids: list[int] = []
    batch = 256
    for i in range(0, len(texts), batch):
        for enc in tok(texts[i : i + batch], add_special_tokens=False)["input_ids"]:
            ids.extend(enc)
        if len(ids) >= need:
            break
    return _Stream(ids)


# ---- theoretical prefix-hit analysis (infinite cache, requests served one at a time) ----
POLICIES = ("ideal", "grid", "l3", "l2")
MODES = ("dplus", "dminus", "dx")
#  dplus : decode tokens are inserted into the radix tree AND the next prompt resends them token-exactly
#  dminus: --radix-cache-skip-decode-insert (prompt-end state published at prefill end, decode not cached)
#  dx    : decode tokens inserted, but the next prompt does not contain them token-exactly
#          (AgentX/aiperf synthetic replay, chat re-rendering, stripped <think>)


def _block_hashes(ids, start_hash=0, start_block=0, base=None):
    """Chained hashes of whole 64-token blocks: out[k] = hash of ids[:64k]."""
    out = list(base) if base is not None else [start_hash]
    h = out[-1]
    for b in range(start_block, len(ids) // BLOCK):
        h = hash((h, tuple(ids[b * BLOCK : (b + 1) * BLOCK])))
        out.append(h)
    return out


class HitSim:
    """Where would a hybrid (GDN + attention) prefix cache hit, with infinite capacity?

    policies: ideal = any token boundary (pure-attention model);
              grid  = recurrent state only at absolute multiples of CHUNK (the "8192 grid" model);
              l3    = SGLang main --hybrid-cache-checkpoints-level 3 as implemented: a state per prefill chunk
                      (relative to the request's own hit), the prompt end (64-aligned), the branch point
                      (KV hit beyond the state hit; it replaces the checkpoint of the chunk containing it),
                      and every TRACK tokens during decode;
              l2    = level 2: branch points during prefill + one state at the request end
                      (end = last decode-tracked boundary, or the prompt end under skip-decode-insert).
    Hit length is what SGLang reports as cached_tokens (KV is truncated to the state hit)."""

    def __init__(self, chunk: int = CHUNK):
        self.cb = chunk // BLOCK
        self.kv = {m: {0} for m in MODES}
        self.nxt = {m: {} for m in MODES}            # block-prefix hash -> next partial blocks (for exact LCP)
        self.st = {(m, p): {0} for m in MODES for p in ("l3", "l2")}
        self.tot = {(m, p): 0 for m in MODES for p in POLICIES}
        self.tok = 0
        self.n = 0

    def _insert_kv(self, m, ids, bh):
        kv, nxt = self.kv[m], self.nxt[m]
        kv.update(bh)
        k = len(bh) - 1
        tail = tuple(ids[k * BLOCK : (k + 1) * BLOCK])
        if tail:
            lst = nxt.setdefault(bh[k], [])
            if tail not in lst:
                lst.append(tail)
                del lst[:-4]
        for b in range(1, k + 1):  # also remember full blocks for exact LCP at non-aligned divergence
            lst = nxt.setdefault(bh[b - 1], [])
            blk = tuple(ids[(b - 1) * BLOCK : b * BLOCK])
            if blk not in lst:
                lst.append(blk)
                del lst[:-4]

    def _lcp(self, m, ids, bh):
        kv = self.kv[m]
        lo, hi = 0, len(bh) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if bh[mid] in kv else (lo, mid - 1)
        extra = 0
        nb = ids[lo * BLOCK : (lo + 1) * BLOCK]
        for cand in self.nxt[m].get(bh[lo], []):
            e = 0
            while e < len(cand) and e < len(nb) and cand[e] == nb[e]:
                e += 1
            extra = max(extra, e)
        return lo, lo * BLOCK + extra

    def add(self, prompt: list[int], out: list[int], record: bool = True):
        P, O = len(prompt), len(out)
        pb = _block_hashes(prompt)
        full = prompt + out
        fb = _block_hashes(full, start_block=P // BLOCK, base=pb[: P // BLOCK + 1])
        pe = P // BLOCK
        for m in MODES:
            path_ids, path_bh = (full, fb) if m == "dplus" else (prompt, pb)
            kb, exact = self._lcp(m, prompt, pb)
            exact = min(exact, P)
            hits = {"ideal": exact, "grid": exact // (self.cb * BLOCK) * (self.cb * BLOCK)}
            br = kb  # SGLang branching_seqlen = KV hit rounded down to the 64 grid
            for p in ("l3", "l2"):
                S = self.st[(m, p)]
                j = kb
                while j > 0 and pb[j] not in S:
                    j -= 1
                hits[p] = j * BLOCK
                branch = br if br > j else None
                # prefill chunks [cs, ce) in blocks, starting at the state hit
                cks, cs = [], j
                while cs < pe:
                    ce = min(cs + self.cb, pe)
                    cks.append((cs, ce))
                    cs = ce
                last_track = j
                for cs, ce in cks:
                    tgt = branch if (branch is not None and cs < branch < ce) else ce
                    if p == "l3":
                        S.add(pb[tgt])
                    elif tgt == branch:
                        S.add(pb[tgt])
                    last_track = tgt
                if m == "dplus":
                    dec = [t // BLOCK for t in range((P // TRACK + 1) * TRACK, P + O + 1, TRACK)]
                    if p == "l3":
                        for d in dec:
                            S.add(fb[d])
                    elif dec:
                        S.add(fb[dec[-1]])
                    else:
                        S.add(pb[last_track])
                elif m == "dminus":
                    if p == "l2":
                        S.add(pb[last_track])  # skip-decode-insert intent: prompt-end snapshot published
                else:  # dx: an end state past the prompt lands in tokens the next prompt never repeats
                    if p == "l2" and not [t for t in range((P // TRACK + 1) * TRACK, P + O + 1, TRACK)]:
                        S.add(pb[last_track])
            if record:
                for p in POLICIES:
                    self.tot[(m, p)] += hits[p]
            self._insert_kv(m, path_ids, path_bh)
        if record:
            self.tok += P
            self.n += 1

    def result(self) -> dict:
        r = {f"{p}_{m}": round(self.tot[(m, p)] / max(1, self.tok), 4) for p in POLICIES for m in MODES}
        r["prompt_tokens"] = self.tok
        r["requests"] = self.n
        return r


def _stub(rid: int, n: int) -> list[int]:
    """Unique fake decode tokens (negative ids never occur in prompts)."""
    return [-(rid * 1000 + i + 1) for i in range(n)]


def theoretical_hits(w: dict, warm: bool = True, rids: list[int] | None = None, chunk: int = CHUNK) -> dict:
    """Token-weighted hittable fraction of prompt tokens, infinite cache, sequential service.
    warm=True first inserts what the harness warm-up prefills (A/B: each family's longest shared
    prefix; C: the system prompt). `rids` restricts the recorded requests (A/B: in this order)."""
    sim = HitSim(chunk)
    var = w.get("spec", {}).get("variant", "A")
    if var in ("A", "B"):
        if warm:
            longest = {}
            for r in w["requests"]:
                longest[r["family"]] = max(longest.get(r["family"], 0), r["shared_len"])
            for f, n in sorted(longest.items()):
                sim.add(w["docs"][f][:n], _stub(10**6 + f, 1), record=False)
        reqs = w["requests"] if rids is None else [w["requests"][i] for i in rids]
        for r in reqs:
            sim.add(prompt_ids(w, r), _stub(r["rid"], r["output_len"]))
    else:
        if warm:
            sim.add(list(w["sys"]), _stub(10**6, 1), record=False)
        keep = None if rids is None else set(rids)
        for s in w["sessions"]:
            for it in s["items"]:
                # the stub output is what the next prompt contains -> D+ semantics for the stub
                sim.add(c_prompt(w, s["sid"], it["idx"]), c_stub_output(w, s["sid"], it["idx"]),
                        record=keep is None or it["rid"] in keep)
    return sim.result()


def c_level_theory(w: dict, chunk: int = CHUNK) -> dict:
    """Variant C: theoretical hit fractions of the items each concurrency level measures (warm, infinite
    cache). Sessions are disjoint across levels and the harness warm-up rebuilds a window's context
    turn, so a measured item hits what it would hit in a full replay of its session."""
    lvl = {}
    for c, lanes in w["plan"].items():
        for it in _plan_items(w["sessions"], lanes):
            lvl[it["rid"]] = c
    sim = HitSim(chunk)
    sim.add(list(w["sys"]), _stub(10**6, 1), record=False)
    acc = {c: {k: 0 for k in sim.tot} for c in w["plan"]}
    tok = {c: 0 for c in w["plan"]}
    for s in w["sessions"]:
        for it in s["items"]:
            before = dict(sim.tot)
            sim.add(c_prompt(w, s["sid"], it["idx"]), c_stub_output(w, s["sid"], it["idx"]))
            c = lvl.get(it["rid"])
            if c is not None:
                for k in acc[c]:
                    acc[c][k] += sim.tot[k] - before[k]
                tok[c] += it["input_len"]
    return {c: {f"{p}_{m}": round(acc[c][(m, p)] / tok[c], 4) for p in POLICIES for m in MODES} for c in acc}


def summarize_variant(w: dict, theory: bool = True) -> dict:
    """summarize() plus variant-specific structure and theoretical hit fractions."""
    s = summarize(w)
    var = w.get("spec", {}).get("variant", "A")
    s["variant"] = var
    if var == "C":
        its = w["requests"]
        s["shared_fraction_prompt_only"] = sum(r["shared_len_prompt"] for r in its) / sum(r["input_len"] for r in its)
        kinds = {}
        for r in its:
            kinds.setdefault(r["kind"], [0, 0])
            kinds[r["kind"]][0] += 1
            kinds[r["kind"]][1] += r["input_len"]
        tot = sum(v[1] for v in kinds.values())
        s["kinds"] = {k: {"n": v[0], "token_share": round(v[1] / tot, 3)} for k, v in kinds.items()}
        segs = sum(1 for r in its if r["kind"] == "start")
        s["turns_per_segment"] = round((kinds.get("turn", [0])[0] + segs) / max(1, segs), 2)
        turns = [r for r in its if r["kind"] == "turn"]
        s["new_tokens_per_turn_mean"] = round(sum(r["input_len"] - r["shared_len"] for r in turns) / max(1, len(turns)), 1)
        s["plan_requests"] = {c: sum(l["n"] for l in lanes) for c, lanes in w["plan"].items()}
        s["plan_stats"] = {c: c_plan_stats(w["sessions"], lanes) for c, lanes in w["plan"].items()}
    if theory:
        s["theory_warm"] = theoretical_hits(w, warm=True)
        s["theory_cold"] = theoretical_hits(w, warm=False)
        if var == "C":
            s["plan_theory_warm"] = c_level_theory(w)
    return s


# =====================================================================================
# Variant D: cross-user shared prefixes + append-only multi-turn sessions.
#
# Reading of "80% shared" (the user's): on average 80% of each request's input tokens are shared
# with OTHER users' requests (system prompt, tool definitions, shared context); after that prefix
# each user's agent diverges. Reuse of a user's own earlier turns comes on top, so the ideal cache
# hit is well above 80%. Assumptions (exact meaning still open, see notes/workload_realism.md):
#   * "shared with other users" = the request starts with one of D_K cross-user prefixes
#     (global sys + per-agent body); xshared_len = that prefix length; token-weighted
#     sum(xshared_len) / sum(input_len) = 0.80 over every measured level and the whole file.
#   * A session is one user's stream of agent tasks. A task (segment) starts from sys + body_k
#     + a short unique task message, then grows append-only (output + tool result per turn). It
#     ends when the task is done (probability q_end per turn; the next task picks a new agent
#     prefix) or when the context would pass the ~40k cap (compaction: same agent, unique summary).
#   * Tension: the cross-user share of a task's input falls as it grows (S / (S + U)). With mean
#     input 25k, 80% cross-user leaves ~5k unique tokens per request on average, so a task can only
#     run ~3 requests (q_end ~0.3) at C's per-turn growth (~1.8k). Compaction at 40k as the only
#     segment end would instead force either share ~0.35 (PDF quantiles kept) or p50 ~34k (share kept).
# Same session JSON schema as C (bench_agentic works unchanged); start items carry their agent
# body inside "new" (prompt = sys + new), so every start of agent k shares sys + body_k.
# =====================================================================================

D_SYS_LEN = 2048                 # global system prompt shared by every agent prefix
D_K = 4                          # cross-user prefixes (agent types); Mooncake toolagent has 3 roots
D_MIN_PREFIX = D_SYS_LEN + 512
D_TASK = (512, 2560)             # unique user/task message at a task start (uniform)
D_SUMMARY = (2048, 4096)         # unique compaction summary (uniform)
D_ITEMS = 24                     # items per session (a session ends at the first fresh context after this)
D_DELTA_GRID = range(3000, 6501, 250)              # prefix_k = Q_input((k + 0.5) / K) - delta
D_QEND_GRID = [x / 100 for x in range(20, 41, 2)]  # task-done probability per turn


def d_prefix_lens(k: int, delta: int) -> list[int]:
    return [max(D_MIN_PREFIX, sample_quantiles(INPUT_Q, (i + 0.5) / k) - delta) for i in range(k)]


def make_sessions_d(num_sessions: int, seed: int, prefix_len: list[int], q_end: float,
                    glue_len: dict | None = None, items_per_session: int = D_ITEMS,
                    task: tuple = D_TASK, summary: tuple = D_SUMMARY, tool: tuple = C_TOOL) -> list[dict]:
    """Session skeletons (lengths only), C's item schema plus:
      fam         index of the cross-user prefix the item's task started from
      xshared_len tokens shared with other users' requests (= prefix_len[fam])
      reason      start items only: "task" (new task, new agent prefix) or "compaction" (same agent)."""
    g = glue_len or {k: 0 for k in C_GLUE}
    rng = random.Random(seed)
    sessions, rid = [], 0
    for s in range(num_sessions):
        items, ctx, ctx_len, ctx_out, cap, fam = [], -1, 0, 0, 0, 0
        while True:
            O = sample_quantiles(OUTPUT_Q, rng.random())
            full = len(items) >= items_per_session
            tool_len = max(16, min(tool[2], int(round(tool[0] * math.exp(tool[1] * rng.gauss(0, 1))))))
            nxt = ctx_len + ctx_out + g["tool_open"] + tool_len + g["tool_close"]
            done = ctx >= 0 and rng.random() < q_end
            if ctx < 0 or nxt > cap or done:
                if full:
                    break
                if ctx >= 0 and not done:
                    reason, text = "compaction", rng.randint(*summary)
                else:
                    reason, fam, text = "task", rng.randrange(len(prefix_len)), rng.randint(*task)
                cap = rng.randint(*C_CAP)
                P = prefix_len[fam]
                L = P + g["start_open"] + text + g["start_close"]
                it = {"kind": "start", "reason": reason, "fam": fam, "text_len": text, "input_len": L,
                      "output_len": O, "shared_len": P, "shared_len_prompt": P, "xshared_len": P, "ctx": -1}
            else:
                L = nxt
                it = {"kind": "turn", "fam": fam, "tool_len": tool_len, "input_len": L, "output_len": O,
                      "shared_len": ctx_len + ctx_out, "shared_len_prompt": ctx_len,
                      "xshared_len": prefix_len[fam], "ctx": ctx}
            items.append(it)
            ctx, ctx_len, ctx_out = len(items) - 1, L, O
        for i, it in enumerate(items):
            it.update(rid=rid, sid=s, idx=i)
            rid += 1
        sessions.append({"sid": s, "items": items})
    return sessions


def _q(xs: list, p: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def d_stats(items: list[dict]) -> dict:
    """Cross-user share (token-weighted and per-request mean), ideal shares and input quantiles."""
    tot = sum(it["input_len"] for it in items)
    ins = [it["input_len"] for it in items]
    return {"requests": len(items),
            "xshared": round(sum(it["xshared_len"] for it in items) / tot, 4),
            "xshared_request_mean": round(sum(it["xshared_len"] / it["input_len"] for it in items) / len(items), 4),
            "ideal_dplus": round(sum(it["shared_len"] for it in items) / tot, 4),
            "ideal_dminus": round(sum(it["shared_len_prompt"] for it in items) / tot, 4),
            "input_mean": round(tot / len(items)),
            "input_p50": _q(ins, 0.5), "input_p90": _q(ins, 0.9), "input_p99": _q(ins, 0.99)}


def _d_loss(st: dict) -> float:
    return (10 * abs(st["xshared"] - SHARED_FRACTION) + abs(st["input_p50"] / 25_000 - 1)
            + abs(st["input_p90"] / 38_000 - 1) + abs(st["input_p99"] / 40_000 - 1))


def calibrate_d(num_sessions: int, seed: int, glue_len: dict | None = None, k: int = D_K) -> tuple[int, float]:
    """(delta, q_end) on a fixed grid that best meets cross-user share 0.80 and the PDF input quantiles."""
    best = None
    for delta in D_DELTA_GRID:
        pl = d_prefix_lens(k, delta)
        for q_end in D_QEND_GRID:
            its = [it for s in make_sessions_d(num_sessions, seed, pl, q_end, glue_len) for it in s["items"]]
            l = _d_loss(d_stats(its))
            if best is None or l < best[0]:
                best = (l, delta, q_end)
    return best[1], best[2]


def d_level_plan(sessions: list[dict], seed: int, level_turns: dict = C_LEVEL_TURNS, tries: int = 400) -> dict:
    """Same plan schema and window rule as c_level_plan (disjoint sessions, one window per lane), but
    the kept draw is the one whose CROSS-USER share and mean input are closest to 0.80 / 25k."""
    rng = random.Random(seed + 7)
    free = list(range(len(sessions)))
    plan = {}
    for c, m in sorted(level_turns.items()):
        best, best_score = None, None
        for _ in range(tries):
            sids = rng.sample(free, c)
            lanes = [{"sid": s, "start": rng.randint(1, len(sessions[s]["items"]) - m), "n": m} for s in sids]
            st = d_stats(_plan_items(sessions, lanes))
            score = abs(st["xshared"] - SHARED_FRACTION) + 0.25 * abs(st["input_mean"] / 25_000 - 1)
            if best_score is None or score < best_score:
                best, best_score = lanes, score
        plan[str(c)] = best
        used = {l["sid"] for l in best}
        free = [s for s in free if s not in used]
    return plan


def build_d(tokenizer_path: str, corpus_texts: list[str], num_sessions: int, seed: int, tok=None,
            k: int = D_K) -> dict:
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_path)
    glue = {name: tok.encode(v, add_special_tokens=False) for name, v in C_GLUE.items()}
    glue_len = {name: len(v) for name, v in glue.items()}
    delta, q_end = calibrate_d(num_sessions, seed, glue_len, k)
    prefix_len = d_prefix_lens(k, delta)
    sessions = make_sessions_d(num_sessions, seed, prefix_len, q_end, glue_len)
    sys_ids, pool = _materialize_d(tokenizer_path, corpus_texts, seed, sessions, prefix_len, glue, tok)
    w = {
        "spec": {"variant": "D", "input_q": INPUT_Q, "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION,
                 "shared_definition": "cross-user: sum(xshared_len) / sum(input_len); xshared_len = the "
                                      "request's agent prefix (sys + body_k) that other users' requests also start with",
                 "num_sessions": num_sessions, "seed": seed, "sys_len": D_SYS_LEN, "num_prefixes": k,
                 "prefix_len": prefix_len, "delta": delta, "q_end": q_end, "task": D_TASK, "summary": D_SUMMARY,
                 "tool": C_TOOL, "cap": C_CAP, "items_per_session": D_ITEMS, "glue_len": glue_len,
                 "level_turns": C_LEVEL_TURNS,
                 "arrival": "closed loop over sessions, same as C: `concurrency` lanes, each replays one session "
                            "window request by request (next request sent when the previous finishes, think "
                            "time 0); a window starting mid-task first replays its context turn unmeasured"},
        "sys": sys_ids,
        "pool": pool,
        "sessions": sessions,
        "plan": d_level_plan(sessions, seed),
    }
    w["requests"] = [{key: it[key] for key in ("rid", "sid", "idx", "kind", "input_len", "output_len", "shared_len",
                                               "shared_len_prompt", "xshared_len", "fam")} | {"family": it["sid"]}
                     for s in sessions for it in s["items"]]
    return w


def _materialize_d(tokenizer_path, corpus_texts, seed, sessions, prefix_len, glue, tok):
    """Real token ids for D-shaped sessions (D and D2): one global sys, then per agent prefix a body;
    every start item copies its agent body into "new" (prompt = sys + new). Fills it["new"] / it["stub"]."""
    its = [it for s in sessions for it in s["items"]]
    need = (D_SYS_LEN + sum(p - D_SYS_LEN for p in prefix_len) + sum(it["output_len"] for it in its)
            + sum(it.get("text_len", 0) + it.get("tool_len", 0) for it in its))
    stream = _token_stream(tokenizer_path, corpus_texts, seed + 303, need=need + 10_000, tok=tok)
    sys_ids = stream.take(D_SYS_LEN)
    bodies = [stream.take(p - D_SYS_LEN) for p in prefix_len]  # agent k's tools / shared context
    pool: list[int] = []

    def put(ids):
        pool.extend(ids)
        return [len(pool) - len(ids), len(ids)]

    for it in its:
        if it["kind"] == "start":  # the body is copied into every start: prompt = sys + new
            it["new"] = put(bodies[it["fam"]] + glue["start_open"] + stream.take(it.pop("text_len")) + glue["start_close"])
        else:
            it["new"] = put(glue["tool_open"] + stream.take(it.pop("tool_len")) + glue["tool_close"])
        it["stub"] = put(stream.take(it["output_len"]))
    return sys_ids, pool


def d_working_set(w: dict) -> dict:
    """Per level: KV tokens the level keeps live with a perfect cache = distinct agent prefixes its
    windows use (sys counted once) + each lane's largest unique context (prompt + output - prefix)."""
    out = {}
    for c, lanes in w["plan"].items():
        fams, uniq = set(), 0
        for l in lanes:
            its = w["sessions"][l["sid"]]["items"][l["start"] : l["start"] + l["n"]]
            fams.update(it["fam"] for it in its)
            uniq += max(it["input_len"] + it["output_len"] - it["xshared_len"] for it in its)
        pre = D_SYS_LEN + sum(w["spec"]["prefix_len"][f] - D_SYS_LEN for f in fams)
        out[c] = {"prefixes": len(fams), "prefix_tokens": pre, "lane_unique_tokens": uniq, "total": pre + uniq}
    return out


def d_prefix_ids(w: dict, k: int) -> list[int]:
    """Variant D: token ids of cross-user prefix k (sys + agent body), as every task start of agent k
    begins. Used by the harness warm-up: these prefixes are hot in production (shared by many users)."""
    it = next(it for s in w["sessions"] for it in s["items"] if it["kind"] == "start" and it["fam"] == k)
    o = it["new"][0]
    return list(w["sys"]) + w["pool"][o : o + w["spec"]["prefix_len"][k] - len(w["sys"])]


def bench_sequence_theory(w: dict, levels=(1, 4, 8, 16), chunk: int = CHUNK) -> dict:
    """Variants C/D: hit fractions (infinite cache) of exactly what modal_bench + bench_agentic send:
    warm-up (sys; for D also every agent prefix), then per level (cache kept across levels) each
    lane's unmeasured context turn followed by its measured window. Lanes run one after another
    here (real lanes interleave), so a shared prefix is published by whichever lane reaches it first."""
    sim = HitSim(chunk)
    sim.add(list(w["sys"]), _stub(10**6, 1), record=False)
    if w["spec"].get("variant") in ("D", "D2"):
        for k in range(w["spec"]["num_prefixes"]):
            sim.add(d_prefix_ids(w, k), _stub(10**6 + 1 + k, 1), record=False)
    out = {}
    for c in levels:
        before, tok0 = dict(sim.tot), sim.tok
        for l in w["plan"][str(c)]:
            items = w["sessions"][l["sid"]]["items"]
            win = items[l["start"] : l["start"] + l["n"]]
            first = next((it for it in win if it["kind"] != "cold"), None)
            if first is not None and first["kind"] == "turn":
                cit = items[first["ctx"]]
                sim.add(c_prompt(w, l["sid"], cit["idx"]), c_stub_output(w, l["sid"], cit["idx"]), record=False)
            for it in win:
                sim.add(c_prompt(w, l["sid"], it["idx"]), c_stub_output(w, l["sid"], it["idx"]))
        tok = sim.tok - tok0
        out[str(c)] = {f"{p}_{m}": round((sim.tot[(m, p)] - before[(m, p)]) / tok, 4) for p in POLICIES for m in MODES}
    return out


def summarize_variant_d(w: dict, theory: bool = True) -> dict:
    """summarize_variant() plus D's cross-user share, structure, per-level stats/theory and working set."""
    s = summarize_variant(w, theory)
    its = [it for sess in w["sessions"] for it in sess["items"]]
    s["xshared"] = d_stats(its)
    xs = [it["xshared_len"] / it["input_len"] for it in its]
    s["xshared_request_quantiles"] = {p: round(_q(xs, p), 3) for p in (0.1, 0.5, 0.9)}
    tot = sum(it["input_len"] for it in its)
    kinds = {}
    for it in its:
        key = it["kind"] if it["kind"] == "turn" else f"start_{it['reason']}"
        kinds.setdefault(key, [0, 0])
        kinds[key][0] += 1
        kinds[key][1] += it["input_len"]
    s["kinds"] = {key: {"n": v[0], "token_share": round(v[1] / tot, 3)} for key, v in kinds.items()}
    starts = sum(1 for it in its if it["kind"] == "start")
    s["requests_per_task_segment"] = round(len(its) / starts, 2)
    turns = [it for it in its if it["kind"] == "turn"]
    s["new_tokens_per_turn_mean"] = round(sum(it["input_len"] - it["shared_len"] for it in turns) / max(1, len(turns)), 1)
    s["plan_stats"] = {c: d_stats(_plan_items(w["sessions"], lanes)) for c, lanes in w["plan"].items()}
    s["working_set"] = d_working_set(w)
    if theory:
        s["plan_theory_warm"] = c_level_theory(w)
        s["bench_sequence_theory"] = bench_sequence_theory(w)
    return s



# =====================================================================================
# Variant D2: D's structure, calibrated to the user's clarified reading of "80% shared" (2026-12-04).
#
#   "80%" is the average over all requests of real agentic traces of the fraction of each request's
#   input that is shared, and it counts BOTH kinds of reuse: the system prompt (+ tool definitions)
#   that every conversation starts with, which alone is ~60-70% of a request, and the conversation's
#   own earlier turns. So, per request, shared = cross-user prefix + own history (+ previous output,
#   resent token-exactly: D+), and the request-mean of shared / input is 0.80.
#
# Construction: make_sessions_d with ONE cross-user prefix (K=1: one system prompt for everyone),
# calibrated on a grid so that, per request on average,
#     cross-user share  xshared_len / input_len  = sys_share (0.65 by default; 0.60 / 0.70 for sensitivity)
#     total share       shared_len  / input_len  = 0.80   (D+, the PDF's number)
# and the input quantiles stay at the PDF's 25k / 38k / 40k. The calibration knobs are the prefix
# length, the task-done probability q_end, the per-turn tool-result size and the task-message size.
# The arithmetic forces large new content per request: 20% of a 25k input is ~5k unique tokens, so
# tool results are big (lognormal, median ~7k, cap 16k) and a task runs only ~3 requests before the
# ~40k cap compacts it (summary restart, same prefix). Token-weighted shares are reported alongside.
# =====================================================================================

D2_K = 1
D2_SYS_SHARE = 0.65
D2_TOOL_SIGMA, D2_TOOL_CAP = 1.0, 16384
D2_TASKS = [(1024, 4096), (2048, 8192), (4096, 12288)]   # unique task message at a task start (uniform)
D2_DELTA_GRID = range(4000, 16001, 500)                   # prefix = Q_input(0.5) - delta  (K=1)
D2_QEND_GRID = [x / 100 for x in range(6, 61, 4)]
D2_TOOL_MED_GRID = range(1000, 9001, 500)


def d2_stats(items: list[dict]) -> dict:
    """d_stats plus the request-mean shares the D2 calibration targets."""
    st = d_stats(items)
    n = len(items)
    st["shared_request_mean"] = round(sum(it["shared_len"] / it["input_len"] for it in items) / n, 4)
    st["shared_dminus_request_mean"] = round(sum(it["shared_len_prompt"] / it["input_len"] for it in items) / n, 4)
    return st


def _d2_loss(st: dict, sys_share: float) -> float:
    return (10 * abs(st["xshared_request_mean"] - sys_share) + 10 * abs(st["shared_request_mean"] - SHARED_FRACTION)
            + abs(st["input_p50"] / 25_000 - 1) + abs(st["input_p90"] / 38_000 - 1) + abs(st["input_p99"] / 40_000 - 1))


def _d2_sessions(num_sessions: int, seed: int, cal: dict, glue_len: dict | None = None) -> list[dict]:
    return make_sessions_d(num_sessions, seed, cal["prefix_len"], cal["q_end"], glue_len, D_ITEMS,
                           tuple(cal["task"]), D_SUMMARY, (cal["tool_median"], D2_TOOL_SIGMA, D2_TOOL_CAP))


def calibrate_d2(num_sessions: int, seed: int, glue_len: dict | None = None, sys_share: float = D2_SYS_SHARE,
                 k: int = D2_K) -> dict:
    """Grid point that best meets: request-mean cross-user share = sys_share, request-mean total share
    (D+) = 0.80, input p50/p90/p99 = 25k/38k/40k. Deterministic for (num_sessions, seed, glue_len)."""
    best = None
    for delta in D2_DELTA_GRID:
        pl = d_prefix_lens(k, delta)
        for q_end in D2_QEND_GRID:
            for med in D2_TOOL_MED_GRID:
                for task in D2_TASKS:
                    cal = {"delta": delta, "prefix_len": pl, "q_end": q_end, "tool_median": med, "task": list(task)}
                    its = [it for s in _d2_sessions(num_sessions, seed, cal, glue_len) for it in s["items"]]
                    l = _d2_loss(d2_stats(its), sys_share)
                    if best is None or l < best[0]:
                        best = (l, cal)
    return best[1] | {"loss": round(best[0], 4)}


def d2_level_plan(sessions: list[dict], seed: int, sys_share: float, level_turns: dict = C_LEVEL_TURNS,
                  tries: int = 400) -> dict:
    """c_level_plan's schema and window rule; the kept draw is the one whose request-mean total share,
    request-mean cross-user share and mean input are closest to 0.80 / sys_share / 25k."""
    rng = random.Random(seed + 7)
    free = list(range(len(sessions)))
    plan = {}
    for c, m in sorted(level_turns.items()):
        best, best_score = None, None
        for _ in range(tries):
            sids = rng.sample(free, c)
            lanes = [{"sid": s, "start": rng.randint(1, len(sessions[s]["items"]) - m), "n": m} for s in sids]
            st = d2_stats(_plan_items(sessions, lanes))
            score = (abs(st["shared_request_mean"] - SHARED_FRACTION) + abs(st["xshared_request_mean"] - sys_share)
                     + 0.25 * abs(st["input_mean"] / 25_000 - 1))
            if best_score is None or score < best_score:
                best, best_score = lanes, score
        plan[str(c)] = best
        used = {l["sid"] for l in best}
        free = [s for s in free if s not in used]
    return plan


def build_d2(tokenizer_path: str, corpus_texts: list[str], num_sessions: int, seed: int, tok=None,
             sys_share: float = D2_SYS_SHARE) -> dict:
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_path)
    glue = {name: tok.encode(v, add_special_tokens=False) for name, v in C_GLUE.items()}
    glue_len = {name: len(v) for name, v in glue.items()}
    cal = calibrate_d2(num_sessions, seed, glue_len, sys_share)
    sessions = _d2_sessions(num_sessions, seed, cal, glue_len)
    sys_ids, pool = _materialize_d(tokenizer_path, corpus_texts, seed, sessions, cal["prefix_len"], glue, tok)
    w = {
        "spec": {"variant": "D2", "input_q": INPUT_Q, "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION,
                 "shared_definition": "request mean of shared_len / input_len (D+: system prompt + the conversation's "
                                      "own earlier prompt and output); the system-prompt part alone (xshared_len) "
                                      "averages sys_share",
                 "sys_share": sys_share, "num_sessions": num_sessions, "seed": seed, "sys_len": D_SYS_LEN,
                 "num_prefixes": len(cal["prefix_len"]), "prefix_len": cal["prefix_len"], "calibration": cal,
                 "q_end": cal["q_end"], "task": cal["task"], "summary": D_SUMMARY,
                 "tool": [cal["tool_median"], D2_TOOL_SIGMA, D2_TOOL_CAP], "cap": C_CAP, "items_per_session": D_ITEMS,
                 "glue_len": glue_len, "level_turns": C_LEVEL_TURNS,
                 "arrival": "closed loop over sessions, same as C/D: `concurrency` lanes, each replays one session "
                            "window request by request (next request sent when the previous finishes, think "
                            "time 0); a window starting mid-task first replays its context turn unmeasured"},
        "sys": sys_ids,
        "pool": pool,
        "sessions": sessions,
        "plan": d2_level_plan(sessions, seed, sys_share),
    }
    w["requests"] = [{key: it[key] for key in ("rid", "sid", "idx", "kind", "input_len", "output_len", "shared_len",
                                               "shared_len_prompt", "xshared_len", "fam")} | {"family": it["sid"]}
                     for s in sessions for it in s["items"]]
    return w


def summarize_variant_d2(w: dict, theory: bool = True) -> dict:
    """summarize_variant_d() plus the request-mean shares D2 is calibrated to, for the file and per level."""
    s = summarize_variant_d(w, theory)
    its = [it for sess in w["sessions"] for it in sess["items"]]
    s["d2"] = d2_stats(its)
    s["d2_plan_stats"] = {c: d2_stats(_plan_items(w["sessions"], lanes)) for c, lanes in w["plan"].items()}
    s["calibration"] = w["spec"]["calibration"]
    return s



# ---- variant R: replay of real Claude Code traces (semianalysisai/cc-traces-weka-062126-256k) ----
# The trace gives, per model request, its input length, output length and the chained 64-token block
# hashes of its prompt (hash_ids; equal hash at position k <=> equal prompt prefix up to block k, scoped
# to one trace). A replayed prompt is the concatenation of one fixed 64-token block of real text per
# hash id, cut to the request's input length (AgentX/aiperf weka semantics), so the server sees exactly
# the trace's prefix structure: system prompt + tools, a conversation's own earlier turns, subagents
# that fork from a shared context. Nothing about sharing is synthesized.
#
# Selection (CPU, deterministic in the seed):
#   * every request with input <= R_LMAX (the served context budget) is a candidate; longer ones are
#     dropped, so a chain stops being replayed once its context outgrows the budget;
#   * candidates are thinned per input band so the kept requests have the PDF's p50/p90/p99
#     (25k / 38k / 40k): band [0,25k) keeps 50% of the mass, [25k,38k) 40%, [38k,40k) 9%, [40k,41k] 1%;
#     within a band the trace's own length shape is kept;
#   * shared_len of a kept request = leading blocks already present in an earlier kept request of the
#     same trace (prefix-closed chain hashes => this is exactly an infinite radix cache's hit), x64.
#     Token-weighted over the kept set this is ~0.80 with no tuning, which is how the PDF's
#     "average 80% shared input tokens" reads on this data (request mean is ~0.5: about half the
#     requests are short side calls or new subagents that share nothing).
#   * output lengths: rank-preserving map of the trace's output length onto OUTPUT_Q (the trace's own
#     outputs are p50 ~400 / p90 ~1.3k, longer than the PDF's 250 / 500 / 600; ranks are taken among
#     all requests with input <= R_LMAX). The replayed history is shortened to match: when request r
#     continues right after request p's prompt (its prompt = p's prompt + p's output + new content),
#     the tail of p's recorded output beyond the mapped length is cut out of r's prompt, and out of
#     every later prompt that contains the same content (cuts are keyed by the chain hash of the block
#     where the cut starts). Input lengths, the 41k cap, the band thinning and shared_len all use the
#     shortened prompts, i.e. what the server actually receives.
# Arrival: closed loop like C/D: `concurrency` lanes, each replays a window of consecutive kept
# requests of one trace in trace time order (main agent and its subagents interleaved, serialized),
# think time 0. Before timing, each window's providers (the earlier requests its first requests would
# have hit) are prefilled unmeasured (1 output token), so a window starts from the trace's real
# history instead of a cold cache.
R_BLOCK = 64
R_LMAX = 41_000
R_EDGES = [25_000, 38_000, 40_000]
R_BAND_FR = [0.50, 0.40, 0.09, 0.01]
R_LEVEL_N = C_LEVEL_TURNS          # measured requests per lane: {1: 12, 4: 8, 8: 8, 16: 6}
R_MAX_WARM = 4                     # providers prefilled per window (most-covering first)
R_POOL = 1_000_000                 # real-text token pool the per-hash blocks are cut from
R_SOURCE = "semianalysisai/cc-traces-weka-062126-256k"


def r_flatten(trace: dict) -> list[dict]:
    """A trace's model requests (main agent and subagent inner requests) sorted by start time; i is the
    index in that order, end the recorded finish (t + api_time), both in seconds."""
    flat = []
    for r in trace["requests"]:
        if r.get("type") == "subagent":
            for x in r["requests"]:
                flat.append({"ch": r["agent_id"], "t": x["t"], "in": x["in"], "out": x["out"], "h": x["hash_ids"],
                             "model": x.get("model", ""), "end": x["t"] + x.get("api_time", 0.0)})
        else:
            flat.append({"ch": "main", "t": r["t"], "in": r["in"], "out": r["out"], "h": r["hash_ids"],
                         "model": r.get("model", ""), "end": r["t"] + r.get("api_time", 0.0)})
    flat.sort(key=lambda z: z["t"])
    for i, z in enumerate(flat):
        z["i"] = i
    return flat


def r_load(path: str) -> list[dict]:
    import json

    out = []
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            assert d.get("block_size", R_BLOCK) == R_BLOCK and d.get("hash_id_scope", "local") == "local"
            out.append({"id": d["id"], "reqs": r_flatten(d)})
    return out


def _r_band(L: int) -> int:
    return bisect.bisect_right(R_EDGES, L)


def r_out_map(traces: list[dict], lmax: int = R_LMAX):
    """out -> OUTPUT_Q quantile at its mid-rank among the outputs of all requests with input <= lmax."""
    outs = sorted(r["out"] for tr in traces for r in tr["reqs"] if r["in"] <= lmax)
    n = len(outs)

    def f(o: int) -> int:
        lo, hi = bisect.bisect_left(outs, o), bisect.bisect_right(outs, o)
        return sample_quantiles(OUTPUT_Q, (lo + hi) / 2 / n)

    return f


def r_cuts(reqs: list[dict], fout) -> dict[int, tuple[int, int]]:
    """Shortened history of one trace: block hash -> (start, end) token span cut from every prompt that
    contains that block (in trace coordinates). For each request r whose prompt continues right after
    an earlier request p's prompt (r's leading seen blocks end exactly at p's last full block), the span
    [p.in + fout(p.out), p.in + min(p.out, r.in - p.in)) is p's recorded output beyond the mapped
    length; it is keyed by r's block at the span start, so later prompts with that block cut it too."""
    seen: set = set()
    ender: dict[int, dict] = {}  # last full block hash -> latest request whose full blocks end there
    cuts: dict[int, tuple[int, int]] = {}
    for r in reqs:
        h, L = r["h"], r["in"]
        n = 0
        while n < len(h) and h[n] in seen:
            n += 1
        p = ender.get(h[n - 1]) if n else None
        if p is not None and p["in"] // R_BLOCK == n and L > p["in"]:
            a = p["in"] + fout(p["out"])
            b = p["in"] + min(p["out"], L - p["in"])
            if b > a and a // R_BLOCK < len(h):
                cuts.setdefault(h[a // R_BLOCK], (a, b))
        full = L // R_BLOCK
        seen.update(h[:full])
        if full:
            ender[h[full - 1]] = r
    return cuts


def _r_req_cuts(h: list[int], L: int, cuts: dict) -> list[list[int]]:
    """The merged cut spans of a prompt with blocks h and length L, clipped to [0, L)."""
    spans = sorted((a, min(b, L)) for x in h if (ab := cuts.get(x)) for a, b in [ab] if a < L)
    out: list[list[int]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return out


def _r_post(cuts: list[list[int]], x: int) -> int:
    """Trace position x -> position in the shortened prompt (tokens before x that are not cut)."""
    return x - sum(max(0, min(b, x) - a) for a, b in cuts if a < x)


def r_select(traces: list[dict], seed: int, lmin: int = 0, lmax: int = R_LMAX) -> tuple[list[dict], list[float]]:
    """Kept requests per trace (see the section comment), each with k (index among the trace's kept
    requests), input_len (shortened prompt), in_trace (the trace's prompt length), cuts (spans removed,
    trace coordinates), output_len (mapped), shared_len (ideal prefix hit vs earlier kept requests, in
    the shortened prompt) and prov (k of the latest earlier kept request holding that prefix, None if
    shared_len is 0). Returns (kept traces, band keep prob)."""
    fout = r_out_map(traces, lmax)
    cand = []
    for ti, tr in enumerate(traces):
        cuts = r_cuts(tr["reqs"], fout)
        rows = []
        for r in tr["reqs"]:
            h = r["h"][: -(-r["in"] // R_BLOCK)]
            rc = _r_req_cuts(h, r["in"], cuts)
            L = _r_post(rc, r["in"])
            if lmin <= L <= lmax:
                rows.append((r, h, rc, L))
        cand.append(rows)
    cnt = [0] * len(R_BAND_FR)
    for rows in cand:
        for *_, L in rows:
            cnt[_r_band(L)] += 1
    n_tot = min(c / f for c, f in zip(cnt, R_BAND_FR) if c)
    p = [min(1.0, f * n_tot / c) if c else 1.0 for c, f in zip(cnt, R_BAND_FR)]
    rng = random.Random(seed + 11)
    kept = []
    for ti, (tr, rows) in enumerate(zip(traces, cand)):
        holder: dict[int, int] = {}  # block hash -> k of the latest kept request containing it
        reqs = []
        for r, h, rc, L in rows:
            if rng.random() >= p[_r_band(L)]:
                continue
            n = 0
            while n < len(h) and h[n] in holder:
                n += 1
            k = len(reqs)
            reqs.append({"k": k, "i": r["i"], "ch": r["ch"], "t": r["t"], "end": r["end"], "input_len": L, "in_trace": r["in"], "cuts": rc,
                         "trace_out": r["out"], "output_len": fout(r["out"]), "h": h, "model": r["model"],
                         "shared_len": _r_post(rc, min(n * R_BLOCK, r["in"])),
                         "prov": holder[h[n - 1]] if n else None})
            for x in h[: r["in"] // R_BLOCK]:  # full blocks only: a partial last block is not reusable
                holder[x] = k
        if reqs:
            kept.append({"ti": ti, "id": tr["id"], "reqs": reqs})
    return kept, p


def r_window(tr: dict, start: int, n: int, max_warm: int = R_MAX_WARM) -> dict:
    """Lane window: kept requests [start, start+n) of one trace, the unmeasured warm-up providers it
    starts from, and each request's ideal hit given exactly those (warm + earlier window requests)."""
    reqs = tr["reqs"]
    win = reqs[start : start + n]
    prov: dict[int, int] = {}  # provider k -> blocks it covers for the window
    for r in win:
        if r["prov"] is not None and r["prov"] < start:
            prov[r["prov"]] = max(prov.get(r["prov"], 0), r["shared_len"] // R_BLOCK)
    warm = sorted(sorted(prov, key=lambda k: -prov[k])[:max_warm])
    seen: set = set()
    for k in warm:
        seen.update(reqs[k]["h"][: reqs[k]["in_trace"] // R_BLOCK])
    shared = []
    for r in win:
        h, m = r["h"], 0
        while m < len(h) and h[m] in seen:
            m += 1
        shared.append(_r_post(r["cuts"], min(m * R_BLOCK, r["in_trace"])))
        seen.update(h[: r["in_trace"] // R_BLOCK])
    return {"tr": tr["ti"], "start": start, "n": n, "warm": warm, "shared": shared}


def r_stats(rows: list[tuple[dict, int]]) -> dict:
    """rows = (request, ideal shared_len): token-weighted and request-mean share, quantiles, new tokens."""
    ins = [r["input_len"] for r, _ in rows]
    outs = [r["output_len"] for r, _ in rows]
    tot = sum(ins)
    return {"requests": len(rows), "ideal_tokw": round(sum(s for _, s in rows) / tot, 4),
            "ideal_request_mean": round(sum(s / r["input_len"] for r, s in rows) / len(rows), 4),
            "zero_share": round(sum(s == 0 for _, s in rows) / len(rows), 4),
            "new_mean": round(sum(r["input_len"] - s for r, s in rows) / len(rows)),
            "input_mean": round(tot / len(rows)), "input_p10": _q(ins, 0.1), "input_p50": _q(ins, 0.5),
            "input_p90": _q(ins, 0.9), "input_p99": _q(ins, 0.99),
            "output_p50": _q(outs, 0.5), "output_p90": _q(outs, 0.9), "output_p99": _q(outs, 0.99),
            "subagent": round(sum(r["ch"] != "main" for r, _ in rows) / len(rows), 4)}


def _r_loss(st: dict) -> float:
    return (4 * abs(st["ideal_tokw"] - SHARED_FRACTION) + abs(st["input_p50"] / 25_000 - 1)
            + 0.5 * abs(st["input_p90"] / 38_000 - 1) + 0.5 * abs(st["output_p50"] / 250 - 1)
            + 0.25 * abs(st["output_p90"] / 500 - 1))


def r_level_plan(kept: list[dict], seed: int, level_n: dict = R_LEVEL_N, tries: int = 2000) -> dict:
    """Per concurrency level, one window per lane from distinct traces (and traces unused by other
    levels, so no level hits another's cache). Of `tries` seeded draws (every window for c=1) keep the
    one closest to the PDF (token-weighted ideal share 0.80, input p50 25k / p90 38k, output p50 250 / p90 500)."""
    rng = random.Random(seed + 7)
    by_ti = {tr["ti"]: tr for tr in kept}
    used: set = set()
    plan = {}
    for c, m in sorted(level_n.items(), key=lambda kv: -kv[0]):  # largest level first: it needs the most traces
        free = [tr["ti"] for tr in kept if len(tr["reqs"]) >= m + 1 and tr["ti"] not in used]
        best, best_l = None, None
        if c == 1:  # one lane: try every window
            draws = ([r_window(by_ti[ti], st, m)] for ti in free for st in range(1, len(by_ti[ti]["reqs"]) - m + 1))
        else:
            draws = ([r_window(by_ti[ti], rng.randint(1, len(by_ti[ti]["reqs"]) - m), m) for ti in rng.sample(free, c)]
                     for _ in range(tries))
        for lanes in draws:
            l = _r_loss(r_stats(_r_rows(by_ti, lanes)))
            if best_l is None or l < best_l:
                best, best_l = lanes, l
        plan[str(c)] = best
        used |= {ln["tr"] for ln in best}
    return dict(sorted(plan.items(), key=lambda kv: int(kv[0])))


def _r_rows(by_ti: dict, lanes: list[dict]) -> list[tuple[dict, int]]:
    return [(by_ti[ln["tr"]]["reqs"][ln["start"] + j], s) for ln in lanes for j, s in enumerate(ln["shared"])]


def r_trace_plan(traces_path: str, seed: int, lmin: int = 0) -> dict:
    """Everything variant R needs from the trace file, without a tokenizer: the selection summary,
    the level plan and only the requests the plan touches (windows + warm-ups). Small enough to keep
    in the repo; build_r() turns it into a workload."""
    traces = r_load(traces_path)
    kept, p = r_select(traces, seed, lmin)
    plan = r_level_plan(kept, seed)
    by_ti = {tr["ti"]: tr for tr in kept}
    need: dict[int, set] = {}
    for lanes in plan.values():
        for ln in lanes:
            need.setdefault(ln["tr"], set()).update(ln["warm"], range(ln["start"], ln["start"] + ln["n"]))
    reqs = {str(ti): {str(k): by_ti[ti]["reqs"][k] for k in sorted(ks)} for ti, ks in sorted(need.items())}
    all_rows = [(r, r["shared_len"]) for tr in kept for r in tr["reqs"]]
    return {"source": R_SOURCE, "seed": seed, "lmin": lmin, "lmax": R_LMAX, "band_edges": R_EDGES,
            "band_frac": R_BAND_FR, "band_keep_prob": [round(x, 4) for x in p],
            "traces": len(traces), "kept_traces": len(kept), "kept_stats": r_stats(all_rows),
            "trace_ids": {str(ti): by_ti[ti]["id"] for ti in need}, "plan": plan, "reqs": reqs}


def _r_off(seed: int, trace_id: str, h: int, n: int) -> int:
    import hashlib

    d = hashlib.blake2b(f"{seed}:{trace_id}:{h}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") % n


def build_r(tokenizer_path: str, corpus_texts: list[str], trace_plan: dict, tok=None, pool_tokens: int = R_POOL) -> dict:
    seed = trace_plan["seed"]
    pool = _token_stream(tokenizer_path, corpus_texts, seed, pool_tokens, tok).take(pool_tokens)
    w = {"spec": {"variant": "R", "source": trace_plan["source"], "seed": seed, "input_q": INPUT_Q,
                  "output_q": OUTPUT_Q, "shared_fraction": SHARED_FRACTION, "block": R_BLOCK,
                  "shared_definition": "token-weighted: sum(shared_len) / sum(input_len), shared_len = prompt "
                                       "prefix already sent by an earlier request of the same trace (own "
                                       "history, parent context, sibling subagents); hash scope = one trace",
                  "history": "shortened: a prior reply inside a prompt has its mapped output length",
                  "selection": {k: trace_plan[k] for k in ("lmin", "lmax", "band_edges", "band_frac",
                                                           "band_keep_prob", "traces", "kept_traces", "kept_stats")},
                  "level_n": R_LEVEL_N, "max_warm": R_MAX_WARM, "pool_tokens": pool_tokens,
                  "arrival": "closed loop: `concurrency` lanes, each replays one trace window request by "
                             "request in trace order (think time 0); its warm-up providers are prefilled "
                             "unmeasured before timing; prompts are trace blocks (stub replay: the server's "
                             "own outputs are never fed back)"},
         "pool": pool, "trace_ids": trace_plan["trace_ids"], "reqs": trace_plan["reqs"], "plan": trace_plan["plan"]}
    return w


def r_prompt(w: dict, ti, k) -> list[int]:
    """Prompt token ids of kept request k of trace ti: one 64-token pool block per hash id, cut to the
    trace's input length, minus the shortened-history spans (len == input_len)."""
    r = w["reqs"][str(ti)][str(k)]
    tid, pool, seed = w["trace_ids"][str(ti)], w["pool"], w["spec"]["seed"]
    n = len(pool) - R_BLOCK
    ids: list[int] = []
    for h in r["h"]:
        o = _r_off(seed, tid, h, n)
        ids.extend(pool[o : o + R_BLOCK])
    ids = ids[: r["in_trace"]]
    for a, b in reversed(r["cuts"]):  # spans are sorted and disjoint
        del ids[a:b]
    return ids


def r_level_stats(w: dict) -> dict:
    out = {}
    for c, lanes in w["plan"].items():
        rows = [(w["reqs"][str(ln["tr"])][str(ln["start"] + j)], s) for ln in lanes for j, s in enumerate(ln["shared"])]
        st = r_stats(rows)
        warm = [w["reqs"][str(ln["tr"])][str(k)]["input_len"] for ln in lanes for k in ln["warm"]]
        st.update(warm_requests=len(warm), warm_tokens=sum(warm))
        # working set: distinct prompt blocks the level touches (warm-ups + windows), in tokens
        blocks = set()
        for ln in lanes:
            for k in list(ln["warm"]) + list(range(ln["start"], ln["start"] + ln["n"])):
                r = w["reqs"][str(ln["tr"])][str(k)]
                blocks.update((ln["tr"], h) for h in r["h"])
        st["working_set_tokens"] = len(blocks) * R_BLOCK
        out[c] = st
    return out


def summarize_variant_r(w: dict) -> dict:
    return {"variant": "R", "source": w["spec"]["source"], "selection": w["spec"]["selection"],
            "levels": r_level_stats(w), "pool_tokens": len(w["pool"])}


if __name__ == "__main__":
    reqs = make_requests(2000, 4, 0)
    import json

    fake = {"requests": [asdict(r) for r in reqs]}
    print(json.dumps(summarize(fake), indent=1))
