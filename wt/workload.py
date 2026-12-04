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


if __name__ == "__main__":
    reqs = make_requests(2000, 4, 0)
    import json

    fake = {"requests": [asdict(r) for r in reqs]}
    print(json.dumps(summarize(fake), indent=1))
