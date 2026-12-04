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


if __name__ == "__main__":
    reqs = make_requests(2000, 4, 0)
    import json

    fake = {"requests": [asdict(r) for r in reqs]}
    print(json.dumps(summarize(fake), indent=1))
