# K31HT word stats (wattn WATTNR17.13, 11-23 PST, Claude Code; K3.1 campaign, VR200 internal). Per-call path proof for words whose path runs
# inside CUDA graphs. Their 'engaged' lines print once, at warmup / capture, which proves construction, not that replays run the path
# (presubmit GUARD-PATH-PERCALL). Here a word owns a small int64 device counter that its own path increments once a forward, as one op in
# that forward's (captured) work on the stream the word already uses: bump(word, key) counts only when key is the word's ANCHOR, the first
# key it was called with (a layer id), so every forward counts once whatever its layer count. Counters are allocated outside stream capture
# (a bump under capture before the first eager call is skipped, never allocated).
# tick(), called once an iteration from the attention backend's out-of-graph metadata prep (and a no-op under stream capture), prints every
# K31HT_WORD_STATS_EVERY ticks (default 200; 0 = never) each counter's totals from a host copy one report old: no host sync (the stock DCP
# merge's log_line form). Line: '<WORD> stats rank=<r> pid=<p> tick=<n>: <field>=<total> ..'; rank = the torch.distributed rank (the TP rank
# in every campaign form), which path_proof reads inside an unprefixed match. Functions registered with register_fn (HIST-MERGE's log_line on
# roots that have no merge log hook) are called with the tick count on every tick.
import os

import torch

_raw = os.environ.get("K31HT_WORD_STATS_EVERY", "200").strip()
try:
    _EVERY = int(_raw)
except ValueError:
    raise ValueError(f"K31HT_WORD_STATS_EVERY must be an integer, got {_raw!r}")
_C = {}
_FNS = []
_N = [0]
_SAID = set()


def rank_pid() -> str:
    r = -1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            r = dist.get_rank()
    except Exception:
        pass
    return f"rank={r} pid={os.getpid()}"


def _once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        print(msg, flush=True)


class _Counter:
    def __init__(self, word: str, fields: tuple, device):
        self.word = word
        self.fields = tuple(fields)
        self.dev = torch.zeros(len(self.fields), dtype=torch.int64, device=device)
        self.host = torch.zeros(len(self.fields), dtype=torch.int64).pin_memory()
        self.ev = None
        self.anchor = None


def bump(word: str, key, field: int = 0, fields: tuple = ("forwards",)) -> None:
    """In the word's own path, on the current stream: +1 on counter[field], only when key is the word's anchor key (once a forward)."""
    c = _C.get(word)
    if c is None:
        if torch.cuda.is_current_stream_capturing():
            return
        c = _Counter(word, fields, torch.cuda.current_device())
        _C[word] = c
    if c.anchor is None:
        c.anchor = key
    if key != c.anchor:
        return
    c.dev[field].add_(1)


def register_fn(fn) -> None:
    if fn not in _FNS:
        _FNS.append(fn)


def counters() -> dict:
    return _C


def tick() -> None:
    """Once an iteration, outside stream capture: report every K31HT_WORD_STATS_EVERY ticks (no sync: reads a copy one report old)."""
    if _EVERY <= 0 or torch.cuda.is_current_stream_capturing():
        return
    _N[0] += 1
    n = _N[0]
    for fn in _FNS:
        try:
            fn(n)
        except Exception as e:  # a stats hook must never stop the server
            _once(f"K31HT word stats: hook {getattr(fn, '__qualname__', fn)} failed: {e!r}")
    if n % _EVERY:
        return
    for c in _C.values():
        if c.ev is not None and c.ev.query():
            vals = c.host.tolist()
            print(f"{c.word} stats {rank_pid()} tick={n}: " + " ".join(f"{k}={v}" for k, v in zip(c.fields, vals)), flush=True)
        c.host.copy_(c.dev, non_blocking=True)
        c.ev = torch.cuda.Event()
        c.ev.record()
