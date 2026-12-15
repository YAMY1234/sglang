# K31_ALTTAIL (wattn WATTNR313.7, 12-05 PST, Claude Code; K3.1 campaign, VR200 internal; default off). DESIGN_INPROJ_SP_1205.md s19.
# In decode capture the DSA MLA layer forks an alt stream under the indexer (forward_mla.py: q_b -> absorb bmm -> QCAST-SIDE q cast ->
# KV write) and main joins it before the attention core. Measured in situ (famsp4, R36P01 C32): the core starts about 2.8 us after its
# real inputs (top-k merge, q cast) are ready, because the alt tail still runs (a) the QCAST-SIDE per-call stats add, which issue() made
# for EVERY layer (key=None matched the 'once a forward' anchor), and (b) set_mla_kv_buffer.
# Word K31_ALTTAIL: unset / 0 = off (the served code path, byte for byte); 1 = F1: issue() gets key = the layer id, so the stats add runs
# once a forward (the first MLA layer, the v2 design intent); 2 = F1 + F2: the KV write is issued on its own stream, forked from main at
# the alt fork (so it depends only on pre-indexer work: k_nope after kv_a_layernorm, k_pe = latent_cache[..., kv_lora_rank:]) and joined
# by main right after the alt join. Same kernels, same inputs, same bytes; only stream placement changes.
# The KV-write stream is created outside capture (the capture-mode eager warmup); if the first use is inside a capture, F2 declines for
# that call (the original write on alt runs) and says so once. Path proof: one 'K31_ALTTAIL engaged rank=<r> pid=<p>: ...' line per
# mode part at first use; F2 writes are counted at capture / eager issue time and printed at 1, 2, 4, 8, ... issues.
import os

import torch

_WORD = "K31_ALTTAIL"
_v = os.environ.get(_WORD, "").strip()
if _v not in ("", "0", "1", "2"):
    raise ValueError(f"{_WORD} must be unset, 0, 1 or 2, got {_v!r}")
_MODE = int(_v) if _v else 0
_STREAMS = {}
_SAID = set()
kvw_writes = 0
kvw_declines = 0


def _once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        try:
            from sglang.srt.layers.attention import k31ht_word_stats as _ws

            rp = _ws.rank_pid()
        except Exception:  # noqa: BLE001
            rp = f"pid={os.getpid()}"
        head, sep, tail = msg.partition(":")
        print(f"{head} {rp}{sep}{tail}", flush=True)


def mode() -> int:
    return _MODE


def bump_key(layer_id):
    """F1: the key QCAST-SIDE's issue() passes to its per-call stats bump (None = the served every-layer behaviour)."""
    if _MODE >= 1:
        _once(f"{_WORD} engaged: mode {_MODE}, F1 QCAST-SIDE stats bump keyed by layer id (one add a forward)")
        return layer_id
    return None


def kvw_fork(current_stream):
    """F2: the KV-write stream, forked from current_stream now (None = F2 off or declined for this call)."""
    global kvw_declines
    if _MODE < 2:
        return None
    dev = current_stream.device
    s = _STREAMS.get(dev.index)
    if s is None:
        if torch.cuda.is_current_stream_capturing():
            kvw_declines += 1
            _once(f"{_WORD} declined: F2 stream not created before capture (no eager warmup pass); the KV write stays on alt")
            return None
        s = torch.cuda.Stream(device=dev)
        _STREAMS[dev.index] = s
    s.wait_stream(current_stream)
    return s


def kvw_write(s, pool, attn_mqa, loc, k_nope, latent_cache, kv_lora_rank: int) -> None:
    """F2: the same set_mla_kv_buffer call the alt block makes (k_nope.unsqueeze(1), latent_cache[..., kv_lora_rank:].unsqueeze(1))."""
    global kvw_writes
    with torch.cuda.stream(s):
        pool.set_mla_kv_buffer(attn_mqa, loc, k_nope.unsqueeze(1), latent_cache[..., kv_lora_rank:].unsqueeze(1))
    kvw_writes += 1
    _once(f"{_WORD} engaged: mode {_MODE}, F2 KV write on its own stream (forked with alt, joined after alt)")
    if kvw_writes & (kvw_writes - 1) == 0:
        print(f"{_WORD} stats pid={os.getpid()}: kvw_writes={kvw_writes} kvw_declines={kvw_declines}", flush=True)
