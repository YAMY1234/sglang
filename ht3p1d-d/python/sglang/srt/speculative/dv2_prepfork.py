"""dv2 PREPFORK v0.1 (DV2R335.2, 12-06 PST, Claude Code; VR200 internal; RIG ONLY until its unit, K-BOOT smoke and bundle arm).

SGLANG_DV2_PREPFORK=1 (default 0; the corrector sampler's RSR16 path only): two rollout input preps that read only inputs which exist
when the LM head ends
  - this rank's RSR16W context window (rsr16w_dense_window, or _d1x_dense_window when the one-launch form declines), and
  - module.prepare(): the pre-rollout FP32 GEMM over all rows (plus the Exp(1) noise draw only when EAGERN does not defer it)
run on a side stream forked at corrector_unary_scores' after_head hook, beside the candidate pool (pool_max .. all-reduce, about 40 us
of 24-240-CTA kernels on R41), and the corrector joins the side stream at the place where it ran prepare() before (right before
module.propose()). DESIGN_DTAIL_1206.md P4 (E -6..-9 us a MID step).

Bytes: the same functions on the same inputs, so the same values. A noise draw, when one is made (eager calls without EAGERN), keeps its
Philox offset because nothing between the two call sites draws (the candidate pool draws nothing; d1b_rollout.prepare v0.28 note, CR).
Capture safety: no record_stream. Every tensor the side stream makes stays referenced until the corrector's next call (the pending record,
then the module's _call_keep), and every fork starts with side.wait_stream(cur); so no block with a cross-stream use is freed inside a
capture, which is the L0HOIST 907 mechanism (DESIGN_L0HOIST_1204.md, l0hdiag2 / l0hrepro2, 12-04).
The fork decision mirrors _dv2_rsr16_propose's own decision from inputs known at the head end; the corrector checks a key before it takes
the fork's results and joins (and counts STALE) any fork it does not take. A stale fork that drew noise raises (the draw order moved).
"""

import os

import torch

_WORD = os.environ.get("SGLANG_DV2_PREPFORK", "0").strip()
if _WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_DV2_PREPFORK must be 0 or 1, got {_WORD!r}")
ENABLED = _WORD == "1"

STATS = {"fork": 0, "take": 0, "stale": 0, "decline": 0}
_SIDE = {}
_SEEN = set()
# Unit hooks only (never set in serving): spin on the side stream before the preps; plants that drop the join or the fork's wait.
TEST_SIDE_DELAY_CYCLES = 0
TEST_SKIP_JOIN = False
TEST_SKIP_WAIT = False


def say(tag: str, msg: str) -> None:
    """Path proof: one line per (tag, first word of the message) and process."""
    key = (tag, msg.split(" ")[0])
    if key in _SEEN:
        return
    _SEEN.add(key)
    print(f"DV2_PREPFORK {tag} v0.1 {msg} pid={os.getpid()}", flush=True)


def side_stream(device: torch.device) -> torch.cuda.Stream:
    """One persistent side stream per device (default priority), so eager calls create its cuBLAS workspace before any capture."""
    s = _SIDE.get(device)
    if s is None:
        s = _SIDE[device] = torch.cuda.Stream(device=device)
        say("SIDESTREAM", f"handle=0x{int(s.cuda_stream):x}")
    return s


class Pending:
    """A fork in flight: its key, side stream, window outputs (kv, valid, made_by_fw) or None, and whether it drew noise."""

    __slots__ = ("key", "side", "ctx", "drew")

    def __init__(self, key, side, ctx, drew):
        self.key, self.side, self.ctx, self.drew = key, side, ctx, drew


@torch.no_grad()
def fork(*, key, module, hidden, prep_sampling, window, lo, n, rows, rows_fn, fw_fn, dense_fn) -> Pending:
    """Issue the preps on the side stream: the window of rows [lo, lo + n) when window is not None and n > 0, then
    module.prepare(hidden, prep_sampling). The caller has built the module on the current stream already."""
    cur = torch.cuda.current_stream()
    side = side_stream(cur.device)
    if not TEST_SKIP_WAIT:
        side.wait_stream(cur)
    ctx = None
    with torch.cuda.stream(side):
        if TEST_SIDE_DELAY_CYCLES:
            torch.cuda._sleep(int(TEST_SIDE_DELAY_CYCLES))
        if window is not None and n > 0:
            w_win = rows_fn(window, lo, n)
            w_fw = fw_fn(w_win, rows) if fw_fn is not None else None
            if w_fw is not None:
                ctx = (w_fw[0], w_fw[1], True)
            else:
                kv, valid = dense_fn(w_win, rows)
                ctx = (kv, valid, False)
        module.prepare(hidden, prep_sampling)
    STATS["fork"] += 1
    return Pending(key, side, ctx, prep_sampling is not None)


def join(p: Pending) -> None:
    """The current stream waits for the fork's side stream."""
    if not TEST_SKIP_JOIN:
        torch.cuda.current_stream().wait_stream(p.side)
