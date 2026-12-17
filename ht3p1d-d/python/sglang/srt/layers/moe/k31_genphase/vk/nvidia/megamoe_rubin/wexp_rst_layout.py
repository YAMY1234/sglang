# wexp RST probe record layout (wexp WEXPR169.1, 12-03 PST, Claude Code; VR200 internal; RIG ONLY, never served; plain ASCII).
# v0.3 (wexp WEXPR206.1, 12-03 PST): window helpers (in_window / window_of / window_bounds) shared by the dumper, the readers and the
# tests; the kernels (apply_rst.py v0.3) write a record only when in_window(index, period, ring) holds for its launch index.
"""Device record layout of the wexp RST probe (word SGLANG_K31_WEXP_RST=1, default off) and its numpy validity checks.

Pure numpy (no torch, no CuTe): the host dumper (wexp_rst.py), the reader (kitrst/read_rst.py) and the CPU tests use this one
file. The kernel side writes the same columns in block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py (mega ring) and
topk_reduce.py (reduce ring), patched by kitrst/apply_rst.py; test_rst.py checks that the patch writes these columns in this
order with these salts.

Both rings are uint64 [ring * rows_per_launch, 16] in the session's LOCAL workspace (zeroed at carve).
Mega ring row = (epoch % ring) * ncta + cta; epoch = the GenphaseTail per-call epoch (advanced once per call by the last arriver).
  words 0-7 written at CTA entry, 8-15 at the end, all by warp 0 lane 0 (= epilogue warp 0, which also runs the tail):
  0 epoch + 1 | 1 cta | 2 smid | 3 t_entry | 4-6 zero | 7 ck_a = xor(0..3) ^ SALT_A
  8 epoch + 1 | 9 t_epi (epilogue role end) | 10 t_arrive (after the tail arrive barrier) | 11 is_last (1 = last arriver)
  12 t_reset (last arriver, after the tail reset) | 13 t_signal (last arriver, after signal_done) | 14 t_end | 15 ck_b = xor(8..14) ^ SALT_B
Reduce ring row = (ticket % ring) * maxc + block (CTAs with block >= maxc write nothing); ticket = a local int32 counter read by
  every CTA at entry and advanced once per launch by the last CTA (block == grid - 1) after its own record. Thread 0 writes:
  0 ticket + 1 | 1 block | 2 grid | 3 smid | 4 t_entry | 5 t_poll0 (thread 0 after its poll loop) | 6 t_poll (after the CTA's
  sync_threads that follows every thread's poll, FMA and cell clears) | 7 t_xchg (after the cluster sum-of-squares exchange; 0 if
  split 1) | 8 t_end (before the producer wait) | 9 t_wait (last CTA only: after _wait_producer; else 0) | 10 rounds (thread 0's
  poll rounds) | 11 last_mask (slots thread 0 still found stale in its last round) | 12 eid1 (expert id + 1 of the lowest slot in
  last_mask; 0 = none) | 13 token | 14 split | 15 ck = xor(0..14) ^ SALT_R
Times are %globaltimer ns of the GPU that wrote them (not aligned across GPUs).
"""
import numpy as np

SALT_A = 0x2B7E151628AED2A6
SALT_B = 0x3C6EF372FE94F82B
SALT_R = 0x1F83D9AB5BE0CD19
WORDS = 16

MEGA_COLS = ("epoch1", "cta", "smid", "t_entry", "z4", "z5", "z6", "ck_a",
             "epoch1_b", "t_epi", "t_arrive", "is_last", "t_reset", "t_signal", "t_end", "ck_b")
RED_COLS = ("ticket1", "block", "grid", "smid", "t_entry", "t_poll0", "t_poll", "t_xchg",
            "t_end", "t_wait", "rounds", "last_mask", "eid1", "token", "split", "ck")
M = {n: i for i, n in enumerate(MEGA_COLS)}
R = {n: i for i, n in enumerate(RED_COLS)}


def as_records(raw) -> np.ndarray:
    """uint8 / uint64 buffer -> uint64 [n, 16] (copy-free when possible)."""
    a = np.asarray(raw)
    if a.dtype != np.uint64:
        a = np.ascontiguousarray(a).view(np.uint64)
    return a.reshape(-1, WORDS)


def _xor(rec: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return np.bitwise_xor.reduce(rec[:, lo:hi], axis=1) if len(rec) else np.zeros(0, np.uint64)


def written(rec: np.ndarray) -> np.ndarray:
    """Rows a kernel has touched (any nonzero word)."""
    return rec.any(axis=1) if len(rec) else np.zeros(0, bool)


def mega_valid(rec: np.ndarray):
    """(part A valid, part B valid, full: both valid and the same epoch)."""
    a = (rec[:, 0] != 0) & ((_xor(rec, 0, 4) ^ np.uint64(SALT_A)) == rec[:, 7])
    b = (rec[:, 8] != 0) & ((_xor(rec, 8, 15) ^ np.uint64(SALT_B)) == rec[:, 15])
    return a, b, a & b & (rec[:, 0] == rec[:, 8])


def reduce_valid(rec: np.ndarray) -> np.ndarray:
    return (rec[:, 0] != 0) & ((_xor(rec, 0, 15) ^ np.uint64(SALT_R)) == rec[:, 15])


def in_window(i, period, ring):
    """v0.3 kernel predicate for launch index i (mega: tail epoch; reduce: ticket): (i mod period) >= period - ring. period is a
    power of 2, so the kernels compute it as (i & (period - 1)) >= period - ring (Int32, i >= 0)."""
    return (int(i) & (int(period) - 1)) >= int(period) - int(ring)


def window_bounds(m, period, ring):
    """Launch indices [lo, hi) of window m: the ring of launches before m * period."""
    return int(m) * int(period) - int(ring), int(m) * int(period)


def window_of(i, period, ring):
    """Window id m of an in-window launch index i (None when i is outside every window)."""
    return (int(i) // int(period)) + 1 if in_window(i, period, ring) else None
