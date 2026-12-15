# SPDX-License-Identifier: Apache-2.0
"""SGLANG_DV2_FCLOCAL v0.3 (dv2 DV2R354.7, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; default 0 = served code).
v0.3 = v0.2 + wcore review R2 / R3 (WCORER334.7 12-07 22:06:20): launch() declines only on T (a T with no plan; the plan set is
the same on every rank after the install MIN reduction), and raises on any other loc form, so no rank can pick a different
collective shape from its peers; install declines under pipeline parallel (PP size > 1). The served path is unchanged.
v0.2 = v0.1 + the in-process check SGLANG_DV2_FCLOCAL_CHECK (default 0, diagnostic, see the end of this docstring); the served
path with the check off is v0.1 byte for byte.

The DFlash drafter's context fc, applied by each attention-TP rank to its own captured rows inside the target forward.

With wcore AUXAG (SGLANG_K31_AUXAG_DEFER), each attention-TP rank packs its T local rows of the K captures into loc [T, K*H].
One gather after the last layer then builds the drafter's fc input [G, K*H], where G = T * attention-TP size. The drafter runs
fc [G, K*H] @ W^T on every rank. fc is linear per row, so gather(fc(loc)) = fc(gather(loc)). With the word on:
- At the K-th capture (AuxGatherDefer.add, after the last captured layer), a dedicated side stream waits on the current stream.
  It then runs out_t[:T] = loc @ W^T with a pinned cuBLASLt algorithm, beside the target's remaining layers.
- AuxGatherDefer.finish (after the last layer) makes the current stream wait on the side stream. It then gathers out_t[:T] into
  out_g[:G] with k31_auxag.gather_into: the same call at the same spot, on [G, H] instead of [G, K*H].
- The target returns out_g[:G] as its aux hidden states. DFlashDraftModel.project_target_hidden sees width H and applies only
  hidden_norm.

Bits: a row of a non-split-K GEMM depends only on that row and the algorithm's K order. At install, a row count G serves only
when all three checks hold:
- cublasLtMatmulAlgoCheck accepts the descriptor at T = G / world rows;
- on two probe inputs X[G, K*H] and the loaded fc weight, every one of the world T-row blocks of the pinned output equals the
  same rows of F.linear(X, W). That is what the served drafter computes at G rows; DGPIN's own fc pins are bitwise to it;
- DGPIN's must-differ plant differs from F.linear on the probe, so the probe is not blind.
The per-row verdict is reduced (MIN) over the attention-TP group, so every rank engages the same rows. Every other row count,
and every forward that is not a target verify, keeps the served path.

Declines at install (logged once, nothing engaged): word off; attention-TP size 1; SGLANG_K31_AUXAG_DEFER off or its CHECK on;
a quantized or TP-split fc; a draft model without the FCLOCAL branch; a non-BF16 or non-contiguous fc weight; lilicorr;
megakernel aux; the megakernel tail graph; pipeline parallel (PP size > 1: a non-last stage ships aux through proxy_tensors).
Any rank's decline declines all ranks (the same MIN reduction).

Lines: one 'DV2 FCLOCAL ENGAGED v0.1 ...' per process names the rows. 'DV2 FCLOCAL OFF v0.1 <why>' is printed when nothing is
engaged. k31_auxag prints 'K31_AUXAG FCLOCAL ...' once per (rows, path, graph).
SGLANG_DV2_FCLOCAL_ROWS: the G list, comma-separated items 'a', 'a-b' or 'a-b:s' (default 432-1120). Only multiples of the
attention-TP size are tried. SGLANG_DV2_FCLOCAL_ALGO: a descriptor hex (default: the FCL probe's fastest bitwise algorithm).

Streams and memory: the side stream allocates nothing. out_t / out_g and the workspace are allocated at install for the largest
engaged rows, and every graph size shares them, as with the served aux output buffer. out_g's contents live until the next
target forward's finish, the same lifetime as the served aux output buffer. loc stays referenced by the AuxGatherDefer until
finish (or a served flush) has joined the side stream. The side stream runs one GEMM that waits on nothing, so it can delay
the target's other kernels, including spinning collectives, but it cannot block them.

SGLANG_DV2_FCLOCAL_CHECK=1 (diagnostic, default 0; needs the word on): after each FCLOCAL gather, the same forward also gathers
the local pack [T, K*H] into [G, K*H] (the served bytes) and runs the served drafter fc on it (FCHALF when it serves those rows,
else draft_model.fc, which DGPIN pins), then adds to a device counter [calls, mismatched elements, plant-differing elements].
The plant is a copy of the FCLOCAL rows with the low bit of one element flipped, compared with the same reference, so it must
differ by exactly 1 element a call (the compare is not blind). Graph-safe: the counter adds are captured. The worker reads the
counter on the host at its first 4 steps and every 32nd: 'DV2 FCLOCAL_CHECK v0.2 rank R ticks N calls C mismatched M
plant_differ P'. Expect M = 0 and P = C.
"""

import importlib
import os
import sys

import torch

WORD = "SGLANG_DV2_FCLOCAL"
ROWS_WORD = "SGLANG_DV2_FCLOCAL_ROWS"
ALGO_WORD = "SGLANG_DV2_FCLOCAL_ALGO"
CHECK_WORD = "SGLANG_DV2_FCLOCAL_CHECK"
VERSION = "v0.3"
ENABLED = os.environ.get(WORD, "0") == "1"
CHECK = ENABLED and os.environ.get(CHECK_WORD, "0") == "1"
DEFAULT_ROWS = "432-1120"
# cuBLASLt version -> descriptor. FCL (gpool hecate 20261207-213014-dv2-fcl-043e): the fastest T-row algorithm that reproduces
# F.linear's G-row bits at G 528 / 600 / 800 (84.4 / 84.5 / 88.5 us at T 132 / 150 / 200, 2 seeds x 4 row blocks each). It is also
# DGPIN v2.7's fc pin at rows 448-510.
DEFAULT_ALGO = {
    "130801": "000000b8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
}
PROBE_SEEDS = (11, 12)

_HOOK = None
_DG = None  # the dflash_dgpin module (cuBLASLt binding, plant); a unit test may set it


def _dg():
    global _DG
    if _DG is None:
        _DG = importlib.import_module("sglang.srt.models.dflash_dgpin")
    return _DG


def _say(msg):
    print(msg + " pid=%d" % os.getpid(), file=sys.stderr, flush=True)


def parse_rows(spec):
    out = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        step = 1
        if ":" in item:
            item, s = item.split(":")
            step = int(s)
        if "-" in item:
            a, b = item.split("-")
            out.update(range(int(a), int(b) + 1, step))
        else:
            out.add(int(item))
    return sorted(out)


def _ranges(rows):
    """[432, 436, 440, 528] -> '432-440:4,528' (log text only)."""
    rows = sorted(rows)
    parts, i = [], 0
    while i < len(rows):
        j = i
        if i + 1 < len(rows):
            step = rows[i + 1] - rows[i]
            while j + 1 < len(rows) and rows[j + 1] - rows[j] == step:
                j += 1
        if j - i >= 2:
            parts.append("%d-%d:%d" % (rows[i], rows[j], rows[i + 1] - rows[i]))
            i = j + 1
        else:
            parts.append(str(rows[i]))
            i += 1
    return ",".join(parts)


class FcLocal:
    """The local fc of one weight W [N, K] (BF16, contiguous) over an attention-TP group of ``world`` ranks."""

    def __init__(self, w, world, algo_hex, lt=None):
        dg = _dg()
        self.w, self.world = w, int(world)
        self.n, self.k = int(w.shape[0]), int(w.shape[1])
        self.lt = lt if lt is not None else dg._Lt.get()
        self.algo_hex = algo_hex
        self.algo = dg.algo_from_hex(algo_hex)
        self.plans, self.need = {}, {}
        self.ws = self.out_t = self.out_g = None
        self.stream = torch.cuda.Stream(device=w.device)
        self.engaged = []
        self.check_on, self.ref_fc, self.ck, self._loc = False, None, None, None

    def enable_check(self, ref_fc):
        """v0.2 check: ref_fc(pack [G, K]) -> the served drafter fc rows [G, N]."""
        self.check_on, self.ref_fc = True, ref_fc
        self.ck = torch.zeros(3, dtype=torch.int64, device=self.w.device)

    def _pin(self, plan, need, x, ws):
        out = torch.empty(int(x.shape[0]), self.n, dtype=torch.bfloat16, device=self.w.device)
        self.lt.gemm(plan, self.algo, out, x, self.w, ws, need)
        return out

    def check_rows(self, rows_g, probes, decline=None):
        """Local verdict per G (1 = bits hold, 0 = refused) and the reasons; probes are [Gmax, K] BF16 tensors."""
        dg = _dg()
        verdict, why = [], {}
        for g in rows_g:
            if decline is not None:
                verdict.append(0)
                continue
            if g % self.world or g > int(probes[0].shape[0]):
                verdict.append(0)
                why[g] = "rows"
                continue
            t = g // self.world
            plan = self.lt.plan(t, self.n, self.k)
            need = self.lt.check(plan, self.algo)
            if need < 0:
                verdict.append(0)
                why[g] = "algo_check_refused"
                continue
            ws = torch.empty(max(need, 1), dtype=torch.uint8, device=self.w.device)
            bad = seen = 0
            for x in probes:
                xg = x[:g]
                ref = torch.nn.functional.linear(xg, self.w)
                for r in range(self.world):
                    bad += dg.ndiff(self._pin(plan, need, xg[r * t:(r + 1) * t], ws), ref[r * t:(r + 1) * t])
                seen += dg.ndiff(dg.plant(xg, self.w), ref)
            if seen == 0:
                verdict.append(0)
                why[g] = "probe_blind"
            elif bad:
                verdict.append(0)
                why[g] = "bits_differ %d" % bad
            else:
                verdict.append(1)
                self.plans[t], self.need[t] = plan, need
        return verdict, why

    def engage(self, rows_g, verdict):
        """Keep the rows every rank passed (``verdict`` already reduced); allocate the shared buffers."""
        self.engaged = [g for g, v in zip(rows_g, verdict) if v]
        keep = {g // self.world for g in self.engaged}
        for t in list(self.plans):
            if t not in keep:
                del self.plans[t], self.need[t]
        if not self.engaged:
            return False
        gmax = max(self.engaged)
        dev = self.w.device
        self.ws = torch.empty(max(max(self.need.values()), 1), dtype=torch.uint8, device=dev)
        self.out_t = torch.empty(gmax // self.world, self.n, dtype=torch.bfloat16, device=dev)
        self.out_g = torch.empty(gmax, self.n, dtype=torch.bfloat16, device=dev)
        return True

    def launch(self, loc):
        """At the K-th local capture: fc of loc [T, K] on the side stream into out_t[:T]; None = not engaged for T."""
        t = int(loc.shape[0]) if loc.dim() == 2 else -1
        plan = self.plans.get(t)
        if plan is None:  # v0.3 (R2): only T declines; every rank holds the same plans (install MIN reduction)
            return None
        if (loc.dtype is not torch.bfloat16 or not loc.is_contiguous() or int(loc.shape[1]) != self.k
                or loc.device != self.w.device or loc.data_ptr() % 16):
            # v0.3 (R2): a per-rank decline here would pick a different collective shape from the peers'.
            raise RuntimeError("FCLOCAL launch: T=%d is engaged but loc is %s %s contiguous=%s width=%d (want %d) %s ptr%%16=%d"
                               % (t, loc.dtype, loc.device, loc.is_contiguous(), int(loc.shape[1]), self.k, self.w.device,
                                  loc.data_ptr() % 16))
        out = self.out_t[:t]
        self.stream.wait_stream(torch.cuda.current_stream(loc.device))
        with torch.cuda.stream(self.stream):
            self.lt.gemm(plan, self.algo, out, loc, self.w, self.ws, self.need[t])
        if self.check_on:
            self._loc = loc
        return out

    def join(self):
        torch.cuda.current_stream(self.w.device).wait_stream(self.stream)

    def finish(self, out, group, gather):
        """After the last layer: join the side stream, gather out [T, N] -> out_g[:G] with ``gather``; (out_g[:G], path)."""
        if int(group.world_size) != self.world:
            raise RuntimeError("FCLOCAL group size %d, installed for %d" % (group.world_size, self.world))
        self.join()
        dst = self.out_g[: int(out.shape[0]) * self.world]
        path = gather(dst, out, group)
        if self.check_on and self._loc is not None:
            loc, self._loc = self._loc, None
            self._check(dst, loc, group, gather)
        return dst, path

    def _check(self, dst, loc, group, gather):
        """v0.2: served pack gather + served fc on the same forward; device counters (graph-safe)."""
        pack = torch.empty((int(loc.shape[0]) * self.world, int(loc.shape[1])), dtype=loc.dtype, device=loc.device)
        gather(pack, loc, group)
        ref = self.ref_fc(pack)
        if tuple(ref.shape) != tuple(dst.shape):
            raise RuntimeError("FCLOCAL check: reference %s vs rows %s" % (tuple(ref.shape), tuple(dst.shape)))
        a = dst.contiguous().view(torch.int16)
        b = ref.contiguous().view(torch.int16)
        self.ck[0:1].add_(1)
        self.ck[1:2].add_((a != b).sum())
        pl = a.clone()
        pl.view(-1)[0:1].bitwise_xor_(1)
        self.ck[2:3].add_((pl != b).sum())


def probes(gmax, k, device, seeds=PROBE_SEEDS):
    out = []
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(s)
        out.append(torch.randn(gmax, k, generator=g).to(device=device, dtype=torch.bfloat16))
    return out


_TICKS = [0]


def _rank():
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:  # noqa: BLE001
        return -1


def check_tick():
    """v0.2: called by the worker once a step when the check is on; prints the counters at steps 1-4 and every 32nd."""
    h = _HOOK
    if h is None or h.ck is None:
        return
    _TICKS[0] += 1
    n = _TICKS[0]
    if n > 4 and n % 32:
        return
    c = [int(v) for v in h.ck.tolist()]
    _say("DV2 FCLOCAL_CHECK %s rank %d ticks %d calls %d mismatched %d plant_differ %d" % (VERSION, _rank(), n, c[0], c[1], c[2]))


def _served_fc(dm, x):
    """The served drafter fc of project_target_hidden (FCHALF when it serves these rows, else fc; DGPIN pins fc)."""
    fh = getattr(dm, "_dv2_fchalf", None)
    y = fh.run(x) if fh is not None else None
    if y is None:
        y = dm.fc(x)
    if isinstance(y, tuple):
        y = y[0]
    return y


def hook_for(forward_batch):
    """The installed hook for this forward (target verify only), else None."""
    h = _HOOK
    if h is None:
        return None
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or not fm.is_target_verify():
        return None
    return h


def _decline(worker, group):
    from sglang.srt.layers.communication import k31_auxag

    if int(group.world_size) <= 1:
        return "attention TP size 1"
    pp = _pp_size()
    if pp != 1:  # v0.3 (R3): a non-last PP stage sends aux_hidden_states through proxy_tensors
        return "pipeline parallel size %d" % pp
    if not k31_auxag.ENABLED:
        return "SGLANG_K31_AUXAG_DEFER off"
    if k31_auxag.CHECK:
        return "SGLANG_K31_AUXAG_CHECK on"
    dm = getattr(worker, "draft_model", None)
    if dm is None or not hasattr(dm, "fc_tp_columns") or not hasattr(dm, "fc"):
        return "no draft model with the FCLOCAL branch"
    if getattr(dm, "quantizable", False):
        return "quantized fc"
    if dm.fc_tp_columns is not None:
        return "TP-split fc"
    w = getattr(dm.fc, "weight", None)
    if (w is None or w.dtype is not torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or not w.is_cuda
            or int(w.shape[0]) != int(dm.config.hidden_size) or getattr(dm.fc, "bias", None) is not None):
        return "fc weight form"
    if getattr(worker, "lilicorr", None) is not None:
        return "lilicorr"
    if getattr(worker, "_megakernel_aux", None) is not None:
        return "megakernel aux"
    if getattr(worker, "_tail_graph", False):
        return "tail graph on"
    return None


def _pp_size():
    """v0.3 (R3): the pipeline-parallel size (get_parallel().pp_group); -1 if it cannot be read (declines)."""
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().pp_group.world_size)
    except Exception:  # noqa: BLE001
        return -1


def _reduce_min(vals, group):
    import torch.distributed as dist

    t = torch.tensor(vals, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return [int(v) for v in t.tolist()]


def install(worker, group):
    """DFlashWorkerV2.__init__ (after the draft loads, before any graph capture): gate, reduce, engage."""
    global _HOOK
    if not ENABLED:
        return None
    rows_g = parse_rows(os.environ.get(ROWS_WORD, "") or DEFAULT_ROWS)
    why = _decline(worker, group)
    hook, local, reasons = None, [0] * len(rows_g), {}
    if why is None:
        w = worker.draft_model.fc.weight
        version = str(_dg()._Lt.get().version)
        algo = os.environ.get(ALGO_WORD, "") or DEFAULT_ALGO.get(version)
        if algo is None:
            why = "no descriptor for cuBLASLt %s" % version
        else:
            hook = FcLocal(w, group.world_size, algo)
            local, reasons = hook.check_rows(rows_g, probes(max(rows_g), hook.k, w.device))
    verdict = _reduce_min(local if why is None else [0] * len(rows_g), group)
    if hook is None or not hook.engage(rows_g, verdict):
        _say("DV2 FCLOCAL OFF %s %s" % (VERSION, why or "no row passed on every rank (local refusals %s)" % (
            ",".join("%d:%s" % kv for kv in sorted(reasons.items())[:8]) or "-")))
        return None
    if CHECK:
        dm = worker.draft_model
        hook.enable_check(lambda x, dm=dm: _served_fc(dm, x))
    _HOOK = hook
    worker.draft_model._dv2_fclocal_ok = True
    others = [g for g, v, lv in zip(rows_g, verdict, local) if lv and not v]
    _say("DV2 FCLOCAL ENGAGED %s world=%d rows=%s refused_local=%d refused_by_peers=%s N=%d K=%d algo=%s out_g=%s check=%d" % (
        VERSION, hook.world, _ranges(hook.engaged), len(reasons), _ranges(others) or "-", hook.n, hook.k, hook.algo_hex[:16],
        tuple(hook.out_g.shape), int(CHECK)))
    return hook
