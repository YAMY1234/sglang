"""dv2 d1b: the v2 Domino corrector rollout as ONE persistent cluster kernel (d1b_rollout.cu), for the CorrectorDraftSampler.

Drop-in for ``TransformerCorrector.propose`` on the served shapes (2 blocks, width 256, 4 heads x 64, window 256, candidate pool 2048,
up to 8 slots, no uncorrected prefix slots, pooled candidates). Anything else is declined at construction (``D1bDecline``), from
process-uniform inputs only (config + shapes), so every rank takes the same path. The kernel source is built once per source md5 with
nvcc into ``SGLANG_DV2_D1B_CACHE`` (each rank builds its own temporary and renames it into place) and loaded with ctypes; the launch is
CUDA-graph capturable (all buffers are owned here or are the sampler's graph-static inputs).

Sync (REVIEW_D1B.md, REVIEW_SPARSE.md): the source's default build is the SPARSE form (one split hardware cluster barrier every 4
exchanges, every destination reused >= 7 exchanges later; its schedule check -DD1B_SCHEDCHK reads 0 on these bytes and flags the
period-5 / dropped-pair twins); the module refuses any build that does not report a compliant X-WAR form. Its mbarrier waits trap after
20 s (C5); the hardware cluster-barrier waits have no deadline (REVIEW_SPARSE S5: rig use only until the mbarrier release form). 'static bool init' in d1b_launch is per process: one device per process (C7 note).
Numerics (campaign rule 7): BF16 products with FP32 accumulation (tensor-core MMA for qkv / gate-up, FMA elsewhere), FP32 norm
statistics, FP32 head and draw, the same rounding points as the reference rollout; sums are reordered (reorder class): gated by the d1b
PREREG (E1 FP64 reference, mutants) on the rig. Sampling: one exponential race a slot, as ``_draw`` (fresh Exp(1) noise a slot).
Lane dv2, 11-22; VR200 internal.
"""

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1b_rollout.cu")
WIDTH, HEADS, HEAD_DIM, WINDOW, POOL, MAX_SLOTS, NBLK = 256, 4, 64, 256, 2048, 8, 2


def dv2_build_words() -> list:
    """V2PORT v0.27c (RIG ONLY): compile-time forms chosen by process env (the same launch env on every rank, so rank-uniform):
    SGLANG_DV2_D1B_MB=1 -> -DD1B_SPARSE_MB -DD1B_MB_PRE -DD1B_MB_SR (REVIEW_SPARSE S5 form; its 12b: REVIEW_BRIEF_S5.md), SGLANG_DV2_D1B_PDL=1 -> -DD1B_PDL
    (programmatic dependent launch of the rollout). Shared by d1b and d1m."""
    flags = []
    if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1":  # v0.27f: PRE placement + PTX's restricted release (fence.release.sync_restrict::
        flags += ["-DD1B_SPARSE_MB", "-DD1B_MB_PRE", "-DD1B_MB_SR"]  # shared::cta.cluster + relaxed arrive): -7.1..-7.4 us a K7 B1 call vs SPARSE (DV2-1123-d1s5c)
    if os.environ.get("SGLANG_DV2_D1B_PDL", "0") == "1":
        flags.append("-DD1B_PDL")
    if os.environ.get("SGLANG_DV2_D1B_PCOUNT", "0") == "1":  # v0.34 (RIG ONLY, DESIGN_D1 s42): count slots whose pick equals the pick over
        flags.append("-DD1B_PCOUNT")  # the uncorrected scores (the Jacobi rollout's predictor) into prof[b, 1, 0..3]; d1b only (d1m ignores it)
        if os.environ.get("SGLANG_TEST_DV2_PCOUNT_MUT", "0") == "1":  # TEST ONLY: the planted counting mutant (its unit must FAIL on it)
            flags.append("-DMUT_PCOUNT")
    return flags


def dv2_lib_line(name: str, lib, flags: list) -> None:
    """The build's path-proof line (one a process and library): flags, X-WAR form, PDL."""
    pdl = int(lib.d1b_pdl()) if hasattr(lib, "d1b_pdl") else -1
    rank = torch.distributed.get_rank() if torch.distributed.is_available() and torch.distributed.is_initialized() else -1
    logger.info("DV2 ROLLOUT LIB rank=%d %s flags=[%s] xwar_form=%d pdl=%d", rank, name, " ".join(flags), int(lib.d1b_xwar_form()), pdl)


class D1bDecline(RuntimeError):
    """The served corrector does not match the kernel's shapes (or the device / toolchain cannot build it)."""


_P = ctypes.c_void_p


class _Params(ctypes.Structure):  # layout of struct Params in d1b_rollout.cu
    _fields_ = [("tok_table", _P), ("anchors", _P), ("pre", _P), ("unary", _P), ("cand", _P), ("ep2", _P), ("ctx", _P),
                ("valid", _P), ("ccos", _P), ("csin", _P),
                ("norm_self", _P * 2), ("norm_cross", _P * 2), ("norm_mlp", _P * 2), ("qkv_t", _P * 2), ("self_out_t", _P * 2),
                ("cross_q_t", _P * 2), ("cross_out_t", _P * 2), ("gate_up_t", _P * 2), ("down_t", _P * 2),
                ("norm_out", _P), ("state_t", _P), ("eps_blk", ctypes.c_float), ("eps_out", ctypes.c_float),
                ("temps", _P), ("greedy", _P), ("noise", _P), ("S", ctypes.c_int), ("abl", ctypes.c_int), ("mut", ctypes.c_int),
                ("picks", _P), ("q", _P), ("head_in", _P), ("prof", _P)]


_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D1bDecline(f"d1b needs compute capability 10.7, got {torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
    src = open(_SRC, "rb").read()
    flags = dv2_build_words()  # v0.27c: empty -> the v0.26 tag and build
    tag = hashlib.md5(src + " ".join(flags).encode()).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd1b_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", *flags, "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D1bDecline("d1b build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.d1b_launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
    lib.d1b_launch.restype = ctypes.c_int
    if int(lib.d1b_layout()) != 5:
        raise D1bDecline(f"d1b layout {int(lib.d1b_layout())} != 5 (MMA build expected)")
    # REVIEW_D1B C4: only a build whose cross-CTA exchange reuse is ordered by the PTX letter may serve (1 WARCB, 2 FOLD, 3 SPARSE,
    # 4 SPARSE_MB; >= 16 = an UNSOUND control, a planted mutant or a test-only build (REVIEW_D1M N2); 0 = no ordering of its own).
    lib.d1b_xwar_form.restype = ctypes.c_int
    form = int(lib.d1b_xwar_form()) if hasattr(lib, "d1b_xwar_form") else -1
    want = (5,) if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1" else (1, 2, 3)  # v0.27g: REVIEW_S5 / S5SR C1
    if form not in want:
        raise D1bDecline(f"d1b build X-WAR form {form} not in {want} (REVIEW_D1B C4; REVIEW_S5SR C1)")
    for _probe in ("d1b_schedchk", "d1b_jitter"):  # REVIEW_D1M N2: test-only builds never serve
        if hasattr(lib, _probe):
            getattr(lib, _probe).restype = ctypes.c_int
            if int(getattr(lib, _probe)()) != 0:
                raise D1bDecline(f"{_probe}() != 0: a test-only build (REVIEW_D1M N2)")
    if hasattr(lib, "d1b_max_active_clusters"):  # REVIEW_D1B C7 (v11+ builds): the device must hold at least one 16-CTA cluster
        lib.d1b_max_active_clusters.restype = ctypes.c_int
        n = int(lib.d1b_max_active_clusters())
        if n <= 0:
            raise D1bDecline(f"d1b cluster occupancy {n} (cudaOccupancyMaxActiveClusters) <= 0 (REVIEW_D1B C7)")
    dv2_lib_line("d1b", lib, flags)
    _LIB = lib
    return lib


def _mma_perm(w: torch.Tensor) -> torch.Tensor:
    """[..., N, K] K-contiguous -> mma.sync m16n8k16 B-fragment order (per 8-column tile, per pair of k-steps, per lane)."""
    *lead, n, k = w.shape
    nl = len(lead)
    x = w.reshape(*lead, n // 8, 8, k // 32, 2, 2, 4, 2)  # (tile, g, kpair, kstep, half, t, pair)
    x = x.permute(*range(nl), nl + 0, nl + 2, nl + 1, nl + 5, nl + 3, nl + 4, nl + 6)
    return x.contiguous().reshape(*lead, n, k)


class D1bRollout:
    """The kernel's plan (weights re-laid once) and buffers for one slot count; ``propose`` matches TransformerCorrector.propose.
    V2PORT v0.10: subclasses swap the kernel library (_lib_fn) and the plan layout (PERM_ALL: every block weight in MMA fragment order,
    the d1o kernel's layout 6); d1b itself is unchanged (layout 5: qkv / gate-up in fragment order, the rest K-contiguous)."""

    PERM_ALL = False
    NAME = "d1b"

    @staticmethod
    def _lib_fn():
        return _lib()

    def __init__(self, corrector, embed_proj, *, num_slots: int, num_unary_slots: int, candidate_pool_size: int, max_bs: int):
        blocks = corrector.blocks
        width = int(corrector.input_token.weight.shape[0])
        shape = dict(width=width, heads=int(blocks[0].heads), head_dim=int(corrector.head_dim), window=int(corrector.context_window),
                     blocks=len(blocks), slots=int(num_slots), unary=int(num_unary_slots), pool=int(candidate_pool_size),
                     emb=int(embed_proj[2].weight.shape[1]))
        want = dict(width=WIDTH, heads=HEADS, head_dim=HEAD_DIM, window=WINDOW, blocks=NBLK, unary=0, pool=POOL, emb=WIDTH)
        bad = [f"{k}={shape[k]}!={v}" for k, v in want.items() if shape[k] != v]
        if not 1 <= shape["slots"] <= MAX_SLOTS:
            bad.append(f"slots={shape['slots']}")
        if bad:
            raise D1bDecline(f"{self.NAME} shape decline: " + ", ".join(bad))
        self.lib = self._lib_fn()
        dev = corrector.input_token.weight.device
        self.S, self.max_bs, self.H = int(num_slots), int(max_bs), int(corrector.input_hidden.weight.shape[1])
        plan = corrector._rollout_plan(self.S)
        self._keep = []

        def kc(t):  # input-major plan tensor -> K-contiguous [.., cols, K]
            x = t.transpose(-1, -2).contiguous()
            self._keep.append(x)
            return x

        p = _Params()
        for j, (bp, blk) in enumerate(zip(plan.blocks, blocks)):
            for name, t in (("norm_self", blk.self_norm.weight), ("norm_cross", blk.cross_norm.weight), ("norm_mlp", blk.mlp_norm.weight)):
                self._keep.append(t)
                getattr(p, name)[j] = t.data_ptr()
            qkv = _mma_perm(kc(bp.query_key_value_t)); self._keep.append(qkv); p.qkv_t[j] = qkv.data_ptr()
            gu = _mma_perm(kc(bp.gate_up_t)); self._keep.append(gu); p.gate_up_t[j] = gu.data_ptr()
            for name, t in (("self_out_t", bp.self_out_t), ("cross_q_t", bp.cross_query_t), ("cross_out_t", bp.cross_out_t), ("down_t", bp.down_t)):
                w = kc(t)
                if self.PERM_ALL:
                    w = _mma_perm(w); self._keep.append(w)
                getattr(p, name)[j] = w.data_ptr()
        w0 = embed_proj[0].weight
        self.state_k = w0[:, self.H:].float().contiguous()                       # [256 out, 256 in] FP32
        self.wcat = torch.cat((corrector.input_hidden.weight, w0[:, : self.H]), 0).contiguous()  # [512, H] BF16
        self.ep2 = embed_proj[2].weight
        self.ccos, self.csin = plan.context_cos, plan.context_sin
        self._keep += [self.state_k, self.wcat, self.ep2, self.ccos, self.csin, corrector.output_norm.weight]
        p.norm_out = corrector.output_norm.weight.data_ptr(); p.state_t = self.state_k.data_ptr()
        p.ccos = self.ccos.data_ptr(); p.csin = self.csin.data_ptr(); p.ep2 = self.ep2.data_ptr()
        p.eps_blk = float(blocks[0].self_norm.eps); p.eps_out = float(corrector.output_norm.eps)
        p.S = self.S; p.abl = 0; p.mut = 0
        b, S = self.max_bs, self.S
        self.pre = torch.empty(b * S, 2 * WIDTH, dtype=torch.float32, device=dev)
        self.noise = torch.empty(b, S, POOL, dtype=torch.float32, device=dev)
        self.temps = torch.ones(b, dtype=torch.float32, device=dev)
        self.greedy = torch.ones(b, dtype=torch.uint8, device=dev)
        self.greedy_ones = torch.ones(b, dtype=torch.uint8, device=dev)  # v0.9: the all-greedy rows (never written after construction)
        self.valid = torch.zeros(b, WINDOW, dtype=torch.uint8, device=dev)
        self.picks = torch.empty(b, S, dtype=torch.int64, device=dev)
        self.q = torch.empty(b, S, POOL, dtype=torch.float32, device=dev)
        self.head_in = torch.empty(b, S, WIDTH, dtype=torch.float32, device=dev)
        self.prof = torch.zeros(b, 2, 12, dtype=torch.int64, device=dev)
        p.pre = self.pre.data_ptr(); p.noise = self.noise.data_ptr(); p.temps = self.temps.data_ptr(); p.greedy = self.greedy.data_ptr()
        p.valid = self.valid.data_ptr(); p.picks = self.picks.data_ptr(); p.q = self.q.data_ptr(); p.head_in = self.head_in.data_ptr()
        p.prof = self.prof.data_ptr()
        self.p = p
        self.calls = 0
        self.prepares = 0  # v0.28

    def pcount(self) -> list:
        """dv2 v0.34 (SGLANG_DV2_D1B_PCOUNT=1 builds; RIG ONLY): [slots whose pick == the uncorrected pick, slots, the same two over the
        predicted slots i < S - 1], summed over requests since construction (device counters, accumulated across graph replays). Host-syncs:
        call it only where the caller logs. [-1, -1, -1, -1] when the build does not count."""
        if not (hasattr(self.lib, "d1b_pcount") and int(self.lib.d1b_pcount()) in (1, 2)):
            return [-1, -1, -1, -1]
        return [int(x) for x in self.prof[:, 1, 0:4].sum(0).tolist()]

    @torch.no_grad()
    def prepare(self, hidden, sampling) -> None:
        """dv2 V2PORT v0.28 (SGLANG_DV2_PRE_FORK=1; RIG ONLY): propose()'s pre-rollout GEMM and Exp(1) noise draw, issued EARLY on the
        caller's current stream (the sampler runs this on a side branch beside the candidate pool, which these two do not read, and joins
        it before propose(prepared=True), which then skips them). The same kernels on the same inputs: bitwise. With CUDA-graph RNG the
        draw keeps its offset as long as no other draw of the graph moves between the two call sites (none does: the pool draws nothing)."""
        bs, S, H = hidden.shape
        if S != self.S or bs > self.max_bs:
            raise D1bDecline(f"{self.NAME} prepare outside its plan: S={S} bs={bs}")
        torch.mm(hidden.reshape(bs * S, H), self.wcat.T, out_dtype=torch.float32, out=self.pre[: bs * S])
        if sampling is not None:
            self.noise[:bs].exponential_()
        self.prepares += 1

    @torch.no_grad()
    def propose(self, *, hidden, anchors, context_kv, context_mask, token_inputs, embed_proj, unary_picks, unary_scores,
                candidate_ids=None, sampling=None, out_picks=None, out_q=None, prepared=False, row_lo=0, nrows=None, out_row_lo=None,
                ctx_local=False, pool_local=False):
        """row_lo / nrows (dv2 DV2R2.1 RSR, RIG ONLY): roll out only rows [row_lo, row_lo + nrows) of the batch (prepared=True required:
        the caller ran prepare() over ALL rows), reading every per-request input and writing picks / q / head_in at that row offset
        through offset base pointers (no copies). Returns the full-batch views; only the rows of this call were written.
        ctx_local (dv2 V2PORT v0.38 RSRW, RIG ONLY): context_kv / context_mask hold ONLY rows [row_lo, row_lo + nrows) (the RSR rank
        gathered just its chunk's windows), so their pointers start at row 0 of those tensors."""
        del embed_proj  # bound at construction
        bs, S, H = hidden.shape
        if nrows is None:
            row_lo, nrows = 0, bs
        packed = out_row_lo is not None  # DV2R2.1 RSR v1: outputs at out_row_lo of a caller buffer sized for this window only (the packed
        if not packed:                   # send buffer); else at row_lo of full-batch outputs. v0.31f: decided by the argument, not by
            out_row_lo = row_lo          # out_row_lo != row_lo (rank 0 has row_lo 0 = out_row_lo and wrote the module's own buffers)
        if row_lo < 0 or nrows < 1 or row_lo + nrows > bs or ((row_lo or nrows != bs) and not prepared):
            raise D1bDecline(f"{self.NAME} row window [{row_lo}, {row_lo + nrows}) outside the batch {bs} or not prepared")
        if ctx_local and (int(context_kv.shape[0]) != nrows or int(context_mask.shape[0]) != nrows):
            raise D1bDecline(f"{self.NAME} ctx_local wants {nrows} context rows, got {tuple(context_kv.shape)} / {tuple(context_mask.shape)}")
        crow, crows = (0, nrows) if ctx_local else (row_lo, bs)  # v0.38: the context's first row and row count
        if pool_local and (int(unary_scores.shape[0]) != nrows or int(candidate_ids.shape[0]) != nrows):  # v0.40 D2RS
            raise D1bDecline(f"{self.NAME} pool_local wants {nrows} pool rows, got {tuple(unary_scores.shape)} / {tuple(candidate_ids.shape)}")
        prow = 0 if pool_local else row_lo  # v0.40 D2RS: unary scores / candidate ids hold only rows [row_lo, row_lo + nrows)
        if S != self.S or bs > self.max_bs or unary_picks.shape[1] != 0 or candidate_ids is None:
            # process-uniform at construction; a runtime miss here is a bug, never a silent fallback
            raise D1bDecline(f"d1b call outside its plan: S={S} bs={bs} unary={unary_picks.shape[1]} pooled={candidate_ids is not None}")
        if not prepared:  # v0.28: prepared=True means prepare() already ran for this call and the caller joined its stream
            torch.mm(hidden.reshape(bs * S, H), self.wcat.T, out_dtype=torch.float32, out=self.pre[: bs * S])
        p = self.p
        # dv2 V2PORT v0.9 (D3a, LEDGER DV2-1123-d1bmt: these copies cost ~4.4 us a c1 call): the kernel reads the caller's mask, temperatures
        # and greedy mask in place when their layout is the kernel's (bool = uint8 bytes, FP32, contiguous rows), else the module copies them
        # as before. The same bytes either way (bitwise); the decision depends only on dtypes / layouts, which every rank shares. Inside a
        # captured graph these tensors are the graph's own (context_mask from the window gather) or the sampler's staged static buffers.
        direct = []
        if context_mask.dtype == torch.bool and context_mask.is_contiguous() and tuple(context_mask.shape) == (crows, WINDOW):
            p.valid = context_mask.data_ptr() + crow * WINDOW; direct.append(context_mask)
        else:
            self.valid[:crows].copy_(context_mask); p.valid = self.valid.data_ptr() + crow * WINDOW
        if sampling is not None:
            t, g = sampling.temperatures, sampling.greedy_mask
            if t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= bs:
                p.temps = t.data_ptr() + row_lo * 4; direct.append(t)
            else:
                self.temps[:bs].copy_(t); p.temps = self.temps.data_ptr() + row_lo * 4
            if g.dtype == torch.bool and g.is_contiguous() and g.numel() >= bs:
                p.greedy = g.data_ptr() + row_lo; direct.append(g)
            else:
                self.greedy[:bs].copy_(g); p.greedy = self.greedy.data_ptr() + row_lo
            if not prepared:
                self.noise[:bs].exponential_()
        else:
            p.temps = self.temps.data_ptr() + row_lo * 4; p.greedy = self.greedy_ones.data_ptr() + row_lo  # all-greedy rows: a constant buffer
        anchors = anchors.contiguous()
        cand = candidate_ids.contiguous()
        unary = unary_scores.to(torch.bfloat16).contiguous()
        ctx = context_kv.contiguous()
        self._call_keep = (anchors, cand, unary, ctx, *direct)  # alive until the next call (and inside a captured graph's pool)
        p.tok_table = token_inputs.data_ptr(); p.anchors = anchors.data_ptr() + row_lo * 8
        p.unary = unary.data_ptr() + prow * S * POOL * 2; p.cand = cand.data_ptr() + prow * POOL * 8
        p.ctx = ctx.data_ptr() + crow * ctx[0].numel() * ctx.element_size()
        p.pre = self.pre.data_ptr() + row_lo * S * 2 * WIDTH * 4; p.noise = self.noise.data_ptr() + row_lo * S * POOL * 4
        p.head_in = self.head_in.data_ptr() + row_lo * S * WIDTH * 4
        # dv2 D3e (tail): the kernel writes picks / q straight into the caller's output buffers when their layout is the kernel's
        # ([B, S] int64 / [B, S, POOL] FP32 rows, contiguous): the same values at another address (the kernel only writes them), so the
        # sampler's two copies after the rollout go away. Else the module's own buffers, as before.
        picks_t, q_t = self.picks, self.q
        ob = out_row_lo + nrows if packed else bs  # rows the caller's outputs must hold (RSR v1: the packed send buffer)
        if out_picks is not None and out_picks.dtype == torch.int64 and out_picks.is_contiguous() and out_picks.numel() >= ob * S:
            picks_t = out_picks.view(-1)[: ob * S].view(ob, S)
        if (out_q is not None and sampling is not None and out_q.dtype == torch.float32 and out_q.is_contiguous()
                and out_q.numel() >= ob * S * POOL):  # fmt: skip
            q_t = out_q.view(-1)[: ob * S * POOL].view(ob, S, POOL)
        if packed and (picks_t is self.picks or (sampling is not None and q_t is self.q)):
            raise D1bDecline(f"{self.NAME} out_row_lo needs caller-owned out_picks / out_q")
        p.picks = picks_t.data_ptr() + out_row_lo * S * 8; p.q = q_t.data_ptr() + out_row_lo * S * POOL * 4
        rc = self.lib.d1b_launch(ctypes.byref(p), nrows, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"{self.NAME} d1b_launch rc={rc}")
        self.calls += 1
        return picks_t[:bs], (q_t[:bs] if sampling is not None else None)


def dv2_rsr_stride(chunk: int, slots: int, pool: int, ids: bool = False) -> int:
    """dv2 V2PORT v0.37: bytes a rank in RSR's fused gather for a chunk of `chunk` requests: picks [chunk, slots] int64 + q [chunk, slots,
    pool] FP32, rounded UP to 16 bytes. The multimem all-gather moves BF16 rows in 8-element (16-byte) units (all_gather_inner asserts it):
    41,000 bytes a request at K 5 / pool 2048 is 8-aligned only for even chunks (m2d rsrmm smoke: chunk 5 -> 102,500 halves, assert).
    The pad bytes are sent and never read. ids (dv2 V2PORT v0.40 D2RS): the slot also carries the chunk's pool ids [chunk, pool] int64 after q
    (the request-sharded pool leaves each rank with its own rows' ids only; the accept needs every row's)."""
    return -(-(chunk * slots * (8 + 4 * pool) + (chunk * pool * 8 if ids else 0)) // 16) * 16


def dv2_rsr_rollout(*, mods: dict, tier_of, gather, tp: int, rank: int, bs: int, kw: dict, sampling, picks_buf, q_buf,
                    row_shift: int = 0, send_buf=None, recv_buf=None, fused_mut: int = 0, ctx_local: bool = False, prepared: bool = False,
                    pool_local: bool = False, outs=None, glue_mut: int = 0):
    """dv2 V2PORT v0.31 (SGLANG_DV2_RSR=1; RIG ONLY; DESIGN_D1 s38): the request-sharded rollout. Rank `rank` rolls out only its
    contiguous chunk of ceil(bs / tp) requests with the CHUNK's tier, then ONE all-gather (gather(out, inp) = all_gather_into_tensor)
    of picks [chunk, S] and q [chunk, S, K] puts every rank's rows in rank-major = row order. Bitwise to the same-tier rollout of the
    whole batch: prepare() (the pre-rollout GEMM over ALL rows, the same M, and the Exp(1) draw over ALL rows, the same RNG numel) runs
    on every rank, and the kernel reads / writes its rows through offset base pointers. Every input of the decision (bs, tp, the engaged
    modules) is rank-uniform, and every rank issues the same gathers (a rank with no rows still contributes its padded slot).
    row_shift != 0 is a TEST-ONLY mutant (the rank reads the wrong rows). Returns (picks [bs, S], q [bs, S, K] or None, tier).
    v0.44 RSR_GLUE (outs = (out_picks flat int64, out_q [R, S, K] FP32, out_cand [R, S, K] int64 or None), R >= tp x chunk rows; fused path
    only): the gathered slots are copied ONCE straight into the caller's static outputs (all tp x chunk rows, pad rows included) instead of
    a reshape copy here plus the sampler hook's copy; with pool_local the ids are written expanded over the S slots (the hook's candidate
    layout) and the return gains (ids view [bs, K], candidates [bs, S, K]). Same bytes (bitwise class). glue_mut: TEST ONLY (ranks rolled)."""
    chunk = -(-bs // tp)
    lo = rank * chunk
    n = max(0, min(chunk, bs - lo))
    tier = tier_of(chunk)
    mod = mods[tier]
    if not prepared:  # v0.39 (SGLANG_DV2_RSR_PREFORK): prepared=True means the caller ran mod.prepare() on a side stream and joined it
        mod.prepare(kw["hidden"], sampling)
    if send_buf is not None and sampling is not None and row_shift == 0:
        # v0.31c FUSED gather (one collective): this rank's picks [chunk, S] int64 then q [chunk, S, K] FP32 packed in send_buf (the kernel
        # writes its rows there: out_row_lo 0), ONE all-gather into recv_buf [tp, SB] bytes, then rank-major reshapes (rows r chunk .. of
        # rank r = global row order; one copy each). Same bytes as the two-gather form.
        S = kw["hidden"].shape[1]
        K = q_buf.shape[-1]
        pb, qb = chunk * S * 8, chunk * S * K * 4
        st = dv2_rsr_stride(chunk, S, K, ids=pool_local)  # v0.37: a rank's slot, 16-byte aligned (pb + qb (+ ib) rounded up)
        ib = chunk * K * 8 if pool_local else 0  # v0.40 D2RS: the chunk's pool ids [chunk, K] int64 after q (global_c wrote them there)
        sb = send_buf[:st]
        sp = sb[:pb].view(torch.int64).view(chunk, S)
        sq = sb[pb:pb + qb].view(torch.float32).view(chunk, S, K)  # v0.37b: the slot carries pad bytes after q
        if n > 0:
            mod.propose(**kw, sampling=sampling, out_picks=sp, out_q=sq, prepared=True, row_lo=lo, nrows=n, out_row_lo=0,
                        ctx_local=ctx_local, pool_local=pool_local)  # v0.38: kw's context holds only this rank's rows when ctx_local
        rb = recv_buf[: tp * st]
        res = gather(rb, sb)
        if res is not None:  # v0.33 (SGLANG_DV2_RSR_MM): the multimem gather returns its symmetric view, rank-major = the NCCL layout;
            rb = res.reshape(-1)[: tp * st]  # read below (the picks / q reshapes copy it) before the next call on this stream
        rv = rb.view(tp, st)
        if fused_mut:  # TEST-ONLY mutant: read the ranks' slots in reverse order
            rv = rv.flip(0)
        elif outs is not None:  # v0.44 RSR_GLUE: one copy of every gathered row into the caller's static outputs
            R = tp * chunk
            op, oq, oc = outs
            if op.numel() < R * S or oq.shape[0] < R or tuple(oq.shape[1:]) != (S, K) or not oq.is_contiguous() or \
                    (pool_local and (oc is None or oc.shape[0] < R or tuple(oc.shape[1:]) != (S, K) or not oc.is_contiguous())):
                raise RuntimeError(f"dv2 RSR_GLUE: static outputs too small for {tp} x {chunk} rows (S {S} K {K})")  # sized at init
            if glue_mut:  # TEST ONLY: every rank's slot read from the next rank
                rv = rv.roll(1, 0)
            op[: R * S].view(tp, chunk, S).copy_(rv[:, :pb].view(torch.int64).view(tp, chunk, S))
            oq[:R].view(tp, chunk, S, K).copy_(rv[:, pb:pb + qb].view(torch.float32).view(tp, chunk, S, K))
            picks, q = op[: bs * S].view(bs, S), oq[:bs]
            if pool_local:
                oc[:R].view(tp, chunk, S, K).copy_(rv[:, pb + qb:pb + qb + ib].view(torch.int64).view(tp, chunk, 1, K).expand(tp, chunk, S, K))
                return picks, q, tier, oc[:bs, 0], oc[:bs]
            return picks, q, tier
        picks = rv[:, :pb].view(torch.int64).reshape(tp * chunk, S)[:bs]  # rank-strided -> contiguous (a small copy)
        q = rv[:, pb:pb + qb].view(torch.float32).reshape(tp * chunk, S, K)[:bs]  # one copy of the gathered q (the hook copies it again)
        if pool_local:  # v0.40 D2RS: every row's pool ids, gathered with picks / q (one copy)
            ids = rv[:, pb + qb:pb + qb + ib].view(torch.int64).reshape(tp * chunk, K)[:bs]
            return picks, q, tier, ids
        return picks, q, tier
    if ctx_local or pool_local:
        raise D1bDecline("RSRW (ctx_local) / D2RS (pool_local) need the fused gather path")  # v0.38: the two-gather / mutant path reads full contexts
    if n > 0:
        lo_r = min(max(lo + row_shift, 0), bs - n)
        mod.propose(**kw, sampling=sampling, out_picks=picks_buf, out_q=q_buf, prepared=True, row_lo=lo_r, nrows=n)
        if lo_r != lo:  # TEST-ONLY mutant: move the shifted rows to this rank's slot so the gather carries them
            picks_buf[lo:lo + n].copy_(picks_buf[lo_r:lo_r + n].clone())
            if sampling is not None:
                q_buf[lo:lo + n].copy_(q_buf[lo_r:lo_r + n].clone())
    S = kw["hidden"].shape[1]
    gather(picks_buf.view(-1)[: tp * chunk * S], picks_buf.view(-1)[lo * S:(lo + chunk) * S])
    if sampling is not None:
        K = q_buf.shape[-1]
        gather(q_buf.view(-1)[: tp * chunk * S * K], q_buf.view(-1)[lo * S * K:(lo + chunk) * S * K])
    return picks_buf[:bs], (q_buf[:bs] if sampling is not None else None), tier
