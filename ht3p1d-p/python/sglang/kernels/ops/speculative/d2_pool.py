"""dv2 D2: the v2 Domino corrector's block-shared candidate pool on the vocab-sharded head, as two cluster kernels (d2_pool.cu v3: 8 CTAs
a request each) and ONE all-gather, for the CorrectorDraftSampler.

Replaces ``corrector_unary_scores``'s pooled paths on the served TP16 form (upstream: the full-vocab all-gather + top-2048 at batch 1 in a
graph, or local top-2048 + 2 all-gathers + global top-2048 + an all-reduce at batch > 1):
  local kernel  : this rank's [B, S, 10240] BF16 logits -> amax over the S corrected slots -> its 2048 best -> one [B, 36 KB] buffer
                  (16 B records: S <= 7 BF16 scores + the column, and the 16-bit order keys; S = 8 keeps the column apart, 40 KB);
  all-gather    : tp_group.all_gather_into_tensor of that buffer (uint8);
  global kernel : the 16 x 2048 candidates -> the 2048 best -> candidate ids [B, 2048] int64 and scores [B, S, 2048] BF16.
Set rule: the 2048 largest slot-amax logits, ties at the 2048th value by smallest token id (exact; the two stages agree because an
element dropped locally has 2048 local elements that beat it). Order: [above the threshold, ascending id][at it, ascending id]. Scores
are copied, never recomputed (bitwise). Unit: kit d2v2 (stable-sort reference, mutants).
Declines (process-uniform inputs only: config + shapes) unless TP 4 / 8 / 16 over a 163,840 vocabulary (163840 / TP columns a shard at
rank * shard), pool 2048, no uncorrected prefix slots, 3-8 corrected slots (v3e; 7 or 8 before DV2R1.14), compute capability 10.7. Lane dv2, 11-22; VR200 internal.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import torch
import torch.nn.functional as F

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2_pool.cu")
VOCAB, POOL, TPS = 163840, 2048, (4, 8, 16)


class D2Decline(RuntimeError):
    """The served head / pool does not match the kernels' shapes (or the device / toolchain cannot build them)."""


_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D2Decline("d2 needs compute capability 10.7")
    src = open(_SRC, "rb").read()
    tag = hashlib.md5(src).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd2pool_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D2Decline("d2 build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    vp, ci, cll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    lib.d2v3_local.argtypes = [ci, ci, vp, cll, ci, ci, vp, ci, vp, ci, ci]
    lib.d2v3_global.argtypes = [ci, ci, vp, ci, ci, vp, vp, vp, ci, ci]
    for f in (lib.d2v3_local, lib.d2v3_global, lib.d2v2_rank_bytes, lib.d2v2_ids_int64, lib.d2v3_version):
        f.restype = ci
    if int(lib.d2v2_ids_int64()) != 1 or int(lib.d2v3_version()) != 4:  # v3e: SL 3..8
        raise D2Decline("d2 kernel build is not the int64-id cluster (v3) build")
    _LIB = lib
    return lib


def _smallm_nopdl(hidden: torch.Tensor, weight: torch.Tensor):
    """dv2 D2c: logits = hidden @ weight^T on the small-M LM-head route the SGLANG_OPT_K31_LMHEAD_SMALLM spec gives for (N, K, M), launched
    WITHOUT PDL for warp split-K routes (kit d2sm run 4, 1 GPU, graph of 20 back-to-back calls at M 7: the form without PDL measured
    fastest, ahead of the PDL form and cuBLAS; the served verify head runs no-PDL too, SGLANG_OPT_K31_LMHEAD_VERIFY_NOPDL). TGV routes go through
    maybe_lmhead_smallm unchanged. None when no route covers the call (the caller keeps F.linear). Same kernel math as the PDL form."""
    from sglang.srt.layers import k31_lmhead_smallm as sm

    routes = sm._routes().get((int(weight.shape[0]), int(weight.shape[1])), [])
    m = int(hidden.shape[0])
    route = next((r for r in routes if r[0] <= m <= r[1]), None)
    if route is None or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or hidden.stride(-1) != 1 or weight.stride(-1) != 1:
        return None
    if route[2] != "wsk":
        return sm.maybe_lmhead_smallm(hidden, weight)
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import WarpSplitKTactic, run_warp_splitk_dense

    out = torch.empty((m, int(weight.shape[0])), dtype=torch.bfloat16, device=hidden.device)
    return run_warp_splitk_dense(hidden, weight.T, out, False, WarpSplitKTactic(*route[3]), None)


class D2Pool:
    """Buffers and launches for one slot count; ``scores`` matches corrector_unary_scores's pooled return on the served shapes."""

    def __init__(self, *, lm_head, tp_group, vocab_size: int, num_slots: int, num_unary_slots: int, candidate_pool_size: int, max_bs: int):
        shard = getattr(lm_head, "shard_indices", None)
        world = int(getattr(tp_group, "world_size", 1)) if tp_group is not None else 1
        rank = int(getattr(tp_group, "rank_in_group", 0)) if tp_group is not None else 0
        bad = []
        if world not in TPS:
            bad.append(f"tp={world}")
        sh = VOCAB // max(world, 1)
        if shard is None:
            bad.append("no shard_indices")
        else:
            if int(shard.num_org_elements) != sh or int(shard.num_org_elements_padded) != sh:
                bad.append(f"shard={int(shard.num_org_elements)}/{int(shard.num_org_elements_padded)}")
            if int(shard.org_vocab_start_index) != rank * sh:
                bad.append(f"start={int(shard.org_vocab_start_index)}")
        if int(vocab_size) != VOCAB:
            bad.append(f"vocab={vocab_size}")
        if int(candidate_pool_size) != POOL:
            bad.append(f"pool={candidate_pool_size}")
        if int(num_unary_slots) != 0:
            bad.append(f"unary={num_unary_slots}")
        corrected = int(num_slots) - int(num_unary_slots)
        if corrected not in (3, 4, 5, 6, 7, 8):  # v3e (DV2R1.14): K 3-8; the kernels' SL 3-6 instances share the SL 7 record layout
            bad.append(f"corrected={corrected}")
        if bad:
            raise D2Decline("d2 shape decline: " + ", ".join(bad))
        self.lib = _lib()
        self.lm_head, self.tp_group, self.S, self.max_bs = lm_head, tp_group, corrected, int(max_bs)
        self.tp, self.shard = world, sh
        dev = lm_head.weight.device
        self.weight = lm_head.weight[:sh]
        self.RB = int(self.lib.d2v2_rank_bytes(self.S))
        self.lbuf = torch.empty(self.max_bs * self.RB, dtype=torch.uint8, device=dev)
        self.gbuf = torch.empty(world * self.max_bs * self.RB, dtype=torch.uint8, device=dev)
        self.ids = torch.empty(self.max_bs, POOL, dtype=torch.int64, device=dev)
        self.sc = torch.empty(self.max_bs, self.S, POOL, dtype=torch.bfloat16, device=dev)
        self.calls = 0
        # dv2 V2PORT v0.40 D2RS (scores_rs): the all-to-all receive buffer [tp][ceil(max_bs / tp)][RB] (RSR's chunk rows from every rank)
        self.abuf = torch.empty(world * (-(-self.max_bs // max(world, 1))) * self.RB, dtype=torch.uint8, device=dev)
        self.rs_calls = 0
        self.rs_push, self.rs_push_calls, self.rs_push_state = None, 0, "off"  # dv2 v0.41 (enable_rs_push)
        self.mut = 0  # unit only: a planted kernel mutant (1: ties from the end, 2: one tie short); 0 in serving
        # dv2 D2b (SGLANG_DV2_D2_MM=1, enable_gather): the all-gather on the served multimem gather instead of the NCCL ring
        self.vpg, self.mm_max_b, self.mm_calls, self.mm_state = None, 0, 0, "off"
        # dv2 D2b-S (SGLANG_DV2_D2_MM_SKIP_ENTRY=1, with SGLANG_DV2_D2_MM=1): the gather without its entry barrier, as the served logits gatherer
        # runs (SGLANG_OPT_K31_VP_GATHER_SKIP_ENTRY; all_gather_inner skip_entry_sync=True). Safe only while a cross-rank sync orders every
        # rank's global_c read of call i before any rank's stores of call i + 1: in serving the draft graph's tail join, then the verify
        # forward's TP all-reduces sit between two d2 calls (stream order on each rank + the collective's arrival on every rank).
        self.mm_skip_entry = os.environ.get("SGLANG_DV2_D2_MM_SKIP_ENTRY", "0") == "1"
        # dv2 D2c (SGLANG_DV2_D2_SMALLM=1): the pool-score GEMM [B * S, 7168] x [10240, 7168]^T on the tree's small-M LM-head route
        # (_smallm_nopdl: the served v1 draft head's SGLANG_OPT_K31_LMHEAD_SMALLM spec and kernel, launched without PDL) instead of
        # cuBLAS split-K + reduce (nvjet 15.1 + reduce 4.0 us in a c1 trace); row counts the spec does not cover keep F.linear.
        # Reorder class (FP32 accumulation in another order): gated by kit d2sm. Each rank scores its own shard, so no vote is needed.
        self.smallm = os.environ.get("SGLANG_DV2_D2_SMALLM", "0") == "1"
        self.smallm_calls = 0

    def enable_gather(self, max_b: int, vote) -> str:
        """dv2 D2b: move the pool all-gather (B x 36 KB a rank; NCCL ring LL in the TP16 c1 trace) onto the served multimem
        gather (device_communicators/triton_symm_mem_ag.py: MultimemAllGatherer's guards + eager probe build the symmetric buffer,
        all_gather_inner moves the bytes; both called unmodified, as vocab_parallel_accept.build_vp_payload_gather does: the stock torch
        symm_mem barrier + multimem.st, kernel-sync-audit R3 bucket 2 by precedent, as the served verify-logits / context-fc gathers).
        The B x 36 KB buffer goes as ONE row of B * RB / 2 BF16 halves (a dtype view, no arithmetic), so the gathered bytes are rank-major
        [rank][B][RB], the NCCL layout global_c reads: the same bytes. The entry barrier stays on (each rank's stores wait until every rank
        has launched this call, i.e. finished reading the previous call's view on the same stream). Collective: every rank, eagerly
        (outside graph capture), after the d2 engage vote; ``vote`` (flag tensor -> MIN over the TP group) makes the path rank-uniform.
        B above max_b (the symmetric buffer's size) keeps NCCL."""
        from sglang.srt.distributed.device_communicators import triton_symm_mem_ag as ag

        mb = max(0, min(int(max_b), self.max_bs))
        if mb == 0 or self.RB % 16 or self.tp_group is None or int(self.tp_group.world_size) <= 1:
            self.mm_state = "off (max_b 0 or TP 1)"
            return self.mm_state
        width = mb * self.RB // 2  # BF16 halves a rank
        state = None
        g = ag.MultimemAllGatherer(1, enabled=True, skip_entry_sync=False)
        if g._state is not None:
            g(torch.zeros((1, width), dtype=torch.bfloat16, device=self.lbuf.device))  # eager probe: allocate + rendezvous
            if isinstance(g._state, ag.MultimemAllGatherState):
                state = g._state
        ok = state is not None and state.max_token_num >= 1 and width * state.world_size <= state.hidden_dim
        flag = vote(torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.lbuf.device))
        if int(flag.item()) == 1:
            self.vpg, self.mm_max_b, self._ag_inner = state, mb, ag.all_gather_inner
            self.mm_state = (f"ENGAGED (multimem{', no entry barrier' if self.mm_skip_entry else ''}, B <= {mb}, "
                             f"{self.tp * mb * self.RB / 2**20:.1f} MB symmetric)")
        else:
            self.mm_state = "DECLINED (" + ("this rank has no multimem state" if not ok else "another rank declined") + ")"
        return self.mm_state

    def enable_rs_push(self, cmax: int, vote) -> str:
        """dv2 V2PORT v0.41 (SGLANG_DV2_D2RS_PUSH=1, with D2RS): scores_rs's all-to-all as a symmetric-memory push (dv2_a2a.A2APush: the stock
        symm-mem barrier, unicast st.relaxed.sys to the owner's buffer) instead of NCCL all_to_all_single (20.2 us a call at TP4 B 16, RSRX
        trace). Collective (every rank, eagerly, outside capture); ``vote`` (flag -> MIN over the TP group) keeps the path rank-uniform."""
        ok, err = True, ""
        try:
            from sglang.kernels.ops.speculative.dv2_a2a import A2APush

            push = A2APush(self.tp_group.device_group, int(self.tp_group.rank_in_group), self.tp, self.tp * int(cmax) * self.RB, self.lbuf.device)
        except Exception as e:  # noqa: BLE001  any rank failing declines on every rank (the vote)
            ok, err, push = False, f"{type(e).__name__}: {e}"[:160], None
        flag = vote(torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.lbuf.device))
        if int(flag.item()) == 1:
            self.rs_push = push
            self.rs_push_state = (f"ENGAGED ({self.tp * int(cmax) * self.RB / 2**20:.1f} MB symmetric, entry barrier on, "
                                  f"barrier module {push.ag_file} md5 {push.ag_md5})")  # v0.42 REVIEW_A2A C3
        else:
            self.rs_push_state = "DECLINED (" + (err or "another rank declined") + ")"
        return self.rs_push_state

    def scores_rs(self, hidden: torch.Tensor, *, chunk: int, rank: int, after_gemm=None, ids_out=None, mut_owner: int = 0):
        """dv2 V2PORT v0.40 (SGLANG_DV2_D2RS=1, with RSR on the fused gather; RIG ONLY): the request-sharded pool. Every rank selects its
        shard's local top-2048 for ALL B requests (the GEMM + local_c of scores()), then ONE all-to-all sends request b's list only to the rank
        that rolls b out under RSR (owner = b // chunk, rows [r chunk, r chunk + n_r)) instead of the all-gather to every rank, and the owner
        runs global_c over its n rows only (the received layout [source rank][row][RB] is the gathered one with B = n). So the owner's ids /
        scores equal the full path's rows [rank chunk, rank chunk + n) bit for bit (the same records, the same kernel and tie order). Split
        sizes come from B, chunk and TP (rank-uniform; a rank with n = 0 receives nothing and skips global_c). ids_out: an int64 [n, 2048]
        view global_c writes the ids to (RSR's fused send slot), so they travel with picks / q. Returns (unary picks [n, 0], scores
        [n, S, 2048], ids [n, 2048]). mut_owner (TEST ONLY): +1 shifts every request's owner by one rank."""
        B, S = int(hidden.shape[0]), int(hidden.shape[1])
        if S != self.S or B > self.max_bs or chunk * self.tp < B or chunk < 1:
            raise D2Decline(f"d2 rs call shape B={B} S={S} chunk={chunk}")
        sh, tp = self.shard, self.tp
        h2 = hidden.reshape(B * S, -1)
        local = None
        if self.smallm:
            local = _smallm_nopdl(h2, self.weight)
            self.smallm_calls += local is not None
        if local is None:
            local = F.linear(h2, self.weight)
        local = local.view(B, S, sh)
        if after_gemm is not None:
            after_gemm()
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        lb = self.lbuf[: B * self.RB]
        rc = self.lib.d2v3_local(S, tp, ctypes.c_void_p(local.data_ptr()), S * sh, sh, sh, ctypes.c_void_p(lb.data_ptr()), B, st, 0, self.mut)
        if rc != 0:
            raise RuntimeError(f"d2 local launch rc {rc}")
        ns = [max(0, min(chunk, B - r * chunk)) for r in range(tp)]
        if mut_owner:  # TEST ONLY: rows sent to the wrong owner (sizes rotated with them, so the collective still matches)
            ns = ns[-mut_owner:] + ns[:-mut_owner]
        n = ns[rank]
        if self.rs_push is not None:  # v0.41: the symmetric-memory push (owner layout [source rank][n][RB], as the NCCL output)
            n = max(0, min(chunk, B - rank * chunk))
            # REVIEW_A2A C4: never pass skip_entry here: global_c reads this buffer with __ldg, safe only while the push's entry barrier
            # keeps every peer from storing call i + 1 rows before this rank's call-i global_c has run (E7).
            out = self.rs_push.push(lb, B, chunk, n, self.RB, mut_owner=mut_owner)
            self.rs_push_calls += 1
        else:
            out = self.abuf[: tp * n * self.RB]
            torch.distributed.all_to_all_single(out, lb, output_split_sizes=[n * self.RB] * tp, input_split_sizes=[m * self.RB for m in ns],
                                                group=self.tp_group.device_group)
        ids = ids_out if ids_out is not None else self.ids[:n]
        sc = self.sc[:n]
        if n > 0:
            if not (ids.dtype == torch.int64 and ids.is_contiguous() and tuple(ids.shape) == (n, POOL)):
                raise D2Decline(f"d2 rs ids_out {tuple(ids.shape)} {ids.dtype}")
            rc = self.lib.d2v3_global(S, tp, ctypes.c_void_p(out.data_ptr()), n, sh, ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(sc.data_ptr()), st, 0, self.mut)
            if rc != 0:
                raise RuntimeError(f"d2 rs global launch rc {rc}")
        self.rs_calls += 1
        return ids.new_zeros((n, 0)), sc, ids

    def scores(self, hidden: torch.Tensor, after_gemm=None):
        """hidden [B, S, H] -> (unary picks [B, 0] int64, scores [B, S, 2048] BF16, candidate ids [B, 2048] int64).
        after_gemm (v0.28, SGLANG_DV2_PRE_FORK): called once right after the shard logits GEMM, before the local select (the sampler forks
        the rollout's prepare() there, so it runs beside the select / all-gather / global select and after the LM-head weights streamed)."""
        B, S = int(hidden.shape[0]), int(hidden.shape[1])
        if S != self.S or B > self.max_bs:
            raise D2Decline(f"d2 call shape B={B} S={S}")  # process-uniform: the batch shape is the same on every rank
        sh, tp = self.shard, self.tp
        h2 = hidden.reshape(B * S, -1)
        local = None
        if self.smallm:
            local = _smallm_nopdl(h2, self.weight)
            self.smallm_calls += local is not None
        if local is None:
            local = F.linear(h2, self.weight)
        local = local.view(B, S, sh)
        if after_gemm is not None:
            after_gemm()
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        lb = self.lbuf[: B * self.RB]
        rc = self.lib.d2v3_local(S, tp, ctypes.c_void_p(local.data_ptr()), S * sh, sh, sh, ctypes.c_void_p(lb.data_ptr()), B, st, 0, self.mut)
        if rc != 0:
            raise RuntimeError(f"d2 local launch rc {rc}")
        if self.vpg is not None and B <= self.mm_max_b:  # dv2 D2b: B is rank-uniform, the engagement voted
            half = lb.view(torch.bfloat16).view(1, -1)
            out = self._ag_inner(self.vpg, half, tp_hidden_dim=half.shape[1] * tp, skip_entry_sync=self.mm_skip_entry, safe=False)
            gb = out.view(torch.uint8)  # [1, tp * B * RB] rank-major bytes, a view into the symmetric buffer until the next call
            self.mm_calls += 1
        else:
            gb = self.gbuf[: tp * B * self.RB]
            self.tp_group.all_gather_into_tensor(gb, lb)
        ids, sc = self.ids[:B], self.sc[:B]
        rc = self.lib.d2v3_global(S, tp, ctypes.c_void_p(gb.data_ptr()), B, sh, ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(sc.data_ptr()), st, 0, self.mut)
        if rc != 0:
            raise RuntimeError(f"d2 global launch rc {rc}")
        self.calls += 1
        return ids.new_zeros((B, 0)), sc, ids
