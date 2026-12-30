"""Record K3.1 DFlash decode graphs after KV sizing, before the first request."""

import logging
import os
import time
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist

from sglang.kernels.ops.speculative import dv2_svport_graph as svport
from sglang.kernels.ops.speculative import dv2_svport_wire as wire
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative import dv2_auxearly as aux
from sglang.srt.speculative.dflash_worker_v2 import _commit_accept
from sglang.srt.speculative.spec_utils import draft_tp_context

logger = logging.getLogger(__name__)


@contextmanager
def _agree(kind):
    # Exchange host metadata before any size-dependent collective. Every rank
    # sees the same first failure, including failures in other shard groups.
    plan = {}
    error = None
    try:
        yield plan
    except Exception as exc:
        error = f"{kind} {exc}".replace("\n", " ")
    rows = get_parallel().world_group.all_gather_object((error, plan))
    for rank, (error, _) in enumerate(rows):
        if error:
            raise RuntimeError(f"K31 PRECAPTURE failed rank={rank} {error}")
    for rank, (_, plan) in enumerate(rows):
        for peer in plan.get("ranks", (0,)):
            ref = rows[peer][1]
            if plan != ref:
                key = next(k for k in plan if plan[k] != ref[k])
                raise RuntimeError(
                    f"K31 PRECAPTURE failed {kind} {key} mismatch "
                    f"rank={rank} {plan[key]} vs rank={peer} {ref[key]}"
                )


class _Check:
    def __init__(self, device):
        self.comparisons = self.nbytes = 0
        self.different = torch.zeros((), dtype=torch.int64, device=device)

    @staticmethod
    @contextmanager
    def saved(*buffers):
        copies = [t.clone() for t in buffers]

        @torch.inference_mode()
        def restore():
            for dst, src in zip(buffers, copies):
                dst.copy_(src)

        try:
            yield restore
        finally:
            restore()

    def compare(self, actual, expected):
        self.comparisons += 1
        for a, b in zip(actual, expected, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype
            self.nbytes += a.nbytes
            self.different += torch.count_nonzero(
                a.reshape(-1).contiguous().view(torch.uint8) != b.reshape(-1).contiguous().view(torch.uint8)
            )


def _auxearly(w, outputs, check):
    block = w.block_size
    zeros = torch.zeros(outputs[0][0] * block, dtype=torch.int64, device=w.device)
    commit = torch.zeros(outputs[0][0], dtype=torch.int32, device=w.device)
    entries = aux._entries(w)["entries"]
    # A peer may raise the DP maximum. Cover every prefix of each hidden width.
    with check.saved(w.corrector_context.kv[:1]) if check else nullcontext():
        for size, out in outputs:
            hidden = out.hidden_states[:size * block]
            if hidden.dim() != 2:
                hidden = hidden.view(size * block, -1)
            entry = entries.get((tuple(hidden.shape), (size, block)))
            if entry is not None:
                if not aux._direct_ok(entry, hidden):
                    logger.warning("DV2_AUXEARLY bs=%d alternate hidden address requires a copy", size)
                continue
            with check.saved(hidden) if check else nullcontext():
                with torch.inference_mode():
                    hidden.zero_()
                for bs in range(size, 0, -1):
                    rows = bs * block
                    loc = zeros[:rows]
                    # Zero commits mask KV stores. Corrector location 0 is the sink.
                    if not aux.run_b(w, hidden[:rows], loc, loc, loc.view(bs, block), commit[:bs], loc,
                                     precapture=True, check=check):
                        raise RuntimeError(f"DV2_AUXEARLY declined precapture at bs={bs}")
                    w._join_aux()
    return 2 * len(entries)


@torch.inference_mode()
def _check_sampler(w, bs, check, group, lam):
    st, (_, outputs) = w._k31_svport[bs]
    s = st.static
    shard, tokens, ids, q = (s[k] for k in ("shard", "cand", "cids", "q"))
    vocab = w._target_logits_processor.vocab_size
    width, pool = shard.shape[1], ids.shape[-1]
    # Same proposals on all shard ranks, independent of each rank's default RNG.
    gen = torch.Generator(device=w.device).manual_seed(bs)
    with check.saved(s["temps"], *st.ubuf, *outputs):
        for trial in range(3):
            temps = torch.empty_like(s["temps"]).uniform_(0.6, 1.4, generator=gen)
            base = torch.randint(vocab, (bs, 1), device=w.device, generator=gen)
            candidates = (base + torch.arange(pool, device=w.device)) % vocab
            if ids.stride(1) == 0:
                ids[:, 0].copy_(candidates)
            else:
                ids.copy_(candidates[:, None])
            q.uniform_(0.01, 1, generator=gen)
            q.div_(q.sum(-1, keepdim=True))
            picks = torch.randint(pool, tokens.shape, device=w.device, generator=gen)
            tokens.copy_(candidates.gather(1, picks))
            shard.normal_()
            # Exercise early rejection, partial acceptance and a long accepted prefix.
            cols = tokens[:, 1:] - group.rank_in_group * width
            rows = torch.arange(bs * w.block_size, device=w.device).view_as(tokens)[:, :-1]
            keep = (cols >= 0) & (cols < width) & (rows % w.block_size < trial * 3)
            cols.clamp_(0, width - 1)
            shard[rows, cols] = torch.where(keep, 24.0, shard[rows, cols])

            # Fence peer writes around the snapshot and restore. Eager and
            # replay must start with identical mailbox contents and epoch.
            with check.saved(lam.buf, lam.ep), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                dist.barrier(group=group.device_group)
                uniforms = tuple(torch.rand_like(t) for t in st.ubuf)
                eager = svport._eager(w, shard, temps, tokens, ids, q, True, _commit_accept, uniforms)
                mailbox, epoch = lam.buf.clone(), lam.ep.clone()
                dist.barrier(group=group.device_group)
            dist.barrier(group=group.device_group)
            actual = svport.run(w, shard=shard, temperatures=temps, candidates=tokens,
                                candidate_ids=ids, q_rows=q, commit=True, commit_fn=_commit_accept)
            check.compare((*actual, *outputs, *st.ubuf, s["temps"], lam.buf, lam.ep),
                          (*eager, *eager, *uniforms, temps, mailbox, epoch))
        dist.barrier(group=group.device_group)


def _svport(w, outputs, check):
    size, block = w.model_runner.max_running_requests, w.block_size
    with _agree("DV2_SVPORT") as plan:
        if not wire.LAM:
            raise RuntimeError("SVLAM disabled")
        if not (
            w._draft_sampler is not None and w._block_verification and wire._fuse_ok(w)
            and wire.decision_uniform(w) and wire.UNIFORMS_IN and not wire._STATE["check_left"]
        ):
            raise RuntimeError("missing fused sampler with uniform commit")
        group = wire._group(w)
        lp = w._target_logits_processor
        shard = outputs[0][1].next_token_logits
        for bucket, out in outputs:
            t = out.next_token_logits
            if (
                t is None or not lp.is_deferred_shard(t)
                or t.shape != (bucket * block, shard.shape[1]) or t.dtype != shard.dtype
            ):
                raise RuntimeError(f"missing deferred verify shard at bs={bucket}")
            if t.data_ptr() != shard.data_ptr() or t.stride() != shard.stride():
                logger.info("DV2_SVPORT bucket=%d uses a shard copy", bucket)
        shard = shard[:size * block]
        w._ensure_draft_block_buffers(size)
        tokens = w._draft_block_tokens_buf[:size]
        ids, q = w._draft_sampler.candidate_out[:size], w._draft_sampler.q_out[:size]
        pool = ids.shape[-1]
        if (
            tokens.shape != (size, block) or tokens.stride(1) != 1 or block < 3
            or ids.shape != (size, block - 1, pool) or q.shape != ids.shape
            or pool == 0 or pool & (pool - 1)
        ):
            raise RuntimeError(f"invalid sampler capacity or shape at bs={size}")
        inputs = tuple((tuple(t.shape), t.dtype, t.stride()) for t in (shard, tokens, ids, q))
        plan.update(ranks=tuple(group.ranks), cached=id(group) in wire._LAM, shared_pool=svport.SHARED_POOL,
                    signature=(inputs, lp.vocab_size, lp.final_logit_softcapping, wire.PACKU,
                               wire.SKIPSYNC, wire.PLANT_U, svport.INPLACE, wire.TAIL, wire.FUSE, svport.EAGERU))
    with _agree("DV2_SVPORT SVLAM") as plan:
        lam = wire._lam_for(group, w.device)
        if lam is None:
            raise RuntimeError("vote declined")
        needed = 5 * size * block
        if lam.max_words < needed:
            raise RuntimeError(f"capacity={lam.max_words} need={needed} words for bs={size}")
        plan.update(ranks=tuple(group.ranks), capacity=lam.max_words)
    plans = w._k31_svport = {}
    dest = ids[:, 0] if ids.stride(1) == 0 else ids
    stats = svport.STATS.copy()
    counters = (wire._svf.STATS_PF_CALLS, wire._svf.D1T_CALLS, wire._svf.D1T_DECLINES,
                wire._svf.D2P_CALLS, wire._svf.D2P_DECLINES)
    saved_counts = [c[0] for c in counters]
    calls = lam.calls
    with check.saved(shard, tokens, dest, q, lam.buf, lam.ep) if check else nullcontext():
        if check:
            dist.barrier(group=group.device_group)
        with torch.inference_mode():
            shard.zero_()
        tokens.zero_()
        dest.copy_(torch.arange(ids.shape[-1], device=w.device))
        q.fill_(1.0 / ids.shape[-1])
        all_temps = torch.ones(size, dtype=torch.float32, device=w.device) if svport.SHARED_POOL else None
        for bs in range(size, 0, -1):
            st = svport._Sig()
            temps = all_temps[:bs] if all_temps is not None else torch.ones(bs, dtype=torch.float32, device=w.device)
            logits = shard[:bs * w.block_size]
            st.static = dict(shard=logits, temps=temps, cand=tokens[:bs], cids=ids[:bs], q=q[:bs])
            svport._eager(w, logits, temps, tokens[:bs], ids[:bs], q[:bs], True, _commit_accept)
            # A rank without a graph cannot join its peers' SVLAM replay.
            with _agree(f"DV2_SVPORT bs={bs}"):
                ub = svport._eageru_buf(w, st, bs, tokens[:bs])
                if ub is None:
                    raise RuntimeError("missing EAGERU buffers")
                ent = svport._capture(w, st, logits, True, _commit_accept, uniforms=ub)
                if not ent or ent[0] is None:
                    raise RuntimeError("missing graph")
            plans[bs] = st, ent
            svport._replay(st, ent, ub, True)
            if check:
                _check_sampler(w, bs, check, group, lam)
    if check:
        dist.barrier(group=group.device_group)
    svport.STATS.update(stats)
    lam.calls = calls
    for counter, value in zip(counters, saved_counts):
        counter[0] = value
    return len(plans)


def _dmglue(w, draft, check):
    glue = draft._metadata_glue
    with draft_tp_context(w.draft_parallel_layout), draft.model_context():
        draft.buffers.reset_index_buffers()
        draft.buffers.seq_lens.fill_(draft.seq_len_fill_value)
        draft.buffers.seq_lens_cpu.fill_(draft.seq_len_fill_value)
        for bs in reversed(draft.capture_bs):
            fb, backend, _ = draft.capture_prepare(bs)
            fb.spec_info = w._draft_block_spec_info
            key = draft._glue_key(bs, str(fb.forward_mode), None)
            with forward_context(ForwardContext(attn_backend=backend), forward_batch=fb):
                for _ in range(glue.NUM_WARMUP + 1):
                    draft._init_replay_attn_metadata(
                        fb, raw_bs=bs, bs=bs, num_tokens=bs * w.block_size,
                        glue_key=key, early_staged=False, attention_variant=None,
                    )
                if not glue.is_captured(key):
                    raise RuntimeError(f"missing graph at bs={bs}")
                if check:
                    from sglang.srt.speculative.k31_check_glue import check_glue

                    check_glue(draft, fb, key, check)
    return len(draft.capture_bs)


def _coverage(w, outputs, draft, buckets):
    block = w.block_size
    entries = aux._entries(w)["entries"]
    widths = {}
    for size, out in outputs:
        width = out.hidden_states[:size * block].numel() // (size * block)
        widths.setdefault(width, size)
    for width, size in widths.items():
        for bs in range(1, size + 1):
            entry = entries.get(((bs * block, width), (bs, block)))
            if entry is None or entry.gd is None or entry.gbd is None:
                raise RuntimeError(f"missing DV2_AUXEARLY bs={bs} width={width}")
    for bs in range(1, w.model_runner.max_running_requests + 1):
        plan = w._k31_svport.get(bs)
        if not plan or not plan[1] or plan[1][0] is None:
            raise RuntimeError(f"missing DV2_SVPORT bs={bs}")
    for bs in buckets:
        key = draft._glue_key(bs, str(draft.capture_forward_mode), None)
        if not draft._metadata_glue.is_captured(key):
            raise RuntimeError(f"missing DV2_DMGLUE bs={bs}")


def _serving_captures(w):
    glue = w.draft_model_runner.decode_cuda_graph_runner._metadata_glue
    return 2 * aux._entries(w)["n"]["capture"] + svport.STATS["capture"] + glue._k31_captures


def log_free_memory(phase, w=None):
    free = torch.cuda.mem_get_info()[0]
    late = f" late_graphs={_serving_captures(w) - w._k31_at_ready}" if w is not None else ""
    logger.info("K31 PRECAPTURE memory rank=%d card=%d phase=%s free_mib=%.2f%s",
                dist.get_rank(), torch.cuda.current_device(), phase, free / 2**20, late)
    return free


@torch.no_grad()
def precapture(w):
    mode = os.environ.get("SGLANG_K31_PRECAPTURE_CHECK", "0")
    with _agree("coverage") as plan:
        target = w.model_runner.decode_cuda_graph_runner
        draft = w.draft_model_runner.decode_cuda_graph_runner
        if not (aux.ENABLED and aux.LEAN and aux.DIRECT and not w._use_aux_graph):
            raise RuntimeError("missing LEAN direct DV2_AUXEARLY")
        if not (svport.GRAPH and svport.INPLACE and svport.EAGERU and wire.TAIL):
            raise RuntimeError("missing inplace DV2_SVPORT with EAGERU and TAIL")
        if not draft or not draft._draft_metadata_glue or not draft.capture_bs:
            raise RuntimeError("missing DV2_DMGLUE draft buckets")
        buckets = tuple(draft.capture_bs)
        size = w.model_runner.max_running_requests
        if not target or not target.backend._outputs or size is None or size < 1:
            raise RuntimeError("missing target graphs or max_running_requests")
        outputs = sorted(
            ((key.size, out) for key, out in target.backend._outputs.items()),
            key=lambda pair: pair[0], reverse=True,
        )
        if outputs[0][0] < size:
            raise RuntimeError(f"missing target coverage at bs={size}")
        missing = set(target.capture_bs) - {bs for bs, _ in outputs}
        if missing:
            raise RuntimeError(f"missing target output at bs={min(missing)}")
        if max(buckets) < size:
            raise RuntimeError(f"missing DV2_DMGLUE draft coverage at bs={size}")
        plan.update(CHECK=mode, max_running_requests=size, target_max=outputs[0][0], draft_buckets=buckets)
    errors = 0
    counts = {}
    with freeze_gc(get_exec().graph.enable_cudagraph_gc), torch.random.fork_rng(
        devices=[torch.cuda.current_device()]
    ):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        initial = free = log_free_memory("before")
        for kind, run, arg in (
            ("DV2_AUXEARLY", _auxearly, outputs),
            ("DV2_SVPORT", _svport, outputs),
            ("DV2_DMGLUE", _dmglue, draft),
        ):
            start = time.perf_counter()
            check = _Check(w.device) if mode in ("1", "2") else None
            with _agree(kind) if run is not _svport else nullcontext():
                count = run(w, arg, check)
            counts[kind] = count
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            remaining = torch.cuda.mem_get_info()[0]
            sizes = count // 2 if kind == "DV2_AUXEARLY" else count
            bad = check.different.item() if check else 0
            errors += bad
            logger.info(
                "K31 PRECAPTURE %s rank=%d sizes=%d comparisons=%d bytes_compared=%d bytes_different=%d "
                "graphs=%d seconds=%.3f gpu_mib=%.2f free_mib=%.2f",
                kind, dist.get_rank(), sizes, check.comparisons if check else 0, check.nbytes if check else 0,
                bad, count, time.perf_counter() - start, (free - remaining) / 2**20, remaining / 2**20,
            )
            free = remaining
        remaining = log_free_memory("after")
    with _agree("coverage"):
        for kind, count in counts.items():
            if not count:
                raise RuntimeError(f"missing {kind} graphs")
        _coverage(w, outputs, draft, buckets)
    if check:
        total = torch.tensor(errors, device=w.device)
        dist.all_reduce(total)
        if bad := total.item():
            raise RuntimeError(f"K31 PRECAPTURE CHECK failed: {bad} bytes different")
        if mode == "2":
            logger.info("K31 PRECAPTURE CHECK DONE")
            raise SystemExit(0)
    w._k31_precaptured = draft._metadata_glue._k31_precaptured = True
    draft._metadata_glue._k31_captures = 0
    w._k31_at_ready = _serving_captures(w)
    logger.info("K31 PRECAPTURE ready kinds=%s graphs=%d mib=%.2f rank=%d",
                ",".join(counts), sum(counts.values()), (initial - remaining) / 2**20, dist.get_rank())
