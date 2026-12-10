"""Pre-ready warm-ups (loaded by _l55gc/sitecustomize.py when either flag is set).

L64_UNION_PRECOMPILE=1: after model load, run union_prefill_sm103.union_prefill once on dummy tensors at both n_kv
parities (Triton specializes an int on divisibility by 16), so _qsa_union_prefill_cp and its JIT union pass are built
before ready instead of at the first long prefill (2.2 s per prefill worker after ready in the 12-08 canonicals).
Heads come from L64_UNION_PRECOMPILE_HEADS="q,kv" or the model config at the runner's attention TP.

L64_DP_DECODE_WARMUP=1: lets --enable-decode-warmup run on DP-attention decode servers. Every DP rank runs the same
rounds, each forward behind the scheduler's MLP-sync gather (as get_next_batch_to_run does), then one skewed round
(DP rank 0 at bs 1, the others on idle batches) for the idle-rank shapes. Sampling defaults to the served model
defaults (T 1.0, top-k 20, top-p 0.95; L64_DECODE_WARMUP_SAMPLING as JSON overrides) so the top-k path is traced.
After the rounds it opens the late CUDA context (--disaggregation-decode-late-cuda-context) so that also lands
before ready. Gate: "Decode warm-up done" on every DP rank before server_ready.json.
"""
import importlib.abc
import json
import logging
import os
import sys
import time

logger = logging.getLogger("l64warm")
_PRE = os.environ.get("L64_UNION_PRECOMPILE") == "1"
_DPW = os.environ.get("L64_DP_DECODE_WARMUP") == "1"
_DP_REASON = "pipeline or DP-attention"
_SAMPLING = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}


def _union_precompile(runner):
    import torch
    from sglang.srt.layers.attention.qsa import union_prefill_sm103 as up

    if not (up.ENABLED and up.CPASYNC and up._GLUON):
        return
    if torch.cuda.get_device_capability() != (10, 3):
        return
    heads = os.environ.get("L64_UNION_PRECOMPILE_HEADS", "")
    if heads:
        qh, kvh = (int(h) for h in heads.split(","))
    else:
        from sglang.srt.runtime_context import get_parallel

        tp = get_parallel().attn_tp_size
        qh = runner.model_config.num_attention_heads // tp
        kvh = runner.model_config.get_num_kv_heads(tp)
    t0 = time.perf_counter()
    dev, bf16, i32, rows = torch.device("cuda", torch.cuda.current_device()), torch.bfloat16, torch.int32, 16
    for n_kv in (4096, 4097):
        q = torch.zeros(rows, qh, 256, dtype=bf16, device=dev)
        k = torch.zeros(n_kv, kvh, 256, dtype=bf16, device=dev)
        v = torch.zeros_like(k)
        idx = torch.arange(64, dtype=i32, device=dev).repeat(rows, 1).contiguous()
        cu_q = torch.tensor([0, rows], dtype=i32, device=dev)
        cu_k = torch.tensor([0, n_kv], dtype=i32, device=dev)
        kv_lens = torch.tensor([n_kv], dtype=i32, device=dev)
        up.union_prefill(q, k, v, idx, cu_q, cu_k, kv_lens, 0.0625, extend_lens=[rows], kv_max=n_kv)
    torch.cuda.synchronize()
    logger.warning("L64WARM union precompile: heads %d/%d n_kv 4096,4097 in %.2f s", qh, kvh, time.perf_counter() - t0)


def _patch_runner(mod):
    cls = mod.ModelRunner
    orig = cls.maybe_precompile_model_kernels_after_loading

    def maybe_precompile_model_kernels_after_loading(self):
        orig(self)
        if not getattr(self, "is_draft_worker", False):
            _union_precompile(self)

    cls.maybe_precompile_model_kernels_after_loading = maybe_precompile_model_kernels_after_loading


def _patch_warmup(mod):
    from sglang.srt.runtime_context import get_parallel

    orig_refusal, orig_forward, orig_run, orig_dummy = mod._refusal, mod._forward, mod.run_decode_warmup, mod._dummy_req

    def _dummy_req(*a, **k):
        # -1 as the scheduler sets it for a request without logprobs (Req defaults to 0): the MLP-sync gather asserts
        # one logprob row per request.
        req = orig_dummy(*a, **k)
        req.logprob_start_len = -1
        return req

    def _refusal(scheduler, worker):
        r = orig_refusal(scheduler, worker)
        if r and r.startswith(_DP_REASON) and get_parallel().pp_size == 1 and not scheduler.enable_pdmux:
            return None
        return r

    def _forward(scheduler, worker, batch):
        if get_parallel().attn_dp_enabled:
            batch = scheduler.dp_attn_adapter.prepare_mlp_sync_batch(batch)
        return orig_forward(scheduler, worker, batch)

    def _idle_step(scheduler, worker):
        batch = scheduler.dp_attn_adapter.prepare_mlp_sync_batch(None)
        with scheduler._forward_isolation(batch, overlap=False):
            worker.forward_batch_generation(batch)

    def run_decode_warmup(scheduler, *, batch_sizes, prompt_len, sampling):
        sampling = sampling or json.loads(os.environ.get("L64_DECODE_WARMUP_SAMPLING", "") or "null") or _SAMPLING
        orig_run(scheduler, batch_sizes=batch_sizes, prompt_len=prompt_len, sampling=sampling)
        par = get_parallel()
        if not par.attn_dp_enabled or _refusal(scheduler, scheduler.model_worker) is not None:
            return
        # Skewed round: rank 0 runs one prefill + one decode forward at bs 1; every other rank runs two idle forwards.
        if par.attn_dp_rank == 0:
            orig_run(scheduler, batch_sizes=[1], prompt_len=prompt_len, sampling=sampling)
        else:
            import torch
            from contextlib import nullcontext

            ctx = scheduler.forward_stream_ctx if scheduler.enable_overlap else nullcontext()
            with ctx:
                _idle_step(scheduler, scheduler.model_worker)
                _idle_step(scheduler, scheduler.model_worker)
            torch.cuda.synchronize()
        logger.warning("L64WARM decode warm-up: skewed round done (dp rank %d)", par.attn_dp_rank)
        from sglang.srt.disaggregation.late_cuda_context import maybe_open_late_cuda_context

        if scheduler.disaggregation_mode.name == "DECODE":
            maybe_open_late_cuda_context()

    mod._refusal, mod._forward, mod.run_decode_warmup, mod._dummy_req = _refusal, _forward, run_decode_warmup, _dummy_req


_TARGETS = {}
if _PRE:
    _TARGETS["sglang.srt.model_executor.model_runner"] = _patch_runner
if _DPW:
    _TARGETS["sglang.srt.managers.startup_warmup"] = _patch_warmup


class _Finder(importlib.abc.MetaPathFinder):
    # Delegates to the other finders (the harness overlay importer included), then wraps the result.
    def find_spec(self, name, path, target=None):
        patch = _TARGETS.get(name)
        if patch is None:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None:
            return None
        _exec = spec.loader.exec_module

        def exec_module(module, _exec=_exec, _patch=patch):
            _exec(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if _TARGETS:
    sys.meta_path.insert(0, _Finder())
