#!/usr/bin/env python3
"""One-process, TP1 real-layer smoke for r1210 dense-GEMM alternatives.

Loads dense weights of checkpoint layer 12 (KDA/MLP) and 15 (DSA). Inputs are synthetic BF16;
this is a layer smoke, not model-quality or serving performance evidence.
Runs real KimiK3MLP.forward, KimiK3DeltaAttention.forward_qkvbfg_fused, and
KimiK3DeltaAttention.forward with the production KDA backend on private state
pools. Parallel-group and request metadata are single-GPU fixtures; numerical
kernels and layer forward methods are not mocked. Optional ``dsa_full`` runs
KimiK3MLAAttention.forward with the real indexer and TRT-LLM sparse attention,
using private raw FP8 576-byte cache rows and zero cached prefix.
Optional ``moe_full`` loads all checkpoint experts and runs KimiK3MoE.forward
through the served NVFP4 A4W4 expert path, including its startup autotuning.

Example (inside the served image with its source on PYTHONPATH):
  python kimi_r1210_gemm_smoke.py --model-dir /model --out smoke.json
  ... --switch 'sglang.srt.layers.quantization.fp8_utils:_R1210_GEMM=true'

--switch changes a module global after baseline A/A, then restores it for A/B/A.
An env.NAME=value switch is also accepted for switches read at call time;
import-time environment switches require their corresponding module global.
"""

import argparse
import contextlib
import datetime
import importlib
import json
import os
from pathlib import Path
import re
import sys
import traceback
from types import SimpleNamespace


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--dsa-layer", type=int, default=15)
    p.add_argument("--m", type=int, default=16384)
    p.add_argument("--seq-lens", default="8192,8192")
    p.add_argument("--prefill-backend", default="flashinfer")
    p.add_argument("--parts", default="mlp,kda_proj,kda_full")
    p.add_argument("--switch", action="append", default=[])
    p.add_argument("--baseline-switch", action="append", default=[],
                   help="Switches applied to A/A and restored A after module construction")
    p.add_argument("--set-env", action="append", default=[])
    p.add_argument("--rtol", type=float, default=0.01)
    p.add_argument("--atol", type=float, default=0.01)
    return p.parse_args()


@contextlib.contextmanager
def changed_switches(specs):
    previous = []
    try:
        for spec in specs:
            target, value = spec.split("=", 1)
            if target.startswith("env."):
                key = target[4:]
                previous.append((os.environ, key, os.environ.get(key), True))
                os.environ[key] = value
            else:
                module_name, sep, attr = target.partition(":")
                if not sep:
                    module_name, _, attr = target.rpartition(".")
                module = importlib.import_module(module_name)
                old = getattr(module, attr)
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
                previous.append((module, attr, old, False))
                setattr(module, attr, value)
        yield
    finally:
        for owner, key, value, env in reversed(previous):
            if env:
                if value is None:
                    owner.pop(key, None)
                else:
                    owner[key] = value
            else:
                setattr(owner, key, value)


def main(args):
    parts = args.parts.split(",")
    for setting in args.set_env:
        key, value = setting.split("=", 1)
        os.environ[key] = value
    for key, value in {
        "SGLANG_K31_BASISB_MXFP8": "1",
        "K31PO_MX107": "cublas",
        # Formal prefill recipe: formA/staging/rhea/recipe/
        # base-A5bK3nP9H-c960-d505w4-fence.09a949b8.yaml, lines 73-128.
        "K31PF_FSTK_SEL2": "1",
        "K31PF_KDA_QX1": "1",
        "K31PF_MLAGATE2": "2",
        "K31PF_SITUQ": "1",
        "K31PF_NORMQ": "1",
        "SGLANG_K31_CONV1D_FWD_WIDE": "1",
        "SGLANG_K31_KDA_SEED_CU_SEQLENS": "1",
        "SGLANG_K31_KDA_PREFILL_FI_SM107": "1",
        "SGLANG_KDA_PREFILL_CONV_QKV_PLANES": "1",
        "SGLANG_MAMBA_PATH_CAP_COUNTS_HOST": "1",
        "SGLANG_DSA_MLA_PREFILL_STRIDED_OUT": "1",
    }.items():
        os.environ.setdefault(key, value)
    if "moe_full" in parts:
        os.environ.setdefault("SGLANG_K31_PREFILL_MOE_A4W4", "1")
        if os.environ["SGLANG_K31_PREFILL_MOE_A4W4"] != "1":
            raise ValueError("moe_full requires the served NVFP4 A4W4 expert path")

    import torch
    from safetensors import safe_open

    from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
    from sglang.srt.server_args import ServerArgs

    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(1210)
    torch.backends.cuda.preferred_blas_library("cublas")
    dsa_server = dict(attention_backend="dsa", dsa_prefill_backend="trtllm",
                      dsa_decode_backend="trtllm", kv_cache_dtype="fp8_e4m3",
                      page_size=64, chunked_prefill_size=args.m) if "dsa_full" in parts else {}
    if "moe_full" in parts:
        dsa_server.update(moe_runner_backend="flashinfer_mxfp4",
                          moe_a2a_backend="none", chunked_prefill_size=args.m)
    server = ServerArgs(
        model_path=args.model_dir,
        device="cuda",
        tp_size=1,
        attn_dp_size=1,
        fp8_gemm_runner_backend="flashinfer_cutedsl",
        linear_attn_prefill_backend=args.prefill_backend,
        disable_radix_cache=True,
        **dsa_server,
    )
    publish(server, role="test", ranks=SpawnRanks(world_rank=0))
    # Only placement metadata is required at TP1; no collective is called.
    singleton = SimpleNamespace(rank_in_group=0, world_size=1)
    get_parallel().override_permanently(tp_group=singleton, attn_tp_group=singleton)
    initialize_dp_attention_flags(server)
    # The production scheduler initializes these after publishing ServerArgs.
    # Merely setting the constructor field leaves the module globals on AUTO.
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config

    initialize_fp8_gemm_config()
    initialize_fp4_gemm_config()
    initialize_bf16_gemm_config()
    if "moe_full" in parts:
        from sglang.srt.layers.moe.utils import initialize_moe_config

        get_parallel().override_permanently(moe_ep_group=singleton)
        initialize_moe_config()

    from sglang.srt.models import kimi_k3 as k3
    from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8Config

    model_dir = Path(args.model_dir)
    config_doc = json.loads((model_dir / "config.json").read_text())
    config = SimpleNamespace(**config_doc.get("text_config", config_doc))
    config.dtype = torch.bfloat16
    if config.linear_attn_config["short_conv_kernel_size"] != 4:
        raise ValueError("Expected the served conv4 checkpoint")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"language_model.model.layers.{args.layer}."
    report = {
        "status": "RUNNING",
        "source": str(Path(k3.__file__).resolve()),
        "served_base": "63be424223",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "m": args.m,
        "layer": args.layer,
        "checkpoint": str(model_dir),
        "weights": [],
        "input": "synthetic BF16, seed 1210; checkpoint weights",
        "timing": "none: correctness smoke only",
        "prefill_backend": args.prefill_backend,
        "switches": args.switch,
        "baseline_switches": args.baseline_switch,
        "env": {key: value for key, value in os.environ.items()
                if key.startswith(("K31", "SGLANG_K31", "SGLANG_R1210", "SGLANG_MAMBA", "SGLANG_KDA", "SGLANG_DSA"))},
        "parts": {},
    }

    def save():
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(destination)

    def weight(suffix, layer=None):
        key = (prefix if layer is None else f"language_model.model.layers.{layer}.") + suffix
        filename = model_dir / index[key]
        with safe_open(str(filename), framework="pt", device="cuda") as f:
            tensor = f.get_tensor(key)
        if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Expected uncompressed dense source: {key}: {tensor.dtype}")
        report["weights"].append({"key": key, "file": str(filename),
                                  "shape": list(tensor.shape), "dtype": str(tensor.dtype)})
        return tensor

    def load_linear(module, suffixes, layer=None):
        values = [weight(suffix, layer) for suffix in suffixes]
        tensor = torch.cat(values, dim=0) if len(values) > 1 else values[0]
        if tensor.shape != module.weight.shape:
            raise ValueError(f"Checkpoint shape {tensor.shape} != layer {module.weight.shape}")
        module.weight.data.copy_(tensor)
        module.quant_method.process_weights_after_loading(module)

    def install_bf16(module, module_prefix):
        if os.environ.get("K31PF_R1210_GEMM", "0") != "1":
            return
        from sglang.srt.models.kimi_k3_gemm_tactics import install_bf16_tactics

        installed = install_bf16_tactics(module, prefix=module_prefix)
        report.setdefault("installed_bf16_tactics", []).extend(installed)

    def clone_outputs(values):
        if isinstance(values, torch.Tensor):
            return [values.clone()]
        # MLA returns (output, None) when the next layer does not reuse top-k.
        return [value.clone() for value in values if value is not None]

    def compare(refs, outputs):
        if len(refs) != len(outputs):
            raise ValueError("Output/state tensor count differs")
        details = []
        for ref, out in zip(refs, outputs):
            if ref.shape != out.shape or ref.dtype != out.dtype:
                raise ValueError("Output metadata differs")
            same = torch.equal(ref.contiguous().view(torch.uint8), out.contiguous().view(torch.uint8))
            maximum = 0.0
            failed = 0
            finite = True
            # Bound temporary FP32 storage for the very wide KDA projection.
            for start in range(0, ref.shape[0], 128):
                lhs, rhs = ref[start:start + 128].float(), out[start:start + 128].float()
                finite = finite and bool(torch.isfinite(rhs).all())
                maximum = max(maximum, float((lhs - rhs).abs().max()))
                failed += int((~torch.isclose(lhs, rhs, rtol=args.rtol, atol=args.atol)).sum())
            details.append({"shape": list(ref.shape), "dtype": str(ref.dtype),
                            "bitwise": same, "finite": finite,
                            "max_abs": maximum if finite else None,
                            "outside_tolerance": failed, "numel": ref.numel(),
                            "rtol": args.rtol, "atol": args.atol})
        return details

    def check_impl(name, call, reset=lambda: None, state=lambda: []):
        def dispatch_counts():
            module = sys.modules.get("sglang.srt.models.kimi_k3_gemm_tactics")
            return dict(getattr(module, "PREFIX_CALLS", {}))

        try:
            reset()
            ref_outputs = clone_outputs(call())
            output_count = len(ref_outputs)
            ref = ref_outputs + clone_outputs(state())
            reset()
            aa = compare(ref, clone_outputs(call()) + clone_outputs(state()))
            before = dispatch_counts()
            with changed_switches(args.switch):
                reset()
                ab = compare(ref, clone_outputs(call()) + clone_outputs(state()))
            after = dispatch_counts()
            dispatched = {key: value - before.get(key, 0) for key, value in after.items()
                          if value != before.get(key, 0)}
            checks_dispatch = name.startswith("kda_") or name == "dsa_full" or (
                name == "moe_full" and any(".mlp." in prefix
                    for prefix in report.get("installed_bf16_tactics", [])))
            requires_dispatch = checks_dispatch and any(
                "kimi_k3_gemm_tactics:_ENABLED=true" in spec for spec in args.switch)
            if requires_dispatch and not dispatched:
                raise AssertionError(f"Candidate {name} forward did not call the r1210 GEMM tactic")
            reset()
            aba = compare(ref, clone_outputs(call()) + clone_outputs(state()))
            torch.cuda.synchronize()
            if name == "dsa_full":
                # The unchanged sparse attention body can vary between A runs.
                # Keep the predeclared output tolerance, while requiring every
                # raw FP8 KV and index-cache byte to match in every arm.
                passed = all(
                    item["finite"] and (
                        item["outside_tolerance"] == 0 if index < output_count
                        else item["bitwise"]
                    )
                    for arm in (aa, ab, aba) for index, item in enumerate(arm)
                )
                policy = "All A/A, A/B and restored A/A outputs finite and within the predeclared atol/rtol; every KV/index cache state tensor byte-exact and finite in all arms. Output byte equality and baseline nondeterminism are reported."
            elif name == "moe_full":
                # The unchanged production MoE reduction can differ between
                # identical A runs. Use the predeclared tolerance for all arms;
                # keep every raw byte comparison and error metric in the report.
                passed = all(item["outside_tolerance"] == 0 and item["finite"]
                             for item in aa + ab + aba)
                policy = "All A/A, A/B and restored A/A outputs finite and within the predeclared atol/rtol; byte equality is reported, not required."
            else:
                passed = all(item["bitwise"] and item["finite"] for item in aa + aba) and all(
                    item["outside_tolerance"] == 0 and item["finite"] for item in ab)
                policy = "A/A and restored A/A byte-exact and finite; A/B finite and within the predeclared atol/rtol."
            report["parts"][name] = {
                "status": "PASS" if passed else "FAIL",
                "acceptance_policy": policy,
                "baseline_nondeterministic": any(not item["bitwise"] for item in aa + aba),
                "baseline_AA": aa, "candidate_AB": ab, "restored_AA": aba,
                "candidate_projection_dispatches": dispatched}
        except Exception as error:
            report["parts"][name] = {"status": "ERROR", "error": repr(error),
                                      "traceback": traceback.format_exc()}
        save()
        print(json.dumps({"part": name, **report["parts"][name]}), flush=True)

    def check(name, call, reset=lambda: None, state=lambda: []):
        with changed_switches(args.baseline_switch):
            check_impl(name, call, reset, state)

    save()
    x = torch.randn((args.m, config.hidden_size), device="cuda", dtype=torch.bfloat16)
    if "mlp" in parts:
        with torch.device("cuda"):
            mlp = k3.KimiK3MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.num_shared_experts,
                config.hidden_act,
                quant_config=_BasisBMxfp8Config(),
                prefix=f"model.layers.{args.layer}.mlp.shared_experts",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
                parallel_group="replicated",
            ).eval()
        load_linear(mlp.gate_up_proj, ["block_sparse_moe.shared_experts.gate_proj.weight",
                                       "block_sparse_moe.shared_experts.up_proj.weight"])
        load_linear(mlp.down_proj, ["block_sparse_moe.shared_experts.down_proj.weight"])
        install_bf16(mlp, f"model.layers.{args.layer}.mlp.shared_experts")
        check("mlp", lambda: mlp(x))
        del mlp

    if any(part in parts for part in ("kda_proj", "kda_full")):
        with torch.device("cuda"):
            kda = k3.KimiK3DeltaAttention(
                args.layer, config.hidden_size, config,
                rms_norm_eps=config.rms_norm_eps,
                prefix=f"model.layers.{args.layer}.self_attn",
            ).eval()
        load_linear(kda.fused_qkvg_proj, [f"self_attn.{name}_proj.weight" for name in "qkvg"])
        for name in ("b_proj", "f_a_proj", "f_b_proj", "o_proj"):
            load_linear(getattr(kda, name), [f"self_attn.{name}.weight"])
        kda.qkv_conv1d.weight.data.copy_(torch.cat([
            weight(f"self_attn.{name}_conv1d.weight") for name in "qkv"
        ], dim=0))
        kda.attn.refresh_conv_weights(kda.qkv_conv1d.weight)
        kda.A_log.weight_loader(kda.A_log, weight("self_attn.A_log"))
        kda.dt_bias.data.copy_(weight("self_attn.dt_bias").reshape_as(kda.dt_bias))
        kda.o_norm.weight.data.copy_(weight("self_attn.o_norm.weight"))
        install_bf16(kda, f"model.layers.{args.layer}.self_attn")
        if "kda_proj" in parts:
            check("kda_proj", lambda: kda.forward_qkvbfg_fused(x))
        if "kda_full" in parts:
            from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend, KDAKernelDispatcher
            from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
            from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
            from sglang.srt.model_executor.forward_batch_info import ForwardMode
            from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
            from sglang.srt.configs.mamba_utils import mamba2_state_dtype

            lens = [int(value) for value in args.seq_lens.split(",")]
            if sum(lens) != args.m:
                raise ValueError("--seq-lens must sum to --m")
            bs = len(lens)
            heads, dim = config.linear_attn_config["num_heads"], config.linear_attn_config["head_dim"]
            state_dtype = mamba2_state_dtype(config)
            conv = torch.zeros((bs + 1, 3, 3 * heads * dim), device="cuda", dtype=state_dtype.conv)
            ssm = torch.zeros((bs + 1, heads, dim, dim), device="cuda", dtype=state_dtype.temporal)
            cache = SimpleNamespace(conv=[conv], temporal=ssm)
            backend = KDAAttnBackend.__new__(KDAAttnBackend)
            backend.req_to_token_pool = SimpleNamespace(
                mamba2_layer_cache=lambda layer_id: cache,
                get_mamba_indices=lambda indices: (indices + 1).to(torch.int32),
                translate_mamba_indices=lambda indices: indices,
            )
            backend.device = torch.device("cuda")
            backend._mamba_chunk_size = 64
            backend.conv_states_shape = conv.transpose(-1, -2).shape
            backend.accept_lens_pool = None
            backend.prefill_graph_metadata = None
            backend.token_to_kv_pool = None
            backend.kv_index_translator = None
            backend.topk = 0
            backend.is_draft_worker = False
            backend.kernel_dispatcher = KDAKernelDispatcher(
                LinearAttnKernelBackend.TRITON,
                LinearAttnKernelBackend(args.prefill_backend),
                LinearAttnKernelBackend.TRITON,
            )
            # RadixLinearAttention calls the production hybrid dispatcher.
            # This fixture has no full-attention layers; the first backend is
            # retained only as the constructor's pool-metadata source.
            hybrid = HybridLinearAttnBackend(backend, backend, full_attn_layers=[])
            starts = [sum(lens[:i]) for i in range(bs)]
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND, logical_forward_mode=ForwardMode.EXTEND,
                batch_size=bs, _original_batch_size=None,
                req_pool_indices=torch.arange(bs, device="cuda"),
                extend_seq_lens=torch.tensor(lens, device="cuda", dtype=torch.int32),
                extend_prefix_lens=torch.zeros(bs, device="cuda", dtype=torch.int32),
                extend_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
                extend_seq_lens_cpu=lens, extend_prefix_lens_cpu=[0] * bs,
                extend_num_tokens=args.m, global_num_token_non_padded_cpu=args.m,
                positions=torch.cat([torch.arange(n, device="cuda") for n in lens]),
                tbo_parent_token_range=None, mamba_track_mask=None,
                mamba_track_indices=None, mamba_track_seqlens=None,
                mamba_prefill_track_mask_cpu=None, mamba_track_seqlens_cpu=None,
                attn_cp_metadata=None,
            )

            def full():
                with forward_context(ForwardContext(attn_backend=hybrid)):
                    backend.init_forward_metadata(batch)
                    return kda(x, batch.positions, batch, None)

            def reset():
                conv.zero_()
                ssm.zero_()

            report["kda_fixture"] = {"seq_lens": lens, "prefix_lens": [0] * bs,
                                      "conv_size": 4, "conv_dtype": str(conv.dtype),
                                      "ssm_dtype": str(ssm.dtype), "private_slots": bs + 1}
            check("kda_full", full, reset, lambda: [conv, ssm])
        del kda

    if "dsa_full" in parts:
        from sglang.srt.configs.kimi_linear import KimiLinearConfig
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
        from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
        from sglang.srt.mem_cache.kv_index_translator import KVIndexTranslator
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        from sglang.srt.utils import BumpAllocator

        dsa_config = KimiLinearConfig(**config_doc.get("text_config", config_doc))
        dsa_config.dtype = torch.bfloat16
        if not dsa_config.is_dsa_layer(args.dsa_layer):
            raise ValueError(f"Layer {args.dsa_layer} is not a checkpoint DSA layer")
        if (dsa_config.num_attention_heads, dsa_config.index_n_heads,
                dsa_config.kv_lora_rank, dsa_config.qk_rope_head_dim) != (96, 32, 512, 64):
            raise ValueError("Expected the served H96/index32/512+64 DSA configuration")
        with torch.device("cuda"):
            dsa = k3.KimiK3MLAAttention(
                dsa_config, args.dsa_layer,
                prefix=f"model.layers.{args.dsa_layer}.self_attn",
            ).eval()
        load_linear(dsa.fused_qkv_a_proj_with_mqa,
                    ["self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight"],
                    args.dsa_layer)
        for name in ("q_b_proj", "kv_b_proj", "o_proj", "g_proj"):
            load_linear(getattr(dsa, name), [f"self_attn.{name}.weight"], args.dsa_layer)
        for name in ("q_a_layernorm", "kv_a_layernorm"):
            getattr(dsa, name).weight.data.copy_(weight(f"self_attn.{name}.weight", args.dsa_layer))
        indexer = dsa.indexer
        if indexer is None or indexer.use_dsa_indexer_fusion:
            raise ValueError("Expected the served Kimi no-RoPE indexer")
        for name in ("wq_b", "wk", "weights_proj"):
            load_linear(getattr(indexer, name), [f"self_attn.indexer.{name}.weight"], args.dsa_layer)
        for name in ("weight", "bias"):
            getattr(indexer.k_norm, name).data.copy_(
                weight(f"self_attn.indexer.k_norm.{name}", args.dsa_layer))
        # Exact absorbed views built by KimiK3LinearForCausalLM.post_load_weights.
        wk, wv = dsa.kv_b_proj.weight.unflatten(
            0, (-1, dsa.qk_nope_head_dim + dsa.v_head_dim)
        ).split([dsa.qk_nope_head_dim, dsa.v_head_dim], dim=1)
        dsa.w_kc = wk.transpose(1, 2).contiguous().transpose(1, 2)
        dsa.w_vc = wv.contiguous().transpose(1, 2)
        indexer.prepare_merged_k_gate()
        install_bf16(dsa, f"model.layers.{args.dsa_layer}.self_attn")

        lens = [int(value) for value in args.seq_lens.split(",")]
        if sum(lens) != args.m or min(lens) <= 0:
            raise ValueError("--seq-lens must be positive and sum to --m")
        bs, page = len(lens), 64
        capacities = [((n + page - 1) // page) * page for n in lens]
        max_context = max(capacities)
        slots = page + sum(capacities)
        req_pool = ReqToTokenPool(bs, max_context, "cuda", False)
        kv_pool = DSATokenToKVPool(
            size=slots, page_size=page, kv_lora_rank=512,
            dtype=torch.float8_e4m3fn, qk_rope_head_dim=64,
            layer_num=1, device="cuda", index_head_dim=128,
            enable_memory_saver=False, kv_cache_dim=576,
            start_layer=args.dsa_layer, end_layer=args.dsa_layer + 1,
            kv_scale_pow2=True,
        )
        if kv_pool.dsa_kv_cache_store_fp8 or not kv_pool.fp8_cast_on_write:
            raise AssertionError("DSA pool must use raw FP8 cast-on-write 576B rows")
        out_locs, start = [], page
        for i, (length, capacity) in enumerate(zip(lens, capacities)):
            locations = torch.arange(start, start + length, device="cuda", dtype=torch.int64)
            req_pool.req_to_token[i + 1, :length] = locations.to(torch.int32)
            out_locs.append(locations)
            start += capacity
        runner = SimpleNamespace(
            device="cuda", page_size=page, is_draft_worker=False,
            kv_cache_dtype=torch.float8_e4m3fn, max_running_requests=bs,
            req_to_token_pool=req_pool, token_to_kv_pool=kv_pool,
            hisparse_coordinator=None,
            model_config=SimpleNamespace(
                hf_config=dsa_config, context_len=max_context,
                num_attention_heads=96, qk_nope_head_dim=128,
                kv_lora_rank=512, qk_rope_head_dim=64,
            ),
        )
        backend = DeepseekSparseAttnBackend(runner)
        backend.prefill_attention_backend_str = "dsa"
        backend.decode_attention_backend_str = "dsa"
        translator = KVIndexTranslator(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page),
            token_to_kv_pool=kv_pool, page_size=page, device="cuda",
        )
        translator.bind_and_verify_backends([backend])
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND, batch_size=bs,
            input_ids=torch.zeros(args.m, device="cuda", dtype=torch.int64),
            req_pool_indices=torch.arange(1, bs + 1, device="cuda", dtype=torch.int64),
            seq_lens=torch.tensor(lens, device="cuda", dtype=torch.int64),
            out_cache_loc=torch.cat(out_locs), seq_lens_sum=args.m,
            seq_lens_cpu=torch.tensor(lens, dtype=torch.int64),
            extend_seq_lens=torch.tensor(lens, device="cuda", dtype=torch.int32),
            extend_prefix_lens=torch.zeros(bs, device="cuda", dtype=torch.int32),
            extend_start_loc=torch.tensor([sum(lens[:i]) for i in range(bs)],
                                          device="cuda", dtype=torch.int32),
            extend_seq_lens_cpu=lens, extend_prefix_lens_cpu=[0] * bs,
            extend_num_tokens=args.m, global_num_token_non_padded_cpu=args.m,
            positions=torch.cat([torch.arange(n, device="cuda") for n in lens]),
        )
        zero_allocator = BumpAllocator(64, torch.float32, "cuda")

        def dsa_state():
            return [kv_pool.get_key_buffer(args.dsa_layer), *kv_pool.index_k_with_scale_buffer]

        def reset_dsa():
            for tensor in dsa_state():
                tensor.view(torch.uint8).zero_()
            zero_allocator._pointer = 0

        def full_dsa():
            with forward_context(ForwardContext(attn_backend=backend)):
                backend.init_forward_metadata(batch)
                if backend.use_mha or backend.dsa_prefill_impl != "trtllm":
                    raise AssertionError("Smoke must exercise served sparse TRT-LLM MLA")
                # KimiK3DecoderLayer._run_self_attn publishes this lazy input
                # before MLA.forward. Preserve the real prepare_qkv_latent
                # call so the qkv-a GEMM and its tactic run inside the layer.
                attn_context = get_attn_tp_context()
                attn_context.set_attn_inputs(AttentionInputs(x, batch, dsa.prepare_qkv_latent))
                try:
                    return dsa(batch.positions, x, batch, zero_allocator)
                finally:
                    attn_context.clear_attn_inputs()

        report["dsa_fixture"] = {
            "layer": args.dsa_layer, "seq_lens": lens, "prefix_lens": [0] * bs,
            "heads": 96, "index_heads": 32, "index_topk": 2048,
            "kv_dtype": "torch.float8_e4m3fn", "kv_bytes_per_token": 576,
            "page_size": page, "backend": "dsa/trtllm", "private_token_slots": slots,
        }
        check("dsa_full", full_dsa, reset_dsa, dsa_state)

    if "moe_full" in parts:
        from sglang.srt.configs.kimi_linear import KimiLinearConfig
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        moe_config = KimiLinearConfig(**config_doc.get("text_config", config_doc))
        moe_config.dtype = torch.bfloat16
        expert_prefix = prefix + "block_sparse_moe.experts."
        expert_pattern = re.compile(r"(\d+)\.(w[123])\.(weight_packed|weight_scale)$")
        expert_keys = []
        for key in index:
            if key.startswith(expert_prefix):
                match = expert_pattern.fullmatch(key[len(expert_prefix):])
                if match is not None:
                    expert_keys.append((key, int(match[1]), match[2], match[3]))
        expected = {(i, shard, field) for i in range(moe_config.num_experts)
                    for shard in ("w1", "w2", "w3")
                    for field in ("weight_packed", "weight_scale")}
        observed = {(i, shard, field) for _, i, shard, field in expert_keys}
        if observed != expected:
            raise ValueError(f"Expert checkpoint inventory mismatch: missing {len(expected - observed)}, extra {len(observed - expected)}")
        report["moe_fixture"] = {
            "layer": args.layer, "num_experts": moe_config.num_experts,
            "top_k": moe_config.num_experts_per_token,
            "checkpoint_format": "MXFP4 E2M1 + UE8M0 group32",
            "served_expert_format": "NVFP4 via production A4W4 postload repack",
            "runner": "flashinfer_mxfp4", "tp": 1, "ep": 1,
            "expert_tensor_count": len(expert_keys),
            "expert_files": sorted({index[key] for key, _, _, _ in expert_keys}),
            "checkpoint_expert_bytes_formula": "896 * 3 * 3072 * 3584 * (1/2 + 1/32)",
        }
        save()
        with torch.device("cuda"):
            moe = k3.KimiK3MoE(
                moe_config, quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                layer_idx=args.layer, prefix=f"model.layers.{args.layer}.mlp",
            ).eval()
        moe.gate.weight.data.copy_(weight("block_sparse_moe.gate.weight"))
        moe.gate.e_score_correction_bias.data.copy_(
            weight("block_sparse_moe.gate.e_score_correction_bias"))
        for name in ("routed_expert_down_proj", "routed_expert_up_proj"):
            load_linear(getattr(moe, name), [f"block_sparse_moe.{name}.weight"])
        moe.routed_expert_norm.weight.data.copy_(weight("block_sparse_moe.routed_expert_norm.weight"))
        load_linear(moe.shared_experts.gate_up_proj,
                    ["block_sparse_moe.shared_experts.gate_proj.weight",
                     "block_sparse_moe.shared_experts.up_proj.weight"])
        load_linear(moe.shared_experts.down_proj, ["block_sparse_moe.shared_experts.down_proj.weight"])
        loaded_bytes = 0
        # Stream one expert tensor at a time; never materialize a BF16 expert bank.
        with contextlib.ExitStack() as stack:
            shards = {}
            for key, expert_id, shard_id, field in sorted(expert_keys):
                filename = index[key]
                if filename not in shards:
                    shards[filename] = stack.enter_context(
                        safe_open(str(model_dir / filename), framework="pt", device="cuda"))
                tensor = shards[filename].get_tensor(key)
                loaded_bytes += tensor.numel() * tensor.element_size()
                if field == "weight_scale" and tensor.ndim == 4:
                    tensor = tensor[:, 0, :, 0]
                if tensor.dtype != torch.uint8:
                    raise TypeError(f"Expected packed uint8 MXFP4 checkpoint tensor: {key}: {tensor.dtype}")
                target = ("w2_" if shard_id == "w2" else "w13_") + (
                    "weight_scale" if field == "weight_scale" else "weight")
                param = getattr(moe.experts, target)
                param.weight_loader(param, tensor, target,
                                    expert_id=expert_id, shard_id=shard_id)
                del tensor
        report["moe_fixture"]["loaded_expert_bytes"] = loaded_bytes
        save()
        # This is the served conversion and startup autotuner, unchanged.
        moe.experts.quant_method.process_weights_after_loading(moe.experts)
        if not hasattr(moe.experts, "a4w4_prefill_moe"):
            raise AssertionError("Production expert postload did not install the served A4W4 path")
        moe._merge_front_weights()
        install_bf16(moe, f"model.layers.{args.layer}.mlp")
        report["moe_fixture"]["resident_expert_parameter_bytes"] = sum(
            parameter.numel() * parameter.element_size() for parameter in moe.experts.parameters())
        save()
        # MoE only needs the per-forward token-count getter; no attention/cache
        # operation is invoked, and the numerical MoE implementation is real.
        moe_context = ForwardContext(attn_backend=None,
                                     moe_num_token_non_padded=lambda: None)

        def full_moe():
            with forward_context(moe_context):
                return moe(x)

        check("moe_full", full_moe)
    report["status"] = "PASS" if all(part["status"] == "PASS" for part in report["parts"].values()) else "FAIL"
    save()
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(arguments()))
