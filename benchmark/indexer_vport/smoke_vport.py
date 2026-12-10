#!/usr/bin/env python3
"""Real Indexer.forward_cuda -> DSA forward_extend, file-controlled OFF/ON/OFF.

Run in the serving image on an allocated Rubin GPU. Synthetic projection weights
and model-runner state supply inputs; the indexer, cache kernels, selector and
sparse MLA consumer are unmodified real implementations. This is an integration
smoke, not a performance or full-model accuracy measurement.
"""

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


SWITCH = "SGLANG_K31_IDX_R1210"
PAGE, TOPK, INDEX_HEADS, INDEX_DIM = 64, 2048, 32, 128
MLA_HEADS, LATENT, ROPE = 96, 512, 64
SEQUENCES = (1, 63, 64, 65, 2048, 32768, 49152)
EXTENDS = (1, 1, 1, 1, 8, 192, 256)


@contextmanager
def switch_value(value):
    previous = os.environ.get(SWITCH)
    os.environ[SWITCH] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = previous


def source(module):
    path = Path(module.__file__).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sglang-python", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1210)
    parser.add_argument("--workspace-mib", type=int, default=512)
    parser.add_argument("--mode", choices=("vport1", "vport2"), default="vport1")
    parser.add_argument("--candidate-module",
                        default="sglang.kernels.ops.attention.dsa.indexer_vport",
                        help="Module containing the real forward_prefill entry to count")
    parser.add_argument("--served-select2", action="store_true",
                        help="Explicitly use existing deterministic-order served select2; record the config")
    args = parser.parse_args()
    if args.served_select2:
        # The word is read at module import. Never change the unflagged default:
        # legacy selection uses warp atomic publication and can permute its set.
        os.environ["K31PF_FSTK_SEL2"] = "1"
    sys.path.insert(0, str(args.sglang_python.resolve()))
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    import flashinfer.decode as flashinfer_decode

    index_module = importlib.import_module("sglang.srt.layers.attention.dsa.dsa_indexer")
    candidate = importlib.import_module(args.candidate_module)
    plan_module = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.plan")
    served = importlib.import_module("sglang.kernels.ops.attention.dsa.fused_indexer_topk")
    dsa = importlib.import_module("sglang.srt.layers.attention.dsa_backend")
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import fused_store_index_k_cache
    from sglang.kernels.ops.kvcache.dsa_index_k_cache import GetKAndS
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.trtllm_mla_backend import make_persistent_multi_ctas_kv_counter_buffer
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.model_executor.r1210_control import R1210Control
    from sglang.srt.runtime_context import get_parallel

    for module in (index_module, candidate, plan_module, served, dsa):
        Path(module.__file__).resolve().relative_to(args.sglang_python.resolve())
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    if torch.cuda.get_device_capability(device) != (10, 7):
        raise RuntimeError("The served-path integration smoke requires Rubin SM107")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rows = sum(EXTENDS)
    output_path = args.out / "smoke_vport.json"
    counters = {"vport1": 0, "vport2": 0, "served_fused": 0, "attention_served": 0}
    active_arm = "setup"
    calls = []
    prepared = {}

    def counted(name, fn):
        @wraps(fn)
        def wrapped(*positional, **kwargs):
            if args.mode == "vport2":
                if name == "served_fused":
                    prepared[active_arm] = (positional[0].clone(), positional[3].clone())
                elif name == "vport2":
                    query, weights = positional[3:5]
                    prepared[active_arm] = (query.clone(), weights.reshape(rows, INDEX_HEADS).clone())
            result = fn(*positional, **kwargs)
            counters[name] += 1
            record = {"arm": active_arm, "implementation": name}
            if name == "served_fused":
                # Smoke-only synchronization: repaired rows still use the
                # legacy publisher even when the main select2 path is enabled.
                repaired = int(result.num_repaired.item())
                record["repaired_rows"] = repaired
                record["first_repaired_rows"] = result.repaired_rows[:min(repaired, 16)].cpu().tolist()
            calls.append(record)
            return result
        return wrapped

    candidate.forward_prefill = counted(args.mode, candidate.forward_prefill)
    served.fused_indexer_topk = counted("served_fused", served.fused_indexer_topk)
    flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla = counted(
        "attention_served", flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla
    )

    result = {
        "status": "RUNNING", "label": "synthetic real indexer + real consumer smoke",
        "switch": SWITCH, "mode": args.mode, "gpu": props.name, "sms": props.multi_processor_count,
        "served_selector": {"explicit_select2_flag": args.served_select2,
                            "K31PF_FSTK_SEL2": os.environ.get("K31PF_FSTK_SEL2", ""),
                            "effective_select2": served.K31PF_SEL2,
                            "K31PF_FSTK_TAU": os.environ.get("K31PF_FSTK_TAU", "")},
        "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rows": rows, "sequence_lengths": SEQUENCES, "extend_lengths": EXTENDS,
        "source": {"indexer": source(index_module), "candidate": source(candidate),
                   "plan": source(plan_module), "served": source(served), "backend": source(dsa)},
    }

    def save():
        result.update(counters=dict(counters), calls=calls)
        output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    try:
        def randn(*shape):
            return (torch.randn(*shape, device=device, generator=generator) * 0.5).to(torch.bfloat16)

        # Physical pages intentionally contain holes and use a nonidentity mapping.
        physical_pages = 2048
        page_order = ((torch.arange(physical_pages, device=device) * 73 + 37)
                      % physical_pages).to(torch.int32)
        block_table = torch.zeros(len(SEQUENCES), max(SEQUENCES) // PAGE,
                                  dtype=torch.int32, device=device)
        page_offset = 0
        req_ids, lengths, ks, positions, new_slots = [], [], [], [], []
        key_offset = 0
        for b, (seq_len, extend_len) in enumerate(zip(SEQUENCES, EXTENDS)):
            n_pages = (seq_len + PAGE - 1) // PAGE
            block_table[b, :n_pages] = page_order[page_offset:page_offset + n_pages]
            page_offset += n_pages
            pos = torch.arange(seq_len - extend_len, seq_len, device=device)
            req_ids.append(torch.full((extend_len,), b, dtype=torch.int32, device=device))
            lengths.append((pos + 1).to(torch.int32))
            ks.append(torch.full((extend_len,), key_offset, dtype=torch.int32, device=device))
            positions.append(pos)
            new_slots.append(block_table[b, pos // PAGE].long() * PAGE + pos % PAGE)
            key_offset += seq_len
        req_ids, lengths, ks = torch.cat(req_ids), torch.cat(lengths), torch.cat(ks)
        positions, new_slots = torch.cat(positions), torch.cat(new_slots)
        seq_cpu = torch.tensor(SEQUENCES, dtype=torch.int64)
        seq_gpu = seq_cpu.to(device=device, dtype=torch.int32)

        raw_index = torch.zeros(physical_pages, PAGE * (INDEX_DIM + 4),
                                dtype=torch.uint8, device=device)
        all_slots = torch.arange(physical_pages * PAGE, dtype=torch.int64, device=device)
        fused_store_index_k_cache(randn(physical_pages * PAGE, INDEX_DIM), raw_index,
                                  all_slots, PAGE)
        mla_kv = randn(physical_pages * PAGE, LATENT + ROPE).to(torch.float8_e4m3fn)
        pool = SimpleNamespace(
            index_page_size=PAGE, page_size=PAGE, index_kpool=1,
            index_head_dim=INDEX_DIM, quant_block_size=INDEX_DIM,
            get_index_k_with_scale_buffer=lambda layer_id: raw_index,
            get_broadcastable_index_k_with_scale_buffer=lambda layer_id: raw_index,
            get_key_buffer=lambda layer_id: mla_kv,
        )
        pool.get_index_k_scale_buffer = lambda layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len: GetKAndS.execute(
            pool, raw_index, page_indices, seq_len_tensor, seq_len_sum, max_seq_len
        )

        metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=lengths.clamp_max(TOPK),
            cache_seqlens_int32=lengths, max_seq_len_k=max(SEQUENCES),
            real_page_table=block_table, indexer_logical_page_table=None,
            token_to_batch_idx=req_ids, page_size=PAGE, page_table_1=None,
            dsa_seqlens_expanded=lengths, indexer_k_start_end=(ks, ks + lengths),
            indexer_seq_lens=seq_gpu, indexer_seq_lens_cpu=seq_cpu,
            dsa_extend_seq_lens_list=list(EXTENDS),
            paged_mqa_schedule_metadata=None, paged_mqa_ctx_lens_2d=None,
        )
        backend = dsa.DeepseekSparseAttnBackend.__new__(dsa.DeepseekSparseAttnBackend)
        backend.forward_metadata = metadata
        backend.dsa_prefill_impl = backend.dsa_decode_impl = "trtllm"
        backend.use_mha = False
        backend.dsa_index_kpool = 1
        backend.attn_dcp_size = backend.dcp_size = 1
        backend._trtllm_fused_q = True
        backend.kv_cache_dtype = torch.float8_e4m3fn
        backend.kv_lora_rank, backend.qk_rope_head_dim = LATENT, ROPE
        backend.qk_nope_head_dim = 128
        backend.physical_page_size, backend.kv_cache_dim = PAGE, LATENT + ROPE
        backend.use_fused_topk = True
        backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
        backend.dsa_index_topk = TOPK
        backend.dsa_packed_extend_topk = True
        backend.dsa_kv_cache_store_fp8 = True
        backend.hisparse_coordinator = None
        backend._trtllm_q_bufs = {}
        backend._trtllm_q_pad_graph = None
        backend.device = device
        backend.num_q_heads, backend.num_dcp_q_heads = MLA_HEADS, 128
        backend._multi_ctas_kv_counter_buffer = make_persistent_multi_ctas_kv_counter_buffer(device, 128, rows)
        backend.workspace_buffer = torch.zeros(args.workspace_mib * 1024 * 1024,
                                               dtype=torch.uint8, device=device)
        backend.token_to_kv_pool = pool
        layer = SimpleNamespace(layer_id=0, is_cross_attention=False, tp_q_head_num=MLA_HEADS,
                                head_dim=LATENT + ROPE, v_head_dim=LATENT,
                                k_scale_float=None, scaling=192 ** -0.5, mla_strided_out_ok=True)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, batch_size=len(SEQUENCES),
            extend_num_tokens=rows, extend_seq_lens_cpu=list(EXTENDS),
            extend_prefix_lens_cpu=[s-e for s, e in zip(SEQUENCES, EXTENDS)],
            seq_lens_cpu=seq_cpu, seq_lens=seq_gpu, out_cache_loc=new_slots,
            attn_cp_metadata=None, input_ids=None, k31_r1210=None,
        )

        class TupleProjection(torch.nn.Linear):
            def forward(self, tensor):
                return super().forward(tensor), None

        indexer = index_module.Indexer.__new__(index_module.Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.wq_b = TupleProjection(64, INDEX_HEADS * INDEX_DIM, bias=False,
                                      device=device, dtype=torch.bfloat16)
        indexer.wk = TupleProjection(128, INDEX_DIM, bias=False,
                                    device=device, dtype=torch.bfloat16)
        indexer.k_norm = torch.nn.LayerNorm(INDEX_DIM, elementwise_affine=False,
                                          device=device, dtype=torch.bfloat16)
        indexer.weights_proj = torch.nn.Linear(128, INDEX_HEADS, bias=False,
                                              device=device, dtype=torch.bfloat16)
        indexer.n_heads, indexer.head_dim, indexer.rope_head_dim = INDEX_HEADS, INDEX_DIM, 0
        indexer.index_topk, indexer.softmax_scale = TOPK, INDEX_DIM ** -0.5
        indexer.skip_rope, indexer.bf16_head_gate = True, True
        indexer.apply_hadamard = indexer.use_dsa_indexer_fusion = False
        indexer.use_aiter_fused_fp8_writer = indexer.use_gfx950_fused_indexer = False
        indexer.dsa_enable_prefill_cp = False
        indexer.num_init_tokens = indexer.num_local_tokens = 0
        indexer.tp_split_min_rows = indexer.alt_stream = indexer._wk_gate_weight = None
        indexer.block_size, indexer.scale_fmt = INDEX_DIM, None
        indexer._fused_topk_ready = True
        indexer._mqa_logits_budget_bytes[0] = args.workspace_mib * 1024 * 1024
        hidden_states, q_lora = randn(rows, 128), randn(rows, 64)
        q_nope, q_rope = randn(rows, MLA_HEADS, LATENT), randn(rows, MLA_HEADS, ROPE)

        control_path = args.out / "r1210-control.json"
        control = R1210Control(str(control_path), stage=0, boot_h8=False, boot_indexer="")
        forward_id = 0

        def run(arm, enabled, runtime=True):
            nonlocal active_arm, forward_id
            active_arm = arm
            before = dict(counters)
            batch.k31_r1210 = None
            selector = args.mode if enabled else ""
            if runtime:
                pending = control_path.with_suffix(".tmp")
                pending.write_text(json.dumps({"arm": arm, SWITCH: selector,
                                               "SGLANG_DSA_PREFILL_H8": "0"}))
                pending.replace(control_path)
                forward_id += 1
                control.begin_forward(batch, forward_id)
            # Opposite static selector proves the frozen file setting wins.
            static_selector = ("" if enabled else args.mode) if runtime else selector
            with switch_value(static_selector):
                indices = indexer.forward_cuda(hidden_states, q_lora, positions, batch,
                                               0, use_cuda_graph=False)
                output = backend.forward_extend(
                    q=q_nope, k=None, v=None, layer=layer, forward_batch=batch,
                    save_kv_cache=False, q_rope=q_rope, k_rope=None,
                    topk_indices=indices, cos_sin_cache=None,
                )
                torch.cuda.synchronize(device)
            actual = {key: counters[key] - before[key] for key in counters}
            expected = {"vport1": int(enabled and args.mode == "vport1"),
                        "vport2": int(enabled and args.mode == "vport2"),
                        "served_fused": int(not enabled),
                        "attention_served": 1}
            if actual != expected:
                raise RuntimeError(f"{arm}: wrong real dispatch counts {actual}, expected {expected}")
            valid = lengths.clamp_max(TOPK)
            col = torch.arange(TOPK, device=device)[None, :]
            mask = col < valid[:, None]
            if not torch.equal(indices >= 0, mask):
                raise RuntimeError(f"{arm}: invalid selection length or -1 padding")
            logical_pages = torch.full((len(SEQUENCES), physical_pages), -1,
                                       dtype=torch.int32, device=device)
            for b, seq_len in enumerate(SEQUENCES):
                n_pages = (seq_len + PAGE - 1) // PAGE
                logical_pages[b, block_table[b, :n_pages].long()] = torch.arange(n_pages, device=device, dtype=torch.int32)
            safe = indices.clamp_min(0).long()
            logical = logical_pages[req_ids[:, None].long(), safe // PAGE].long() * PAGE + safe % PAGE
            if bool(((logical < 0) | (logical >= lengths[:, None]))[mask].any()):
                raise RuntimeError(f"{arm}: selection is outside its request's causal window")
            sorted_indices = indices.sort(dim=-1).values
            duplicate = (sorted_indices[:, 1:] == sorted_indices[:, :-1]) & (sorted_indices[:, 1:] >= 0)
            if bool(duplicate.any()) or not bool(torch.isfinite(output).all()):
                raise RuntimeError(f"{arm}: duplicate selections or nonfinite attention")
            info = {"actual_calls": actual, "expected_calls": expected,
                    "index_shape": list(indices.shape), "output_shape": list(output.shape),
                    "finite": True, "physical_mapping_and_padding": "PASS"}
            if runtime:
                control.end_forward()
                info["engine_snapshot"] = control.snapshot("SMOKE")
                count = info["engine_snapshot"]["counts"]
                expected_indexer = {args.mode if enabled else "served": 1}
                if count["forwards"] != 1 or count["indexer_calls"] != expected_indexer:
                    raise RuntimeError(f"{arm}: wrong engine indexer counts {count}")
                if count["h8_calls"] != 0 or count["trtllm_calls"] != 1:
                    raise RuntimeError(f"{arm}: consumer selector changed {count}")
            result.setdefault("arms", {})[arm] = info
            save()
            print(json.dumps({"part": "arm", "arm": arm, **info}), flush=True)
            return indices.clone(), output.clone(), raw_index.clone()

        with ExitStack() as stack:
            stack.enter_context(get_parallel().override(attn_dcp_size=1, attn_tp_size=1,
                                                       attn_tp_group=SimpleNamespace(world_size=1)))
            stack.enter_context(forward_context(ForwardContext(attn_backend=backend)))
            stack.enter_context(envs.SGLANG_DSA_FUSE_TOPK.override(True))
            stack.enter_context(envs.SGLANG_DSA_TOPK_BROADCAST.override(False))
            stack.enter_context(envs.SGLANG_DSA_FUSED_INDEXER_TOPK_MIN_MEAN_KEYS.override(0))
            stack.enter_context(envs.SGLANG_DSA_FUSED_INDEXER_TOPK_CHECK_INTERVAL.override(0))
            stack.enter_context(envs.SGLANG_DSA_MLA_PREFILL_STRIDED_OUT.override(True))
            stack.enter_context(envs.SGLANG_DSA_PREFILL_H8.override(False))
            off1 = run("off1", False)
            on = run("on", True)
            off2 = run("off2", False)

        def same_bytes(a, b):
            return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

        def stats(values):
            return {"rows": values.numel(), "min": float(values.min()),
                    "p1": float(torch.quantile(values, 0.01)), "mean": float(values.mean())}

        def set_overlap(reference, actual):
            sorted_reference = reference.sort(dim=-1).values.contiguous()
            at = torch.searchsorted(sorted_reference, actual.contiguous()).clamp_max(TOPK - 1)
            intersection = ((sorted_reference.gather(1, at) == actual) & (actual >= 0)).sum(dim=-1)
            return intersection.float() / lengths.clamp_max(TOPK)

        result["off_index_bitwise_equal"] = same_bytes(off1[0], off2[0])
        result["off_attention_bitwise_equal"] = same_bytes(off1[1], off2[1])
        index_diff = off1[0] != off2[0]
        set_diff = off1[0].sort(dim=-1).values != off2[0].sort(dim=-1).values
        attention_diff = off1[1].float() - off2[1].float()
        attention_row_diff = attention_diff.reshape(rows, -1).abs().amax(dim=-1)
        changed_rows = index_diff.any(dim=-1).nonzero().flatten()[:8].cpu().tolist()
        result["off_repeat_diagnostics"] = {
            "selection_sets_equal": not bool(set_diff.any()),
            "set_different_rows": int(set_diff.any(dim=-1).sum()),
            "raw_order_different_rows": int(index_diff.any(dim=-1).sum()),
            "raw_order_different_entries": int(index_diff.sum()),
            "off2_vs_off1_overlap": stats(set_overlap(off1[0], off2[0])),
            "index_cache_off1_off2_bitwise_equal": same_bytes(off1[2], off2[2]),
            "index_cache_off1_on_bitwise_equal": same_bytes(off1[2], on[2]),
            "attention_different_rows": int((attention_row_diff > 0).sum()),
            "attention_different_elements": int((attention_diff != 0).sum()),
            "attention_max_abs": float(attention_diff.abs().max()),
            "attention_rel_l2": float(attention_diff.norm() / off1[1].float().norm().clamp_min(1e-30)),
            "attention_different_rows_with_identical_index_order": int(
                ((attention_row_diff > 0) & ~index_diff.any(dim=-1)).sum()),
            "first_changed_rows": [
                {"row": row, "off1_first16": off1[0][row, :16].cpu().tolist(),
                 "off2_first16": off2[0][row, :16].cpu().tolist(),
                 "attention_max_abs": float(attention_row_diff[row])}
                for row in changed_rows
            ],
        }
        overlap = set_overlap(off1[0], on[0])
        result["on_vs_served_overlap"] = {"all_rows": stats(overlap),
                                          "long_rows": stats(overlap[lengths > TOPK])}
        result["on_attention_vs_off"] = {
            "bitwise_equal": same_bytes(on[1], off1[1]),
            "max_abs": float((on[1].float() - off1[1].float()).abs().max()),
        }
        result["actual_candidate_dispatch_per_arm"] = [
            result["arms"][arm]["actual_calls"][args.mode] for arm in ("off1", "on", "off2")
        ]
        if args.mode == "vport2":
            result["vport2_served_preparation"] = {
                "q_fp8_bitwise_equal": same_bytes(prepared["off1"][0], prepared["on"][0]),
                "folded_weights_bitwise_equal": same_bytes(prepared["off1"][1], prepared["on"][1]),
                "query_dtype": str(prepared["on"][0].dtype),
                "weight_dtype": str(prepared["on"][1].dtype),
            }
        # Persist the diagnosis even when the strict bitwise gate fails. A set
        # match is useful evidence, but never substitutes for this requirement.
        save()
        print(json.dumps({"part": "off_repeat_diagnostics",
                          **result["off_repeat_diagnostics"]}), flush=True)
        if args.mode == "vport2" and not all(
            result["vport2_served_preparation"][name]
            for name in ("q_fp8_bitwise_equal", "folded_weights_bitwise_equal")
        ):
            raise RuntimeError("V2 inputs differ from actual served Q/weight preparation")
        if not result["off_index_bitwise_equal"] or not result["off_attention_bitwise_equal"]:
            raise RuntimeError("OFF1 and OFF2 are not bitwise identical; see off_repeat_diagnostics")
        result["status"] = "PASS: real file-controlled indexer and consumer; OFF repeat bitwise equal"
        result["accuracy_verdict"] = "none; numerics-changing synthetic integration smoke"
        save()
        print(json.dumps({"part": "done", "status": result["status"],
                          "overlap": result["on_vs_served_overlap"], "out": str(output_path)}), flush=True)
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    main()
