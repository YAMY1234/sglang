#!/usr/bin/env python3
"""Run the real SGLang DSA prefill backend with physical H8 off/on/off.

Run only inside the K3.1 container on an allocated Rubin GPU, after the
default-off SGLANG_DSA_PREFILL_H8 hook has been added. No model weights,
distributed process group, GPU allocation, or remote access are needed.
Fixtures replace model-runner state only; all imports and GPU kernels are real.
This is a synthetic backend integration smoke, never a timing/accuracy claim.
"""

import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


SWITCH = "SGLANG_DSA_PREFILL_H8"
HEADS, LATENT, ROPE, TOPK, PAGE = 96, 512, 64, 2048, 64
LENGTHS = (1, 63, 64, 65, 2048)
SCALE = 192 ** -0.5


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Small JSON evidence directory")
    parser.add_argument("--sglang-python", type=Path, required=True,
                        help="Worktree's python directory; prepended before importing SGLang")
    parser.add_argument("--rows", type=int, default=0,
                        help="0 selects 2*SMs+7; explicit value must exceed the SM count")
    parser.add_argument("--seed", type=int, default=1210)
    parser.add_argument("--workspace-mib", type=int, default=512)
    parser.add_argument("--candidate-module",
                        default="sglang.kernels.ops.attention.dsa.sparse_mla_h8")
    parser.add_argument("--candidate-entry", default="sparse_mla_prefill_h8_physical")
    parser.add_argument("--runtime-control", action="store_true",
                        help="Compare file-controlled off/on/off to static off/on")
    return parser.parse_args()


def source(module):
    path = Path(module.__file__).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@contextmanager
def switch_value(value):
    previous = os.environ.get(SWITCH)
    os.environ[SWITCH] = str(value)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = previous


def main():
    args = arguments()
    if args.sglang_python is not None:
        sys.path.insert(0, str(args.sglang_python.resolve()))

    # Every import resolves a real module. Wrappers below execute the original
    # function unchanged and record entry counts; no kernel is mocked.
    import torch
    import flashinfer.decode as flashinfer_decode

    candidate = importlib.import_module(args.candidate_module)
    qprep = importlib.import_module("sglang.kernels.ops.attention.mla_qk_prep")
    counters = {"h8": 0, "flashinfer": 0, "concat_cast": 0}
    call_records = []
    active_arm = "setup"

    def counted(name, original):
        @wraps(original)
        def wrapped(*positional, **kwargs):
            counters[name] += 1
            record = {"arm": active_arm, "entry": name}
            if name == "h8":
                query = positional[0] if positional else kwargs.get("q8")
                record.update(query_shape=list(query.shape), query_dtype=str(query.dtype))
            elif name == "concat_cast":
                out, qn, qr = positional[:3]
                record.update(output_shape=list(out.shape),
                              input_dtypes=[str(qn.dtype), str(qr.dtype)])
            else:
                record.update(query_shape=list(kwargs["query"].shape),
                              backend=kwargs.get("backend"))
            call_records.append(record)
            return original(*positional, **kwargs)
        return wrapped

    original_h8 = getattr(candidate, args.candidate_entry)
    wrapped_h8 = counted("h8", original_h8)
    setattr(candidate, args.candidate_entry, wrapped_h8)
    original_qprep = qprep.concat_and_cast_q_fp8_heads
    wrapped_qprep = counted("concat_cast", original_qprep)
    qprep.concat_and_cast_q_fp8_heads = wrapped_qprep
    flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla = counted(
        "flashinfer", flashinfer_decode.trtllm_batch_decode_with_kv_cache_mla
    )

    dsa = importlib.import_module("sglang.srt.layers.attention.dsa_backend")
    # Handle an alias already imported through real package initialization.
    for name, value in tuple(vars(dsa).items()):
        if value is original_h8:
            setattr(dsa, name, wrapped_h8)
        elif value is original_qprep:
            setattr(dsa, name, wrapped_qprep)

    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.trtllm_mla_backend import (
        make_persistent_multi_ctas_kv_counter_buffer,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.r1210_control import R1210Control

    if args.sglang_python is not None:
        Path(dsa.__file__).resolve().relative_to(args.sglang_python.resolve())
        Path(candidate.__file__).resolve().relative_to(args.sglang_python.resolve())
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    if torch.cuda.get_device_capability(device) != (10, 7):
        raise RuntimeError("This physical H8 smoke requires Rubin SM107")
    rows = args.rows or (2 * props.multi_processor_count + 7)
    if rows <= props.multi_processor_count or rows < len(LENGTHS):
        raise ValueError("rows must exceed SM count and cover all five valid lengths")
    if args.workspace_mib <= 0:
        raise ValueError("workspace-mib must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    result = {
        "label": "backend integration smoke; synthetic tensors; no full-model accuracy",
        "status": "RUNNING", "switch": SWITCH, "base_reference": "63be424223",
        "gpu": props.name, "sms": props.multi_processor_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__, "rows": rows, "lengths": list(LENGTHS),
        "scale": SCALE, "source": {"backend": source(dsa), "candidate": source(candidate),
                                    "qprep": source(qprep)},
        "runtime_control": args.runtime_control,
    }
    output_path = args.out / "smoke_backend.json"

    def save():
        result["calls"] = call_records
        result["counters"] = dict(counters)
        output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    print(json.dumps({"part": "start", "rows": rows, "sms": props.multi_processor_count,
                      "valid_lengths": LENGTHS, "scale": SCALE}), flush=True)

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        generator = torch.Generator(device=device).manual_seed(args.seed)
        q_nope = (torch.randn(rows, HEADS, LATENT, device=device, generator=generator)
                  * 0.5).to(torch.bfloat16)
        q_rope = (torch.randn(rows, HEADS, ROPE, device=device, generator=generator)
                  * 0.5).to(torch.bfloat16)

        # Three independent 4096-token requests, in 64-token pages. This affine
        # permutation uses unique physical pages and intentionally leaves holes.
        physical_pages, requests, pages_per_request = 256, 3, 64
        page_order = ((torch.arange(physical_pages, device=device) * 73 + 37)
                      % physical_pages).to(torch.int32)
        block_table = page_order[:requests * pages_per_request].view(requests, -1)
        kv_rows = (torch.randn(physical_pages * PAGE, LATENT + ROPE,
                               device=device, generator=generator) * 0.5).to(torch.float8_e4m3fn)
        row = torch.arange(rows, device=device)
        slot = torch.arange(TOPK, device=device)
        lengths = torch.tensor(LENGTHS, dtype=torch.int32, device=device)[row % len(LENGTHS)]
        req_ids = row % requests
        contexts = torch.where(lengths == TOPK, 4096, lengths).to(torch.int32)
        # Short rows enumerate every key, cyclically reordered. Full rows use a
        # no-duplicate subset of 4096 keys. Valid values are always first.
        logical = (slot[None, :] + row[:, None] * 17) % contexts[:, None]
        physical = (block_table[req_ids[:, None], logical // PAGE].long() * PAGE
                    + logical % PAGE)
        indices = torch.where(slot[None, :] < lengths[:, None], physical, -1).to(torch.int32).contiguous()
        result["mapping"] = {
            "requests": requests, "logical_tokens_per_request": pages_per_request * PAGE,
            "physical_pages": physical_pages, "page_size": PAGE,
            "page_permutation": "(logical_page*73+37)%256",
            "first_request_first_pages": block_table[0, :8].tolist(),
            "valid_slots": int((indices >= 0).sum()),
            "invalid_tail_value": -1,
        }

        backend = dsa.DeepseekSparseAttnBackend.__new__(dsa.DeepseekSparseAttnBackend)
        backend.forward_metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=lengths, cache_seqlens_int32=contexts,
            max_seq_len_k=int(contexts.max()), real_page_table=block_table,
            token_to_batch_idx=req_ids.to(torch.int32), page_size=PAGE,
        )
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
        backend._trtllm_q_bufs = {}
        backend._trtllm_q_pad_graph = None
        backend.device = device
        backend.num_q_heads, backend.num_dcp_q_heads = HEADS, 128
        backend._multi_ctas_kv_counter_buffer = make_persistent_multi_ctas_kv_counter_buffer(
            device, 128, rows
        )
        backend.workspace_buffer = torch.zeros(args.workspace_mib * 1024 * 1024,
                                               dtype=torch.uint8, device=device)
        backend.token_to_kv_pool = SimpleNamespace(get_key_buffer=lambda layer_id: kv_rows)
        layer = SimpleNamespace(layer_id=0, is_cross_attention=False, tp_q_head_num=HEADS,
                                head_dim=LATENT + ROPE, v_head_dim=LATENT,
                                k_scale_float=None, scaling=SCALE, mla_strided_out_ok=True)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND,
                                extend_num_tokens=rows,
                                extend_prefix_lens_cpu=[4096] * requests,
                                k31_r1210=None)
        control_path = args.out / "r1210-control.json"
        control = R1210Control(str(control_path), stage=0, boot_h8=False,
                               boot_indexer="static")
        forward_id = 0

        def run(arm, enabled, runtime=False):
            nonlocal active_arm, forward_id
            active_arm = arm
            before = dict(counters)
            batch.k31_r1210 = None
            if runtime:
                pending = control_path.with_suffix(".tmp")
                pending.write_text(json.dumps({"arm": arm, SWITCH: str(enabled),
                                               "SGLANG_K31_IDX_R1210": f"idx-{arm}"}))
                pending.replace(control_path)
                forward_id += 1
                control.begin_forward(batch, forward_id)
            # Opposite static env proves that the file snapshot selects the path.
            static_value = 1 - enabled if runtime else enabled
            with switch_value(static_value), envs.SGLANG_DSA_MLA_PREFILL_STRIDED_OUT.override(True):
                output = backend.forward_extend(
                    q=q_nope, k=None, v=None, layer=layer, forward_batch=batch,
                    save_kv_cache=False, q_rope=q_rope, k_rope=None,
                    topk_indices=indices, cos_sin_cache=None,
                )
                torch.cuda.synchronize(device)
            if runtime:
                control.end_forward()
            expected = {"h8": int(bool(enabled)), "flashinfer": int(not enabled), "concat_cast": 1}
            actual = {key: counters[key] - before[key] for key in counters}
            info = {"shape": list(output.shape), "dtype": str(output.dtype),
                    "strides": list(output.stride()), "finite": bool(torch.isfinite(output).all()),
                    "expected_calls": expected, "actual_calls": actual}
            if runtime:
                info["engine_snapshot"] = control.snapshot("SMOKE")
                own = info["engine_snapshot"]["counts"]
                if (own["forwards"], own["h8_calls"], own["trtllm_calls"]) != (
                        1, enabled, 1 - enabled):
                    raise RuntimeError(f"{arm}: wrong engine counters: {own}")
            result.setdefault("arms", {})[arm] = info
            save()
            print(json.dumps({"part": "arm", "arm": arm, **info}), flush=True)
            if actual != expected:
                raise RuntimeError(f"{arm}: wrong backend path: {actual}, expected {expected}")
            if output.dtype != torch.bfloat16 or not info["finite"]:
                raise RuntimeError(f"{arm}: output must be finite BF16")
            if tuple(output.shape) not in ((rows, HEADS, LATENT), (rows, 1, HEADS, LATENT)):
                raise RuntimeError(f"{arm}: unexpected output shape {tuple(output.shape)}")
            return output.reshape(rows, HEADS, LATENT).clone()

        static_off = run("static_off", 0) if args.runtime_control else None
        static_on = run("static_on", 1) if args.runtime_control else None
        off1 = run("off1", 0, runtime=args.runtime_control)
        on = run("on", 1, runtime=args.runtime_control)
        off2 = run("off2", 0, runtime=args.runtime_control)

        def errors(actual, reference):
            a, b = actual.float(), reference.float()
            difference = (a - b).abs()
            per_head_abs = difference.amax(dim=(0, 2))
            per_head_rel = (difference / b.abs().clamp_min(1e-3)).amax(dim=(0, 2))
            per_head_l2 = difference.square().sum(dim=(0, 2)).sqrt() / b.square().sum(dim=(0, 2)).sqrt().clamp_min(1e-30)
            return {
                "max_abs": float(difference.max()),
                "max_rel": float((difference / b.abs().clamp_min(1e-3)).max()),
                "relative_denominator_floor": 1e-3,
                "rel_l2": float(difference.norm() / b.norm().clamp_min(1e-30)),
                "different_elements": int((difference != 0).sum()),
                "per_head_max_abs": per_head_abs.tolist(),
                "per_head_max_rel": per_head_rel.tolist(),
                "per_head_rel_l2": per_head_l2.tolist(),
            }

        def same_bytes(a, b):
            return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

        if args.runtime_control:
            result["runtime_equals_static"] = {
                "off1": same_bytes(off1, static_off),
                "on": same_bytes(on, static_on),
                "off2": same_bytes(off2, static_off),
            }
            if not all(result["runtime_equals_static"].values()):
                raise RuntimeError("File-controlled outputs differ from static outputs")

        result["errors"] = {"on_vs_off1": errors(on, off1), "off2_vs_off1": errors(off2, off1)}
        result["per_length"] = {}
        for length in LENGTHS:
            mask = lengths == length
            result["per_length"][str(length)] = {
                "rows": int(mask.sum()), "on_vs_off1": errors(on[mask], off1[mask]),
            }
        # Five reference rows, one per valid length, using exactly the FP8
        # values produced by the served concat/cast and the physical KV slots.
        q8 = torch.cat((q_nope[:len(LENGTHS)], q_rope[:len(LENGTHS)]), dim=-1).to(torch.float8_e4m3fn)
        reference = []
        kv_fp32 = kv_rows.float()
        for row_id, length in enumerate(LENGTHS):
            keys = kv_fp32[indices[row_id, :length].long()]
            score = (q8[row_id].float() @ keys.T) * SCALE
            reference.append(torch.softmax(score, dim=-1) @ keys[:, :LATENT])
        reference = torch.stack(reference)
        result["reference"] = {
            "rows": list(range(len(LENGTHS))), "valid_lengths": list(LENGTHS),
            "dtype": "float32; TF32 disabled", "off1_vs_fp32": errors(off1[:len(LENGTHS)], reference),
            "on_vs_fp32": errors(on[:len(LENGTHS)], reference),
        }
        control_equal, on_equal = same_bytes(off1, off2), same_bytes(off1, on)
        result["off_repeat_bitwise_equal"] = control_equal
        result["on_vs_off_bitwise_equal"] = on_equal
        result["numerics"] = ("bitwise equal to served output" if on_equal else
                              "numerics changed: needs accuracy run")
        if not control_equal:
            raise RuntimeError("Served off/off control changed outputs in one process")
        result["status"] = "PASS: real dispatch, finite outputs, deterministic off/off control"
        result["accuracy_gate"] = "not run; errors reported, no full-model accuracy claim"
        save()
        print(json.dumps({"part": "done", "status": result["status"],
                          "numerics": result["numerics"],
                          "on_vs_off_max_abs": result["errors"]["on_vs_off1"]["max_abs"],
                          "out": str(output_path)}), flush=True)
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    main()
