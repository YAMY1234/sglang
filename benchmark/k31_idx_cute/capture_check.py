"""Compare idx-cute with served on reconstructed i1b BF16 indexer captures.

Run on the cluster containing the captures; this script never writes tensors.
Default coverage is every captured query snapshot. --max-per-layer 3 selects
the first, middle, and last context lengths for each layer, not three adjacent
chunks. Every preceding key chunk of a selected prompt is still reconstructed.

Schema/source: kern-decode/bin/attnmass/capture_hook3.py and
evidence/numerics-audit.md. Captures are before FP8 quantization, so this is a
new-vs-served comparison on identical reconstructed inputs, not an assertion
that the original run's FP8 arguments have been recovered byte-for-byte.
"""

import argparse
import collections
import dataclasses
import json
import os
from pathlib import Path
import re
import struct
import sys
import time

import torch


DEFAULT_CAP = (
    "/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/"
    "kroof1/idx-b1/runs/i1b/cap"
)
FILE_RE = re.compile(r"L(\d+)-(\d+)\.pt$")


def emit(**record):
    print(json.dumps({"t": time.time(), **record}), flush=True)


def load(path):
    # The writer uses torch.save's default zip format. mmap keeps the inventory
    # pass from reading all BF16 key/query payloads, which can total many GB.
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


@dataclasses.dataclass
class Snapshot:
    path: Path
    layer: int
    counter: int
    prompt: int
    start: int
    end: int
    rows: int
    query_min: int | None
    query_max: int | None
    pairs: int
    wsrc: str
    block_size: int
    scale_fmt: str | None
    softmax_scale: float
    seq_lens: list | None

    def metadata(self):
        return {**dataclasses.asdict(self), "path": str(self.path),
                "chunk_segments_new_prefix": [[self.end - self.start, self.start]],
                "segment_scope": "this captured single-request chunk; not formal 9-node metadata"}


def inventory(root, layers):
    files = []
    for path in root.glob("L*-*.pt"):
        match = FILE_RE.fullmatch(path.name)
        if match and (not layers or int(match[1]) in layers):
            files.append((int(match[1]), int(match[2]), path))
    groups = collections.defaultdict(list)
    for layer, counter, path in sorted(files):
        c = load(path)
        pos = c["positions"].reshape(-1).long()
        selected = c["rows"].reshape(-1).long()
        if not pos.numel():
            raise ValueError(f"{path}: empty key chunk")
        start, end = int(pos[0]), int(pos[-1]) + 1
        if not torch.equal(pos, torch.arange(start, end, dtype=torch.int64)):
            raise ValueError(f"{path}: noncontiguous positions; single-request prompt reconstruction is required")
        if int(c["layer_id"]) != layer or c["key"].shape != (len(pos), 128):
            raise ValueError(f"{path}: layer or key dimensions do not match capture metadata")
        if c["query"].shape != (len(selected), 32, 128) or c["w"].shape != (len(selected), 32):
            raise ValueError(f"{path}: expected query [sampled_rows,32,128] and w [sampled_rows,32]")
        if int(c["n_heads"]) != 32 or int(c["block_size"]) != 128:
            raise ValueError(f"{path}: this kernel requires n_heads=32 and block_size=128")
        if selected.numel() and (int(selected.min()) < 0 or int(selected.max()) >= len(pos)):
            raise ValueError(f"{path}: sampled rows are outside this key chunk")
        previous = groups[layer][-1] if groups[layer] else None
        if start == 0:
            prompt = 0 if previous is None else previous.prompt + 1
        elif previous is None or previous.end != start:
            raise ValueError(f"{path}: incomplete prefix: chunk starts at {start}, previous end is {None if previous is None else previous.end}")
        else:
            prompt = previous.prompt
        query_pos = pos[selected]
        groups[layer].append(Snapshot(
            path=path, layer=layer, counter=counter, prompt=prompt,
            start=start, end=end, rows=len(selected),
            query_min=int(query_pos.min()) if len(selected) else None,
            query_max=int(query_pos.max()) if len(selected) else None,
            pairs=int((query_pos + 1).sum()),
            wsrc=c["wsrc"], block_size=int(c["block_size"]),
            scale_fmt=c["scale_fmt"], softmax_scale=float(c["softmax_scale"]),
            seq_lens=None if c.get("seq_lens") is None else c["seq_lens"].reshape(-1).tolist(),
        ))
    if not groups:
        raise ValueError(f"No indexer captures match {root} and layers={sorted(layers)}")
    return groups


def choose(snapshots, maximum):
    eligible = sorted((s for s in snapshots if s.rows), key=lambda s: (s.query_max, s.counter))
    if not maximum or maximum >= len(eligible):
        return {s.counter for s in eligible}
    if maximum == 1:
        indices = [len(eligible) // 2]
    else:
        indices = [round(i * (len(eligible) - 1) / (maximum - 1)) for i in range(maximum)]
    return {eligible[i].counter for i in indices}


def coverage(snapshots, selected):
    return dict(available_snapshots=len(snapshots),
                available_query_snapshots=sum(s.rows > 0 for s in snapshots),
                available_rows=sum(s.rows for s in snapshots),
                available_pairs=sum(s.pairs for s in snapshots),
                available_chunk_rows=sum(s.end - s.start for s in snapshots),
                selected_snapshots=sum(s.counter in selected for s in snapshots),
                selected_rows=sum(s.rows for s in snapshots if s.counter in selected),
                selected_pairs=sum(s.pairs for s in snapshots if s.counter in selected),
                checked_snapshots=0, checked_rows=0, checked_pairs=0,
                mismatch_rows=0, unhealthy_snapshots=0)


def quantize_keys(key, c, method):
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant

    key = key.to(device="cuda", dtype=torch.bfloat16).contiguous()
    if method == "act-quant":
        q, s = act_quant(key, int(c["block_size"]), c["scale_fmt"])
        return q, s.reshape(-1)
    # Invoke the real serving writer: normal FP32 K scales, amax floor 1e-4,
    # and x * reciprocal(scale). act_quant with scale_fmt would round scales.
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import fused_store_index_k_cache

    pages = (len(key) + 63) // 64
    packed = torch.empty((pages, 64 * 132), dtype=torch.uint8, device="cuda")
    loc = torch.arange(len(key), dtype=torch.int64, device="cuda")
    fused_store_index_k_cache(key, packed, loc, 64)
    q = packed[:, :64 * 128].contiguous().view(torch.float8_e4m3fn).reshape(-1, 128)[:len(key)].contiguous()
    s = packed[:, 64 * 128:].contiguous().view(torch.float32).reshape(-1)[:len(key)].contiguous()
    return q, s


def fixture_from_capture(c, keys, scales, raw_gate_rounding):
    # Reuse the same candidate/baseline/check implementation as synthetic runs.
    # Only replace Fixture's random tensor and segment construction.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench import Fixture, ScorePlan, make_ws, served
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant

    f = Fixture.__new__(Fixture)
    f.capture_rows = c["rows"].reshape(-1).long()
    pos = c["positions"].reshape(-1)[c["rows"].long()].long()
    ends = (pos + 1).tolist()
    f.T, f.N = len(ends), len(keys)
    f.pairs = sum(ends)
    query = c["query"].to(device="cuda", dtype=torch.bfloat16).contiguous()
    f.q, qscale = act_quant(query, int(c["block_size"]), c["scale_fmt"])
    weights = c["w"].to(device="cuda", dtype=torch.float32).contiguous()
    if c["wsrc"] == "weights_raw":
        if raw_gate_rounding == "bf16":
            weights = (weights.to(torch.bfloat16) * float(c["n_heads"]) ** -0.5).float()
        else:
            weights = weights * float(c["n_heads"]) ** -0.5
    elif c["wsrc"] != "project_and_scale_head_gates":
        raise ValueError(f"Unknown gate source {c['wsrc']!r}; cannot reconstruct weights")
    # Keep the serving operation order, including each FP32 multiplication.
    f.w = (weights.unsqueeze(-1) * qscale * float(c["softmax_scale"])).squeeze(-1).contiguous()
    f.k, f.s = keys, scales
    f.plan = ScorePlan([0] * f.T, ends, "cuda", packed=os.environ.get("IDX_PACKED", "0") == "1")
    f.ks = f.plan.starts
    f.ke = torch.tensor(ends, dtype=torch.int32, device="cuda")
    f.rb = torch.zeros(f.T, dtype=torch.int32, device="cuda")
    f.pt = torch.arange((max(ends) + 63) // 64, dtype=torch.int32, device="cuda")[None, :]
    f.ws = torch.empty(f.T * served.scratch_bytes_per_row(f.N) + served.workspace_fixed_bytes(f.N), dtype=torch.uint8, device="cuda")
    f.served_out = torch.empty((f.T, 2048), dtype=torch.int32, device="cuda")
    f.stats = torch.zeros(served.NUM_STATS, dtype=torch.int64, device="cuda")
    f.sel, f.fast_ws = make_ws(f.T, max(ends), "cuda")
    f.bound = torch.empty_like(f.sel.boundary_idx)
    f.fallback = None
    try:
        from cute_indexer_fallback import ServedOverflowWorkspace
        f.fallback = ServedOverflowWorkspace.allocate(f.T, f.N, "cuda")
    except ImportError:
        pass
    return f


def output_health(output, lengths):
    ordered = output.sort(1).values
    duplicates = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    bad = (output < -1) | (output >= lengths[:, None])
    pads = (output == -1).sum(1)
    return dict(duplicate_rows=int(duplicates.any(1).sum()), invalid_index_rows=int(bad.any(1).sum()),
                wrong_padding_rows=int((pads != (2048 - lengths).clamp_min(0)).sum()))


def ordered_bits(x):
    bits = struct.unpack("I", struct.pack("f", x))[0]
    return (~bits & 0xFFFFFFFF) if bits & 0x80000000 else bits | 0x80000000


def check(f):
    from bench import served

    result = f.check()
    result["served_unrepaired"] = int(f.stats[served.STAT_UNREPAIRED])
    result["output_health"] = {
        "served": output_health(f.served_out, f.plan.row_len),
        "cute": output_health(f.sel.out, f.plan.row_len),
    }
    for diag in result.get("diagnostics", []):
        row = diag["row"]
        a = set(f.served_out[row].tolist())
        b = set(f.sel.out[row].tolist())
        diag["lost_count"], diag["extra_count"] = len(a - b), len(b - a)
        lo, ex = diag.get("lost_scores", []), diag.get("extra_scores", [])
        if lo and ex:
            diag["reported_scores_absolute_gap"] = abs(min(lo) - max(ex))
            diag["reported_scores_ulp_gap"] = abs(ordered_bits(min(lo)) - ordered_bits(max(ex)))
        diag["score_reference"] = "deep_gemm.fp8_mqa_logits; served output sets remain the primary reference"
        diag["score_list_limit"] = 16
    result["numerics"] = "exact selected sets" if result["mismatch_rows"] == 0 else "numerics changed: needs accuracy run"
    return result


def original_topk_check(f, snap):
    path = snap.path.parent / "mla" / snap.path.name
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    c = load(path)
    if c.get("topk") is None or c.get("topk_hit") != 1.0 or not c.get("pos_match"):
        return {"status": "unusable slot mapping", "path": str(path), "topk_hit": c.get("topk_hit"), "topk_how": c.get("topk_how"), "pos_match": c.get("pos_match")}
    original = c["topk"].to(device="cuda", dtype=torch.int32)
    if not torch.equal(c["rows"].reshape(-1).long(), f.capture_rows):
        return {"status": "sampled row mismatch", "path": str(path)}
    if original.shape != f.served_out.shape:
        return {"status": "shape mismatch", "path": str(path), "shape": list(original.shape)}
    return {"status": "compared", "path": str(path), "rows": f.T,
            "served_vs_original_mismatch_rows": int((original.sort(1).values != f.served_out.sort(1).values).any(1).sum())}


def main(argv=None, default_max_per_layer=0):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture-dir", type=Path, default=Path(DEFAULT_CAP))
    ap.add_argument("--layers", default="", help="Comma-separated numeric layer IDs; empty means every layer")
    ap.add_argument("--max-per-layer", type=int, default=default_max_per_layer, help="0 checks every snapshot; >=3 gives a context-length spread")
    ap.add_argument("--key-quantizer", choices=("fused-store", "act-quant"), default="fused-store")
    ap.add_argument("--raw-gate-rounding", choices=("fp32", "bf16"), default="fp32", help="Capture does not record bf16_head_gate; this affects weights_raw only")
    ap.add_argument("--compare-original", action="store_true", help="Secondary comparison with usable captured MLA topk")
    ap.add_argument("--inventory-only", action="store_true")
    args = ap.parse_args(argv)
    if args.max_per_layer < 0:
        ap.error("--max-per-layer must be nonnegative")
    torch.set_num_threads(4)
    groups = inventory(args.capture_dir, {int(x) for x in args.layers.split(",") if x})
    selections = {layer: choose(snaps, args.max_per_layer) for layer, snaps in groups.items()}
    layer_totals = {layer: coverage(snaps, selections[layer]) for layer, snaps in groups.items()}
    totals = {key: sum(v[key] for v in layer_totals.values()) for key in next(iter(layer_totals.values()))}
    emit(part="capture_inventory", capture_dir=str(args.capture_dir), layers=list(groups), **totals,
         key_quantizer=args.key_quantizer, query_quantizer="act_quant_triton(block_size,scale_fmt)",
         idx_fast=os.environ.get("IDX_FAST", "0"), idx_packed=os.environ.get("IDX_PACKED", "0"),
         row_denominator="query rows stored in captures of selected layers; capture writer sampled the original forwards",
         original_forward_rows="available_chunk_rows counts every new-token key row once per captured layer chunk",
         raw_gate_rounding=args.raw_gate_rounding, reconstruction="BF16 captures; unknown original bf16_head_gate flag; not raw FP8 snapshot replay")
    for layer, snaps in groups.items():
        emit(part="capture_plan", layer=layer, **layer_totals[layer],
             selected=[s.metadata() for s in snaps if s.counter in selections[layer]])
        emit(part="capture_segments", layer=layer, source="positions and seq_lens from each capture file",
             formal_9node_segments_available=False,
             note="i1b is a separate LHR capture; no global forward ID, request identity, PP-stage identity, or formal-run marker is recorded",
             chunks=[dict(path=str(s.path), prompt=s.prompt, counter=s.counter,
                          segments_new_prefix=[[s.end-s.start, s.start]], seq_lens=s.seq_lens,
                          sampled_query_rows=s.rows, sampled_query_pairs=s.pairs)
                     for s in snaps])
    if args.inventory_only:
        return 0
    emit(part="capture_env", gpu=torch.cuda.get_device_name(),
         sms=torch.cuda.get_device_properties(0).multi_processor_count,
         claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
         variant_env={key: value for key, value in os.environ.items() if key.startswith("IDX_")},
         sources=__import__("bench").source_manifest())
    for layer, snaps in groups.items():
        prompts = collections.defaultdict(list)
        for snap in snaps:
            prompts[snap.prompt].append(snap)
        for prompt, chain in prompts.items():
            selected = [s for s in chain if s.counter in selections[layer]]
            if not selected:
                continue
            last_counter = max(s.counter for s in selected)
            n = (max(s.end for s in selected) + 127) // 128 * 128
            keys = torch.zeros((n, 128), dtype=torch.float8_e4m3fn, device="cuda")
            scales = torch.zeros(n, dtype=torch.float32, device="cuda")
            for snap in chain:
                if snap.counter > last_counter:
                    break
                c = load(snap.path)
                qk, sk = quantize_keys(c["key"], c, args.key_quantizer)
                keys[snap.start:snap.end].copy_(qk)
                scales[snap.start:snap.end].copy_(sk)
                del qk, sk
                if snap.counter not in selections[layer]:
                    continue
                padded = (snap.end + 127) // 128 * 128
                started = time.monotonic()
                f = fixture_from_capture(c, keys[:padded], scales[:padded], args.raw_gate_rounding)
                result = check(f)
                unhealthy = result["served_unrepaired"] != 0 or any(v for arm in result["output_health"].values() for v in arm.values())
                for counts in (totals, layer_totals[layer]):
                    counts["checked_snapshots"] += 1
                    counts["checked_rows"] += f.T
                    counts["checked_pairs"] += f.pairs
                    counts["mismatch_rows"] += result["mismatch_rows"]
                    counts["unhealthy_snapshots"] += int(unhealthy)
                if args.compare_original:
                    result["original_run"] = original_topk_check(f, snap)
                emit(part="capture_check", capture=snap.metadata(), pairs=f.pairs,
                     key_quantizer=args.key_quantizer, raw_gate_rounding=args.raw_gate_rounding,
                     seconds_wall=time.monotonic() - started, **result)
                del f
            del keys, scales, c
            torch.cuda.empty_cache()
        emit(part="capture_layer_summary", layer=layer, **layer_totals[layer])
    emit(part="capture_summary", **totals,
         row_coverage=totals["checked_rows"] / totals["available_rows"] if totals["available_rows"] else None,
         coverage="all stored query rows in selected layers" if totals["checked_rows"] == totals["available_rows"] else "sampled snapshots; see capture_plan",
         all_selected_checked=totals["checked_rows"] == totals["selected_rows"] and totals["checked_snapshots"] == totals["selected_snapshots"],
         numerics="exact selected sets" if totals["mismatch_rows"] == 0 else "numerics changed: needs accuracy run")
    return 1 if totals["mismatch_rows"] or totals["unhealthy_snapshots"] else 0


def entrypoint(default_max_per_layer=0):
    try:
        return main(default_max_per_layer=default_max_per_layer)
    except Exception as error:
        emit(part="capture_error", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    sys.exit(entrypoint())
