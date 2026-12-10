"""Cluster validation of PreparedPrefillIndexer, without a serving-path switch.

Stage cute_prefill_pipeline.py beside the flat run modules, or provide
--pipeline-file. A private package namespace gives those files normal relative
imports. Installed sglang modules, including the served reference, are intact.
Run only on the task's claimed GPU. This script reports correctness, not timing.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import types


def emit(**record):
    print(json.dumps({"t": time.time(), **record}), flush=True)


def load_public_api(package_dir, pipeline_file):
    """Use a private package; never install a shim under the sglang namespace."""
    package_dir = package_dir.resolve()
    pipeline_file = (pipeline_file or package_dir / "cute_prefill_pipeline.py").resolve()
    dependencies = [package_dir / (name + ".py") for name in (
        "cutedsl_prefill_indexer", "cute_indexer_boundary", "cute_indexer_fallback",
        "cute_indexer_output", "cute_indexer_select", "cute_indexer_select_fast",
        "cute_indexer_select_packedcmp", "cute_indexer_select_threshold",
    )]
    sources = [pipeline_file, *dependencies]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError("Stage the public API and its run modules before validation: " + ", ".join(missing))
    namespace = "_idx_cute_public_validation"
    package = types.ModuleType(namespace)
    package.__path__ = [str(package_dir)]
    package.__package__ = namespace
    sys.modules[namespace] = package
    name = namespace + ".cute_prefill_pipeline"
    spec = importlib.util.spec_from_file_location(name, pipeline_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.PreparedPrefillIndexer, {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def segmented(name, segments, kind="random", page_size=64):
    starts, ends, batches = [], [], []
    offset = 0
    for batch, (rows, prefix) in enumerate(segments):
        starts.extend([offset] * rows)
        ends.extend(range(offset + prefix + 1, offset + prefix + rows + 1))
        batches.extend([batch] * rows)
        offset += prefix + rows
    return dict(name=name, starts=starts, ends=ends, batches=batches,
                num_keys=max(128, (offset + 127) // 128 * 128), kind=kind, page_size=page_size)


def cases():
    return [
        segmented("random", [(17, 4079), (11, 8197)]),
        # The first request overflows coarse_cap; the second overflows the
        # boundary buffer. page_size=128 verifies identity-64 repair followed
        # by precisely one conversion to the caller's physical page mapping.
        segmented("ties", [(8, 8192), (5, 4096)], kind="ties", page_size=128),
        dict(name="short", starts=[0, 3, 7, 9, 1024, 2048, 3073],
             ends=[0, 4, 24, 73, 1535, 4096, 5122], batches=[2, 1, 0, 2, 0, 1, 2],
             num_keys=5248, kind="random", page_size=16),
        dict(name="empty_windows", starts=[0] * 8, ends=[0] * 8, batches=[0] * 8,
             num_keys=128, kind="random", page_size=64),
        dict(name="empty_batch", starts=[], ends=[], batches=[],
             num_keys=128, kind="random", page_size=64),
    ]


def compare(torch, expected, got):
    differs = (expected.sort(1).values != got.sort(1).values).any(1)
    diagnostics = []
    for row in torch.where(differs)[0][:8].tolist():
        reference, candidate = set(expected[row].tolist()), set(got[row].tolist())
        lost, extra = sorted(reference - candidate), sorted(candidate - reference)
        diagnostics.append(dict(row=row, lost_count=len(lost), extra_count=len(extra),
                                lost=lost[:16], extra=extra[:16]))
    sorted_out = got.sort(1).values
    duplicate_rows = ((sorted_out[:, 1:] == sorted_out[:, :-1]) & (sorted_out[:, 1:] >= 0)).any(1)
    return dict(rows=got.shape[0], mismatch_rows=int(differs.sum()),
                duplicate_rows=int(duplicate_rows.sum()), diagnostics=diagnostics)


def run_case(torch, served, Prepared, case, seed, graph):
    emit(part="public_api_case_begin", shape=case["name"], rows=len(case["starts"]),
         page_size=case["page_size"], graph=graph)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows, num_keys = len(case["starts"]), case["num_keys"]
    lengths_cpu = [end - start for start, end in zip(case["starts"], case["ends"])]
    q = torch.randn((rows, 32, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((num_keys, 128), device="cuda").to(torch.float8_e4m3fn)
    scale = torch.rand(num_keys, device="cuda") * 0.1
    weights = torch.randn((rows, 32), device="cuda") * 0.1
    if case["kind"] == "ties":
        weights.zero_()
    batch_count = max(case["batches"], default=0) + 1
    page_count = max(1, (max(lengths_cpu, default=0) + case["page_size"] - 1) // case["page_size"])
    permutation = list(range(batch_count))
    rng.shuffle(permutation)
    row_map = torch.tensor([permutation[b] for b in case["batches"]], dtype=torch.int32, device="cuda")
    physical_pages = list(range(37, 37 + batch_count * page_count))
    rng.shuffle(physical_pages)
    table_storage = torch.full((batch_count, page_count + 7), -123, dtype=torch.int32, device="cuda")
    page_table = table_storage[:, :page_count]
    page_table.copy_(torch.tensor(physical_pages, dtype=torch.int32, device="cuda").reshape(batch_count, page_count))
    starts = torch.tensor(case["starts"], dtype=torch.int32, device="cuda")
    ends = torch.tensor(case["ends"], dtype=torch.int32, device="cuda")
    lengths = torch.tensor(lengths_cpu, dtype=torch.int32, device="cuda")
    baseline_out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    stats = torch.zeros(served.NUM_STATS, dtype=torch.int64, device="cuda")
    workspace = torch.empty(rows * served.scratch_bytes_per_row(num_keys) + served.workspace_fixed_bytes(num_keys), dtype=torch.uint8, device="cuda")

    def baseline():
        if rows == 0:
            return baseline_out
        return served.fused_indexer_topk(
            q, k, scale, weights, starts, ends, lengths, row_map, page_table,
            case["page_size"], 2048, out=baseline_out, workspace=workspace,
            stats=stats, serving=True, select2=True,
        ).out

    prepared = Prepared(case["starts"], case["ends"], num_keys, "cuda")
    expected = baseline().clone()
    checks = []
    got = prepared(q, k, scale, weights, row_map, page_table, case["page_size"])
    result = compare(torch, expected, got)
    checks.append(result)
    emit(part="public_api_check", shape=case["name"], mode="eager_owned_output",
         page_size=case["page_size"], rows_compared_to_served=rows,
         **{key: value for key, value in result.items() if key != "rows"})
    provided = torch.empty_like(baseline_out)

    def candidate():
        return prepared(q, k, scale, weights, row_map, page_table, case["page_size"], out=provided)

    got = candidate()
    assert got is provided, "The public API must return the supplied output tensor"
    result = compare(torch, expected, got)
    checks.append(result)
    emit(part="public_api_check", shape=case["name"], mode="eager_supplied_output", **result)
    if case["kind"] == "ties":
        assert int(prepared.fallback.num_repair[0]) > 0, "The tie case must exercise served overflow repair"

    graph_replays = 0
    if graph:
        # Compile eagerly before capture; warm the complete public path on a
        # side stream, then verify replay actually rewrites poisoned output.
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            candidate()
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            candidate()
        provided.fill_(-123)
        captured.replay()
        result = compare(torch, expected, provided)
        checks.append(result)
        graph_replays += 1
        emit(part="public_api_check", shape=case["name"], mode="cuda_graph_replay", **result)
        # Same graph, changed inputs: force tied scores and active overflow
        # repair to ensure the captured empty-list fallback was not omitted.
        weights.zero_()
        expected = baseline().clone()
        provided.fill_(-123)
        captured.replay()
        result = compare(torch, expected, provided)
        checks.append(result)
        graph_replays += 1
        repaired = int(prepared.fallback.num_repair[0])
        assert repaired > 0, "Graph input mutation must activate the overflow repair path"
        emit(part="public_api_check", shape=case["name"], mode="cuda_graph_changed_weights",
             repaired_rows=repaired, **result)
    torch.cuda.synchronize()
    unrepaired = int(stats[served.STAT_UNREPAIRED])
    fallback_unrepaired = int(prepared.fallback.stats[served.STAT_UNREPAIRED])
    mismatch_rows = sum(check["mismatch_rows"] for check in checks)
    duplicate_rows = sum(check["duplicate_rows"] for check in checks)
    emit(part="public_api_case_summary", shape=case["name"], rows=rows,
         compared_row_instances=sum(check["rows"] for check in checks),
         distinct_input_variants=2 if graph else 1,
         mismatch_rows=mismatch_rows, duplicate_rows=duplicate_rows,
         overflow_rows=int((prepared.selection.overflow != 0).sum()) if rows else 0,
         served_unrepaired=unrepaired, fallback_unrepaired=fallback_unrepaired,
         graph_replays=graph_replays, key_storage=num_keys, page_size=case["page_size"],
         starts=case["starts"], ends=case["ends"],
         baseline="served op" if rows else "empty output contract; served zero-row launch skipped")
    return bool(mismatch_rows or duplicate_rows or unrepaired or fallback_unrepaired)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--pipeline-file", type=Path)
    ap.add_argument("--shapes", default="random,ties,short,empty_windows,empty_batch")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--describe", action="store_true", help="Print test metadata without importing torch or running a GPU")
    args = ap.parse_args()
    chosen = set(args.shapes.split(","))
    available = {case["name"]: case for case in cases()}
    if chosen - available.keys():
        ap.error("Unknown shapes: " + ", ".join(sorted(chosen - available.keys())))
    if args.describe:
        emit(part="public_api_plan", cases=[case for name, case in available.items() if name in chosen],
             graph_case="random", graph_replays=2, served_namespace_unchanged=True)
        return 0
    import torch
    served = importlib.import_module("sglang.kernels.ops.attention.dsa.fused_indexer_topk")
    Prepared, sources = load_public_api(args.package_dir, args.pipeline_file)
    assert importlib.import_module("sglang.kernels.ops.attention.dsa.fused_indexer_topk") is served
    emit(part="public_api_env", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
         claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
         served_module=served.__file__, public_module=Prepared.__module__, sources=sources)
    failures = 0
    for number, (name, case) in enumerate(available.items()):
        if name in chosen:
            failures += run_case(torch, served, Prepared, case, args.seed + number, graph=name == "random")
            torch.cuda.empty_cache()
    emit(part="public_api_summary", cases=len(chosen), failed_cases=failures,
         status="passed" if not failures else "failed", serving_path_switch=False)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        emit(part="public_api_error", error_type=type(error).__name__, error=str(error))
        raise
