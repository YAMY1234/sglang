"""Replay three captured DCP4 input sets on four GPUs; no model is loaded.

Run with torchrun --standalone --nproc-per-node=4 and --captures DIR.
DIR contains case{0,1,2}-rank{0,1,2,3}.pt, saved before local selection,
with logits, local_lens, global_lens, page_table, out, local, lengths, span.
The existing production test supplies initialization and the one-push oracle.
"""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist


def load_helpers(root):
    path = root / "test/registered/kernels/ops/attention/test_dsa_dcp_topk_merge.py"
    spec = importlib.util.spec_from_file_location("merge_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_from(data, rows):
    case = SimpleNamespace(rows=rows)
    for key in ("logits", "local_lens", "global_lens", "page_table"):
        source = data[key].cuda()
        fill = float("-inf") if key == "logits" else 0
        value = torch.full((rows, *source.shape[1:]), fill, dtype=source.dtype, device="cuda")
        value[: source.shape[0]].copy_(source)
        setattr(case, key, value)
    case.out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    return case


def run(case, merge, span):
    merge.prepare_step(case.local_lens, 0)
    case.local, case.lengths = merge.merge_pushed(
        case.logits.clone(), case.local_lens, case.global_lens, case.page_table, case.out, span
    )


def outputs(case, rows=564):
    return tuple(x[:rows].clone() for x in (case.out, case.local, case.lengths))


def compare(left, right):
    return {
        "raw_bitwise": all(torch.equal(a, b) for a, b in zip(left, right)),
        "sorted_indices_exact": all(
            torch.equal(a.sort(dim=1).values, b.sort(dim=1).values)
            for a, b in zip(left[:2], right[:2])
        ) and torch.equal(left[2], right[2]),
        "raw_index_mismatches": [int((a != b).sum()) for a, b in zip(left[:2], right[:2])],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    helper = load_helpers(args.source_root)
    helper._init_once()
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4
    owner = helper._owner_merge(4, sampled=True, lpt=True, max_rows=696)
    multicast = helper._owner_merge(4, sampled=True, lpt=True, owner=False, max_rows=696)
    # The generic test helper lowers this threshold for synthetic cases.
    # Captured serving inputs must retain the caller's production threshold.
    sampled_min_len = helper.envs.SGLANG_DSA_DCP_TOPK_PUSH_SAMPLED_MIN_LEN.get()
    owner.sampled_min_len = multicast.sampled_min_len = sampled_min_len
    assert owner.buffer is not None, "multicast allocation required"
    eligibility = {rows: owner.owner_call(rows) for rows in (504, 564, 576, 600, 672, 696)}
    assert eligibility[564] and not any(eligibility[r] for r in (576, 600, 672, 696))
    result = dict(rank=rank, owner_slots=owner.owner_slots, sampled_min_len=sampled_min_len,
                  owner_cluster_rows=owner.owner_cluster_rows, eligibility=eligibility,
                  cases=[], fallback_controls=[])
    cases, refs, spans = [], [], []
    for index in range(3):
        data = torch.load(args.captures / f"case{index}-rank{rank}.pt", map_location="cpu", weights_only=False)
        assert data["rows"] == 564 and data["rank"] == rank
        span = int(data["span"])
        case, padded = case_from(data, 564), case_from(data, 576)
        run(padded, multicast, span)
        torch.cuda.synchronize()
        ref = outputs(padded)
        run(case, owner, span)
        torch.cuda.synchronize()
        got = outputs(case)
        saved = tuple(data[k].cuda() for k in ("out", "local", "lengths"))
        row = dict(case=index, padded_multicast_vs_owner=compare(ref, got),
                   captured_multicast_vs_replay=compare(saved, ref))
        mc, own = helper._merge_same_push(owner, case, rank, span)
        row["identical_candidates"] = compare(mc, own)
        assert row["identical_candidates"]["raw_bitwise"], row
        assert row["padded_multicast_vs_owner"]["sorted_indices_exact"], row
        assert row["captured_multicast_vs_replay"]["sorted_indices_exact"], row
        result["cases"].append(row)
        if index == 0:
            # At the unchanged larger buckets, enabling owner mode must still
            # execute the guarded multicast path. Never force owner_mc here.
            for rows in (600, 672):
                control = case_from(data, rows)
                run(control, multicast, span)
                torch.cuda.synchronize()
                control_ref = outputs(control, rows)
                run(control, owner, span)
                torch.cuda.synchronize()
                check = compare(outputs(control, rows), control_ref)
                assert check["sorted_indices_exact"] and not owner.owner_call(rows)
                assert bool((control.lengths[564:] == 0).all())
                assert bool((control.out[564:] == -1).all())
                result["fallback_controls"].append(dict(rows=rows, owner=False, **check))
                del control, control_ref
        cases.append(case)
        refs.append(ref)
        spans.append(span)
        del padded, data, saved, mc, own, got

    # Alternate inputs through shared row epochs beyond the 8-bit tag wrap.
    graphs = []
    for case, span in zip(cases, spans):
        run(case, owner, span)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(case, owner, span)
        graphs.append(graph)
    checked = 0
    for iteration in range(300):
        index = iteration % 3
        graphs[index].replay()
        if iteration % 25 == 24 or iteration >= 297:
            torch.cuda.synchronize()
            assert compare(outputs(cases[index]), refs[index])["sorted_indices_exact"]
            checked += 1
    result.update(graph_replays=300, graph_checks=checked, passed=True)
    gathered = [None] * world
    dist.all_gather_object(gathered, result)
    if rank == 0:
        args.output.write_text(json.dumps(gathered, indent=2) + "\n")
        print(json.dumps(dict(passed=True, ranks=world, cases_per_rank=3,
                              same_candidate_bitwise=True, graph_replays=300)), flush=True)


if __name__ == "__main__":
    main()
