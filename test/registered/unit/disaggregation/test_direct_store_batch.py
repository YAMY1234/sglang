"""CPU-only checks of the batched direct store: the segment plan moves the same
bytes as the per-page plan, and a room's held sends merge into one send.

direct_store.py loads without GPU dependencies; the conn.py methods are compiled
unchanged against small fakes.
"""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def load_direct_store():
    spec = importlib.util.spec_from_file_location(
        "direct_store_under_test", ROOT / "disaggregation/common/direct_store.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def method(path, cls, name, **namespace):
    tree = ast.parse((ROOT / path).read_text())
    owner = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls
    )
    fn = next(
        (n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name),
        None,
    )
    assert fn is not None, f"{cls}.{name} is missing"
    fn.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            fn,
        ],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace
    )
    return namespace[name]


def mspark_layout(rank, pages=6, page_size=128):
    """One PP stage of the mspark pack: 4 FA layers x K,V, prefill TP1 rows of
    16 heads x 64 B, decode TP4 rank ``rank`` of 4 heads."""
    rng = np.random.default_rng(rank)
    return dict(
        src_ptrs=[(1 << 40) + e * (1 << 30) for e in range(8)],
        src_item_lens=[page_size * 1024] * 8,
        dst_ptrs=[(1 << 44) + e * (1 << 30) for e in range(8)],
        dst_item_lens=[page_size * 256] * 8,
        entry_pairs=[(e, e) for e in range(8)],
        prefill_pages=rng.permutation(1000)[:pages],
        decode_pages=rng.permutation(1000)[:pages],
        page_size=page_size,
        src_heads_per_rank=16,
        dst_heads_per_rank=4,
        src_head_start=4 * rank,
        dst_head_start=0,
        num_heads=4,
    )


@pytest.mark.parametrize("rank", [0, 3])
def test_segment_plan_moves_the_page_plan_bytes(rank):
    ds = load_direct_store()
    kw = mspark_layout(rank)
    page = ds.build_page_plan(**kw)
    seg = ds.build_segment_plan(**kw)
    s = seg.segs
    expand = lambda col, pages: np.concatenate(
        [base + pages * item for base, item in zip(s[:, col], s[:, col + 2])]
    )
    assert np.array_equal(expand(0, seg.prefill_pages), page.src_base)
    assert np.array_equal(expand(1, seg.decode_pages), page.dst_base)
    n = seg.prefill_pages.size
    assert np.array_equal(np.repeat(s[:, 4], n), page.src_stride)
    assert np.array_equal(np.repeat(s[:, 5], n), page.dst_stride)
    assert np.array_equal(np.repeat(s[:, 6], n), page.row_bytes)
    assert seg.rows == page.rows and seg.total_bytes() == page.total_bytes()


def test_segment_plan_refuses_what_the_page_plan_refuses():
    ds = load_direct_store()
    kw = mspark_layout(0)
    kw["dst_item_lens"] = [128 * 256 + 8] * 8
    assert ds.build_page_plan(**kw) is None and ds.build_segment_plan(**kw) is None
    kw = mspark_layout(0)
    kw["decode_pages"] = kw["decode_pages"][:-1]
    assert ds.build_segment_plan(**kw) is None


def test_localize_keeps_every_page_inside_one_mapping():
    ds = load_direct_store()
    kw = mspark_layout(1, pages=4)
    seg = ds.build_segment_plan(**kw)
    # decode allocation of each entry mapped at local base + 0x1000
    tr = ds.AddressTranslator(
        [(p, 1 << 30, p - (1 << 44) + (1 << 46) + 0x1000) for p in kw["dst_ptrs"]]
    )
    local = ds.localize_segments(seg, tr)
    assert np.array_equal(local[:, 1], seg.segs[:, 1] - (1 << 44) + (1 << 46) + 0x1000)
    assert np.array_equal(local[:, [0, 2, 3, 4, 5, 6]], seg.segs[:, [0, 2, 3, 4, 5, 6]])
    # the highest page runs past its allocation
    seg.decode_pages[0] = (1 << 30) // (128 * 256)
    assert ds.localize_segments(seg, tr) is None
    # an unaligned mapping cannot take 8-byte words
    seg = ds.build_segment_plan(**kw)
    tr = ds.AddressTranslator([(p, 1 << 30, p + 4) for p in kw["dst_ptrs"]])
    assert ds.localize_segments(seg, tr) is None


def chunk(start, stop, last=False, record="r"):
    return SimpleNamespace(
        room=7,
        index_slice=slice(start, stop),
        is_last_chunk=last,
        prefill_aux_index=3 if last else None,
        state_indices=[[1]] if last else None,
        trace_ctx="t",
        send_record=record,
        prefill_kv_indices=np.arange(start, stop),
        wait_event=None,
        indices_event=None,
    )


def merge_held(**overrides):
    attrs = dict(
        _direct_store_writer=object(), enable_staging=False, _dcp_pack_max_tokens=None
    )
    attrs.update(overrides)
    fn = method(
        "disaggregation/mooncake/conn.py",
        "MooncakeKVManager",
        "_merge_held",
        TransferKVChunk=lambda **kw: SimpleNamespace(**kw),
        List=list,
    )
    return lambda held: fn(SimpleNamespace(**attrs), held)


def test_held_sends_merge_into_one_send():
    held = [chunk(0, 64), chunk(64, 128), chunk(128, 142, last=True)]
    (merged,) = merge_held()(held)
    assert merged.index_slice == slice(0, 142) and merged.parts is held
    assert merged.is_last_chunk and merged.prefill_aux_index == 3
    assert merged.state_indices == [[1]] and merged.send_record == "r"


@pytest.mark.parametrize(
    "held, overrides",
    [
        ([chunk(0, 64)], {}),
        ([chunk(0, 64), chunk(64, 128)], {"_direct_store_writer": None}),
        ([chunk(0, 64), chunk(64, 128)], {"enable_staging": True}),
        ([chunk(0, 64), chunk(64, 128)], {"_dcp_pack_max_tokens": 64}),
        ([chunk(0, 64), chunk(65, 128)], {}),
        ([chunk(0, 64, last=True), chunk(64, 128)], {}),
        ([chunk(0, 64), chunk(64, 128, record="other")], {}),
    ],
)
def test_held_sends_stay_apart_unless_direct_store_takes_consecutive_ones(
    held, overrides
):
    assert merge_held(**overrides)(held) is held


def test_merged_send_waits_each_part_then_joins_pages():
    waited = []
    event = lambda name: SimpleNamespace(synchronize=lambda: waited.append(name))
    held = [chunk(0, 3), chunk(3, 5, last=True)]
    held[0].wait_event, held[1].indices_event = event("fwd0"), event("idx1")
    merged = SimpleNamespace(room=7, parts=held, prefill_kv_indices=None)
    join = method(
        "disaggregation/mooncake/conn.py",
        "MooncakeKVManager",
        "_join_held_parts",
        KVPoll=SimpleNamespace(Failed="failed"),
        torch=SimpleNamespace(Tensor=type(None)),
        np=np,
    )
    mgr = SimpleNamespace(request_status={7: "ok"}, check_status=lambda room: "ok")
    join(mgr, merged)
    assert waited == ["fwd0", "idx1"]
    assert merged.prefill_kv_indices.tolist() == [0, 1, 2, 3, 4]
