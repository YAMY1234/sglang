import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPinnedHostEmbedding,
    Qwen4ExpPLELayer,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import set_weight_attrs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for this test."
)


def _make_source_embedding(
    *,
    dtype=torch.bfloat16,
    embedding_dim=7,
    vocab_start=0,
    vocab_end=8,
    org_vocab_size=8,
    tp_size=1,
    num_added_embeddings=0,
):
    local_rows = vocab_end - vocab_start
    weight = nn.Parameter(
        torch.empty((local_rows, embedding_dim), dtype=dtype, device="cuda"),
        requires_grad=False,
    )
    set_weight_attrs(
        weight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "weight_loader": lambda *_args, **_kwargs: None,
        },
    )
    shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=vocab_start,
        padded_org_vocab_end_index=vocab_end,
        padded_added_vocab_start_index=org_vocab_size,
        padded_added_vocab_end_index=org_vocab_size,
        org_vocab_start_index=vocab_start,
        org_vocab_end_index=vocab_end,
        added_vocab_start_index=org_vocab_size,
        added_vocab_end_index=org_vocab_size,
    )
    return SimpleNamespace(
        weight=weight,
        quant_config=None,
        enable_tp=True,
        use_attn_tp_group=False,
        tp_size=tp_size,
        num_embeddings=org_vocab_size + num_added_embeddings,
        org_vocab_size=org_vocab_size,
        padding_size=1,
        num_added_embeddings=num_added_embeddings,
        use_presharded_weights=False,
        org_vocab_size_padded=org_vocab_size,
        num_embeddings_padded=org_vocab_size + num_added_embeddings,
        shard_indices=shard_indices,
        embedding_dim=embedding_dim,
        weight_scale=None,
        quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=local_rows,
        num_org_embeddings_per_partition=local_rows,
        num_added_embeddings_per_partition=0,
    )


def _load_rows(offloaded, rows, *, pinned=True):
    pointer = offloaded.weight.data_ptr()
    offloaded.weight_loader(offloaded.weight, rows)
    assert offloaded.weight.data_ptr() == pointer
    assert offloaded.weight.is_pinned() == pinned
    assert offloaded.weight.weight_loader.__self__ is offloaded
    assert offloaded.quant_method is None


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("embedding_dim", [7, 64, 257])
def test_qwen4_ple_pinned_gather_tp1(input_dtype, embedding_dim):
    source = _make_source_embedding(embedding_dim=embedding_dim)
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device="cuda").reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=input_dtype, device="cuda")
    expected = rows.index_select(0, ids.long().flatten()).reshape(
        *ids.shape, embedding_dim
    )
    actual = offloaded(ids)

    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_shard_boundaries_and_out_buffer():
    embedding_dim = 13
    source = _make_source_embedding(
        embedding_dim=embedding_dim,
        vocab_start=4,
        vocab_end=8,
        org_vocab_size=8,
        tp_size=2,
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device="cuda").reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[-1, 3, 4], [7, 8, 100]], device="cuda")
    output = torch.full(
        (*ids.shape, embedding_dim),
        torch.nan,
        dtype=torch.bfloat16,
        device="cuda",
    )
    actual = offloaded.gather(ids, out=output)
    expected = torch.zeros_like(output)
    expected[0, 2] = rows[4]
    expected[1, 0] = rows[7]

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_empty_input():
    offloaded = Qwen4ExpPinnedHostEmbedding(_make_source_embedding())
    _load_rows(offloaded, torch.zeros((8, 7), dtype=torch.bfloat16, device="cuda"))
    ids = torch.empty((0, 3), dtype=torch.int64, device="cuda")
    actual = offloaded.gather(ids)
    assert actual.shape == (0, 3, 7)
    assert actual.numel() == 0


def test_qwen4_ple_pinned_embedding_rejects_unsupported_weights():
    with pytest.raises(TypeError, match="requires bfloat16"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(dtype=torch.float16))
    with pytest.raises(NotImplementedError, match="added vocabulary"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(num_added_embeddings=1))


def test_qwen4_ple_prefetch_buffer_lifecycle(monkeypatch):
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.ple_embed_dim = 7
    layer.ple_embedding = SimpleNamespace(
        ngram_embedding=Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=layer.ple_embed_dim)
        )
    )
    layer._graph_prefetch_buffers = {}
    layer._eager_prefetch_buffer = None
    lookup_ids = torch.empty((0,), dtype=torch.int64, device="cuda")

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: False)
    eager_large = layer._get_prefetch_buffer(8, lookup_ids)
    eager_small = layer._get_prefetch_buffer(3, lookup_ids)
    assert eager_small.data_ptr() == eager_large.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (8, layer.ple_embed_dim)

    eager_grown = layer._get_prefetch_buffer(12, lookup_ids)
    eager_grown_small = layer._get_prefetch_buffer(4, lookup_ids)
    assert eager_grown_small.data_ptr() == eager_grown.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (12, layer.ple_embed_dim)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: True)
    graph_three = layer._get_prefetch_buffer(3, lookup_ids)
    graph_five = layer._get_prefetch_buffer(5, lookup_ids)
    graph_three_reused = layer._get_prefetch_buffer(3, lookup_ids)
    assert graph_three_reused.data_ptr() == graph_three.data_ptr()
    assert graph_five.data_ptr() != graph_three.data_ptr()
    assert set(layer._graph_prefetch_buffers) == {3, 5}


@pytest.fixture
def single_rank_runtime_context():
    """``Qwen4ExpPLELayer.__init__`` reads the TP topology through
    ``VocabParallelEmbedding``; pin it to one rank without a process group."""
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(
            tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1
        ):
            yield
    finally:
        override.restore()


def test_qwen4_ple_offload_avoids_device_table(single_rank_runtime_context):
    # sgl-project/sglang#39841: the table was built on the device before the
    # host table existed, so the flag needed a full per-rank shard of free VRAM.
    # Small everywhere except the n-gram table (16 heads x ~20k rows x 4 dims),
    # which must dominate the layer's footprint for the peak check to bite.
    config = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        hc_count=2,
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000,
        eos_token_id=1,
        ple_offload_embedding=True,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.device("cuda"):  # the model loader builds every layer this way
        layer = Qwen4ExpPLELayer(config, prefix="ple", layer_id=0, ple_layer_index=0)
    peak = torch.cuda.max_memory_allocated() - base

    emb = layer.ple_embedding.ngram_embedding
    table_bytes = emb.weight.numel() * emb.weight.element_size()
    assert peak < table_bytes // 2, (peak, table_bytes)
    assert emb.weight.device.type == "cpu" and emb.weight.is_pinned()
    assert emb.weight_scale.is_cuda
    assert not any(t.is_meta for t in (*layer.parameters(), *layer.buffers()))


def _file_backend_supported() -> bool:
    from sglang.srt.models.qwen4_exp_ple_table import device_uses_host_page_tables

    return (
        torch.cuda.is_available()
        and device_uses_host_page_tables(torch.cuda.current_device()) is True
    )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs pageable host memory reachable through host page tables",
)
@pytest.mark.parametrize("embedding_dim", [7, 160])
def test_qwen4_ple_file_backend_matches_pinned(embedding_dim):
    with tempfile.TemporaryDirectory() as table_dir:
        pinned = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim)
        )
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim),
            backend="file",
            table_dir=table_dir,
        )
        assert pinned._file_prefetcher is None and filed._file_prefetcher is not None
        (name,) = os.listdir(table_dir)
        assert "rows0-8" in name  # this rank's vocabulary shard
        rows = torch.arange(
            8 * embedding_dim, dtype=torch.bfloat16, device="cuda"
        ).reshape(8, embedding_dim)
        _load_rows(pinned, rows)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=torch.int64, device="cuda")
        torch.testing.assert_close(filed(ids), pinned(ids), rtol=0, atol=0)
        # A prefill-sized gather goes through the page-cache hint path.
        big = torch.randint(0, 8, (4096,), device="cuda")
        torch.testing.assert_close(
            filed(big), rows.index_select(0, big), rtol=0, atol=0
        )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs pageable host memory reachable through host page tables",
)
def test_qwen4_ple_file_backend_fp8_table():
    embedding_dim = 160
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(
                embedding_dim=embedding_dim, dtype=torch.float8_e4m3fn
            ),
            backend="file",
            table_dir=table_dir,
        )
        assert filed.weight.dtype == torch.float8_e4m3fn
        rows = (
            torch.arange(8 * embedding_dim, dtype=torch.float32, device="cuda").reshape(
                8, embedding_dim
            )
            / 64
        ).to(torch.float8_e4m3fn)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3]], dtype=torch.int64, device="cuda")
        expected = (
            rows.index_select(0, ids.flatten())
            .to(torch.bfloat16)
            .reshape(1, 3, embedding_dim)
        )
        torch.testing.assert_close(filed(ids), expected, rtol=0, atol=0)


def _ple_like_fp8_rows(n, *, seed=0):
    """fp8 rows with the PLE table's byte statistics (i.i.d. Gaussian in fp8 units, sd ~38)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows = (torch.randn((n, 160), generator=g) * 38.0).to(torch.float8_e4m3fn)
    raw = rows.view(torch.uint8)
    raw[3] = 0x80  # padding rows of the checkpoint are -0.0
    raw[4] = 0
    raw[7] = torch.tensor([0x7E, 0xFE, 0x01, 0x81], dtype=torch.uint8).repeat(40)  # rare codes: spills
    raw[n - 1] = raw[7]
    return rows


def _pinned_copy(rows):
    host = torch.empty(rows.shape, dtype=rows.dtype, pin_memory=True)
    host.copy_(rows)
    return host


@pytest.mark.parametrize("nrows", [4097, 6000])
def test_qwen4_ple_compressed_table_matches_reference_and_rows(nrows):
    from sglang.srt.models import qwen4_exp_ple_codec as codec

    rows = _ple_like_fp8_rows(nrows)
    host = _pinned_copy(rows)
    table = codec.compress_table(
        host, torch.device("cuda"), verify=True, chunk_rows=1024
    )
    assert table.stats["verify_bad_rows"] == 0
    assert 1 <= table.n_spill < nrows // 100
    assert table.nbytes < 0.88 * nrows * 160

    # Byte-identical to the reference encoder with the same code.
    raw = rows.view(torch.uint8).numpy()
    counts = torch.bincount(rows.view(torch.uint8).flatten().long(), minlength=256)
    lens = codec.huffman_code_lengths(counts.numpy(), codec.MAX_CODE_LEN)
    codes = codec.canonical_codes(lens)
    ref_slots, ref_spill = codec.reference_encode(raw, lens, codes)
    assert torch.equal(table.slots.view(torch.uint8).view(-1, codec.SLOT_BYTES), torch.from_numpy(ref_slots))
    assert torch.equal(table.spill[: table.n_spill], torch.from_numpy(ref_spill))

    # Random ids, a shifted shard and out-of-range ids, into a reused output buffer.
    vocab_start = 1000
    ids = torch.randint(vocab_start - 50, vocab_start + nrows + 50, (3, 4097), device="cuda")
    out = torch.full((3, 4097, 160), torch.nan, dtype=torch.bfloat16, device="cuda")
    table.gather(ids.flatten(), out, vocab_start, vocab_start + nrows)
    local = (ids - vocab_start).clamp(0, nrows - 1)
    expected = rows.cuda().to(torch.bfloat16)[local]
    expected[(ids < vocab_start) | (ids >= vocab_start + nrows)] = 0
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_qwen4_ple_compressed_gather_cuda_graph():
    from sglang.srt.models import qwen4_exp_ple_codec as codec

    rows = _ple_like_fp8_rows(2048, seed=1)
    table = codec.compress_table(_pinned_copy(rows), torch.device("cuda"), verify=False)
    ids = torch.zeros(6144, dtype=torch.int64, device="cuda")
    out = torch.empty((6144, 160), dtype=torch.bfloat16, device="cuda")
    side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    table.gather(ids, out, 0, 2048)  # compile outside the capture
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        table.gather(ids, out, 0, 2048)
    expected_rows = rows.cuda().to(torch.bfloat16)
    for seed in range(3):
        ids.copy_(torch.randint(0, 2048, (6144,), device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected_rows[ids].view(torch.int16))


def test_qwen4_ple_compress_offloaded_tables_swaps_the_gather(monkeypatch):
    from sglang.srt.models import qwen4_exp_ple_codec as codec

    source = _make_source_embedding(
        embedding_dim=160, dtype=torch.float8_e4m3fn, vocab_end=4096, org_vocab_size=4096
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = _ple_like_fp8_rows(4096, seed=2).cuda()
    _load_rows(offloaded, rows)
    ids = torch.randint(-5, 4100, (512, 16), device="cuda")
    before = offloaded(ids)

    monkeypatch.setattr(codec, "ENABLED", False)
    codec.compress_offloaded_tables(nn.ModuleList([offloaded]), Qwen4ExpPinnedHostEmbedding)
    assert offloaded._ple_codec is None
    monkeypatch.setattr(codec, "ENABLED", True)
    codec.compress_offloaded_tables(nn.ModuleList([offloaded]), Qwen4ExpPinnedHostEmbedding)
    assert offloaded._ple_codec is not None
    assert offloaded.weight.numel() == 0
    after = offloaded(ids)
    assert torch.equal(after.view(torch.int16), before.view(torch.int16))


def test_qwen4_ple_compressed_table_shared_by_two_ranks(monkeypatch, tmp_path):
    """Two ranks of one step (here: two modules of one process) map one copy of the
    uncompressed table, then one copy of the compressed slots; the uncompressed
    mappings are unmapped after compression and the gather stays bit-identical."""
    if os.environ.get("_QWEN4_PLE_SHARED_CHILD") != "1":
        # Run in a fresh process: earlier tests' huge-page tables stay registered with CUDA
        # after they are freed, and a new mapping at the same address cannot be registered.
        import subprocess
        import sys

        env = dict(os.environ, _QWEN4_PLE_SHARED_CHILD="1")
        test_id = f"{__file__}::test_qwen4_ple_compressed_table_shared_by_two_ranks"
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_id]
        assert subprocess.run(cmd, env=env).returncode == 0
        return
    from sglang.srt.models import qwen4_exp_ple_codec as codec
    from sglang.srt.models import qwen4_exp_ple_table as ple_table

    monkeypatch.setenv("SLURM_JOB_ID", "s14")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    monkeypatch.setattr(ple_table, "_SHARED_NAME", "t")
    monkeypatch.setattr(ple_table, "_SHARED_DIR", str(tmp_path))
    monkeypatch.setattr(ple_table, "_SHARED_PEERS", 2)
    monkeypatch.setattr(ple_table, "_SHARED_REQUIRE", True)
    monkeypatch.setattr(codec, "ENABLED", True)
    rows = _ple_like_fp8_rows(4096, seed=3).cuda()
    ranks = []
    for _ in range(2):
        source = _make_source_embedding(
            embedding_dim=160, dtype=torch.float8_e4m3fn, vocab_end=4096, org_vocab_size=4096
        )
        ranks.append(Qwen4ExpPinnedHostEmbedding(source))
    tables = [r.weight.data_ptr() for r in ranks]
    assert all(t in ple_table._SHARED_MAPPINGS for t in tables)
    assert os.listdir(tmp_path) == []  # the second attach unlinked the table file
    for r in ranks:
        _load_rows(r, rows)
    ids = torch.randint(-5, 4100, (512, 16), device="cuda")
    before = ranks[0](ids)
    for r in ranks:
        codec.compress_offloaded_tables(nn.ModuleList([r]), Qwen4ExpPinnedHostEmbedding)
    assert not any(t in ple_table._SHARED_MAPPINGS for t in tables)
    slots = [r._ple_codec.slots for r in ranks]
    assert all(s.data_ptr() in ple_table._SHARED_MAPPINGS for s in slots)
    assert slots[0].data_ptr() != slots[1].data_ptr()
    assert os.listdir(tmp_path) == []
    word = int(slots[0][7, 3])
    slots[0][7, 3] = word ^ 1  # one physical copy: a write through rank 0 shows in rank 1
    assert int(slots[1][7, 3]) == word ^ 1
    slots[0][7, 3] = word
    for r in ranks:
        after = r(ids)
        assert torch.equal(after.view(torch.int16), before.view(torch.int16))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
