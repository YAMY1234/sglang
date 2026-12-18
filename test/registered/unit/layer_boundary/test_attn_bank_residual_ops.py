"""A stack read through the attention-residual bank's stage reads matches a
reference that drives AttnResidual directly, with each MLP adding the pending
residual itself."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers import attn_residual
from sglang.srt.layers.layer_boundary import (
    BatchVariant,
    ReadoutFusion,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary import ops as comm_moves
from sglang.srt.layers.layer_boundary import prepare as comm_ops
from sglang.srt.layers.layer_boundary.ops import update_attn_tp_gather_output
from sglang.srt.layers.layer_boundary.residual import attn_bank
from sglang.srt.layers.layer_boundary.residual.add_norm import REPLACE_AT_EXIT
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
    AttnBankPool,
    AttnBankState,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TOKENS = 3
HIDDEN = 8
BLOCK = 2
LAYERS = 5


class _Norm(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.scale = 0.5 + seed / 7
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.scale


class _Proj(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.weight = torch.randn(
            1, HIDDEN, generator=torch.Generator().manual_seed(seed)
        )

    def forward(self, x):
        return x @ self.weight.t(), None


def _mix(prefix_sum, bank, nvb, score_proj, score_norm):
    # The torch reference for the triton score + combine pair.
    return attn_residual.aggregate_stream_torch(
        prefix_sum, bank, nvb, score_proj, score_norm
    )


class _Layer:
    """One layer's parameters and stand-ins for its attention and its MLP."""

    def __init__(self, idx):
        self.writes_block = idx % BLOCK == 0
        self.attn_proj, self.attn_score_norm = _Proj(4 * idx), _Norm(4 * idx)
        self.ffn_proj, self.ffn_score_norm = _Proj(4 * idx + 1), _Norm(4 * idx + 1)
        self.input_norm, self.post_norm = _Norm(4 * idx + 2), _Norm(4 * idx + 3)
        self.attn_weight = 0.3 + 0.1 * idx
        self.mlp_weight = -0.2 + 0.05 * idx

    def attention(self, x):
        return torch.tanh(x) * self.attn_weight

    def mlp(self, x):
        return torch.sin(x) * self.mlp_weight

    def ops(self, bank, *, reads_slices=False):
        return AttnBankState(
            bank,
            self.attn_proj,
            self.attn_score_norm,
            self.ffn_proj,
            self.ffn_score_norm,
            writes_block=self.writes_block,
            reads_slices=reads_slices,
        ).residual_ops()


LAYER_LIST = [_Layer(i) for i in range(LAYERS)]
OUT_PROJ, OUT_SCORE_NORM, FINAL_NORM = _Proj(99), _Norm(99), _Norm(100)


def _reference(hidden, layers, bank_rows=None, *, final=True):
    """The reference order: the MLP adds the pending prefix to its output, so
    each layer hands on the whole head."""
    bank = attn_residual.AttnResidual(
        hidden, -(-(layers.stop) // BLOCK), block_residual=bank_rows
    )
    for layer in LAYER_LIST[layers]:
        hidden, prefix = bank.forward(
            hidden,
            None,
            layer.attn_proj,
            layer.attn_score_norm,
            layer.input_norm,
            write=layer.writes_block,
        )
        if layer.writes_block:
            prefix = None
        hidden, prefix = bank.forward(
            layer.attention(hidden),
            prefix,
            layer.ffn_proj,
            layer.ffn_score_norm,
            layer.post_norm,
        )
        hidden = layer.mlp(hidden) + prefix
    if not final:
        return hidden, bank.block_residual
    hidden, _ = bank.forward(hidden, None, OUT_PROJ, OUT_SCORE_NORM, FINAL_NORM)
    return hidden


def _staged(
    hidden,
    layers,
    bank_rows=None,
    *,
    read_after_write,
    writes_stream=(),
    final=True,
    holder=None,
):
    """The stage boundaries' order: each layer's output and the residual stay
    apart, and the next read folds the add into its aggregation. A layer in
    ``writes_stream`` adds the residual into its own output instead (a latent
    MoE's tail add) and hands on the written stream. ``holder``: a bank holder
    to open (one with a send pool), else a fresh one."""
    holder = AttnBank() if holder is None else holder
    holder.open(hidden, -(-(layers.stop) // BLOCK), bank_rows)
    # A stack's first stage, or a pipeline rank handed the whole head: the
    # stream is written and the read takes it alone.
    residual, contribution = hidden, None
    for idx in range(layers.start, layers.stop):
        layer = LAYER_LIST[idx]
        ops = layer.ops(holder)
        if contribution is None:
            hidden, residual = ops.attn_readout.read(residual, layer.input_norm)
        else:
            hidden, residual = ops.attn_readout.update_and_read(
                ops.attn_update, contribution, residual, layer.input_norm
            )
        attn_out = layer.attention(hidden)
        if residual is None and read_after_write:
            # What a stream written by the attention's read hands the FFN.
            hidden, residual = ops.ffn_readout.read(attn_out, layer.post_norm)
        else:
            hidden, residual = ops.ffn_readout.update_and_read(
                ops.attn_update, attn_out, residual, layer.post_norm
            )
        if idx in writes_stream:
            residual, contribution = layer.mlp(hidden) + residual, None
        else:
            contribution = layer.mlp(hidden)
    if contribution is None:
        if not final:
            return residual, holder.require().block_residual
        return AttnBankOutputRead(holder, OUT_PROJ, OUT_SCORE_NORM, FINAL_NORM)(
            residual
        )
    if not final:
        return contribution + residual, holder.require().block_residual
    # Called as the final norm of an output and its residual: it returns the
    # normalized output and the head it aggregated.
    hidden, head = AttnBankOutputRead(holder, OUT_PROJ, OUT_SCORE_NORM, FINAL_NORM)(
        contribution, residual
    )
    torch.testing.assert_close(head, contribution + residual, rtol=0, atol=0)
    return hidden


class TestAttnBankResidualOps(CustomTestCase):
    def setUp(self):
        patcher = patch.object(attn_residual, "_mix_fused", _mix)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.hidden = torch.randn(
            TOKENS, HIDDEN, generator=torch.Generator().manual_seed(7)
        )

    def assert_identical(self, got, want):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_the_stack_matches_the_reference_order(self):
        want = _reference(self.hidden, slice(0, LAYERS))
        for read_after_write in (False, True):
            for writes_stream in ((), (1, 3), (LAYERS - 1,)):
                with self.subTest(
                    read_after_write=read_after_write, writes_stream=writes_stream
                ):
                    got = _staged(
                        self.hidden,
                        slice(0, LAYERS),
                        read_after_write=read_after_write,
                        writes_stream=writes_stream,
                    )
                    self.assert_identical(got, want)

    def test_a_pipeline_rank_continues_from_the_head_and_the_bank(self):
        want = _reference(self.hidden, slice(0, LAYERS))
        # Split before a layer that writes a block and before one that reads,
        # after a layer that adds the residual itself and after one that
        # leaves the add to the next read.
        for split in (2, 3):
            for writes_stream in ((), (split - 1,)):
                with self.subTest(split=split, writes_stream=writes_stream):
                    head, bank_rows = _staged(
                        self.hidden,
                        slice(0, split),
                        read_after_write=False,
                        writes_stream=writes_stream,
                        final=False,
                    )
                    want_head, want_rows = _reference(
                        self.hidden, slice(0, split), final=False
                    )
                    # The wire carries what the reference order sends.
                    self.assert_identical(head, want_head)
                    self.assert_identical(bank_rows, want_rows)
                    got = _staged(
                        head,
                        slice(split, LAYERS),
                        bank_rows,
                        read_after_write=False,
                    )
                    self.assert_identical(got, want)

    def test_a_read_on_a_shard_aggregates_its_rows_of_the_bank(self):
        """After a reduce-scatter over attention TP each rank reads its
        contiguous shard of the rows, against the same shard of the bank."""
        generator = torch.Generator().manual_seed(3)
        hidden = torch.randn(4, HIDDEN, generator=generator)
        attn_out = torch.randn(4, HIDDEN, generator=generator)
        layer = LAYER_LIST[0]
        holder = AttnBank()
        holder.open(hidden, 1)
        ops = layer.ops(holder)
        # The write layer's attention read banks every token's row.
        ops.attn_readout.read(hidden, layer.input_norm)
        want, _ = ops.ffn_readout.read(attn_out, layer.post_norm)

        shard = slice(2, 4)
        second_of_two = SimpleNamespace(attn_tp_rank=1, attn_tp_size=2)
        with patch.object(attn_bank, "get_parallel", lambda: second_of_two):
            got, residual = ops.ffn_readout.read(attn_out[shard], layer.post_norm)
            self.assert_identical(got, want[shard])
            self.assert_identical(residual, attn_out[shard])
            with self.assertRaisesRegex(RuntimeError, "attention-TP shard"):
                ops.ffn_readout.read(attn_out[:3], layer.post_norm)

    def test_declared_capabilities(self):
        ops = LAYER_LIST[1].ops(AttnBank())
        # The updates are ordinary adds, so they may cross a pipeline boundary
        # and defer the sum they complete to the next read.
        for update in (ops.attn_update, ops.ffn_update):
            self.assertTrue(update.is_plain_add)
            self.assertFalse(update.applied_at_exit)
            self.assertTrue(update.outlives_layer)
        # The reads aggregate the bank, which no add+norm kernel computes, on
        # this rank's own rows.
        for readout in (ops.attn_readout, ops.ffn_readout):
            self.assertFalse(readout.is_plain_norm)
            self.assertTrue(readout.reads_before_dp_gather)


class _Stream:
    """A CUDA stream stand-in: its name and the streams it was ordered after."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait_stream", self.name, other.name))


class _Fence:
    """A send that read a pool slot: wait() orders the current stream after it."""

    def __init__(self, name, log, current):
        self.name, self.log, self.current = name, log, current

    def wait(self):
        self.log.append(("fence", self.name, self.current().name))


class TestAttnBankSendPool(CustomTestCase):
    """SGLANG_PP_SEND_POOL: a pipeline stage's bank, and the head and captures it
    hands on beside it, live in fixed slots allocated once before the KV plan.
    Forwards take the slots in turn, each only after the sends that read it last,
    and read exactly what a fresh bank gives."""

    BLOCKS = -(-LAYERS // BLOCK)

    def setUp(self):
        patcher = patch.object(attn_residual, "_mix_fused", _mix)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.hidden = torch.randn(
            TOKENS, HIDDEN, generator=torch.Generator().manual_seed(7)
        )
        self.log = []
        self.stream = _Stream("forward", self.log)

    def _pool(self, slots, *, max_tokens=TOKENS, blocks=BLOCKS, captures=0, sends=True):
        pool = AttnBankPool(
            slots=slots,
            max_tokens=max_tokens,
            blocks=blocks,
            hidden_size=HIDDEN,
            captures=captures,
            sends=sends,
            dtype=torch.float32,
            device="cpu",
            current_stream=lambda: self.stream,
        )
        # Stale contents, as uninitialized memory from new_empty may hold.
        for group in (pool.banks, pool.heads, pool.captures):
            for t in group or ():
                t.fill_(float("nan"))
        return pool

    def _fence(self, name):
        return _Fence(name, self.log, lambda: self.stream)

    def assert_identical(self, got, want):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_sizes_and_bytes_are_what_a_forward_hands_on(self):
        pool = self._pool(3, max_tokens=8, captures=2)
        self.assertEqual(len(pool.banks), 3)
        self.assertEqual(pool.banks[0].shape, (8, self.BLOCKS, HIDDEN))
        self.assertEqual(pool.heads[0].shape, (8, HIDDEN))
        self.assertEqual(pool.captures[0].shape, (8, 2 * HIDDEN))
        self.assertEqual(pool.send_bytes_per_token, (1 + self.BLOCKS + 2) * HIDDEN * 4)
        self.assertEqual(pool.nbytes, 3 * 8 * pool.send_bytes_per_token)
        # The last stage keeps its bank alone, and hands nothing on.
        last = self._pool(1, max_tokens=8, captures=2, sends=False)
        self.assertIsNone(last.heads)
        self.assertIsNone(last.captures)
        self.assertEqual(last.send_bytes_per_token, 0)
        self.assertEqual(last.nbytes, 8 * self.BLOCKS * HIDDEN * 4)

    def test_each_forward_takes_the_next_slot_and_allocates_no_bank(self):
        pool = self._pool(3)
        holder = AttnBank()
        holder.pool = pool
        want = _reference(self.hidden, slice(0, LAYERS))
        new_empty = torch.Tensor.new_empty
        fresh = []

        def counted(tensor, size, *args, **kwargs):
            fresh.append(tuple(size))
            return new_empty(tensor, size, *args, **kwargs)

        with patch.object(torch.Tensor, "new_empty", counted):
            for k in range(7):
                got = _staged(
                    self.hidden, slice(0, LAYERS), read_after_write=False, holder=holder
                )
                bank = holder.require().block_residual
                self.assertEqual(bank.data_ptr(), pool.banks[k % 3].data_ptr())
                self.assertIs(holder.views.bank, bank)
                self.assert_identical(got, want)
                holder.close()
        self.assertNotIn((TOKENS, self.BLOCKS, HIDDEN), fresh)
        self.assertEqual(pool.stats()["acquired"], 7)
        self.assertEqual(pool.stats()["fallbacks"], 0)

    def test_a_forward_over_the_budget_takes_a_fresh_bank_and_is_counted(self):
        pool = self._pool(2, max_tokens=TOKENS - 1)
        holder = AttnBank()
        holder.pool = pool
        got = _staged(
            self.hidden, slice(0, LAYERS), read_after_write=False, holder=holder
        )
        self.assertIsNone(holder.views)
        self.assertNotIn(
            holder.require().block_residual.data_ptr(),
            [b.data_ptr() for b in pool.banks],
        )
        self.assert_identical(got, _reference(self.hidden, slice(0, LAYERS)))
        self.assertEqual(pool.stats()["fallbacks"], 1)
        # So does a bank of another block count than the pool's.
        holder.open(self.hidden[:1], self.BLOCKS - 1)
        self.assertIsNone(holder.views)
        self.assertEqual(pool.stats()["fallbacks"], 2)
        # A forward inside a graph capture keeps its own bank too.
        holder.open(self.hidden[:1], self.BLOCKS, pooled=False)
        self.assertIsNone(holder.views)
        self.assertEqual(pool.stats()["acquired"], 0)

    def test_a_pooled_pipeline_rank_continues_bitwise_from_a_pooled_one(self):
        """Stale slots (NaN, or the previous forward's rows) read exactly as a
        fresh bank: the inherited rows are copied in and every later row is
        written before it is read."""
        want = _reference(self.hidden, slice(0, LAYERS))
        # A first rank that ends after layer 2 or 3 keeps one or two blocks.
        firsts = {split: AttnBank() for split in (2, 3)}
        for split, first in firsts.items():
            first.pool = self._pool(2, blocks=-(-split // BLOCK))
        second = AttnBank()
        second.pool = self._pool(2)
        for split in (2, 3, 2, 3):
            first = firsts[split]
            with self.subTest(split=split):
                head, bank_rows = _staged(
                    self.hidden,
                    slice(0, split),
                    read_after_write=False,
                    final=False,
                    holder=first,
                )
                want_head, want_rows = _reference(
                    self.hidden, slice(0, split), final=False
                )
                self.assert_identical(head, want_head)
                self.assert_identical(bank_rows, want_rows)
                got = _staged(
                    head,
                    slice(split, LAYERS),
                    bank_rows,
                    read_after_write=False,
                    holder=second,
                )
                self.assertIsNotNone(first.views)
                self.assertIsNotNone(second.views)
                self.assert_identical(got, want)

    def test_a_slot_is_taken_again_only_after_the_sends_that_read_it(self):
        pool = self._pool(3)
        views = []
        for k in range(3):
            views.append(pool.acquire(TOKENS))
            self.assertTrue(pool.retire(views[-1].bank, [self._fence(f"send{k}")]))
        self.assertEqual(self.log, [])
        # The fourth forward takes slot 0: it waits only for the send of the first.
        again = pool.acquire(TOKENS)
        self.assertEqual(again.bank.data_ptr(), views[0].bank.data_ptr())
        self.assertEqual(self.log, [("fence", "send0", "forward")])
        # Waited once: taking the slot again waits for nothing more.
        self.log.clear()
        pool.acquire(TOKENS)
        pool.acquire(TOKENS)
        self.assertEqual(
            self.log,
            [("fence", "send1", "forward"), ("fence", "send2", "forward")],
        )
        self.log.clear()
        pool.acquire(TOKENS)
        self.assertEqual(self.log, [])
        # A slot whose last forward ran on another stream: that stream first.
        self.stream = _Stream("side", self.log)
        pool.acquire(TOKENS)
        self.assertEqual(self.log, [("wait_stream", "side", "forward")])
        # A bank that is not a slot retires nothing.
        self.assertFalse(pool.retire(torch.empty(TOKENS, self.BLOCKS, HIDDEN), []))

    def test_the_head_and_the_captures_are_written_into_the_slot(self):
        from sglang.srt.layers.layer_boundary import PLAIN_ADD
        from sglang.srt.layers.layer_boundary.residual import batch
        from sglang.srt.models.kimi_k3 import _cat_last

        pool = self._pool(2, captures=2)
        views = pool.acquire(TOKENS)
        fb = SimpleNamespace(residual_stream=None)
        batch.start(fb)
        stream = batch.stream_of(fb)
        residual = torch.randn(TOKENS, HIDDEN)
        output = torch.randn(TOKENS, HIDDEN)
        stream.write(residual)
        folded = batch.fold(stream.record(output, PLAIN_ADD), fb, out=views.head)
        self.assertEqual(folded.data_ptr(), views.head.data_ptr())
        self.assert_identical(folded, output + residual)
        proxy = batch.to_pp(folded, fb)
        self.assertIs(proxy["hidden_states"], folded)
        self.assertNotIn("residual", proxy.tensors)

        taps = [torch.randn(TOKENS, HIDDEN), torch.randn(TOKENS, HIDDEN)]
        cat = _cat_last(taps, views.captures)
        self.assertEqual(cat.data_ptr(), views.captures.data_ptr())
        self.assert_identical(cat, torch.cat(taps, dim=-1))
        # Another width (taps the pool was not sized for) gets a fresh tensor.
        other = _cat_last(taps[:1], views.captures)
        self.assertNotEqual(other.data_ptr(), views.captures.data_ptr())
        self.assert_identical(other, taps[0])

    def test_the_k31_stages_size_their_pool_from_their_layers_and_taps(self):
        """K3.1 prefill (12,12,12,12,12,12,12,9 layers, 12-layer blocks, H 7168,
        bf16, 32768 tokens, window 2): the head, every block so far and every
        tap before the stage's last layer, in three slots; the last stage one
        bank. The proxy bytes are those its CE ring slots were logged at
        (1346 ... 5378 MiB less 2) with taps that give 1,1,2,2,3,4,4."""
        from sglang.srt.models.kimi_k3 import KimiK3LinearModel

        taps = [2, 30, 50, 65]
        ends = [12, 24, 36, 48, 60, 72, 84, 93]
        rings = [1346, 1794, 2690, 3138, 4034, 4930, 5378]
        for rank, end in enumerate(ends):
            last = rank == len(ends) - 1
            model = SimpleNamespace(
                attn_bank=AttnBank(),
                pp_group=SimpleNamespace(is_last_rank=last),
                end_layer=end,
                config=SimpleNamespace(attn_res_block_size=12, hidden_size=7168),
                dspark_layers_to_capture=None,
            )
            model._pp_captures_sent = lambda layers=None, m=model: (
                KimiK3LinearModel._pp_captures_sent(m, layers)
            )
            pool = KimiK3LinearModel.alloc_pp_send_pool(
                model,
                slots=3,
                max_tokens=32768,
                dtype=torch.bfloat16,
                device="meta",
                capture_layers=taps,
            )
            self.assertIs(model.attn_bank.pool, pool)
            proxy = KimiK3LinearModel.pp_proxy_bytes_per_token(model, 2, taps)
            with self.subTest(rank=rank):
                if last:
                    self.assertEqual(pool.slots, 1)
                    self.assertEqual(pool.send_bytes_per_token, 0)
                    self.assertEqual(pool.nbytes >> 20, 8 * 448)
                    continue
                self.assertEqual((32768 * proxy >> 20) + 2, rings[rank])
                self.assertEqual(pool.slots, 3)
                self.assertEqual(pool.send_bytes_per_token, proxy)
                self.assertEqual(pool.nbytes, 3 * 32768 * proxy)
        # Without taps set or planned, the proxy carries the head and the blocks.
        model.end_layer, model.pp_group.is_last_rank = 72, False
        self.assertEqual(
            KimiK3LinearModel.pp_proxy_bytes_per_token(model, 2), 7 * 7168 * 2
        )


class _CudaNorm(torch.nn.Module):
    def __init__(self, hidden, generator):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.rand(hidden, generator=generator, device="cuda") + 0.5).bfloat16()
        )
        self.variance_epsilon = 1e-6

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x32 * self.weight.float()).to(x.dtype)


class _CudaProj(torch.nn.Module):
    def __init__(self, hidden, generator):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(1, hidden, generator=generator, device="cuda") * 0.05).bfloat16()
        )

    def forward(self, x):
        return x @ self.weight.t(), None


@unittest.skipUnless(torch.cuda.is_available(), "the bank's CUDA kernels (run on a GPU claim)")
class TestAttnBankSendPoolCuda(CustomTestCase):
    """GPU: a stage run in a pool slot, stale or reused, gives the bytes a fresh
    bank gives with the bank's own kernels (the TMA kernel at H 7168 on SM100+,
    else the triton pipeline); and a slot is rewritten only after the slow send
    that reads it."""

    H, BLOCK, LAYERS, SPLIT = 7168, 3, 8, 5

    def setUp(self):
        g = torch.Generator(device="cuda").manual_seed(5)
        self.layers = [
            SimpleNamespace(
                attn_proj=_CudaProj(self.H, g),
                attn_norm=_CudaNorm(self.H, g),
                ffn_proj=_CudaProj(self.H, g),
                ffn_norm=_CudaNorm(self.H, g),
                input_norm=_CudaNorm(self.H, g),
                post_norm=_CudaNorm(self.H, g),
                attn_weight=0.3 + 0.1 * i,
                mlp_weight=-0.2 + 0.05 * i,
            )
            for i in range(self.LAYERS)
        ]

    def _stage(self, hidden, layers, inherited, buffer):
        blocks = -(-layers.stop // self.BLOCK)
        bank = attn_residual.AttnResidual(hidden, blocks, inherited, buffer=buffer)
        for idx in range(layers.start, layers.stop):
            layer, writes = self.layers[idx], idx % self.BLOCK == 0
            hidden, prefix = bank.forward(
                hidden, None, layer.attn_proj, layer.attn_norm, layer.input_norm, write=writes
            )
            if writes:
                prefix = None
            attn_out = torch.tanh(hidden) * layer.attn_weight
            hidden, prefix = bank.forward(
                attn_out, prefix, layer.ffn_proj, layer.ffn_norm, layer.post_norm
            )
            hidden = torch.sin(hidden) * layer.mlp_weight + prefix
        return hidden, bank.block_residual

    def _pipeline(self, hidden, slots=(None, None)):
        head, rows = self._stage(hidden, slice(0, self.SPLIT), None, slots[0])
        out, _ = self._stage(head, slice(self.SPLIT, self.LAYERS), rows, slots[1])
        return head, rows.clone(), out

    def test_a_stale_or_reused_slot_reads_as_a_fresh_bank_bitwise(self):
        for tokens in (37, 4099):
            with self.subTest(tokens=tokens):
                g = torch.Generator(device="cuda").manual_seed(tokens)
                hidden = torch.randn(tokens, self.H, generator=g, device="cuda").bfloat16()
                want = self._pipeline(hidden)
                again = self._pipeline(hidden)
                for w, a in zip(want, again):
                    self.assertTrue(torch.equal(w, a), "the kernels are not deterministic")
                pools = [
                    AttnBankPool(
                        slots=1, max_tokens=4100, blocks=-(-end // self.BLOCK),
                        hidden_size=self.H, captures=0, sends=False,
                        dtype=torch.bfloat16, device="cuda",
                    )
                    for end in (self.SPLIT, self.LAYERS)
                ]
                for stale in ("nan", "garbage", "reused"):
                    for pool in pools:
                        for bank in pool.banks:
                            if stale == "nan":
                                bank.fill_(float("nan"))
                            elif stale == "garbage":
                                bank.normal_(0, 30, generator=g)
                    if stale == "reused":
                        self._pipeline(torch.randn_like(hidden), [p.acquire(tokens).bank for p in pools])
                    got = self._pipeline(hidden, [p.acquire(tokens).bank for p in pools])
                    for w, x in zip(want, got):
                        self.assertTrue(torch.equal(w, x), stale)

    def test_a_slot_is_rewritten_only_after_the_send_that_reads_it(self):
        from sglang.srt.managers.pp_ce_push import _EventWork

        pool = AttnBankPool(
            slots=1, max_tokens=4096, blocks=2, hidden_size=self.H, captures=0,
            sends=True, dtype=torch.bfloat16, device="cuda",
        )
        views = pool.acquire(4096)
        views.bank.fill_(1.0)
        push = torch.cuda.Stream()
        push.wait_stream(torch.cuda.current_stream())
        landed = torch.empty_like(views.bank)
        with torch.cuda.stream(push):
            torch.cuda._sleep(200_000_000)  # a send held up ~0.1 s
            landed.copy_(views.bank)
            done = torch.cuda.Event()
            done.record(push)
        self.assertTrue(pool.retire(views.bank, [_EventWork(done)]))
        again = pool.acquire(4096)
        again.bank.fill_(2.0)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(landed, torch.ones_like(landed)))
        self.assertTrue(torch.equal(again.bank, torch.full_like(again.bank, 2.0)))


class TestAttnBankFastInherit(CustomTestCase):
    """SGLANG_ATTN_RES_FAST_INHERIT: a later pipeline rank copies the inherited bank rows with a pitched row copy
    instead of a strided copy_, and gets the same bytes."""

    def _bank(self, tokens, blocks, inherited, fast):
        from sglang.srt.environ import envs

        with envs.SGLANG_ATTN_RES_FAST_INHERIT.override(fast):
            hidden = torch.zeros(tokens, inherited.size(2), dtype=inherited.dtype, device=inherited.device)
            return attn_residual.AttnResidual(hidden, blocks, inherited)

    @unittest.skipUnless(torch.cuda.is_available(), "the pitched copy is a Triton kernel")
    def test_the_pitched_copy_matches_copy_bitwise(self):
        for tokens, n, blocks, hidden in ((37, 3, 5, 7168), (5, 1, 8, 24), (4099, 7, 8, 7168)):
            inherited = torch.randn(tokens, n, hidden, device="cuda", dtype=torch.bfloat16)
            fast = self._bank(tokens, blocks, inherited, True)
            ref = self._bank(tokens, blocks, inherited, False)
            self.assertEqual(fast.num_valid_blocks, n)
            self.assertTrue(torch.equal(fast.block_residual[:, :n], ref.block_residual[:, :n]))
            self.assertTrue(torch.equal(fast.block_residual[:, :n], inherited))

    def test_a_cpu_bank_keeps_copy(self):
        inherited = torch.randn(3, 2, 8)
        bank = self._bank(3, 4, inherited, True)
        self.assertTrue(torch.equal(bank.block_residual[:, :2], inherited))


class TestAttnBankFusedAllReduce(CustomTestCase):
    """A bank's FFN read can supply a kernel that completes the attention
    output's sum together with the pending residual add on every row; the
    read then aggregates the stream that kernel wrote."""

    def setUp(self):
        patcher = patch.object(attn_residual, "_mix_fused", _mix)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def fusion(takes):
        def run(hidden, residual, forward_batch):
            if not takes:
                return None
            return hidden if residual is None else hidden + residual

        return ReadoutFusion(SumGroup.ATTN_TP, run)

    @staticmethod
    def ops(bank, fusions):
        layer = LAYER_LIST[1]
        return AttnBankState(
            bank,
            layer.attn_proj,
            layer.attn_score_norm,
            layer.ffn_proj,
            layer.ffn_score_norm,
            ffn_input_fusions=fusions,
        ).residual_ops()

    def test_the_fused_stream_reads_as_the_entry_would(self):
        hidden = torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(3))
        residual = torch.randn(
            TOKENS, HIDDEN, generator=torch.Generator().manual_seed(4)
        )
        results = []
        for takes in (True, False):
            holder = AttnBank()
            # A bank with one snapshot, as after the first block.
            holder.open(torch.randn(TOKENS, HIDDEN), 2).write(
                torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(5))
            )
            ops = self.ops(holder, (self.fusion(takes),))
            with patch.object(
                comm_ops, "attn_tp_all_reduce", side_effect=lambda h, fb, **kw: h
            ) as reduce:
                results.append(
                    comm_ops._reduce_update_read(
                        hidden.clone(),
                        residual.clone(),
                        None,
                        LAYER_LIST[1].post_norm,
                        gathers_residual=False,
                        fusions=(),
                        read_fusions=ops.ffn_readout.completing_fusions,
                        read=ops.ffn_readout,
                        update=ops.ffn_update,
                    )
                )
            # Only a kernel that declines the batch leaves the sum to the
            # boundary's own all-reduce.
            self.assertEqual(reduce.called, not takes)
        for fused, unfused in zip(*results):
            torch.testing.assert_close(fused, unfused, rtol=0, atol=0)


class TestAttnBankSpMoeStages(CustomTestCase):
    """A latent MoE dispatched over an a2a backend with attention TP runs on
    this rank's shard of the rows: the FFN's entry reduce-scatters the
    attention output and slices the residual, and each MoE layer's exit
    gathers its stream back to every row, which the bank's next read needs."""

    def build(self, *, reads_slices=False):
        holder = AttnBank()
        with (
            fixture.planning(
                fixture.parallel_of(attn_dp=1, attn_tp=2),
                a2a=True,
                boundary_reduction="ar",
            ),
            layer_stack(),
        ):
            return [
                append_stages(
                    (
                        declare_attn(read=ops.attn_readout, update=ops.attn_update),
                        fixture.Norm(),
                    ),
                    (
                        declare_ffn(
                            read=ops.ffn_readout,
                            update=REPLACE_AT_EXIT,
                            sparse=True,
                            next_layer_sparse=True,
                            output_complete=True,
                        ),
                        fixture.Norm(),
                    ),
                )[1]
                for ops in (
                    LAYER_LIST[i].ops(holder, reads_slices=reads_slices)
                    for i in range(3)
                )
            ]

    def entry_step(self, ffn):
        prepare = ffn.plan.paths[BatchVariant.ORDINARY].entry.prepare
        return prepare.keywords["step"]

    def test_each_moe_layer_returns_to_every_row(self):
        for ffn in self.build():
            step = self.entry_step(ffn)
            self.assertIs(step.func, comm_ops._attn_tp_reduce_scatter_update_read)
            self.assertTrue(step.keywords["scatters_residual"])
            self.assertIs(step.keywords["read"], ffn.declaration.read)
            move = ffn.plan.paths[BatchVariant.ORDINARY].output_move
            self.assertIs(move.func, update_attn_tp_gather_output)

    def test_the_exit_gather_falls_back_when_its_kernel_declines(self):
        class Update:
            def update(self, hidden_states, residual):
                return hidden_states + 1

        shard = torch.zeros(2, HIDDEN)
        with patch.object(comm_moves, "attn_tp_gather", lambda h: torch.cat([h, h])):
            tuned, _ = update_attn_tp_gather_output(
                shard,
                None,
                None,
                update=Update(),
                gather=lambda h: torch.full((4, HIDDEN), 7.0),
            )
            fallback, _ = update_attn_tp_gather_output(
                shard, None, None, update=Update(), gather=lambda h: None
            )
        torch.testing.assert_close(tuned, torch.full((4, HIDDEN), 7.0))
        torch.testing.assert_close(fallback, torch.ones(4, HIDDEN))

    def test_the_shard_entry_reads_the_kernels_stream_as_its_own(self):
        hidden = torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(8))
        residual = torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(9))

        class Update:
            bind = None
            replay_update = None
            is_plain_add = True

            def slice_residual_attn_tp(self, residual):
                return residual[:2]

        def scatter_add(takes):
            def run(hidden_states, residual, forward_batch):
                return hidden_states[:2] + residual[:2] if takes else None

            return run

        results = []
        for takes in (True, False):
            holder = AttnBank()
            holder.open(torch.randn(4, HIDDEN), 2).write(
                torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(10))
            )
            ops = AttnBankState(
                holder,
                LAYER_LIST[1].attn_proj,
                LAYER_LIST[1].attn_score_norm,
                LAYER_LIST[1].ffn_proj,
                LAYER_LIST[1].ffn_score_norm,
            ).residual_ops()
            with (
                patch.object(attn_residual, "_mix_fused", _mix),
                patch.object(comm_ops, "attn_tp_reduce_scatter", lambda h: h[:2]),
                patch.object(
                    attn_bank,
                    "get_parallel",
                    lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=0),
                ),
            ):
                results.append(
                    comm_ops._attn_tp_reduce_scatter_update_read(
                        hidden.clone(),
                        residual.clone(),
                        None,
                        LAYER_LIST[1].post_norm,
                        scatters_residual=True,
                        read_fusions=(
                            ReadoutFusion(
                                SumGroup.ATTN_TP, scatter_add(takes), scatters=True
                            ),
                        ),
                        read=ops.ffn_readout,
                        update=Update(),
                    )
                )
        for fused, unfused in zip(*results):
            torch.testing.assert_close(fused, unfused, rtol=0, atol=0)


class TestAttnBankOnShards(CustomTestCase):
    """With the stream kept on this rank's attention-TP shard across MoE
    layers, a write layer snapshots only this rank's rows of the bank. Reads
    take the matching rows to the end, where the final read gathers what it
    read; a read of every row after such a write is refused, since the other
    ranks' rows of this bank are stale."""

    def setUp(self):
        for patcher in (
            patch.object(attn_residual, "_mix_fused", _mix),
            # The second of two attention-TP ranks: rows 2 and 3 of 4.
            patch.object(
                attn_bank,
                "get_parallel",
                lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=1),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.hidden = torch.randn(
            4, HIDDEN, generator=torch.Generator().manual_seed(11)
        )

    def open(self):
        holder = AttnBank()
        # One snapshot of every row, as after the first block.
        holder.open(self.hidden, 3).write(self.hidden * 0.5)
        return holder

    @staticmethod
    def final_read(holder, gather=None):
        return AttnBankOutputRead(
            holder, OUT_PROJ, OUT_SCORE_NORM, FINAL_NORM, attn_tp_gather=gather
        )

    def test_the_final_read_of_a_shard_gathers_what_it_read(self):
        holder = self.open()
        every_row = self.final_read(holder)(self.hidden)

        def all_gather(shard, *, owned=False):
            # The output outlives the stack: it may not share a buffer.
            self.assertTrue(owned)
            return torch.cat([torch.zeros_like(shard), shard])

        tuned = torch.full((4, HIDDEN), 3.0)
        with (
            patch.object(
                attn_residual.AttnResidual, "forward_sp_all_gather", return_value=None
            ) as kernel,
            patch.object(comm_moves, "attn_tp_gather", all_gather),
        ):
            for gather in (None, lambda h: None):
                kernel.reset_mock()
                got = self.final_read(holder, gather)(self.hidden[2:])
                torch.testing.assert_close(got[2:], every_row[2:], rtol=0, atol=0)
                if gather is None:
                    kernel.assert_not_called()
                else:
                    kernel.assert_called_once()
            got = self.final_read(holder, lambda h: tuned)(self.hidden[2:])
            self.assertIs(got, tuned)
        fused = torch.full((4, HIDDEN), 5.0)
        with patch.object(
            attn_residual.AttnResidual,
            "forward_sp_all_gather",
            return_value=(fused, None),
        ) as kernel:
            got = self.final_read(holder, lambda h: tuned)(self.hidden[2:])
        self.assertIs(got, fused)
        self.assertEqual(kernel.call_args.kwargs["rows"], slice(2, 4))

    def test_a_read_of_every_row_after_a_shard_write_is_refused(self):
        holder = self.open()
        layer = LAYER_LIST[2]
        self.assertTrue(layer.writes_block)
        layer.ops(holder).attn_readout.read(self.hidden[2:], layer.input_norm)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.final_read(holder)(self.hidden)
        with (
            patch.object(
                attn_residual.AttnResidual, "forward_sp_all_gather", return_value=None
            ),
            patch.object(
                comm_moves,
                "attn_tp_gather",
                lambda shard, owned=False: torch.cat([shard, shard]),
            ),
        ):
            self.final_read(holder)(self.hidden[2:])

    def test_the_fused_reads_are_offered_on_request(self):
        def scatter_add(hidden_states, residual, forward_batch):
            return None

        scatter = ReadoutFusion(SumGroup.ATTN_TP, scatter_add, scatters=True)
        for fuses in (False, True):
            with self.subTest(fuses_slice_collectives=fuses):
                ops = AttnBankState(
                    AttnBank(),
                    LAYER_LIST[1].attn_proj,
                    LAYER_LIST[1].attn_score_norm,
                    LAYER_LIST[1].ffn_proj,
                    LAYER_LIST[1].ffn_score_norm,
                    ffn_input_fusions=(scatter,),
                    fuses_slice_collectives=fuses,
                ).residual_ops()
                gathers = ops.attn_readout.gathering_reads
                fusions = ops.ffn_readout.completing_fusions
                if not fuses:
                    self.assertEqual(gathers, ())
                    self.assertEqual(fusions, (scatter,))
                    continue
                self.assertEqual(len(gathers), 1)
                # The fused reduce-scatter and read first, then the
                # reduce-scatter with the residual add alone.
                self.assertEqual([f.reads for f in fusions], [True, False])
                self.assertTrue(fusions[0].scatters)
                self.assertIs(fusions[1], scatter)


if __name__ == "__main__":
    unittest.main()
