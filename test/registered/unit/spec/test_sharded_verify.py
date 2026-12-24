"""Target sampling on vocabulary shards (SGLANG_Q35MF_SHARDED_VERIFY).

Greedy: the per-shard keys reduced across shards pick exactly torch.argmax over the
gathered FP32 logits, ties to the smaller token id included, at TP 2 / 4 / 8.
Temperature rows: the Gumbel-max sample has the distribution softmax(logits / T),
whole or split into shards (chi-square against the exact probabilities). The
fallback gather rebuilds the stock gathered FP32 logits exactly. The LL key exchange
(SGLANG_PERFLL_VERIFY_LL_KEYS) returns every row's max over all ranks' keys, launch after
launch, whether the other ranks' words are already there or land while it polls.
The race's fused tail (SGLANG_Q38_SPEC_TAIL_FUSED) writes exactly what today's race
target -> chain_accept -> sharded argmax -> chain_accept (injected acceptance) writes,
and so the same commit outputs, while still running the injected acceptance's bonus
argmax pass as today; greedy top_k 1 rows in a sampled batch take the argmax, sampled
rows the exact top-k / top-p distribution."""

import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from sglang.srt.speculative import sharded_verify
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    _reduce_keys,
    gather_full_logits,
    key_splits,
    keys_to_tokens,
    shard_keys,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

VOCAB = 248320


def _sharded_tokens(full, tp, temperatures=None, seeds=None, split=False):
    width = -(-full.shape[1] // tp)
    splits = key_splits(width) if split else 1
    keys = []
    for rank in range(tp):
        start = rank * width
        part = full[:, start : start + width].contiguous()
        shard = VocabShard(start=start, valid=part.shape[1], vocab_size=full.shape[1])
        keys.append(shard_keys(part, shard, temperatures, seeds, splits).view(-1))
    return keys_to_tokens(torch.cat(keys), tp, splits)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestShardedGreedy(CustomTestCase):
    def test_matches_argmax(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        for rows in (1, 7, 112, 896):
            full = (
                torch.randn(rows, VOCAB, device="cuda", generator=gen) * 4
            ).bfloat16()
            # ties across shard boundaries, an all-equal row, a row of zeros of both signs
            peak = full.float().max() + 1
            full[0, 5] = full[0, VOCAB - 3] = peak
            if rows > 2:
                full[1].fill_(1.5)
                full[2].zero_()
                full[2, 1::2] = -0.0
            want = torch.argmax(full.float(), dim=-1)
            for tp in (2, 4, 8, 16):
                for split in (False, True):
                    with self.subTest(rows=rows, tp=tp, split=split):
                        got = _sharded_tokens(full, tp, split=split)
                        self.assertTrue(torch.equal(got, want))

    def test_split_temperature_rows_match_unsplit(self):
        # the Gumbel noise is drawn per (seed, token id), so splitting a shard's columns
        # into parts picks the same token as one program over the shard
        gen = torch.Generator(device="cuda").manual_seed(2)
        rows = 56
        full = (torch.randn(rows, VOCAB, device="cuda", generator=gen) * 3).bfloat16()
        temps = torch.rand(rows, device="cuda", generator=gen) + 0.3
        temps[::5] = 0.0
        seeds = torch.randint(0, 2**31 - 1, (rows,), device="cuda", generator=gen)
        for tp in (1, 8, 16):
            with self.subTest(tp=tp):
                want = _sharded_tokens(full, tp, temps, seeds)
                got = _sharded_tokens(full, tp, temps, seeds, split=True)
                self.assertTrue(torch.equal(got, want))

    def test_reduce_strided_rank_rows(self):
        # the multimem exchange's layout: a buffer row per logits row, rank r's parts at
        # column parts * r, the buffer wider than world * parts
        gen = torch.Generator(device="cuda").manual_seed(3)
        rows, world, parts, pad = 7, 8, 16, 32
        keys = torch.randint(
            -(2**62), 2**62, (world, rows, parts), device="cuda", generator=gen
        )
        buf = torch.zeros(rows, world * parts + pad, dtype=torch.int64, device="cuda")
        buf[:, : world * parts] = keys.permute(1, 0, 2).reshape(rows, -1)
        want = keys_to_tokens(keys.reshape(-1), world, parts)
        got = _reduce_keys(buf, rows, world, parts, parts, buf.stride(0))
        self.assertTrue(torch.equal(got, want))
        best = keys.amax(dim=(0, 2))
        self.assertTrue(torch.equal(got, 0xFFFFFFFF - (best & 0xFFFFFFFF)))

    def test_padding_columns_never_win(self):
        full = torch.zeros(3, 1024, device="cuda", dtype=torch.bfloat16)
        full[:, 1000:] = 100.0
        shard = VocabShard(start=0, valid=1024, vocab_size=1000)
        got = keys_to_tokens(shard_keys(full, shard), 1)
        self.assertTrue(
            torch.equal(got, torch.zeros(3, dtype=torch.int64, device="cuda"))
        )


@triton.jit
def _plain_st_b64(addr, val, mask):
    # _ll_st_b64 on one GPU: a plain store into this rank's own buffer
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $3, 1;
            @!%p0 bra end;
            st.relaxed.sys.global.b64 [$1], $2;
            end:
        }
        """,
        "=r,l,l,r",
        args=[addr, val, mask.to(tl.int32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestLLKeys(CustomTestCase):
    """_ll_keys_kernel as rank 0 of WORLD ranks on one GPU (its multimem store made a plain
    one), the other ranks' words written by the test. Each launch is followed at once by
    another kernel and nothing syncs the host until the end. Every row must get the max over
    all ranks' keys. A warp once left the poll on a stale block-wide count and took words a
    slot held from an earlier launch: wrong tokens for a block of rows (168 of 600 launches
    at 56 rows on one rank)."""

    LAUNCHES = 600

    def _check(self, world, rows, late):
        maxr = sharded_verify._LL_MAX_ROWS
        gen = torch.Generator(device="cuda").manual_seed(world * 100 + rows)
        buf = torch.zeros(
            sharded_verify._LL_SLOTS * world * maxr * 2, dtype=torch.int64, device="cuda"
        )
        epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        writer = torch.cuda.Stream()
        # load the writer's kernels now: lazy loading them would wait for a spinning poll
        torch.cuda._sleep(1)
        torch.empty_like(buf)[torch.arange(2, device="cuda")] = 0
        launches = []
        for i in range(self.LAUNCHES):
            keys = torch.randint(
                -(2**62), 2**62, (world, rows, 2), device="cuda", generator=gen
            )
            want = 0xFFFFFFFF - (keys.amax(dim=(0, 2)) & 0xFFFFFFFF)
            tag, slot = i + 1, (i + 1) % 3
            at = torch.cat(
                [
                    ((slot * world + q) * maxr + torch.arange(rows, device="cuda")) * 2
                    for q in range(1, world)
                ]
                or [torch.empty(0, dtype=torch.int64, device="cuda")]
            )
            others = keys[1:].amax(dim=2).reshape(-1)
            lo = (others & 0xFFFFFFFF) | (tag << 32)
            hi = ((others >> 32) & 0xFFFFFFFF) | (tag << 32)
            if late:
                # the other ranks' words land ~10 us after this launch begins to poll
                writer.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(writer):
                    torch.cuda._sleep(20_000)
                    buf[at] = lo
                    buf[at + 1] = hi
            else:
                buf[at] = lo
                buf[at + 1] = hi
            tokens = torch.full((rows,), -5, dtype=torch.int64, device="cuda")
            sharded_verify._ll_keys_kernel[(1,)](
                keys[0].contiguous(),
                2,
                rows,
                buf.data_ptr(),
                buf.data_ptr(),
                epoch,
                tokens,
                RANK=0,
                WORLD=world,
                MAXR=maxr,
                BLOCK_R=max(16, triton.next_power_of_2(rows)),
                BLOCK_P=2,
                KEY_FLOOR=sharded_verify._KEY_FLOOR,
                SPIN_LIMIT=1 << 22,
                num_warps=4,
            )
            torch.empty(rows, dtype=torch.int32, device="cuda").fill_(3)
            launches.append((tokens, want))
        torch.cuda.synchronize()
        wrong = sum(not torch.equal(t, w) for t, w in launches)
        self.assertEqual(wrong, 0, f"{wrong} of {self.LAUNCHES} launches")
        self.assertEqual(int(epoch), self.LAUNCHES)

    def test_every_row_gets_every_ranks_max(self):
        with patch.object(sharded_verify, "_ll_st_b64", _plain_st_b64):
            for world in (1, 2, 8):
                for rows in (7, 28, 56, 63):
                    for late in (False, True) if world > 1 else (False,):
                        with self.subTest(world=world, rows=rows, late=late):
                            self._check(world, rows, late)


class _FakeGroup:
    """all_gather_into_tensor over shards held on one device, rank order."""

    def __init__(self, shards):
        self.shards, self.world_size = shards, len(shards)

    def all_gather_into_tensor(self, output, input):
        output.copy_(torch.cat([s.reshape(-1) for s in self.shards]))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestGatherFullLogits(CustomTestCase):
    def test_matches_concat_slice_cast(self):
        # the fallback must rebuild the stock gathered logits exactly: rank-major
        # vocabulary columns, cut to the vocabulary, FP32
        full = torch.randn(7, 1000, device="cuda").bfloat16()
        for tp in (2, 8):
            with self.subTest(tp=tp):
                width = -(-1000 // tp)
                padded = torch.nn.functional.pad(full, (0, width * tp - 1000))
                shards = list(padded.split(width, dim=1))
                shard = VocabShard(start=0, valid=width, vocab_size=1000)
                got = gather_full_logits(shards[0], shard, _FakeGroup(shards))
                self.assertTrue(torch.equal(got, full.float()))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestShardedGumbel(CustomTestCase):
    def _check(self, logits, temperature, tp, samples=200_000):
        from scipy.stats import chi2

        # one logits row repeated with stride 0; every row draws its own noise
        full = logits.view(1, -1).expand(samples, -1)
        temps = torch.full((samples,), temperature, device="cuda")
        seeds = torch.arange(samples, device="cuda", dtype=torch.int64) * 7919 + 1
        width = -(-logits.numel() // tp)
        keys = []
        for rank in range(tp):
            start = rank * width
            part = full[:, start : start + width]
            shard = VocabShard(
                start=start, valid=part.shape[1], vocab_size=logits.numel()
            )
            keys.append(shard_keys(part, shard, temps, seeds))
        tokens = keys_to_tokens(torch.cat(keys), tp)
        counts = torch.bincount(tokens, minlength=logits.numel()).double()
        probs = torch.softmax(logits.double() / temperature, dim=-1)
        expected = probs * samples
        # pool the tail so every bin expects at least 5 draws
        big = expected >= 5
        obs = torch.cat([counts[big], counts[~big].sum().view(1)])
        exp = torch.cat([expected[big], expected[~big].sum().view(1)])
        stat = ((obs - exp) ** 2 / exp.clamp_min(1e-12)).sum().item()
        p_value = chi2.sf(stat, obs.numel() - 1)
        self.assertGreater(p_value, 1e-4, f"chi2 {stat:.1f} over {obs.numel()} bins")

    def test_distribution(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        logits = (torch.randn(4096, device="cuda", generator=gen) * 3).bfloat16()
        for temperature in (1.0, 0.6):
            for tp in (1, 8):
                with self.subTest(temperature=temperature, tp=tp):
                    self._check(logits, temperature, tp)


def _race_keys(full, tp, state):
    """The race's exchanged keys [rows, tp * KP] of `full` split into tp vocabulary shards."""
    from sglang.srt.speculative import sharded_topk_race as race

    width = -(-full.shape[1] // tp)
    keys = [
        race.shard_top20(full[:, r * width : (r + 1) * width].contiguous(), r * width, state)
        for r in range(tp)
    ]
    return torch.stack(keys, dim=1).reshape(full.shape[0], tp * race.KP)


def _race_state(seed):
    from sglang.srt.speculative import sharded_topk_race as race

    state = race.new_state("cuda", 64)
    state["seed"].fill_(seed)
    return state


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestRaceTailFused(CustomTestCase):
    """SGLANG_Q38_SPEC_TAIL_FUSED against eagle_sample's race branch of today, step by step."""

    TP, WIDTH, VOCAB = 4, 4, 62080 * 4

    def _today(self, full, keys, temps, topks, topps, cand, sim_len, real_draft, seed, argmax_pass):
        from sglang.kernels.ops.speculative.eagle import chain_accept
        from sglang.srt.speculative import sharded_topk_race as race

        bs, width = cand.shape
        rows = bs * width
        state = _race_state(seed)
        target = race.final(rows, temps, topks, topps, state, keys=keys, G=self.TP, W=width)
        tree = self._chain_tree(bs, width)
        predict = torch.empty(rows, dtype=torch.int32, device="cuda")
        accept_index = torch.empty((bs, width), dtype=torch.int32, device="cuda")
        num = torch.empty(bs, dtype=torch.int32, device="cuda")
        common = dict(predict=predict, accept_index=accept_index, num_correct_drafts=num, candidates=cand, **tree)
        chain_accept(**common, target_predict=target, bonus_target=None, simulated_acc_len=None,
                     real_draft_tokens=False, verify=True, finish=False)
        if sim_len is None:
            return predict, num + 1, accept_index, state["seed"]
        # eagle_sample: a real-draft-token bonus is _target_argmax -> sharded_target_tokens
        bonus = argmax_pass(full, None, None).view(bs, width) if real_draft else target.view(bs, width)
        accept_lens, accept_index = chain_accept(
            **common, target_predict=None, bonus_target=bonus, simulated_acc_len=sim_len,
            real_draft_tokens=real_draft, verify=False, finish=True,
        )
        return predict, accept_lens, accept_index, state["seed"]

    @staticmethod
    def _chain_tree(bs, width):
        col = torch.arange(width, device="cuda").expand(bs, width)
        return dict(
            retrieve_index=torch.arange(bs * width, device="cuda").view(bs, width),
            retrieve_next_token=torch.where(col < width - 1, col + 1, -1),
            retrieve_next_sibling=torch.full((bs, width), -1, device="cuda", dtype=torch.int64),
        )

    def _fused(self, full, keys, temps, topks, topps, cand, sim_len, sim, seed, argmax_pass):
        # eagle_utils.race_tail_fused as eagle_sample calls it, the rank exchange replaced by the
        # keys of all shards and the sharded argmax pass by argmax_pass
        from types import SimpleNamespace

        from sglang.srt.speculative import eagle_utils
        from sglang.srt.speculative import sharded_topk_race as race

        bs, width = cand.shape
        state = _race_state(seed)
        verify_input = SimpleNamespace(draft_token=cand.reshape(-1), draft_token_num=width, **self._chain_tree(bs, width))
        info = SimpleNamespace(temperatures=temps.view(bs, 1), top_ks=topks, top_ps=topps)
        with patch.object(race, "_race_keys", lambda *a: keys), patch.object(race, "_state", state), \
                patch.object(eagle_utils, "sharded_target_tokens", argmax_pass):
            predict, accept_lens, accept_index = eagle_utils.race_tail_fused(
                full, None, info, verify_input, SimpleNamespace(world_size=self.TP),
                simulated_acc_len=sim_len, simulate_acc_token_mode=sim or "fixed",
            )
        return predict, accept_lens, accept_index, state["seed"]

    def test_matches_today_and_commit(self):
        from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs
        from sglang.srt.speculative import sharded_topk_race as race

        passes = []

        def argmax_pass(logits, shard, group):
            passes.append(logits.shape[0])
            return torch.argmax(logits.float(), dim=-1)

        gen = torch.Generator(device="cuda").manual_seed(1224)
        W = self.WIDTH
        for bs in (1, 2, 3, 4):
            for sim in (None, "real-draft-token", "fixed"):
                for trial in range(8):
                    rows = bs * W
                    full = (torch.randn(rows, self.VOCAB, device="cuda", generator=gen) * 3).bfloat16()
                    topks = torch.randint(1, 21, (bs,), device="cuda", generator=gen, dtype=torch.int32)
                    if trial % 2:
                        topks[0] = 1  # a greedy request in a sampled batch
                    temps = torch.ones(bs, device="cuda")
                    topps = torch.full((bs,), 0.95, device="cuda")
                    keys = _race_keys(full, self.TP, _race_state(0))
                    seed = 100 * trial + bs
                    target = race.final(rows, temps, topks, topps, _race_state(seed), keys=keys, G=self.TP, W=W)
                    target = target.view(bs, W)
                    # drafts 1..k match the previous node's target: every accept length occurs
                    cand = torch.randint(0, self.VOCAB, (bs, W), device="cuda", generator=gen)
                    for b in range(bs):
                        k = (trial + b) % W
                        cand[b, 1 : k + 1] = target[b, :k]
                        if k + 1 < W:
                            cand[b, k + 1] = (target[b, k] + 1) % self.VOCAB
                    sim_len = None if sim is None else torch.tensor(
                        [1 + (trial + bs) % W], dtype=torch.int64, device="cuda"
                    )
                    real = sim == "real-draft-token"
                    passes.clear()
                    want = self._today(full, keys, temps, topks, topps, cand, sim_len, real, seed, argmax_pass)
                    today_passes = list(passes)
                    passes.clear()
                    got = self._fused(full, keys, temps, topks, topps, cand, sim_len, sim, seed, argmax_pass)
                    predict, accept_lens, accept_index = got[:3]
                    with self.subTest(bs=bs, sim=sim, trial=trial):
                        # B2: the injected acceptance's bonus argmax pass runs as today (once per
                        # real-draft-token step, over every verify row); nothing synthetic is merged
                        self.assertEqual(passes, today_passes)
                        self.assertEqual(passes, [rows] if real else [])
                        for name, a, b in zip(("predict", "accept_lens", "accept_index", "seed"), want, got):
                            self.assertTrue(torch.equal(a.to(b.dtype), b), name)
                        seq_lens = torch.randint(100, 9000, (bs,), device="cuda", generator=gen)
                        commit_want = prepare_verify_commit_outputs(
                            want[0], want[2], want[1].to(torch.int32), seq_lens, num_draft_tokens=W, mamba_track_interval=64
                        )
                        commit_got = prepare_verify_commit_outputs(
                            predict, accept_index, accept_lens, seq_lens, num_draft_tokens=W, mamba_track_interval=64
                        )
                        flat = lambda t: [x for y in t for x in (flat(y) if isinstance(y, tuple) else [y])]
                        for a, b in zip(flat(commit_want), flat(commit_got)):
                            self.assertTrue(a is None and b is None or torch.equal(a, b))
                        greedy = (topks == 1).repeat_interleave(W)
                        argmax = torch.argmax(full.float(), dim=-1)
                        self.assertTrue(torch.equal(target.view(-1)[greedy], argmax[greedy]))

    def test_no_synthetic_only_inputs(self):
        # B2 (12-24 ruling): the race's final launch knows nothing of the injected acceptance, so it
        # cannot take over or skip the synthetic bonus argmax pass that test_matches_today_and_commit counts
        import inspect

        from sglang.srt.speculative import sharded_topk_race as race

        for fn in (race.final, race.race_accept):
            params = set(inspect.signature(fn).parameters)
            self.assertFalse(params & {"sim_len", "real_draft", "simulated_acc_len"}, fn.__name__)
        self.assertFalse({"SIM", "REAL_DRAFT", "sim_ptr", "amax_ptr"} & set(race._final_kernel.arg_names))

    def test_sampled_distribution(self):
        # mixed greedy + sampled batches move from the gathered dense sampler to the race: the
        # race's sample must follow softmax(x / T) over the top_k, cut where the mass before a
        # token exceeds top_p (chi-square p > 1e-4, as TestShardedGumbel)
        from scipy.stats import chi2

        from sglang.srt.speculative import sharded_topk_race as race

        gen = torch.Generator(device="cuda").manual_seed(7)
        vocab, rows, launches = 4096, 4096, 50
        logits = torch.randn(vocab, device="cuda", generator=gen) * 2
        logits[:20] += 4  # a heavy head so the top-k / top-p cut matters
        for topk, topp, temp in ((20, 0.95, 1.0), (8, 1.0, 0.7), (20, 0.6, 1.0)):
            full = logits.view(1, -1).expand(rows, -1).contiguous()
            state = _race_state(1)
            keys = _race_keys(full, self.TP, state)
            temps = torch.full((rows,), temp, device="cuda")
            topks = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
            topps = torch.full((rows,), topp, device="cuda")
            counts = torch.zeros(vocab, dtype=torch.float64, device="cuda")
            for _ in range(launches):
                tokens = race.final(rows, temps, topks, topps, state, keys=keys, G=self.TP, W=1)
                counts += torch.bincount(tokens, minlength=vocab).double()
            top = torch.topk(logits.double() / temp, topk)
            p = torch.softmax(top.values, dim=-1)
            keep = (torch.cumsum(p, dim=-1) - p) <= topp
            probs = torch.zeros(vocab, dtype=torch.float64, device="cuda")
            probs[top.indices[keep]] = p[keep] / p[keep].sum()
            samples = rows * launches
            with self.subTest(topk=topk, topp=topp, temp=temp):
                self.assertEqual(counts[probs == 0].sum().item(), 0)
                obs, exp = counts[probs > 0], probs[probs > 0] * samples
                stat = ((obs - exp) ** 2 / exp).sum().item()
                p_value = chi2.sf(stat, obs.numel() - 1)
                self.assertGreater(p_value, 1e-4, f"chi2 {stat:.1f} over {obs.numel()} bins")


if __name__ == "__main__":
    unittest.main()
