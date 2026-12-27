"""MSPARK_D_EMBED_HOST: a decode server's embed_tokens moves into one host table
per node that every rank there maps."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.models import muse_spark
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

VOCAB, HIDDEN = 64, 16


def _fake_cuda_runtime():
    runtime = ModuleType("cuda.bindings.runtime")
    runtime.cudaError_t = SimpleNamespace(cudaSuccess=0)
    runtime.cudaHostRegisterDefault = 0
    runtime.registered = []
    runtime.cudaHostRegister = lambda ptr, n, flags: (
        runtime.registered.append(ptr),
        0,
    )[1:]
    runtime.cudaHostGetDevicePointer = lambda ptr, flags: (0, ptr)
    bindings = ModuleType("cuda.bindings")
    bindings.runtime = runtime
    cuda = ModuleType("cuda")
    cuda.bindings = bindings
    return {"cuda": cuda, "cuda.bindings": bindings, "cuda.bindings.runtime": runtime}


def _embedding(weight):
    embed = nn.Module()
    embed.tp_size = 1
    embed.weight = nn.Parameter(weight.clone(), requires_grad=False)
    embed.weight.weight_loader = "loader"
    return embed


class TestMuseSparkEmbedHost(CustomTestCase):
    def setUp(self):
        modules = _fake_cuda_runtime()
        self.runtime = modules["cuda.bindings.runtime"]
        for patch in (
            mock.patch.dict(sys.modules, modules),
            # CPU stand-in for the CUDA view of the registered pointer.
            mock.patch.object(
                muse_spark.torch,
                "as_tensor",
                lambda table, device: torch.frombuffer(table.mm, dtype=torch.uint8),
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _move(self, embed, rank, hosts, gathered):
        def all_gather_object(obj):
            if isinstance(obj, str):
                return hosts
            gathered[rank] = obj
            return list(gathered)

        group = SimpleNamespace(
            rank_in_group=rank,
            all_gather_object=all_gather_object,
            barrier=lambda: None,
        )
        parallel = SimpleNamespace(world_group=group)
        with mock.patch.object(muse_spark, "get_parallel", return_value=parallel):
            muse_spark._move_embedding_to_host(embed)

    def test_node_ranks_share_one_table(self):
        """The first rank on a node writes the table; the node's other ranks map the
        same memory, and every lookup returns the original rows."""
        weight = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
        owner, other = _embedding(weight), _embedding(weight)
        owner_param = owner.weight
        gathered = [None, None]
        self._move(owner, 0, ["node0", "node0"], gathered)
        self._move(other, 1, ["node0", "node0"], gathered)

        self.assertIsNone(gathered[1][1])
        self.assertIs(owner.weight, owner_param)
        self.assertEqual(owner.weight.weight_loader, "loader")
        self.assertEqual(len(self.runtime.registered), 2)
        ids = torch.randint(VOCAB, (24,))
        for embed in (owner, other):
            self.assertEqual(embed.weight.shape, weight.shape)
            self.assertEqual(embed.weight.dtype, weight.dtype)
            self.assertTrue(torch.equal(F.embedding(ids, embed.weight), weight[ids]))
        # One mapping: a write through one rank is what the other reads.
        owner.weight[3].fill_(7)
        self.assertTrue(torch.equal(other.weight[3], owner.weight[3]))

    def test_each_node_has_its_own_owner(self):
        """Ranks on different hosts never open each other's table."""
        weight = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
        embeds = [_embedding(weight) for _ in range(2)]
        gathered = [None, None]
        for rank, embed in enumerate(embeds):
            self._move(embed, rank, ["node0", "node1"], gathered)
        self.assertNotEqual(gathered[0][1], None)
        self.assertNotEqual(gathered[1][1], None)
        embeds[0].weight[0].fill_(1)
        self.assertTrue(torch.equal(embeds[1].weight[0], weight[0]))

    def test_sharded_table_is_refused(self):
        embed = _embedding(torch.zeros(VOCAB, HIDDEN))
        embed.tp_size = 2
        with self.assertRaises(ValueError):
            self._move(embed, 0, ["node0"], [None])


if __name__ == "__main__":
    unittest.main()
