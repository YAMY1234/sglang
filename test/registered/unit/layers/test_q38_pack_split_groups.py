"""CPU tests of the Qwen3.8 DEP packed-gather peer split (host arithmetic only, no CUDA, CuTe or torch)."""
import ast
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[4] / "python/sglang/srt/layers/q38_dp/pack_gather.py"
NAMES = ("split_groups", "group_counts", "peers_of", "recv_peers_of")
SMS = 152


def load(ctas_per_sm=2, split_any=False):
    """The module's host functions, exec'd from source with its env reads replaced by the given values."""
    tree = ast.parse(SOURCE.read_text())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    ns = {"_CTAS_PER_SM": ctas_per_sm, "SPLIT_ANY": split_any}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns


def split_groups_6e83fac(rows, world, split, sm_count):
    """`split_groups` as of 6e83fac9c5a (powers of two, 2 CTAs an SM)."""
    g = 1
    while g * 2 <= min(split, world - 1) and rows * g * 2 <= 2 * sm_count:
        g *= 2
    return g


class TestPackSplitGroups(unittest.TestCase):
    def test_default_matches_6e83fac(self):
        m = load()
        for world in (4, 8, 16):
            for split in (1, 2, 4):
                for rows in range(1, 257):
                    g = m["split_groups"](rows, world, split, SMS)
                    self.assertEqual(g, split_groups_6e83fac(rows, world, split, SMS), (rows, world, split))
                    self.assertIn(g, m["group_counts"](world, split))
                self.assertEqual(m["group_counts"](world, split), tuple(g for g in (1, 2, 4) if g <= min(split, world - 1)))

    def test_served_80_rows(self):
        self.assertEqual(load()["split_groups"](80, 8, 4, SMS), 2)
        self.assertEqual(load()["split_groups"](76, 8, 4, SMS), 4)
        self.assertEqual(load(split_any=True)["split_groups"](80, 8, 4, SMS), 3)
        self.assertEqual(load(ctas_per_sm=3)["split_groups"](80, 8, 4, SMS), 4)
        self.assertEqual(load(split_any=True)["group_counts"](8, 4), (1, 2, 3, 4))
        # explicit arguments override the module values
        self.assertEqual(load()["split_groups"](80, 8, 4, SMS, ctas_per_sm=3), 4)
        self.assertEqual(load()["split_groups"](80, 8, 4, SMS, any_g=True), 3)

    def test_grid_fits_residency(self):
        for cps in (1, 2, 3, 4):
            for any_g in (False, True):
                m = load(cps, any_g)
                for world in (4, 8, 16):
                    for split in (1, 2, 3, 4, 8):
                        for rows in range(1, 513):
                            g = m["split_groups"](rows, world, split, SMS)
                            self.assertTrue(1 <= g <= max(1, min(split, world - 1)))
                            self.assertIn(g, m["group_counts"](world, split))
                            if g > 1:
                                self.assertLessEqual(rows * g, cps * SMS, (cps, any_g, world, split, rows))

    def test_send_recv_sets_match(self):
        m = load()
        for world in (4, 8, 16):
            for groups in range(1, min(4, world - 1) + 1):
                sends = [m["peers_of"](g, groups, world) for g in range(groups)]
                recvs = [m["recv_peers_of"](g, groups, world) for g in range(groups)]
                for sets in (sends, recvs):
                    flat = sorted(k for s in sets for k in s)
                    self.assertEqual(flat, list(range(1, world)), (world, groups))
                for g in range(groups):
                    for k in range(1, world):
                        # this rank's CTA g waits on the peer at ordinal k iff that peer's CTA g sends here (ordinal world - k)
                        self.assertEqual(k in recvs[g], (world - k) in sends[g], (world, groups, g, k))


if __name__ == "__main__":
    unittest.main()
