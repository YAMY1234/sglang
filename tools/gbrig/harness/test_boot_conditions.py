"""Focused synthetic tests of the production JIT receipt format and ABA gate."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reader, aba = load('read_metrics'), load('aba')


class BootConditionsTests(unittest.TestCase):
    def receipts(self, role_state='warm', role_key='12345678', extra=''):
        # Synthetic text uses the exact production host_setup receipt grammar.
        line = (f'jit cache on node-a: kernels /raid/jit/code/0123456789abcdef-sm103 '
                f'(warm, 100 files, 10 MB), tactics /raid/jit/tune/fedcba9876543210-sm103 '
                f'(warm, 2 files, 1 MB, decode-{role_key} {role_state}, '
                f'prefill-87654321 cold), ext4, at /tmp/jit and /tmp/tune\n{extra}')
        with tempfile.TemporaryDirectory(prefix='gbrig-cache-') as directory:
            root = Path(directory)
            (root / 'host_setup_node-a.out').write_text(line)
            return reader.boot_cache_receipts(root)

    def test_warm_active_role_accepts_unused_cold_role(self):
        result = aba.validate_boot_cache(self.receipts(), {'node-a': 'decode'})
        self.assertEqual(result['node-a']['role_key'], 'decode-12345678')
        self.assertEqual(result['node-a']['state'], 'warm')

    def test_cold_active_key_rejected_despite_warm_parent(self):
        with self.assertRaisesRegex(ValueError, 'node-a/decode/decode-12345678.*role=cold'):
            aba.validate_boot_cache(self.receipts('cold'), {'node-a': 'decode'})

    def test_new_role_key_needs_its_own_warm_receipt(self):
        first = aba.validate_boot_cache(self.receipts(), {'node-a': 'decode'})
        current = aba.validate_boot_cache(self.receipts(role_key='abcdef12'), {'node-a': 'decode'}, first)
        self.assertEqual(current['node-a']['role_key'], 'decode-abcdef12')
        with self.assertRaises(ValueError):
            aba.validate_boot_cache(self.receipts('cold', 'abcdef12'), {'node-a': 'decode'}, first)

    def test_different_build_key_rejected(self):
        receipts = self.receipts()
        first = aba.validate_boot_cache(receipts, {'node-a': 'decode'})
        changed = copy.deepcopy(receipts)
        changed['node-a']['value']['kernel_path'] = '/raid/jit/code/aaaaaaaaaaaaaaaa-sm103'
        with self.assertRaisesRegex(ValueError, 'build mismatch'):
            aba.validate_boot_cache(changed, {'node-a': 'decode'}, first)

    def test_private_copy_and_missing_node_rejected(self):
        private = self.receipts(extra='jit cache on node-a: 1 GPU process(es) here already: '
                                     'this job tunes into a private copy of its tactics\n')
        with self.assertRaises(ValueError):
            aba.validate_boot_cache(private, {'node-a': 'decode'})
        with self.assertRaises(ValueError):
            aba.validate_boot_cache({}, {'node-a': 'decode'})


if __name__ == '__main__':
    unittest.main()
