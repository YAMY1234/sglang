"""Focused checks for cancellation receipts missing from exported records."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location('read_metrics', Path(__file__).with_name('read_metrics.py'))
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class CancellationAccountingTests(unittest.TestCase):
    def read(self, lines, accounting=None):
        with tempfile.TemporaryDirectory(prefix='gbrig-reader-') as directory:
            root = Path(directory)
            (root / 'benchmark.out').write_text('\n'.join(lines))
            (root / 'agentx_c480.json').write_text(json.dumps({
                'request_accounting': accounting or {
                    'records_total': 1010, 'records_warmup_dropped': 990,
                    'records_profiled': 20, 'records_error_dropped': 0},
            }))
            return reader.read_arm('native', root, None, reader.parse_offset('-0800'))

    @staticmethod
    def phase(kind, cancelled=0, errors=0, extra=''):
        return (f'00:00:00 NOTICE Phase {kind} ({kind}) complete | '
                f'completed=1,010, cancelled={cancelled:,}, errors={errors:,} | elapsed=630.00s {extra}')

    def test_progress_is_not_final_zero_cancellation_evidence(self):
        result = self.read(['Phase warmup progress | returned=990/990 | sent=990 | errors=0'])
        self.assertIsNone(result['cancelled_requests']['value'])
        self.assertIsNone(result['zero_failed_requests_proven'])

    def test_clean_final_receipts_establish_zero(self):
        result = self.read([self.phase('warmup'), self.phase('profiling')])
        self.assertEqual(result['cancelled_requests']['value'], 0)
        self.assertTrue(result['zero_failed_requests_proven'])
        self.assertTrue(result['zero_failed_measured_requests_proven'])
        self.assertTrue(result['zero_failed_warmup_requests_proven'])

    def test_tail_cancellation_without_error_records_remains_separate(self):
        result = self.read([self.phase('warmup'), self.phase('profiling', cancelled=12,
                            extra='| grace_period_timeout=True')])
        self.assertEqual(result['failed_measured_requests']['value'], 0)
        self.assertEqual(result['cancelled_measured_requests']['value'], 12)
        self.assertFalse(result['zero_failed_requests_proven'])
        self.assertFalse(result['zero_failed_measured_requests_proven'])
        self.assertTrue(result['zero_failed_warmup_requests_proven'])

    def test_warmup_cancellation_does_not_change_profile_errors(self):
        result = self.read([self.phase('warmup', cancelled=1), self.phase('profiling')])
        self.assertEqual(result['cancelled_warmup_requests']['value'], 1)
        self.assertFalse(result['zero_failed_warmup_requests_proven'])
        self.assertTrue(result['zero_failed_measured_requests_proven'])

    def test_ambiguous_receipts_never_prove_zero(self):
        result = self.read([self.phase('warmup'), self.phase('profiling'),
                            self.phase('profiling', cancelled=1)])
        self.assertIsNone(result['cancelled_measured_requests']['value'])
        self.assertIsNone(result['zero_failed_requests_proven'])

    def test_cancelled_phase_and_exported_errors_do_not_prove_zero(self):
        result = self.read([self.phase('warmup'), self.phase('profiling', extra='| was_cancelled=True')])
        self.assertFalse(result['zero_failed_measured_requests_proven'])
        result = self.read([self.phase('warmup', errors=1), self.phase('profiling', errors=2)], {
            'records_total': 1012, 'records_warmup_dropped': 990,
            'records_profiled': 20, 'records_error_dropped': 3})
        self.assertEqual(result['failed_measured_requests']['value'], 2)
        self.assertEqual(result['failed_warmup_requests']['value'], 1)
        self.assertFalse(result['zero_failed_requests_proven'])


class ProfilingClockTests(unittest.TestCase):
    def test_final_native_clock_without_power_timezone_receipt(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/native-final-clock.json').read_text())
        with tempfile.TemporaryDirectory(prefix='gbrig-reader-clock-') as directory:
            root = Path(directory)
            (root / 'benchmark.out').write_text('\n'.join(fixture['benchmark_lines']))
            (root / 'agentx_c480.json').write_text(json.dumps(fixture['aggregate']))
            export = root / 'profile_export_aiperf.json'
            export.write_text(json.dumps(fixture['profile_export']))
            result = reader.read_arm('native', root, None, None)
            self.assertEqual(result['window']['log_utc_offset'], 'UTC-08:00')
            self.assertAlmostEqual(result['window']['start_epoch'], 1796972325.4905373, places=5)
            self.assertAlmostEqual(result['window']['end_epoch'], 1796972965.4919322, places=5)
            self.assertIn('benchmark.out:', result['window']['log_timezone_source'])
            self.assertIn('start_time/end_time', result['window']['log_timezone_source'])
            self.assertEqual(result['cancelled_measured_requests']['value'], 589)
            self.assertFalse(result['zero_failed_measured_requests_proven'])
            # A matching start alone cannot establish either the zone or window.
            changed = dict(fixture['profile_export'], end_time='2026-12-10T23:09:26.491932')
            export.write_text(json.dumps(changed))
            result = reader.read_arm('native', root, None, None)
            self.assertIsNone(result['window']['log_utc_offset'])
            self.assertIsNone(result['window']['start_epoch'])


if __name__ == '__main__':
    unittest.main()
