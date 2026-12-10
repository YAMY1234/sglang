#!/usr/bin/env python3
"""CPU fixtures: valid one-boot proof and rejection of unsafe attribution."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from proof import ATRIUM_COMMIT, COUNTERS, latest_counts, read_logs, validate


def count(loads=0, native=0, flips=0):
    result = dict.fromkeys(COUNTERS, 0)
    result.update(load_batches=loads, native_batches=native, ids_unfenced=native, native_flips=flips)
    return result


def fixture():
    result = {'atrium_commit': ATRIUM_COMMIT, 'posters': 4, 'post_split': 'count',
              'server_starts': dict(service=1, arena=1, prefill=1, decode=1), 'phases': []}
    logs = {'sources': {}, 'errors': [], 'atrium': [], 'native_probes': [
        {'excerpt': '[x PP0] ATRIUM_SGL native poster on (probe .1 s)'},
        {'excerpt': '[x PP1] ATRIUM_SGL native poster on (probe .1 s)'}], 'native_changes': []}
    for arm, enabled, start, end in (
            ('OFF1', False, count(), count(6)),
            ('ON', True, count(8, 1, 1), count(14, 7, 1)),
            ('OFF2', False, count(16, 8, 2), count(22, 8, 2))):
        phase = {'arm': arm, 'enabled': enabled, 'requests': [{'D': {'output_ids': [1]*8}} for _ in range(6)],
                 'processes_before': {'prefill': {'pid': 101, 'start_ticks': 100}},
                 'processes_after': {'prefill': {'pid': 101, 'start_ticks': 100}},
                 'baseline': {'counts': {}}, 'final': {'counts': {}, 'proof': {}, 'ack': {}}}
        for stage in ('0', '1'):
            phase['baseline']['counts'][stage] = {'counts': dict(start)}
            phase['final']['counts'][stage] = {'counts': dict(end)}
            phase['final']['ack'][stage] = {'record': {'m1': enabled, 'h8': False, 'indexer': '', 'pid': 110+int(stage)}}
            phase['final']['proof'][stage] = {'record': {'state': 'B' if enabled else 'A', 'safe': enabled,
                'armed': [enabled]*2, 'latched': False, 'm1': enabled, 'finish_at_result': enabled,
                'cow_no_wait': enabled, 'native_requested': enabled, 'poster_ready': True,
                'transition': False, 'failure': None, 'pid': 110+int(stage)}}
            logs['atrium'].append({'stage': int(stage), 'counts': dict(end)})
        result['phases'].append(phase)
    return result, logs


class ProofTests(unittest.TestCase):
    def test_valid_default_python_off_and_both_direction_flips(self):
        result, logs = fixture()
        proof = validate(result, logs)
        self.assertTrue(proof['passed'], proof['issues'])
        self.assertEqual(proof['phases'][0]['deltas']['0']['python_batches'], 0)
        self.assertEqual(proof['phases'][0]['deltas']['0']['default_python_batches_derived'], 6)
        self.assertEqual(proof['phases'][1]['deltas']['0']['native_flips'], 0)

    def test_native_leak_in_off_rejected(self):
        result, logs = fixture()
        result['phases'][2]['final']['counts']['0']['counts']['native_batches'] += 1
        self.assertFalse(validate(result, logs)['passed'])

    def test_restart_rejected(self):
        result, logs = fixture()
        result['phases'][2]['final']['proof']['0']['record']['pid'] += 100
        self.assertFalse(validate(result, logs)['passed'])

    def test_half_switch_rejected(self):
        result, logs = fixture()
        result['phases'][1]['final']['proof']['0']['record']['cow_no_wait'] = False
        self.assertFalse(validate(result, logs)['passed'])

    def test_unsettled_native_transition_rejected(self):
        result, logs = fixture()
        result['phases'][1]['final']['proof']['0']['record']['transition'] = True
        self.assertFalse(validate(result, logs)['passed'])

    def test_missing_ack_rejected(self):
        result, logs = fixture()
        del result['phases'][1]['final']['ack']['1']
        self.assertFalse(validate(result, logs)['passed'])

    def test_native_refused_rejected(self):
        result, logs = fixture()
        result['phases'][1]['final']['counts']['1']['counts']['native_refused'] = 1
        self.assertFalse(validate(result, logs)['passed'])

    def test_on_default_python_rejected(self):
        result, logs = fixture()
        result['phases'][1]['final']['counts']['1']['counts']['load_batches'] += 1
        self.assertFalse(validate(result, logs)['passed'])

    def test_off_flip_missing_rejected(self):
        result, logs = fixture()
        result['phases'][2]['final']['counts']['0']['counts']['native_flips'] = 1
        self.assertFalse(validate(result, logs)['passed'])

    def test_parse_complete_logs_and_choose_latest_counters(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
            root = Path(name)
            row = {'stage': 0, 'arm': 'ON', 'stats': count(4, 2, 1)}
            lines = ['[x PP0] ATRIUM_SGL P stage 0 stats '+str(count(5, 3, 1)),
                     '[x PP0] [k31-m1] '+json.dumps(row),
                     '[x PP0] [k31-r1210] '+json.dumps({'stage': 0, 'arm': 'ON', 'event': 'ACK', 'm1': True}),
                     '[x PP0] ATRIUM_SGL native poster on (probe .1 s)',
                     '[x PP0] ATRIUM_SGL P: native poster on from the next load batch (/a)',
                     '[x PP0] [k31-r1210] '+json.dumps({'event': 'REJECTED'})]
            (root/'prefill.err').write_text('\n'.join(lines)+'\n')
            logs = read_logs(root)
            self.assertEqual(latest_counts(logs)['0']['counts']['load_batches'], 5)
            self.assertEqual(len(logs['native_probes']), 1)
            self.assertEqual(len(logs['native_changes']), 1)
            self.assertEqual(len(logs['errors']), 1)
            self.assertEqual(logs['atrium'][0]['line'], 1)


if __name__ == '__main__':
    unittest.main()
