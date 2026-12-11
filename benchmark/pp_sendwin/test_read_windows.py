#!/usr/bin/env python3
"""Boundary/cohort/partial-data regressions using small synthetic source files."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('read_windows',Path(__file__).with_name('read_windows.py'))
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


class ReadWindowsTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.manifest={'status':'B','windows':[
            {'name':'A1','arm':'A1','start':1000,'end':1600},
            {'name':'B','arm':'B','start':1690,'end':2290},
            {'name':'A2','arm':'A2','start':2380,'end':2980}],
            'conditions':{'gpu':'synthetic','cluster':'CPU'},'marker_uncertainty_seconds':1}
        self.save_manifest()
        self.header=['wall_s','arm',*reader.PP_FIELDS]
        self.csvs={0:[],1:[]}
        # Each arm has exactly three rows, at the beginning of each 200s block.
        for arm,start,tokens in [('A1',1000,100),('B',1690,120),('A2',2380,104)]:
            for i in range(3):
                self.add_forward(0,start+200*i,arm,tokens)
                self.add_forward(1,start+200*i,'boot',tokens)
        self.write_csvs()
        self.client=[]

    def tearDown(self): self.temp.cleanup()

    def save_manifest(self):
        (self.root/'pp-sendwin-windows.json').write_text(json.dumps(self.manifest))

    def add_forward(self,stage,wall,arm,tokens=100,**extra):
        row=dict.fromkeys(reader.PP_FIELDS,0)
        row.update(wall_s=wall,arm=arm,new_tokens=tokens,fwd_ms=80,gap_cpu_ms=10,gap_dep_ms=10,
            formation_new_tokens=tokens,queue_len=10,launch_queue_len=3,batch_requests=7,
            microbatch_cap=7,cap_hit=1,send_commit_ms=6,gate_ready_ms=1,gate_slot_ms=4,
            gate_queue_ms=.5,gate_enqueue_ms=.2,gate_wake_ms=.3,gate_wait_ms=6,gate_wait_n=1)
        row.update(extra);self.csvs[stage].append(row)

    def write_csvs(self):
        for stage,rows in self.csvs.items():
            with (self.root/f'fwd-pp{stage}-123.csv').open('w') as stream:
                writer=csv.DictWriter(stream,self.header);writer.writeheader();writer.writerows(rows)

    def request(self,start,end,out=10,tt=100,**kwargs):
        md={'benchmark_phase':'profiling','was_cancelled':False}
        if start is not None:md['request_start_ns']=int(start*1e9)
        if end is not None:md['request_end_ns']=int(end*1e9)
        md.update(kwargs.pop('metadata',{}))
        metrics={}
        if out is not None:metrics['output_sequence_length']={'value':out,'unit':'tokens'}
        if tt is not None:metrics['time_to_first_token']={'value':tt,'unit':'ms'}
        self.client.append(dict(metadata=md,metrics=metrics,**kwargs))

    def write_client(self):
        (self.root/'profile_export.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.client))

    def read(self,**kwargs):return reader.read(self.root,as_of=kwargs.pop('as_of',3100),**kwargs)

    def test_arm_metrics_and_return_spread(self):
        result=self.read();a,b,a2=result['windows']
        p=a['prefill']['0']
        self.assertEqual(p['forwards'],3)
        self.assertEqual(p['new_tokens_s'],.5)
        self.assertEqual(p['forward_duty'],.8)
        self.assertEqual(p['wall_busy_fraction'],240/600000)
        self.assertEqual(p['cap_hit_forwards'],3)
        self.assertEqual(p['formation_queue_mean'],10)
        self.assertEqual(p['launch_queue_mean'],3)
        self.assertEqual(p['gate_ms_per_forward']['gate_slot_ms'],4)
        self.assertEqual(a['three_200s_blocks']['prefill.0.new_tokens_s'],dict(n=3,median=.5,min=.5,max=.5))
        self.assertTrue(result['baseline_gate']['reproduced'])
        comparison=result['comparison']
        self.assertAlmostEqual(comparison['AA_spread_pct'],100*(.52-.5)/.51)
        self.assertAlmostEqual(comparison['B_gain_vs_A_mean_pct'],100*(.6/.51-1))
        self.assertEqual(comparison['classification'],'above_AA_spread')
        self.assertIsNone(a['client'])
        self.assertIsNone(a['native_decode_tokens_s'])
        self.assertEqual(result['sources']['prefill'][0]['lines'],10)

    def test_half_open_boundaries_and_arm_check(self):
        self.add_forward(0,999.999,'A1',10000)
        self.add_forward(0,1599.999,'A1',100)
        self.add_forward(0,1600,'A1',10000)
        self.add_forward(0,1100,'boot',10000)
        self.write_csvs()
        result=self.read();a=result['windows'][0]
        self.assertEqual(a['prefill']['0']['forwards'],4)
        self.assertEqual(a['prefill']['0']['new_tokens'],400)
        self.assertEqual(a['prefill']['0']['rejected_arm_rows'],1)
        self.assertEqual([b['prefill']['0']['forwards'] for b in a['blocks']],[1,1,2])
        self.assertEqual(a['prefill']['1']['forwards'],3) # boot accepted on PP1

    def test_start_ttft_end_outputs_errors_and_missing(self):
        self.request(999,1001,out=5,tt=900) # completion only
        self.request(1000,1002,out=10,tt=100)
        self.request(1599,1700,out=20,tt=300) # start A, end B; do not credit future end to A
        self.request(1600,1602,out=100,tt=1000) # neither A cohort, upper bound excluded
        self.request(1100,1101,out=99,tt=999,error={'message':'failed'})
        self.request(1200,1201,out=99,tt=999,metadata={'was_cancelled':True})
        self.request(1300,1301,out=None,tt=None)
        self.request(1400,1401,out=99,tt=999,metadata={'benchmark_phase':'warmup'})
        self.write_client()
        result=self.read();client=result['windows'][0]['client']
        start,end=client['start_cohort'],client['completion_cohort']
        self.assertEqual(start['records'],5)
        self.assertEqual(start['errors'],1);self.assertEqual(start['cancelled'],1)
        self.assertEqual(start['ttft_n'],2);self.assertEqual(start['ttft_missing'],1)
        self.assertEqual(start['ttft_p50_ms'],200)
        self.assertEqual(start['ttft_p90_ms'],280)
        self.assertEqual(end['known_output_tokens'],15)
        self.assertEqual(end['output_missing'],1)
        self.assertIsNone(end['output_tokens']);self.assertIsNone(end['client_completed_output_tokens_s'])
        self.assertEqual(result['windows'][1]['client']['completion_cohort']['output_tokens'],20)

    def test_partial_and_future_never_counted(self):
        self.request(1000,3000,out=900,tt=900) # future record must not enter current start cohort
        self.write_client()
        result=self.read(as_of=1300)
        a,b,a2=result['windows']
        self.assertEqual(a['status'],'partial');self.assertEqual(a['duration_s'],300)
        self.assertEqual(a['prefill']['0']['forwards'],2)
        self.assertEqual(a['client']['start_cohort']['records'],0)
        self.assertEqual(a['block_summary_status'],'partial_or_unavailable')
        self.assertIsNone(result['baseline_gate']['reproduced'])
        self.assertEqual(b['status'],'not_started');self.assertIsNone(b['prefill']);self.assertIsNone(b['client'])
        self.assertIsNone(result['comparison']['B']);self.assertIsNone(result['comparison']['AA_spread_pct'])
        self.assertEqual(result['sources']['client'][0]['counts']['future_records'],1)
        exact=self.read(as_of=1400)['windows'][0]
        self.assertEqual(exact['prefill']['0']['forwards'],2) # 1400 row excluded at as_of

    def test_incomplete_manifest_missing_fields_and_baseline_only(self):
        self.manifest['windows'].append({'name':'broken','start':5})
        self.save_manifest()
        self.csvs[0][0]['send_commit_ms']=''
        self.csvs[1][0]['gap_dep_ms']=-1
        self.write_csvs()
        result=self.read(baseline_only=True)
        self.assertEqual(len(result['windows']),1)
        self.assertIsNone(result['baseline_gate']['reproduced'])
        self.assertIsNone(result['windows'][0]['prefill']['1']['forward_duty'])
        self.assertEqual(len(self.read()['rejected_manifest_windows']),1)
        self.manifest['windows']=[];self.save_manifest()
        self.assertEqual(self.read()['windows'],[])
        (self.root/'pp-sendwin-windows.json').unlink()
        self.assertEqual(self.read()['status'],'manifest_unavailable')

    def test_decode_rate_requires_explicit_clock_and_no_future_samples(self):
        lines=[]
        for epoch,value in [(900,10),(1100,20),(1300,30),(1700,40)]:
            stamp=reader.dt.datetime.fromtimestamp(epoch,reader.dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            lines.append(f'[{stamp} DP0 TP0 EP0] Decode batch, gen throughput (token/s): {value}, #queue-req: 0\n')
        (self.root/'node_decode_w0.out').write_text(''.join(lines))
        self.assertIsNone(self.read()['windows'][0]['native_decode_logged_rate'])
        native=self.read(as_of=1300,decode_timezone_offset=0)['windows'][0]['native_decode_logged_rate']
        self.assertAlmostEqual(native['observed_streams_sum_tokens_s'],(100*20+200*30)/300)
        self.assertIsNone(native['sum_logged_tokens_s']) # missing DP1 is not silently zero
        self.assertEqual(native['dp_streams']['0']['covered_seconds'],300)
        self.assertEqual(native['dp_streams']['0']['coverage_fraction'],1)

    def test_phase_cancellations_omitted_from_export_stay_outside_arm_cohorts(self):
        # Actual retained gbrig native-smoke phase-complete line: JSONL contains
        # 654 profiling successes but none of these 589 cancelled credits.
        raw='23:09:25.492 NOTICE   Phase profiling (profiling) complete | completed=654, cancelled=589, errors=0 | sessions: completed=4, cancelled=4 | elapsed=640.00s | grace_period_timeout=True (runner.py:1162)'
        (self.root/'benchmark.out').write_text(raw+'\n')
        self.request(1000,1002)
        self.write_client()
        result=self.read()
        official=result['official_client_phase_totals']['phases'][0]
        self.assertEqual(official['successful'],654)
        self.assertEqual(official['failed'],0)
        self.assertEqual(official['cancelled'],589)
        self.assertEqual(official['elapsed_s'],640)
        self.assertEqual(official['source']['raw'],raw)
        self.assertEqual(official['source']['line'],1)
        coverage=result['client_export_coverage']['by_phase']['profiling']
        self.assertEqual(coverage['cancelled_not_represented'],589)
        self.assertEqual(coverage['all_outcome_export_fraction'],1/1243)
        self.assertEqual(result['windows'][0]['client']['start_cohort']['cancelled'],0)
        self.assertEqual(result['windows'][0]['client']['completion_cohort']['errors'],0)
        # Credit completed includes errors; parse comma counts, not session counts.
        (self.root/'benchmark.out').write_text('Phase warmup (warmup) complete | completed=1,010, cancelled=2, errors=10 | sessions: completed=3, cancelled=1 | elapsed=100.20s\n')
        official=self.read()['official_client_phase_totals']['phases'][0]
        self.assertEqual(official['successful'],1000)
        self.assertEqual(official['failed'],10)
        self.assertEqual(official['cancelled'],2)


if __name__=='__main__':unittest.main()
