"""Targeted CPU checks: fixed crossover, callback arms, route attribution."""
import copy
import contextlib
import io
import csv
import datetime as dt
import os
import shlex
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lander'))
sys.path.insert(0,str(ROOT/'reader'))
import config
import m1_window_read as reader
sys.path.insert(0,str(ROOT/'package'))
import run_windows
import prepare_launch

class PackageTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'m1-config.json').read_text())
        self.groups={'group1':['/n9/ctl/rhea0101.json','/n9/ctl/rhea0102.json'],
                     'group2':['/n9/ctl/rhea0103.json','/n9/ctl/rhea0104.json']}
        self.window={'name':'A1','arm':'A1','start':100.,'end':200.}

    def records(self):
        result=[]
        for group,aliases in self.groups.items():
            enabled=group=='group1'
            for stage in range(8):
                for i,t in enumerate([110.,190.]):
                    result.append(dict(ctl=aliases[stage//4],pid=1000+(group=='group2')*8+stage,stage=stage,
                        epoch=t,arm='A1',m1=enabled,state='B' if enabled else 'A',safe=enabled,
                        armed=[enabled,enabled],latched=[],finish_at_result=enabled,cow_no_wait=enabled,
                        native_requested=enabled,poster_ready=True,native_file=f'/n9/ctl/native-{group}-{stage}.txt',
                        stats={'load_batches':10+10*i,'native_batches':10+10*i if enabled else 0,
                               'ids_unfenced':10+10*i if enabled else 0,'native_flips':int(enabled)},
                        source='synthetic-prefill.out',load_stats={},counter_stats={}))
        return result

    def proof(self,rows):
        return reader.proof(rows,self.window,self.groups,self.config['arms'][0])

    def test_fixed_oneboot_contract(self):
        config.validate(self.config)
        broken=copy.deepcopy(self.config)
        broken['arms'][2]['groups']['1']['SGLANG_K31_M1']='off'
        with self.assertRaises(ValueError):config.validate(broken)
        broken=copy.deepcopy(self.config)
        broken['m1']['env']['SGLANG_M1_LINKER_FINISH_AT_RESULT']='1'
        with self.assertRaises(ValueError):config.validate(broken)
        broken=copy.deepcopy(self.config)
        broken['fixed'].pop('SGLANG_K31_IDX_R1210')
        with self.assertRaises(ValueError):config.validate(broken)

    def test_complete_native_and_default_python(self):
        routes,issues,lo,hi=self.proof(self.records())
        self.assertEqual(issues,[])
        self.assertEqual((len(routes),lo,hi),(16,110.,190.))
        self.assertTrue(all(r['delta']['default_python_batches']==(0 if r['m1'] else 10) for r in routes))

    def test_missing_worker_not_zero_filled(self):
        rows=[r for r in self.records() if not (r['stage']==7 and '0104' in r['ctl'])]
        routes,issues,_,_=self.proof(rows)
        self.assertEqual(len(routes),15)
        self.assertTrue(any('fewer than two' in i for i in issues))

    def test_restart_rejected(self):
        rows=self.records();rows[1]['pid']+=100
        self.assertTrue(any('restart' in i for i in self.proof(rows)[1]))

    def test_partial_native_route_rejected(self):
        rows=self.records();rows[1]['stats']['native_batches']-=1
        self.assertTrue(any('not exclusive' in i for i in self.proof(rows)[1]))

    def test_native_in_off_rejected(self):
        rows=self.records();rows[17]['stats']['native_batches']=1
        self.assertTrue(any('OFF route not exclusive' in i for i in self.proof(rows)[1]))

    def test_half_switch_rejected(self):
        rows=self.records();rows[1]['cow_no_wait']=False
        self.assertTrue(any('stable M1 samples' in i for i in self.proof(rows)[1]))

    def test_flip_in_stable_interval_rejected(self):
        rows=self.records();rows[1]['stats']['native_flips']+=2
        self.assertTrue(any('unexpected native flips' in i for i in self.proof(rows)[1]))

    def test_load_error_rejected(self):
        rows=self.records();rows[1]['load_stats']['load_thread_errors']=1
        self.assertTrue(any('failure/fatal' in i for i in self.proof(rows)[1]))

    def test_pending_end_boundary_is_clipped(self):
        rows=self.records();pending=dict(rows[1],epoch=199.,native_requested=False,transition=True)
        routes,issues,lo,hi=self.proof(rows+[pending])
        self.assertFalse(issues)
        self.assertEqual((lo,hi),(110.,190.))
        self.assertEqual(routes[0]['boundary_samples_excluded'],1)

    def test_off_transition_flip_is_valid(self):
        rows=self.records()
        for r in rows:
            if r['m1'] is False:r['stats']['native_flips']=2
        prior=dict(rows[16],epoch=90.,arm='prior',m1=True,state='B',safe=True,armed=[True,True],finish_at_result=True,cow_no_wait=True,native_requested=True,stats={'native_flips':1})
        routes,issues,_,_=self.proof([prior]+rows)
        self.assertFalse(issues)
        route=next(r for r in routes if r['group']=='group2' and r['stage']==0)
        self.assertEqual(route['transition_native_flips'],1)
        self.assertEqual(route['delta']['native_flips'],0)

class IntegrationTests(unittest.TestCase):
    setUp=PackageTests.setUp
    records=PackageTests.records

    def test_materialized_boot_controls_and_arena_gpus(self):
        grant={'id':'face1bff','job':999995,'node':'rhea[0101-0109]',
               'hosts_expanded':[f'rhea{i:04d}' for i in range(101,110)]}
        with tempfile.TemporaryDirectory(prefix='m1-package-check-') as directory:
            root=Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_launch.prepare(self.config,grant,root,True)
            recipe=prepare_launch.yaml_load(root/'recipe.yaml')
            self.assertEqual(recipe['roles']['prefill']['env']['SGLANG_DSA_PREFILL_H8'],'0')
            self.assertEqual(recipe['roles']['prefill']['env']['SGLANG_K31_IDX_R1210'],'')
            arenas=[service for service in recipe['services'] if service['name'].startswith('atrium-arena-')]
            self.assertEqual(len(arenas),4)
            for service in arenas:self.assertEqual(service['command'][-1].count('--keep-gpus'),1)

    def test_real_callback_subprocess(self):
        with tempfile.TemporaryDirectory(prefix='m1-1boot-callback-') as directory:
            root=Path(directory);(root/'ctl').mkdir();logs=root/'logs';logs.mkdir()
            arms=copy.deepcopy(self.config['arms'][:3])
            for arm in arms:arm['seconds']=.2
            old_env=dict(os.environ)
            os.environ.update(SLURM_JOB_ID='m1test',SRTCTL_ITERATION_PREFIX=str(os.getpid()))
            script_dir=Path('/tmp')/('aria-agentx-m1test-'+str(os.getpid()))
            script_dir.mkdir()
            code="import time,os;time.sleep(.1);print('Phase profiling (profiling) started',flush=True);time.sleep(float(os.environ['DURATION'])+.3)"
            (script_dir/'srt_agentic.sh').write_text('#!/bin/bash\nexec '+shlex.quote(sys.executable)+' -I -B -c '+shlex.quote(code)+'\n')
            manifest={'windows':[],'client_exports':[]}
            try:
                run_windows.run_client(root,logs,arms,manifest,lambda:None)
            finally:
                os.environ.clear();os.environ.update(old_env)
                (script_dir/'srt_agentic.sh').unlink();script_dir.rmdir()
            self.assertEqual([w['arm'] for w in manifest['windows']],['A1','B','A2'])
            self.assertTrue(all(w['end']>w['start'] for w in manifest['windows']))
            self.assertEqual(manifest['client_results'][0]['rc'],0)
            self.assertEqual(json.loads((root/'ctl/group1.json').read_text())['arm'],'A2-drain')
            self.assertEqual(json.loads((root/'ctl/group2.json').read_text())['SGLANG_K31_M1'],'off')

    def make_reader_fixture(self,root):
        base=1700000000.;logs=root/'logs';logs.mkdir();pp=logs/'ppdiag';pp.mkdir()
        manifest={'logs':str(logs),'ppdiag':str(pp),'log_utc_offset_seconds':0,
            'groups':self.groups,'arms':self.config['arms'],'m1':self.config['m1'],
            'windows':[dict(self.window,start=base+100,end=base+200)],'client_exports':[]}
        engine=[]
        for row in self.records():
            row['utc']=base+row.pop('epoch')
            engine.append('[k31-m1] '+json.dumps(row))
        for group,aliases in self.groups.items():
            for stage in range(8):
                pid=1000+(group=='group2')*8+stage
                for event,t,count in [('ACK',100,0),('STAT',110,100),('STAT',190,200),('END_ARM',200,210)]:
                    row=dict(ctl=aliases[stage//4],pid=pid,stage=stage,utc=base+t,event=event,
                        arm='A1',m1=group=='group1',h8=False,indexer='',forward_id=count,
                        counts=dict(forwards=count,new_tokens=1024*count,cached_tokens=2048*count,
                                    h8_calls=0,trtllm_calls=count,indexer_calls={}))
                    engine.append('[k31-r1210] '+json.dumps(row))
                with (pp/f'fwd-pp{stage}-{pid}.csv').open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=['wall_s','fwd_ms','gap_cpu_ms','gap_dep_ms','new_tokens','cached_tokens'])
                    writer.writeheader()
                    for t in (120,150,180):writer.writerow(dict(wall_s=base+t,fwd_ms=120,gap_cpu_ms=5,gap_dep_ms=1,new_tokens=1024,cached_tokens=2048))
        (logs/'prefill.out').write_text('\n'.join(engine)+'\n')
        time=dt.datetime.fromtimestamp(base+150,dt.timezone.utc)
        (logs/'decode.out').write_text(time.strftime('[%Y-%m-%d %H:%M:%S]')+' Decode batch #queue-req: 0, #running-req: 2, full token usage: 0.2\n')
        telemetry=[]
        for host in ('rhea0101','rhea0102','rhea0103','rhea0104'):
            for gpu in range(4):telemetry.append(f'N9_POWER {host} '+time.strftime('%Y/%m/%d %H:%M:%S')+f', {gpu}, 2340, 2250, 2300, 100')
        (logs/'metrics-prefill.out').write_text('\n'.join(telemetry)+'\n')
        client={'metadata':{'benchmark_phase':'profiling','request_start_ns':int((base+140)*1e9),'request_end_ns':int((base+160)*1e9),'request_id':'fixture'},
                'metrics':{'input_sequence_length':1024,'output_sequence_length':8,'time_to_first_token':10}}
        export=logs/'profile_export.jsonl';export.write_text(json.dumps(client)+'\n');manifest['client_exports']=[str(export)]
        return manifest

    def test_complete_reader_fixture(self):
        with tempfile.TemporaryDirectory(prefix='m1-reader-') as directory:
            manifest=self.make_reader_fixture(Path(directory));result=reader.read(manifest)
            self.assertTrue(result['windows'][0]['valid'],result['windows'][0]['issues'])
            self.assertEqual(len(result['windows'][0]['m1_routes']),16)
            self.assertEqual(result['windows'][0]['duration_seconds'],80.)
            for path in Path(manifest['logs']).glob('*.out'):
                path.rename(path.with_suffix('.err'))
            stderr_result=reader.read(manifest)
            self.assertTrue(stderr_result['windows'][0]['valid'],stderr_result['windows'][0]['issues'])

    def test_reader_missing_ack_invalid(self):
        with tempfile.TemporaryDirectory(prefix='m1-reader-') as directory:
            manifest=self.make_reader_fixture(Path(directory));path=Path(manifest['logs'])/'prefill.out'
            text=path.read_text().splitlines();text=[line for line in text if not ('"event": "ACK"' in line and '"pid": 1000,' in line)]
            path.write_text('\n'.join(text)+'\n');result=reader.read(manifest)
            self.assertFalse(result['windows'][0]['valid'])
            self.assertTrue(any('need one ACK' in issue for issue in result['windows'][0]['issues']))

if __name__=='__main__':
    unittest.main()
