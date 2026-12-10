"""Focused integration tests: real F2 JSON controls and proof-reader refusal."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
SRC=Path(os.environ.get('M1_SGLANG_SRC','/home/yangminl/Documents/Projects/sglang-r1210-m1-n9'))
os.environ['M1_SGLANG_SRC']=str(SRC)
old=ROOT/'tests/support'
sys.path.insert(0,str(old))
import desk_f2 as f2
sys.path.insert(0,str(ROOT/'package'))
sys.path.insert(0,str(ROOT/'accuracy'))
import m1_window_read as reader
spec=importlib.util.spec_from_file_location('r1210_control',SRC/'python/sglang/srt/model_executor/r1210_control.py')
ctl=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ctl;spec.loader.exec_module(ctl)

class Tests(unittest.TestCase):
    def test_shared_json_roundtrip(self):
        r=f2.Rig();r.core.stats={};r.core.lstats={};r.core.counter=SimpleNamespace(stats={})
        r.launch()
        doc={'arm':'on','SGLANG_PP_F2_STATE':'B','SGLANG_DSA_PREFILL_H8':'0','SGLANG_K31_IDX_R1210':''}
        self.assertEqual(ctl.parse_control(json.dumps(doc),False,''),('on',False,''))
        r.write(json.dumps(doc));r.launch();self.assertEqual(r.sw.state,'ARMING')
        self.assertFalse(r.wrapper.cache_linker.engine_load_fence_free_safe)
        r.drain();r.launch();self.assertEqual(r.sw.state,'B');self.assertTrue(r.kv.hold.armed)
        r.stat();r.launch()
        proof=json.loads(next(x.split('[k31-m1] ')[1] for x in reversed(r.log.lines) if '[k31-m1]' in x))
        self.assertTrue(proof['safe']);self.assertEqual(proof['armed'],[True,True])
        r.write(json.dumps(dict(doc,arm='off',SGLANG_PP_F2_STATE='A')));r.launch()
        self.assertEqual(r.sw.state,'DISARMING');self.assertFalse(r.wrapper.cache_linker.engine_load_fence_free_safe)
        r.drain();r.launch();self.assertEqual(r.sw.state,'A');self.assertFalse(r.kv.hold.armed)

    def test_invalid_json_state(self):
        with self.assertRaises(ValueError):ctl.parse_control('{"arm":"bad","SGLANG_PP_F2_STATE":"C"}',False,'')

    def fixture(self,enabled):
        groups={'group1':['/n9/ctl/h1.json'],'group2':['/n9/ctl/h2.json']};rows=[]
        for paths in groups.values():
            for stage in range(8):
                for t,n in ((10,1),(20,2)):
                    rows.append(dict(ctl=paths[0],pid=stage+1,stage=stage,arm='W',utc=t,state='B' if enabled else 'A',safe=enabled,armed=[enabled]*2,latched=False,native_requested=enabled,poster_ready=enabled,stats={'native_batches':n if enabled else 0,'ids_unfenced':n if enabled else 0,'load_batches':n},load_stats={},counter_stats={},source='fixture'))
        return rows,groups

    def test_proof_both_arms(self):
        for enabled in (False,True):
            rows,groups=self.fixture(enabled)
            routes,issues,lo,hi=reader.proof(rows,dict(arm='W',start=0,end=30),groups,enabled)
            self.assertFalse(issues);self.assertEqual(len(routes),16);self.assertEqual((lo,hi),(10,20))

    def test_false_requested_native_rejected(self):
        rows,groups=self.fixture(True)
        rows[-1]['stats']['native_batches']=1
        self.assertTrue(reader.proof(rows,dict(arm='W',start=0,end=30),groups,True)[1])

    def test_worker_restart_and_f2_latch_rejected(self):
        rows,groups=self.fixture(True);rows[-1]['pid']=999;rows[-1]['latched']=True
        issues=reader.proof(rows,dict(arm='W',start=0,end=30),groups,True)[1]
        self.assertTrue(any('restart' in s for s in issues));self.assertTrue(any('stable' in s for s in issues))

if __name__=='__main__':unittest.main()
