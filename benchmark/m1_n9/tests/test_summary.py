import importlib.util,json,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('summary',Path(__file__).resolve().parents[1]/'package/summarize.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_three_brackets_and_invalid_arm(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);boots=[]
   for name,value in zip(('A1','B1','A2','B2','A3','B3','A4'),(100,105,102,103,100,110,102)):
    boots.append({'name':name,'relative':name});(root/name).mkdir()
    w={'valid':True,'client':{'y_tokens_s_gpu':value,'ttft':{'p90':1}},'per_stage':[{'group':g,'stage':0,**{k:{'mean':value} for k in ('period_ms','gpu_forward_ms','host_gap_ms','data_wait_ms')}} for g in ('group1','group2')]}
    (root/name/'window-read.json').write_text(json.dumps({'windows':[w]}))
   (root/'boots.json').write_text(json.dumps(boots));r=m.read(root);y=r['metrics']['y']
   self.assertFalse(r['issues']);self.assertEqual(y['A']['n'],4);self.assertEqual(y['B']['n'],3)
   self.assertEqual(y['bracketed_B_minus_A']['median'],4);self.assertTrue(y['tied_within_repeat_spread'])
   (root/'B2'/'window-read.json').unlink();r=m.read(root);self.assertTrue(r['issues']);self.assertFalse(r['metrics'])
if __name__=='__main__':unittest.main()
