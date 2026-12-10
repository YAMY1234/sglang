"""CPU dry checks of the safety-critical grant/config failure paths."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import config
import land
ROOT=HERE.parent
CFG=ROOT.parents[1]/'9n-config.json'
grant={'job':999999,'gpus':[0,1,2,3],'node':'rhea[0101-0109]','id':'face0099'}
assert land.grant_from('REQUEST ignored\n'+json.dumps(grant,sort_keys=True)) == grant
assert land.grant_from(json.dumps({'id':'face0099','job':999999,'nodelist':'rhea[0101-0109]'})) is None
report=[]
for name, mutation in [('invalid-schema',lambda c:c.update(schema_version=2)),('staging-failure',lambda c:c['package'].update(worktree='/missing/n9prep-test-worktree'))]:
    state=ROOT/'state'/('test-'+name)
    state.mkdir(exist_ok=True)
    c=json.loads(CFG.read_text()); mutation(c)
    (state/'input.json').write_text(json.dumps(c))
    (state/'input-grant.json').write_text(json.dumps(grant))
    p=subprocess.run([sys.executable,'-I','-B',str(HERE/'land.py'),'--dry-run','--config',str(state/'input.json'),'--grant',str(state/'input-grant.json'),'--state',str(state/'output')],capture_output=True,text=True)
    (state/'stdout').write_text(p.stdout); (state/'stderr').write_text(p.stderr)
    s=json.loads((state/'output/status.json').read_text())
    assert p.returncode == 1 and s['phase']=='FAILED_CLAIM_KEPT' and s['claim']=='face0099' and s['auto_retry'] is False
    assert (state/'output/config-at-grant.json').read_bytes()==(state/'input.json').read_bytes()
    assert not (state/'output/package/launch.json').exists()
    report.append({'case':name,'pass':True,'phase':s['phase'],'error':s['error']})
# Crossover rejects accidental asymmetric edits instead of silently applying them.
c=json.loads(CFG.read_text()); c['arms'][2]['groups']['1']['SGLANG_DSA_PREFILL_H8']='0'
try: config.validate(c)
except ValueError: report.append({'case':'reject-non-crossover','pass':True})
else: raise AssertionError('invalid crossover accepted')
# A retained step id does not make a failed native driver successful.
for native in ({'state':'FAILED','job_id':'999999.2','exit_code':1,'controller_exit_code':1,'leftover_steps':[]},
               {'state':'COMPLETED','job_id':'999999.2','exit_code':0,'controller_exit_code':0,'leftover_steps':[]}):
    with tempfile.TemporaryDirectory() as directory:
        runner=land.Lander(SimpleNamespace(state=directory,dry_run=True))
        runner.data.update(claim='face0099',remote_status='/fake/iteration.json')
        runner.remote=lambda *args: (0,json.dumps(native),'')
        runner.status=lambda phase, **fields: runner.data.update(phase=phase,**fields)
        runner.monitor_driver()
        assert runner.data['driver_terminal'] is True
        expected='FAILED_CLAIM_KEPT' if native['state']=='FAILED' else 'COMPLETED_CLAIM_KEPT'
        assert runner.data['phase']==expected and runner.data['auto_retry'] is False
        report.append({'case':'native-'+native['state'].lower(),'pass':True,'phase':expected})
print(json.dumps({'status':'PASS','checks':report,'broker_calls':0,'srun_calls':0},indent=2))
