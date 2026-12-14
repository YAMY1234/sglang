"""Reduce W2's native export and compare both clients on their measured windows."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
run=root/'runs/c1024-attempt3'
window=run/'windows/W2'
while True:
    status=window/'status.json'
    if status.is_file():
        data=json.loads(status.read_text())
        if data['state']=='COMPLETED':
            break
        if data['state']=='FAILED':
            raise RuntimeError(data.get('error','W2 failed'))
    time.sleep(5)
out=window/'analysis'
out.mkdir(exist_ok=True)

def call(name,tool,args):
    with (out/(name+'.out')).open('wb') as stdout, (out/(name+'.err')).open('wb') as stderr:
        return subprocess.run([sys.executable,'-I','-B',root/'pack'/tool,*args],stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr).returncode

rc={}
rc['client']=call('client','w2_analysis/reduce.py',['score','--logs',window/'logs','--duration',str(data['duration_s']),'--output',out])
w2=out/'c1100.json'
w1=run/'analysis/c1024.json'
if w2.is_file() and w1.is_file():
    rc['compare']=call('compare','w2_analysis/reduce.py',['compare','--w1',w1,'--w2',w2,'--output',out])
    t1,t2=[json.loads(p.read_text())['t0_utc'] for p in (w1,w2)]
    rc['engine']=call('engine','engine_analysis/compare_windows.py',['read','--logs',run/'output/1603544.39/logs','--w1-t0',t1,'--w2-t0',t2,'--w2-duration',str(data['duration_s'])])
    if rc['engine']==0:
        rc['engine_table']=call('engine-table','engine_analysis/compare_windows.py',['table',out/'engine.out'])
(out/'status.json').write_text(json.dumps(rc,indent=2)+'\n')
