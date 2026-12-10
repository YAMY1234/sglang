#!/usr/bin/env python3
"""Run A/B/A sequentially on the same allocation, preserving claim ownership."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(sys.argv[1]);state={'state':'STARTING','boots':[],'leftover_steps':[],'job_id':None}
def save(**kw):
    state.update(kw,updated=time.time());tmp=root/'iteration.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(root/'iteration.json')
save()
try:
    for b in json.loads((root/'boots.json').read_text()):
        folder=Path(b['remote']);save(state='STARTING',active_boot=b['name'])
        with (folder/'sequence-launch.out').open('w') as out,(folder/'sequence-launch.err').open('w') as err:
            rc=subprocess.run(['bash',str(folder/'remote_launch.sh'),str(folder)],stdout=out,stderr=err).returncode
        # remote_launch can report PENDING while its controller is starting.
        if rc and not (folder/'holder-controller.pid').exists():raise RuntimeError(f"{b['name']} launch failed rc={rc}")
        deadline=time.monotonic()+4500
        while time.monotonic()<deadline:
            p=folder/'iteration.json'
            if p.exists():
                n=json.loads(p.read_text());save(state='RUNNING',job_id=n.get('job_id'),native_state=n.get('state'))
                if n['state']=='FAILED':raise RuntimeError(f"{b['name']} native FAILED: {n}")
                if n['state']=='COMPLETED':
                    if n.get('exit_code')!=0 or n.get('controller_exit_code')!=0 or n.get('leftover_steps')!=[]:
                        raise RuntimeError(f"{b['name']} completion not clean: {n}")
                    proof=json.loads((folder/'window-read.json').read_text())['windows']
                    if len(proof)!=1 or not proof[0]['valid']:
                        raise RuntimeError(f"{b['name']} window proof failed: {proof}; claim kept")
                    state['boots'].append({'name':b['name'],'native':n});save();break
            time.sleep(30)
        else:raise RuntimeError(f"{b['name']} native controller exceeded 75 min; inspect its exact steps; claim kept")
    subprocess.run([sys.executable,'-I','-B',str(root/'summarize.py'),str(root),'--out',str(root/'READ.json')],check=True)
    save(state='COMPLETED',exit_code=0,controller_exit_code=0,leftover_steps=[])
except BaseException as e:
    save(state='FAILED',exit_code=1,controller_exit_code=1,error=repr(e))
    raise
