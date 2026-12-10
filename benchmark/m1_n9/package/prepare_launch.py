#!/usr/bin/env python3
"""Build seven isolated native packages for one claim; no remote calls."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import shlex
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import native_prepare as native
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lander'))
from config import validate


def prepare(config,grant,out,dry):
    validate(config)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('frozen package output must be empty')
    remote=config['package']['remote_root']+'/'+grant['id']
    boots=[]
    for boot in config['boots']:
        c=copy.deepcopy(config)
        c['package']['remote_root']=remote+'/'+boot['name']
        flag='1' if boot['enabled'] else '0'
        c['campaign_root']=remote
        c['m1']={'boot':boot['name'],'enabled':boot['enabled'],'env':{
            'ATRIUM_SGL_P_NATIVE_POST':flag,'ATRIUM_NOTIFY_NATIVE':'1',
            'SGLANG_M1_LINKER_FINISH_AT_RESULT':flag,'SGLANG_M1_LINKER_COW_NO_WAIT':flag,
            'ATRIUM_SGL_LOAD_FENCE':'1','ATRIUM_SGL_P_FENCE_ON_FREE':'0'}}
        # Each boot uses its own immutable directory and native step prefix.
        controls={**c['fixed'],'SGLANG_PP_F2_STATE':'B' if boot['enabled'] else 'A'}
        c['arms']=[dict(name=boot['name']+'_'+str(i+1),concurrency=960,seconds=600,settle_seconds=0,
                       groups={'1':dict(controls),'2':dict(controls)}) for i in range(boot['windows'])]
        c['accuracy']['collections']={'A1':['OFF1','OFF2'],'B1':['ON1','ON2']}.get(boot['name'],[])
        c['accuracy']['budget_seconds']=900 if c['accuracy']['collections'] else 0
        dest=out/boot['name']/grant['id']
        with contextlib.redirect_stdout(io.StringIO()):native.prepare(c,grant,dest,dry)
        plan=json.loads((dest/'launch.json').read_text())
        boots.append(dict(name=boot['name'],relative=str(dest.relative_to(out)),remote=plan['remote_dir']))
    native.write_json(out/'config.json',config)
    native.write_json(out/'grant.json',grant)
    native.write_json(out/'boots.json',boots)
    for f in ('sequence.py','launch_sequence.sh','native_dry_all.sh','summarize.py'):
        shutil.copy2(Path(__file__).resolve().parent/f,out/f)
    manifest={'schema':'m1-n9-package/1','engine_revision':config['package']['revision'],'atrium':config['atrium'],
              'boots':boots,'srun_executed':False,'dry_run':dry,'claim':grant['id'],
              'helpers':{str(p.relative_to(out)):native.sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ('.py','.sh')}}
    native.write_json(out/'manifest.json',manifest)
    broker=str(native.PROJECTS/'gpu-pool/bin/gpool-ssh')
    stage='tar -C '+shlex.quote(str(out))+' -czf - . | '+shlex.join([broker,'rhea','mkdir -p '+shlex.quote(remote)+' && tar xzf - -C '+shlex.quote(remote)])
    plan=dict(schema_version=1,claim=grant['id'],job=str(grant['job']),remote_dir=remote,dry_run=dry,
              commands=[dict(name='stage',argv=['bash','-o','pipefail','-c',stage]),
                        dict(name='launch',argv=[broker,'rhea','bash '+shlex.quote(remote+'/launch_sequence.sh')+' '+shlex.quote(remote)])],
              status_remote=remote+'/iteration.json',manifest=str(out/'manifest.json'))
    native.write_json(out/'launch.json',plan)
    print(json.dumps(plan,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--grant',required=True);p.add_argument('--out',required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    prepare(json.loads(Path(a.config).read_text()),json.loads(Path(a.grant).read_text()),Path(a.out),a.dry_run)
