"""Bind to a live holder once, then run the checked site recipe from a detached login process."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
ROOT = PACK.parent
POOL = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/gpool/src/bin/gpu-pool-remote')
LEAD = 'kimi31pro-atrium-maxtput'
BUNDLE = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/bench/1570a54f18398e742342ae00eda3924774a42959+srt-0d4cba6c22d2')


def get(argv):
    return subprocess.check_output([str(x) for x in argv], stdin=subprocess.DEVNULL, text=True).strip()


def save(path, data):
    temp = path.with_name('.' + path.name + '-' + str(os.getpid()))
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def grant():
    claim, job = '7f10d672', '1603544'
    receipt = (HERE/'grant-line.txt').read_text().strip()
    line = dict(field.split('=',1) for field in receipt.split()[1:] if '=' in field)
    pool = json.loads(get(['python3','-I','-B',POOL,'show',claim,'--json']))
    if (pool['id'] != claim or str(pool['job']) != job or pool['kind'] != 'alloc' or
            pool['lead'] != LEAD or pool['task'].split(';')[0] != 'rbh2' or
            not pool['live'] or pool['closing'] or sorted(pool['gpus']) != list(range(36))):
        raise ValueError('granted pool ownership/shape changed')
    row = dict(re.findall(r'(?:^|\s)([A-Za-z]+)=(\S*)', get(['scontrol','show','job','-o',job])))
    if (row['JobState'] != 'RUNNING' or row['JobId'] != job or
            not row['UserId'].endswith('(' + str(os.getuid()) + ')') or
            (line['claim'],line['job'],line['node']) != (claim,job,pool['nodelist']) or
            row['Partition'] != line['partition'] or row['NodeList'] != line['node']):
        raise ValueError('live holder does not match the issued allocation')
    nodes = get(['scontrol','show','hostnames',row['NodeList']]).splitlines()
    if nodes != ['hecate%04d' % i for i in (235,236,238,239,240,245,246,247,248)]:
        raise ValueError('unrecognized compute assignment')
    return dict(id=claim,job=job,site='hecate',scored=True,arm='A',duration=3600,
                dry_run=False,request_id='1214T000232-5dece1',alloc=receipt,node=line['node'],
                nodes=nodes,gpu_list='0,1,2,3',partition=row['Partition'],account=row['Account'],
                live_claim=pool,live_holder=row)


def configure(run, g):
    for path in (PACK/'rendered').iterdir():
        shutil.copyfile(path, run/path.name)
    submitted = json.loads((run/'config.yaml').read_text())
    client = submitted['benchmark']['env']
    site = json.loads((run/'site.json').read_text())
    if (site['partition'] != g['partition'] or site['arm'] != 'A' or
            [client[k] for k in ('CONC','DURATION')] != ['1024','3600']):
        raise ValueError('staged S21R contract/partition mismatch')
    site.update(claim=g['id'],holder=g['job'],nodes=g['nodes'],account=g['account'],
                warmup_requests=1025+int(client['CONC'])*site['warmup_requests_per_lane'])
    save(run/'site.json',site)
    arm, duration = 'A', 3600
    bench = Path(site['bench'])
    if bench != BUNDLE or not Path(site['srtslurm']).is_file():
        raise ValueError('missing site registry or unexpected benchmark bundle')
    source = bench/'inferencex/inferencex-e2e'
    venv = bench/'srtctl-env/bin'
    prefix = 'aria-' + hashlib.sha256(str(run).encode()).hexdigest()[:16] + '-'
    env = dict(os.environ, INFMAX_WORKSPACE=str(source), SRTSLURM_CONFIG=site['srtslurm'],
               RBH2_CLAIM=g['id'], RBH2_ACCOUNT=g['account'], RB9_SITE=g['site'], RB9_ARM=arm, RB9_DURATION=str(duration), GPOOL_CLAIM=g['id'], GPOOL_HOLDER_JOB=g['job'],
               GPOOL_GPUS=g['gpu_list'], CUDA_VISIBLE_DEVICES=g['gpu_list'], RB9_NODES=','.join(g['nodes']),
               RB9_RUN=str(run), SRTCTL_ITERATION_PREFIX=prefix, RB9_TRACE=str(run/'srun.jsonl'),
               SLURM_ACCOUNT=g['account'], SLURM_EXPORT_ENV='ALL', OMP_NUM_THREADS='4',
               RB9_REAL_SRUN=shutil.which('srun') or '/usr/bin/srun',
               PATH=str(HERE/'bin') + ':' + os.environ['PATH'])
    # Do not inherit foreign launcher/Slurm identity or disable the full primers.
    for key in list(env):
        if key.startswith('SGLANG_WARMUP_FILL') or key in ('AIPERF_UNSAFE_OVERRIDE','ARIA_ITERATION_END_TIME',
                                                           'AIPERF_WARMUP_REQUESTS_PER_LANE','RB9_PRINT_ONLY','SRTCTL_ITERATION_OUTPUT_ID',
                                                           'SLURM_STEP_ID','SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
            env.pop(key)
    if g['dry_run']:
        env['RB9_PRINT_ONLY']='1'
    else:
        env['RB9_HOLDER_SAFE_END'] = str(g['live_claim']['renew_until'])
    # The counted harness exports runtime_settings followed by the prepared point.
    snap = get_env(source/'benchmarks/runtime_settings.sh', run/'point.env', env)
    env.update(snap)
    env['CONC'] = client['CONC']
    if (env.get('AIPERF_UNSAFE_OVERRIDE') == 'true' or env.get('SGLANG_WARMUP_FILL') == '1'
            or [env.get(k) for k in ('CONC','DURATION','GPU_COUNT')] != ['1024',str(duration),'32']
            or (env.get('AIPERF_WARMUP_REQUESTS_PER_LANE') or '10') != str(site['warmup_requests_per_lane'])):
        raise ValueError('scored client settings drifted after sourcing runtime settings and point.env')
    cmd = [venv/'srtctl','render','-f',run/'config.yaml','--no-preflight','--to',run/'rendered',
           '-o',run/'output','-y']
    with (run/'native-render.out').open('w') as out, (run/'native-render.err').open('w') as err:
        subprocess.run(cmd, env=env, cwd=run, stdin=subprocess.DEVNULL, stdout=out, stderr=err, check=True)
    script = run/'rendered/sbatch_script.sh'
    original = script.read_text()
    needle = r'(?<!\S)-m srtctl\.cli\.do_sweep(?=\s)'
    if len(re.findall(needle, original)) != 1 or 'SRTCTL_ITERATION_OUTPUT_ID' not in original:
        raise ValueError('native script needs the isolated holder output and one native sweep entry')
    # Bind native cleanup to the exact submitted steps and record their numeric IDs.
    payload = re.sub(needle, 'python ' + shlex.quote(str(HERE/'do_sweep.py')), original)
    (run/'sweep.sh').write_text(payload)
    return env


def get_env(settings, point, env):
    raw = subprocess.check_output(['bash','-c','set -ae; source "$1"; source "$2"; env -0',
                                  'rb9',settings,point], env=env, stdin=subprocess.DEVNULL)
    return dict(line.decode().split('=',1) for line in raw.split(b'\0') if b'=' in line)


def controller_argv(g, env):
    return ['srun','--overlap','--gres=none','--cpu-bind=none','--nodes=1','--ntasks=1',
            '--account='+g['account'], '-w', g['nodes'][-1],
            '--job-name='+env['SRTCTL_ITERATION_PREFIX']+'controller','bash',str(HERE/'controller.sh')]


def finish_steps(run, g, prefix):
    """Cancel a matching residual step by its numeric ID, then observe actual zero remaining."""
    tag = '--comment=lead=kimi31pro-atrium-maxtput;task=rbh2'
    submitted = set()
    for line in (run/'srun.jsonl').read_text().splitlines():
        argv = json.loads(line)
        if tag in argv and '--jobid='+g['job'] in argv:
            submitted.update(x.split('=',1)[1] for x in argv if x.startswith('--job-name='+prefix))
    stopped = {}
    while True:
        active = []
        for row in get(['scontrol','show','step','-o',g['job']]).splitlines():
            f = dict(re.findall(r'(?:^|\s)(StepId|Name|State)=(\S+)',row))
            sid, name = f.get('StepId',''), f.get('Name','')
            if not name.startswith(prefix):
                continue
            if not re.fullmatch(re.escape(g['job']) + r'\.\d+', sid) or name not in submitted:
                raise ValueError('Slurm step with run prefix did not match the recorded submission: '+row)
            if f.get('State') in ('CANCELLED','COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'):
                continue
            active.append(dict(step_id=sid, name=name, state=f.get('State')))
            if f.get('State') in ('RUNNING','SUSPENDED','PENDING') and sid not in stopped:
                result = subprocess.run(['scancel',sid], stdin=subprocess.DEVNULL, capture_output=True,text=True)
                stopped[sid] = dict(step_id=sid,name=name,rc=result.returncode,stderr=result.stderr.strip())
        save(run/'cleanup.json', dict(confirmed=list(stopped.values()),remaining=active,
                                      zero_confirmed=not active, checked_unix=time.time()))
        if not active:
            return
        if any(s['step_id'] in stopped and stopped[s['step_id']]['rc'] for s in active):
            # A step may vanish between listing and scancel. Re-query real state
            # once on failure; never advance to B on a missing observation.
            rows = get(['scontrol','show','step','-o',g['job']])
            if any(re.search(r'\bStepId='+re.escape(sid)+r'\s',rows) for sid,rec in stopped.items() if rec['rc']):
                raise RuntimeError('exact step cancellation failed; see '+str(run/'cleanup.json'))
        if time.time() >= g['live_claim']['renew_until']:
            raise RuntimeError('grant time exhausted while waiting for recorded steps to disappear')
        time.sleep(1)


def serve(run, g, env):
    reader = [str(BUNDLE/'srtctl-env/bin/python'), '-I', '-B', str(PACK/'hour/readout.py')]
    with (run/'watch.out').open('w') as out, (run/'watch.err').open('w') as err:
        watcher = subprocess.Popen([*reader,'--watch','--run',run,'--site',g['site']],
                                   stdin=subprocess.DEVNULL,stdout=out,stderr=err)
    try:
        with (run/'iteration.out').open('w') as out, (run/'iteration.err').open('w') as err:
            child = subprocess.Popen(controller_argv(g,env),env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            save(run/'controller-process.json', dict(pid=child.pid, job=g['job'], prefix=env['SRTCTL_ITERATION_PREFIX']))
            rc = child.wait()
    finally:
        if watcher.poll() is None:
            watcher.terminate()
        watcher.wait()
    status_path = run/'iteration.json'
    status = json.loads(status_path.read_text())
    status.update(state='TEARDOWN',controller_exit_code=rc,controller_end_unix=time.time())
    save(status_path,status)
    finish_steps(run,g,env['SRTCTL_ITERATION_PREFIX'])
    if not status.get('logs'):
        raise RuntimeError('controller did not publish its step/logs identity: '+str(run))
    return rc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--dry-run', action='store_true',help='site renderer and print-only native transport')
    args=p.parse_args()
    g=grant()
    g['dry_run']=args.dry_run
    run=ROOT/('dry' if args.dry_run else 'runs')/('c1024' if args.attempt==1 else f'c1024-attempt{args.attempt}')
    run.mkdir(parents=True,exist_ok=False)
    env=configure(run,g)
    save(run/'grant.json',g)
    save(run/'iteration.json',dict(state='PREPARED',arm='A',duration=3600,claim=g['id'],holder_job_id=g['job'],
                                   prefix=env['SRTCTL_ITERATION_PREFIX'],nodes=g['nodes']))
    if args.dry_run:
        subprocess.run(controller_argv(g,env),env=env,stdin=subprocess.DEVNULL,check=True)
        subprocess.run(['bash',str(HERE/'controller.sh')], env=dict(env,SLURM_JOB_ID=g['job'],SLURM_STEP_ID='1'),
                       stdin=subprocess.DEVNULL,check=True)
        print('RBH2_DRY_PASS run='+str(run))
        return
    pid=os.fork()
    if pid:
        (run/'driver.pid').write_text(str(pid)+'\n')
        print(f'RBH2_STARTED job={g["job"]} claim={g["id"]} pid={pid} run={run}',flush=True)
        return
    os.setsid()
    with open(os.devnull,'rb') as inp, (run/'driver.out').open('ab',buffering=0) as out, (run/'driver.err').open('ab',buffering=0) as err:
        for target, stream in enumerate((inp,out,err)):
            os.dup2(stream.fileno(),target)
    try:
        rc = serve(run,g,env)
    except BaseException:
        traceback.print_exc()
        rc=1
    final=json.loads((run/'iteration.json').read_text())
    final.update(state='COMPLETED' if rc==0 else 'FAILED',driver_rc=rc,ended_unix=time.time())
    save(run/'iteration.json',final)
    os._exit(int(rc!=0))


if __name__=='__main__':
    main()
