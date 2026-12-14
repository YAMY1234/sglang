"""Start one native c1100 client on the live S21R servers after c1024 exports."""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2')
RUN = ROOT / 'runs/c1024-attempt3'
HOLDER = '1603544'
CLAIM = '7f10d672'
PREFIX = 'aria-cfe0311df93b68c9-'
CTRL = HOLDER + '.39'
W1_STEP = HOLDER + '.189'
HEAD = 'hecate0248'
D_HOSTS = tuple('hecate' + n for n in ('0240','0245','0246','0247'))
LOGS = RUN / 'output' / CTRL / 'logs'
WINDOW = RUN / 'windows/W2'
W2_LOGS = WINDOW / 'logs'
TAG = '--comment=lead=kimi31pro-atrium-maxtput;task=rbh2'
W2_NAME = PREFIX + 'w2-client'
EXPORT_DEADLINE = 1797219469
GRANT_END = 1797220669


def save(path, data):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def get(argv):
    return subprocess.check_output(argv, stdin=subprocess.DEVNULL, text=True).strip()


def option(argv, name):
    values = [argv[i+1] if a == name else a[len(name)+1:] for i,a in enumerate(argv[:-3])
              if a == name or a.startswith(name + '=')]
    if len(values) != 1:
        raise ValueError(f'expected one {name} in W1 submission, got {len(values)}')
    return values[0]


def change(argv, name, value):
    if name in argv:
        argv[argv.index(name)+1] = value
    else:
        index, = [i for i,a in enumerate(argv) if a.startswith(name + '=')]
        argv[index] = name + '=' + value


def capture():
    rows = [json.loads(line) for line in (RUN / 'srun.jsonl').read_text().splitlines()]
    found = [row for row in rows if row and '/aria-dwarmup/d_warmup.py' in row[-1]
             and '/tmp/aria-agentx-' in row[-1] and prefix_option(row, '--job-name', PREFIX + 'host')]
    if len(found) != 1:
        raise ValueError(f'found {len(found)} recorded W1 native client submissions')
    return found[0]


def prefix_option(argv, key, value):
    return key + '=' + value in argv or any(a == key and argv[i+1] == value for i,a in enumerate(argv[:-1]))


def build(source, seconds):
    argv = list(source)
    if not 900 <= seconds <= 1500:
        raise ValueError('W2 native duration must be 900–1500 seconds')
    if (Path(argv[0]).name != 'srun' or option(argv,'--jobid') != HOLDER or TAG not in argv
            or '--overlap' not in argv or '--gres=none' not in argv or option(argv,'-w') != HEAD
            or option(argv,'--job-name') != PREFIX+'host' or argv[-3:-1] != ['bash','-c']
            or option(argv,'--output') != str(LOGS/'benchmark.out')
            or option(argv,'--nodes') != '1' or option(argv,'--ntasks') != '1'):
        raise ValueError('W1 dispatch does not match the known native CPU client')
    mounts = option(argv,'--container-mounts').split(',')
    w1_mounts = [i for i,spec in enumerate(mounts) if spec.split(':')[1] == '/logs']
    if len(w1_mounts) != 1 or mounts[w1_mounts[0]] != str(LOGS)+':/logs':
        raise ValueError('unexpected W1 log mount')
    mounts[w1_mounts[0]] = str(W2_LOGS)+':/logs'
    # Native D warm-up checks its four serving-rank logs. They continue on the
    # original servers. D-WARMUP.json and all client exports remain under W2.
    for host in D_HOSTS:
        name = f'{host}_decode_w0.out'
        mounts.append(str(LOGS/name) + ':/logs/' + name + ':ro')
    change(argv, '--container-mounts', ','.join(mounts))
    change(argv, '--output', str(W2_LOGS/'benchmark.out'))
    if any(a == '--error' or a.startswith('--error=') for a in argv[:-3]):
        change(argv, '--error', str(W2_LOGS/'benchmark.err'))
    change(argv, '--job-name', W2_NAME)
    left, sep, native = argv[-1].rpartition(' && exec bash -lc ')
    if (not sep or len(shlex.split(native)) != 1 or
            'python3 -B /aria-dwarmup/d_warmup.py --dp 4' not in native or
            'srt_agentic.sh' not in native):
        raise ValueError('W1 native bootstrap command unrecognized')
    for key, old, new in [('CONC','1024','1100'), ('DURATION','3600',str(seconds))]:
        before = f'export {key}={old} &&'
        if left.count(before) != 1:
            raise ValueError(f'W1 {key} disagrees')
        left = left.replace(before, f'export {key}={new} &&')
    stamp = 'printf "%s.%s\\n" "$SLURM_JOB_ID" "$SLURM_STEP_ID" > /logs/client.step'
    argv[-1] = (left + ' && export SRTCTL_ITERATION_PREFIX=' + PREFIX + 'w2-'
                + ' && export ARIA_ITERATION_END_TIME=' + str(GRANT_END)
                + ' && ' + stamp + sep + native)
    return argv


def native_exports(logs, conc):
    aggregate = logs / 'agentx_c960.json'
    agg = json.loads(aggregate.read_bytes())
    if int(agg['conc']) != conc or int(agg['num_gpus']) != 32 or not agg['num_requests_successful']:
        raise ValueError(f'{aggregate} does not match c{conc} on 32 serving GPUs')
    top = logs/'agentic/aiperf_artifacts'
    found = {'aggregate':aggregate}
    for key, filename in [('records','profile_export.jsonl'), ('phase','profile_export_aiperf.json')]:
        paths = [p/n for p in (top,*sorted(top.glob('*/'))) for n in (filename,filename+'.gz')
                 if (p/n).is_file()]
        if len(paths) != 1:
            raise ValueError(f'{logs} has {len(paths)} durable {filename} files')
        found[key] = paths[0]
    for p in found.values():
        if not p.resolve(strict=True).is_relative_to(logs) or p.stat().st_size == 0:
            raise ValueError(f'empty or non-durable native export {p}')
    return {k:dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for k,p in found.items()}


def same_boot():
    it = json.loads((RUN/'iteration.json').read_text())
    if (it['job_id'],it['claim'],it['prefix'],it['logs']) != (CTRL,CLAIM,PREFIX,str(LOGS)):
        raise ValueError('W1 identity changed')
    rows = get(['squeue','-h','-s','-j',HOLDER,'-o','%i|%100j']).splitlines()
    active = {sid.strip():name.strip() for sid,name in (row.split('|',1) for row in rows)}
    workers = {121:'prefill_0_hecate0235',123:'prefill_0_hecate0236',126:'prefill_1_hecate0238',
               127:'prefill_1_hecate0239',129:'decode_0_hecate0240',131:'decode_0_hecate0245',
               133:'decode_0_hecate0246',135:'decode_0_hecate0247',136:'frontend_0',39:'controller'}
    for sid,name in workers.items():
        if active.get(f'{HOLDER}.{sid}') != PREFIX+name:
            raise ValueError(f'W1 serving step {sid} is no longer the original {name}')
    if W1_STEP in active or W2_NAME in active.values():
        raise ValueError('W1 client still active or W2 already active')
    record = get(['sacct','-nP','-j',W1_STEP,'-o','JobIDRaw,JobName%80,State,ExitCode']).splitlines()
    if not any(line.strip().strip('|').split('|') == [W1_STEP,PREFIX+'host','COMPLETED','0:0'] for line in record):
        raise ValueError(f'W1 Slurm completion is pending or unsuccessful: {record}')
    return dict(active_workers={f'{HOLDER}.{sid}':PREFIX+name for sid,name in workers.items()},w1_exit=record)


def controller_env(path):
    if path:
        entries=path.read_bytes().split(b'\0')
        env={os.fsdecode(key):os.fsdecode(value) for key,value in
             (entry.split(b'=',1) for entry in entries if b'=' in entry)}
    else:
        env=dict(os.environ)
    if (env.get('RB9_RUN') != str(RUN) or env.get('SRTCTL_ITERATION_PREFIX') != PREFIX or
            env.get('RBH2_CLAIM') != CLAIM or env.get('SLURM_JOB_ID') != HOLDER or
            env.get('GPOOL_HOLDER_JOB') != HOLDER):
        raise ValueError('environment does not identify W1 controller')
    if (env.get('SGLANG_WARMUP_FILL') == '1' or env.get('AIPERF_UNSAFE_OVERRIDE','').lower() in ('1','true')
            or env.get('AIPERF_WARMUP_REQUESTS_PER_LANE','10') != '10'):
        raise ValueError('controller warm-up or validation settings differ from native W1')
    env.update(CONC='1100',GPOOL_CLAIM=CLAIM,GPOOL_GPUS='0,1,2,3',CUDA_VISIBLE_DEVICES='',
               SRTCTL_ITERATION_PREFIX=PREFIX+'w2-', ARIA_ITERATION_END_TIME=str(GRANT_END))
    env.pop('SLURM_CPUS_PER_TASK',None)
    env.pop('SLURM_TRES_PER_TASK',None)
    return env


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--duration',required=True,type=int)
    p.add_argument('--env-file',type=Path,help='NUL-delimited /proc/<owned-controller-pid>/environ or saved copy')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--w1-argv',type=Path,help='locally captured W1 argv for CPU-only dry run')
    args=p.parse_args()
    if args.w1_argv and not args.dry_run:
        p.error('live launch reads the actual owning run trace')
    original=json.loads(args.w1_argv.read_bytes()) if args.w1_argv else capture()
    argv=build(original,args.duration)
    if args.dry_run:
        literal=argv[-1].rpartition(' && exec bash -lc ')[2]
        assert original[-1].endswith(literal)
        print(json.dumps(dict(window=str(WINDOW),w2_logs=str(W2_LOGS),head=HEAD,
            concurrency=1100,duration_s=args.duration,native_bootstrap_sha256=hashlib.sha256(literal.encode()).hexdigest(),
            bootstrap_unchanged=True,decode_gate_files_readonly=len(D_HOSTS),client_step_name=W2_NAME,
            native_envelope_end_unix=GRANT_END,export_deadline_unix=EXPORT_DEADLINE)))
        return
    env=controller_env(args.env_file)
    env['DURATION']=str(args.duration)
    real=Path(env['RB9_REAL_SRUN'])
    if not real.is_absolute() or real.name!='srun' or not os.access(real,os.X_OK) or real==ROOT/'pack/launch/bin/srun':
        raise ValueError('expected the native Slurm srun executable')
    if time.time()+args.duration>=EXPORT_DEADLINE:
        raise ValueError('native send duration alone cannot fit before the export cutoff')
    boundary=same_boot()
    boundary['native_exports']=native_exports(LOGS,1024)
    for host in D_HOSTS:
        if not (LOGS/f'{host}_decode_w0.out').is_file():
            raise ValueError(f'missing native D warm-up gate source for {host}')
    WINDOW.mkdir(parents=True,exist_ok=False)
    W2_LOGS.mkdir()
    for host in D_HOSTS:
        (W2_LOGS/f'{host}_decode_w0.out').touch()  # Enroot file-bind destinations.
    boundary['start_epoch']=time.time()
    boundary['serving_log_sizes']={f.name:f.stat().st_size for f in sorted(LOGS.glob('*_?*w*.out')) if f.is_file()}
    save(WINDOW/'w1-boundary.json',boundary)
    save(WINDOW/'client-argv.json',argv)
    with (RUN/'srun.jsonl').open('a') as f:
        f.write(json.dumps(argv)+'\n')
    state=dict(state='STARTING',duration_s=args.duration,concurrency=1100,controller=CTRL,w1_client=W1_STEP,
               expected_step_name=W2_NAME,logs=str(W2_LOGS),start_epoch=time.time(),
               export_deadline_epoch=EXPORT_DEADLINE,native_envelope_end_epoch=GRANT_END)
    save(WINDOW/'status.json',state)
    argv[0]=str(real)
    try:
        with (WINDOW/'srun.out').open('wb') as out,(WINDOW/'srun.err').open('wb') as err:
            proc=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            state.update(state='RUNNING',srun_pid=proc.pid)
            save(WINDOW/'status.json',state)
            rc=proc.wait()
        worker_logs = list(LOGS.glob('*_prefill_w*.out')) + list(LOGS.glob('*_decode_w*.out'))
        worker_logs.extend((LOGS/'atrium').glob('rank-*.log'))
        save(RUN/'w2-file-ends.json',{str(p):p.stat().st_size for p in worker_logs})
        state.update(rc=rc,client_exit_epoch=time.time())
        step=(W2_LOGS/'client.step').read_text().strip()
        if not re.fullmatch(HOLDER+r'\.\d+',step) or step in (CTRL,W1_STEP):
            raise RuntimeError(f'invalid W2 Slurm step {step!r}')
        state['step']=step
        if rc:
            raise RuntimeError(f'native W2 client exited {rc}')
        state['exports']=native_exports(W2_LOGS,1100)
        state['state']='COMPLETED'
    except Exception as e:
        state.update(state='FAILED',error=str(e))
        raise
    finally:
        state['ended_epoch']=time.time()
        save(WINDOW/'status.json',state)


if __name__=='__main__':
    main()
