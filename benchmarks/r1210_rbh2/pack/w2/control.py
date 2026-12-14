"""Continue the live native sweep at its post-W1 cleanup boundary."""
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import time

ROOT = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2')
RUN = ROOT / 'runs/c1024-attempt3'
PREFIX = 'aria-cfe0311df93b68c9-'
PID = 3762496
START = '34939958'
MARK = RUN/'w1-teardown-boundary.json'

def controller():
    fd = os.pidfd_open(PID)
    proc = Path('/proc') / str(PID)
    stat = (proc/'stat').read_text().rsplit(') ',1)[1].split()
    argv = (proc/'cmdline').read_bytes().split(b'\0')
    env = dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
    fields = {b'SLURM_JOB_ID':b'1603544', b'SLURM_STEP_ID':b'39',
              b'RBH2_CLAIM':b'7f10d672', b'RB9_RUN':os.fsencode(RUN),
              b'SRTCTL_ITERATION_PREFIX':PREFIX.encode()}
    if proc.stat().st_uid != os.getuid() or stat[19] != START or os.fsencode(ROOT/'pack/launch/do_sweep.py') not in argv or any(env.get(k)!=v for k,v in fields.items()):
        raise ValueError('the original sweep controller identity does not match')
    return fd,stat[0],env

def pause_at_native_cleanup():
    # This is called by the first step listing inside the original registry.cleanup().
    # Native client success and finalized native telemetry precede that call.
    if os.getppid()!=PID or MARK.exists():
        return
    # The srun stdout relay can publish the two final log lines just after the
    # sweep enters list_step_ids. Observe those lines before the first signal.
    deadline=time.monotonic()+3
    while True:
        with (RUN/'iteration.out').open('rb') as f:
            f.seek(0,2)
            f.seek(max(0,f.tell()-30000))
            log=f.read().splitlines()
        success=[i for i,line in enumerate(log) if b'[INFO] Benchmark completed successfully' in line]
        cleanup=[i for i,line in enumerate(log) if line.rstrip().endswith(b'[INFO] Cleanup')]
        if success and cleanup and cleanup[-1] > success[-1]:
            break
        if time.monotonic()>=deadline or time.time()<1797216360.434:
            return
        time.sleep(0.05)
    fd,state,_ = controller()
    signal.pidfd_send_signal(fd,signal.SIGSTOP)
    part=MARK.with_suffix('.tmp')
    part.write_text(json.dumps(dict(pid=PID,start_ticks=START,step='1603544.39',
        request='native post-success registry cleanup, before first step signal',
        native_client='1603544.189',success_line=log[success[-1]].decode(),
        cleanup_line=log[cleanup[-1]].decode(),epoch=time.time()),indent=2)+'\n')
    part.replace(MARK)

def main():
    fd,state,env = controller()
    if sys.argv[1]=='inspect':
        print(json.dumps(dict(pid=PID,start_ticks=START,state=state,scope='1603544.39',
            resolved_scontrol=shutil.which('scontrol',path=os.fsdecode(env[b'PATH'])),
            stdout=os.readlink('/proc/%s/fd/1'%PID),native_python=os.fsdecode(env.get(b'VIRTUAL_ENV',b''))),indent=2))
    elif sys.argv[1]=='resume':
        if not MARK.is_file() or state not in ('T','t'):
            raise ValueError('controller is not held at its verified cleanup boundary')
        signal.pidfd_send_signal(fd,signal.SIGCONT)
        print('Resumed original cleanup', PID, START, time.time())
    else:
        raise ValueError('unknown operation')

if __name__=='__main__':
    main()
