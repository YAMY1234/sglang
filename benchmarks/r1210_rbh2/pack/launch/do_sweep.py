"""Run the native sweep, recording each exact, owned numerical Slurm step signalled."""
import json
import os
from pathlib import Path
import re
import runpy
from srtctl.core import processes

native_signal_step = processes.signal_step


def owned_signal(step_name, sig='TERM', *, step_ids=None, full=True):
    run = Path(os.environ['RB9_RUN'])
    holder = os.environ['GPOOL_HOLDER_JOB']
    prefix = os.environ['SRTCTL_ITERATION_PREFIX']
    ids = processes.list_step_ids(holder) if step_ids is None else step_ids
    sid = (ids or {}).get(step_name, '')
    if not re.fullmatch(re.escape(holder) + r'\.\d+', sid):
        return False
    name = prefix + step_name
    tag = '--comment=lead=kimi31pro-atrium-maxtput;task=rbh2'
    with (run/'srun.jsonl').open() as trace:
        if not any('--job-name='+name in argv and tag in argv and '--jobid='+holder in argv
                   for argv in (json.loads(line) for line in trace)):
            return False
    # The pinned native signaler rechecks the current prefix, holder and ID
    # against Slurm immediately before the task-directed scancel.
    delivered = native_signal_step(step_name, sig, step_ids={step_name: sid}, full=full)
    with (run/'termination.jsonl').open('a') as out:
        out.write(json.dumps(dict(step_id=sid, name=name, signal=sig, delivered=delivered))+'\n')
    return delivered


processes.signal_step = owned_signal
runpy.run_module('srtctl.cli.do_sweep', run_name='__main__')
