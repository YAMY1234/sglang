"""Record the real controller job.step and stage the dry-only native script prefix."""
import json
import os
from pathlib import Path
import re
import shlex
import sys

run, mode = Path(sys.argv[1]), sys.argv[2]
sid=os.environ['SRTCTL_ITERATION_OUTPUT_ID']
if not re.fullmatch(r'[0-9]+\.[0-9]+',sid) or sid.split('.')[0] != os.environ['GPOOL_HOLDER_JOB']:
    raise ValueError('unexpected controller identity')
logs=Path(os.environ['SRTCTL_OUTPUT_DIR'])/'logs'
logs.mkdir(parents=True,exist_ok=True)
if mode == 'live':
    path=run/'iteration.json'
    row=json.loads(path.read_text())
    row.update(state='RUNNING', job_id=sid, logs=str(logs),
               controller_start_unix=int(os.environ['RB9_CONTROLLER_START']),
               client_deadline_unix=int(os.environ['ARIA_ITERATION_END_TIME']))
    part=path.with_suffix('.part')
    part.write_text(json.dumps(row,indent=2)+'\n')
    part.replace(path)
else:
    source=(run/'sweep.sh').read_text()
    stop='echo "Preparing srtctl environment..."'
    if source.count(stop)!=1:
        raise ValueError('unexpected native compute bootstrap boundary')
    # The unchanged prefix includes the real native NIC step routed to bin/srun.
    # It creates output/config.yaml exactly as it will for the real controller.
    bench=Path(json.loads((run/'site.json').read_text())['bench'])
    dry_script=Path(__file__).with_name('dry_sweep.py')
    cmd=shlex.join([str(bench/'srtctl-env/bin/python'),'-I','-B',str(dry_script),str(logs.parent/'config.yaml')])
    (run/'dry-sweep.sh').write_text(source.split(stop)[0]+'\nexec '+cmd+'\n')
