"""Drive the two client exports from actual W1 success and W2 completion."""
from pathlib import Path
import json
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
run=root/'runs/c1024-attempt3'
logs=run/'output/1603544.39/logs'
marker=run/'w1-teardown-boundary.json'
while not marker.exists():
    if json.loads((run/'iteration.json').read_text())['state'] in ('FAILED','COMPLETED'):
        raise RuntimeError('W1 controller finished before the continuation point')
    time.sleep(0.5)
files=list(logs.glob('*_prefill_w*.out')) + list(logs.glob('*_decode_w*.out'))+list((logs/'atrium').glob('rank-*.log'))
bounds={str(f):f.stat().st_size for f in files}
(run/'w1-file-ends.json').write_text(json.dumps(bounds,indent=2)+'\n')
# The earlier W1 reducer reads only the W1 client export. Engine time series are clipped to W1 T0.
with (run/'w1-reduce.out').open('wb') as out, (run/'w1-reduce.err').open('wb') as err:
    subprocess.Popen([sys.executable,'-I','-B',root/'pack/ops/reduce.py',run],stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
with (run/'w2-client-launch.out').open('wb') as out, (run/'w2-client-launch.err').open('wb') as err:
    outcome=subprocess.run(['bash',root/'pack/ops/head.sh','w2_head_client.py'],stdin=subprocess.DEVNULL,stdout=out,stderr=err)
if outcome.returncode:
    raise RuntimeError(f'W2 launch or client returned {outcome.returncode}; same boot retained for recovery')
state=json.loads((run/'windows/W2/status.json').read_text())
if state['state']!='COMPLETED' or not state['exports']:
    raise RuntimeError('missing W2 export receipt')
subprocess.run(['bash',root/'pack/ops/head.sh','w2_control.py','resume'],stdin=subprocess.DEVNULL,check=True)
