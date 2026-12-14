"""Start offline checks after the named controller and its exact steps finish."""
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1]).resolve()
while True:
    receipt = json.loads((run / 'iteration.json').read_text())
    if receipt['state'] in ('COMPLETED','FAILED'):
        break
    time.sleep(15)
logs = Path(receipt['logs'])
if any(logs.glob('agentx_c*.json')):
    subprocess.run([sys.executable,'-I','-B',root/'pack/ops/reduce.py',run],stdin=subprocess.DEVNULL,check=True)
else:
    print('No native aggregate in', logs, 'at controller exit', receipt.get('driver_rc'),flush=True)
