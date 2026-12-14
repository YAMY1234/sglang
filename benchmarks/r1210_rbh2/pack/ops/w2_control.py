"""Record the completed W2 transfer to bootcut while retaining the original workers."""
import json
import os
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'pack/w2'))
import control

if sys.argv[1:] != ['resume']:
    raise ValueError('unexpected continuation command')
receipt = json.loads((control.RUN / 'windows/W2/status.json').read_text())
if receipt['state'] != 'COMPLETED' or not receipt['exports']:
    raise RuntimeError('W2 native exports are still pending')
fd, state, _ = control.controller()
os.close(fd)
if state not in ('T', 't') or not control.MARK.is_file():
    raise RuntimeError('original controller is outside the W1 cleanup boundary')
handoff = dict(epoch=time.time(), controller=control.PID, start_ticks=control.START,
               state=state, w2_client=receipt['step'], disposition='hold for bootcut')
(control.RUN / 'bootcut-handoff.json').write_text(json.dumps(handoff, indent=2) + '\n')
print(json.dumps(handoff), flush=True)
