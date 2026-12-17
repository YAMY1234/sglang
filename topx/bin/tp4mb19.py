"""tp4mb19.py RUN_DIR (TOOLS19 12-17): topx/bin/tp4mb.py unchanged, plus a GPU clock / power sampler beside it.

MB_SMI_MS=N (default 20): `nvidia-smi --query-gpu=... -lms N` on MB_GPUS writes RUN/smi.csv for the whole item (every
boot), so arm levels can be read against SM clock, power and clock-event reasons. MB_SMI_MS=0: no sampler.
Install as $Y/topx/bin/tp4mb19.py (tep4ab.sh runs $Y/topx/bin/$MB_PY) and set MB_PY='tp4mb19.py' in the ENVF."""
import os
import runpy
import subprocess
import sys
import time

RUN = sys.argv[1]
MS = os.environ.get('MB_SMI_MS', '20')
FULL = 'timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active'
BASIC = 'timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu'
proc = None
if MS != '0':
    os.makedirs(RUN, exist_ok=True)
    for q in (FULL, BASIC):
        out = open(os.path.join(RUN, 'smi.csv'), 'w')
        out.write('# ' + q + '\n')
        out.flush()
        proc = subprocess.Popen(['nvidia-smi', '-i', os.environ.get('MB_GPUS', '0,1,2,3'), '--query-gpu=' + q,
                                 '--format=csv,noheader,nounits', '-lms', MS], stdout=out, stderr=subprocess.STDOUT)
        time.sleep(1.5)
        if proc.poll() is None:
            break
        proc = None
try:
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tp4mb.py')] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
finally:
    if proc is not None:
        proc.kill()
