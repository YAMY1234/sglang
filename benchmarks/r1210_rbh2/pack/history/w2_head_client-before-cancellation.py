"""Start the granted second client from the original controller's environment."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'pack/w2'))
import control
import launch

fd,state,_=control.controller()
if state not in ('T','t') or not control.MARK.is_file():
    raise RuntimeError('no post-success W1 teardown boundary')
os.close(fd)
while True:
    try:
        boundary=launch.same_boot()
        if boundary:
            break
    except ValueError as err:
        if 'completion is pending' not in str(err) and 'W1 client still active' not in str(err):
            raise
        if time.time()>launch.EXPORT_DEADLINE-900:
            raise
        time.sleep(2)
launch.native_exports(launch.LOGS,1024)
now=time.time()
t0=1797212760.434
warm=1800.43
setup=1915.434-warm
allowance=max(60.0,now-(t0+3600))
estimated_preprofile=setup+warm*1100/1024
fit=launch.EXPORT_DEADLINE-now-allowance-estimated_preprofile
duration=min(1500,max(900,int(fit//30)*30))
record=dict(epoch=now,configured_duration_s=duration,requested_s=1500,
    w1_preprofile_s=1915.434,w1_warmup_s=warm,estimated_w2_preprofile_s=estimated_preprofile,
    measured_w1_tail_s=now-(t0+3600),export_allowance_s=allowance,
    remaining_to_export_cutoff_s=launch.EXPORT_DEADLINE-now,fit_s=fit,
    export_cutoff_epoch=launch.EXPORT_DEADLINE)
launch.save(launch.RUN/'w2-duration-choice.json',record)
print(json.dumps(record),flush=True)
subprocess.run([sys.executable,'-I','-B',root/'pack/w2/launch.py','--duration',str(duration),'--env-file',f'/proc/{control.PID}/environ'],stdin=subprocess.DEVNULL,check=True)
