"""Use the native phase clock to reduce the hour while the client scores its request export."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('phase_epoch',type=float,help='native benchmark profiling-start log epoch, used to resolve date offset')
    a = p.parse_args()
    sys.path.insert(0,str(a.root/'pack/client_analysis'))
    from score import artifact,exact_t0,get_json
    native = json.loads((a.run/'iteration.json').read_text())
    logs = Path(native['logs'])
    ready = a.run/'analysis/engine.out'
    for i in range(100):
        if ready.is_file() and ready.stat().st_size:
            try:
                result = json.loads(ready.read_bytes())
                print(json.dumps(result,separators=(',',':')))
                return
            except json.JSONDecodeError:
                pass
        try:
            path=artifact(logs,'profile_export_aiperf.json')
            aiperf = get_json(path)
        except (FileNotFoundError,ValueError,EOFError):
            time.sleep(1)
            continue
        t0 = exact_t0(aiperf['start_time'],round(a.phase_epoch * 1e9)) / 1e9
        print('Native start_time',aiperf['start_time'],'source',path,'normalized epoch',t0,file=sys.stderr,flush=True)
        subprocess.run([sys.executable,'-I','-B',a.root/'pack/engine_analysis/engine.py',logs,str(t0)],check=True)
        return
    raise RuntimeError('Native AIPerf aggregate still pending')

if __name__=='__main__':
    main()
