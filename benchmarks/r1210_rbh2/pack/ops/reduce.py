"""Read a completed native run into compact artifacts on the site login CPU."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1]).resolve()
receipt = json.loads((run / 'iteration.json').read_text())
logs = Path(receipt['logs'])
out = run / 'analysis'
out.mkdir(exist_ok=True)
if (out/'status.json').exists() and (out/'c1024.json').is_file() and (out/'engine.out').stat().st_size > 0:
    sys.exit(0)

def execute(name, script, args):
    with (out / (name + '.out')).open('w') as stdout, (out / (name + '.err')).open('w') as stderr:
        return subprocess.run([sys.executable, '-I', '-B', root / 'pack' / script, *args],
                              stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr).returncode

status = {}
status['client'] = execute('client', 'client_analysis/score.py', ['--logs', logs, '--label', 'c1024', '--output', out])
client = out / 'c1024.json'
if client.is_file():
    anchor = json.loads(client.read_text())['t0_utc']
    status['engine'] = execute('engine', 'engine_analysis/engine.py', [logs, anchor])
status['guards'] = execute('guards', 'hour/readout.py', ['--run', run, '--site', 'hecate', '--output', out / 'guards.json'])
(out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
