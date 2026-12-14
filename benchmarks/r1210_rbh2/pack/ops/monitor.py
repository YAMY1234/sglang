import datetime as dt
import hashlib
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[2]
out = root / 'evidence/monitor'
broker = Path.home() / 'Documents/Projects/gpu-pool/bin/gpool-ssh'
site = '/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2'
last_note = -1000
digest = None
while not (out / 'stop').is_file():
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    now = time.monotonic()
    note = root / 'LEAD-NOTE.md'
    content = note.read_bytes() if note.is_file() else b'(absent)'
    current = hashlib.sha256(content).hexdigest()
    if current != digest or now - last_note >= 230:
        with (out / 'lead-note.log').open('ab') as file:
            file.write(stamp.encode() + b' ' + content + b'\n')
        if current != digest:
            print(stamp, 'LEAD NOTE', content.decode(errors='replace'), flush=True)
        digest, last_note = current, now
    if (out / 'site-ready').is_file():
        with (out / (stamp + '.out')).open('wb') as stdout, (out / (stamp + '.err')).open('wb') as stderr:
            try:
                subprocess.run([broker, 'hecate', 'bash ' + site + '/pack/ops/snapshot.sh'], stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=45)
            except subprocess.TimeoutExpired:
                stderr.write(b'broker timed out\n')
    time.sleep(55)
