"""Record only owned W1 process identities, state and parent relationships on the head."""
import os
from pathlib import Path

job = '1603544'
prefix = 'aria-cfe0311df93b68c9-'
for p in Path('/proc').glob('[0-9]*'):
    try:
        if p.stat().st_uid != os.getuid():
            continue
        raw = (p / 'environ').read_bytes().split(b'\0')
        env = dict(x.split(b'=',1) for x in raw if b'=' in x)
        if env.get(b'SLURM_JOB_ID') != job.encode() or env.get(b'SRTCTL_ITERATION_PREFIX') != prefix.encode():
            continue
        comm = (p / 'comm').read_text().strip()
        args = [s.decode(errors='replace') for s in (p/'cmdline').read_bytes().split(b'\0') if s]
        stat = (p/'stat').read_text().rsplit(') ',1)[1].split()
        cmd = ' '.join(args[:3])[:160] if comm not in ('bash','srun') else ' '.join(args[:2])[:120]
        print(p.name, 'ppid='+stat[1], 'state='+stat[0], 'start='+stat[19], 'step='+env.get(b'SLURM_STEP_ID',b'?').decode(),comm,cmd)
    except (OSError,ValueError):
        continue
