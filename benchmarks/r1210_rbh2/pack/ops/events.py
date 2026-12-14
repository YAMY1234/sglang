"""Print changes to the local lead note, controller or worker health from shared snapshots."""
import hashlib
from pathlib import Path
import re
import time

root = Path(__file__).resolve().parents[2]
evidence = root / 'evidence/monitor'
last = None
last_note = None
seen = set()
prev_phase = None
last_digest = 0
while not (evidence / 'stop').exists():
    note = root / 'LEAD-NOTE.md'
    content = note.read_text() if note.is_file() else ''
    if content and content != last_note:
        print('LEAD NOTE:', content, flush=True)
    last_note = content
    snapshots = sorted(evidence.glob('*.out'))
    if snapshots:
        snap = snapshots[-1]
        text = snap.read_text(errors='replace')
        key = (snap.name,len(text))
        if text and key != last:
            last = key
            lines = text.splitlines()
            selected = []
            markers = ('NIC_PREFLIGHT FAIL','[ERROR]','RuntimeError:','AssertionError:','slurmstepd: error:', 'srun: error:', 'Disk quota exceeded','Traceback', 'RBH2_STARTED', 'Model is healthy', 'Phase profiling (profiling) started', 'Phase profiling (profiling) complete', 'Phase warmup (warmup) complete')
            for line in lines:
                if any(m in line for m in markers) and line not in seen:
                    selected.append(line[:300])
                    seen.add(line)
            phase = [ln for ln in lines if 'Phase ' in ln and re.search('progress|complete|started',ln)]
            desc = 'profiling' if phase and 'profiling' in phase[-1] else 'warmup' if phase and 'warmup' in phase[-1] else None
            state = next((s for s in lines if '"state":' in s),'')
            changed = (desc,state)
            if changed != prev_phase or time.monotonic()-last_digest>=260 or selected:
                prev_phase = changed
                last_digest = time.monotonic()
                workers = [s.strip() for s in lines if s.startswith('1603544.') and 'aria-' in s]
                print(lines[0], state, '|', ', '.join(' '.join(s.split()[:2]) for s in workers), flush=True)
                for line in selected: print(line, flush=True)
                if phase: print(phase[-1][:350], flush=True)
                elif len(lines)>10: print(lines[-1][:320],flush=True)
    time.sleep(5)
