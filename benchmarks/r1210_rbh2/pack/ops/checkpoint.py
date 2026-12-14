"""Refresh the report's latest native AgentX progress record when a snapshot changes."""
from datetime import datetime, timezone
from pathlib import Path
import re
import time

root = Path(__file__).resolve().parents[2]
directory = root / 'evidence/monitor'
report = root / 'results/rbh2.md'
progress = re.compile(r'(\d\d:\d\d:\d\d\.\d+)\s+(?:INFO|NOTICE)\s+Phase (warmup|profiling) (progress|complete|started)\b(.*)')
marker = '<!-- native progress -->'
endmarker = '<!-- end native progress -->'
previous = None
while not (directory / 'stop').exists():
    snapshots = sorted(directory.glob('*.out'), reverse=True)
    for path in snapshots[:2]:
        matches = list(progress.finditer(path.read_text(errors='replace')))
        if not matches:
            continue
        clock, phase, event, detail = matches[-1].groups()
        detail = detail.split(' (runner.')[0].strip(' |')
        row = f'{clock} PT · {phase} {event} · `{detail}`. [Native snapshot](../evidence/monitor/{path.name})'
        if row != previous:
            previous = row
            old = report.read_text()
            if old.startswith('STATUS: RUNNING'):
                if marker in old:
                    head, tmp = old.split(marker,1)
                    _, body = tmp.split(endmarker,1)
                else:
                    head, body = old.split('\n',1)
                    head += '\n\n'
                new = head + marker + '\n' + row + '\n' + endmarker + '\n' + body.lstrip('\n')
                tmp = report.with_suffix('.progress')
                tmp.write_text(new)
                tmp.replace(report)
        break
    time.sleep(50)
