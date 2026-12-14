"""Read cumulative landing, move and cache counters from rank logs through the native W1 boundary."""
from pathlib import Path
import json
import re
import sys

bounds_path = Path(sys.argv[1])
bounds = json.loads(bounds_path.read_bytes())
wanted = ('landed_ok','landed_failed','moves_ok','moves_failed','moves_started','degraded')
ranks = {}
for filename,end in sorted(bounds.items()):
    path = Path(filename)
    if path.parent.name != 'atrium' or not path.name.startswith('rank-'):
        continue
    with path.open('rb') as f:
        data = f.read(end)
    if len(data) != end:
        raise RuntimeError(f'Incomplete file {path}')
    lines = data.splitlines(keepends=True)
    last = None
    for i,line in enumerate(lines,1):
        if b'[ATRIUM_SGL]' not in line or b' stats ' not in line or not line.endswith(b'\n'):
            continue
        rank = re.search(rb'\[ATRIUM_SGL\]\s+(\S+)\s+stats',line)
        if rank:
            prefix = line.split(b' admit_plan_ms',1)[0]
            fields = {k.decode():int(v) for k,v in re.findall(rb'\b(\w+)=(\d+)\b',prefix)}
            last = dict(rank=rank[1].decode(),source=str(path),source_line=i,
                        counters={k:fields.get(k,0) for k in wanted})
    if last:
        ranks[last['rank']] = last
print(json.dumps({'boundary':str(bounds_path),'ranks':ranks,'scope':'Last complete stats line through the W1 cut. Stages can report the same logical move or landing.'},separators=(',',':')))
