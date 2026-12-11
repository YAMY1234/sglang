#!/usr/bin/env python3
"""Fetch only small task evidence through the LHR broker."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

patterns=['step1/*.json','step1/*.jsonl','step1/RC','source-evidence/*',
          'equality.out','equality.err','client.err','client.out','reader.out','reader.err','reader.RC','control.json','vehicle/engagement-first-minute.json',
          'runs/v2acc-read/*.json','runs/v2acc-read/*.err','runs/v2acc-read/*.csv',
          'runs/v2acc-read/STOP','runs/v2acc-read/*.log','accuracy-runs/final/driver.jsonl','accuracy-runs/final/*/eval_pre/tok/*.json','accuracy-runs/final/*/eval_pre/tok/*.jsonl','accuracy-runs/final/*/client.stdout','client-final.RC','accuracy-runs/final/read/*','pack/prompts.meta.json','accuracy-runs/final/final-probe.json','accuracy-runs/final/pack-manifest.json']
script='''import base64,json,zlib,hashlib
from pathlib import Path
root=Path('/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v2acc-b')
items={}
for pattern in PATTERNS:
 for path in sorted(root.glob(pattern)):
  if path.is_file():
   raw=path.read_bytes()
   assert len(raw)<50_000_000
   items[str(path.relative_to(root))]={'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
packed=base64.b64encode(zlib.compress(json.dumps(items).encode()))
assert len(packed)<15_000_000, ('split download required',len(packed))
print(packed.decode())
'''.replace('PATTERNS',repr(patterns))
result=subprocess.run(['/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-exec','lhr','--timeout','60','--',"python3 -I -B - <<'PY'\n"+script+'\nPY'],capture_output=True,check=True)
items=json.loads(zlib.decompress(base64.b64decode(result.stdout)))
dest=Path('vehicle/evidence')
manifest={}
for name,item in items.items():
 raw=base64.b64decode(item['data']); assert hashlib.sha256(raw).hexdigest()==item['sha256']
 path=dest/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(raw)
 manifest[name]={k:v for k,v in item.items() if k!='data'}
(dest/'download-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'files':len(items),'total_bytes':sum(i['bytes'] for i in items.values())}))
