import json
from pathlib import Path
root=Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2')
run=Path((root/'active-path').read_text().strip())
entries=[json.loads(x) for x in (run/'srun.jsonl').read_text().splitlines()]
client=[v for v in entries if '/aria-dwarmup/d_warmup.py' in str(v) and '/tmp/aria-agentx-' in str(v) and '/benchmark.out' in str(v)]
assert len(client)==1,len(client)
print(json.dumps(client[0]))
