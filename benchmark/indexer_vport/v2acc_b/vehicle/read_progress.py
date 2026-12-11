#!/usr/bin/env python3
"""Read task-local state only; no traffic, mode changes or GPU load."""
from pathlib import Path
import datetime
import json
r=Path('/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v2acc-b')
print(datetime.datetime.now(datetime.timezone.utc).isoformat())
for rel in ['client-final.RC','runs/v2acc-read/HEALTHY.json','control.json']:
 p=r/rel
 if p.exists(): print(rel,' '.join(p.read_text().split()))
p=r/'client.err'
if p.exists() and p.stat().st_size: print('client.err',p.read_text()[-1800:])
p=r/'accuracy-runs/final/driver.jsonl'
if p.exists():
 rows=[json.loads(l) for l in p.read_text().splitlines() if l]
 for row in rows[-3:]: print('driver',json.dumps({k:row[k] for k in ['utc','event','arm','rc','marker_sha256','waited_seconds'] if k in row}))
counters={}
for p in sorted((r/'runs/v2acc-read').glob('server-*.err')):
 lines=p.read_text(errors='replace').splitlines()
 print(p.name,p.stat().st_size,'last',lines[-1][-700:] if lines else '')
 for line in lines:
  if '[k31-r1210] ' not in line: continue
  try: obj=json.loads(line.split('[k31-r1210] ',1)[1])
  except ValueError: continue
  arm=obj.get('arm');stage=obj.get('stage')
  if arm not in ('off1','v2','off2','complete-off') or stage is None:continue
  item=counters.setdefault(arm,{})
  item[stage]={'pid':obj.get('pid'),'event':obj.get('event'),'mode':obj.get('indexer'),'v2':obj.get('counts',{}).get('indexer_calls',{}).get('vport2',0),'served':obj.get('counts',{}).get('indexer_calls',{}).get('served',0)}
for arm,stages in counters.items():
 print('counters',arm,json.dumps(stages,sort_keys=True))
 print('counter_summary',arm,'stages',len(stages),'mode',sorted(set(v['mode'] for v in stages.values())),'v2_range',(min(v['v2'] for v in stages.values()),max(v['v2'] for v in stages.values())))
for p in sorted((r/'runs/v2acc-read').glob('FAILED-*.json')):print(p.name,p.read_text())
for arm in ['off1','v2','off2']:
 d=r/'accuracy-runs/final'/arm/'eval_pre/tok'
 if d.exists():print('requests',arm,{p.stem:sum(1 for _ in p.open()) for p in sorted(d.glob('*.jsonl'))})
