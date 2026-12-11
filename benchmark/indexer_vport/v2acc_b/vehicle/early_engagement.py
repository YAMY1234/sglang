from pathlib import Path
import json,time
r=Path('/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v2acc-b')
first=json.loads((r/'accuracy-runs/final/v2/eval_pre/tok/probe.json').read_text())['t_start']
events=[]
for path in sorted((r/'runs/v2acc-read').glob('server-*.err')):
 for line,text in enumerate(path.read_text().splitlines(),1):
  if '[k31-r1210] ' not in text:continue
  obj=json.loads(text.split('[k31-r1210] ',1)[1]);obj['source']=str(path);obj['line']=line;events.append(obj)
rows=[]
for stage in range(8):
 off=[e for e in events if e.get('arm')=='off1' and e.get('stage')==stage]
 v2=[e for e in events if e.get('arm')=='v2' and e.get('stage')==stage]
 positive=[e for e in v2 if e.get('counts',{}).get('indexer_calls',{}).get('vport2',0)>0 and e['utc']>=first]
 early=min(positive,key=lambda e:e['utc'])
 rows.append({'stage':stage,'first_v2_seconds':early['utc']-first,'first_v2':early,'off1_v2_max':max(e.get('counts',{}).get('indexer_calls',{}).get('vport2',0) for e in off),'pids':sorted(set(e['pid'] for e in off+v2)),'off1_end_arm':[e for e in off if e['event']=='END_ARM']})
out={'utc':time.time(),'v2_first_request':first,'rows':rows,'first_minute_all8':all(0<=v['first_v2_seconds']<=60 for v in rows),'off1_zero_all8':all(v['off1_v2_max']==0 for v in rows),'same_pids':all(len(v['pids'])==1 for v in rows)}
p=r/'vehicle/engagement-first-minute.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
