#!/usr/bin/env python3
"""Reuse n9 metric arithmetic; add actual M1 state and counter proof per worker."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'accuracy'))
from n9_common import lines,log_files,engine_records
import n9_window_read as native

KEYS=('native_batches','python_batches','native_refused','ids_fenced','ids_unfenced','load_batches')

def m1_records(root):
    rows=[];seen=set()
    for p in log_files(root):
        for line in lines(p):
            if '[k31-m1] ' not in line:continue
            try:
                r,_=json.JSONDecoder().raw_decode(line.split('[k31-m1] ',1)[1]);r['source']=str(p)
                key=(r['ctl'],r['pid'],r['stage'],r['utc'])
                if key not in seen:rows.append(r);seen.add(key)
            except (ValueError,KeyError):pass
    return sorted(rows,key=lambda r:r['utc'])


def proof(rows,window,groups,enabled):
    routes=[];issues=[];starts=[window['start']];ends=[window['end']]
    for group,aliases in groups.items():
        for stage in range(8):
            rr=[r for r in rows if r['ctl'] in aliases and r['stage']==stage and r['arm']==window['arm']
                and window['start']<=r['utc']<=window['end']]
            label=f'{group}/PP{stage}'
            if len(rr)<2:issues.append(label+': fewer than two M1 samples');continue
            if len({r['pid'] for r in rr})!=1:issues.append(label+': worker restart')
            stable=[r for r in rr if r['state']==('B' if enabled else 'A') and r['safe']==enabled
                    and r['armed']==[enabled,enabled] and not r['latched']]
            if len(stable)<2:issues.append(label+': F2 not stable');continue
            first,last=stable[0],stable[-1]
            if any(r not in stable for r in rr if first['utc']<=r['utc']<=last['utc']):
                issues.append(label+': unstable F2 inside window')
            if any(r['native_requested']!=enabled or (enabled and not r['poster_ready']) for r in stable):
                issues.append(label+': poster boot state differs')
            d={k:last['stats'].get(k,0)-first['stats'].get(k,0) for k in KEYS}
            if min(d.values())<0 or d['load_batches']<=0:issues.append(label+': no cumulative load evidence')
            if enabled:
                if d['native_batches']<=0 or d['ids_unfenced']<=0 or any(d[k] for k in ('native_refused','python_batches','ids_fenced')):
                    issues.append(label+': native/unfenced route not exclusive')
            elif any(d[k] for k in ('native_batches','ids_unfenced','native_refused')):
                issues.append(label+': native activity in OFF arm')
            routes.append(dict(group=group,stage=stage,pid=last['pid'],ctl=last['ctl'],start=first['utc'],end=last['utc'],delta=d,
                               state=last['state'],safe=last['safe'],armed=last['armed'],source=last['source'],
                               load_stats_delta={k:last['load_stats'].get(k,0)-first['load_stats'].get(k,0) for k in set(last['load_stats'])|set(first['load_stats'])},
                               counter_stats_delta={k:last['counter_stats'].get(k,0)-first['counter_stats'].get(k,0) for k in set(last['counter_stats'])|set(first['counter_stats'])}))
            starts.append(first['utc']);ends.append(last['utc'])
    lo,hi=max(starts),min(ends)
    if hi<=lo:issues.append('no common stable M1 interval')
    return routes,issues,lo,hi


def read(manifest):
    m=copy.deepcopy(manifest);rows=m1_records(m['logs']);records=engine_records(m['logs']);proofs=[]
    for w in m['windows']:
        lo,hi,_,boundary_issues=native.effective_window(records,w,m['groups'])
        routes,issues,lo,hi=proof(rows,{**w,'start':lo,'end':hi},m['groups'],m['m1']['enabled'])
        proofs.append((routes,boundary_issues+issues,w['start'],w['end']))
        if hi>lo:w['start'],w['end']=lo,hi
    result=native.read(m);result['schema']='m1-n9-windows/1';result['m1']=m['m1']
    for w,(routes,issues,lo,hi) in zip(result['windows'],proofs):
        w['nominal_start'],w['nominal_end']=lo,hi;w['m1_routes']=routes;w['issues']+=issues
        for r in w.get('engine_routes',[]):
            if r['effective_h8'] or r['effective_indexer']:w['issues'].append('H8/indexer changed during M1')
        w['valid']=w.get('valid',False) and not w['issues']
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    result=read(json.loads(Path(a.manifest).read_text()));Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'valid':[w['valid'] for w in result['windows']],'scored':False}))
