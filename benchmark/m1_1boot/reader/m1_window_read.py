#!/usr/bin/env python3
"""n9prep metric arithmetic plus same-boot M1 proof for both PP8 groups.

Only counter deltas in one worker and one stable state prove a route. ACK and
END_ARM bound each window; a cumulative native count alone cannot prove ON.
Native flips count both directions, so transition counts are preserved separately
and must be constant in the stable interval used for numerical metrics.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from n9_common import epoch,lines,log_files,engine_records
import n9_window_read as native

KEYS=('native_batches','python_batches','native_refused','ids_fenced','ids_unfenced','load_batches','native_flips')

def m1_records(root):
    rows=[];seen=set()
    for path in log_files(root):
        for line in lines(path):
            if '[k31-m1] ' not in line:
                continue
            try:
                row,_=json.JSONDecoder().raw_decode(line.split('[k31-m1] ',1)[1])
                row['epoch']=epoch(row['utc']);row['source']=str(path)
                key=(row['ctl'],row['pid'],row['stage'],row['epoch'])
                if key not in seen:
                    rows.append(row);seen.add(key)
            except (ValueError,KeyError,TypeError):
                continue
    return sorted(rows,key=lambda r:r['epoch'])

def selected(arm,group):
    return arm['groups'][group.removeprefix('group')]['SGLANG_K31_M1']=='on'

def stable(row,enabled):
    return (row.get('m1') is enabled and row.get('state')==('B' if enabled else 'A')
            and row.get('safe') is enabled and row.get('armed')==[enabled,enabled]
            and not row.get('latched') and row.get('finish_at_result') is enabled
            and row.get('cow_no_wait') is enabled and row.get('poster_ready') is True
            and row.get('native_requested') is enabled and not row.get('transition',False))

def proof(rows,window,groups,arm):
    routes=[];issues=[];starts=[window['start']];ends=[window['end']]
    for group,aliases in groups.items():
        enabled=selected(arm,group)
        for stage in range(8):
            label=f'{group}/PP{stage}'
            workers=[r for r in rows if r['ctl'] in aliases and r['stage']==stage]
            rr=[r for r in workers if r.get('arm')==window['arm'] and window['start']<=r['epoch']<=window['end']]
            if len(rr)<2:
                issues.append(label+': fewer than two M1 samples');continue
            if len({r['pid'] for r in rr})!=1:
                issues.append(label+': worker restart');continue
            if any(not stable(r,enabled) and not r.get('transition',False) for r in rr):
                issues.append(label+': unmarked inconsistent M1 sample')
            valid=[r for r in rr if stable(r,enabled)]
            if len(valid)<2:
                issues.append(label+': fewer than two stable M1 samples');continue
            first,last=valid[0],valid[-1]
            if any(not stable(r,enabled) for r in rr if first['epoch']<=r['epoch']<=last['epoch']):
                issues.append(label+': inconsistent engine M1/F2/finish/COW state inside stable interval')
            if any('load_batches' not in r.get('stats',{}) for r in valid):
                issues.append(label+': missing cumulative load_batches proof');continue
            final_flips=last['stats'].get('native_flips',0)
            if any(r['stats'].get('native_flips',0)!=final_flips for r in valid):
                issues.append(label+': unexpected native flips inside stable interval')
            tail=valid
            error_fields={'stats':('load_batches_failed','load_after_fatal'),
                          'load_stats':('load_thread_errors','fatal'),
                          'counter_stats':('load_thread_stuck','not_quiet')}
            errors={f'{block}.{key}':max(r.get(block,{}).get(key,0) for r in rr)
                    for block,keys in error_fields.items() for key in keys}
            if any(errors.values()) or any(r.get('failure') for r in rr):
                issues.append(label+': Atrium load failure/fatal counters are nonzero')
            delta={k:last['stats'].get(k,0)-first['stats'].get(k,0) for k in KEYS}
            if min(delta.values())<0 or delta['load_batches']<=0:
                issues.append(label+': no monotonic cumulative load evidence')
            if enabled:
                if delta['native_batches']!=delta['load_batches'] or delta['ids_unfenced']!=delta['load_batches'] or any(delta[k] for k in ('native_refused','python_batches','ids_fenced')) or final_flips<=0:
                    issues.append(label+': native/unfenced route not exclusive')
            elif any(delta[k] for k in ('native_batches','ids_unfenced','native_refused','python_batches','ids_fenced')):
                issues.append(label+': default fenced Python OFF route not exclusive')
            delta['default_python_batches']=delta['load_batches']-delta['native_batches']-delta['python_batches']
            previous=[r for r in workers if r['pid']==first['pid'] and r['epoch']<rr[0]['epoch'] and r.get('arm')!=window['arm'] and isinstance(r.get('m1'),bool) and stable(r,r['m1'])]
            prior=previous[-1] if previous else None
            transition=None if prior is None else first['stats'].get('native_flips',0)-prior['stats'].get('native_flips',0)
            if prior is not None and prior.get('m1') is not enabled and (transition is None or transition<1):
                issues.append(label+': state changed without native flip evidence')
            paths={r.get('native_file') for r in tail}
            if len(paths)!=1 or not next(iter(paths)):
                issues.append(label+': missing or changing per-worker native file')
            routes.append(dict(group=group,stage=stage,pid=last['pid'],ctl=last['ctl'],m1=enabled,
                start=first['epoch'],end=last['epoch'],delta=delta,native_flips_at_start=first['stats'].get('native_flips',0),
                off_route_evidence='Atrium e4baaa45 core.load/start: native_post false posts default fenced Python; load_batches minus native_batches minus native-path python_batches',
                transition_native_flips=transition,transition_source=prior['source'] if prior else None,
                state=last['state'],safe=last['safe'],armed=last['armed'],errors=errors,
                boundary_samples_excluded=len(rr)-len(valid),finish_at_result=last['finish_at_result'],
                cow_no_wait=last['cow_no_wait'],native_file=last.get('native_file'),source=last['source'],
                load_stats_delta={k:last.get('load_stats',{}).get(k,0)-first.get('load_stats',{}).get(k,0)
                                  for k in set(last.get('load_stats',{}))|set(first.get('load_stats',{}))},
                counter_stats_delta={k:last.get('counter_stats',{}).get(k,0)-first.get('counter_stats',{}).get(k,0)
                                     for k in set(last.get('counter_stats',{}))|set(first.get('counter_stats',{}))}))
            starts.append(first['epoch']);ends.append(last['epoch'])
    lo,hi=max(starts),min(ends)
    if hi<=lo:
        issues.append('no common stable M1 interval')
    return routes,issues,lo,hi

def read(manifest):
    m=copy.deepcopy(manifest);rows=m1_records(m['logs']);records=engine_records(m['logs']);proofs=[]
    arms={arm['name']:arm for arm in m['arms']}
    for window in m['windows']:
        lo,hi,_,boundary_issues=native.effective_window(records,window,m['groups'])
        routes,issues,lo,hi=proof(rows,{**window,'start':lo,'end':hi},m['groups'],arms[window['arm']])
        proofs.append((routes,boundary_issues+issues,window['start'],window['end']))
        if hi>lo:
            window['start'],window['end']=lo,hi
    result=native.read(m);result['schema']='m1-1boot-windows/1';result['m1']=m['m1'];result['boots']=1
    for window,(routes,issues,lo,hi) in zip(result['windows'],proofs):
        window['nominal_start'],window['nominal_end']=lo,hi
        window['m1_routes']=routes;window['issues']+=issues
        for route in window.get('engine_routes',[]):
            if route['effective_h8'] or route['effective_indexer']:
                window['issues'].append('H8/indexer changed during M1')
        arm=arms[window['arm']]
        for record in records:
            if record.get('arm')!=window['arm'] or record.get('event') not in ('ACK','STAT','END_ARM'):
                continue
            group=native.group_for(record.get('ctl'),m['groups'])
            if group and record.get('m1') is not selected(arm,group):
                window['issues'].append(f'{group}/PP{record["stage"]}: runtime ACK/STAT/END_ARM M1 mismatch')
        window['valid']=window.get('valid',False) and not window['issues']
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();result=read(json.loads(Path(args.manifest).read_text()))
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'valid':[w['valid'] for w in result['windows']],'scored':False,'boots':1}))
    raise SystemExit(0 if all(w['valid'] for w in result['windows']) else 1)
