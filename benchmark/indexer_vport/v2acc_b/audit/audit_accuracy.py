#!/usr/bin/env python3
"""Independent CPU receipt audit; no imports from the official accuracy reader."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

PASSES = {'T1': ('T1',), 'L': ('L',), 'T2': ('T2',), 'L.r1': ('L',),
          'T3': ('T3',), 'L.c': ('L',), 'TT.r1': ('T2', 'T3')}
GROUPS = {'first': ('T2', 'T3'), 'rehit_c1': ('L.r1', 'TT.r1'),
          'rehit_c32': ('L.c',), 'cold': ('T1', 'L')}
GROUP_N = {'first': 61, 'rehit_c1': 97, 'rehit_c32': 36, 'cold': 56}
ARMS = ('off1', 'v2', 'off2')


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def pair(a, b, pass_name):
    common = 0
    while common < min(len(a['tokens']), len(b['tokens'])) and a['tokens'][common] == b['tokens'][common]:
        common += 1
    count = max(1, common)
    return dict(id=a['id'], **{'pass': pass_name}, identical=a['tokens'] == b['tokens'],
                tail_identical=(a['tokens'][1:] == b['tokens'][1:]) if common else None,
                first_same=common >= 1, same_prefix=common,
                d1=abs(a['top'][0][1]-b['top'][0][1]),
                d2=abs(a['top'][1][1]-b['top'][1][1]) if common else None,
                mad=sum(abs(a['logprobs'][i]-b['logprobs'][i]) for i in range(count))/count,
                ok_x=a['answer_ok'], ok_y=b['answer_ok'], cached_x=a['cached_tokens'], cached_y=b['cached_tokens'])


def bracket(a, b):
    out = dict(a, ok_off2=b['ok_y'], cached_off2=b['cached_y'])
    for metric in ('d1', 'd2', 'mad'):
        available = [value for value in (a[metric], b[metric]) if value is not None]
        out[metric] = min(available) if available else None
        out[metric+'_off1'], out[metric+'_off2'] = a[metric], b[metric]
    for metric in ('identical', 'tail_identical'):
        available = [value for value in (a[metric], b[metric]) if value is not None]
        out[metric] = any(available) if available else None
    return out


def distribution(rows, metric):
    values = sorted(row[metric] for row in rows if row[metric] is not None)
    n = len(values)
    if not n:
        return {'n': 0}
    return dict(n=n, p50=values[min(n-1, int(.5*n))], p99=values[min(n-1, int(.99*n))],
                max=values[-1], p99_kth_largest=n-min(n-1, int(.99*n)))


def judge(name, rows, invalid, failures):
    test, floor = rows['test'], rows['floor']
    result = dict(n=len(test), floor_n=len(floor), count_allowed=math.ceil(len(test)/100))
    if len(test) != GROUP_N[name] or len(floor) != GROUP_N[name]:
        invalid.append(f'{name}: group denominator differs from registration')
    for metric in ('identical', 'tail_identical'):
        t = [row[metric] for row in test if row[metric] is not None]
        f = [row[metric] for row in floor if row[metric] is not None]
        if not t or not f:
            invalid.append(f'{name}/{metric}: empty eligible denominator')
            continue
        result[metric] = dict(test=sum(t)/len(t), floor=sum(f)/len(f), bar=sum(f)/len(f)-.05,
                              test_count=sum(t), floor_count=sum(f), test_n=len(t), floor_n=len(f))
        if sum(t)/len(t) < sum(f)/len(f)-.05:
            failures.append(f'{name}/{metric}')
    for metric in ('d1', 'd2', 'mad'):
        t, f = distribution(test, metric), distribution(floor, metric)
        if not t['n'] or not f['n']:
            invalid.append(f'{name}/{metric}: empty eligible denominator')
            continue
        stat = dict(test=t, floor=f, p50_bar=1.5*f['p50']+.002, p99_bar=2*f['p99']+.01)
        for percentile in ('p50', 'p99'):
            if t[percentile] > stat[percentile+'_bar']:
                failures.append(f'{name}/{metric}/{percentile}')
        outliers = [row for row in test if row[metric] is not None and row[metric] > f['max']]
        stat['above_floor_max'] = [dict(**{'pass': row['pass']}, id=row['id'], distance=row[metric],
            vs_off1=row[metric+'_off1'], vs_off2=row[metric+'_off2'], v2_right=row['ok_x'],
            off1_right=row['ok_y'], off2_right=row['ok_off2']) for row in outliers]
        stat['count_is_gate'] = metric in ('d1', 'd2')
        if stat['count_is_gate']:
            if len(outliers) > result['count_allowed']:
                failures.append(f'{name}/{metric}/count')
            if any(row['ok_y'] and row['ok_off2'] and not row['ok_x'] for row in outliers):
                failures.append(f'{name}/{metric}/outlier_answer')
        result[metric] = stat
    lost = sum(not r['ok_x'] and r['ok_y'] and r['ok_off2'] for r in test)
    gained = sum(r['ok_x'] and not r['ok_y'] and not r['ok_off2'] for r in test)
    flips = sum(r['ok_x'] != r['ok_y'] for r in floor)
    result['answers'] = dict(lost=lost, gained=gained, floor_flips=flips, bar=max(1, flips),
        right_v2=sum(r['ok_x'] for r in test), right_off1=sum(r['ok_y'] for r in test),
        right_off2=sum(r['ok_off2'] for r in test))
    if lost-gained > max(1, flips):
        failures.append(f'{name}/answers')
    lost_cache = [r for r in test if r['cached_x'] < min(r['cached_y'],r['cached_off2'])-64]
    cache_floor = sum(abs(r['cached_x']-r['cached_y']) > 64 for r in floor)
    result['cache'] = dict(lost=[{'pass':r['pass'], 'id':r['id']} for r in lost_cache],
                          floor_diffs=cache_floor, bar=cache_floor+result['count_allowed'])
    if len(lost_cache) > cache_floor+result['count_allowed']:
        failures.append(f'{name}/cache')
    result['literal_pairs'] = {}
    for which in ('off1', 'off2'):
        literal = rows[which]
        tails = [r['tail_identical'] for r in literal if r['tail_identical'] is not None]
        result['literal_pairs'][which] = dict(n=len(literal),
            identical=sum(r['identical'] for r in literal)/len(literal), tail_n=len(tails),
            tail_identical_count=sum(tails), tail_identical=sum(tails)/len(tails) if tails else None,
            first_token_same=sum(r['first_same'] for r in literal),
            **{metric:distribution(literal,metric) for metric in ('d1','d2','mad')})
    return result


def validate_record(record, label, invalid, meta=None):
    if record.get('status') != 200 or record.get('error'):
        invalid.append(label+': failed response')
    n = len(record.get('tokens', []))
    if not 2 <= n <= 64 or any(not isinstance(token,str) for token in record.get('tokens', [])):
        invalid.append(label+': token length/type')
    if len(record.get('logprobs', [])) != n or any(not finite(v) for v in record.get('logprobs', [])):
        invalid.append(label+': chosen logprob length/nonfinite')
    tops = record.get('top', [])
    if len(tops) != n or any(not isinstance(v,list) or len(v)!=2 or not isinstance(v[0],str) or not finite(v[1]) for v in tops):
        invalid.append(label+': top1 logprob length/nonfinite')
    if record.get('completion_tokens') != n:
        invalid.append(label+': completion count')
    if type(record.get('prompt_tokens')) is not int or record['prompt_tokens']<=0:
        invalid.append(label+': prompt count')
    if not finite(record.get('t_start')) or not finite(record.get('t_end')) or record['t_end']<record['t_start']:
        invalid.append(label+': request timestamps')
    if meta is not None:
        if type(record.get('cached_tokens')) is not int or not 0 <= record['cached_tokens'] <= record['prompt_tokens']:
            invalid.append(label+': cached count')
        if record.get('prompt_len') != meta['tokens'] or record.get('answer') != meta['answer']:
            invalid.append(label+': metadata drift')
        match = re.search(r'\d{6}', record.get('text') or '')
        if bool(match and match[0]==meta['answer']) != record.get('answer_ok'):
            invalid.append(label+': answer correctness does not reproduce')


def engagement(run, logs, invalid, expected_step1_hash):
    driver = read_lines(run/'driver.jsonl')
    starts = [r for r in driver if r['event']=='arm_start']
    ends = [r for r in driver if r['event']=='arm_end']
    if [r['arm']for r in starts] != list(ARMS) or [r['arm']for r in ends] != list(ARMS):
        invalid.append('driver: arm order/retries')
    bystart, byend = {r['arm']:r for r in starts}, {r['arm']:r for r in ends}
    if sum(r['event']=='done'for r in driver)!=1 or driver[-1]['event']!='done':
        invalid.append('driver: incomplete terminal receipt')
    gates=[r for r in driver if r['event']=='v2_gate_pass']
    if len(gates)!=1 or gates[0]['proof'].get('verdict')!='PASS' or gates[0]['proof'].get('evidence_sha256')!=expected_step1_hash or gates[0]['epoch']>bystart['v2']['epoch']:
        invalid.append('driver: missing/mismatched step1 gate')
    for index,arm in enumerate(ARMS):
        flush=[r for r in driver if r['event']=='flushed'and r['arm']==arm]
        if len(flush)!=1 or not flush[0]['response'].startswith('Cache flushed.') or flush[0]['epoch']>bystart[arm]['epoch']:
            invalid.append(f'{arm}: cache flush ordering')
        if index and flush[0]['epoch']<byend[ARMS[index-1]]['epoch']:
            invalid.append(f'{arm}: overlapping arm/flush')
        if byend[arm]['rc']!=0 or byend[arm]['epoch']<bystart[arm]['epoch']:
            invalid.append(f'{arm}: arm receipt rc/time')
        ctl=bystart[arm]['control']
        if ctl.get('SGLANG_K31_IDX_R1210')!=('vport2'if arm=='v2'else'') or ctl.get('SGLANG_DSA_PREFILL_H8')!='0':
            invalid.append(f'{arm}: mode control')
    events=[]
    for path in logs:
        for line_number,line in enumerate(path.read_text(errors='replace').splitlines(),1):
            if 'SGLANG_DSA_FUSED_INDEXER_TOPK: build failed, using the unfused path' in line:
                invalid.append(f'{path.name}:{line_number}: fused fallback')
            if '[k31-r1210] ' in line:
                obj=json.loads(line.split('[k31-r1210] ',1)[1]);obj['source']=str(path);obj['line']=line_number;events.append(obj)
    pids={stage:set()for stage in range(8)}; result={}
    for arm in ARMS:
        probe=read_json(run/arm/'eval_pre/tok/probe.json'); first=probe['t_start']; result[arm]={}
        if not bystart[arm]['epoch']<=first<=byend[arm]['epoch']:
            invalid.append(f'{arm}: first request outside arm')
        for evt in events:
            if evt['event']=='REJECTED'and bystart[arm]['epoch']<=evt['utc']<=byend[arm]['epoch']:
                invalid.append(f'{arm}: runtime REJECTED')
        for stage in range(8):
            own=[r for r in events if r.get('arm')==arm and r.get('stage')==stage]
            terminal=[r for r in own if r['event']=='END_ARM']
            if not own or len(terminal)!=1:
                invalid.append(f'{arm}/stage{stage}: missing snapshot/END_ARM')
            early=[]; maximum=0
            for row in own:
                pids[stage].add(row['pid'])
                if row.get('indexer')!=('vport2'if arm=='v2'else'')or row.get('h8')is not False:
                    invalid.append(f'{arm}/stage{stage}: counter mode')
                count=row['counts']['indexer_calls'].get('vport2',0); maximum=max(maximum,count)
                if count>0 and first<=row['utc']<=first+60:early.append(row['utc']-first)
            if arm=='v2'and not early:invalid.append(f'{arm}/stage{stage}: first-minute engagement')
            if arm!='v2'and maximum:invalid.append(f'{arm}/stage{stage}: OFF V2 calls')
            result[arm][str(stage)]=dict(snapshots=len(own),v2_calls_max=maximum,
                first_v2_seconds=min(early)if early else None,
                final_counts=terminal[0]['counts']if terminal else None)
    for stage,values in pids.items():
        if len(values)!=1:invalid.append(f'stage{stage}: PID changed/missing')
    result['pids']={str(k):sorted(v)for k,v in pids.items()}
    result['driver_events']=[r['event']for r in driver]
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--meta',type=Path,required=True);parser.add_argument('--official',type=Path,required=True)
    parser.add_argument('--server-log',type=Path,action='append',required=True)
    parser.add_argument('--step1',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();invalid=[];failures=[];data={}; receipts={};meta=read_json(args.meta)
    registry={p['id']:p for p in meta['list']};expected={p:[r['id']for c in cls for r in meta['list']if r['cls']==c]for p,cls in PASSES.items()}
    if len(registry)!=117 or {c:sum(p['cls']==c for p in registry.values())for c in ('T1','T2','T3','L')}!={'T1':20,'T2':29,'T3':32,'L':36}:
        invalid.append('metadata: registered prompt classes/counts')
    for arm in ARMS:
        path=args.run/arm/'eval_pre/tok';done=read_json(path/'DONE.json');data[arm]={};receipts[arm]={'done':done}
        if done['rc']!=0 or done['skipped']:invalid.append(f'{arm}: incomplete DONE')
        if done['control']['plan']!='three'or done['control']['pad']!=0 or done['control']['extras']or done['control']['passes_only']:
            invalid.append(f'{arm}: client config drift')
        if [r['pass']for r in done['passes']]!=list(PASSES):invalid.append(f'{arm}: unexpected pass/retry')
        for summary in done['passes']:
            name=summary['pass'];conc=32 if name=='L.c'else 1
            if summary['n']!=len(expected[name])or summary['concurrency']!=conc or summary['errors']:
                invalid.append(f'{arm}/{name}: DONE count/concurrency/error')
        probe=read_json(path/'probe.json');validate_record(probe,f'{arm}/probe',invalid)
        for name in PASSES:
            records=read_lines(path/(name+'.jsonl')); data[arm][name]={r['id']:r for r in records}
            if [r['id']for r in records]!=expected[name]:invalid.append(f'{arm}/{name}: IDs/order/duplicates/missing rows')
            for record in records:
                validate_record(record,f'{arm}/{name}/{record["id"]}',invalid,registry[record['id']])
                if name in ('T1','L')and record['cached_tokens']>128:invalid.append(f'{arm}/{name}/{record["id"]}: cold contamination')
            receipts[arm][name]=dict(requests=len(records),answers_right=sum(r['answer_ok']for r in records),
                cached_tokens=sum(r['cached_tokens']for r in records),prompt_tokens=sum(r['prompt_tokens']for r in records),
                full_rehits=sum(r['cached_tokens']>=r['prompt_tokens']-128 for r in records))
    paired={}
    for name in PASSES:
        paired[name]={k:[]for k in ('test','floor','off1','off2')}
        for ident in expected[name]:
            a,v,b=(data[arm][name][ident]for arm in ARMS)
            if len({r['prompt_tokens']for r in (a,v,b)})!=1:invalid.append(f'{name}/{ident}: prompt counts differ')
            x,y,f=pair(v,a,name),pair(v,b,name),pair(a,b,name)
            for which,row in [('off1',x),('off2',y),('floor',f),('test',bracket(x,y))]:paired[name][which].append(row)
    groups={}
    for name,passes in GROUPS.items():
        rows={key:[r for p in passes for r in paired[p][key]]for key in ('test','floor','off1','off2')}
        groups[name]=judge(name,rows,invalid,failures)
    official=read_json(args.official)
    official_metrics=bool(official['groups'])
    comparisons=dict(groups_exact=(groups==official['groups'])if official_metrics else None,
                     per_arm_exact=receipts==official['per_arm'])
    if any(value is False for value in comparisons.values()):invalid.append('official reader differs from independent recomputation')
    step=read_json(args.step1)
    if step['verdict']!='PASS'or step['exact_rows']!=4608:invalid.append('step1 proof absent/failed')
    eng=engagement(args.run,args.server_log,invalid,hashlib.sha256(args.step1.read_bytes()).hexdigest())
    cases=[]
    for name in ('T3','TT.r1','T2'):
        for ident in (('c37.t2',)if name=='T2'else('c12.t3','c34.t3','c37.t2')if name=='TT.r1'else('c12.t3','c34.t3')):
            raw={arm:data[arm][name][ident]for arm in ARMS}
            pairs={label:pair(raw[x],raw[y],name)for label,x,y in [('v2_vs_off1','v2','off1'),('v2_vs_off2','v2','off2'),('off1_vs_off2','off1','off2')]}
            cases.append(dict(**{'pass':name},id=ident,arms=raw,pairs=pairs))
    cases_exact = True
    for observed in official['cases']:
        own=next(c for c in cases if (c['pass'],c['id'])==(observed['pass'],observed['id']))
        for arm,record in own['arms'].items():
            compact={k:record[k]for k in ('prompt_tokens','cached_tokens','completion_tokens','answer','answer_ok','text')}
            compact.update(tokens_1_2=record['tokens'][:2],chosen_logprobs_1_2=record['logprobs'][:2],top1_1_2=record['top'][:2])
            cases_exact &= compact==observed['arms'][arm]
        for label,row in own['pairs'].items():
            compact={k:row[k]for k in ('d1','d2','mad','first_same','same_prefix','identical')}
            compact['first_different_token_1based']=None if row['identical']else row['same_prefix']+1
            cases_exact &= compact==observed['pairs'][label]
    comparisons['named_cases_exact']=(cases_exact and len(official['cases'])==4)if official_metrics else None
    comparisons['failure_keys_exact']=(set(failures)=={f.split(':',1)[0]for f in official['failures']})if official_metrics else None
    if comparisons['named_cases_exact']is False or comparisons['failure_keys_exact']is False:
        invalid.append('official named cases or failure keys differ from independent recomputation')
    result=dict(verdict='INVALID'if invalid else'FAIL'if failures else'PASS',invalid=invalid,failures=failures,
                official_comparison=comparisons,groups=groups,per_arm=receipts,engagement=eng,cases=cases,
                metrics_scope='Diagnostic only; cannot override invalid engagement or the official NO READ.'if invalid else'Frozen registered metrics.',
                official_verdict=official['verdict'],official_invalid=official['invalid'],
                source=dict(run=str(args.run),meta=str(args.meta),official=str(args.official),step1=str(args.step1)))
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k]for k in ('verdict','invalid','failures','official_comparison')},indent=2))


if __name__=='__main__':main()
