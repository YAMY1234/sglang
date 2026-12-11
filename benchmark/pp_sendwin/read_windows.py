#!/usr/bin/env python3
"""Read PP send-window arms where large logs live; write only a small summary.

Boundaries are manifest epoch seconds, half open [start,end). PP CSV times are
launch-wall timestamps; GPU spans are asynchronous event observations. Client
TTFT is a start cohort; output-token rate credits successful request completions.
No source file is modified and no raw request content enters the output.
"""
import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import time

PP_FIELDS = (
    'fwd_ms', 'gap_cpu_ms', 'gap_dep_ms', 'new_tokens', 'cached_tokens',
    'queue_len', 'formation_new_tokens', 'launch_queue_len', 'batch_requests',
    'microbatch_cap', 'cap_hit', 'send_commit_ms', 'gate_ready_ms', 'gate_slot_ms',
    'gate_queue_ms', 'gate_enqueue_ms', 'gate_wake_ms', 'gate_wait_ms', 'gate_wait_n',
)
GATE_FIELDS = tuple(k for k in PP_FIELDS if k.startswith('gate_') and k.endswith('_ms'))


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    x = (len(values)-1)*fraction
    lo = int(x)
    return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(x-lo)


def ratio(a, b):
    return a/b if a is not None and b is not None and b > 0 else None


def summary(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), median=statistics.median(values) if values else None,
                min=min(values) if values else None, max=max(values) if values else None)


def metric(record, key):
    metrics = record.get('metrics') or {}
    obj = metrics.get(key) if isinstance(metrics,dict) else None
    return number(obj.get('value')) if isinstance(obj,dict) else number(obj)


def ttft_ms(record):
    metrics = record.get('metrics') or {}
    obj = metrics.get('time_to_first_token') if isinstance(metrics,dict) else None
    value = metric(record, 'time_to_first_token')
    unit = obj.get('unit', 'ms') if isinstance(obj,dict) else 'ms'
    scale = {'ms':1,'milliseconds':1,'s':1000,'seconds':1000,
             'us':.001,'microseconds':.001,'ns':.000001,'nanoseconds':.000001}.get(unit)
    return value*scale if value is not None and value >= 0 and scale is not None else None


def truth(value):
    return value not in (None,False,0,'0','','false','False',{},[])


class Lines:
    def __init__(self):
        self.data = {}

    def add(self, path, line):
        item = self.data.setdefault(str(path), dict(rows=0, first_line=line,last_line=line))
        item['rows'] += 1
        item['first_line'] = min(item['first_line'],line)
        item['last_line'] = max(item['last_line'],line)

    def result(self):
        return [dict(path=p, **v) for p,v in sorted(self.data.items())]


class PP:
    def __init__(self):
        self.n = 0
        self.sums = Counter()
        self.counts = Counter()
        self.lines = Lines()
        self.first = self.last = None
        self.arm_mismatches = 0
        self.cap_values = set()

    def add(self, row, path, line):
        self.n += 1
        self.lines.add(path,line)
        wall = float(row['wall_s'])
        self.first = wall if self.first is None else min(self.first,wall)
        self.last = wall if self.last is None else max(self.last,wall)
        for key in PP_FIELDS:
            value = number(row.get(key))
            # -1 means a GPU gap was not available (first forward), not negative idle.
            if value is not None and value >= 0:
                self.sums[key] += value
                self.counts[key] += 1
                if key == 'microbatch_cap': self.cap_values.add(value)

    def total(self,key):
        return self.sums[key] if self.n and self.counts[key] == self.n else None

    def mean(self,key):
        return ratio(self.sums[key],self.counts[key])

    def result(self,span):
        fwd = self.total('fwd_ms')
        gaps = self.total('gap_cpu_ms'),self.total('gap_dep_ms')
        period = fwd+sum(gaps) if fwd is not None and all(v is not None for v in gaps) else None
        result = dict(forwards=self.n, forwards_s=ratio(self.n,span) if self.n else None,
            new_tokens=self.total('new_tokens'),new_tokens_s=ratio(self.total('new_tokens'),span),
            new_tokens_per_forward=self.mean('new_tokens'),
            forward_ms_per_forward=self.mean('fwd_ms'),
            gpu_gap_cpu_ms_per_forward=self.mean('gap_cpu_ms'),
            gpu_gap_dependency_ms_per_forward=self.mean('gap_dep_ms'),
            forward_duty=ratio(fwd,period),wall_busy_fraction=ratio(fwd,span*1000),
            formation_queue_mean=self.mean('queue_len'),launch_queue_mean=self.mean('launch_queue_len'),
            formation_new_tokens_mean=self.mean('formation_new_tokens'),launch_new_tokens_mean=self.mean('new_tokens'),
            batch_requests_mean=self.mean('batch_requests'),microbatch_caps=sorted(self.cap_values),
            cap_hit_forwards=self.total('cap_hit'),cap_hit_fraction=self.mean('cap_hit'),
            send_commit_ms_per_forward=self.mean('send_commit_ms'),
            gate_ms_per_forward={k:self.mean(k) for k in GATE_FIELDS},
            gate_waits_per_forward=self.mean('gate_wait_n'),
            field_rows={k:self.counts[k] for k in PP_FIELDS},
            first_launch_epoch=self.first,last_launch_epoch=self.last,
            rejected_arm_rows=self.arm_mismatches,sources=self.lines.result())
        return result


class Client:
    def __init__(self):
        self.starts = Counter()
        self.ends = Counter()
        self.ttft = []
        self.out = 0
        self.output_n = 0
        self.start_lines,self.end_lines = Lines(),Lines()

    def add(self,row,path,line,start_selected,end_selected,as_of):
        md = row.get('metadata') or {}
        error,cancel = truth(row.get('error')),truth(md.get('was_cancelled'))
        success = not error and not cancel
        for selected,counts,lines in ((start_selected,self.starts,self.start_lines),(end_selected,self.ends,self.end_lines)):
            if not selected: continue
            counts['records'] += 1
            counts['errors'] += error
            counts['cancelled'] += cancel
            counts['successful'] += success
            counts['cancel_flag_missing'] += 'was_cancelled' not in md
            lines.add(path,line)
        if start_selected and success:
            tt = ttft_ms(row)
            if tt is not None and float(md['request_start_ns'])/1e9 + tt/1000 <= as_of:
                self.ttft.append(tt)
        if end_selected and success:
            out = metric(row,'output_sequence_length')
            if out is not None and out >= 0:
                self.out += out
                self.output_n += 1

    def result(self,span,available):
        if not available: return None
        completed = self.ends['successful']
        total = self.out if completed and self.output_n == completed else None
        return dict(start_cohort=dict(records=self.starts['records'],successful=self.starts['successful'],
                errors=self.starts['errors'],cancelled=self.starts['cancelled'],
                cancel_flag_missing=self.starts['cancel_flag_missing'],ttft_n=len(self.ttft),
                ttft_missing=self.starts['successful']-len(self.ttft),
                ttft_p50_ms=quantile(self.ttft,.5),ttft_p90_ms=quantile(self.ttft,.9),sources=self.start_lines.result()),
            completion_cohort=dict(records=self.ends['records'],successful=completed,errors=self.ends['errors'],
                cancelled=self.ends['cancelled'],cancel_flag_missing=self.ends['cancel_flag_missing'],
                output_records=self.output_n,output_missing=completed-self.output_n,
                output_tokens=total,known_output_tokens=self.out if self.output_n else None,
                client_completed_output_tokens_s=ratio(total,span),sources=self.end_lines.result()),
            d_rate_kind='client successful-completion output-token proxy; not native decode generation rate')


class Window:
    def __init__(self,name,arm,start,end,as_of):
        self.name,self.arm,self.start,self.end = name,arm,start,end
        self.observed_end = max(start,min(end,as_of))
        self.span = self.observed_end-start
        self.state = 'not_started' if as_of <= start else 'complete' if as_of >= end else 'partial'
        self.pp = defaultdict(PP)
        self.client = Client()

    def contains(self,wall):
        return wall is not None and self.start <= wall < self.observed_end

    def result(self,client_available):
        return dict(name=self.name,arm=self.arm,start=self.start,end=self.end,observed_end=self.observed_end,
            duration_s=self.span,planned_duration_s=self.end-self.start,status=self.state,
            prefill={str(k):v.result(self.span) for k,v in sorted(self.pp.items())} if self.span else None,
            client=self.client.result(self.span,client_available) if self.span else None)


def build_windows(manifest,as_of,arms=None,baseline_only=False):
    main, all_windows, rejected = [],[],[]
    for index,item in enumerate(manifest.get('windows') or []):
        if not isinstance(item,dict):
            rejected.append(dict(index=index,reason='window is not an object')); continue
        name = item.get('name',item.get('arm'))
        arm = item.get('arm',name)
        if arms and name not in arms: continue
        if baseline_only and name != 'A1': continue
        start,end = number(item.get('start')),number(item.get('end'))
        if not name or not arm or start is None or end is None or end <= start:
            rejected.append(dict(index=index,reason='missing name/start/end or invalid interval')); continue
        window = Window(name,arm,start,end,as_of)
        blocks = [Window(f'{name}.block{i+1}',arm,start+i*200,min(end,start+(i+1)*200),as_of)
                  for i in range(3) if start+i*200 < end]
        main.append((window,blocks)); all_windows.extend([window,*blocks])
    return main,all_windows,rejected


def read_pp(logs,windows,as_of):
    sources=[]
    for path in sorted(logs.rglob('fwd-pp*-*.csv')):
        match=re.search(r'fwd-pp(\d+)-\d+\.csv$',path.name)
        if not match: continue
        stage=int(match[1]); counts=Counter(); last_line=1
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            columns=reader.fieldnames
            last_line=1 if columns is not None else 0
            for last_line,row in enumerate(reader,2):
                counts['rows']+=1
                wall=number(row.get('wall_s'))
                if wall is None: counts['invalid_wall']+=1; continue
                if wall >= as_of: counts['future_rows']+=1; continue
                for w in windows:
                    if not w.contains(wall): continue
                    if stage==0 and row.get('arm') != w.arm:
                        w.pp[stage].arm_mismatches+=1; continue
                    w.pp[stage].add(row,path,last_line)
        sources.append(dict(path=str(path),bytes=path.stat().st_size,lines=last_line,stage=stage,
                            columns=columns,counts=dict(counts)))
    return sources


def read_client(logs,windows,as_of,paths=None):
    sources=[]
    if paths is None:
        paths=sorted(logs.rglob('profile_export.jsonl'))
        # A compressed/uncompressed duplicate is not two independent clients.
        paths += [p for p in sorted(logs.rglob('profile_export.jsonl.gz')) if not p.with_suffix('').exists()]
    for path in paths:
        path=Path(path); counts=Counter(); phases=Counter(); outcomes=defaultdict(Counter); last_line=0
        first_start=last_end=None
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as stream:
            for last_line,text in enumerate(stream,1):
                counts['rows']+=1
                try: row=json.loads(text)
                except ValueError: counts['malformed_json']+=1; continue
                if not isinstance(row,dict): counts['malformed_object']+=1; continue
                md=row.get('metadata') or {}
                if not isinstance(md,dict): counts['malformed_metadata']+=1; continue
                phase=md.get('benchmark_phase','unknown'); phases[str(phase)]+=1
                s,e=number(md.get('request_start_ns')),number(md.get('request_end_ns'))
                s=s/1e9 if s is not None else None
                e=e/1e9 if e is not None else None
                if phase == 'profiling':
                    if s is not None: first_start=s if first_start is None else min(first_start,s)
                    if e is not None: last_end=e if last_end is None else max(last_end,e)
                if s is not None and e is not None and e < s:
                    counts['negative_lifetime']+=1; continue
                if (s is not None and s >= as_of) or (e is not None and e > as_of):
                    counts['future_records']+=1; continue
                error,cancel=truth(row.get('error')),truth(md.get('was_cancelled'))
                outcome=outcomes[str(phase)]
                outcome['records']+=1
                outcome['successful']+=not error and not cancel
                outcome['errors']+=error
                outcome['cancelled']+=cancel
                outcome['noncancelled']+=not cancel
                if phase != 'profiling': continue
                if s is None: counts['missing_start']+=1
                if e is None: counts['missing_end']+=1
                for w in windows:
                    w.client.add(row,path,last_line,w.contains(s),w.contains(e),as_of)
        sources.append(dict(path=str(path),bytes=path.stat().st_size,lines=last_line,counts=dict(counts),
                            phases=dict(phases),exported_outcomes_by_phase={k:dict(v) for k,v in outcomes.items()},
                            first_start_epoch=first_start,last_end_epoch=last_end))
    return sources


def read_phase_summaries(logs):
    """Whole-phase credit totals; omitted cancellations have no arm timestamps."""
    path=logs/'benchmark.out'
    pattern=re.compile(r'Phase (?P<name>\S+) \((?P<kind>warmup|profiling)\) complete \| '
        r'completed=(?P<completed>[\d,]+), cancelled=(?P<cancelled>[\d,]+), errors=(?P<errors>[\d,]+)'
        r'.*?\| elapsed=(?P<elapsed>[\d.]+)s')
    rows=[];last_line=0
    if path.exists():
        with path.open(errors='replace') as stream:
            for last_line,line in enumerate(stream,1):
                match=pattern.search(line)
                if not match: continue
                completed,errors,cancelled=(int(match[k].replace(',','')) for k in ('completed','errors','cancelled'))
                rows.append(dict(phase_name=match['name'],phase_kind=match['kind'],
                    completed=completed,successful=completed-errors,failed=errors,cancelled=cancelled,
                    elapsed_s=float(match['elapsed']),grace_period_timeout='grace_period_timeout=True' in line,
                    source=dict(path=str(path),line=last_line,raw=line.rstrip('\n'))))
    return dict(scope='Whole-phase credit totals from benchmark.out; not arm cohorts and not clipped to as_of.',
        status='observed' if rows else 'not_observed',phases=rows,
        source=dict(path=str(path),lines=last_line,bytes=path.stat().st_size if path.exists() else None),
        completed_semantics='AIPerf completed includes successes and errors, excludes cancelled; successful = completed - errors.')


def export_coverage(client_sources,phase_summaries):
    exported=defaultdict(Counter)
    for source in client_sources:
        for phase,counts in source['exported_outcomes_by_phase'].items(): exported[phase].update(counts)
    official=defaultdict(list)
    for phase in phase_summaries['phases']: official[phase['phase_kind']].append(phase)
    result={}
    for phase in sorted(exported.keys() | official.keys()):
        counts=dict(exported[phase]) if phase in exported else None
        complete=official[phase][0] if len(official[phase])==1 else None
        result[phase]=dict(exported=counts,official_summary_count=len(official[phase]),
            official_completed=complete['completed'] if complete else None,
            official_cancelled=complete['cancelled'] if complete else None,
            noncancelled_export_fraction=ratio(counts.get('noncancelled',0),complete['completed']) if counts and complete else None,
            all_outcome_export_fraction=ratio(counts.get('records',0),complete['completed']+complete['cancelled']) if counts and complete else None,
            cancelled_not_represented=complete['cancelled']-counts.get('cancelled',0) if counts and complete else None)
    return dict(status='exports_present' if client_sources else 'exports_unavailable',by_phase=result,
        qualification='Arm errors/cancelled count exported records only. In-flight cancellations can be absent from JSONL; whole-phase credit totals remain separate. Start-cohort TTFT is completion/export-censored until drain. Live records can lag buffered export; whole-phase totals may be recorded after as_of. No missing record is assigned to an arm.',
        fraction_scope='Fractions compare all supplied exports through as_of with a single completed phase of that kind; null if no unique phase summary or export. Counts are not inferred from fractions.')



def read_native_rates(logs, windows, as_of, timezone_offset):
    """Optional trailing-log-rate integration, explicitly estimated, not totals."""
    if timezone_offset is None:
        return [], {}
    stamp = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?) (.*?)\]")
    rate = re.compile(r"gen throughput \(token/s\):\s*([0-9.eE+-]+)")
    streams, sources = defaultdict(list), []
    zone = dt.timezone(dt.timedelta(hours=timezone_offset))
    for path in sorted(logs.rglob('*decode_w*.out')):
        n = matched = 0
        with path.open(errors='replace') as stream:
            for n,line in enumerate(stream,1):
                if 'Decode batch,' not in line: continue
                m,r = stamp.search(line),rate.search(line)
                if not m or not r: continue
                try: wall=dt.datetime.fromisoformat(m[1]).replace(tzinfo=zone).timestamp()
                except ValueError: continue
                value=number(r[1])
                ranks=dict((k,int(v)) for k,v in re.findall(r'\b(DP|TP|EP)(\d+)\b',m[2]))
                if value is None or wall>as_of: continue
                streams[(ranks.get('DP',0),ranks.get('TP',0))].append((wall,value,str(path),n))
                matched+=1
        sources.append(dict(path=str(path),lines=n,matched_rate_lines=matched,bytes=path.stat().st_size))
    # Only the smallest logged TP representative per DP contributes; TP logs
    # can be replicas of the same generated tokens.
    chosen={dp:min(tp for d,tp in streams if d==dp) for dp,tp in streams}
    result={}
    for w in windows:
        by_dp={}
        for dp,tp in sorted(chosen.items()):
            rows=sorted(streams[(dp,tp)])
            area=covered=0.; lines=Lines(); intervals=0
            for previous,current in zip(rows,rows[1:]):
                t0=previous[0];t1,value,path,line=current
                if t1<=t0: continue
                overlap=max(0.,min(t1,w.observed_end)-max(t0,w.start))
                if not overlap: continue
                area+=value*overlap;covered+=overlap;intervals+=1;lines.add(path,line)
            by_dp[str(dp)]=dict(tp=tp,covered_seconds=covered,
                coverage_fraction=ratio(covered,w.span),estimated_logged_tokens=area if covered else None,
                mean_logged_tokens_s=ratio(area,covered),intervals=intervals,sources=lines.result())
        values=[v['mean_logged_tokens_s'] for v in by_dp.values()]
        all_dp = set(chosen)=={0,1}
        observed_rate = sum(values) if values and all(v is not None for v in values) else None
        result[w.name]=dict(kind='estimated trailing-log rate; not native cumulative token totals',
            naive_timestamp_utc_offset_hours=timezone_offset,dp_streams=by_dp,
            expected_dp_streams=2,observed_dp_streams=sorted(chosen),all_expected_dp_streams_seen=all_dp,
            sum_logged_tokens_s=observed_rate if all_dp else None,observed_streams_sum_tokens_s=observed_rate,
            caveat='Each logged rate is applied over its preceding log interval and clipped at edges. Missing tail coverage is reported; no timezone is inferred.')
    return sources,result


def flatten_numbers(obj,prefix=''):
    out={}
    if isinstance(obj,dict):
        for key,value in obj.items():
            if key in ('sources','field_rows','microbatch_caps'): continue
            out.update(flatten_numbers(value,prefix+'.'+key if prefix else key))
    elif isinstance(obj,(int,float)) and not isinstance(obj,bool): out[prefix]=obj
    return out


def arm_comparison(arms):
    indexed={w['name']:w for w in arms}
    values={name:((w.get('prefill') or {}).get('0') or {}).get('new_tokens_s') for name,w in indexed.items()}
    a1,a2,b=(values.get(k) for k in ('A1','A2','B'))
    complete=all(indexed.get(k,{}).get('status')=='complete' for k in ('A1','A2'))
    base=(a1+a2)/2 if complete and a1 is not None and a2 is not None else None
    spread=abs(a2-a1)/base*100 if base else None
    gain=(b/base-1)*100 if base and b is not None and indexed.get('B',{}).get('status')=='complete' else None
    return dict(metric='PP0 new_tokens_s',A1=a1,B=b,A2=a2,A_reference_mean=base,
        AA_spread_pct=spread,B_gain_vs_A_mean_pct=gain,
        B_vs_A1_pct=(b/a1-1)*100 if gain is not None and a1 else None,
        B_vs_A2_pct=(b/a2-1)*100 if gain is not None and a2 else None,
        classification='tied' if gain is not None and abs(gain)<=spread else 'above_AA_spread' if gain is not None and gain>0 else 'below_AA_spread' if gain is not None else 'incomplete',
        caveat='Only A1/A2 establish return-arm spread. Three 200s subwindows characterize within-arm variation; they are not three independent B trials.')


def read(logs,manifest_path=None,as_of=None,arms=None,baseline_only=False,client_paths=None,decode_timezone_offset=None):
    logs=Path(logs); as_of=time.time() if as_of is None else as_of
    manifest_path=Path(manifest_path) if manifest_path else logs/'pp-sendwin-windows.json'
    try: manifest=json.loads(manifest_path.read_text())
    except (OSError,ValueError) as exc:
        return dict(status='manifest_unavailable',as_of=as_of,manifest=str(manifest_path),error=str(exc),windows=[],sources={})
    if not isinstance(manifest,dict):
        return dict(status='manifest_invalid',as_of=as_of,manifest=str(manifest_path),windows=[],sources={})
    main,windows,rejected=build_windows(manifest,as_of,arms,baseline_only)
    pp_sources=read_pp(logs,windows,as_of)
    client_sources=read_client(logs,windows,as_of,client_paths)
    phase_summaries=read_phase_summaries(logs)
    native_sources,native=read_native_rates(logs,windows,as_of,decode_timezone_offset)
    results=[]
    for w,blocks in main:
        obj=w.result(bool(client_sources)); obj['blocks']=[block.result(bool(client_sources)) for block in blocks]
        obj['native_decode_logged_rate']=native.get(w.name)
        for block in obj['blocks']: block['native_decode_logged_rate']=native.get(block['name'])
        complete=[b for b in obj['blocks'] if b['status']=='complete' and b['planned_duration_s']==200]
        flats=[flatten_numbers({k:b[k] for k in ('prefill','client')}) for b in complete]
        keys=sorted(set().union(*(set(x) for x in flats))) if flats else []
        obj['three_200s_blocks']={key:summary([f.get(key) for f in flats]) for key in keys}
        obj['block_summary_status']='complete' if len(complete)==3 else 'partial_or_unavailable'
        obj['native_decode_tokens_s']=None
        obj['native_decode_status']='No native cumulative generation-token counter is present in the supplied CSV/client sources; client completion rate is a separate proxy.'
        results.append(obj)
    a1=next((w for w in results if w['name']=='A1'),None)
    p0=((a1 or {}).get('prefill') or {}).get('0') or {}
    gate=p0.get('send_commit_ms_per_forward')
    ready=((a1 or {}).get('status')=='complete' and (a1 or {}).get('duration_s',0)>=600
           and p0.get('forwards',0)>0 and gate is not None
           and (p0.get('field_rows') or {}).get('send_commit_ms')==p0.get('forwards'))
    components=p0.get('gate_ms_per_forward') or {}
    known={k:v for k,v in components.items() if v is not None and k!='gate_wait_ms'}
    return dict(status='read',classification='measured source reductions; no inferred clock shifts',as_of=as_of,
        manifest=str(manifest_path),manifest_status=manifest.get('status'),conditions=manifest.get('conditions'),
        marker_uncertainty_seconds=manifest.get('marker_uncertainty_seconds'),
        baseline_gate=dict(status='evaluated' if ready else 'incomplete',reproduced=gate>=5 if ready else None,
            threshold_ms=5,send_commit_ms_per_forward=gate,gate_ms_per_forward=components,
            largest_gate_component=max(known,key=known.get) if known else None),
        windows=results,comparison=arm_comparison(results),rejected_manifest_windows=rejected,
        official_client_phase_totals=phase_summaries,client_export_coverage=export_coverage(client_sources,phase_summaries),
        probe_exact=manifest.get('probe_exact'),sources=dict(prefill=pp_sources,client=client_sources,native_decode_logs=native_sources),
        methodology={
            'boundaries':'Manifest epoch seconds; [start,end), clipped to as_of. Future windows and future-timestamped records are never credited.',
            'prefill':'Count each stage separately; PP0 is useful new-token rate, never sum the same tokens over all PP stages. Stage 0 requires matching arm; other stages use window timestamps because their control label remains boot.',
            'duty':'sum(fwd_ms)/(sum(fwd_ms)+sum(gap_cpu_ms)+sum(gap_dep_ms)); null if any required gap is unavailable. wall_busy=sum(fwd_ms)/(observed window seconds*1000). Events are selected by launch wall time, so boundaries can shift by a forward span.',
            'client':'TTFT p50/p90 linear interpolation in successful start cohort; output tokens credit successful end cohort. Errors and cancelled count exported records only and can overlap. Whole-phase credit cancellations are separate because omitted records have no cohort timestamps. Missing metrics yield null, with observed-value counts.',
            'partial':'Partial rates divide by elapsed observed span and are labelled partial; completion-export delay can undercount current live windows. Start-cohort TTFT can remain incomplete until request drain.',
            'normalization':'No GPU-count normalization, clock correction, workload reweighting or warmup inference.',
        })


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--logs',type=Path,required=True)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--as-of',type=float)
    ap.add_argument('--arm',action='append')
    ap.add_argument('--baseline-only',action='store_true')
    ap.add_argument('--client',type=Path,action='append',help='Explicit client exports; otherwise discover under logs')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--decode-log-tz-offset',type=float,help='Explicit UTC offset of naive native decode log timestamps; enables separate estimated logged-rate integration')
    args=ap.parse_args()
    obj=read(args.logs,args.manifest,args.as_of,args.arm,args.baseline_only,args.client,args.decode_log_tz_offset)
    text=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    if args.output: args.output.write_text(text)
    else: print(text,end='')


if __name__=='__main__': main()
