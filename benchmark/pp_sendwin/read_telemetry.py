#!/usr/bin/env python3
"""Reduce existing PP send-window facts logs without transferring raw telemetry.

UTC date lines timestamp each following host-memory/GPU snapshot. Each field is
summarized over observed samples, not time interpolated. No fixed-clock or
between-sample power assumption is made.
"""
import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import json
import math
from pathlib import Path
import re
import statistics
import time

GPU_FIELDS = ('memory_used_mib','memory_free_mib','power_draw_w','power_limit_w','sm_clock_mhz','gpu_utilization_pct')
STAMP = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z$')
VALUE = re.compile(r'^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:MiB|W|MHz|%)?\s*$')
MEM = re.compile(r'^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapCached):\s+(\d+)\s+kB$')


def number(text):
    match=VALUE.fullmatch(str(text))
    if not match:return None
    value=float(match[1])
    return value if math.isfinite(value) else None


def stats(values):
    return dict(n=len(values),min=min(values) if values else None,
                median=statistics.median(values) if values else None,max=max(values) if values else None)


class Samples:
    def __init__(self):
        self.times=[];self.values=defaultdict(list);self.sources={}

    def add(self,epoch,values,path,line):
        self.times.append(epoch)
        for key,value in values.items():
            if value is not None:self.values[key].append(value)
        source=self.sources.setdefault(str(path),dict(rows=0,first_line=line,last_line=line))
        source['rows']+=1;source['last_line']=line

    def result(self,start,end,fields):
        times=sorted(set(self.times));gaps=[b-a for a,b in zip(times,times[1:])]
        return dict(samples=len(self.times),timestamp_count=len(times),
            first_epoch=times[0] if times else None,last_epoch=times[-1] if times else None,
            observed_span_s=times[-1]-times[0] if times else None,
            leading_unsampled_s=times[0]-start if times else None,
            trailing_unsampled_s=end-times[-1] if times else None,sample_gap_s=stats(gaps),
            fields={key:stats(self.values[key]) for key in fields},
            sources=[dict(path=p,**v) for p,v in sorted(self.sources.items())])


def read(logs,manifest=None,as_of=None):
    logs=Path(logs);manifest=Path(manifest) if manifest else logs/'pp-sendwin-windows.json'
    as_of=time.time() if as_of is None else as_of
    try:plan=json.loads(manifest.read_text())
    except (OSError,ValueError) as exc:
        return dict(status='manifest_unavailable',manifest=str(manifest),error=str(exc),windows=[],sources=[])
    if not isinstance(plan,dict):
        return dict(status='manifest_invalid',manifest=str(manifest),windows=[],sources=[])
    windows=[];rejected=[]
    for index,item in enumerate(plan.get('windows') or []):
        if not isinstance(item,dict):rejected.append(dict(index=index,reason='window not an object'));continue
        start,end=number(item.get('start')),number(item.get('end'));name=item.get('name',item.get('arm'))
        if start is None or end is None or end<=start or not name:
            rejected.append(dict(index=index,reason='missing or invalid name/start/end'));continue
        windows.append(dict(name=name,start=start,end=end,observed_end=max(start,min(end,as_of)),
            status='not_started' if as_of<=start else 'complete' if as_of>=end else 'partial',
            nodes={}))
    source_info=[];identities={}
    for path in sorted(logs.rglob('service_pp-sendwin-facts-*.out')):
        file_match=re.fullmatch(r'service_pp-sendwin-facts-(prefill|decode)_(.+)\.out',path.name)
        role=file_match[1] if file_match else 'unknown'
        node=file_match[2] if file_match else path.stem
        filename_node=node;pending_node=False;epoch=None;counts=Counter();last_line=0
        with path.open(errors='replace') as stream:
            for last_line,raw in enumerate(stream,1):
                line=raw.strip()
                if line=='GBRIG_FACTS_START':pending_node=True;epoch=None;continue
                if pending_node and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',line):
                    node=line;pending_node=False;continue
                if STAMP.fullmatch(line):
                    epoch=dt.datetime.fromisoformat(line.replace('Z','+00:00')).timestamp()
                    counts['timestamp_lines']+=1;continue
                memory=MEM.fullmatch(line)
                if memory and epoch is not None:
                    for w in windows:
                        if not w['start']<=epoch<w['observed_end']:continue
                        entry=w['nodes'].setdefault(node,dict(role=role,gpus={},host_memory={}))
                        entry['host_memory'].setdefault(memory[1],Samples()).add(epoch,{memory[1]:int(memory[2])},path,last_line)
                    counts['timed_memory_rows']+=1;continue
                if ',' not in line:continue
                fields=next(csv.reader([line],skipinitialspace=True))
                if not fields or not fields[0].strip().isdigit():continue
                gpu=fields[0].strip()
                if len(fields)==6 and fields[1].startswith('GPU-'):
                    identities.setdefault(node,{})[gpu]=dict(uuid=fields[1],name=fields[2],
                        memory_total_mib=number(fields[3]),boot_power_limit_w=number(fields[4]),
                        boot_sm_clock_mhz=number(fields[5]),source=str(path),line=last_line)
                    continue
                if len(fields)!=7:counts['malformed_gpu_rows']+=1;continue
                if epoch is None:counts['untimed_gpu_rows']+=1;continue
                counts['timed_gpu_rows']+=1
                values={key:number(value) for key,value in zip(GPU_FIELDS,fields[1:])}
                counts['missing_gpu_values']+=sum(value is None for value in values.values())
                for w in windows:
                    if not w['start']<=epoch<w['observed_end']:continue
                    entry=w['nodes'].setdefault(node,dict(role=role,gpus={},host_memory={}))
                    entry['gpus'].setdefault(gpu,Samples()).add(epoch,values,path,last_line)
        source_info.append(dict(path=str(path),bytes=path.stat().st_size,lines=last_line,
            node=node,filename_node=filename_node,hostname_matches_filename=node==filename_node,
            role=role,counts=dict(counts)))
    for w in windows:
        for node,entry in w['nodes'].items():
            entry['gpus']={gpu:dict(sample.result(w['start'],w['observed_end'],GPU_FIELDS),
                                   identity=identities.get(node,{}).get(gpu))
                           for gpu,sample in sorted(entry['gpus'].items(),key=lambda pair:int(pair[0]))}
            entry['host_memory_kib']={key:sample.result(w['start'],w['observed_end'],[key])
                                      for key,sample in sorted(entry.pop('host_memory').items())}
        if w['status']=='not_started':w['nodes']=None
    return dict(status='read',manifest=str(manifest),manifest_status=plan.get('status'),as_of=as_of,
        windows=windows,sources=source_info,rejected_manifest_windows=rejected,
        classification='measured point samples and arithmetic on their timestamps',
        methodology={
            'boundaries':'Manifest epoch windows [start,end), clipped at as_of; future samples/windows never credited.',
            'clock':'UTC date line immediately before proc-memory and nvidia-smi polling; query latency is not separately measured.',
            'coverage':'observed_span_s is last-minus-first sample timestamp, not proof of continuous observation; sample_gap_s and leading/trailing unsampled times expose holes.',
            'statistics':'Unweighted observed-sample min/median/max; missing N/A fields remain null with per-field n. No fixed clock/power assumption or interpolation.',
            'identities':'UUID and GPU model come from untimed boot inventory, never mixed into timed arm statistics.',
            'memory':'proc/meminfo kB values are KiB; GPU memory is nvidia-smi MiB.',
        })


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--logs',type=Path,required=True)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--as-of',type=float)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    result=json.dumps(read(args.logs,args.manifest,args.as_of),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    if args.output:args.output.write_text(result)
    else:print(result,end='')


if __name__=='__main__':main()
