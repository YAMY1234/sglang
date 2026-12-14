#!/usr/bin/env python3
"""Render the full-window c1024 and S21R engine measures from their reduced JSON."""
import argparse
import json
from pathlib import Path
import sys


def format_values(values,decimals):
    return ' / '.join('unavailable' if v is None else f'{v:.{decimals}f}' for v in values)


def getmetrics(data,key):
    d = data['windows'][key]
    dec = [d['decode'].get(str(i),{}) for i in range(4)]
    pre = [d['prefill'].get(str(i),{}) for i in range(2)]
    pp0=[next((r for r in d['forwards'].values() if r['pp']==0 and r['worker']==i),{}) for i in range(2)]
    total=sum(r.get('sampled_dp_minutes',0) for r in dec)
    full=sum(r.get('full_dp_minutes',0) for r in dec)
    rows={}
    rows['D Mamba slots full, mean sampled wall % by DP'] = format_values([r.get('mamba_slot_full_wall_pct') for r in dec],2)
    rows['D full DP-minutes / observed DP-minutes'] = f'{full}/{total} ({full*100/total:.2f}%)' if total else 'unavailable'
    for name,f,n in [('D running requests by DP, time-weighted','mean_running_time_weighted',2),
                     ('D wall ms per decode step by DP','wall_ms_per_decode_step',3),
                     ('D accepted tokens per proposal step by DP','accept_len_weighted',3)]:
        rows[name]=format_values([r.get(f) for r in dec],n)
    for name,f in [('Stage-1 queue, requests per scheduler pass P0/P1','requests_per_pass'),
                   ('Stage-1 scheduler passes with a nonempty queue, % P0/P1','nonempty_pass_pct')]:
        rows[name]=format_values([r.get(f) for r in pre],2)
    for name,f in [('Stage-1 queue, requests per forward P0/P1','queue_mean'),
                   ('PP0 CUDA-event forward duty, % P0/P1','duty_pct')]:
        rows[name]=format_values([r.get(f) for r in pp0],2)
    return rows


def table(a,b,key):
    hist,new=getmetrics(a,key),getmetrics(b,key)
    print(f'| Engine measurement, T0+{key.replace("-","–")} s | S21R c960 | Hecate c1024 |')
    print('|---|---:|---:|')
    for label,left in hist.items():print(f'| {label} | {left} | {new[label]} |')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s21r',type=Path); p.add_argument('c1024',type=Path);p.add_argument('--window',default='0-3600')
    a=p.parse_args()
    table(json.loads(a.s21r.read_text()),json.loads(a.c1024.read_text()),a.window)
