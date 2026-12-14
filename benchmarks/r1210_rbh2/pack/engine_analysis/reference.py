#!/usr/bin/env python3
"""Convert the archived S21R reducers into the fields printed for c1024."""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def reference(archive,cadence):
    d, p, diag = [read(archive / filename) for filename in
                  ('decode-S21R.json','prefill-S21R.json','prefill-diag-S21R.json')]
    count=read(cadence)
    windows={}
    for win,dp_values in count['windows'].items():
        edges=list(map(int,win.split('-')))
        grouped={'decode':{},'prefill':{},'forwards':{}}
        for dp,v in dp_values.items():
            records=d['dps'][dp]
            z=next(r for r in records['windows'] if r['window']==edges)
            state=z['state_time_weighted_est']
            grouped['decode'][dp]=dict(**v, mamba_slot_full_wall_pct=100*state['MU']['fraction_ge_0995'],
                mean_running_time_weighted=state['R']['mean'], r_times_al_over_tps_step_ms_est=state['step_ms_est']['mean'],
                accept_len_weighted=z['accept_length_token_weighted_est'],source=records['source'])
        w=next(r for r in p['windows'] if [r['start'],r['end']]==edges)
        for r in w['stages']:
            if r['stage']>1:
                continue
            grouped['forwards'][f"pp{r['stage']}-{r['pid']}"]=dict(
                pp=r['stage'],pid=r['pid'],worker=int(r['group'][-1])-1,n=r['forwards'],
                duty_pct=100*r['busy_fraction'],queue_mean=r['queue_len']['mean'],queue_p90=r['queue_len']['p90'],
                nonempty_forward_pct=100*r['nonempty_queue_fraction'],source=r['source'])
        for wr in diag['files']:
            worker=re.search(r'_prefill_w(\d+)',wr['source'])[1]
            z=next(r['sums'] for r in wr['windows'] if [r['start'],r['end']]==edges)
            grouped['prefill'][worker]=dict(requests_per_pass=z['queue_sum']/z['passes'],
                nonempty_pass_pct=100*z['queued_passes']/z['passes'],scheduler_passes=z['passes'],source=wr['source'])
        windows[win]=grouped
    return dict(label='S21R',windows=windows,archive=str(archive.resolve()),cadence_source=count['source'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path);ap.add_argument('cadence',type=Path); a=ap.parse_args()
    json.dump(reference(a.archive,a.cadence),sys.stdout,indent=2,allow_nan=False)
    print()
