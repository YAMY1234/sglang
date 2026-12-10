#!/usr/bin/env python3
"""Read seven completed boot windows; report repeats and bracketed A/B/A deltas."""
import argparse,json,statistics
from pathlib import Path

def stats(v):
    return dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v),spread=max(v)-min(v)) if v else dict(n=0)

def read(root):
    rows={};issues=[]
    for b in json.loads((root/'boots.json').read_text()):
        p=root/b['relative']/'window-read.json'
        if not p.exists():issues.append(b['name']+': missing window read');continue
        r=json.loads(p.read_text());w=r['windows']
        if len(w)!=1 or not w[0]['valid']:issues.append(b['name']+': invalid window');continue
        rows[b['name']]={'source':str(p),'window':w[0]}
    out={'schema':'m1-n9-repeat-read/1','scored':False,'issues':issues,'boots':rows,'metrics':{},
         'conditions':'same nine-node claim, fixed GPU mapping, c960; clock/power and exact effective intervals in boot readers; three bracketed comparisons share A endpoints'}
    if issues:return out
    metrics={'y':lambda w:w['client']['y_tokens_s_gpu'],'ttft_p90_s':lambda w:w['client']['ttft']['p90']}
    for group in ('group1','group2'):
        for name in ('period_ms','gpu_forward_ms','host_gap_ms','data_wait_ms'):
            metrics[group+'/stage1/'+name]=lambda w,g=group,n=name:next(x[n]['mean'] for x in w['per_stage'] if x['group']==g and x['stage']==0)
    for name,get in metrics.items():
        a=[get(rows['A'+str(i)]['window']) for i in range(1,5)];b=[get(rows['B'+str(i)]['window']) for i in range(1,4)]
        deltas=[b[i]-(a[i]+a[i+1])/2 for i in range(3)]
        sa,sb,sd=stats(a),stats(b),stats(deltas)
        out['metrics'][name]={'A':sa,'B':sb,'bracketed_B_minus_A':sd,'repeat_spread':max(sa['spread'],sb['spread']),'tied_within_repeat_spread':abs(sd['median'])<=max(sa['spread'],sb['spread'])}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--out',required=True);a=p.parse_args()
    r=read(Path(a.root));Path(a.out).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'issues':r['issues'],'scored':False}))
