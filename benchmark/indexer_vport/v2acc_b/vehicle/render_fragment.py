#!/usr/bin/env python3
"""Render frozen-reader outputs and telemetry without changing any decision."""
from pathlib import Path
import csv,datetime,hashlib,json,statistics
HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
R=E/'accuracy-runs/final/read-complete-evidence/result.json'
x=json.loads(R.read_text())
driver=[json.loads(l) for l in (E/'accuracy-runs/final/driver.jsonl').read_text().splitlines()]
start={r['arm']:r['epoch'] for r in driver if r['event']=='arm_start'}
end={r['arm']:r['epoch'] for r in driver if r['event']=='arm_end'}
passes=('T1','L','T2','L.r1','T3','L.c','TT.r1')
arms=('off1','v2','off2')
f=lambda v: format(v,'.9g') if isinstance(v,float) else str(v)
j=lambda v: '`'+json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('|','\\|')+'`'
lines=[]
def p(s=''):
 if s.startswith('#'):
  if lines and lines[-1]:lines.append('')
  lines.extend([s,''])
 else:lines.append(s)
def table(headers,rows):
 if lines and lines[-1]:p()
 p('| '+' | '.join(headers)+' |');p('| '+' | '.join(['---']*len(headers))+' |')
 for row in rows:p('| '+' | '.join(f(v) for v in row)+' |')
 p()
p('## Frozen V2 accuracy result')
p(f"V2 TOKEN/ENGAGEMENT: **{x['verdict']}**. Native step-1 PASS was accepted before V2 generation. No retry, threshold change, missing-row exclusion, model restart, or extra post-pack traffic was performed.")
p(f"Source: [{R.name}]({R}); SHA256 `{hashlib.sha256(R.read_bytes()).hexdigest()}`. Tables display nine significant digits; every decision uses the reader's unrounded values.")
initial=E/'accuracy-runs/final/read/result.json';initial_result=json.loads(initial.read_text())
p(f"The initial frozen read at {initial_result['utc']} returned **{initial_result['verdict']}** (rc 2), reporting missing OFF2 END_ARM on all eight stages. It is preserved untouched at [{initial.name}]({initial}), SHA256 `{hashlib.sha256(initial.read_bytes()).hexdigest()}`. Complete post-stop logs contain all eight terminal receipts timestamped 02:02:31.904–02:02:32.217Z, before driver done at 02:02:32.260Z and the final status poll at 02:02:39.668Z that preceded the initial reader call. The initial visibility failure is consistent with buffered or delayed log visibility; its transport mechanism was not isolated.")
p('The same frozen reader was run read-only on the complete retained files at 02:05:15.938–02:05:16.097Z into a separate read-complete-evidence directory. This completed the evidence read for the original run; no requests, thresholds, modes, configuration, or reader code changed. Exact terminal lines and timestamps are in audit/off2-terminal-receipts.json; reader and log hashes are in complete-reader-call.json and evidence-stable.json. The raw logs were downloaded once at 02:03:45Z and remain unchanged.');p()
for name in ('invalid','failures'):
 p(f"{name}: {j(x[name])}")
p()
p('Conditions: LHR GB300, two nodes nvl72d034-t06 and nvl72d034-t13, physical GPUs0–3 each, PP8/TP1/EP1, real K3.1 weights, decode CUDA graphs, eager prefill, four loader threads. One frozen pass per arm in the same model boot. This is an accuracy screen, not a throughput/timing benchmark. Config SHA256 `f440380559db20ea55266db29a7c48de8ae2bc831fa6cf4456ae32b9442afb2d`; prompt and metadata hashes are retained in validation.json and pack-manifest.json.')
p()
table(['Arm','Start UTC','End UTC','Requests','Correct','Cached / prompt tokens'],[[a,datetime.datetime.fromtimestamp(start[a],datetime.timezone.utc).isoformat(),datetime.datetime.fromtimestamp(end[a],datetime.timezone.utc).isoformat(),sum(x['per_arm'][a][k]['requests'] for k in passes),sum(x['per_arm'][a][k]['answers_right'] for k in passes),str(sum(x['per_arm'][a][k]['cached_tokens'] for k in passes))+' / '+str(sum(x['per_arm'][a][k]['prompt_tokens'] for k in passes))] for a in arms])
p('## Engagement')
rows=[]
for stage in map(str,range(8)):
 a,b,c=[x['engagement'][arm][stage] for arm in arms]
 rows.append([stage,b['last']['pid'],a['v2_calls_max'],b['v2_calls_max'],c['v2_calls_max'],b['first_v2_seconds'],b['last']['counts']['indexer_calls'].get('served',0)])
table(['Stage','Fixed PID','OFF1 V2 max','V2 final calls','OFF2 V2 max','First V2 seconds','V2-arm served calls'],rows)
p('Each stage has one exact END_ARM receipt per arm, correct mode/H8 state, fixed PID, and no runtime rejection when the reader validity list is empty. Source line numbers and complete final counters are in result.json/engagement and both full server logs. The three successful boundary flushes, accepted proof hash, arm client return codes, and final uncounted counter-dump probe are retained in driver.jsonl and raw arm records.')
p()
p('## Per-group scalar gates')
rows=[]
for group,g in x['groups'].items():
 for key in ('d1','d2','mad'):
  a=g[key];t=a['test'];b=a['floor']
  rows.append([group,key,f"{t['n']}/{b['n']}",t['p99_kth_largest'],t['p50'],b['p50'],a['p50_bar'],t['p99'],b['p99'],a['p99_bar'],len(a['above_floor_max']),g['count_allowed'] if a['count_is_gate'] else 'not gated'])
table(['Group','Scalar','Test/floor n','p99 kth largest','V2 p50','Floor p50','p50 bar','V2 p99','Floor p99','p99 bar','Above floor max','Count allowance'],rows)
p('## Identity, correctness, and cache gates')
rows=[]
for group,g in x['groups'].items():
 a,b=g['identical'],g['tail_identical'];c=g['answers'];d=g['cache']
 rows.append([group,g['n'],f"{a['test_count']}/{a['test_n']} ({f(a['test'])})",f"{a['floor_count']}/{a['floor_n']} ({f(a['floor'])})",a['bar'],f"{b['test_count']}/{b['test_n']} ({f(b['test'])})",f"{b['floor_count']}/{b['floor_n']} ({f(b['floor'])})",b['bar'],f"{c['lost']}/{c['gained']}/{c['floor_flips']}/{c['bar']}",f"{len(d['lost'])}/{d['floor_diffs']}/{d['bar']}"])
table(['Group','n','Whole identity V2','Whole floor','Whole bar','Tail identity V2','Tail floor','Tail bar','LOST/GAINED/D/bar','Cache lost/floor-diff/bar'],rows)
p('## Literal pairings and denominators')
rows=[]
for group,g in x['groups'].items():
 for arm,v in g['literal_pairs'].items():
  for key in ('d1','d2','mad'):
   a=v[key]
   rows.append([group,'V2/'+arm,key,a['n'],a['p50'],a['p99'],v['first_token_same'],v['identical'],f"{v['tail_identical_count']}/{v['tail_n']}"])
table(['Group','Pair','Scalar','n','p50','p99','First token same','Whole identity','Tail count/n'],rows)
p('## Above-OFF-maximum requests')
rows=[]
for group,g in x['groups'].items():
 for key in ('d1','d2','mad'):
  for v in g[key]['above_floor_max']:
   rows.append([group,key,v['pass'],v['id'],v['distance'],v['vs_off1'],v['vs_off2'],v['off1_right'],v['v2_right'],v['off2_right']])
if rows:table(['Group','Scalar','Pass','ID','Bracket','V2/OFF1','V2/OFF2','OFF1 correct','V2 correct','OFF2 correct'],rows)
else:p('None.\n')
p('## Cache coverage by pass')
table(['Pass']+[a+' full re-hits/n' for a in arms],[[k]+[str(x['per_arm'][a][k]['full_rehits'])+'/'+str(x['per_arm'][a][k]['requests']) for a in arms] for k in passes])
p('Coverage is the aggregate vehicle\'s observed cache coverage; it is not Atrium pool-transfer coverage. All registered rows remain included.')
p()
p('## c12.t3 and c34.t3')
p('Historical form-A TT.r1 d2 differences were c12.t3 0.0359576856/0.0356604250 and c34.t3 0.0344411146/0.0340945647 against OFF1/OFF2, with all answers correct. Source and original conditions: the frozen protocol, citing accuracy/pack/state/r1-rhea-15798d2f/results/result.json. These historical values are context only and never enter this boot\'s floors or bars.');p()
for case in x['cases']:
 p(f"### {case['pass']} / {case['id']}")
 table(['Arm','Tokens1–2','Chosen LP1–2','Top1 tokens/LP1–2','Correct','Prompt/cached/completion'],[[a,j(case['arms'][a]['tokens_1_2']),j(case['arms'][a]['chosen_logprobs_1_2']),j(case['arms'][a]['top1_1_2']),case['arms'][a]['answer_ok'],'/'.join(str(case['arms'][a][k]) for k in ('prompt_tokens','cached_tokens','completion_tokens'))] for a in arms])
 table(['Pair','d1','d2','mad','First token eligible','First different token (1-based)'],[[a,v['d1'],v['d2'],v['mad'],v['first_same'],v['first_different_token_1based']] for a,v in case['pairs'].items()])
 p('Case read: '+j(case['read']));p()
 read=case['read'];gate=x['groups'][read['group']]['d2'];distance=read['d2_bracket_distance']
 if read['d2_eligible_against_both_off']:
  recurrence='recurred' if read['d2_above_both_off_floor_max'] else 'did not recur'
  p(f"An above-both-OFF d2 outlier {recurrence} relative to this boot's group maximum. The bracket d2 is {f(distance)}, against the registered p99 bar {f(gate['p99_bar'])}. The group d2 p99 is {f(gate['test']['p99'])} ({'PASS' if gate['test']['p99']<=gate['p99_bar'] else 'FAIL'}); its above-maximum count is {len(gate['above_floor_max'])}/{x['groups'][read['group']]['count_allowed']} allowed ({'PASS' if len(gate['above_floor_max'])<=x['groups'][read['group']]['count_allowed'] else 'FAIL'}).")
 else:p('The d2 comparison is not eligible against both OFF arms because the first generated token differs.')
 p('All three arms returned the registered six-digit answer correctly.' if all(v['answer_ok'] for v in case['arms'].values()) else 'Answer correctness differs across arms as shown above.')
 p('These confidence comparisons and answer checks are separate from later output-text differences. This experiment does not establish the old form-A causal mechanism.');p()
p('## T2/c37.t2 and TT.r1/c37.t2 beside V1')
cpath=HERE/'c37-comparison.json'
if cpath.exists():
 c=json.loads(cpath.read_text());rows=[]
 for mode,exp in c['experiments'].items():
  for case in exp['cases']:
   rows.append([mode,case['pass'],j(case['arms']['off1']['top1_1_2']),j(case['arms'][mode]['top1_1_2']),j(case['arms']['off2']['top1_1_2']),case['d1_bracket'],case['d1_group_floor_max'],case['d1_p99_bar'],case['d1_above_p99_bar'],all(v['answer_ok'] for v in case['arms'].values())])
 table(['Experiment','Pass','OFF1 top1 LP1–2','Candidate top1 LP1–2','OFF2 top1 LP1–2','d1 bracket','Own floor max','Own p99 bar','Above bar','All correct'],rows)
 for pass_name in ('T2','TT.r1'):
  cases={mode:next(v for v in exp['cases'] if v['pass']==pass_name) for mode,exp in c['experiments'].items()}
  p(f"{pass_name}/c37.t2: V1 {'was' if cases['v1']['d1_above_group_floor_max'] else 'was not'} above both OFF arms' group-floor maximum; V2 {'is' if cases['v2']['d1_above_group_floor_max'] else 'is not'}. V1 {'exceeded' if cases['v1']['d1_above_p99_bar'] else 'met'} its own d1 p99 bar; V2 {'exceeds' if cases['v2']['d1_above_p99_bar'] else 'meets'} its own. This is a descriptive recurrence comparison using each experiment's separate OFF/OFF floor.")
 p(f"Exact pairings, first two chosen/top1 logprobs, cache lengths, answer text, and source hashes: [{cpath.name}]({cpath}). Historical V1 never enters the V2 floor.")
else:p('Descriptive comparison unavailable; see reader validity.')
p()
p('## Clock and power conditions')
tele={a:[] for a in arms};timezone_evidence=[]
for path in sorted((E/'runs/v2acc-read').glob('gpu-*.csv')):
 host=path.stem.removeprefix('gpu-');launch_path=path.with_name('launch-'+host+'.json');launch=json.loads(launch_path.read_text());stamps=[]
 for row in csv.reader(path.open()):
  if len(row)!=12:continue
  row=[v.strip() for v in row]
  try:
   stamp=datetime.datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
   sample={'source':str(path),'utc':stamp,'gpu':int(row[1]),'name':row[3],'pstate':row[4],'sm_mhz':float(row[5]),'power_w':float(row[7]),'power_limit_w':float(row[8]),'util_pct':float(row[9])}
  except ValueError:continue
  stamps.append(stamp)
  for arm in arms:
   if start[arm]<=stamp<=end[arm]:tele[arm].append(sample)
 timezone_evidence.append({'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'launch_source':str(launch_path),'recorded_TZ':launch['env'].get('TZ'),'launch_epoch':launch['utc'],'first_sample_epoch':min(stamps),'last_sample_epoch':max(stamps),'first_sample_minus_launch_seconds':min(stamps)-launch['utc']})
summary={}
for arm,samples in tele.items():
 s={'samples':len(samples),'devices':sorted(set((v['source'],v['gpu']) for v in samples)),'names':sorted(set(v['name'] for v in samples)),'pstates':sorted(set(v['pstate'] for v in samples)),'power_limits_w':sorted(set(v['power_limit_w'] for v in samples))}
 for key in ('sm_mhz','power_w','util_pct'):
  vals=[v[key] for v in samples];s[key]={'median':statistics.median(vals),'min':min(vals),'max':max(vals)} if vals else {}
 summary[arm]=s
(HERE/'telemetry-summary.json').write_text(json.dumps({'timezone_evidence':timezone_evidence,'arms':summary},indent=2)+'\n')
table(['Arm','5s samples','Devices','Pstates','Power limits W','SM MHz median[min,max]','Power W median[min,max]'],[[a,v['samples'],len(v['devices']),j(v['pstates']),j(v['power_limits_w']),j(v['sm_mhz']),j(v['power_w'])] for a,v in summary.items()])
p('Telemetry is sampled during each counted arm, not a repeated timing benchmark. Full source CSVs and telemetry-summary.json are retained.')
table(['CSV host','Recorded TZ','First sample minus launch seconds','Timezone conversion'],[[Path(v['source']).stem,v['recorded_TZ'],v['first_sample_minus_launch_seconds'],'UTC CSV -> UTC epoch; no offset'] for v in timezone_evidence])
p()
p('## Final vehicle disposition')
claim=E/'claim-final.json'
if claim.exists():
 c=json.loads(claim.read_text());recorded=datetime.datetime.fromtimestamp((HERE/'claim-final.json').stat().st_mtime,datetime.timezone.utc).isoformat();expiry=datetime.datetime.fromtimestamp(c['expires'],datetime.timezone.utc).isoformat();p(f"Claim `{c['id']}` on LHR holder `{c['job']}`, hosts `{c.get('nodelist')}`. At the final query receipt {recorded}: live={c['live']}, claim time left={c['left_min']}min, holder time left={c['holder_left_min']}min; expiry {expiry}. Left to expire; never released or holder-cancelled. No keepalive load.")
for path in sorted((E/'runs/v2acc-read').glob('STOPPED-*.json')):p(path.name+': '+j(json.loads(path.read_text())))
p('Server step1132424.49 stopped only through its own STOP controller; client step1132424.51 ended after the frozen driver. Final step inventory is retained. No extra generation request was sent after the registered final uncounted counter probe.')
(HERE/'accuracy-fragment.md').write_text('\n'.join(lines)+'\n')
print(HERE/'accuracy-fragment.md')
