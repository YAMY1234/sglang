#!/usr/bin/env python3
"""AK benchmark callback: standard AgentX clients, one engine boot.

M1 runs one c960 window per boot; the generic callback can join equal-concurrency arms.
Control writes are atomic; effective arms are read later from engine counters.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
import urllib.request


def atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.part-' + str(os.getpid()))
    tmp.write_text(json.dumps(data, sort_keys=True)+'\n')
    os.replace(tmp, path)


def set_arm(root, arm):
    for group in ('1', '2'):
        atomic(root/'ctl'/f'group{group}.json', {'arm':arm['name'], **arm['groups'][group]})
    print('N9_CONTROL '+json.dumps({'arm':arm['name'], 'epoch':time.time(), 'groups':arm['groups']}), flush=True)


def flush_end_counters(endpoint, root, logs, final_arm):
    """Untimed ordinary requests make the final control visible on idle workers.

Stop as soon as both PP8 groups acknowledge the drain arm; no GPU load is kept
alive, and failure only invalidates the final metrics window.
"""
    target = final_arm['name']+'-drain'
    aliases = {str(root/'ctl'/(h+'.json')):g for g, hosts in
               json.loads((root/'config.json').read_text())['_n9']['group_nodes'].items() for h in hosts}
    def seen():
        ranks=set()
        for p in logs.glob('*prefill*.out'):
            with p.open('rb') as f:
                f.seek(max(0,p.stat().st_size-8*1024*1024))
                for raw in f:
                    line=raw.decode(errors='replace')
                    if '[k31-r1210]' not in line or target not in line:
                        continue
                    try:
                        d=json.loads(line.split('[k31-r1210]',1)[1].strip())
                    except ValueError:
                        continue
                    if d.get('arm') == target and d.get('ctl') in aliases:
                        ranks.add((aliases[d['ctl']],d.get('stage')))
        return ranks
    def request(i):
        body=json.dumps(dict(model=os.environ['MODEL'],prompt=f'N9 untimed final counter flush {time.time_ns()} {i}. Return OK.',
                             max_tokens=1,temperature=0)).encode()
        req=urllib.request.Request(endpoint+'/v1/completions',data=body,headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=15) as r:
                return r.status
        except Exception as exc:
            return repr(exc)
    outcomes=[]
    deadline=time.time()+60
    while len(seen()) < 16 and time.time() < deadline:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            outcomes.extend(pool.map(request,range(8)))
    return dict(arm=target,acknowledged_ranks=len(seen()),requests=len(outcomes),responses=outcomes)


def run_client(root, logs, arms, manifest, write_manifest):
    conc = arms[0]['concurrency']
    duration = sum(a['seconds'] for a in arms)
    target = logs/f'n9-client-c{conc}'
    target.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CONC=str(conc), DURATION=str(duration), RESULT_FILENAME=f'agentx_c{conc}',
               RESULT_DIR=str(target), AGENTIC_OUTPUT_DIR=str(target/'agentic'), AIPERF_UNSAFE_OVERRIDE='true')
    if 'CONC_LIST' in env:
        env['CONC_LIST'] = str(conc)
    # The original AK hook is produced by the unchanged benchmark prelude.
    script = Path('/tmp')/('aria-agentx-'+os.environ['SLURM_JOB_ID']+'-'+os.environ['SRTCTL_ITERATION_PREFIX'])/'srt_agentic.sh'
    set_arm(root, arms[0])
    child = subprocess.Popen(['bash',str(script)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
    sel = selectors.DefaultSelector()
    sel.register(child.stdout, selectors.EVENT_READ, 'stdout')
    sel.register(child.stderr, selectors.EVENT_READ, 'stderr')
    start = None
    current = 0
    next_boundary = arms[0]['seconds']
    buffers = {'stdout':b'', 'stderr':b''}
    end = float(env.get('ARIA_ITERATION_END_TIME', time.time()+9000))-120
    with (target/'benchmark.out').open('wb') as output, (target/'benchmark.err').open('wb') as errors:
        while child.poll() is None or sel.get_map():
            for key, _ in sel.select(timeout=.2):
                data = os.read(key.fileobj.fileno(), 65536)
                if not data:
                    sel.unregister(key.fileobj)
                    continue
                stream = key.data
                sink = output if stream == 'stdout' else errors
                sink.write(data)
                sink.flush()
                console = sys.stdout if stream == 'stdout' else sys.stderr
                console.buffer.write(data)
                console.buffer.flush()
                buffers[stream] += data
                lines = buffers[stream].split(b'\n')
                buffers[stream] = lines.pop()
                for raw in lines:
                    if start is None and b'Phase profiling (profiling) started' in raw:
                        start = time.time()
                        manifest.setdefault('profiling_markers',[]).append(dict(concurrency=conc,stream=stream,line=raw.decode(errors='replace')))
                        manifest['windows'].append(dict(name=arms[0]['name'],arm=arms[0]['name'],
                            start=start,end=None,concurrency=conc))
                        write_manifest()
            now = time.time()
            if start is not None and current < len(arms) and now >= start+next_boundary:
                manifest['windows'][-1]['end'] = start+next_boundary
                current += 1
                if current < len(arms):
                    set_arm(root, arms[current])
                    manifest['windows'].append(dict(name=arms[current]['name'],arm=arms[current]['name'],
                        start=now,end=None,concurrency=conc))
                    next_boundary += arms[current]['seconds']
                else:
                    # Close END_ARM counts without changing numerical setting.
                    set_arm(root, dict(arms[-1], name=arms[-1]['name']+'-drain'))
                write_manifest()
            if now >= end:
                os.killpg(child.pid, signal.SIGTERM)
                raise RuntimeError('holder cleanup reserve reached; exact own client stopped')
        rc = child.wait()
    if rc != 0 or start is None or current != len(arms):
        raise RuntimeError(f'client c{conc} incomplete: rc={rc}, profiling_start={start}, completed_windows={current}')
    manifest.setdefault('client_results',[]).append(dict(concurrency=conc,rc=rc,dir=str(target)))
    manifest['client_exports'] += [str(p) for p in target.rglob('profile_export.jsonl')]
    write_manifest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    config = json.loads(Path(a.config).read_text())
    root = Path(a.config).resolve().parent
    logs = root/'dry-logs' if a.dry_run else Path('/logs')
    logs.mkdir(exist_ok=True)
    nodes = config['_n9']['nodes']
    manifest = dict(logs=str(logs), ppdiag=str(logs/'ppdiag'), log_utc_offset_seconds=-time.localtime().tm_gmtoff,
        m1=config['m1'], groups={'group1':[str(root/'ctl'/(n+'.json')) for n in nodes[:2]],
                'group2':[str(root/'ctl'/(n+'.json')) for n in nodes[2:4]]}, windows=[],client_exports=[])
    def save():
        atomic(logs/'n9-windows.json', manifest)
    save()
    if a.dry_run:
        at=1700000000.0
        for arm in config['arms']:
            set_arm(root,arm)
            manifest['windows'].append(dict(name=arm['name'],arm=arm['name'],start=at,end=at+arm['seconds'],concurrency=arm['concurrency']))
            at += arm['seconds']
        set_arm(root,dict(config['arms'][-1],name='dry-drain'))
        save()
        print('N9_WINDOWS_DRY_PASS arms='+str(len(config['arms']))+' timed_seconds='+str(sum(x['seconds'] for x in config['arms'])))
        return
    endpoint='http://'+os.environ['SRT_FRONTEND_HOST']+':'+os.environ['SRT_FRONTEND_PORT']
    accuracy = config.get('accuracy', {})
    if accuracy.get('enabled',True) and accuracy['collections']:
        cmd=[sys.executable,'-I','-B',str(root/'accuracy/n9_accuracy.py'),
             '--pack','/n9-i2-pack',
             '--out','/m1-campaign/accuracy-results','--endpoint',endpoint,'--m1-config',a.config,
             '--control-files',str(root/'ctl/group1.json'),str(root/'ctl/group2.json'),
             '--engine-log-root',str(logs),'--budget-seconds',str(accuracy.get('budget_seconds',1800))]
        with (logs/'n9-accuracy.out').open('w') as out, (logs/'n9-accuracy.err').open('w') as err:
            p=subprocess.run(cmd,stdout=out,stderr=err,check=False)
        manifest['accuracy']={'rc':p.returncode,'gates_timing':False}
        save()
    # Equal-concurrency adjacent arms use a continuous client and warmup only once.
    groups=[]
    for arm in config['arms']:
        if not groups or groups[-1][0]['concurrency'] != arm['concurrency']:
            groups.append([])
        groups[-1].append(arm)
    try:
        for arms in groups:
            run_client(root,logs,arms,manifest,save)
    except Exception as exc:
        manifest['failure']=repr(exc)
        save()
        raise
    manifest['final_counter_flush']=flush_end_counters(endpoint,root,logs,config['arms'][-1])
    save()
    reader=root/'m1_window_read.py'
    with (logs/'n9-window-read.out').open('w') as out, (logs/'n9-window-read.err').open('w') as err:
        p=subprocess.run([sys.executable,'-I','-B',str(reader),'--manifest',str(logs/'n9-windows.json'),
                          '--out',str(logs/'n9-window-read.json')],stdout=out,stderr=err,check=False)
    if (logs/'n9-window-read.json').exists():
        atomic(root/'window-read.json',json.loads((logs/'n9-window-read.json').read_text()))
    manifest['metrics_reader_rc']=p.returncode
    save()


if __name__=='__main__':
    main()
