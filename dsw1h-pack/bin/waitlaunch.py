#!/usr/bin/env python3
"""dsw1h desktop waiter (Hecate port of dsw1): poll the request (or take an already-granted claim), launch the pack, watch
DRIVE_DONE, then mark the claim FREE. Desktop only; every cluster touch is a one-shot gpool / gpool-ssh call (Hecate is
broker-only: no plain ssh; polls >= 60 s apart while waiting, 300 s while the drive runs).
usage: waitlaunch.py [--cluster hecate] RID [ARMS]            wait for request RID, launch at grant
       waitlaunch.py [--cluster hecate] --claim CID [ARMS]    the claim is already granted: launch in place now
       --dry: no gpool / gpool-ssh / launch call; prints the plan (with --claim) and exits"""
import argparse, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

GP = Path.home() / 'Documents/Projects/gpu-pool/bin'
PK = Path(__file__).resolve().parent.parent
RES = PK / 'results'
ap = argparse.ArgumentParser()
ap.add_argument('--cluster', default='hecate', choices=['hecate', 'rhea'])
ap.add_argument('--claim')
ap.add_argument('--dry', action='store_true')
ap.add_argument('rest', nargs='*')
a = ap.parse_args()
if a.cluster != 'hecate':
    sys.exit('dsw1h is the Hecate pack (arms/batch-xdr|batch-spx, launch.sh stages on Hecate); use tasks/dsw1 for Rhea')
if a.claim:
    RID, ARMS = None, (a.rest[0] if a.rest else 'A B C')
else:
    if not a.rest:
        ap.error('RID or --claim CID')
    RID, ARMS = a.rest[0], (a.rest[1] if len(a.rest) > 1 else 'A B C')
CL = a.cluster


def pt():
    return datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%H:%M:%S PT')


def event(ev, **kw):
    with open(RES / 'waiter.log', 'a') as f:
        f.write(json.dumps({'pt': pt(), 'event': ev, 'cluster': CL, 'rid': RID, **kw}) + '\n')


def run(cmd, timeout):
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return None, f'timed out after {timeout} s'


def wait_grant():
    n, down = 0, False
    while True:
        n += 1
        rc, out = run([str(GP / 'gpool'), '--cluster', CL, 'wait-status', RID], 150)
        last = (out.strip().splitlines() or [''])[-1][:200]
        with open(RES / 'waiter-polls.log', 'a') as f:
            f.write(f'{pt()} poll {n} {RID} rc={rc} | {last}\n')
        m = re.search(r'^ALLOC .*?\bclaim=([0-9a-f]+)', out, re.M) or re.search(r'\bGPOOL_CLAIM=([0-9a-f]{6,})', out)
        if m:
            event('GRANTED', claim=m[1], poll=n)
            return m[1]
        if rc == 75:  # BROKER_DOWN: nothing reached the site; keep polling (a poll keeps the wait alive once it is back)
            if not down:
                event('broker down, still polling', rc=rc)
            down = True
            time.sleep(90)
            continue
        down = False
        if rc not in (10, None):
            event('REQUEST-ENDED', rc=rc, tail=out[-400:])
            sys.exit(2)
        time.sleep(90)


def free_mark(cid, why):
    note = f'dsw1h: {why}; claim done, readout on the desktop; FREE'[-200:]
    out = ''
    for n in ('30', '60'):
        rc, out = run([str(GP / 'gpool'), '--cluster', CL, 'exempt', cid, '--idle-exempt-min', n,
                       '--idle-exempt-reason', 'other', '--idle-exempt-note', note], 120)
        if rc == 0:
            event('CLAIM FREE', claim=cid, why=why, min=n)
            return
    event('FREE mark failed', claim=cid, why=why, tail=out[-300:])


def main():
    RES.mkdir(exist_ok=True)
    launch = ['bash', str(PK / 'bin/launch.sh')]
    if a.dry:
        print(json.dumps({'cluster': CL, 'rid': RID, 'claim': a.claim, 'arms': ARMS,
                          'wait': None if a.claim else [str(GP / 'gpool'), '--cluster', CL, 'wait-status', RID],
                          'launch': launch + [a.claim or '<granted claim>', ARMS],
                          'drive_poll': [str(GP / 'gpool-ssh'), CL, 'test -e <run>/DRIVE_DONE ...'], 'poll_s': 300}))
        return
    event('waiter start', pid=os.getpid(), arms=ARMS, claim=a.claim)
    cid = a.claim or wait_grant()
    rc, out = run(launch + [cid, ARMS], 900)
    (RES / f'launch-{cid}.txt').write_text(out)
    m = re.search(r'^LAUNCHED .*\brun=(\S+)', out, re.M)
    if rc != 0 or not m:
        event('launch failed', claim=cid, rc=rc, tail=out[-400:])  # claim kept for the lead to fix in place
        sys.exit(3)
    rd = m[1]
    event('launched', claim=cid, run=rd, line=m[0][:300])
    while True:
        time.sleep(300)
        rc, out = run([str(GP / 'gpool-ssh'), CL,
                       f'test -e {rd}/DRIVE_DONE && echo DONE_$(cat {rd}/DRIVE_DONE); tail -n 1 {rd}/drive.log'], 120)
        with open(RES / 'waiter-polls.log', 'a') as f:
            f.write(f'{pt()} drive {rd} rc={rc} | {" / ".join(out.strip().splitlines()[-2:])[:220]}\n')
        d = re.search(r'^DONE_(\S*)', out, re.M)
        if d:
            event('arm end', claim=cid, run=rd, done=d[1])
            free_mark(cid, f'drive done ({d[1] or "ok"})')
            return
        rc2, show = run([str(GP / 'gpool'), '--cluster', CL, 'show', cid, '--json'], 120)
        if rc2 == 0 and '"live": false' in show:
            event('holder gone', claim=cid, run=rd)
            return


if __name__ == '__main__':
    main()
