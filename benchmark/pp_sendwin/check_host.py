"""CPU checks of the actual classes, without importing CUDA/server dependencies."""
import ast
import __future__
import csv
import io
import json
import logging
import os
import socket
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]

def classes(path, names, scope):
    tree = ast.parse((ROOT / path).read_text())
    body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), path, 'exec', flags=__future__.annotations.compiler_flag), scope)

scope = dict(globals(), logger=logging.getLogger('sendwin-test'))
classes('python/sglang/srt/managers/pp_decouple.py', {'PPSendWindow', 'PPSendWindowControl'}, scope)
Window, Control = scope['PPSendWindow'], scope['PPSendWindowControl']
waits = []
def work(i):
    return SimpleNamespace(work=SimpleNamespace(wait=lambda: waits.append(i)))
win = Window(2)
for i in range(4):
    win.push([work(i)])
assert waits == [0, 1] and len(win) == 2
assert win.set_bound(4) == 0 and waits == [0, 1]
win.push([work(4)])
win.push([work(5)])
assert len(win) == 4
assert win.set_bound(2) == 2 and waits == [0, 1, 2, 3]
assert len(win) == 2 and win.bound == 2
assert win.drain() == 2 and waits == list(range(6))

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'ctl.json'
    def write(obj):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj))
        tmp.replace(path)
    ctl = Control(str(path), 2)
    write({'arm':'A1',ctl.LATE:'0',ctl.WINDOW:'2'})
    assert ctl.poll() and (ctl.arm,ctl.late_admission,ctl.window)==('A1',False,2)
    assert not ctl.poll()
    write({'arm':'B',ctl.LATE:'1',ctl.WINDOW:'4'})
    assert ctl.poll() and (ctl.arm,ctl.late_admission,ctl.window)==('B',True,4)
    write({'arm':'A2'})
    assert ctl.poll() and (ctl.arm,ctl.late_admission,ctl.window)==('A2',False,2)
    for bad in ({'arm':'bad',ctl.WINDOW:'1'}, {'arm':'bad',ctl.LATE:True}, {'arm':'bad','surprise':'1'}):
        write(bad)
        assert not ctl.poll() and ctl.arm == 'A2'

source = ROOT / 'python/sglang/srt/managers/pp_bubble_diag.py'
tree = ast.parse(source.read_text())
constants = {'QUEUE_BINS','VOTE_CALLER','TICKET_CALLER','_MAX_PENDING_FORWARDS','_FULL_SHARE','_SENDWIN_COLUMNS','FWD_CSV_HEADER'}
body = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets)]
exec(compile(ast.Module(body=body,type_ignores=[]),str(source),'exec'),scope)
scope['torch'] = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
classes('python/sglang/srt/managers/pp_bubble_diag.py', {'PPBubbleDiag'}, scope)
out = io.StringIO()
out.write(scope['FWD_CSV_HEADER'])
diag = scope['PPBubbleDiag'](0, chunk_budget=16384, fwd_file=out)
class Event:
    def __init__(self, t, ready=True): self.t, self.ready = t, ready
    def elapsed_time(self, end): return end.t-self.t
    def query(self): return self.ready

def forward(arm, base, ready=True):
    diag.begin_sendwin_pass(arm, arm=='B', 2)
    diag.begin_pass(12)
    diag.note_batch_formed(12000,7,7)
    diag.note_launch_queue(5)
    diag.note_proxy_commit(25,{'ready_ms':3,'slot_ms':20,'queue_ms':1,'enqueue_ms':.2,'wake_ms':.8,'wait_ms':25,'wait_n':1})
    end=Event(base+100,ready)
    diag.on_forward(Event(base),Event(base+5),end,12000,36000,False)
    return end
first=forward('A1',0,False)
forward('B',110,False)
first.ready=True
diag._drain_events()
rows=list(csv.DictReader(io.StringIO(out.getvalue())))
assert len(rows)==1 and rows[0]['arm']=='A1'  # snapshot survives later control/pass
assert rows[0]['formation_new_tokens']=='12000' and rows[0]['new_tokens']=='12000'
assert rows[0]['queue_len']=='12' and rows[0]['launch_queue_len']=='5'
assert rows[0]['cap_hit']=='1' and float(rows[0]['gate_ready_ms'])==3
stats=diag.snapshot(1.0)
assert stats['sendwin']['send_commit_ms']==25 and stats['sendwin']['cap_hit']==1
assert stats['fwd_duty']==1.0
# A pass without a batch must not lose its completed send wait.
out = io.StringIO()
out.write(scope['FWD_CSV_HEADER'])
diag = scope['PPBubbleDiag'](0, chunk_budget=16384, fwd_file=out)
diag.begin_sendwin_pass('A1',False,2)
diag.note_proxy_commit(4,{'ready_ms':4,'wait_ms':4,'wait_n':1})
forward('A1',200)
rows = list(csv.DictReader(io.StringIO(out.getvalue())))
assert float(rows[0]['send_commit_ms']) == 29
assert float(rows[0]['gate_ready_ms']) == 7 and int(rows[0]['gate_wait_n']) == 2
assert 'send_commit_ms' not in diag._sendwin
assert not any(k.startswith('gate_') for k in diag._sendwin)
print(json.dumps({'status':'PASS','checks':['ordered window retirement/grow/shrink','atomic ctl A/B/A defaults + invalid rejection','per-forward metadata survives pending events','CSV gate/queue/cap fields + interval duty','empty-pass wait carry and post-launch reset']},indent=2))
