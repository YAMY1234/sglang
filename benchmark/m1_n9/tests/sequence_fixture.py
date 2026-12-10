"""A completed native boot with invalid proof must not start the next boot."""
import json,subprocess,sys,tempfile
from pathlib import Path
script=Path(__file__).resolve().parents[1]/'package/sequence.py'
with tempfile.TemporaryDirectory(prefix='m1-sequence-') as d:
 root=Path(d);a=root/'A1';b=root/'B1';a.mkdir();b.mkdir()
 (root/'boots.json').write_text(json.dumps([{'name':'A1','remote':str(a)},{'name':'B1','remote':str(b)}]))
 (a/'remote_launch.sh').write_text('#!/bin/bash\nexit 0\n')
 (a/'iteration.json').write_text(json.dumps({'state':'COMPLETED','exit_code':0,'controller_exit_code':0,'leftover_steps':[]}))
 (a/'window-read.json').write_text(json.dumps({'windows':[{'valid':False,'issues':['native counter proof missing']}]}))
 (b/'remote_launch.sh').write_text('#!/bin/bash\ntouch '+str(root/'B_STARTED')+'\n')
 p=subprocess.run([sys.executable,'-I','-B',str(script),str(root)],capture_output=True,text=True)
 state=json.loads((root/'iteration.json').read_text())
 assert p.returncode==1 and state['state']=='FAILED'
 assert 'A1 window proof failed' in state['error']
 assert not (root/'B_STARTED').exists()
 print('M1_SEQUENCE_REFUSAL_FIXTURE_PASS')
