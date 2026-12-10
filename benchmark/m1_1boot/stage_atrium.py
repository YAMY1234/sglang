#!/usr/bin/env python3
"""Archive the lead's gated served-tree commit without modifying its checkout."""
import argparse,hashlib,json,os
from pathlib import Path
import re,shlex,subprocess,sys
TASK=Path(__file__).resolve().parent
REPO=Path('/home/yangminl/Documents/Projects/atrium-m1-load-3e0e47d')
READY=Path('/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/ATRIUM-M1-READY.txt')
G=Path('/home/yangminl/Documents/Projects/gpu-pool/bin')
ROOTS={'rhea':'/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op','lhr':'/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op'}
ROOTS['cmh']=ROOTS['lhr']
p=argparse.ArgumentParser();p.add_argument('--commit',required=True);p.add_argument('--cluster',choices=ROOTS,required=True);a=p.parse_args()
assert re.fullmatch('[0-9a-f]{40}',a.commit)
text=READY.read_text();section=text.split('Atrium 3e0e47d93c',1)[-1]
assert re.search(r'native poster \(M1 proper\): take the branch tip '+re.escape(a.commit)+r' \(tree ([0-9a-f]{40})\)',section) is not None, 'exact native-poster commit/tree is not gated in handoff'
tree=subprocess.check_output(['git','-C',str(REPO),'rev-parse',a.commit+'^{tree}'],text=True).strip()
assert tree == re.search(r'native poster \(M1 proper\): take the branch tip '+re.escape(a.commit)+r' \(tree ([0-9a-f]{40})\)',section).group(1), 'gated tree mismatch'
subprocess.run(['git','-C',str(REPO),'merge-base','--is-ancestor','3e0e47d93c',a.commit],check=True)
for path,token in (('atrium/adapters/sglang/prefill.py','ATRIUM_SGL_P_NATIVE_POST'),('atrium/adapters/sglang/linker.py','native_batches')):
    source=subprocess.check_output(['git','-C',str(REPO),'show',a.commit+':'+path],text=True)
    assert token in source, 'requested commit lacks the native-poster implementation'
target=ROOTS[a.cluster]+'/r1210/m1-1boot/atrium-tree/'+a.commit
cmd='mkdir -p '+shlex.quote(str(Path(target).parent))+' && test ! -e '+shlex.quote(target)+' && mkdir '+shlex.quote(target)+' && tar xf - -C '+shlex.quote(target)+" && echo "+shlex.quote(a.commit)+' > '+shlex.quote(target+'.commit')+' && chmod -R a-w '+shlex.quote(target)
cmd += ' && python3 -c '+shlex.quote((TASK/'verify_staged_tree.py').read_text())+' '+shlex.quote(target)+' '+shlex.quote(tree)
argv=[str(G/'gpool-ssh'),'rhea',cmd] if a.cluster=='rhea' else [str(G/'gpool-exec'),a.cluster,'--timeout','60','--',cmd]
archive=subprocess.Popen(['git','-C',str(REPO),'archive',a.commit],stdout=subprocess.PIPE)
if a.cluster=='rhea':
    rc=subprocess.run(argv,stdin=archive.stdout).returncode
else:rc=subprocess.run(argv,stdin=archive.stdout).returncode
archive.stdout.close();assert archive.wait()==0 and rc==0, 'archive staging failed; inspect the new task directory'
receipt=dict(cluster=a.cluster,commit=a.commit,git_tree=subprocess.check_output(['git','-C',str(REPO),'rev-parse',a.commit+'^{tree}'],text=True).strip(),tree_path=target,ready_sha256=hashlib.sha256(text.encode()).hexdigest())
(TASK/'evidence'/('atrium-stage-'+a.cluster+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
