"""Exact one-boot M1 crossover contract; validation opens no remote connection."""
import json
from pathlib import Path
import re

ATRIUM_COMMIT='e4baaa451c290b1506bcc110c30b9ce876b26ad6'
ATRIUM_TREE='309818993208282467986112bfa0456d39813482'
FIXED={'SGLANG_DSA_PREFILL_H8':'0','SGLANG_K31_IDX_R1210':''}
NATIVE_FILE='/n9/ctl/native-{hostname}-{pid}.txt'

def require(condition, message):
    if not condition:
        raise ValueError(message)

def validate(c):
    require(c['schema_version']==1 and c['tag']=='m1-1boot','wrong package schema/tag')
    p=c['package']
    require(p['served_revision']=='63be424223' and p['served_overlay_sha256']=='376fdd3314241cf0','AK served source changed')
    require(Path(p['worktree']).is_absolute() and re.fullmatch('[0-9a-f]{40}',p['revision']),'engine revision must be an immutable SHA')
    require(p['remote_root'].startswith('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/m1-1boot/'),'remote package outside task directory')
    a=c['atrium']
    require(a['commit']==ATRIUM_COMMIT and a['git_tree']==ATRIUM_TREE,'Atrium runtime-flip commit/tree changed')
    require(a['tree_path']=='/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/m1-1boot/atrium-tree/'+ATRIUM_COMMIT,'Atrium task tree path changed')
    require(c['warmup']=={'mode':'ak'},'ordinary AK warmup must remain enabled')
    require(not c['accuracy']['enabled'] and not c['accuracy']['gates_timing'],'M1 package does not collect accuracy')
    require(c['fixed']==FIXED,'H8 and indexer must stay OFF')
    expected=[('A1',960,'on','off'),('B',960,'off','on'),('A2',960,'on','off'),('C1040',1040,'on','on')]
    require(len(c['arms'])==4,'exactly four same-boot windows required')
    for arm,(name,conc,g1,g2) in zip(c['arms'],expected):
        require((arm['name'],arm['concurrency'],arm['seconds'],arm['settle_seconds'])==(name,conc,600,0),'wrong crossover window shape')
        require(arm['groups']=={'1':{**FIXED,'SGLANG_K31_M1':g1},'2':{**FIXED,'SGLANG_K31_M1':g2}},'M1 must be the sole group difference')
    require(c['m1']['switch']=='SGLANG_K31_M1' and c['m1']['native_file_template']==NATIVE_FILE,'wrong M1 runtime contract')
    require(c['m1']['env']=={'ATRIUM_SGL_P_NATIVE_POST_FILE':NATIVE_FILE,'ATRIUM_NOTIFY_NATIVE':'1','ATRIUM_SGL_LOAD_FENCE':'1','ATRIUM_SGL_P_FENCE_ON_FREE':'0'},'M1 must use file-backed poster and engine-owned flags')
    require(type(c['functional_gate']['passed']) is bool,'missing functional gate verdict')
    require(c['request']['nodes']==9 and c['request']['minutes']==150 and not c['request']['submitted'],'package must not submit a claim')
    return c

def read(path):
    return validate(json.loads(Path(path).read_text()))

if __name__=='__main__':
    import sys
    c=read(sys.argv[1])
    print(json.dumps({'valid':True,'tag':c['tag'],'boots':1,'timed_seconds':2400,'launch_ready':c['functional_gate']['passed']}))
