"""M1-only config validation; independent of the queued n9prep config."""
import json
from pathlib import Path
import re


def validate(c):
    assert c['schema_version'] == 1 and c['tag'] == 'm1-n9'
    p = c['package']
    assert p['served_revision'] == '63be424223'
    assert p['served_overlay_sha256'] == '376fdd3314241cf0'
    assert p['remote_root'].startswith('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/m1-n9/')
    assert Path(p['worktree']).is_absolute() and re.fullmatch('[0-9a-f]{40}', p['revision'])
    assert c['atrium']['tree_path'].startswith('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/m1-n9/atrium-tree/')
    assert c['atrium']['commit'] is None or re.fullmatch('[0-9a-f]{40}',c['atrium']['commit'])
    assert c['warmup']['mode'] == 'ak'
    assert c['accuracy']['enabled'] and not c['accuracy']['gates_timing']
    assert [(b['name'],b['enabled']) for b in c['boots']] == [(n,n.startswith('B')) for n in ('A1','B1','A2','B2','A3','B3','A4')]
    for b in c['boots']:
        assert b['concurrency'] == 960 and b['windows'] == 1 and b['window_seconds'] == 600
    assert c['fixed'] == {'SGLANG_DSA_PREFILL_H8':'0','SGLANG_K31_IDX_R1210':''}
    assert type(c['functional_gate']['passed']) is bool
    return c


def read(path):
    return validate(json.loads(Path(path).read_text()))


if __name__=='__main__':
    import sys
    c=read(sys.argv[1]);print(json.dumps({'valid':True,'tag':c['tag'],'boots':len(c['boots']),'timed_seconds':4200,'launch_ready':bool(c['atrium']['commit']) and c['functional_gate']['passed']}))
