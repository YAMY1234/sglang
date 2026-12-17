"""(GDN9 copy of topx/bin/mkovl.py, output under gdn8/ovl) mkovl.py NAME [BASE_DIR] SRC:REL ... (Rhea login node, one shot): publish a new versioned overlay dir
$Y/topx/ovl/NAME-<sha8>/ = BASE_DIR's FILES (default llc1/ovl/m1-afdc503) with each REL (python/... path) replaced or
added from SRC. Writes FILES (one REL per line) and SHA1SUMS; sha8 = sha1 of SHA1SUMS. Never rewrites an existing dir
(servers may bind-mount it). Prints the dir and the REL paths that differ from BASE_DIR."""
import hashlib
import shutil
import sys
from pathlib import Path

Y = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis')
name = sys.argv[1]
rest = sys.argv[2:]
base = Path(rest.pop(0)) if rest and ':' not in rest[0] else Y / 'llc1/ovl/m1-afdc503'
src = {l.strip(): base / l.strip() for l in open(base / 'FILES') if l.strip().startswith('python/')}
changed = []
for kv in rest:
    s, rel = kv.split(':', 1)
    assert rel.startswith('python/'), rel
    src[rel] = Path(s)
    changed.append(rel)
sums = ''.join(f'{hashlib.sha1(src[r].read_bytes()).hexdigest()}  {r}\n' for r in sorted(src))
d = Y / 'gdn9/ovl' / f'{name}-{hashlib.sha1(sums.encode()).hexdigest()[:8]}'
if d.exists():
    print('EXISTS', d)
    sys.exit(0)
tmp = d.with_name(d.name + '.tmp')
for r, s in src.items():
    (tmp / r).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, tmp / r)
(tmp / 'FILES').write_text(''.join(r + '\n' for r in sorted(src)))
(tmp / 'SHA1SUMS').write_text(sums)
tmp.rename(d)
print('NEW', d, 'files', len(src), 'changed', changed)
