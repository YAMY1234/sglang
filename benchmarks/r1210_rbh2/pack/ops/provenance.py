"""Hash the staging pack, generated sweep, role scripts and referenced serving/client sources."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1]).resolve()
logs = Path(json.loads((run / 'iteration.json').read_text())['logs'])
site = json.loads((run / 'site.json').read_text())
x = root.parents[1]
bundle = Path(site['bench'])
assets = x / 'runs/kimi31pro-hecate-atrium-port32/323139d9ffef/assets'
bench = bundle / 'inferencex/inferencex-e2e'
files = set()

def add_tree(d, suffixes=None):
    for path in d.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and (suffixes is None or path.suffix in suffixes):
            files.add(path)

add_tree(root / 'pack')
add_tree(run / 'rendered')
for attempt in (root/'runs').glob('c1024*'):
    for name in ('sweep.sh','config.yaml','point.env','recipe.yaml','grant.json','site.json','srun.jsonl'):
        candidate=attempt/name
        if candidate.is_file():
            files.add(candidate)
    for output in (attempt/'output').glob('*'):
        for suffix in ('*.sh','*.yaml'):
            files.update(p for p in output.glob(suffix) if p.is_file())
for path in (run/'windows/W2/client-argv.json', run/'windows/W2/status.json'):
    if path.is_file():
        files.add(path)
files.update(run / f for f in ['config.yaml','recipe.yaml','point.env','sweep.sh','grant.json','site.json'])
files.update(p for p in logs.parent.glob('*.yaml'))
files.update(p for p in logs.glob('*_config.json'))
files.update(p for p in logs.rglob('*.sh'))
files.update(p for p in logs.parent.glob('*.sh'))
files.update(Path(v) for k,v in site['extra_mount_sources'].items() if Path(v).is_file())
files.update([Path(site['image']),Path(site['image'] + '.aria-image'),Path(site['overlay_patch_path']),bundle/'srtctl-env/bin/srtctl',bundle/'srtctl-env/bin/python',Path(site['srtslurm'])])
for subdir in ['agentx','dwarmup','nic','nvl','image','source-control']:
    add_tree(assets / subdir, {'.py','.sh','.so'})
for subdir in ['benchmarks','utils/aiperf/src','utils/srt-slurm/src']:
    add_tree(bench / subdir, {'.sh','.py'})
for subdir in [Path(site['atrium_tree_path']), Path(site['atrium_tree_path']).parent/'plugin_site',Path(site['overlay_source_path'])]:
    add_tree(subdir, {'.py','.sh','.so','.cuh','.cu','.cc','.cpp','.h','.hpp'})
files.update((x/'asyncpp/tools')/name for name in ['pxf_wait2.sh','cg_mem_svc.sh'])
for path in sorted(files):
    if not path.is_file():
        print('missing', path, file=sys.stderr)
        continue
    with path.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
    print(h.hexdigest(),str(path),sep='  ')
