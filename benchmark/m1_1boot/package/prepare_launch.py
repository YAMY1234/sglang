#!/usr/bin/env python3
"""Freeze AK's proven native launch with an in-boot benchmark callback.

No connection is opened here. launch.json gives the root lander two serial broker
commands. --dry-run exercises identical materialization and does not launch srun.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROJECTS = Path('/home/yangminl/Documents/Projects')
A = PROJECTS / 'aria-op-kimi31pro'
AK = A / 'runs/kimi31pro-rhea-atrium-port/exp/c960-atr-a5bk3np9hfcsak-c960-iter29r'
X = '/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op'
AK_SHA = '376fdd3314241cf0dbb884e6ba69fe46da87ebe107e268c4e1971c31f6bc055d'
SERVED = '63be4242235d'
IMAGE_REF = 'afcd7d6b487a9cbe73e25941971b4cc107e6f9ae'
BASE = '00b82276f067'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(repo, *args, env=None, data=None):
    return subprocess.check_output(['git', '-C', str(repo), *args], env=env, input=data)


def write_json(p, data):
    Path(p).write_text(json.dumps(data, indent=2) + '\n')


def yaml_load(path):
    return json.loads(subprocess.check_output(['/usr/bin/python3', '-I', '-B', '-c',
        'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))))', str(path)]))


def yaml_dump(value):
    return subprocess.check_output(['/usr/bin/python3', '-I', '-B', '-c',
        'import json,sys,yaml; print(yaml.safe_dump(json.load(sys.stdin),sort_keys=False),end="")'],
        input=json.dumps(value).encode()).decode()


def overlay(config, out):
    p = config['package']
    repo = Path(p['worktree'])
    revision = git(repo, 'rev-parse', p['revision']).decode().strip()
    served = git(repo, 'rev-parse', p.get('served_revision', SERVED)).decode().strip()
    if not served.startswith('63be424223'):
        raise ValueError('served_revision must be AK 63be424223')
    if p.get('served_overlay_sha256', AK_SHA) not in (AK_SHA, AK_SHA[:16]) or sha(AK/'overlay.patch') != AK_SHA:
        raise ValueError('AK overlay sha mismatch')
    delta = git(repo, 'diff', '--binary', served, revision, '--', 'python/sglang')
    # r1210-n9 descends from AK through the sparse-MLA commit. Materialize its
    # delta in an isolated AK index, without editing either worktree.
    fd, index = tempfile.mkstemp(prefix='n9-index-', dir=out)
    os.close(fd)
    os.unlink(index)
    env = dict(os.environ, GIT_INDEX_FILE=index)
    try:
        git(repo, 'read-tree', served, env=env)
        git(repo, 'apply', '--cached', '--check', '-', env=env, data=delta)
        git(repo, 'apply', '--cached', '-', env=env, data=delta)
        tree = git(repo, 'write-tree', env=env).decode().strip()
        (out/'overlay.patch').write_bytes(git(repo, 'diff', '--binary', IMAGE_REF, tree, '--', 'python/sglang'))
    finally:
        if os.path.exists(index):
            os.unlink(index)
    return dict(revision=revision, served_revision=served, combined_tree=tree,
                overlay_sha256=sha(out/'overlay.patch'), image_ref=IMAGE_REF)


def nodes_from_grant(grant):
    nodes = grant.get('hosts_expanded') or grant.get('expanded_nodes') or grant.get('nodes')
    if not isinstance(nodes, list):
        node = grant.get('node', '')
        nodes = node.split(',') if '[' not in node else []
    if len(nodes) != 9 or len(set(nodes)) != 9 or not all(re.fullmatch(r'rhea[0-9]+', n) for n in nodes):
        raise ValueError('grant needs nine expanded_nodes from scontrol show hostnames grant.node')
    return nodes


def prepare(config, grant, out, dry):
    import sys
    sys.path.insert(0, str(HERE.parent/'lander'))
    from config import validate
    validate(config)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('output directory must be empty; frozen packages are immutable')
    nodes = nodes_from_grant(grant)
    claim = str(grant['id'])
    job = str(grant['job'])
    if not re.fullmatch(r'[0-9a-f]{6,32}', claim) or not re.fullmatch(r'[1-9][0-9]*', job):
        raise ValueError('invalid native grant identity')
    remote = config['package'].get('remote_root', X+'/r1210/m1-1boot/'+config['tag']) + '/' + claim
    recipe = yaml_load(AK/'recipe.yaml')
    baseline = copy.deepcopy(recipe)
    identity = overlay(config, out)
    for f in ('point.env', 'multinode_prepare.py', 'acceptance.py', 'golden-kimik3.1_dflash.yaml', 'golden-override-kimik3.1_dflash.yaml'):
        shutil.copy2(AK/f, out/f)
    shutil.copy2(HERE/'remote_launch.sh', out/'remote_launch.sh')
    shutil.copy2(HERE/'run_windows.py', out/'run_windows.py')
    shutil.copy2(HERE/'srun_context.sh', out/'srun_context.sh')
    shutil.copytree(HERE.parent/'reader', out/'reader')
    # Native holder controller copied from the exact AK run. Do not terminate
    # earlier prefixes belonging to other lanes on a shared holder.
    holder = (AK/'holder-launch.py').read_text()
    line = "mine = [l.split()[0] for l in (state / 'prefixes').read_text().splitlines() if l.split()[0] != prefix] if (state / 'prefixes').exists() else []"
    if holder.count(line) != 1:
        raise ValueError('AK holder controller shape changed')
    holder = holder.replace(line, 'mine = []  # m1-1boot never stops another iteration prefix')
    (out/'holder-launch.py').write_text(holder)
    ctl = out/'ctl'
    ctl.mkdir()
    for g in (1, 2):
        write_json(ctl/f'group{g}.json', dict(arm='boot-off', SGLANG_DSA_PREFILL_H8='0', SGLANG_K31_IDX_R1210='', SGLANG_K31_M1='off'))
        for host in nodes[(g-1)*2:g*2]:
            (ctl/(host+'.json')).symlink_to(f'group{g}.json')
    penv = recipe['roles']['prefill']['env']
    penv.update(SGLANG_DSA_PREFILL_H8='0', SGLANG_K31_IDX_R1210='',
                SGLANG_K31_R1210_CTL_FILE='/n9/ctl/{hostname}.json')
    penv.update(config['m1']['env'])
    penv['SGLANG_PP_F2_CTL_FILE'] = '/n9/ctl/{hostname}.json'
    old_remote = json.loads((AK/'job.json').read_text())['remote_dir']
    recipe['extra_mount'] = [m.replace(old_remote, remote) for m in recipe['extra_mount']]
    recipe['extra_mount'] = [config['atrium']['tree_path'] + ':/aria-atrium/tree:ro' if ':/aria-atrium/tree' in m else m for m in recipe['extra_mount']]
    recipe['extra_mount'].append(remote+':/n9')
    command = recipe['benchmark']['command']
    end = 'bash /tmp/aria-agentx-$SLURM_JOB_ID-$SRTCTL_ITERATION_PREFIX/srt_agentic.sh'
    if not command.endswith(end):
        raise ValueError('AK benchmark callback suffix changed')
    recipe['benchmark']['command'] = command[:-len(end)] + 'bash /n9/benchmarks/srt_agentic.sh'
    recipe['sbatch_directives']['nodelist'] = ','.join(nodes)
    recipe['sbatch_directives']['comment'] = 'lead=kimi31pro-atrium-maxtput;task=m1-1boot'
    recipe.setdefault('srun_options', {})['comment'] = recipe['sbatch_directives']['comment']
    recipe['srun_options']['export'] = 'ALL,GPOOL_CLAIM='+claim+',GPOOL_GPUS'
    recipe['environment'].update(GPOOL_CLAIM=claim, GPOOL_GPUS='0,1,2,3')
    # The arena uses cuda_copy: keep its assigned GPUs visible to UCX instead
    # of triggering the supported daemon's CPU-only default.
    arena_names = {'atrium-arena-p0', 'atrium-arena-p1', 'atrium-arena-d0', 'atrium-arena-d1'}
    arena_module = 'python3 -B -m atrium.adapters.sglang.arena_daemon'
    arenas = [service for service in recipe['services'] if service['name'] in arena_names]
    if {service['name'] for service in arenas} != arena_names or len(arenas) != 4:
        raise ValueError('AK arena service identities changed')
    for service in arenas:
        command = service['command'][-1]
        if command.count(arena_module) != 1 or '--keep-gpus' in command:
            raise ValueError('AK arena command shape changed')
        service['command'][-1] = command.replace(arena_module, arena_module+' --keep-gpus', 1)
    # Add bounded read-only power/clock labels to the already running perfill
    # metrics service, one nvidia-smi query per minute and no GPU profiler.
    metric_service = next(s for s in recipe['services'] if s['name'] == 'metrics-prefill')
    metric_command = metric_service['command'][-1]
    ending = '; sleep 60; done'
    if metric_command.count(ending) != 1:
        raise ValueError('AK metrics-prefill loop changed')
    power = '; nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,power.limit,utilization.gpu --format=csv,noheader,nounits | sed "s/^/N9_POWER $(hostname -s) /"'
    metric_service['command'][-1] = metric_command.replace(ending, power+ending)
    # The callback still ends srt_agentic.sh: native InferenceX preparation and
    # synthetic acceptance use the same detection as AK.
    (out/'benchmarks').mkdir()
    (out/'benchmarks/srt_agentic.sh').write_text('#!/bin/bash\nexec python3 -I -B /n9/run_windows.py --config /n9/config.json\n')
    (out/'recipe.yaml').write_text(yaml_dump(recipe))
    frozen = copy.deepcopy(config)
    frozen['_n9'] = dict(remote_dir=remote, grant=grant, nodes=nodes, group_nodes={'1':nodes[:2], '2':nodes[2:4]}, **identity)
    write_json(out/'config.json', frozen)
    write_json(out/'grant.json', grant)
    # Check structural identity after removing precisely the authorized additions.
    restored = copy.deepcopy(recipe)
    restored['roles']['prefill']['env'] = baseline['roles']['prefill']['env']
    restored['extra_mount'] = baseline['extra_mount']
    restored['benchmark']['command'] = baseline['benchmark']['command']
    restored['sbatch_directives'] = baseline['sbatch_directives']
    if 'srun_options' in baseline:
        restored['srun_options'] = baseline['srun_options']
    else:
        restored.pop('srun_options', None)
    restored['environment'] = baseline['environment']
    baseline_services = {service['name']:service for service in baseline['services']}
    for service in restored['services']:
        if service['name'] == 'metrics-prefill':
            service['command'][-1] = baseline_services[service['name']]['command'][-1]
        elif service['name'] in arena_names:
            service['command'][-1] = service['command'][-1].replace(arena_module+' --keep-gpus', arena_module, 1)
    assert restored == baseline, 'unapproved AK recipe drift'
    for field, value in config['fixed'].items():
        assert recipe['roles']['prefill']['env'][field] == value, f'fixed boot control changed: {field}'
    sources = {str(AK/f):sha(AK/f) for f in ('recipe.yaml','overlay.patch','holder-launch.py','point.env','multinode_prepare.py','acceptance.py')}
    write_json(out/'manifest.json', dict(sources=sources, **identity, atrium=config['atrium'], m1=config['m1'], recipe_sha256=sha(out/'recipe.yaml'),
        notes=['AK native srtctl/holder launch reused; no Atrium changes', 'not scored', 'claim never released']))
    broker = str(PROJECTS/'gpu-pool/bin/gpool-ssh')
    stage_remote = 'mkdir -p '+shlex.quote(remote)+' && tar xzf - -C '+shlex.quote(remote)
    stage = 'tar -C '+shlex.quote(str(out))+' --exclude=launch.json -czf - . | '+shlex.join([broker,'rhea',stage_remote])
    launch = 'bash '+shlex.quote(remote+'/remote_launch.sh')+' '+shlex.quote(remote)
    commands = [dict(name='stage',argv=['bash','-o','pipefail','-c',stage]), dict(name='launch',argv=[broker,'rhea',launch])]
    result = dict(schema_version=1, dry_run=dry, claim=claim, job=job, remote_dir=remote,
                  config=str(out/'config.json'), manifest=str(out/'manifest.json'), commands=commands,
                  status_remote=remote+'/iteration.json', log_remote=remote+'/allocation-launch.log',
                  invariant='No command releases claim or cancels holder. Run commands serially with >=30s broker spacing.')
    write_json(out/'launch.json', result)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--grant', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    prepare(json.loads(Path(a.config).read_text()), json.loads(Path(a.grant).read_text()), Path(a.out), a.dry_run)


if __name__ == '__main__':
    main()
