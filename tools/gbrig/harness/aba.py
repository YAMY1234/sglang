#!/usr/bin/env python3
"""Run native / recipe overlay / native with the production ARIA+AgentX harness.

No allocation, holder cancellation or claim release is performed. --dry-run is
offline: it writes resolved recipes, identities and submit commands, then exits.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def read_mapping(path):
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except ValueError:
        try:
            import yaml
        except ImportError:
            # Existing OS pure-Python PyYAML; no desktop venv/download/build.
            sys.path.append('/usr/lib/python3/dist-packages')
            import yaml
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a recipe mapping')
    return data


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def frozen(recipe):
    shape_args = ('tensor-parallel-size', 'pipeline-parallel-size', 'ep-size',
                  'dp-size', 'attn-dp-size', 'enable-dp-attention', 'enable-dp-lm-head',
                  'dcp-size', 'decode-cp-size', 'decode-context-parallel-size',
                  'dcp-comm-backend',
                  'max-running-requests', 'speculative-algorithm',
                  'speculative-draft-model-path', 'speculative-num-draft-tokens',
                  'speculative-use-block-verification', 'kv-cache-dtype')
    client = copy.deepcopy(recipe['benchmark'])
    # These are output labels; the trace, window, client flags and placement stay fixed.
    for key in ('KV_OFFLOADING', 'KV_OFFLOAD_BACKEND', 'TOTAL_CPU_DRAM_GB'):
        client.get('env', {}).pop(key, None)
    return {
        'model': recipe['model'], 'engine': recipe.get('engine'),
        'resources': recipe['resources'], 'benchmark': client,
        'frontend_placement': recipe.get('frontend', {}).get('placement'),
        'roles': {name: {
            **{key: role.get(key) for key in ('nodes', 'workers', 'gpus', 'placement')},
            'shape_args': {key: role.get('args', {}).get(key) for key in shape_args},
            'pp_partition': role.get('env', {}).get('SGLANG_PP_LAYER_PARTITION'),
        } for name, role in recipe['roles'].items()},
    }


def assert_native(recipe):
    def walk(value, path=''):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).startswith('ATRIUM_'):
                    raise ValueError(f'native recipe retains {path}.{key}')
                walk(item, f'{path}.{key}')
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f'{path}[{index}]')
    walk(recipe)
    for service in recipe.get('services', []):
        if any(word in str(service.get('name', '')).lower() for word in ('atrium', 'arena')):
            raise ValueError('native recipe retains an Atrium/arena service')
    for mount in recipe.get('extra_mount', []):
        if '/aria-atrium' in str(mount) or '/atrium/' in str(mount):
            raise ValueError('native recipe retains an Atrium mount')


def invoke(argv, env, log, *, capture=False):
    with Path(log).open('a') as handle:
        handle.write('$ ' + shlex.join(argv) + '\n')
        handle.flush()
        if capture:
            proc = subprocess.run(argv, env=env, stdout=subprocess.PIPE,
                                  stderr=handle, text=True, check=True)
            return proc.stdout
        subprocess.run(argv, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def claim_preflight(args, env, out, remaining_arms):
    """Read fresh claim capacity; no allocation, renewal, release or cancellation."""
    command = [str(args.gpool), '--cluster', args.cluster, 'show', args.claim, '--json']
    raw = invoke(command, env, out / 'claim-preflight.log', capture=True)
    claim = json.loads(raw)
    write_json(out / f'claim-before-{remaining_arms}-arms.json', claim)
    if claim.get('id') != args.claim or str(claim.get('job')) != args.holder:
        raise ValueError('fresh gpool claim identity differs from requested claim/holder')
    if not claim.get('live') or claim.get('closing'):
        raise ValueError('gpool claim is not live or is closing')
    node_count = len(args.nodes.split(','))
    # Whole multi-node claims enumerate holder-global GPU slots (0..4*N-1);
    # CUDA_VISIBLE_DEVICES remains the local 0,1,2,3 on each granted node.
    whole_gpu_slots = ([0, 1, 2, 3], list(range(4 * node_count)))
    if claim.get('nnodes') != node_count or claim.get('gpus') not in whole_gpu_slots:
        raise ValueError('fresh gpool grant is not the requested whole-node GB300 shape')
    required = remaining_arms * args.arm_budget_minutes * 60 + 60
    deadline = claim.get('renew_until')
    if not isinstance(deadline, (float, int)) or deadline - time.time() < required:
        raise ValueError(f'claim cannot fit {remaining_arms} identical arms: need {required}s '
                         f'under the declared estimated arm budget; renew_until={deadline}; no arm shortened')
    raw_nodes = invoke(['bash', str(args.aria_root.resolve() / 'infra/on-cluster'), args.run,
                        'scontrol show hostnames ' + shlex.quote(claim['nodelist'])],
                       env, out / 'claim-preflight.log', capture=True).splitlines()
    if set(raw_nodes) != set(args.nodes.split(',')):
        raise ValueError('requested nodes differ from the fresh claim node grant')
    return claim


def validate_boot_cache(receipts, node_roles, first=None):
    """Admit only warm production boots for each node's active role."""
    contract = {}
    for node, role in node_roles.items():
        receipt = receipts.get(node, {})
        value = receipt.get('value')
        if value is None or receipt.get('issues'):
            raise ValueError(f'boot-cache mismatch on {node}/{role}: missing, ambiguous or private cache; receipt={receipt}')
        variants = {key: state for key, state in value['role_tactics'].items()
                    if key.rsplit('-', 1)[0] == role}
        if len(variants) != 1:
            raise ValueError(f'boot-cache mismatch on {node}/{role}: one active role key required; receipt={receipt}')
        role_key, role_state = next(iter(variants.items()))
        if (value['kernel_state'], value['tactics_state'], role_state) != ('warm', 'warm', 'warm'):
            raise ValueError(f'boot-cache mismatch on {node}/{role}/{role_key}: '
                             f'kernels={value["kernel_state"]}, tactics={value["tactics_state"]}, '
                             f'role={role_state}; receipt={receipt}')
        contract[node] = {'role': role, 'kernel_key': Path(value['kernel_path']).name,
                          'tactics_key': Path(value['tactics_path']).name,
                          'role_key': role_key, 'state': 'warm', 'source': receipt['source']}
        if first is not None and any(contract[node][key] != first[node][key]
                                     for key in ('role', 'kernel_key', 'tactics_key', 'state')):
            raise ValueError(f'boot-cache build mismatch on {node}/{role}/{role_key}: '
                             f'first={first[node]}; actual={contract[node]}; receipt={receipt}')
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aria-root', type=Path, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--native-recipe', type=Path, required=True)
    parser.add_argument('--atrium-overlay', type=Path, required=True)
    parser.add_argument('--source-overlay', type=Path)
    parser.add_argument('--claim', required=True)
    parser.add_argument('--holder', required=True)
    parser.add_argument('--cluster', choices=('lhr', 'cmh', 'aga'), default='lhr')
    parser.add_argument('--gpool', type=Path, default=Path.home() / 'Documents/Projects/gpu-pool/bin/gpool')
    parser.add_argument('--nodes', required=True, help='comma-separated ordered granted hosts')
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--concurrency', type=int, default=480)
    parser.add_argument('--duration', type=int, default=600, help='post-warmup replay seconds per arm')
    parser.add_argument('--warmup-per-lane', type=int, default=1)
    parser.add_argument('--arm-budget-minutes', type=int, default=110,
                        help='estimated envelope per arm, including 120s cleanup; same runtime cap for all arms')
    parser.add_argument('--name-prefix', default='gbrig-aba')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root, out = args.aria_root.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('output directory must be new/empty; arm names and evidence are immutable')
    out.mkdir(parents=True, exist_ok=True)
    native = read_mapping(args.native_recipe)
    assert_native(native)
    arm_b = merge(native, read_mapping(args.atrium_overlay))
    if frozen(native) != frozen(arm_b):
        raise ValueError('overlay changes fixed model/client/layout/placement/DFlash fields')
    if str(native['benchmark']['env']['CONC']) != str(args.concurrency):
        raise ValueError('native recipe concurrency differs from the requested replay')
    if 'srt_agentic.sh' not in native['benchmark'].get('command', ''):
        raise ValueError('benchmark must use the production srt_agentic.sh client')
    nodes = args.nodes.split(',')
    expected = sum(int(r.get('nodes', 1)) * int(r.get('workers', 1))
                   for r in native['roles'].values())
    if len(nodes) != expected or len(set(nodes)) != len(nodes):
        raise ValueError(f'need exactly {expected} unique granted nodes, got {nodes}')
    if set(native['roles']) != {'prefill', 'decode'}:
        raise ValueError('gbrig boot-cache validation requires the fixed prefill/decode role layout')
    # Production P/D placement assigns the ordered prefill nodes before decode.
    node_roles = dict(zip(nodes, [role for role in ('prefill', 'decode')
                                 for _ in range(int(native['roles'][role].get('nodes', 1)) *
                                                int(native['roles'][role].get('workers', 1)))]))
    if args.gpus != '0,1,2,3' or not args.holder.isdigit():
        raise ValueError('need a numeric holder and whole-node GB300 GPU IDs 0,1,2,3')
    if args.arm_budget_minutes * 60 <= args.duration + 120:
        raise ValueError('arm budget must leave time for boot, warmup and 120-second cleanup')
    harness_env = {
        'ARIA_ROOT': str(root), 'ARIA_ITER_WARM': '1', 'ARIA_ITER_RECORD': '0',
        'ARIA_ITER_WARMUP_PER_LANE': str(args.warmup_per_lane),
        'ARIA_AB_DURATION': str(args.duration), 'ARIA_OVERLAY_NODE_LOCAL': '1',
        'GPOOL_GPUS': args.gpus, 'OMP_NUM_THREADS': '4',
        'GBRIG_STRICT_BUDGET': '1',
    }
    env = {**os.environ, **harness_env}
    # These defaults are explicit in the pinned official benchmark_lib.sh.
    # The reader also compares all emitted replay fields between completed arms.
    replay_contract = {
        'scenario': 'inferencex-agentx-mvp', 'random_seed': '42',
        'trajectory_start_min_ratio': '0.25', 'trajectory_start_max_ratio': '0.75',
        'public_dataset': native['benchmark']['env'].get(
            'WEKA_LOADER_OVERRIDE', 'semianalysis_cc_traces_weka_062126'),
        'concurrency': str(args.concurrency), 'benchmark_duration': str(args.duration),
        'warmup_requests_per_lane': str(args.warmup_per_lane),
        'num_dataset_entries': '393', 'burst_phase_starts': False,
        'ignore_trace_delays': False,
    }
    plan = {'label': 'rig smoke, not y', 'dry_run': args.dry_run,
            'claim': args.claim, 'holder': args.holder, 'nodes': nodes,
            'gpus_per_node': args.gpus, 'environment': harness_env,
            'budget': {'classification': 'estimate, not measured boot/warmup time',
                       'per_arm_minutes_including_cleanup': args.arm_budget_minutes,
                       'runtime_cap_s': args.arm_budget_minutes * 60 - 120,
                       'total_three_arms_s': 3 * args.arm_budget_minutes * 60,
                       'dispatch_reserve_s': 60,
                       'capacity_check': 'fresh gpool renew_until before each arm; refuse truncation'},
            'native_source': str(args.native_recipe.resolve()),
            'native_sha256': sha(args.native_recipe),
            'overlay_source': str(args.atrium_overlay.resolve()),
            'overlay_sha256': sha(args.atrium_overlay),
            'source_overlay': str(args.source_overlay.resolve()) if args.source_overlay else None,
            'source_overlay_sha256': sha(args.source_overlay) if args.source_overlay else None,
            'contract': frozen(native), 'replay_contract': replay_contract,
            'boot_cache_contract': {
                'node_roles': node_roles, 'required_state': 'warm kernels and warm active-role tactics on every node',
                'same_build_keys': True, 'changed_role_key': 'allowed only with an actual warm receipt for that exact key',
                'validation': 'pending actual host_setup receipts; offline dry-run cannot establish matching boot state'},
            'arms': []}
    for label, recipe in (('native-a1', native), ('atrium-b', arm_b), ('native-a2', native)):
        arm = copy.deepcopy(recipe)
        arm['name'] = args.name_prefix + '-' + label
        runtime = args.arm_budget_minutes * 60 - 120
        arm.setdefault('slurm', {})['time_limit'] = f'{runtime // 3600:02}:{runtime // 60 % 60:02}:{runtime % 60:02}'
        # New files in this invocation only. JSON is valid YAML for srtctl/ARIA.
        target = out / (label + '.yaml')
        write_json(target, arm)
        name = arm['name']
        if len(name) > 40:
            raise ValueError('experiment name exceeds production submit.sh 40-character limit')
        argv = ['bash', str(root / 'infra/submit.sh'), args.run, str(target), name,
                '--claim', args.claim, '--nodelist', ','.join(nodes),
                '--expect', 'gbrig; rig-ready-for-1210-design-AB; rig smoke, not y']
        if args.source_overlay:
            argv += ['--overlay', str(args.source_overlay.resolve())]
        plan['arms'].append({'arm': label, 'name': name, 'recipe': str(target),
                             'recipe_sha256': sha(target), 'submit_argv': argv})
    write_json(out / 'plan.json', plan)
    if args.dry_run:
        print(json.dumps({'status': 'DRY_RUN_PASS', 'plan': str(out / 'plan.json'),
                          'arms': 3, 'same_nodes': True, 'same_replay': True,
                          'boot_conditions_verified': False,
                          'boot_validation': 'pending runtime host_setup receipts',
                          'native_as_both_arms': native == arm_b}))
        return
    status = {'status': 'RUNNING', 'started_at': time.time(), 'arms': []}
    first_replay = None
    first_boot = None
    write_json(out / 'status.json', status)
    try:
        for index, arm in enumerate(plan['arms']):
            if args.source_overlay and sha(args.source_overlay) != plan['source_overlay_sha256']:
                raise ValueError('source overlay bytes changed between arms; comparison refused')
            claim_preflight(args, env, out, len(plan['arms']) - index)
            local_exp = root / 'runs' / args.run / 'exp' / arm['name']
            if local_exp.exists():
                raise ValueError(f'experiment name already exists: {local_exp}')
            log = out / (arm['arm'] + '.controller.log')
            invoke(arm['submit_argv'], env, log)
            job = json.loads((local_exp / 'job.json').read_text())
            if str(job.get('allocation_job_id')) != args.holder or job.get('claim') != args.claim:
                raise ValueError('production submit returned a different holder/claim')
            if args.source_overlay and (not job.get('overlay') or
                                        not plan['source_overlay_sha256'].startswith(job['overlay'])):
                raise ValueError('production source overlay identity differs from the pinned bytes')
            remote_status = str(Path(job['remote_dir']) / 'iteration.json')
            while True:
                raw = invoke(['bash', str(root / 'infra/on-cluster'), args.run,
                              'cat ' + shlex.quote(remote_status)], env, log, capture=True)
                current = json.loads(raw)
                if current.get('nodes') != nodes:
                    raise ValueError(f'production role node order changed: {current.get("nodes")}')
                write_json(out / (arm['arm'] + '.iteration.json'), current)
                if current.get('state') in ('COMPLETED', 'FAILED'):
                    break
                time.sleep(30)
            status['arms'].append({'arm': arm['arm'], 'job': job, 'iteration': current})
            write_json(out / 'status.json', status)
            # Slim fetch excerpts worker logs. Read the full files in place on the
            # cluster and bring back only the small per-arm metric JSON.
            reader = Path(__file__).with_name('read_metrics.py').read_text()
            remote_logs = str(Path(job['remote_dir']) / 'output' / job['job_id'] / 'logs')
            command = shlex.join(['/usr/bin/python3', '-I', '-B', '-c', reader,
                                  '--arm', arm['arm'] + '=' + remote_logs])
            raw_metrics = invoke(['bash', str(root / 'infra/on-cluster'), args.run, command],
                                 env, log, capture=True)
            metrics = json.loads(raw_metrics)
            write_json(out / (arm['arm'] + '.metrics.json'), metrics)
            invoke(['bash', str(root / 'infra/fetch.sh'), args.run, arm['name']], env, log)
            if current.get('state') != 'COMPLETED' or current.get('exit_code') != 0 or current.get('leftover_steps'):
                raise ValueError(f'{arm["arm"]} did not finish cleanly; next arm not started')
            actual_boot = validate_boot_cache(metrics['arms'][0].get('boot_cache', {}), node_roles, first_boot)
            write_json(out / (arm['arm'] + '.boot-cache.json'), actual_boot)
            if first_boot is None:
                first_boot = actual_boot
            actual = metrics['arms'][0]['replay_cli']['value']
            if actual is None or any(actual.get(key) != value for key, value in replay_contract.items()):
                raise ValueError(f'{arm["arm"]} executed replay does not match the pinned trace-start/window contract')
            if first_replay is not None and actual != first_replay:
                raise ValueError(f'{arm["arm"]} replay settings differ from native-a1; comparison refused')
            first_replay = actual
        status.update(status='DONE', ended_at=time.time())
    except BaseException as exc:
        # Production holder launcher owns its already-started steps and deadline.
        # Never cancel the holder, release the claim, or guess at another step.
        status.update(status='BLOCKED', ended_at=time.time(), error=repr(exc))
        raise
    finally:
        write_json(out / 'status.json', status)
    print(json.dumps({'status': status['status'], 'out': str(out)}))


if __name__ == '__main__':
    main()
