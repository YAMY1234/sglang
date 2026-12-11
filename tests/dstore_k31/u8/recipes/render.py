#!/usr/bin/env python3
"""Render u8's GB300 D-store recipe offline. Never contacts a cluster or boots.

JSON is valid YAML; the output is a schema-2 ARIA recipe, plus a separate
integration contract. OPEN_* tokens deliberately do not pretend to be flags.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SOURCE = '63be4242235d8d54a4d2a79ba3b33f38b7f3447a'
ATRIUM_BASE = 'd05d951b354c27e5a674cbe0f0757eade3f33607'
SGLANG = Path.home() / 'Documents/Projects/sglang'
REMOVED = ('ATRIUM_SGL_P_HBM', 'ATRIUM_SGL_P_HBM_DEMOTE',
           'ATRIUM_SGL_P_STORE', 'ATRIUM_SGL_STORE_ORDER_GRACE_S',
           'ATRIUM_SGL_P_NATIVE_POST_FILE')
FORBIDDEN_SERVICE = ('--ctx-store', '--ctx-unreadable', '--no-host-moves',
                     'keep_prev_snap=1', 'gen_demote_targets=host_same_node,host_ctx')


def read_yaml(path):
    # Reuse the OS pure-Python PyYAML, as gbrig/aba.py does. No install or venv.
    sys.path.append('/usr/lib/python3/dist-packages')
    import yaml
    return yaml.safe_load(path.read_text())


def validate_native_policy(sglang_repo):
    """Execute only the real pinned validators with CPU stubs, no S imports."""
    source_path = 'python/sglang/srt/arg_groups/pd_disaggregation_hook.py'
    source = subprocess.check_output(
        ['git', '-C', str(sglang_repo), 'show', f'{SOURCE}:{source_path}'], text=True)
    tree = ast.parse(source)
    functions = [x for x in tree.body if isinstance(x, ast.FunctionDef)
                 and x.name in ('_validate_prefill_start', '_validate_prefill_complete')]
    setting = lambda value: SimpleNamespace(get=lambda: value)
    scope = {'ServerArgs': object, 'resolving_view': lambda x: x,
             'envs': SimpleNamespace(SGLANG_DISAGG_STAGING_BUFFER=setting(False),
                 SGLANG_RUST_SERVER=setting(False),
                 SGLANG_DISAGG_PREFILL_START_LOOKAHEAD=setting(1))}
    exec(compile(ast.Module(body=functions, type_ignores=[]), source_path, 'exec'), scope)
    common = dict(disaggregation_transfer_backend='mooncake', attn_cp_size=1,
        enable_pd_role_switch=False, enable_pdmux=False, decoupled_spec_role='null',
        encoder_only=False, language_only=False, enable_hisparse=False,
        disaggregation_decode_host_receive_threshold=1,
        enable_priority_scheduling=False, disable_priority_preemption=True,
        disaggregation_decode_enable_radix_cache=False, enable_hierarchical_cache=False)
    reports = []
    for role, shape in [('prefill', dict(pp_size=8, tp_size=1, dp_size=1,
                         enable_dp_attention=False, dcp_size=1)),
                        ('decode', dict(pp_size=1, tp_size=8, dp_size=2,
                         enable_dp_attention=True, dcp_size=4))]:
        cfg = SimpleNamespace(**common, **shape, disaggregation_mode=role)
        scope['_validate_prefill_start'](cfg)
        try:
            scope['_validate_prefill_complete'](cfg)
        except ValueError as exc:
            refused = str(exc)
        else:
            raise AssertionError(f'{role}: prefill_complete unexpectedly accepted')
        reports.append({'role': role, 'prefill_start': 'PASS',
                        'prefill_complete_refusal': refused,
                        'source': f'{SOURCE}:{source_path}:201-280'})
    return reports


def build():
    native_path = HERE / 'source-native-lhr.yaml'
    native = read_yaml(native_path)
    recipe = copy.deepcopy(native)
    recipe['name'] = 'u8-dstore-gb300-dry-only'
    prefill, decode = recipe['roles']['prefill'], recipe['roles']['decode']
    common = {
        'ATRIUM_SERVICE_ADDR_FILE': '/logs/atrium/service.addr',
        'ATRIUM_LOG_DIR': '/logs/atrium',
        'ATRIUM_SGL_MODEL': 'kimi-k3.1-pro',
        'ATRIUM_SGL_EXPORT_EPOCH': '1',
        'ATRIUM_SGL_MOVER': '1',
        'ATRIUM_NOTIFY_NATIVE': '1',
        'ATRIUM_SGL_NIC_DEVICES': 'mlx5_0:1|mlx5_1:1|mlx5_2:1|mlx5_3:1',
        'SGLANG_PLUGINS': 'atrium',
        'PYTHONPATH': '/aria-atrium/tree:/aria-atrium/plugin_site',
        'TRTLLM_ATRIUM_NATIVE_DIR': '/tmp/atrium-dstore-native',
        # This is SGLang's disaggregation staging, not Atrium's read staging.
        'SGLANG_DISAGG_STAGING_BUFFER': '0',
        'SGLANG_RUST_SERVER': '0',
        'SGLANG_DISAGG_PREFILL_START_LOOKAHEAD': '1',
    }
    for name, role in recipe['roles'].items():
        for key in REMOVED:
            role['env'].pop(key, None)
        role['env'].update(common)
        role['env']['ATRIUM_ROLE'] = 'ctx' if name == 'prefill' else 'gen'
        role['args']['disaggregation-decode-allocation-policy'] = 'prefill_start'
    prefill['env'].update({
        'ATRIUM_SGL_P_RETAIN': '0',
        'ATRIUM_SGL_P_POSTED_WAIT': '0',
        'ATRIUM_SGL_GATE_WAIT_MS': '0',
        'ATRIUM_SGL_P_VERDICT': '1',
        'ATRIUM_SGL_P_NATIVE_POST': '1',
        'ATRIUM_SGL_NIC_POSTERS': '1',
    })
    # P tree exists for the native scheduler/linker, but finished prompts must
    # skip insertion; disabling the tree is not a substitute for this contract.
    decode['args']['disable-radix-cache'] = True
    decode['args']['disaggregation-decode-enable-radix-cache'] = False
    decode['env'].update({
        'ATRIUM_SGL_TP_GEN': '1',
        'ATRIUM_SGL_ARENA_GIB': 'OPEN_Q2_D_HOST_GIB_PER_RANK',
        'ATRIUM_SGL_ARENA_MIRROR': '0',
    })
    # Fixed topology and phase-1 behavior; Q5 must resolve this compact-prompt
    # identity route. Changing it here would choose one of the open alternatives.
    assert decode['env']['SGLANG_PD_DECODE_COMPACT_PROMPT'] == '1'
    recipe['extra_mount'] = [
        'OPEN_INTEGRATED_ATRIUM_TREE:/aria-atrium/tree:ro',
        'OPEN_INTEGRATED_PLUGIN_SITE:/aria-atrium/plugin_site:ro',
    ]
    recipe['sbatch_directives'] = {
        'comment': 'lead=kimi31pro-atrium-maxtput;task=u8-dstore', 'qos': 'short'}
    # The directory is colocated with the existing first-decode frontend; no
    # fifth/head serving node is introduced into gbrig's four-node rig.
    recipe['services'].append({
        'name': 'atrium-directory', 'type': 'generic',
        'command': ['python3', '-B', '-m', 'atrium.service',
            '--bind', 'tcp://0.0.0.0:8790', '--address-file', '/logs/atrium/service.addr',
            '--expect', 'OPEN_INTEGRATED_PARTICIPANT_COUNT',
            '--gen-pool', '--gen', 'pool', '--instance-main', 'gen',
            '--policy', 'lru', '--rewind-tokens', '0', '--validate-export-epoch',
            '--stats-file', '/logs/atrium/service.stats'],
        'placement': {'node': 'first_decode'}, 'start': 'before_workers',
        'critical': True,
        'readiness': {'log': {'pattern': r'\[atrium-svc\].*listening'},
                      'timeout_seconds': 120},
        'env': {'PYTHONPATH': '/aria-atrium/tree', 'PYTHONUNBUFFERED': '1'},
    })
    # P passive-host arenas are required but their NUMA/snapshot budget and
    # integrated daemon entry point are not fixed by Q2. Never substitute the
    # removed K-era arena_daemon (absent from this base) or a zero-byte default.
    contract = {
        'schema': 'u8-dstore-recipe-contract/1',
        'classification': 'offline dry render, no launch qualification',
        'ready_to_boot': False,
        'native_source': str(native_path),
        'native_sha256': hashlib.sha256(native_path.read_bytes()).hexdigest(),
        'sglang_required_base': SOURCE,
        'sglang_overlay': 'OPEN_U8_FIXED_BASE_PLUS_MINIMAL_BRIDGE_PATCH',
        'native_gbrig_runtime': '0ea17cb424 (shape evidence only; not selected)',
        'native_rust_extension': {'commit': '18f0ac81a20ff6e5fa5798729e29eef53777155d',
            'compatibility_with_required_sglang': 'OPEN_ARTIFACT_ABI; inherited pin is not S63'},
        'atrium_audited_base': ATRIUM_BASE,
        'shape': {'cluster': 'lhr', 'gpu': 'GB300', 'nodes': 4, 'gpus_per_node': 4,
            'prefill': {'nodes': 2, 'pp': 8, 'tp': 1, 'layers': [12]*7+[9]},
            'decode': {'nodes': 2, 'tp': 8, 'attn_dp': 2, 'dcp': 4, 'attn_tp': 4}},
        'requirements': {
            'logical_block_tokens': 256, 'native_page_tokens': 64,
            'dcp_member_rows_per_block': 64, 'token_exact_resume': True,
            'prompt_state_only_phase1': True, 'p_retain': False,
            'p_hbm_holds': False, 'p_store': False, 'p_offload': False,
            'p_working_staging': 'GPU', 'generation_scope': 'all members plus state',
            'read_validation': 'data -> reconstruction -> one 8-byte holder read -> per-request verdict',
            'native_poster_mode': 'fixed at boot; no mode file and no Python fallback',
            'demotion': ['D HBM -> own D host (first choice)',
                         'D HBM -> P passive host by direct NIC WRITE (second tier)'],
            'host_to_host_relay': False,
            'no_new_scheduler_wait': True, 'no_read_pins': True,
            'boot_registered_host_ring': 'allowed by shared Q1 correction',
        },
        'open_seams': {
            'Q2': 'Specify/account snapshot HBM/host budget, D per-rank host GiB, P passive-host arena NUMA/count/GiB and exhaustion behavior. No zero or guessed capacity.',
            'Q3': 'U4 integrates shorter-PLAN rebudget before dispatch without waits; no recipe switch implements this.',
            'Q4': 'U1/U4 integrate read-only lease lifetime, not the old timeout-driven queued lease.',
            'Q5': 'U1/U2 choose exact tail encoding and truthful identity route while compact prompt remains native 1; zeros cannot be hashed.',
            'Q6': 'U1/U7 prove all-member/state holder generations with one post-read word and owner incarnation safety; EXPORT_EPOCH alone is insufficient.',
            'Q7': 'U7/U8 asynchronous PP retry must settle old queued transfers and D reservations; no guessed reservation policy.',
            'Q8': 'U3 capture work must be counted and verified by T2/T3, with zero serving overhead still required.',
            'U1_LOGICAL256': 'No logical256 runtime flag exists in audited base; U1 must advertise/validate logical tpb=256 independently of native page-size=64 on every P/D member.',
            'U1_DCP_MEMBERS': 'TP_GEN=1 exists but base caps.py:179-184 rejects attnDP2; U1 must replace head-only singleton semantics with the required two four-member DCP groups.',
            'U5_PASSIVE_HOST': 'Materialize P-only passive host services after Q2, include their count in --expect, route own D host first then direct D HBM->P host. No D passive service; each D rank owns its arena.',
            'U6_NATIVE_POSTER': 'Port ATRIUM_SGL_P_NATIVE_POST=1 from e4baaa451 into the integrated base; require ready poster and notify ABI at boot. Base d05d951b does not read this flag.',
            'U1_STARTUP': 'Requested D-store must fail startup if any required hook/capability is absent; base can fall back to plain SGLang.',
            'ARTIFACT_BINDINGS': 'Pin integrated Atrium tree/plugin metadata and S63+minimal U8 patch; do not reuse gbrig engine-0ea17cb424.patch. Prove/rebuild the inherited rust_tree_core extension (18f0ac81) against the selected runtime; its ABI is not qualified by this dry render.',
        },
    }
    assert prefill['args']['pipeline-parallel-size'] == 8
    assert decode['args']['tensor-parallel-size'] == 8
    assert decode['args']['attn-dp-size'] == 2 and decode['args']['dcp-size'] == 4
    for role in recipe['roles'].values():
        assert role['args']['page-size'] == 64
        assert all(key not in role['env'] for key in REMOVED)
    service_text = json.dumps(recipe['services'])
    assert all(x not in service_text for x in FORBIDDEN_SERVICE)
    return recipe, contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'rendered')
    parser.add_argument('--sglang-repo', type=Path, default=SGLANG,
                        help='Git object store containing the exact S63 base; no checkout is performed')
    args = parser.parse_args()
    recipe, contract = build()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in [('dstore-lhr.dry.yaml', recipe), ('integration-contract.json', contract)]:
        (args.out / name).write_text(json.dumps(payload, indent=2) + '\n')
    checks = {'classification': 'CPU-only dry-render checks',
              'policy': validate_native_policy(args.sglang_repo), 'recipe_invariants': 'PASS',
              'cluster_contact': False, 'gpu_execution': False,
              'runtime_or_performance_claim': False}
    (args.out / 'checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    # Static argv previews exclude srt-slurm's assigned rank/address arguments.
    lines = ['# DRY PREVIEW ONLY: unresolved OPEN_* bindings and contract seams remain.',
             '# Native launcher adds per-node ranks/addresses; these are role arguments, not launch scripts.']
    for name, role in recipe['roles'].items():
        argv = ['python3', '-m', 'sglang.launch_server', '--disaggregation-mode', name]
        for key, value in role['args'].items():
            if value is False or value is None:
                continue
            argv.append('--' + key)
            if value is not True:
                argv.extend(str(x) for x in value) if isinstance(value, list) else argv.append(str(value))
        lines += [f'\n# {name}', '# environment: ' + shlex.join(f'{k}={v}' for k,v in role['env'].items()),
                  '# argv: ' + shlex.join(argv)]
    lines += ['\n# directory argv: ' + shlex.join(recipe['services'][-1]['command'])]
    (args.out / 'command-preview.txt').write_text('\n'.join(lines) + '\n')
    print('PASS: native GB300 shape, retired flags absent, fixed-S prefill_start validators.')
    print('DRY ONLY: integration-contract.json lists the unresolved launch bindings; no GPU or cluster calls.')


if __name__ == '__main__':
    main()
