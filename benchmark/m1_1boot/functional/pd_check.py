#!/usr/bin/env python3
"""One real SGLang P/D boot, control-file OFF -> ON -> OFF; no speed claim."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proof import ATRIUM_COMMIT, ATRIUM_TREE, read_logs, snapshot, validate


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.part-' + str(os.getpid()))
    tmp.write_text(json.dumps(value, sort_keys=True) + '\n')
    os.replace(tmp, path)


def identity(pid):
    # Record Linux start ticks as well as PID to make accidental PID reuse visible.
    text = Path(f'/proc/{pid}/stat').read_text()
    return {'pid': pid, 'start_ticks': text.rsplit(')', 1)[1].split()[19]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--atrium', required=True)
    parser.add_argument('--engine-revision', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert Path(args.atrium).name == ATRIUM_COMMIT, 'incorrect pinned Atrium directory'
    control = out / 'control.json'
    atomic_json(control, {'arm': 'OFF1', 'SGLANG_K31_M1': 'off',
                         'SGLANG_DSA_PREFILL_H8': '0', 'SGLANG_K31_IDX_R1210': ''})
    env = dict(os.environ)
    for key in ('ATRIUM_SGL_P_NATIVE_POST', 'ATRIUM_SGL_P_NATIVE_POST_FILE',
                'SGLANG_PP_F2_CTL_FILE', 'SGLANG_K31_R1210_CTL_FILE',
                'SGLANG_K31_M1', 'SGLANG_M1_LINKER_FINISH_AT_RESULT',
                'SGLANG_M1_LINKER_COW_NO_WAIT'):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        SGLANG_PLUGINS='atrium', PYTHONPATH=str(root/'engine/python')+':'+args.atrium+':'+str(root/'plugin_site'),
        SGLANG_JIT_CACHE_DIR=str(root/'jit'), ATRIUM_SERVICE_ADDR_FILE=str(out/'service.addr'),
        ATRIUM_LOG_DIR=str(out/'atrium'), ATRIUM_SGL_MODEL='m1-1boot-functional-8layers',
        ATRIUM_SGL_STATS_S='2', ATRIUM_NOTIFY_NATIVE='1', ATRIUM_SGL_ARENA_GIB='0',
        ATRIUM_SGL_NIC_DEVICES='mlx5_0:1|mlx5_1:1|mlx5_2:1|mlx5_3:1', ATRIUM_SGL_ARENA_MIRROR='0',
        SGLANG_K31_IDX_R1210='', SGLANG_DSA_PREFILL_H8='0', SGLANG_DISABLE_CUDNN_CHECK='1',
        SGLANG_MOONCAKE_CUSTOM_MEM_POOL='True', MC_FORCE_MNNVL='1', NCCL_MNNVL_ENABLE='1',
        NCCL_CUMEM_ENABLE='1', WITH_NVIDIA_PEERMEM='0', UCX_MEM_MMAP_HOOK_MODE='none')
    native = list(Path('/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core').glob('*.so'))
    assert native, 'image tree extension absent'
    for source in native:
        target = root/'engine/python/sglang/srt/mem_cache/rust_tree_core'/source.name
        if not target.exists():
            target.symlink_to(source)
    base = [sys.executable, '-B', '-m', 'sglang.launch_server', '--model-path', str(root/'model'),
        '--load-format', 'dummy', '--skip-tokenizer-init', '--host', '127.0.0.1', '--dtype', 'bfloat16',
        '--moe-runner-backend', 'triton', '--disable-flashinfer-autotune',
        '--cuda-graph-backend-decode', 'disabled', '--cuda-graph-backend-prefill', 'disabled',
        '--mem-fraction-static', '.45', '--max-total-tokens', '8192', '--max-running-requests', '4',
        '--max-mamba-cache-size', '32', '--chunked-prefill-size', '2048', '--page-size', '64',
        '--mamba-track-interval', '256', '--mamba-ssm-dtype', 'float32',
        '--dsa-prefill-backend', 'trtllm', '--dsa-decode-backend', 'trtllm', '--kv-cache-dtype', 'fp8_e4m3',
        '--disaggregation-transfer-backend', 'mooncake', '--watchdog-timeout', '600']
    children = {}
    status = {'schema': 'm1-1boot-real-pd/1', 'passed': False,
        'scope': 'Real SGLang P PP2 + D TP2/attention-DP2; one GB300 node/four GPUs; served ctx-store/passive arena; synthetic 8-layer/16-expert BF16 dummy weights; FP8 KV/page64. Functional completion/route check only.',
        'atrium_commit': ATRIUM_COMMIT, 'atrium_tree': ATRIUM_TREE,
        'engine_revision': args.engine_revision,
        'model_sha256': hashlib.sha256((root/'model/config.json').read_bytes()).hexdigest(),
        'posters': 4, 'post_split': 'count', 'arena_keep_gpus': True,
        'server_starts': {}, 'phases': [],
        'control_writes': [], 'performance_measured': False, 'started_utc': time.time()}

    def save():
        atomic_json(out/'RESULT.json', status)

    def spawn(name, command, child_env):
        stdout, stderr = (out/(name+'.out')).open('w'), (out/(name+'.err')).open('w')
        proc = subprocess.Popen(command, env=child_env, stdout=stdout, stderr=stderr, start_new_session=True)
        children[name] = (proc, stdout, stderr)
        status['server_starts'][name] = status['server_starts'].get(name, 0) + 1
        (out/(name+'.pid')).write_text(str(proc.pid)+'\n')
        return proc

    def alive():
        dead = {name: proc.returncode for name, (proc, _, _) in children.items() if proc.poll() is not None}
        assert not dead, 'server exited: ' + repr(dead)
        return {name: identity(proc.pid) for name, (proc, _, _) in children.items()}

    def request(port, path, data=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}'+path,
            data=None if data is None else json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=180) as response:
            return response.read().decode()

    turn_id = 0
    tokens = [100 + (j % 1000) for j in range(4096)]

    def turn(kind, flush=True, short=False):
        nonlocal tokens, turn_id
        alive()
        if flush:
            request(31280, '/flush_cache', {})
        tid = turn_id
        turn_id += 1
        inputs = [10000+tid]*64 if short else tokens+[2000+(tid%1000)]*64
        body = {'input_ids': inputs, 'sampling_params': {'max_new_tokens': 8, 'temperature': 0, 'ignore_eos': True},
                'stream': False, 'bootstrap_host': '127.0.0.1', 'bootstrap_port': 32098,
                'bootstrap_room': (os.getpid()<<12)+tid}
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            prefill = pool.submit(request, 31280, '/generate', body)
            decode = pool.submit(request, 31281, '/generate', body)
            pr, dr = json.loads(prefill.result()), json.loads(decode.result())
        generated = dr.get('output_ids')
        assert isinstance(generated, list) and len(generated) == 8, 'decode did not return eight token ids'
        if not short:
            tokens = inputs+generated
        alive()
        return {'id': tid, 'kind': kind, 'start_utc': started, 'end_utc': time.time(), 'input_tokens': len(inputs), 'P': pr, 'D': dr}

    def settle_snapshot(phase, key):
        # Atrium maybe_log is hardcoded to 30 s in the pinned source. A bounded
        # no-cache-hit proof request triggers complete cumulative logs afterward.
        time.sleep(31)
        phase.setdefault('proof_flush', []).append(turn(key, flush=False, short=True))
        time.sleep(1)
        value = snapshot(out, phase['arm'])
        assert set(value['counts']) == {'0', '1'}, 'complete stage statistics absent'
        return value

    try:
        spawn('service', [sys.executable, '-B', '-m', 'atrium.service', '--bind', 'tcp://0.0.0.0:32090',
            '--address-file', str(out/'service.addr'), '--expect', '2', '--policy', 'lru', '--ctx-store',
            '--rewind-tokens', '0', '--set', 'keep_prev_snap=1', '--ctx-unreadable', '--no-host-moves',
            '--lease-timeout-s', '600', '--stats-file', str(out/'service.stats')], env)
        # The pinned daemon otherwise hides CUDA devices, but its UCX cuda_copy
        # transport still enumerates them. Keep the claim's visibility so UCX
        # initializes normally; the arena's registered storage remains host RAM.
        spawn('arena', [sys.executable, '-B', '-m', 'atrium.adapters.sglang.arena_daemon', '--gib', '4',
            '--socket', '0', '--rails', '1', '--service', 'file:'+str(out/'service.addr'),
            '--state-frac', '.5', '--keep-gpus'], env)
        penv = dict(env, ATRIUM_ROLE='ctx', ATRIUM_SGL_NIC_POSTERS='4', ATRIUM_SGL_NIC_POST_SPLIT='count',
            ATRIUM_SGL_P_HBM='1', ATRIUM_SGL_P_HBM_DEMOTE='1', ATRIUM_SGL_P_STORE='1', ATRIUM_SGL_DRAFT='0',
            ATRIUM_SGL_P_NATIVE_POST_FILE=str(out/'native-post.{pid}.txt'),
            ATRIUM_SGL_LOAD_FENCE='1', ATRIUM_SGL_P_FENCE_ON_FREE='0',
            SGLANG_M1_LINKER_FINISH_AT_RESULT='0', SGLANG_M1_LINKER_COW_NO_WAIT='0',
            SGLANG_PP_F2_CTL_FILE=str(control), SGLANG_K31_R1210_CTL_FILE=str(control),
            SGLANG_PP_LAYER_PARTITION='4,4')
        spawn('prefill', base+['--port', '31280', '--base-gpu-id', '0', '--tensor-parallel-size', '1',
            '--pipeline-parallel-size', '2', '--disaggregation-mode', 'prefill',
            '--disaggregation-bootstrap-port', '32098', '--mamba-radix-cache-strategy', 'extra_buffer'], penv)
        spawn('decode', base+['--port', '31281', '--base-gpu-id', '2', '--tensor-parallel-size', '2',
            '--attn-dp-size', '2', '--ep-size', '2', '--disaggregation-mode', 'decode', '--disable-radix-cache'],
            dict(env, ATRIUM_ROLE=''))
        save()
        deadline = time.monotonic()+900
        while True:
            alive()
            try:
                request(31280, '/health'); request(31281, '/health')
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise RuntimeError('startup exceeded 15 min')
                time.sleep(5)
        status['ready_utc'] = time.time()
        for arm, enabled in (('OFF1', False), ('ON', True), ('OFF2', False)):
            phase = {'arm': arm, 'enabled': enabled, 'transitions': [], 'requests': [], 'processes_before': alive()}
            status['phases'].append(phase)
            value = {'arm': arm, 'SGLANG_K31_M1': 'on' if enabled else 'off',
                     'SGLANG_DSA_PREFILL_H8': '0', 'SGLANG_K31_IDX_R1210': ''}
            atomic_json(control, value)
            status['control_writes'].append({'utc': time.time(), 'path': str(control), 'value': value})
            save()
            # Actual external cache hits also drive Atrium's next-load file
            # handshake. These untimed boundary requests are excluded below.
            for attempt in range(8):
                phase['transitions'].append(turn('transition-'+arm))
                time.sleep(2)
                snap = snapshot(out, arm)
                if set(snap['ack']) == {'0', '1'} and all(
                        item['record'].get('m1') == enabled for item in snap['ack'].values()):
                    break
            else:
                raise RuntimeError(arm+': target ACK absent after eight transition requests')
            phase['baseline'] = settle_snapshot(phase, 'baseline-flush')
            for number in range(6):
                phase['requests'].append(turn('checked-'+arm))
                time.sleep(2)
                save()
            phase['final'] = settle_snapshot(phase, 'final-flush')
            phase['processes_after'] = alive()
            phase['native_files'] = {path.name: path.read_text() for path in out.glob('native-post.*.txt')}
            save()
        proof = validate(status, read_logs(out))
        atomic_json(out/'LOG-PROOF.json', proof)
        assert proof['passed'], repr(proof['issues'])
        status['passed'] = True
    except BaseException as error:
        status['error'] = repr(error)
        raise
    finally:
        status['finished_utc'] = time.time()
        save()
        # Stop only process groups created and recorded by this harness.
        for proc, _, _ in reversed(list(children.values())):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc, stdout, stderr in children.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            stdout.close(); stderr.close()


if __name__ == '__main__':
    main()
