"""ncclinit.py RUN_DIR [ARM,ARM,...] (TOOLS20; inside the V6f container on one 4-GPU node, no server; ~40 s per arm).
Why is NCCL's first ncclCommInitRank 19.3 s on Rubin ("Init timings ... kernels 18.65", tools19/README.md §3)?
Per arm: 4 fresh worker processes (one per GPU) import torch the way the server does (torch pulls the pip libnccl.so.2),
create the CUDA context, load NCCL through ctypes (soname libnccl.so.2, or an explicit library first, which torch's own
NEEDED entry then resolves to, like LD_PRELOAD), exchange the unique id through a file, start together and time
ncclCommInitRank, then one fp32 all-reduce (sha of the result) and a second comm init. Each worker records wall and CPU
seconds of the init, which NCCL / CUDA / JIT libraries are mapped afterwards, and NCCL's own "Init timings" line
(NCCL_DEBUG=INFO, SUBSYS=INIT). For the first arm py-spy dump --native samples rank 0 during the init (the worker allows
any tracer with PR_SET_PTRACER). The parent also lists the SASS / PTX archs of both NCCL libraries (cuobjdump).
Arms: lazy (image env), lazy2 (repeat), eager (CUDA_MODULE_LOADING=EAGER), sys (system NCCL 2.32.7 loaded first),
cfill / cwarm (CUDA JIT cache on, empty then warm), ecfill / ecwarm (EAGER + JIT cache), ldir (CUDA_MODULE_DATA_LOADING
=EAGER only). Writes RUN/<arm>/r<k>.json + .log, RUN/summary.txt (text, < 20 KB)."""
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

PY = '/opt/sglang/bin/python3' if os.path.exists('/opt/sglang/bin/python3') else sys.executable
PIPNCCL = '/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2'
SYSNCCL = '/usr/lib/aarch64-linux-gnu/libnccl.so.2'
B107 = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/tools20/nccl/v2.30.7-1-sm107/libnccl.so.2'
CUOBJ = '/usr/local/cuda-13.4/bin/cuobjdump'
NR = 4


def arms(run):
    cc = os.path.join('/tmp', 't20-cudacache-%d' % os.getpid())  # node-local, removed at the end
    ce = cc + '-e'
    c = {'CUDA_CACHE_DISABLE': '0', 'CUDA_CACHE_MAXSIZE': '4294967296'}
    return {
        'lazy': {}, 'lazy2': {},
        'eager': {'CUDA_MODULE_LOADING': 'EAGER'},
        'sys': {'T20_NCCL': SYSNCCL}, 'sys2': {'T20_NCCL': SYSNCCL},
        'cfill': c | {'CUDA_CACHE_PATH': cc}, 'cwarm': c | {'CUDA_CACHE_PATH': cc},
        'ecfill': c | {'CUDA_CACHE_PATH': ce, 'CUDA_MODULE_LOADING': 'EAGER'},
        'ecwarm': c | {'CUDA_CACHE_PATH': ce, 'CUDA_MODULE_LOADING': 'EAGER'},
        'ldir': {'CUDA_MODULE_DATA_LOADING': 'EAGER'},
        'b107': {'T20_NCCL': B107}, 'b107b': {'T20_NCCL': B107}, 'b107c': {'T20_NCCL': B107}, 'lazy3': {},
    }, (cc, ce)


class UID(ctypes.Structure):
    _fields_ = [('internal', ctypes.c_byte * 128)]


def worker(d, rank):
    """One rank: d = arm dir. Writes d/r<rank>.json."""
    t_proc = time.time()
    out = {'rank': rank, 'pid': os.getpid()}
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(0x59616d61, ctypes.c_ulong(-1 & 0xffffffffffffffff), 0, 0, 0)  # PR_SET_PTRACER_ANY (py-spy)
    except OSError:
        pass
    pre = os.environ.get('T20_NCCL')
    if pre:
        ctypes.CDLL(pre, mode=ctypes.RTLD_GLOBAL)
    t0 = time.time()
    import torch
    t1 = time.time()
    torch.cuda.set_device(rank)
    x = torch.ones(1, device='cuda')
    torch.cuda.synchronize()
    t2 = time.time()
    # first-use cost of torch kernels (lazy module loading of sm_100 SASS on sm_107): first vs second call, synced
    y = torch.randn(1 << 16, device='cuda')
    ops = [torch.exp, torch.log1p, torch.sin, torch.cos, torch.tanh, torch.sigmoid, torch.relu, torch.erf,
           torch.sqrt, torch.rsqrt, lambda v: torch.cumsum(v, 0), lambda v: torch.sort(v)[0],
           lambda v: torch.topk(v, 20)[0], lambda v: torch.softmax(v, 0), lambda v: v.sum(), lambda v: v.amax(),
           lambda v: torch.clamp(v, -1, 1), lambda v: v.to(torch.bfloat16), lambda v: v.argmax(),
           lambda v: torch.nn.functional.gelu(v)]
    torch.cuda.synchronize()
    f1 = f2 = 0.0
    for op in ops:
        s0 = time.time(); op(y); torch.cuda.synchronize(); s1 = time.time(); op(y); torch.cuda.synchronize()
        f1 += s1 - s0; f2 += time.time() - s1
    lib = ctypes.CDLL(pre or 'libnccl.so.2')
    ver = ctypes.c_int()
    lib.ncclGetVersion(ctypes.byref(ver))
    uid = UID()
    uf = os.path.join(d, 'uid')
    if rank == 0:
        assert lib.ncclGetUniqueId(ctypes.byref(uid)) == 0
        with open(uf + '.tmp', 'wb') as f:
            f.write(bytes(uid.internal))
        os.rename(uf + '.tmp', uf)
    else:
        while not os.path.exists(uf):
            time.sleep(0.01)
        ctypes.memmove(uid.internal, open(uf, 'rb').read(), 128)
    open(os.path.join(d, 'rdy%d' % rank), 'w').close()
    while len(glob.glob(os.path.join(d, 'rdy*'))) < NR:
        time.sleep(0.005)
    comm = ctypes.c_void_p()
    if rank == 0:
        open(os.path.join(d, 'initstart'), 'w').write(str(os.getpid()))
    c0, tt0, w0 = time.process_time(), time.thread_time(), time.time()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), NR, uid, rank)
    w1, c1, tt1 = time.time(), time.process_time(), time.thread_time()
    if rank == 0:
        open(os.path.join(d, 'initend'), 'w').close()
    maps = sorted({ln.split()[-1] for ln in open('/proc/self/maps') if re.search(
        r'nccl|ptxjit|nvrtc|libcuda\.so|nvJitLink', ln) and '/' in ln})
    g = torch.Generator(device='cuda').manual_seed(1234 + rank)
    a = torch.randn(1 << 22, device='cuda', generator=g)
    b = torch.empty_like(a)
    s = torch.cuda.current_stream().cuda_stream
    a0 = time.time()
    r2 = lib.ncclAllReduce(ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()), ctypes.c_size_t(a.numel()),
                           7, 0, comm, ctypes.c_void_p(s))
    torch.cuda.synchronize()
    a1 = time.time()
    sha = hashlib.sha256(b.cpu().numpy().tobytes()).hexdigest()[:16]
    # bitwise suite: bf16 / fp32 sum all-reduce at 8 KB-64 MB (LL / LL128 / Simple, ring / tree / NVLS as tuned) and a
    # bf16 all-gather; one sha per call, folded into ar_suite (compare arms, not versions)
    suite = []
    for dt_, nb in ((torch.bfloat16, 9), (torch.float32, 7)):
        for n_ in (4096, 32768, 524288, 1 << 23, 1 << 25):
            x_ = torch.randn(n_, device='cuda', generator=g).to(dt_)
            y_ = torch.empty_like(x_)
            lib.ncclAllReduce(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(n_),
                              nb, 0, comm, ctypes.c_void_p(s))
            torch.cuda.synchronize()
            suite.append(hashlib.sha256(y_.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12])
    x_ = torch.randn(1 << 20, device='cuda', generator=g).to(torch.bfloat16)
    y_ = torch.empty(NR << 20, device='cuda', dtype=torch.bfloat16)
    lib.ncclAllGather(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(1 << 20), 9, comm,
                      ctypes.c_void_p(s))
    torch.cuda.synchronize()
    suite.append(hashlib.sha256(y_.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12])
    ar_suite = hashlib.sha256(' '.join(suite).encode()).hexdigest()[:16]
    # T20_LAT=1: per-call latency of small collectives (decode-step shapes, e.g. the [4,1] shard-key all-gather):
    # eager (1000 back-to-back calls) and CUDA-graph replay (20 calls per graph, 50 replays), us/call by CUDA events
    lat = {}
    if os.environ.get('T20_LAT') == '1':
        def coll(kind, x_, y_, n_, nb):
            st_ = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            if kind == 'ag':
                lib.ncclAllGather(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(n_), nb, comm, st_)
            else:
                lib.ncclAllReduce(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(n_), nb, 0, comm, st_)
        for kind, dt_, nb, n_ in (('ag', torch.int64, 4, 4), ('ag', torch.float32, 7, 4), ('ag', torch.bfloat16, 9, 4096),
                                  ('ar', torch.float32, 7, 8), ('ar', torch.bfloat16, 9, 4096), ('ar', torch.bfloat16, 9, 1 << 16)):
            x_ = torch.ones(n_, device='cuda', dtype=dt_)
            y_ = torch.empty(n_ * NR if kind == 'ag' else n_, device='cuda', dtype=dt_)
            for _ in range(100):
                coll(kind, x_, y_, n_, nb)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(1000):
                coll(kind, x_, y_, n_, nb)
            e1.record()
            torch.cuda.synchronize()
            eag = 1000 * e0.elapsed_time(e1) / 1000
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(20):
                    coll(kind, x_, y_, n_, nb)
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            e0.record()
            for _ in range(50):
                gr.replay()
            e1.record()
            torch.cuda.synchronize()
            lat['%s-%s-%d' % (kind, str(dt_).split('.')[-1], n_)] = (round(eag, 2), round(1000 * e0.elapsed_time(e1) / 1000, 2))
    comm2 = ctypes.c_void_p()
    uid2 = UID()  # second comm init: a fresh id from rank 0 through a second file
    uf2 = os.path.join(d, 'uid2')
    if rank == 0:
        lib.ncclGetUniqueId(ctypes.byref(uid2))
        with open(uf2 + '.tmp', 'wb') as f:
            f.write(bytes(uid2.internal))
        os.rename(uf2 + '.tmp', uf2)
    else:
        while not os.path.exists(uf2):
            time.sleep(0.01)
        ctypes.memmove(uid2.internal, open(uf2, 'rb').read(), 128)
    i0 = time.time()
    rc3 = lib.ncclCommInitRank(ctypes.byref(comm2), NR, uid2, rank)
    i1 = time.time()
    out.update(nccl_version=ver.value, rc=rc, rc_ar=r2, rc2=rc3, py_start_s=round(t0 - t_proc, 2),
               import_torch_s=round(t1 - t0, 2), ctx_s=round(t2 - t1, 2), torch_first_ms=round(1000 * f1 / len(ops), 2), torch_second_ms=round(1000 * f2 / len(ops), 3), init_s=round(w1 - w0, 3),
               init_cpu_s=round(c1 - c0, 3), init_thread_cpu_s=round(tt1 - tt0, 3), ar1_s=round(a1 - a0, 4),
               ar_sha=sha, ar_suite=ar_suite, suite=suite, lat=lat, init2_s=round(i1 - i0, 3), maps=maps, cap=list(torch.cuda.get_device_capability()),
               torch=torch.__version__, env={k: os.environ.get(k) for k in (
                   'CUDA_MODULE_LOADING', 'CUDA_MODULE_DATA_LOADING', 'CUDA_CACHE_DISABLE', 'CUDA_CACHE_PATH',
                   'CUDA_FORCE_PTX_JIT', 'CUDA_DISABLE_PTX_JIT', 'T20_NCCL', 'NCCL_CUMEM_ENABLE')})
    lib.ncclCommDestroy(comm2)
    lib.ncclCommDestroy(comm)
    with open(os.path.join(d, 'r%d.json' % rank), 'w') as f:
        json.dump(out, f)


def spy(d, pid, k):
    exe = shutil.which('py-spy') or '/opt/sglang/bin/py-spy'
    r = subprocess.run([exe, 'dump', '--native', '--pid', str(pid)], capture_output=True, text=True, timeout=30)
    txt = r.stdout + r.stderr
    open(os.path.join(d, 'pyspy%d.txt' % k), 'w').write(txt)
    # condensed: the main thread's first 25 frames
    lines = [ln.strip() for ln in txt.splitlines()]
    out, on = [], False
    for ln in lines:
        if ln.startswith('Thread') and not out:
            on = True
        elif ln.startswith('Thread') and out:
            break
        if on:
            out.append(ln[:160])
    return '\n'.join(out[:26]) or txt[:600]


def run_arm(run, name, env_add, sample):
    d = os.path.join(run, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    env = dict(os.environ) | env_add | {'NCCL_DEBUG': 'INFO', 'NCCL_DEBUG_SUBSYS': 'INIT'}
    procs = []
    t0 = time.time()
    for r in range(NR):
        lg = open(os.path.join(d, 'r%d.log' % r), 'w')
        procs.append(subprocess.Popen([PY, os.path.abspath(__file__), '--worker', d, str(r)], env=env, stdout=lg,
                                      stderr=subprocess.STDOUT))
    spies = []
    if sample:
        while not os.path.exists(os.path.join(d, 'initstart')) and time.time() - t0 < 180:
            time.sleep(0.05)
        if os.path.exists(os.path.join(d, 'initstart')):
            pid = int(open(os.path.join(d, 'initstart')).read())
            s0 = time.time()
            for k, at in enumerate((1.5, 4, 7, 10, 13)):
                while time.time() - s0 < at:
                    time.sleep(0.05)
                if os.path.exists(os.path.join(d, 'initend')):
                    break
                try:
                    spies.append('--- sample %d at +%.1f s\n%s' % (k, time.time() - s0, spy(d, pid, k)))
                except Exception as e:  # noqa: BLE001
                    spies.append('--- sample %d failed %r' % (k, e))
    for p in procs:
        try:
            p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            p.kill()
    res = []
    for r in range(NR):
        try:
            res.append(json.load(open(os.path.join(d, 'r%d.json' % r))))
        except (OSError, ValueError):
            res.append({'rank': r, 'err': open(os.path.join(d, 'r%d.log' % r)).read()[-800:]})
    tim = []
    for r in range(NR):
        for ln in open(os.path.join(d, 'r%d.log' % r), errors='replace'):
            if 'Init timings' in ln:
                tim.append(ln.split('NCCL INFO ', 1)[-1].strip()[:220])
    return res, tim, spies, time.time() - t0


def cuobj(lib):
    out = {}
    for flag in ('--list-elf', '--list-ptx'):
        try:
            r = subprocess.run([CUOBJ, flag, lib], capture_output=True, text=True, timeout=300)
            archs = re.findall(r'\.(sm_\d+[af]?|compute_\d+[af]?)\.', r.stdout)
            cnt = {}
            for a in archs:
                cnt[a] = cnt.get(a, 0) + 1
            out[flag] = cnt or (r.stdout + r.stderr)[:300]
        except Exception as e:  # noqa: BLE001
            out[flag] = repr(e)
    return out


def main():
    run = sys.argv[1]
    os.makedirs(run, exist_ok=True)
    table, (cc, ce) = arms(run)
    names = sys.argv[2].split(',') if len(sys.argv) > 2 else ['lazy', 'eager', 'sys', 'cfill', 'cwarm', 'lazy2']
    summ = open(os.path.join(run, 'summary.txt'), 'w')

    def say(*a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        summ.write(line + '\n')
        summ.flush()

    say('ncclinit', time.strftime('%FT%TZ', time.gmtime()), 'host', os.uname().nodename, 'arms', names)
    for lib in (PIPNCCL, SYSNCCL):
        say('LIB', lib, os.path.realpath(lib), os.path.getsize(os.path.realpath(lib)) if os.path.exists(lib) else '-')
    try:
        for i, n in enumerate(names):
            res, tim, spies, wall = run_arm(run, n, table[n], sample=(i == 0))
            r0 = res[0]
            say('ARM %-7s wall %5.1f s env %s' % (n, wall, table[n]))
            for r in res:
                say('  r%d' % r['rank'], {k: r.get(k) for k in ('nccl_version', 'rc', 'init_s', 'init_cpu_s',
                                                               'init_thread_cpu_s', 'init2_s', 'import_torch_s',
                                                               'ctx_s', 'torch_first_ms', 'torch_second_ms', 'ar1_s', 'ar_sha', 'ar_suite', 'err')})
                if r.get('lat'):
                    say('    lat (eager us/call, graph us/call)', r['lat'])
            say('  maps r0', r0.get('maps'))
            for t in tim[:4]:
                say('  ' + t)
            if n in ('cfill', 'cwarm', 'ecfill', 'ecwarm'):
                p = table[n]['CUDA_CACHE_PATH']
                fs = [os.path.join(a, f) for a, _, b in os.walk(p) for f in b]
                say('  cache %s files %d bytes %d' % (p, len(fs), sum(os.path.getsize(f) for f in fs)))
            for s in spies:
                say(s)
        say('CUOBJ pip', cuobj(PIPNCCL))
        say('CUOBJ sys', cuobj(SYSNCCL))
    finally:
        for p in (cc, ce):
            if p.startswith('/tmp/t20-cudacache-'):
                shutil.rmtree(p, ignore_errors=True)
    say('DONE', time.strftime('%FT%TZ', time.gmtime()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        main()
