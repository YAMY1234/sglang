"""ncclinit.py RUN_DIR [ARM,ARM,...] (TOOLS20; inside the V6f container on one 4-GPU node, no server; ~40 s per arm).
TOOLS21 (12-17) changes, after the tools20-ncclat hang (tools21/README.md §1):
- Root cause: with T20_LAT=1 the last CUDA graph (NCCL collectives captured on `comm`) was still alive at
  ncclCommDestroy(comm); NCCL's commDestroySync loops "until all graphs referencing us die" (localPersistentRefs), so
  every rank blocked forever after the arm's work was done. The latency cases now run in lat_cases(), which drops each
  graph, gc.collect()s and synchronizes before returning, so no graph can hold `comm` at destroy.
- Each rank writes RUN/<arm>/phase<k> (last phase reached) and its C stdout is line-buffered (NCCL INFO lines were cut at
  the 8 KB stdio block, which made the hang look like it was in channel setup).
- Per-arm watchdog in the parent: one deadline per arm (T21_ARM_S, default 150 s). On expiry it records each rank's phase,
  py-spy-dumps the live ranks (20 s cap each), SIGKILLs exactly its own 4 worker PIDs, prints ARM <name> HUNG and skips the
  remaining arms (T21_CONTINUE=1 runs them anyway). Exit: 0 all arms ok, 5 an arm hung, 6 an arm failed (rank error).
- py-spy sampling of the first arm's init is opt-in (T21_SPY=1); it ptrace-stops rank 0 during init.
- `--selftest` (no GPU, no torch): fake workers exercise the watchdog (T21_FAKE_HANG=<phase>[:rank]).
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
import gc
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
ARM_S = float(os.environ.get('T21_ARM_S', '150'))


def phase(d, rank, name):
    """Last phase reached by this rank (one small file per rank, rewritten; read by the watchdog)."""
    with open(os.path.join(d, 'phase%d' % rank), 'w') as f:
        f.write('%s %.3f\n' % (name, time.time()))
    print('T21 PHASE r%d %s' % (rank, name), flush=True)


def fake_hang(rank, name):
    """--selftest / T21_FAKE_HANG=<phase>[:rank]: block forever at that phase (all ranks unless :rank is given)."""
    fh = os.environ.get('T21_FAKE_HANG', '')
    p, _, r = fh.partition(':')
    if p == name and (r == '' or int(r) == rank):
        while True:
            time.sleep(1)


def line_buffer_c_stdout():
    """NCCL INFO goes through C stdio to stdout (a file here, so 8 KB block-buffered): make it line-buffered."""
    try:
        libc = ctypes.CDLL(None)
        libc.setvbuf(ctypes.c_void_p.in_dll(libc, 'stdout'), None, 1, 0)  # _IOLBF
    except (OSError, ValueError, AttributeError):
        pass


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


def lat_cases(lib, comm, torch, d, rank):
    """T20_LAT=1: per-call latency of small collectives (decode-step shapes, e.g. the [4,1] shard-key all-gather):
    eager (1000 back-to-back calls) and CUDA-graph replay (20 calls per graph, 50 replays), us/call by CUDA events.
    TOOLS21: every graph is dropped (del + gc + sync) before the next case and before return: a live graph holding NCCL
    work on `comm` makes ncclCommDestroy(comm) wait forever (commDestroySync localPersistentRefs loop)."""
    lat = {}

    def coll(kind, x_, y_, n_, nb):
        st_ = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if kind == 'ag':
            lib.ncclAllGather(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(n_), nb, comm, st_)
        else:
            lib.ncclAllReduce(ctypes.c_void_p(x_.data_ptr()), ctypes.c_void_p(y_.data_ptr()), ctypes.c_size_t(n_), nb, 0, comm, st_)
    for kind, dt_, nb, n_ in (('ag', torch.int64, 4, 4), ('ag', torch.float32, 7, 4), ('ag', torch.bfloat16, 9, 4096),
                              ('ar', torch.float32, 7, 8), ('ar', torch.bfloat16, 9, 4096), ('ar', torch.bfloat16, 9, 1 << 16)):
        key = '%s-%s-%d' % (kind, str(dt_).split('.')[-1], n_)
        phase(d, rank, 'lat:' + key)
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
        lat[key] = (round(eag, 2), round(1000 * e0.elapsed_time(e1) / 1000, 2))
        del gr
        gc.collect()
        torch.cuda.synchronize()
    phase(d, rank, 'lat:graphs-freed')
    return lat


def worker(d, rank):
    """One rank: d = arm dir. Writes d/r<rank>.json."""
    line_buffer_c_stdout()
    t_proc = time.time()
    out = {'rank': rank, 'pid': os.getpid()}
    phase(d, rank, 'start')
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
    phase(d, rank, 'torch-first-use')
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
    phase(d, rank, 'uid')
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
    phase(d, rank, 'rdy-barrier')
    while len(glob.glob(os.path.join(d, 'rdy*'))) < NR:
        time.sleep(0.005)
    comm = ctypes.c_void_p()
    if rank == 0:
        open(os.path.join(d, 'initstart'), 'w').write(str(os.getpid()))
    phase(d, rank, 'init')
    c0, tt0, w0 = time.process_time(), time.thread_time(), time.time()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), NR, uid, rank)
    w1, c1, tt1 = time.time(), time.process_time(), time.thread_time()
    if rank == 0:
        open(os.path.join(d, 'initend'), 'w').close()
    maps = sorted({ln.split()[-1] for ln in open('/proc/self/maps') if re.search(
        r'nccl|ptxjit|nvrtc|libcuda\.so|nvJitLink', ln) and '/' in ln})
    phase(d, rank, 'ar1')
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
    phase(d, rank, 'suite')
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
    lat = lat_cases(lib, comm, torch, d, rank) if os.environ.get('T20_LAT') == '1' else {}
    comm2 = ctypes.c_void_p()
    uid2 = UID()  # second comm init: a fresh id from rank 0 through a second file
    uf2 = os.path.join(d, 'uid2')
    phase(d, rank, 'uid2')
    if rank == 0:
        lib.ncclGetUniqueId(ctypes.byref(uid2))
        with open(uf2 + '.tmp', 'wb') as f:
            f.write(bytes(uid2.internal))
        os.rename(uf2 + '.tmp', uf2)
    else:
        while not os.path.exists(uf2):
            time.sleep(0.01)
        ctypes.memmove(uid2.internal, open(uf2, 'rb').read(), 128)
    phase(d, rank, 'init2')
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
    # results first, so a hang in destroy still leaves the numbers
    with open(os.path.join(d, 'r%d.json' % rank), 'w') as f:
        json.dump(out, f)
    phase(d, rank, 'destroy2')
    lib.ncclCommDestroy(comm2)
    gc.collect()
    phase(d, rank, 'destroy1')
    lib.ncclCommDestroy(comm)
    phase(d, rank, 'done')


def fake_worker(d, rank):
    """--selftest worker: the same file protocol (uid, rdy barrier, phases, r<k>.json), no torch / CUDA / NCCL."""
    line_buffer_c_stdout()
    for name in ('start', 'torch-first-use', 'uid', 'rdy-barrier', 'init', 'ar1', 'suite', 'lat:ag-int64-4', 'uid2',
                 'init2'):
        phase(d, rank, name)
        fake_hang(rank, name)
        if name == 'rdy-barrier':
            open(os.path.join(d, 'rdy%d' % rank), 'w').close()
            while len(glob.glob(os.path.join(d, 'rdy*'))) < NR:
                time.sleep(0.005)
        if name == 'init' and rank == 0:
            open(os.path.join(d, 'initstart'), 'w').write(str(os.getpid()))
        time.sleep(0.05)
    with open(os.path.join(d, 'r%d.json' % rank), 'w') as f:
        json.dump({'rank': rank, 'pid': os.getpid(), 'rc': 0, 'nccl_version': 0, 'init_s': 0.0,
                   'lat': {'ag-int64-4': (10.0, 9.0)}}, f)
    for name in ('destroy2', 'destroy1', 'done'):
        phase(d, rank, name)
        fake_hang(rank, name)


def spy(d, pid, k, timeout=30):
    exe = shutil.which('py-spy') or '/opt/sglang/bin/py-spy'
    r = subprocess.run([exe, 'dump', '--native', '--pid', str(pid)], capture_output=True, text=True, timeout=timeout)
    txt = r.stdout + r.stderr
    open(os.path.join(d, 'pyspy%s.txt' % k), 'w').write(txt)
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


def phases(d):
    out = {}
    for r in range(NR):
        try:
            out[r] = open(os.path.join(d, 'phase%d' % r)).read().split()[0]
        except (OSError, IndexError):
            out[r] = '-'
    return out


def run_arm(run, name, env_add, sample, selftest=False):
    """Run one arm's 4 workers under one deadline (ARM_S). Returns (res, tim, spies, wall, status, info):
    status 'ok' (all exited 0 with results), 'failed' (a rank exited without results or nonzero), 'hung' (deadline hit:
    phases recorded, live ranks py-spy-dumped, exactly these 4 worker PIDs SIGKILLed)."""
    d = os.path.join(run, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    env = dict(os.environ) | env_add | {'NCCL_DEBUG': 'INFO', 'NCCL_DEBUG_SUBSYS': 'INIT'}
    procs = []
    t0 = time.time()
    dl = t0 + ARM_S
    for r in range(NR):
        lg = open(os.path.join(d, 'r%d.log' % r), 'w')
        procs.append(subprocess.Popen([PY if not selftest else sys.executable, os.path.abspath(__file__),
                                       '--fake-worker' if selftest else '--worker', d, str(r)], env=env, stdout=lg,
                                      stderr=subprocess.STDOUT))
    spies = []
    if sample:
        while not os.path.exists(os.path.join(d, 'initstart')) and time.time() < min(dl, t0 + 180):
            time.sleep(0.05)
        if os.path.exists(os.path.join(d, 'initstart')):
            pid = int(open(os.path.join(d, 'initstart')).read())
            s0 = time.time()
            for k, at in enumerate((1.5, 4, 7, 10, 13)):
                while time.time() - s0 < at:
                    time.sleep(0.05)
                if os.path.exists(os.path.join(d, 'initend')) or time.time() > dl:
                    break
                try:
                    spies.append('--- sample %d at +%.1f s\n%s' % (k, time.time() - s0, spy(d, pid, k)))
                except Exception as e:  # noqa: BLE001
                    spies.append('--- sample %d failed %r' % (k, e))
    while time.time() < dl and any(p.poll() is None for p in procs):
        time.sleep(0.2)
    status, info = 'ok', ''
    if any(p.poll() is None for p in procs):
        status = 'hung'
        ph = phases(d)
        live = [r for r, p in enumerate(procs) if p.poll() is None]
        info = 'after %.0f s; phases %s; live ranks %s pids %s' % (time.time() - t0, ph, live, [procs[r].pid for r in live])
        for r in live:
            try:
                spies.append('--- hang dump r%d (phase %s)\n%s' % (r, ph[r], spy(d, procs[r].pid, '-hang-r%d' % r, 20)))
            except Exception as e:  # noqa: BLE001
                spies.append('--- hang dump r%d failed %r' % (r, e))
        for r in live:  # exactly our own worker processes, by PID (Popen.kill = SIGKILL to that pid)
            procs[r].kill()
        for r in live:
            try:
                procs[r].wait(timeout=30)
            except subprocess.TimeoutExpired:
                info += '; r%d pid %d still alive 30 s after SIGKILL' % (r, procs[r].pid)
    res = []
    for r in range(NR):
        try:
            res.append(json.load(open(os.path.join(d, 'r%d.json' % r))))
        except (OSError, ValueError):
            res.append({'rank': r, 'err': open(os.path.join(d, 'r%d.log' % r), errors='replace').read()[-800:]})
    if status == 'ok' and (any('err' in x for x in res) or any(p.returncode != 0 for p in procs)):
        status = 'failed'
        info = 'rank rc %s' % [p.returncode for p in procs]
    tim = []
    for r in range(NR):
        for ln in open(os.path.join(d, 'r%d.log' % r), errors='replace'):
            if 'Init timings' in ln:
                tim.append(ln.split('NCCL INFO ', 1)[-1].strip()[:220])
    return res, tim, spies, time.time() - t0, status, info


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


def main(selftest=False):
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

    say('ncclinit', time.strftime('%FT%TZ', time.gmtime()), 'host', os.uname().nodename, 'arms', names,
        'T20_LAT', os.environ.get('T20_LAT', '0'), 'arm_s', ARM_S, 'selftest' if selftest else '')
    for lib in (PIPNCCL, SYSNCCL):
        say('LIB', lib, os.path.realpath(lib), os.path.getsize(os.path.realpath(lib)) if os.path.exists(lib) else '-')
    rc = 0
    try:
        for i, n in enumerate(names):
            res, tim, spies, wall, status, info = run_arm(run, n, table[n], sample=(i == 0 and os.environ.get(
                'T21_SPY') == '1'), selftest=selftest)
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
            if status != 'ok':
                say('ARM %s %s %s' % (n, status.upper(), info))
                rc = max(rc, 5 if status == 'hung' else 6)
                if status == 'hung' and os.environ.get('T21_CONTINUE') != '1':
                    say('WATCHDOG: arm %s hung; remaining arms skipped %s' % (n, names[i + 1:]))
                    break
        if os.environ.get('T21_CUOBJ') == '1':
            say('CUOBJ pip', cuobj(PIPNCCL))
            say('CUOBJ sys', cuobj(SYSNCCL))
    finally:
        for p in (cc, ce):
            if p.startswith('/tmp/t20-cudacache-'):
                shutil.rmtree(p, ignore_errors=True)
    say('DONE rc=%d' % rc, time.strftime('%FT%TZ', time.gmtime()))
    return rc


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] == ['--fake-worker']:
        fake_worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] == ['--selftest']:
        del sys.argv[1]
        sys.exit(main(selftest=True))
    else:
        sys.exit(main())
