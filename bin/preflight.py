#!/usr/bin/env python3
"""preflight.py: CPU-only launch check (seconds) for a rendered config, before it takes GPUs. Stdlib (+ PyYAML for --srt).

  preflight.py --role {agg,pd-p,pd-d,microbench} [--scored] [--image v6f|c2f1df56] SOURCE... [options]
SOURCE (later ones override earlier ones):
  --srt FILE|DIR       srtctl config.yaml (render dir, or outputs/<job>/config.yaml). Without --role, every role in it
                       is checked as agg / pd-p (prefill) / pd-d (decode). Top-level environment and extra_mount apply.
  --h1-arms FILE --slot K   h1 packet arms.json slot (args/env/mounts overlay; use with --srt <base recipe>)
  --json FILE          {"env": {}, "args": {}, "mounts": [...]} (d3acc c30.json, jitboot spec.json)
  --args-file FILE     one argv token per line (tp1.args);  --env-file FILE  'export K=V' lines (tp1.env)
  --set-arg K=V / --set-env K=V / --mount SRC:DST[:ro]   single overrides
  --bench FILE.py      bench script: image-relative source paths in its string literals must exist
  --register RUN       on PASS, record this config's file binds (path, inode) in queue/binds.tsv (cluster side)
  --place JOB:NODES    PD placement you will give port_launch.sh (JOB = holder job, NODES = P nodes first, then D;
                       comma list or rhea[0188,0195]); --imex also probes /dev/nvidia-caps-imex-channels on every node
                       and that every named RDMA device (MOONCAKE_DEVICE, *ib-device*) is ACTIVE there
RDMA names (PDRUN2 12-15): every --srt render FAILs on a MOONCAKE_DEVICE / ib-device name that does not exist or is
DOWN on the cluster this runs on (login host name; Rhea roce_vf0_r1..r4, Hecate mlx5_0,2,10,12).
PD same-job rule (PDRUN 19:25): a PD render with P->D KV over MNNVL must run P and D inside ONE Slurm job (IMEX channels
are per job; cross-job import fails with cuMemImportFromShareableHandle 800). For every --srt render with prefill and
decode roles: FAIL on cross-holder shims (XHOLD_MAP / xhold on PATH, in the render, its gen env or this shell); with
--place, FAIL unless every node runs only JOB, the node count equals the render's, and all nodes share one nvlblk
(squeue/sinfo/srun one-shot: run it on the cluster's login node). Without --place it WARNs (staging is fine; a hand
placement must pass --place).
srtctl + workers (PDRUN12 12-16): every --srt render runs srtctl's load_config (FAIL if srtctl rejects it; scored: FAIL
if srtctl is not reachable here) and FAILs unless the benchmark env's GPU terms (PREFILL/DECODE_NUM_WORKERS and
*_GPUS_PER_WORKER, or GPU_COUNT for agg) equal the render's own workers x GPUs: infx divides y by the env's count.
Checks: argv vs the image's argparse spec; .so pins and mounted .so/.py hashes; memory vs CUDA-graph and chunk sizes;
role-incompatible keys; missing files; binds whose source was swapped under a live run. Exit 1 on any FAIL.
Run where the files are: on the desktop for local files, or one-shot on the Rhea login node for Lustre paths
(gpool-ssh rhea "python3 -I /lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin/preflight.py ...")."""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMGDIRS = [Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/harness2/images'), HERE.parent / 'harness2/images']
BINDS = [Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/queue/binds.tsv'), HERE.parent / 'queue/binds.tsv']
IMG_ROOTS = ('/sgl-workspace/', '/opt/sglang/')
PKG = '/sgl-workspace/sglang/python/sglang/'
SO_DEFAULT = {'SGLANG_RUST_TREE_CORE_EXTENSION': PKG + 'srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so'}
HBM_GB = 288.0
# Memory model, TP1 V6f-family servers (GB). Pre-capture free = (1 - mem_frac) * 288 - 3.8. Capture cost with MTP:
# 14.8 at 16384 graph tokens (mcsm: 13.11 free after the last capture at mf 0.89; d3f 33.1 at mf 0.82), ~30 at 32768
# (mcsl OOM: draft prefill asked 1.9 with 1.0 free after 15.4 target + 1.4 verify); 0.714/1k below 16k. Without MTP
# (PD prefill): target ladder 0.47/1k (15.4 at 32k). Sources: mcs/README3.md:169-182, :230-236; d3acc/README.md:114-117.
OVERHEAD_GB = 3.8


def capture_gb(tokens, spec):
    k = tokens / 1024
    if not spec:
        return 0.47 * k
    return 3.1 + 0.714 * k if k <= 16 else 14.8 + 0.928 * (k - 16)


class Cfg:
    def __init__(self, name):
        self.name, self.args, self.env, self.mounts, self.notes = name, {}, {}, [], []

    def merge(self, args=None, env=None, mounts=None):
        self.args.update(args or {})
        self.env.update({k: str(v) for k, v in (env or {}).items()})
        for m in mounts or []:
            self.mounts.append(parse_mount(m))


def parse_mount(m):
    if isinstance(m, dict):
        return dict(src=m.get('source') or m.get('src'), dst=m.get('target') or m.get('dst'), ro=m.get('ro', True),
                    sha=m.get('sha256'))
    parts = m.split(':')
    return dict(src=parts[0], dst=parts[1] if len(parts) > 1 else parts[0], ro='ro' in parts[2:], sha=None)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_image(name):
    for d in IMGDIRS:
        if (d / f'{name}.json').exists():
            man = json.loads((d / f'{name}.json').read_text())
            with gzip.open(d / f'{name}.paths.gz', 'rt') as f:
                man['paths'] = set(f.read().split())
            spec = d / f'{name}.argspec.json'
            man['argspec'] = json.loads(spec.read_text()) if spec.exists() else None
            dyn = d / f'{name}.dynamo-opts.txt'
            man['dynamo'] = set(dyn.read_text().split()) if dyn.exists() else set()
            return man
    return None


def guess_image(text):
    if '125d8428c9d4' in text or '2778443' in text:
        return 'v6f'
    if 'c2f1df5' in text or 'a615a3826ca5' in text:
        return 'c2f1df56'
    return None


class Report:
    def __init__(self):
        self.rows = []
        self.jit = '?'

    def add(self, level, check, msg):
        self.rows.append((level, check, msg))

    def n(self, level):
        return sum(1 for r in self.rows if r[0] == level)


def to_argv(args, rep, srt=False):
    """srtctl / launch_server convention: True -> --k, list -> --k v1 v2, scalar -> --k v. False is ambiguous across
    launchers: srtctl drops it (WARN), d3mb-style launchers pass it as a value (FAIL)."""
    out = []
    for k, v in args.items():
        if v is True:
            out.append(f'--{k}')
        elif v is False or v is None:
            rep.add('WARN' if srt else 'FAIL', 'argv',
                    f'{k}: {v!r} for a flag; drop the key ({"srtctl drops it; " if srt else ""}a launcher that passes it as a '
                    f'value fails at arg parse: D3ACC c30 14:00)')
        elif isinstance(v, list):
            out += [f'--{k}'] + [str(x) for x in v]
        else:
            out += [f'--{k}', str(v)]
    return out


def check_argv(argv, spec, rep, dynamo=frozenset()):
    if spec is None:
        rep.add('INFO', 'argv', 'no argparse spec for this image (harness2/argspec_dump.py): option names not checked')
        for i, t in enumerate(argv):
            if t.lower() in ('false', 'true') and i and argv[i - 1].startswith('--'):
                rep.add('FAIL', 'argv', f'{argv[i - 1]} {t}: boolean given as a value')
        return
    i, bad = 0, 0
    while i < len(argv):
        t = argv[i]
        if not t.startswith('--'):
            rep.add('FAIL', 'argv', f'stray token {t!r} (after {argv[i - 1] if i else "start"}): unrecognized argument')
            bad += 1
            i += 1
            continue
        opt, _, inline = t.partition('=')
        s = spec.get(opt)
        if s is None and opt in dynamo:
            ndyn = getattr(rep, 'ndyn', 0) + 1
            rep.ndyn = ndyn
            i += 1
            while i < len(argv) and not argv[i].startswith('--'):
                i += 1
            continue
        if s is None:
            rep.add('FAIL', 'argv', f'{opt}: not an option of this image (sglang server args{" or dynamo worker" if dynamo else ""})')
            bad += 1
            i += 1
            continue
        vals = []
        j = i + 1
        while j < len(argv) and not argv[j].startswith('--'):
            vals.append(argv[j])
            j += 1
        if inline:
            vals = [inline] + vals
        if not s['takes_value']:
            if vals:
                rep.add('FAIL', 'argv', f'{opt} is a flag but gets {vals[:3]} (argparse: unrecognized arguments)')
                bad += 1
        else:
            n = s['nargs']
            if not vals and n not in ('?', '*'):
                rep.add('FAIL', 'argv', f'{opt} expects a value')
                bad += 1
            elif len(vals) > 1 and n in (None, '?'):
                rep.add('FAIL', 'argv', f'{opt} takes one value, gets {vals[:4]}')
                bad += 1
            if s.get('choices') and any(v not in s['choices'] for v in vals):
                rep.add('FAIL', 'argv', f'{opt} {vals}: not in choices {s["choices"][:8]}')
                bad += 1
        i = j
    if not bad:
        rep.add('OK', 'argv', f'{len(argv)} tokens parse against the image spec ({len(spec)} options'
                              f'{f"; {rep.ndyn} dynamo worker options by name" if getattr(rep, "ndyn", 0) else ""})')


def check_hashes(c, img, rep, host):
    tgt = {m['dst']: m for m in c.mounts}
    for k, v in c.env.items():
        if not k.endswith('_SHA256'):
            continue
        base = k[:-len('_SHA256')]
        path = c.env.get(base) or SO_DEFAULT.get(base)
        if not path:
            rep.add('WARN', 'so-hash', f'{k} pins {v[:12]} but {base} is unset and has no known default')
            continue
        if path in tgt:
            src = tgt[path]['src']
            if host and os.path.isfile(src):
                got = sha(src)
            else:
                rep.add('INFO', 'so-hash', f'{k}: {path} is mounted from {src}; not readable here')
                continue
            where = f'mount source {src}'
        elif img:
            got = img['so_sha256'].get(path)
            where = f'image {img["name"]}'
        else:
            rep.add('WARN', 'so-hash', f'{k}: no image manifest to check {path}')
            continue
        if got is None:
            rep.add('FAIL', 'so-hash', f'{k}: {path} not in {where}')
        elif got != v:
            rep.add('FAIL', 'so-hash', f'{k} pins {v[:12]} but {where} has {got[:12]} (D3ACC 14:06: every server exits at boot)')
        else:
            rep.add('OK', 'so-hash', f'{k} = {where} ({got[:12]})')
    for m in c.mounts:
        if not m['src'] or not (m['dst'].endswith(('.so', '.py'))):
            continue
        if not host:
            continue
        if not os.path.isfile(m['src']):
            rep.add('FAIL', 'mount', f'mount source missing: {m["src"]}')
            continue
        want = m.get('sha') or sums_entry(m['src'])
        if want is None:
            if m['dst'].endswith('.so'):
                rep.add('WARN', 'so-hash', f'{m["src"]} -> {m["dst"]}: no SHA256SUMS/manifest entry, build not verifiable')
            continue
        got = sha(m['src'])
        if got != want:
            rep.add('FAIL', 'mount-hash', f'{m["src"]} sha {got[:12]} != recorded {want[:12]}')
    n = sum(1 for m in c.mounts if m.get('sha') or (host and m['src'] and sums_entry(m['src'])))
    if n:
        rep.add('INFO', 'mount-hash', f'{n} mounted file(s) carry a recorded sha256 (checked when readable here)')


def sums_entry(src):
    p = Path(src)
    for d in (p.parent, p.parent.parent, p.parent.parent.parent):
        for name in ('SHA256SUMS',):
            f = d / name
            if f.is_file():
                rel = os.path.relpath(p, d)
                for line in f.read_text().splitlines():
                    parts = line.split(None, 1)
                    if len(parts) == 2 and parts[1].strip().removeprefix('./').lstrip('*') in (rel, p.name):
                        return parts[0]
    return None


def check_mem(c, role, rep):
    a, e = c.args, c.env
    hc, hm = a.get('hicache-size'), e.get('SGLANG_HICACHE_MAMBA_SIZE_GB')
    if a.get('enable-hierarchical-cache') and hc not in (None, True) and hm and float(hm) >= float(hc):
        rep.add('FAIL', 'mem', f'SGLANG_HICACHE_MAMBA_SIZE_GB {hm} must lie in (0, --hicache-size {hc}): the server dies '
                               f'after graph capture (HARNESS2 jb1 15:16, ~14 min lost per boot)')
    tp = int(a.get('tensor-parallel-size', a.get('tp-size', 1)) or 1)
    if tp != 1 or a.get('attn-dp-size') or a.get('enable-dp-attention'):
        rep.add('INFO', 'mem', f'tp {tp} / attn-DP: graph memory not modelled (TP1 model only)')
        return
    mf = float(a.get('mem-fraction-static', 0.89))
    spec = bool(a.get('speculative-algorithm'))
    chunk = int(a.get('chunked-prefill-size', 16384) or 16384)
    breakable = str(a.get('cuda-graph-backend-prefill', '')) == 'breakable'
    tg = int(a.get('cuda-graph-max-bs-prefill') or chunk) if breakable else 0
    p0 = (1 - mf) * HBM_GB - OVERHEAD_GB
    free = p0 - capture_gb(tg, spec)
    what = f'mem-frac {mf}, prefill graphs to {tg} tokens, chunk {chunk}, MTP {"on" if spec else "off"}: est. free after capture {free:.1f} GB'
    if free < 4:
        rep.add('FAIL', 'mem', f'{what} < 4 GB: OOM during graph capture (MCS3 mcsl: 0.89 / 32768 / MTP died in draft prefill capture). '
                               f'Fix: cuda-graph-max-bs-prefill 16384, or lower mem-frac')
        return
    if role == 'microbench':
        bs, isl = int(e.get('MB_BS', '0').split()[-1] or 0), int(e.get('MB_ISL', '0') or 0)
        if bs >= 64 and isl >= 16384 and free < 25:
            rep.add('FAIL', 'mem', f'{what}; microbench B{bs} x ISL {isl} prefill transients were 4.9-10.8 GiB and OOMed at '
                                   f'mf 0.89 / 0.86 (D3ACC d3d/d3e), passed at 0.82 (33 GB free): need >= 25 GB free')
            return
    if chunk > tg and breakable and free < 0.45 * chunk / 1024:
        rep.add('WARN', 'mem', f'{what}; eager {chunk}-token prefills above the graphs need ~{0.45 * chunk / 1024:.0f} GB '
                               f'(MCS3 mcsn slot 3 OOMed asking 6.5 GiB at 13.1 GB free)')
        return
    rep.add('WARN' if free < 6 else 'OK', 'mem', what)


ROLE_RULES = [
    # (roles, kind, pattern, level, why)
    (('pd-p',), 'env', r'^SGLANG_HICACHE_COMPRESS', 'FAIL',
     'agg-only: the HiCache KV/indexer codec is fixed at 13 indexer layers, a PD prefill has 12 (PORT2040 fail1 14:45)'),
    (('agg', 'microbench'), 'arg', r'^disaggregation-', 'FAIL', 'PD key on a non-PD role'),
    (('agg', 'pd-p', 'pd-d', 'microbench', 'scored'), 'arg-val', r'^(kv-cache-dtype|speculative-draft-kv-cache-dtype)$:fp4', 'FAIL',
     '4-bit KV is not allowed (user 12-15: keep FP8 KV)'),
]


def check_role(c, role, scored, rep, extra_text):
    roles = {role} | ({'scored'} if scored else set())
    hits = 0
    for rs, kind, pat, level, why in ROLE_RULES:
        if not roles & set(rs):
            continue
        if kind == 'env':
            for k in c.env:
                if re.search(pat, k):
                    rep.add(level, 'role', f'{k} on {role}: {why}')
                    hits += 1
        elif kind == 'arg':
            for k in c.args:
                if re.search(pat, k):
                    rep.add(level, 'role', f'--{k} on {role}: {why}')
                    hits += 1
        else:
            kp, vp = pat.split(':')
            for k, v in c.args.items():
                if re.search(kp, k) and vp in str(v).lower():
                    rep.add(level, 'role', f'--{k} {v}: {why}')
                    hits += 1
    mode = str(c.args.get('disaggregation-mode', ''))
    want = {'pd-p': 'prefill', 'pd-d': 'decode'}.get(role)
    if want and mode != want:
        rep.add('FAIL', 'role', f'{role} needs disaggregation-mode {want}, config has {mode or "none"}')
        hits += 1
    if scored:
        if c.env.get('SGLANG_SPEC_ROW_ARGMAX') == '1' and c.env.get('SGLANG_SPEC_ROW_ARGMAX_VERIFY') != '0':
            rep.add('FAIL', 'scored', 'SGLANG_SPEC_ROW_ARGMAX=1 without SGLANG_SPEC_ROW_ARGMAX_VERIFY=0: the verify-target half '
                                      'is B2 non-compliant (GB300 12-14); scored runs set 0 until the V6g split')
            hits += 1
        # TOOLS17 (lead 03:5x 12-17): the F2 fast loader (tep4ab4.sh MB_F2) is for in-server A/B and rig boots only;
        # scored renders run the official image with no source mount
        for k in c.env:
            if re.match(r'^(SGLANG_Q38_LOAD_|SGLANG_LOAD_POPULATE$)', k):
                rep.add('FAIL', 'scored', f'{k}: F2 fast-loader key in a scored config (rig / A-B harness only)')
                hits += 1
        for m in c.mounts:
            if m['dst'].endswith('/model_loader/weight_utils.py'):
                rep.add('FAIL', 'scored', f'{m["dst"]}: weight_utils.py mount (F2 loader) in a scored config')
                hits += 1
            # TOOLS22 (12-17): the /raid load snapshot (tep4ab.sh MB_SNAP) is harness-only too
            elif m['dst'].endswith(('/model_loader/q38_load_snap.py', '/model_loader/slab_loader.py')) or \
                    m['dst'].rstrip('/') == '/q38raid':
                rep.add('FAIL', 'scored', f'{m["dst"]}: load snapshot / slab loader mount (rig and A/B harness only) in a scored config')
                hits += 1
        for k in c.env:
            if k.startswith(('SGLANG_TRTL16_AB_', 'SGLANG_TRTL16_LOOPSTAT')):
                rep.add('WARN', 'scored', f'{k}: measurement rig key in a scored config')
    # user 12-15 (local lead 12-16 09:50): JIT/autotune caches are allowed everywhere, scored included; report the state
    warm = [k for k, v in c.env.items() if '/q38jit' in str(v)] + [m['dst'] for m in c.mounts if m['dst'] == '/q38jit'] + \
           [w for w in ('q38jit.py', 'FASTBOOT', 'H1_JIT_SEED') if w in extra_text]
    rep.jit = 'WARM' if warm else 'COLD'
    rep.add('OK', 'jit', f'JIT={rep.jit}' + (f' ({", ".join(warm[:3])})' if warm else ' (no /q38jit mount or cache env)'))
    if not hits:
        rep.add('OK', 'role', f'no {"/".join(sorted(roles))}-incompatible keys')


def check_paths(c, img, rep, host, bench):
    tgt = sorted(((m['dst'], m['src']) for m in c.mounts), key=lambda x: -len(x[0]))
    vals = [(f'env {k}', v) for k, v in c.env.items()] + [(f'--{k}', v) for k, v in c.args.items() if isinstance(v, str)]
    n = 0
    for where, v in vals:
        if not v.startswith('/') or ' ' in v or ':' in v:
            continue
        n += 1
        hit = next(((d, s) for d, s in tgt if v == d or v.startswith(d.rstrip('/') + '/')), None)
        if hit:
            src = hit[1] + v[len(hit[0]):]
            if host and src.startswith('/lustre/') and not os.path.exists(src):  # node-local sources: not visible here
                rep.add('FAIL', 'files', f'{where}={v}: mount source {src} missing')
        elif v.startswith(IMG_ROOTS) and img and v.startswith(('/sgl-workspace/', '/opt/sglang/bin')):
            if v not in img['paths']:
                rep.add('FAIL', 'files', f'{where}={v}: not in image {img["name"]} and not mounted')
        elif v.startswith('/lustre/') and host and not os.path.exists(v):
            rep.add('FAIL', 'files', f'{where}={v}: missing')
    if bench:
        text = Path(bench).read_text()
        rels = set(re.findall(r'["\']((?:srt|layers|kernels|managers|speculative)/[\w/.-]+\.py)["\']', text))
        mounted = {d for d, _ in tgt}
        for r in sorted(rels):
            p = PKG + r
            if img and p not in img['paths'] and p not in mounted:
                rep.add('FAIL', 'files', f'{bench}: reads {r}, absent from image {img["name"]} and not mounted (D3ACC 14:11)')
        rep.add('INFO', 'files', f'{bench}: {len(rels)} image-relative source paths checked')
    rep.add('INFO', 'files', f'{n} absolute path values checked' + ('' if host else ' (host side skipped: no /lustre here)'))


def check_binds(c, rep, host, register):
    files = [m for m in c.mounts if m['src'] and host and os.path.isfile(m['src'])]
    for m in files:
        if not m['ro'] and not m.get('sha'):
            rep.add('WARN', 'binds', f'{m["src"]} -> {m["dst"]}: file bind without :ro')
    reg = next((b for b in BINDS if b.parent.is_dir()), None)
    if not host or reg is None:
        return
    rows = []
    if reg.exists():
        for line in reg.read_text().splitlines():
            t, run, src, ino = line.split('\t')[:4]
            if time.time() - float(t) < 4 * 3600 and run != register:
                rows.append((run, src, int(ino)))
    swapped = 0
    for m in files:
        ino = os.stat(m['src']).st_ino
        for run, src, old in rows:
            if src == m['src'] and old != ino:
                rep.add('FAIL', 'binds', f'{src}: inode {old} (bound by live run {run}) was replaced by {ino}. That run '
                                         f'still serves the old file, and a container started now sees a different one '
                                         f'(D3ACC 14:09). Write new versions under a new name; never tmp+mv a bound file')
                swapped += 1
    if register and not swapped and rep.n('FAIL') == 0:
        with reg.open('a') as f:
            for m in files:
                f.write(f'{time.time():.0f}\t{register}\t{m["src"]}\t{os.stat(m["src"]).st_ino}\n')
        rep.add('INFO', 'binds', f'registered {len(files)} file binds for {register} in {reg}')


def load_sources(a):
    """Returns [(Cfg, role)]. --srt without --role yields one Cfg per role."""
    import_text = ''
    base_roles = []
    if a.srt:
        import yaml
        p = Path(a.srt)
        p = p / 'config.yaml' if p.is_dir() else p
        import_text = p.read_text()
        y = yaml.safe_load(import_text)
        top_env = y.get('environment') or {}
        mounts = list(y.get('extra_mount') or [])
        for rn, r in (y.get('roles') or {}).items():
            c = Cfg(f'{p.name}:{rn}')
            c.merge(r.get('args'), {**(r.get('env') or {}), **top_env}, mounts + list(r.get('extra_mount') or []))
            base_roles.append((c, {'agg': 'agg', 'prefill': 'pd-p', 'decode': 'pd-d'}.get(rn, rn)))
        if a.role:
            pick = [x for x in base_roles if x[1] == a.role] or base_roles[:1]
            base_roles = [(pick[0][0], a.role)]
    if not base_roles:
        base_roles = [(Cfg('cli'), a.role or 'agg')]
    for c, _ in base_roles:
        if a.h1_arms:
            s = json.loads(Path(a.h1_arms).read_text())['slots'][str(a.slot)]
            c.merge(s.get('args'), s.get('env'), s.get('mounts'))
            c.name += f'+{Path(a.h1_arms).name}[{a.slot}]'
            import_text += json.dumps(s)
        if a.json:
            j = json.loads(Path(a.json).read_text())
            if isinstance(j.get('args'), list):  # argv tokens (d3acc c30.json)
                c.argv_extra = getattr(c, 'argv_extra', []) + [str(t) for t in j['args']]
                c.merge(None, j.get('env'), j.get('mounts'))
            else:
                c.merge(j.get('args'), j.get('env'), j.get('mounts'))
            c.name += f'+{Path(a.json).name}'
        if a.args_file:
            toks = [t.strip() for t in Path(a.args_file).read_text().splitlines() if t.strip()]
            c.argv_extra = getattr(c, 'argv_extra', []) + toks
            c.name += f'+{Path(a.args_file).name}'
        if a.env_file:
            for line in Path(a.env_file).read_text().splitlines():
                m = re.match(r'^\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$', line)
                if m:
                    c.env[m.group(1)] = m.group(2).strip().strip('"\'')
            c.name += f'+{Path(a.env_file).name}'
        for kv in a.set_arg or []:
            k, _, v = kv.partition('=')
            c.args[k] = True if v == '' else (False if v == 'False' else v)
        for kv in a.set_env or []:
            k, _, v = kv.partition('=')
            c.env[k] = v
        for m in a.mount or []:
            c.mounts.append(parse_mount(m))
    return base_roles, import_text


def expand_nodes(spec):
    """rhea[0061-0062,0069],rhea0070 -> [rhea0061, rhea0062, rhea0069, rhea0070]"""
    out = []
    for part in re.findall(r'[\w-]+\[[^\]]*\]|[^,]+', spec):
        m = re.match(r'([\w-]+?)\[(.*)\]$', part)
        if not m:
            out.append(part.strip())
            continue
        for r in m.group(2).split(','):
            lo, _, hi = r.partition('-')
            out += [f'{m.group(1)}{i:0{len(lo)}d}' for i in range(int(lo), int(hi or lo) + 1)]
    return [n for n in out if n]


def sh(argv, timeout=60):
    import subprocess
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 99, '', str(e)


def slurm_bin(name):
    """the real Slurm tool, never a PATH shim (the xhold squeue reported a foreign job as the launch job)"""
    p = Path('/usr/bin') / name
    return str(p) if p.exists() else name


def check_samejob(a, rep):
    """PD same-job rule. Returns False if the render is not PD (no report)."""
    import yaml
    p = Path(a.srt)
    rdir = p if p.is_dir() else p.parent
    cfgp = rdir / 'config.yaml' if p.is_dir() else p
    y = yaml.safe_load(cfgp.read_text())
    roles = y.get('roles') or {}
    if not ('prefill' in roles and 'decode' in roles):
        return False
    # nodes: colocate (PHOR5 s0on*): P and D workers share the same node(s), hence one srun step of one Slurm job and
    # one IMEX channel; the same-job rule holds by construction (int() of it crashed here, TOOLS3 22:1x)
    coloc = [r for r in ('prefill', 'decode') if str(roles[r].get('nodes', '')).strip().lower() == 'colocate']
    if coloc:
        rep.add('OK', 'samejob', f'{"/".join(coloc)} nodes: colocate: P and D share node(s) in one Slurm job (one IMEX '
                                 f'channel); same-job rule met{", --place not needed" if a.place else ""}')
        return True
    pn, dn = int(roles['prefill'].get('nodes') or 1), int(roles['decode'].get('nodes') or 1)
    total = pn + dn
    rj = rdir / 'render.json'
    if rj.exists():
        total = int(json.loads(rj.read_text()).get('total_nodes') or total)
    envs = [dict(roles[r].get('env') or {}, **(y.get('environment') or {})) for r in ('prefill', 'decode')]
    mnnvl = any(str(e.get('MC_FORCE_MNNVL', '')) == '1' for e in envs)
    # 1. cross-holder shims anywhere on the launch path
    gen = rdir.parent.parent / 'gen' / f'{rdir.name}.env'
    srcs = [cfgp, rdir / 'sbatch_script.sh', gen]
    shim = [str(f) for f in srcs if f.is_file() and re.search(r'XHOLD|xhold', f.read_text(errors='replace'))]
    if os.environ.get('XHOLD_MAP'):
        shim.append('XHOLD_MAP in this shell')
    shim += [f'PATH entry {d}' for d in os.environ.get('PATH', '').split(':') if 'xhold' in d]
    for w in shim:
        rep.add('FAIL', 'samejob', f'cross-holder shim ({w}): P and D in different Slurm jobs cannot share an IMEX channel; '
                                   f'every MNNVL KV import fails with cuMemImportFromShareableHandle 800 (PDRUN 19:25; '
                                   f'xhold archived by TOOLS1)')
    if total < pn + dn:
        rep.add('FAIL', 'samejob', f'render total_nodes {total} < prefill nodes {pn} + decode nodes {dn}')
    if not a.place:
        rep.add('WARN', 'samejob', f'PD render ({pn} P node(s) + {dn} D node(s){", MNNVL KV" if mnnvl else ""}): placement not '
                                   f'checked; before a hand placement rerun with --place JOB:NODES (P nodes first), on the '
                                   f'login node')
        return True
    job, _, spec = a.place.partition(':')
    nodes = expand_nodes(spec)
    if not job.isdigit() or not nodes:
        rep.add('FAIL', 'samejob', f'--place {a.place!r}: want JOB:NODES, e.g. 339855:rhea0188,rhea0195')
        return True
    role_of = {n: ('P' if i < pn else 'D') for i, n in enumerate(nodes)}
    if len(nodes) != total:
        rep.add('FAIL', 'samejob', f'--place has {len(nodes)} node(s), the render needs {total} ({pn} P + {dn} D)')
    # 2. every node runs exactly the one holder job
    bad = 0
    for n in nodes:
        rc, out, err = sh([slurm_bin('squeue'), '-h', '-t', 'R', '-w', n, '-o', '%i'])
        if rc:
            rep.add('FAIL', 'samejob', f'cannot verify {n}: squeue rc={rc} {err.strip()[:120]} (run on the login node)')
            bad += 1
            continue
        jobs = sorted(set(out.split()))
        if jobs != [job]:
            rep.add('FAIL', 'samejob', f'{role_of[n]} node {n} runs job(s) {",".join(jobs) or "none"}, not only {job}: P and D '
                                       f'must be inside ONE Slurm job (IMEX channel per job)')
            bad += 1
    if not bad:
        rep.add('OK', 'samejob', f'all {len(nodes)} node(s) run only job {job} (P {",".join(nodes[:pn])}; D {",".join(nodes[pn:])})')
    # 3. one NVL72 block
    rc, out, err = sh([slurm_bin('sinfo'), '-h', '-N', '-n', ','.join(nodes), '-o', '%N|%b'])
    blk = {}
    for ln in out.splitlines():
        n, _, feats = ln.partition('|')
        blk[n.strip()] = ','.join(sorted(f for f in feats.split(',') if f.startswith('nvlblk'))) or '?'
    if rc or len(set(blk.values())) != 1 or '?' in blk.values():
        rep.add('FAIL', 'samejob', f'NVL72 blocks {blk or err.strip()[:120]}: P and D must share one nvlblk')
    else:
        rep.add('OK', 'samejob', f'one NVL72 block ({next(iter(blk.values()))})')
    # 4. optional runtime probe: the same IMEX channel on every node
    if a.imex:
        cmd = [slurm_bin('srun'), f'--jobid={job}', '--overlap', '--cpu-bind=none', f'-N{len(nodes)}', f'-n{len(nodes)}',
               '-w', ','.join(nodes), '--job-name=imexcheck', '--comment=lead=q38fn-rubin-solis;task=imexcheck',
               'bash', '-c', 'echo "$(hostname -s) $(ls /dev/nvidia-caps-imex-channels 2>&1 | tr "\\n" " ")"']
        if a.dry_run:
            rep.add('INFO', 'imex', 'dry run, not started: ' + ' '.join(cmd))
            return True
        rc, out, err = sh(cmd, timeout=90)
        ch = {l.split()[0]: ' '.join(l.split()[1:]) for l in out.splitlines() if l.strip()}
        if rc or len(ch) != len(nodes) or len(set(ch.values())) != 1 or not all(v.startswith('channel') for v in ch.values()):
            rep.add('FAIL', 'imex', f'IMEX channels differ or unreadable: {ch or err.strip()[:160]} (rc {rc})')
        else:
            rep.add('OK', 'imex', f'same IMEX channel on all {len(nodes)} node(s): {next(iter(ch.values()))}')
    return True


# RDMA device names per cluster (PDRUN2 12-15 22:3x, /sys/class/infiniband + port state on rhea0141 and hecate0357).
# Hecate renders carried Rhea's roce_vf0_r1..r4 (no such device there): Mooncake store traffic then has no NIC.
RDMA_ACTIVE = {'rhea': {f'roce_vf{v}_r{r}' for v in (0, 1) for r in range(1, 5)} | {'mlx5_12', 'mlx5_13', 'mlx5_30', 'mlx5_31'},
               'hecate': {f'mlx5_{i}' for i in range(20)}}
RDMA_DOWN = {'rhea': {f'roce_r{r}_n{n}' for r in range(1, 5) for n in (0, 1)}, 'hecate': set()}
RDMA_NONFABRIC = {'rhea': {'mlx5_12', 'mlx5_13', 'mlx5_30', 'mlx5_31'}, 'hecate': {'mlx5_6', 'mlx5_7', 'mlx5_16', 'mlx5_17'}}


def rdma_names(y):
    """{device: [where]} for MOONCAKE_DEVICE values and *ib-device* / *ib_device* args anywhere in the config"""
    out = {}
    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                ks = str(k)
                if (ks == 'MOONCAKE_DEVICE' or 'ib-device' in ks or 'ib_device' in ks) and isinstance(v, (str, int)) and str(v).strip():
                    for d in str(v).replace(' ', ',').split(','):
                        if d.strip():
                            out.setdefault(d.strip().split(':')[0], []).append(f'{path}.{ks}')
                else:
                    walk(v, f'{path}.{ks}' if path else ks)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f'{path}[{i}]')
    walk(y, '')
    return out


def check_rdma(a, rep):
    """FAIL when a named RDMA device does not exist (or is DOWN) on the target cluster; with --place --imex, also probe
    /sys/class/infiniband on every placed node."""
    import socket
    import yaml
    p = Path(a.srt)
    cfgp = p / 'config.yaml' if p.is_dir() else p
    names = rdma_names(yaml.safe_load(cfgp.read_text()))
    if not names:
        rep.add('OK', 'rdma', 'no MOONCAKE_DEVICE / ib-device names in the render')
        return
    hn = socket.gethostname()
    cl = next((c for c in RDMA_ACTIVE if c in hn), None)
    if cl is None:
        rep.add('WARN', 'rdma', f'{sorted(names)}: cluster unknown from host {hn}; run on the target login node')
    else:
        for d, where in sorted(names.items()):
            if d in RDMA_DOWN[cl]:
                rep.add('FAIL', 'rdma', f'{d} is DOWN on {cl} ({where[0]})')
            elif d not in RDMA_ACTIVE[cl]:
                rep.add('FAIL', 'rdma', f'{d} does not exist on {cl} ({where[0]}); {cl} fabric NICs: '
                                        f'{"roce_vf0_r1..r4" if cl == "rhea" else "mlx5_0,mlx5_2,mlx5_10,mlx5_12 (spx_p1r1..r4)"}')
            elif d in RDMA_NONFABRIC[cl]:
                rep.add('WARN', 'rdma', f'{d} is an os/storage NIC on {cl}, not the GPU fabric ({where[0]})')
        if not rep.n('FAIL'):
            rep.add('OK', 'rdma', f'{",".join(sorted(names))} exist and are ACTIVE on {cl}')
    if not (a.place and a.imex):
        return
    job, _, spec = a.place.partition(':')
    nodes = expand_nodes(spec)
    if not job.isdigit() or not nodes:
        return
    cmd = [slurm_bin('srun'), f'--jobid={job}', '--overlap', '--cpu-bind=none', f'-N{len(nodes)}', f'-n{len(nodes)}',
           '-c1', '--mem=256M', '-w', ','.join(nodes), '--job-name=rdmacheck', '--comment=lead=q38fn-rubin-solis;task=rdmacheck',
           'bash', '-c', 'echo "$(hostname -s) $(for d in /sys/class/infiniband/*; do s=$(cat $d/ports/1/state 2>/dev/null); '
                         '[ "${s#*ACTIVE}" != "$s" ] && basename $d; done | tr "\\n" " ")"']
    if a.dry_run:
        rep.add('INFO', 'rdma', 'dry run, not started: ' + ' '.join(cmd))
        return
    rc, out, err = sh(cmd, timeout=90)
    seen = {l.split()[0]: set(l.split()[1:]) for l in out.splitlines() if l.strip()}
    if rc or len(seen) != len(nodes):
        rep.add('FAIL', 'rdma', f'probe rc {rc}, {len(seen)}/{len(nodes)} node(s) answered: {err.strip()[:160]}')
        return
    miss = {n: sorted(set(names) - s) for n, s in seen.items() if set(names) - s}
    if miss:
        rep.add('FAIL', 'rdma', f'named device(s) absent or not ACTIVE: {miss}')
    else:
        rep.add('OK', 'rdma', f'{",".join(sorted(names))} ACTIVE on all {len(nodes)} placed node(s)')


SRTCTL_ROOT = Path(os.environ.get('PREFLIGHT_SRTCTL_ROOT', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/srt-slurm'))


def check_srtctl(a, rep):
    """PDRUN12 12-16: srtctl's own load_config (schema + layout validation, e.g. gpu_indices vs workers vs nodes) on the
    render, as `srtctl apply` runs it. A render srtctl rejects never boots; scored: FAIL when srtctl is not reachable."""
    import subprocess
    p = Path(a.srt)
    cfgp = (p / 'config.yaml' if p.is_dir() else p).resolve()
    py = SRTCTL_ROOT / '.venv/bin/python'
    if not py.exists():
        rep.add('FAIL' if a.scored else 'WARN', 'srtctl', f'srtctl load_config not run: no {py} here (run on the Rhea login '
                                                         f'node, or set PREFLIGHT_SRTCTL_ROOT)')
        return
    r = subprocess.run([str(py), '-c', 'import sys; from srtctl.core.config import load_config; load_config(sys.argv[1])',
                        str(cfgp)], cwd=str(SRTCTL_ROOT), capture_output=True, text=True, timeout=180)
    if r.returncode:
        last = (r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or ['rc %d' % r.returncode])[-1]
        rep.add('FAIL', 'srtctl', f'srtctl load_config rejects the render: {last[:400]}')
    else:
        rep.add('OK', 'srtctl', f'srtctl load_config accepts the render ({SRTCTL_ROOT})')


def role_layout(r, gpn):
    """(workers, GPUs per worker) of one srtctl role as srtctl lays it out (gpu_indices > gpus > nodes * gpn / workers)"""
    w = int(r.get('workers') or 1)
    gi = r.get('gpu_indices')
    if gi:
        return w, len(gi[0]) if isinstance(gi[0], list) else 1
    if r.get('gpus'):
        return w, int(r['gpus'])
    n = str(r.get('nodes', 1)).strip()
    return w, (int(n) * gpn // w if n.isdigit() else None)


def check_workers(y, rep):
    """PDRUN12 12-16: infx counts the GPUs behind y from the benchmark env (multinode: PREFILL/DECODE_NUM_WORKERS x
    *_GPUS_PER_WORKER; else GPU_COUNT), not from the deployment. Every term must equal the render's own roles, or y is
    misstated (old 3P render: workers 3, PREFILL_NUM_WORKERS 2 -> 6 GPUs counted for 7, y +17 %). Returns (env, real)."""
    env = {**(y.get('environment') or {}), **((y.get('benchmark') or {}).get('env') or {})}
    roles = y.get('roles') or {}
    gpn = int((y.get('resources') or {}).get('gpus_per_node') or 4)
    multi = str(env.get('IS_MULTINODE', '')).lower() == 'true'
    lay = {rn: role_layout(r, gpn) for rn, r in roles.items() if isinstance(r, dict)}
    real = sum(w * (g or 0) for w, g in lay.values())
    bad, pd = [], 'prefill' in lay and 'decode' in lay
    if multi:  # PD, and agg renders in the same form (PREFILL_* = the agg role, DECODE_NUM_WORKERS 0)
        counted = 0
        for key in ('PREFILL', 'DECODE'):
            ew, eg = env.get(key + '_NUM_WORKERS'), env.get(key + '_GPUS_PER_WORKER')
            if ew is None or eg is None:
                bad.append(f'benchmark env lacks {key}_NUM_WORKERS / {key}_GPUS_PER_WORKER')
                continue
            counted += int(ew) * int(eg)
        pairs = [('prefill', 'PREFILL'), ('decode', 'DECODE')] if pd else [(next(iter(lay), '?'), 'PREFILL')]
        for rn, key in pairs:
            w, g = lay.get(rn, (0, 0))
            ew, eg = env.get(key + '_NUM_WORKERS'), env.get(key + '_GPUS_PER_WORKER')
            if ew is not None and int(ew) != w:
                bad.append(f'{key}_NUM_WORKERS {ew} != roles.{rn}.workers {w}')
            if eg is not None and g is not None and int(eg) != g:
                bad.append(f'{key}_GPUS_PER_WORKER {eg} != roles.{rn} GPUs per worker {g}')
        if not pd and str(env.get('DECODE_NUM_WORKERS', '0')) != '0':
            bad.append(f'DECODE_NUM_WORKERS {env.get("DECODE_NUM_WORKERS")} on a render without a decode role')
        if not bad and counted != real:
            bad.append(f'env counts {counted} GPU(s), roles use {real}')
    elif pd:
        counted = int(env['GPU_COUNT']) if str(env.get('GPU_COUNT', '')).isdigit() else None
        bad.append('PD render without IS_MULTINODE=true: infx counts GPU_COUNT=%s, not the P and D workers' % counted)
    else:
        counted = int(env['GPU_COUNT']) if str(env.get('GPU_COUNT', '')).isdigit() else None
        if counted is None:
            rep.add('WARN', 'workers', f'no GPU_COUNT in the benchmark env: y\'s GPU count comes from outside the render '
                                       f'(deployment uses {real} GPU(s))')
        elif counted != real:
            bad.append(f'GPU_COUNT {counted} != deployment GPUs {real}')
    for b in bad:
        rep.add('FAIL', 'workers', f'{b}: y would be divided by {counted} GPU(s) for a {real}-GPU deployment')
    if not bad and counted is not None:
        rep.add('OK', 'workers', f'y counts {counted} GPU(s) = deployment ' + ', '.join(
            f'{rn} {w} x {g}' for rn, (w, g) in lay.items()))
    return counted, real


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--role', choices=['agg', 'pd-p', 'pd-d', 'microbench'])
    ap.add_argument('--scored', action='store_true')
    ap.add_argument('--image')
    ap.add_argument('--srt'); ap.add_argument('--h1-arms'); ap.add_argument('--slot', default='0')
    ap.add_argument('--json'); ap.add_argument('--args-file'); ap.add_argument('--env-file')
    ap.add_argument('--set-arg', action='append'); ap.add_argument('--set-env', action='append')
    ap.add_argument('--mount', action='append'); ap.add_argument('--bench'); ap.add_argument('--register')
    ap.add_argument('--place', metavar='JOB:NODES', help='PD placement (P nodes first) to check for the same-job rule')
    ap.add_argument('--imex', action='store_true', help='with --place: one-shot srun probe of the IMEX channel per node')
    ap.add_argument('--dry-run', action='store_true', help='with --imex: print the srun probe instead of running it')
    ap.add_argument('-q', '--quiet', action='store_true', help='print FAIL/WARN and the verdict only')
    a = ap.parse_args()
    cfgs, text = load_sources(a)
    host = Path('/lustre/fsw').is_dir()
    imgname = a.image or guess_image(text + ' '.join(str(v) for c, _ in cfgs for v in c.env.values()))
    img = load_image(imgname) if imgname else None
    worst = 0
    for c, role in cfgs:
        rep = Report()
        if img is None:
            rep.add('WARN', 'image', f'no image manifest ({imgname}); pass --image v6f|c2f1df56')
        argv = to_argv(c.args, rep, srt=bool(a.srt)) + getattr(c, 'argv_extra', [])
        if getattr(c, 'argv_extra', None):  # args-file tokens: rebuild args for the other checks
            toks = c.argv_extra
            for i, t in enumerate(toks):
                if t.startswith('--'):
                    nxt = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith('--') else True
                    c.args.setdefault(t[2:], nxt)
            for kv in a.set_arg or []:
                k, _, v = kv.partition('=')
                c.args[k] = True if v == '' else v
        check_argv(argv, img and img['argspec'], rep, (img or {}).get('dynamo', set()) if a.srt else frozenset())
        check_hashes(c, img, rep, host)
        check_mem(c, role, rep)
        check_role(c, role, a.scored, rep, text)
        check_paths(c, img, rep, host, a.bench)
        check_binds(c, rep, host, a.register)
        verdict = 'FAIL' if rep.n('FAIL') else 'PASS'
        worst = max(worst, 1 if verdict == 'FAIL' else 0)
        for level, check, msg in rep.rows:
            if not a.quiet or level in ('FAIL', 'WARN'):
                print(f'{level:4} {check:10} {msg}')
        print(f'PREFLIGHT {verdict} {c.name} role={role}{" scored" if a.scored else ""} image={imgname} '
              f'JIT={rep.jit} fail={rep.n("FAIL")} warn={rep.n("WARN")}\n')
    if a.srt:
        import yaml
        rep = Report()
        p = Path(a.srt)
        check_workers(yaml.safe_load((p / 'config.yaml' if p.is_dir() else p).read_text()), rep)
        check_srtctl(a, rep)
        verdict = 'FAIL' if rep.n('FAIL') else 'PASS'
        worst = max(worst, 1 if verdict == 'FAIL' else 0)
        for level, check, msg in rep.rows:
            if not a.quiet or level in ('FAIL', 'WARN'):
                print(f'{level:4} {check:10} {msg}')
        print(f'PREFLIGHT {verdict} {p.name}:srtctl+workers fail={rep.n("FAIL")} warn={rep.n("WARN")}\n')
        rep = Report()
        check_rdma(a, rep)
        verdict = 'FAIL' if rep.n('FAIL') else 'PASS'
        worst = max(worst, 1 if verdict == 'FAIL' else 0)
        for level, check, msg in rep.rows:
            if not a.quiet or level in ('FAIL', 'WARN'):
                print(f'{level:4} {check:10} {msg}')
        print(f'PREFLIGHT {verdict} {Path(a.srt).name}:rdma fail={rep.n("FAIL")} warn={rep.n("WARN")}\n')
        rep = Report()
        if check_samejob(a, rep):
            verdict = 'FAIL' if rep.n('FAIL') else 'PASS'
            worst = max(worst, 1 if verdict == 'FAIL' else 0)
            for level, check, msg in rep.rows:
                if not a.quiet or level in ('FAIL', 'WARN'):
                    print(f'{level:4} {check:10} {msg}')
            print(f'PREFLIGHT {verdict} {Path(a.srt).name}:placement (PD same-job rule){" " + a.place if a.place else ""} '
                  f'fail={rep.n("FAIL")} warn={rep.n("WARN")}\n')
        eng = Path(__file__).resolve().parents[1] / 'pdrun' / 'engdiff.py'
        if a.scored and eng.exists() and not Path(a.srt).name.startswith('port-'):  # L2A1 12-16: tables are PD-only
            print(f'INFO engage     n/a: {Path(a.srt).name} is not a port-* PD render (pdrun/engdiff.py lever tables are PD-only)\n')
        elif a.scored and eng.exists():  # AUDIT15 F9: lever engagement diff vs pdrun/mkfix.py's served-form lever tables
            import subprocess
            r = subprocess.run([sys.executable, str(eng), Path(a.srt).name], capture_output=True, text=True)
            lines = (r.stdout + r.stderr).strip().splitlines()
            for ln in lines[:-1]:
                if not a.quiet or not ln.startswith('OK'):
                    print(ln)
            verdict = 'FAIL' if r.returncode else 'PASS'
            worst = max(worst, 1 if verdict == 'FAIL' else 0)
            print(f'PREFLIGHT {verdict} {Path(a.srt).name}:engage {lines[-1] if lines else "no output"}\n')
    elif a.place:
        print('PREFLIGHT FAIL --place needs --srt <PD render>')
        worst = 1
    return worst


if __name__ == '__main__':
    sys.exit(main())
