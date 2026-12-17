#!/usr/bin/env python3
"""fiseed.py: exact-keyed seeds for JIT-built FlashInfer modules in the q38jit slot (TOOLS23, 12-17; stdlib only).

Why. M15's D2a builds its FlashInfer module (fused_moe_trtllm_sm107_me2) at first use: 213.6 s per rank on a fresh
node (topx-m15b1-cde5138 img boot, f13j/m15b1-read.txt). q38jit tars already carry the build dir from node to node, but
ninja decides "up to date" from mtimes and command hashes only. A module built from one image therefore loads in another
image whose sources differ but carry older mtimes (the M15 B1 ovl boot on image fff414d loaded the module that the img boot
had built from image cde5138 in the shared slot 125d8428c9d4-topx).

Key. K = sha256 over the module name, its workspace dir, sha256(build.ninja) (every compile and link command, all flags),
and (path, sha256) of every input the compiler read: the build edges' sources plus every header recorded in .ninja_deps,
plus the nvcc binary and any static archive named in build.ninja. Image files are read from the image sqsh
(unsquashfs -follow-symlinks), slot files from the slot, Lustre files from Lustre. A seed is used for an image only if all
of its image inputs hash equal there (verdict cached per seed x sqsh). Flag changes are caught by ninja itself (command
hash in .ninja_log), so a seed whose flags differ from the booting code only costs a rebuild, never a stale load.

Host side, before / after a boot (compute or login node; no container needed):
  guard   --slot DIR --sqsh IMG     every managed module in the slot must carry a stamp whose seed key verifies for IMG
                                    and whose .so hash still matches; otherwise the module dir is moved aside (the boot
                                    then rebuilds it: src=build). A missing module is installed from a seed that verifies
                                    for IMG (stamp origin=seed).
  publish --slot DIR --sqsh IMG     after a boot: a module without a valid stamp was built in this boot (guard removed
                                    every unverified one), so key it from IMG, stamp it origin=local and publish it as
                                    SEEDS/<name>/<K16>/ (mod.tar + key.json) unless that seed exists.
  adopt   --tar T --sqsh IMG --why TEXT   one-time bootstrap: publish a module from a q38jit tar whose builder image is
                                    known from logs (IMG must be that image).
  key     --slot DIR --sqsh IMG     print keys, change nothing.
  verify  --sqsh IMG                which seeds verify for IMG (caches the verdicts).   list: print the seeds.
Managed modules: FISEED_MODS (comma list, default fused_moe_trtllm_sm107_me2). Every result is one 'FISEED ...' line;
guard/publish exit 0 unless the arguments are bad (the boot then simply builds cold).
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

V = 1
CROOT = '/q38jit'  # container path of the q38jit slot
SEEDS = Path(os.environ.get('FISEED_ROOT', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/fiseed'))
MODS = [m for m in os.environ.get('FISEED_MODS', 'fused_moe_trtllm_sm107_me2').split(',') if m]
STAMP = '.q38fi-stamp.json'
WS_GLOB = 'fi/.cache/flashinfer/*/*/cached_ops'  # slot-relative FlashInfer JIT dirs (FLASHINFER_WORKSPACE_BASE=/q38jit/fi)
UNSQ = os.environ.get('FISEED_UNSQUASHFS', 'unsquashfs')


def now():
    return time.strftime('%FT%TZ', time.gmtime())


def say(msg):
    print(f'FISEED {msg}', flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- ninja files
def parse_ninja(text):
    """(vars, edges): top-level variables (expanded) and build edges [(outs, rule, inputs)] (explicit + implicit inputs;
    order-only inputs after '||' are ignored, as ninja does for dirtiness)."""
    text = re.sub(r'\$\n[ \t]*', '', text)  # line continuations
    tok = re.compile(r'(?:\$\$|\$ |\$:|\$\{[A-Za-z0-9_.-]+\}|\$[A-Za-z0-9_-]+|[^\s$:|]|\$)+|\|\||\||:')
    vars_, edges = {}, []

    def expand(s):
        s = s.replace('$ ', '\0sp').replace('$:', '\0co').replace('$$', '\0dl')
        s = re.sub(r'\$\{([A-Za-z0-9_.-]+)\}|\$([A-Za-z0-9_-]+)', lambda m: vars_.get(m.group(1) or m.group(2), ''), s)
        return s.replace('\0sp', ' ').replace('\0co', ':').replace('\0dl', '$')

    for line in text.split('\n'):
        if not line.strip() or line.lstrip().startswith('#') or line[:1] in (' ', '\t'):
            continue  # blank, comment, or a rule / edge binding (not needed for the input set)
        m = re.match(r'([A-Za-z0-9_.-]+)\s*=\s*(.*)$', line)
        if m and not line.startswith('build '):
            vars_[m.group(1)] = expand(m.group(2).strip())
            continue
        if line.startswith('build '):
            parts = tok.findall(line[len('build '):])
            i = parts.index(':')
            outs = [expand(x) for x in parts[:i] if x != '|']
            rest = parts[i + 1:]
            rule, ins = rest[0], []
            for x in rest[1:]:
                if x == '||':
                    break
                if x != '|':
                    ins.append(expand(x))
            edges.append((outs, rule, ins))
    return vars_, edges


def parse_ninja_deps(data):
    """.ninja_deps (ninja deps log, versions 3 and 4) -> {output path: [input paths]}; the last record of an output wins."""
    sig = b'# ninjadeps\n'
    assert data[:len(sig)] == sig, 'not a .ninja_deps file'
    ver = struct.unpack_from('<i', data, len(sig))[0]
    assert ver in (3, 4), f'.ninja_deps version {ver}'
    pos, paths, deps = len(sig) + 4, [], {}
    while pos + 4 <= len(data):
        head = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        size, is_deps = head & 0x7FFFFFFF, head >> 31
        rec = data[pos:pos + size]
        if len(rec) < size:
            break  # truncated tail record (interrupted write): ninja ignores it too
        pos += size
        if is_deps:
            hdr = 12 if ver == 4 else 8  # out id + mtime (v4: 64-bit, v3: 32-bit)
            out = struct.unpack_from('<i', rec, 0)[0]
            ids = struct.unpack_from(f'<{(size - hdr) // 4}i', rec, hdr)
            if 0 <= out < len(paths):
                deps[paths[out]] = [paths[i] for i in ids if 0 <= i < len(paths)]
        else:
            paths.append(rec[:size - 4].rstrip(b'\0').decode('utf-8', 'surrogateescape'))
    return deps


def closure(bdir):
    """Every absolute input path the module's build read (sorted), and the sha256 of its build.ninja."""
    text = (bdir / 'build.ninja').read_text()
    vars_, edges = parse_ninja(text)
    outs = {o for e in edges for o in e[0]}
    ins = {i for e in edges for i in e[2] if i not in outs}
    dp = bdir / '.ninja_deps'
    if dp.exists():
        for o, lst in parse_ninja_deps(dp.read_bytes()).items():
            if o in outs:
                ins.update(lst)
    for k in ('nvcc', 'cxx'):  # the compiler drivers when named by absolute path (headers pin the toolkit version too)
        if vars_.get(k, '').startswith('/'):
            ins.add(vars_[k].split()[0])
    for v in vars_.values():  # static archives / objects linked in by flags
        ins.update(t for t in v.split() if t.startswith('/') and re.search(r'\.(a|o)$', t))
    bad = sorted(i for i in ins if not i.startswith('/'))
    return sorted(i for i in ins if i.startswith('/')), bad, hashlib.sha256(text.encode()).hexdigest()


def key_of(name, ws, ninja_sha, inputs):
    blob = json.dumps(dict(v=V, name=name, ws=ws, ninja=ninja_sha, inputs=sorted(inputs.items())), sort_keys=True,
                      separators=(',', ':'))
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------- reading files by container path
def resolve(root, path, limit=40):
    """The file at container PATH inside ROOT (symlinks followed inside ROOT; absolute targets re-rooted), else None."""
    root = Path(root)
    parts, cur, n = [x for x in path.split('/') if x], [], 0
    while parts:
        c = parts.pop(0)
        if c == '.':
            continue
        if c == '..':
            cur = cur[:-1]
            continue
        cand = root.joinpath(*cur, c)
        if cand.is_symlink():
            n += 1
            if n > limit:
                return None
            t = os.readlink(cand)
            parts = [x for x in t.split('/') if x] + parts
            if t.startswith('/'):
                cur = []
            continue
        cur.append(c)
    p = root.joinpath(*cur)
    return p if p.is_file() else None


def canon(path, slot, limit=40):
    """(kind, location) of container PATH as a container sees it: ('slot', file in SLOT or None), ('host', Lustre path)
    or ('img', image path). Slot symlinks are followed; an absolute target outside /q38jit continues in the image (e.g.
    FlashInfer's generated/trtllm_export/.../trtllmGen_bmm_export -> flashinfer_cubin/cubins/...)."""
    n = 0
    while True:
        if path.startswith('/lustre/'):
            return 'host', path
        if not (path == CROOT or path.startswith(CROOT + '/')):
            return 'img', path
        parts, cur, redirect = [x for x in path[len(CROOT):].split('/') if x], [], None
        while parts:
            c = parts.pop(0)
            if c == '.':
                continue
            if c == '..':
                cur = cur[:-1]
                continue
            cand = Path(slot).joinpath(*cur, c)
            if cand.is_symlink():
                n += 1
                if n > limit:
                    return 'slot', None
                t = os.readlink(cand)
                if t.startswith('/'):
                    redirect = '/'.join([t.rstrip('/')] + parts)
                    break
                parts = [x for x in t.split('/') if x] + parts
                continue
            cur.append(c)
        if redirect is None:
            f = Path(slot).joinpath(*cur)
            return 'slot', (f if f.is_file() else None)
        path = redirect


class Image:
    """Files of an image by container path: a squashfs file or a directory root (tests). For a squashfs, symlinks are
    resolved from one `unsquashfs -lls` listing per image (cached as JSON under CACHE; unsquashfs -follow-symlinks does
    not follow absolute chains such as /usr/local/cuda -> /etc/alternatives/cuda), then the real paths are extracted."""

    LL = re.compile(r'^l\S+\s+\S+\s+\d+\s+\S+\s+\S+\s+squashfs-root(/.*?) -> (.*)$')

    def __init__(self, src, tmpbase=None, cache=None):
        self.src = Path(src)
        self.tmpbase = tmpbase
        self.cache = Path(cache) if cache else SEEDS / '.lls'

    def ident(self):
        st = self.src.stat()
        return f'{self.src.name}-{st.st_size}-{int(st.st_mtime)}' if self.src.is_file() else f'dir-{self.src.name}'

    def links(self):
        f = self.cache / f'{self.ident()}.json'
        d = read_json(f)
        if d is not None:
            return d
        d = {}
        pr = subprocess.Popen([UNSQ, '-lls', '-no-progress', str(self.src)], stdout=subprocess.PIPE, text=True,
                              errors='surrogateescape')
        for line in pr.stdout:
            m = self.LL.match(line.rstrip('\n')) if line[:1] == 'l' else None
            if m:
                d[m.group(1)] = m.group(2)
        if pr.wait() != 0 or not d:
            raise RuntimeError(f'unsquashfs -lls rc={pr.returncode}, {len(d)} symlinks')
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f'.tmp{os.getpid()}')
            tmp.write_text(json.dumps(d))
            os.replace(tmp, f)
        except OSError:
            pass
        return d

    @staticmethod
    def real(path, links, limit=40):
        parts, cur, n = [x for x in path.split('/') if x], [], 0
        while parts:
            c = parts.pop(0)
            if c == '.':
                continue
            if c == '..':
                cur = cur[:-1]
                continue
            q = '/' + '/'.join(cur + [c])
            if q in links:
                n += 1
                if n > limit:
                    return None
                t = links[q]
                parts = [x for x in t.split('/') if x] + parts
                if t.startswith('/'):
                    cur = []
                continue
            cur.append(c)
        return '/' + '/'.join(cur)

    def hashes(self, paths):
        if self.src.is_dir():
            rs = {p: resolve(self.src, p) for p in paths}
            return {p: (sha256_file(r) if r else 'missing') for p, r in rs.items()}
        links = self.links()
        rp = {p: self.real(p, links) for p in paths}
        base = self.tmpbase or next((d for d in ('/raid/scratch', os.environ.get('TMPDIR', ''), '/tmp')
                                     if d and os.access(d, os.W_OK)), '/tmp')
        tmp = Path(tempfile.mkdtemp(prefix='fiseed-', dir=base))
        try:
            lst = tmp / 'list'
            lst.write_text(''.join(r.lstrip('/') + '\n' for r in sorted({r for r in rp.values() if r})))
            r = subprocess.run([UNSQ, '-no-progress', '-no-wildcards', '-d', str(tmp / 'r'), '-ef', str(lst),
                                str(self.src)], capture_output=True, text=True)
            if not (tmp / 'r').is_dir():
                raise RuntimeError(f'unsquashfs rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}')
            out = {}
            for p, q in rp.items():
                f = tmp / 'r' / q.lstrip('/') if q else None
                out[p] = sha256_file(f) if f and f.is_file() and not f.is_symlink() else 'missing'
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def input_hashes(paths, slot, img):
    """{path: sha256 | 'missing'} and {path: [kind, location]}, each path read where the container sees it."""
    loc = {p: canon(p, slot) for p in paths}
    out = {p: 'missing' for p in paths}
    ip = sorted({v[1] for v in loc.values() if v[0] == 'img'})
    ih = img.hashes(ip) if ip else {}
    for p, (k, f) in loc.items():
        if k == 'img':
            out[p] = ih.get(f, 'missing')
        elif k == 'slot':
            out[p] = sha256_file(f) if f else 'missing'
        else:
            out[p] = sha256_file(f) if os.path.isfile(f) else 'missing'
    return out, {p: [k, str(f)] for p, (k, f) in loc.items()}


# ---------------------------------------------------------------- slot modules and seeds
def modules(slot):
    """[(name, build dir, slot-relative workspace dir)] for managed modules present in the slot."""
    out = []
    for cop in sorted(Path(slot).glob(WS_GLOB)):
        for name in MODS:
            b = cop / name
            if (b / 'build.ninja').exists() or (b / f'{name}.so').exists():
                out.append((name, b, str(cop.parent.relative_to(slot))))
    return out


def so_of(bdir, name):
    return bdir / f'{name}.so'


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def seed_dirs(name, seeds):
    d = Path(seeds) / name
    return sorted((x for x in d.glob('*') if (x / 'key.json').exists() and (x / 'mod.tar').exists()),
                  key=lambda x: x.stat().st_mtime, reverse=True) if d.is_dir() else []


def verify_seed(sd, img, slot=None):
    """(ok, why): every image input of seed SD hashes equal in IMG (verdict cached in SD/ok/<image ident>.json)."""
    kj = read_json(sd / 'key.json')
    if not kj:
        return False, 'bad key.json'
    vf = sd / 'ok' / f'{img.ident()}.json'
    v = read_json(vf)
    if v is None:
        want = {kj['where'][p][1]: h for p, h in kj['inputs'].items() if kj['where'][p][0] == 'img'}
        got = img.hashes(sorted(want))
        diff = sorted(p for p in want if got.get(p) != want[p])
        v = dict(match=not diff, n=len(want), diff=diff[:20], ndiff=len(diff), t=now(), img=str(img.src))
        try:
            vf.parent.mkdir(parents=True, exist_ok=True)
            tmp = vf.with_suffix(f'.tmp{os.getpid()}')
            tmp.write_text(json.dumps(v) + '\n')
            os.replace(tmp, vf)
        except OSError:
            pass  # read-only seed store: verdict not cached
    if not v['match']:
        return False, f"{v['ndiff']}/{v['n']} image inputs differ (first {v['diff'][:2]})"
    hp = {kj['where'][p][1]: h for p, h in kj['inputs'].items() if kj['where'][p][0] == 'host'}
    bad = [p for p, h in hp.items() if not (os.path.isfile(p) and sha256_file(p) == h)]
    if bad:
        return False, f'{len(bad)} Lustre inputs differ (first {bad[0]})'
    if slot is not None:  # slot inputs outside the module's own dirs must already hold the seed's bytes (or be absent)
        for p, h in kj['inputs'].items():
            k, f = canon(p, slot)
            if kj['where'][p][0] == 'slot' and k == 'slot' and f and sha256_file(f) != h:
                return False, f'slot input {p} differs from the seed'
    return True, f"{v['n']} image inputs equal"


class modlock:
    """FlashInfer's own per-module build lock (cached_ops/tmp/<name>.lock, taken with flock by filelock in
    q38_mtp_moe._fi_build and JitSpec.build), so guard / publish never touch a module a process on this node is building."""

    def __init__(self, cop, name, wait=900):
        self.p, self.wait = Path(cop) / 'tmp' / f'{name}.lock', wait

    def __enter__(self):
        self.p.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.p, 'a+')
        t0 = time.time()
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.time() - t0 > self.wait:
                    self.f.close()
                    raise TimeoutError(f'{self.p} held > {self.wait} s')
                time.sleep(1)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def stamp(bdir, name, k, origin, extra=None):
    d = dict(v=V, key=k, origin=origin, so_sha256=sha256_file(so_of(bdir, name)), t=now(), node=os.uname().nodename)
    d.update(extra or {})
    (bdir / STAMP).write_text(json.dumps(d) + '\n')
    return d


def set_aside(bdir, name, why):
    dst = bdir.parent / f'.fiseed-stale-{name}-{int(time.time())}'
    os.replace(bdir, dst)
    shutil.rmtree(dst, ignore_errors=True)
    gen = bdir.parent.parent / 'generated' / name
    if gen.is_dir():
        shutil.rmtree(gen, ignore_errors=True)
    say(f'guard {name} REMOVED ({why}): the boot rebuilds it (src=build)')


def install(sd, slot):
    """Untar a seed into the slot (mtimes kept, so ninja finds the outputs up to date); never overwrites a file."""
    n = 0
    slot = Path(slot).resolve()
    with tarfile.open(sd / 'mod.tar') as tf:
        for m in tf:
            p = (slot / m.name).resolve()
            if not str(p).startswith(str(slot) + os.sep) or m.isdev() or m.issym() or m.islnk():
                continue
            if m.isfile() and p.exists():
                continue
            tf.extract(m, slot, filter='fully_trusted') if sys.version_info >= (3, 12) else tf.extract(m, slot)
            n += m.isfile()
    return n


def guard_one(name, b, slot, img, seeds):
    st = read_json(b / STAMP)
    so = so_of(b, name)
    if not st:
        # an unstamped module (from a q38jit tar or an older harness) is trusted only if its bytes equal a seed that
        # verifies for this image
        if not so.exists():
            return set_aside(b, name, 'incomplete build dir (no .so)')
        h = sha256_file(so)
        for sd in seed_dirs(name, seeds):
            kj = read_json(sd / 'key.json') or {}
            if kj.get('so_sha256') == h and verify_seed(sd, img, slot)[0]:
                stamp(b, name, kj['key'], 'seed', dict(seed=sd.name, adopted_in_place=True))
                return say(f'guard {name} KEEP key={kj["key"][:16]} (unstamped .so equals seed {sd.name}, verified for '
                           f'{img.ident()})')
        return set_aside(b, name, 'no stamp and no verified seed with these bytes')
    if not so.exists() or sha256_file(so) != st.get('so_sha256'):
        return set_aside(b, name, 'stamp does not match the .so')
    sd = Path(seeds) / name / str(st.get('key', ''))[:16]
    if not (sd / 'key.json').exists():
        return set_aside(b, name, f'stamp key {str(st.get("key"))[:16]} has no published seed to verify against')
    ok, why = verify_seed(sd, img, slot)
    if not ok:
        return set_aside(b, name, f'seed {sd.name} does not verify for {img.ident()}: {why}')
    say(f'guard {name} KEEP key={st["key"][:16]} origin={st.get("origin")} ({why}, {img.ident()})')


def seed_one(name, slot, img, seeds):
    for sd in seed_dirs(name, seeds):
        ok, why = verify_seed(sd, img, slot)
        if not ok:
            say(f'guard {name} seed {sd.name} not for {img.ident()}: {why}')
            continue
        kj = read_json(sd / 'key.json')
        cop = slot / kj['ws'] / 'cached_ops'
        with modlock(cop, name):
            b = cop / name
            if b.exists():
                return say(f'guard {name} present after waiting for its lock: left to the next guard')
            t0 = time.time()
            n = install(sd, slot)
            if not so_of(b, name).exists() or sha256_file(so_of(b, name)) != kj['so_sha256']:
                set_aside(b, name, f'installed seed {sd.name} .so hash mismatch')
                continue
            stamp(b, name, kj['key'], 'seed', dict(seed=sd.name))
        return say(f'guard {name} SEEDED key={kj["key"][:16]} from {sd} ({n} files, {time.time() - t0:.1f} s; {why}, '
                   f'{img.ident()})')
    say(f'guard {name} COLD no seed verifies for {img.ident()} (this boot builds it; publish seeds it)')


def guard(a):
    slot, img = Path(a.slot), Image(a.sqsh, a.tmp)
    if not slot.is_dir():
        say(f'guard SKIP no slot {slot}')
        return 0
    for name, b, ws in modules(slot):
        with modlock(b.parent, name):
            guard_one(name, b, slot, img, a.seeds)
    ws_dirs = sorted(slot.glob(WS_GLOB))
    for name in MODS:
        if not any((c / name).exists() for c in ws_dirs):
            seed_one(name, slot, img, a.seeds)
    return 0


def key_module(name, b, ws, slot, img):
    paths, bad, nsha = closure(b)
    if bad:
        raise RuntimeError(f'relative inputs in build.ninja: {bad[:3]}')
    hs, wh = input_hashes(paths, slot, img)
    miss = [p for p, h in hs.items() if h == 'missing']
    if miss:
        raise RuntimeError(f'{len(miss)} inputs not found (first {miss[0]} -> {wh[miss[0]]})')
    return key_of(name, ws, nsha, hs), hs, wh, nsha


def publish_dir(name, b, ws, slot, img, seeds, origin_note):
    k, hs, wh, nsha = key_module(name, b, ws, slot, img)
    sd = Path(seeds) / name / k[:16]
    so_h = sha256_file(so_of(b, name))
    if (sd / 'key.json').exists():
        return k, sd, False, so_h
    part = sd.parent / f'.{k[:16]}.part{os.getpid()}'
    part.mkdir(parents=True, exist_ok=True)
    with tarfile.open(part / 'mod.tar', 'w') as tf:
        for f in sorted(b.rglob('*')):
            if f.is_file() and f.name != STAMP and not f.name.endswith('.lock'):
                tf.add(f, str(f.relative_to(slot)))
        for p in sorted(p for p in hs if wh[p][0] == 'slot' and not str(wh[p][1]).startswith(str(b) + os.sep)):
            tf.add(wh[p][1], str(Path(wh[p][1]).relative_to(slot)))
    (part / 'key.json').write_text(json.dumps(dict(
        v=V, key=k, name=name, ws=ws, ninja_sha256=nsha, so_sha256=so_h, inputs=hs, where=wh, t=now(),
        node=os.uname().nodename, built_img=str(img.src), note=origin_note), indent=1) + '\n')
    try:
        os.rename(part, sd)
    except OSError:  # another node published the same key first
        shutil.rmtree(part, ignore_errors=True)
        return k, sd, False, so_h
    (sd / 'ok').mkdir(exist_ok=True)
    (sd / 'ok' / f'{img.ident()}.json').write_text(json.dumps(dict(match=True, n=sum(w[0] == 'img' for w in wh.values()),
                                                                   diff=[], ndiff=0, t=now(), img=str(img.src),
                                                                   builder=True)) + '\n')
    return k, sd, True, so_h


def publish(a):
    slot, img = Path(a.slot), Image(a.sqsh, a.tmp)
    for name, b, ws in modules(slot):
        so = so_of(b, name)
        if not so.exists():
            say(f'publish {name} SKIP no .so (build did not finish)')
            continue
        st = read_json(b / STAMP)
        if st and st.get('so_sha256') == sha256_file(so):
            say(f'publish {name} SKIP stamped key={st["key"][:16]} origin={st.get("origin")} (not rebuilt)')
            continue
        try:
            with modlock(b.parent, name):
                k, sd, new, _ = publish_dir(name, b, ws, slot, img, a.seeds, a.why or 'built in this boot (guard ran first)')
                stamp(b, name, k, 'local', dict(seed=sd.name))
        except (OSError, RuntimeError, AssertionError, tarfile.TarError, TimeoutError) as e:
            say(f'publish {name} FAILED {e!r} (module stays unstamped: the next guard removes it)')
            continue
        say(f'publish {name} {"NEW" if new else "EXISTS"} key={k[:16]} {sd} ({img.ident()})')
    return 0


def adopt(a):
    tmp = Path(tempfile.mkdtemp(prefix='fiseed-adopt-', dir=a.tmp or '/tmp'))
    try:
        with tarfile.open(a.tar) as tf:
            mem = [m for m in tf if (m.isfile() or m.issym() or m.isdir()) and re.search(r'/(cached_ops|generated)(/|$)', m.name)]
            if sys.version_info >= (3, 12):
                tf.extractall(tmp, mem, filter='fully_trusted')
            else:
                tf.extractall(tmp, mem)
        img = Image(a.sqsh, a.tmp)
        for name, b, ws in modules(tmp):
            k, sd, new, so_h = publish_dir(name, b, ws, tmp, img, a.seeds, f'adopted from {a.tar}: {a.why}')
            say(f'adopt {name} {"NEW" if new else "EXISTS"} key={k[:16]} so={so_h[:12]} {sd}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def keycmd(a):
    slot, img = Path(a.slot), Image(a.sqsh, a.tmp)
    for name, b, ws in modules(slot):
        k, hs, wh, nsha = key_module(name, b, ws, slot, img)
        n = {w: sum(x[0] == w for x in wh.values()) for w in ('img', 'slot', 'host')}
        say(f'key {name} {k} inputs {n} ninja={nsha[:12]}')
    return 0


def verifycmd(a):
    img = Image(a.sqsh, a.tmp)
    for name in MODS:
        for sd in seed_dirs(name, a.seeds):
            ok, why = verify_seed(sd, img)
            say(f'verify {name} {sd.name} {"MATCH" if ok else "DIFF"} {img.ident()}: {why}')
    return 0


def listcmd(a):
    for name in MODS:
        for sd in seed_dirs(name, a.seeds):
            kj = read_json(sd / 'key.json') or {}
            oks = sorted(f.stem + ('' if (read_json(f) or {}).get('match') else ' (MISMATCH)')
                         for f in (sd / 'ok').glob('*.json'))
            say(f'seed {name} {sd.name} so={kj.get("so_sha256", "")[:12]} inputs={len(kj.get("inputs", {}))} '
                f'{kj.get("t")} verified: {", ".join(oks)}')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['guard', 'publish', 'adopt', 'key', 'verify', 'list'])
    ap.add_argument('--slot')
    ap.add_argument('--sqsh')
    ap.add_argument('--tar')
    ap.add_argument('--why', default='')
    ap.add_argument('--seeds', default=str(SEEDS))
    ap.add_argument('--tmp', default=None)
    a = ap.parse_args()
    if os.environ.get('Q38JIT') == '0' or os.environ.get('FISEED') == '0':
        say(f'{a.cmd} SKIP (Q38JIT=0 / FISEED=0)')
        return 0
    if a.cmd == 'list':
        return listcmd(a)
    if not a.sqsh or not Path(a.sqsh).exists():
        say(f'{a.cmd} SKIP no image sqsh {a.sqsh!r}: modules left as they are' + (
            '; guard without an image removes nothing and installs nothing' if a.cmd == 'guard' else ''))
        return 0 if a.cmd in ('guard', 'publish') else 2
    if a.cmd == 'adopt':
        assert a.tar and a.why, 'adopt needs --tar and --why'
        return adopt(a)
    if a.cmd == 'verify':
        return verifycmd(a)
    assert a.slot, '--slot required'
    try:
        return dict(guard=guard, publish=publish, key=keycmd)[a.cmd](a)
    except Exception as e:  # never block a boot: guard failure leaves the slot as q38jit seeded it, and says so
        say(f'{a.cmd} ERROR {e!r}')
        if a.cmd == 'guard':
            for name, b, _ in modules(Path(a.slot)):
                try:
                    with modlock(b.parent, name, wait=0):
                        set_aside(b, name, f'guard error {e!r}')
                except TimeoutError:
                    say(f'guard {name} UNVERIFIED: its build lock is held by another process; left in place')
        return 0 if a.cmd in ('guard', 'publish') else 1


if __name__ == '__main__':
    sys.exit(main())
