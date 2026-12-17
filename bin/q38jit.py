#!/usr/bin/env python3
"""q38jit.py: one JIT/autotune cache root that is the same path in every container, whatever the claim (stdlib only).

Why: caches embed their own absolute path (ninja build.ninja commands, .ninja_log hashes, inductor, torch extensions).
A seed copied from another claim's path had to be rewritten, and ninja then rebuilt the FlashInfer MoE-prefill JIT
(215-222 s, v6g/README.md). Here the container always sees the cache at /q38jit; only the host side changes
(node-local /raid/scratch/yangminl-jitslot/<image12>, shared by the workers of one node, like TP ranks share ~/.cache).
A Lustre tar carries it to other nodes; seeding is a plain untar (paths and mtimes unchanged).

Every boot, scored renders included (user 12-15 via local lead 12-16 09:50: warm-up should be cached, no extra bans).
Q38JIT=0 is the only opt-out (every subcommand except env/list then does nothing). srt-apply writes RENDER/JITSTATE
(WARM with the seed it will untar, or COLD with why) for readouts to copy into runs/e2e.tsv.

  env       [--root /q38jit]                       print KEY=VALUE cache env lines
  node-prep --img IMG12 [--jitroot DIR]            host side, before workers: mkdir the slot dir; seed it from Lustre
            [--from IMG12[,IMG12..]]               tars of this image when it holds no seed marker yet (then from the
                                                   --from keys' tars, newest first, never overwriting; HARNESS3)
IMG12 may carry an arm suffix (IMG12-<arm>): a separate slot dir and Lustre key for an arm with its own source mounts.
  harvest   --img IMG12 [--jitroot DIR] [--tag T]  host side, after workers: tar the slot dir to Lustre if it has
                                                   files the newest tar lacks; keeps the newest KEEP tars per image
  srt-apply RENDER_DIR [--img IMG12]               patch an srtctl render (config.yaml): mount + env + host_setup
  list      [--jitroot DIR]
Cold autotune for an arm that changes MoE / FP4-GEMM kernel code: Q38JIT_AUTOTUNE=0 at node-prep skips the
FlashInfer autotune JSON (it is keyed by config, not by kernel source).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = '/q38jit'
SLOT = Path(os.environ.get('Q38JIT_SLOT_BASE', '/raid/scratch/yangminl-jitslot'))
JITROOT = Path(os.environ.get('Q38JIT_JITROOT', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/jitcache'))
SELF = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin/q38jit.py'
FISEED = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin/fiseed.py'
# TOOLS23: docker digest -> the Lustre sqsh imported from it (enroot import of that digest), so fiseed can verify seeds
# for a scored render's image by content; rows: <sha256 hex64> TAB <sqsh path> TAB <provenance>
FI_IMAGES = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/fiseed/images.tsv')
KEEP = 6
# Same keys as the h1 packet render (render.py / aot_cache_preflight.py) and dep4k mb.py. HOME is left alone (dynamo
# and the image keep state there); the h1 warm boots (fbw2) hit without it.
CACHE_ENV = {
    'XDG_CACHE_HOME': 'xdg', 'TORCH_HOME': 'torch-home', 'TRITON_CACHE_DIR': 'triton',
    'TORCHINDUCTOR_CACHE_DIR': 'inductor', 'TORCH_EXTENSIONS_DIR': 'torch-ext', 'CUDA_CACHE_PATH': 'nv',
    'TILELANG_CACHE_DIR': 'tilelang', 'FLASHINFER_WORKSPACE_BASE': 'fi', 'FLASHINFER_CACHE_DIR': 'fi-cache',
    'TVM_FFI_CACHE_DIR': 'tvm-ffi', 'SGLANG_CACHE_DIR': 'sglang', 'SGLANG_JIT_CACHE_DIR': 'sglang-jit',
}
AUTOTUNE = re.compile(r'(^|/)(flashinfer/)?autotune/|autotun\w*\.json$')
MARK = '.q38jit-seeded.json'


def now():
    return time.strftime('%FT%TZ', time.gmtime())


def say(msg):
    print(f'{now()} q38jit {msg}', flush=True)


def cache_env(root=ROOT):
    return {k: f'{root}/{v}' for k, v in CACHE_ENV.items()}


def refused():
    c = os.environ.get('SLURM_JOB_COMMENT', '')
    if not c and os.environ.get('SLURM_JOB_ID') and shutil.which('scontrol'):
        r = subprocess.run(['scontrol', 'show', 'job', os.environ['SLURM_JOB_ID']], capture_output=True, text=True)
        m = re.search(r'Comment=(\S+)', r.stdout)
        c = m.group(1) if m else ''
    if os.environ.get('Q38JIT') == '0':
        return 'Q38JIT=0'
    return None


def tars(jitroot, img):
    """(manifest, tar) of this image, newest first."""
    out = []
    for m in sorted((Path(jitroot) / img).glob('q38jit-*.json'), reverse=True):
        t = m.with_suffix('.tar')
        if t.exists():
            out.append((json.loads(m.read_text()), t))
    return out


def untar(tar, dst, skip_autotune=False):
    """Extract without overwriting; tar keeps member mtimes, so ninja sees outputs as up to date."""
    n = skip = 0
    dst = Path(dst).resolve()
    with tarfile.open(tar) as tf:
        for m in tf:
            p = (dst / m.name).resolve()
            if not (p == dst or str(p).startswith(str(dst) + os.sep)) or m.isdev():
                skip += 1
                continue
            if (skip_autotune and AUTOTUNE.search(m.name)) or (not m.isdir() and (p.exists() or p.is_symlink())):
                skip += 1
                continue
            if sys.version_info >= (3, 12):
                tf.extract(m, dst, filter='fully_trusted')
            else:
                tf.extract(m, dst)
            n += m.isfile()
    return n, skip


def files_of(d):
    return sum(1 for f in Path(d).rglob('*') if f.is_file() and f.name != MARK)


def node_prep(a):
    d = SLOT / a.img
    d.mkdir(parents=True, exist_ok=True)
    for k in CACHE_ENV.values():
        (d / k).mkdir(exist_ok=True)
    mark = d / MARK
    skip_at = os.environ.get('Q38JIT_AUTOTUNE') == '0'
    if mark.exists() and not skip_at:
        # BOOT2 12-16: also merge tars harvested after this slot was seeded (non-overwriting), else a module first built
        # elsewhere stays cold here for good (H3 D: q38_d3_ldprobe nvcc 21 s; CuTe DSL cache /q38jit/cute-dsl)
        m = json.loads(mark.read_text())
        seen = set(m.get('tars') or [])
        rows = [r for r in tars(a.jitroot, a.img)[:KEEP] if r[1].name not in seen]
        t0, n_all = time.time(), 0
        for man, tar in rows:
            try:
                n, skip = untar(tar, d)
            except (OSError, tarfile.TarError) as e:
                say(f'merge {tar.name} FAILED: {e!r}')
                continue
            seen.add(tar.name)
            n_all += n
            say(f'merge {tar.name}: {n} new files, {skip} skipped (exists)')
        if rows:
            m.update(tars=sorted(seen), files_after=files_of(d), merged_t=now())
            mark.write_text(json.dumps(m) + '\n')
        say(f'{d} already seeded, {len(rows)} newer tar(s) merged ({n_all} files) in {time.time() - t0:.1f} s, '
            f'{files_of(d)} files')
        return 0
    rows = tars(a.jitroot, a.img)
    if skip_at:
        for f in d.rglob('*'):
            if f.is_file() and AUTOTUNE.search(str(f.relative_to(d))):
                f.unlink()
                say(f'cold autotune: removed {f.relative_to(d)}')
    rows = rows[:KEEP]
    for src in [x for x in (getattr(a, 'from_', None) or '').split(',') if x]:  # HARNESS3: other keys, own key first
        rows += tars(a.jitroot, src)[:KEEP]
    t0, used, n_all = time.time(), [], 0
    for man, tar in rows:
        try:
            n, skip = untar(tar, d, skip_at)
        except (OSError, tarfile.TarError) as e:  # the dir exists, so the worker mount still works (cold for this tar)
            say(f'seed {tar.name} FAILED: {e!r}')
            continue
        used.append(tar.name)
        n_all += n
        say(f'seed {tar.name}: {n} files extracted, {skip} skipped (exists / autotune)')
    mark.write_text(json.dumps(dict(t=now(), tars=used, files=n_all, files_after=files_of(d), node=os.uname().nodename,
                                    cold_autotune=skip_at)) + '\n')
    say(f'{d}: seeded {n_all} files from {len(used)} tar(s) in {time.time() - t0:.1f} s'
        + ('' if rows else ' (no harvest yet: cold boot)'))
    return 0


def harvest(a):
    d = SLOT / a.img
    if not d.is_dir():
        say(f'{d} missing: nothing to harvest')
        return 0
    n = files_of(d)
    mark = d / MARK
    base = json.loads(mark.read_text()).get('files_after', 0) if mark.exists() else 0
    if n <= base and not a.force:
        say(f'{d}: {n} files, {base} after the seed: nothing new, no harvest')
        return 0
    out = Path(a.jitroot) / a.img / f'q38jit-{time.strftime("%m%dT%H%M%SZ", time.gmtime())}-{a.tag}-{os.uname().nodename.split(".")[0]}'
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix('.tar.part')
    rc = subprocess.run(['nice', '-n', '19', 'tar', '-C', str(d), '--exclude', MARK, '-cf', str(part), '.']).returncode
    if rc:
        say(f'tar rc={rc}')
        part.unlink(missing_ok=True)
        return 1
    part.rename(out.with_suffix('.tar'))
    out.with_suffix('.json').write_text(json.dumps(dict(
        t=now(), img=a.img, files=n, bytes=out.with_suffix('.tar').stat().st_size, node=os.uname().nodename,
        tag=a.tag, job=os.environ.get('SLURM_JOB_ID'))) + '\n')
    say(f'harvested {out.name}.tar: {n} files, {out.with_suffix(".tar").stat().st_size / 2**30:.2f} GiB')
    for man, tar in tars(a.jitroot, a.img)[KEEP:]:
        tar.unlink(missing_ok=True)
        tar.with_suffix('.json').unlink(missing_ok=True)
        say(f'pruned {tar.name}')
    return 0


def sqsh_of(cfg_text):
    """The Lustre sqsh of the render's image digest (FI_IMAGES), else None."""
    m = re.search(r'sha256:([0-9a-f]{64})', cfg_text)
    if not m or not FI_IMAGES.exists():
        return None
    for line in FI_IMAGES.read_text().splitlines():
        f = line.split('\t')
        if len(f) >= 2 and f[0] == m.group(1) and Path(f[1]).is_file():
            return f[1]
    return None


def fi_state(sqsh):
    """'FI=WARM name=K16,...' when every managed FlashInfer module has a seed that verifies for SQSH, else FI=COLD (why)."""
    if not sqsh:
        return 'FI=COLD (no sqsh for this image digest in fiseed/images.tsv: fiseed off, modules build at first use)'
    sys.path.insert(0, str(Path(FISEED).parent))
    import fiseed
    img, got, miss = fiseed.Image(sqsh), [], []
    for name in fiseed.MODS:
        sd = next((d for d in fiseed.seed_dirs(name, fiseed.SEEDS) if fiseed.verify_seed(d, img)[0]), None)
        (got if sd else miss).append(f'{name}={sd.name}' if sd else name)
    return (f"FI=WARM {','.join(got)}" if not miss else f"FI=COLD no verified seed for {','.join(miss)}") + \
        f' (fiseed, verified for {img.ident()})'


def fi_cmds(img, sqsh):
    slot = f'{SLOT}/{img}'
    return ([f'python3 -I {FISEED} guard --slot {slot} --sqsh {sqsh}'],
            [f'python3 -I {FISEED} publish --slot {slot} --sqsh {sqsh}'])


def img_of(cfg_text):
    m = re.search(r'sha256:([0-9a-f]{12})', cfg_text)
    return m.group(1) if m else None


def srt_apply(a):
    """Patch an srtctl render dir in place (config.yaml is copied into OUTPUT_DIR when the sbatch script starts)."""
    import yaml  # the srt-slurm venv has it; run with  <w4>/srt-slurm/.venv/bin/python bin/q38jit.py srt-apply ...
    cfgp = Path(a.render) / 'config.yaml'
    text = cfgp.read_text()
    scored = (Path(a.render) / 'SCORED').exists() or bool(re.search(r"why=score|\bH?1?_?SCORED: ['\"]?1", text))
    img = a.img or img_of(text)
    assert img, 'image digest not found in config.yaml; pass --img'
    cfg = yaml.safe_load(text)
    mounts = list(cfg.get('extra_mount') or [])
    spec = f'{SLOT}/{img}:{ROOT}'
    sqsh = sqsh_of(text)
    if any(m.endswith(':' + ROOT) for m in mounts):
        hs = dict(cfg.get('host_setup') or {})
        if sqsh and not any('fiseed.py' in c for c in hs.get('commands') or []):  # TOOLS23: add fiseed to an older apply
            g, pub = fi_cmds(img, sqsh)
            cmds = list(hs.get('commands') or [])
            i = max((k + 1 for k, c in enumerate(cmds) if 'q38jit.py node-prep' in c), default=len(cmds))
            td = list(hs.get('teardown') or [])
            j = min((k for k, c in enumerate(td) if 'q38jit.py harvest' in c), default=len(td))
            hs.update(commands=cmds[:i] + g + cmds[i:], teardown=td[:j] + pub + td[j:])
            cfg['host_setup'] = hs
            tmp = cfgp.with_suffix('.yaml.q38jit')
            tmp.write_text(yaml.safe_dump(cfg, sort_keys=False, width=200))
            cfgp.with_suffix('.yaml.pre-fiseed').write_text(text)
            os.replace(tmp, cfgp)
            say(f'{cfgp}: + fiseed guard/publish ({sqsh})')
        else:
            say(f'{cfgp}: already has a {ROOT} mount, unchanged')
        say(jitstate(a.render, img, a.jitroot, scored, sqsh))
        return 0
    cfg['extra_mount'] = mounts + [spec]
    env = dict(cfg.get('environment') or {})
    env.update(cache_env())
    cfg['environment'] = env
    hs = dict(cfg.get('host_setup') or {})
    q = ' '.join(f'{k}={os.environ[k]}' for k in ('Q38JIT_AUTOTUNE',) if k in os.environ)
    # Appends to an existing host_setup (BOOT bootfix.py puts its weight prefetch there).
    g, pub = fi_cmds(img, sqsh) if sqsh else ([], [])  # TOOLS23: fiseed guard after node-prep, publish before harvest
    hs.update(commands=list(hs.get('commands') or []) + [f'{q} python3 -I {SELF} node-prep --img {img}'.strip()] + g,
              teardown=list(hs.get('teardown') or []) + pub + [f'python3 -I {SELF} harvest --img {img} --tag srt'],
              nodes=hs.get('nodes', 'all'), ignore_failure=True, timeout_seconds=max(int(hs.get('timeout_seconds') or 0), 600))
    cfg['host_setup'] = hs
    tmp = cfgp.with_suffix('.yaml.q38jit')
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False, width=200))
    cfgp.with_suffix('.yaml.pre-q38jit').write_text(text)
    os.replace(tmp, cfgp)
    (Path(a.render) / 'Q38JIT').write_text(json.dumps(dict(t=now(), img=img, mount=spec, env=cache_env())) + '\n')
    say(f'{cfgp}: + mount {spec}, + {len(CACHE_ENV)} cache env, + host_setup node-prep/harvest (img {img})'
        f'{" (scored render)" if scored else ""}; {jitstate(a.render, img, a.jitroot, scored, sqsh)}')
    return 0


def jitstate(render, img, jitroot, scored, sqsh=None):
    """RENDER/JITSTATE: one line, WARM (the Lustre seed node-prep untars) or COLD (why), for runs/e2e.tsv; TOOLS23 adds
    FI=WARM|COLD for the fiseed-managed FlashInfer modules (exact-keyed, verified for the render's image)."""
    t = tars(jitroot, img)
    if t:
        m = t[0][0]
        line = f"JIT=WARM img={img} seed={t[0][1].name} files={m.get('files')} seed_t={m.get('t')}"
    else:
        line = f"JIT=COLD img={img} (cache mounted, no Lustre seed for this image yet: this boot fills it)"
    try:
        line += ' ' + fi_state(sqsh)
    except Exception as e:  # the state line must never block a render
        line += f' FI=UNKNOWN ({e!r})'
    line += f" scored={int(scored)} rendered={now()}"
    (Path(render) / 'JITSTATE').write_text(line + '\n')
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['env', 'node-prep', 'harvest', 'srt-apply', 'list'])
    ap.add_argument('render', nargs='?')
    ap.add_argument('--img')
    ap.add_argument('--jitroot', default=str(JITROOT))
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--tag', default='manual')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--from', dest='from_', default='')
    a = ap.parse_args()
    if a.cmd == 'env':
        print('\n'.join(f'{k}={v}' for k, v in cache_env(a.root).items()))
        return 0
    if a.cmd == 'list':
        for m in sorted(Path(a.jitroot).glob('*/q38jit-*.json')):
            d = json.loads(m.read_text())
            print(m.parent.name, m.stem, d.get('files'), f"{d.get('bytes', 0) / 2**30:.2f}GiB", d.get('node'), d.get('t'))
        return 0
    why = refused()
    if why:
        say(f'SKIP {a.cmd}: {why} (cache off by request)')
        if a.cmd == 'srt-apply' and a.render:
            (Path(a.render) / 'JITSTATE').write_text(f'JIT=COLD ({why}) rendered={now()}\n')
        return 0 if a.cmd == 'srt-apply' else 3
    if a.cmd == 'srt-apply':
        return srt_apply(a)
    assert a.img and re.fullmatch(r'[0-9a-f]{12}(-[a-z0-9]+)?', a.img), f'--img must be the 12-hex image digest prefix [-arm], got {a.img}'
    assert all(re.fullmatch(r'[0-9a-f]{12}(-[a-z0-9]+)?', x) for x in a.from_.split(',') if x), a.from_
    return (node_prep if a.cmd == 'node-prep' else harvest)(a)


if __name__ == '__main__':
    sys.exit(main())
