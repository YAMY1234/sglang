#!/usr/bin/env python3
"""Recreate a fresh isolated ARIA checkout from the recorded local production pin.

Only the new --aria-root is written. This does not stage remote files or allocate
GPUs. The production ARIA implementation and engine overlay are not vendored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    pins = json.loads((here / 'pins.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aria-root', type=Path, required=True)
    parser.add_argument('--source-infra', type=Path, default=Path(pins['aria_source_infra']))
    parser.add_argument('--engine-repo', type=Path, default=here.parents[1])
    args = parser.parse_args()
    root = args.aria_root.resolve()
    if root.exists():
        raise ValueError('choose a new ARIA root; existing directories are never overwritten')
    for rel, hashes in pins['source_files'].items():
        if digest(args.source_infra / rel) != hashes['source_sha256']:
            raise ValueError(f'production source differs from the recorded pin: {rel}')
    overlay = subprocess.check_output([
        'git', '-C', str(args.engine_repo), 'diff', pins['image_source_commit'],
        pins['engine_commit'], '--', 'python/sglang', ':(exclude)*.md'])
    if hashlib.sha256(overlay).hexdigest() != pins['runtime_overlay_sha256']:
        raise ValueError('generated engine overlay differs from the served gbrig overlay')
    shutil.copytree(args.source_infra, root / 'infra')
    subprocess.run(['patch', '--batch', '-p1', '-d', str(root), '-i',
                    str(here / 'patches/aria-gbrig.patch')], check=True)
    for rel, hashes in pins['source_files'].items():
        if digest(root / 'infra' / rel) != hashes['patched_sha256']:
            raise ValueError(f'patched ARIA file differs: {rel}')
    shutil.copytree(here / 'workloads', root / 'workloads')
    shutil.copytree(here / 'run-seeds', root / 'runs')
    for site in ('lhr', 'aga'):
        run = root / 'runs' / f'gbrig-{site}'
        reference = root / 'workloads/inferencex' / f'gbrig-{site}' / 'reference'
        reference.mkdir()
        shutil.copy2(here / 'package' / f'native-{site}.yaml', reference / 'recipe.yaml')
        (run / 'recipes/reference').mkdir(parents=True)
        shutil.copy2(reference / 'recipe.yaml', run / 'recipes/reference/native.yaml')
        (run / 'src').mkdir()
        (run / 'src/sglang').symlink_to(args.engine_repo.resolve())
        for name in ('aiperf', 'dlb-ai-agent', 'inferencex', 'srt-slurm'):
            source = args.source_infra.parent.parent / f'kimi31pro-{site}-1201-dfl2/src' / name
            (run / 'src' / name).symlink_to(source)
    target = root / 'engine-0ea17cb424.patch'
    target.write_bytes(overlay)
    print(json.dumps({'aria_root': str(root), 'source_overlay': str(target),
                      'overlay_sha256': digest(target), 'remote_work_performed': False}))


if __name__ == '__main__':
    main()
