#!/usr/bin/env python3
"""jitseed.py SRC_KEY DST_KEY [--n 6] [--jitroot DIR] [--keep-autotune] [--tag T]: one q38jit seed tar for DST_KEY.

It reads only harvest tars already on Lustre (no node, no slot dir): the union of SRC_KEY's newest N tars, newest file
wins. FlashInfer autotune JSON is dropped by default (q38jit's AUTOTUNE pattern: keyed by config, not kernel source), so
a stack with other MoE / FP4 code autotunes for itself. TOOLS16 keyed entries (atk/<key>, cute-dsl-t16/<key>) are exact
and kept. Written as .part, then renamed, plus a json manifest in q38jit's harvest format, so `q38jit.py node-prep
--img DST_KEY` seeds from it.
Use: a key with no harvest yet on a cluster (the srtctl key 125d8428c9d4 on Hecate, TOOLS17 12-17) while another key of
the same image is warm there (125d8428c9d4-topx).
"""
import argparse
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

AUTOTUNE = re.compile(r'(^|/)(flashinfer/)?autotune/|autotun\w*\.json$')  # = bin/q38jit.py
MARK = '.q38jit-seeded.json'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--jitroot', default='/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/jitcache')
    ap.add_argument('--keep-autotune', action='store_true')
    ap.add_argument('--tag', default='seed')
    a = ap.parse_args()
    src = sorted((Path(a.jitroot) / a.src).glob('q38jit-*.json'), reverse=True)
    src = [m.with_suffix('.tar') for m in src if m.with_suffix('.tar').exists()][:a.n]
    if not src:
        sys.exit('no tars under %s/%s' % (a.jitroot, a.src))
    host = os.uname().nodename.split('.')[0]
    out = Path(a.jitroot) / a.dst / ('q38jit-%s-%s-%s' % (time.strftime('%m%dT%H%M%SZ', time.gmtime()), a.tag, host))
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix('.tar.part')
    seen, files, drop = set(), 0, 0
    with tarfile.open(part, 'w') as w:
        for t in src:
            with tarfile.open(t) as r:
                for m in r:
                    nm = m.name[2:] if m.name.startswith('./') else m.name
                    if nm in seen or m.isdev() or nm.endswith(MARK):
                        continue
                    seen.add(nm)
                    if not a.keep_autotune and AUTOTUNE.search(nm):
                        drop += 1
                        continue
                    if m.isfile():
                        w.addfile(m, r.extractfile(m))
                        files += 1
                    else:
                        w.addfile(m)
    part.rename(out.with_suffix('.tar'))
    out.with_suffix('.json').write_text(json.dumps(dict(
        t=time.strftime('%FT%TZ', time.gmtime()), img=a.dst, files=files, bytes=out.with_suffix('.tar').stat().st_size,
        node=os.uname().nodename, tag=a.tag, job=None, seeded_from=[x.name for x in src], src_img=a.src,
        autotune_dropped=drop)) + '\n')
    print('%s.tar: %d files from %d tar(s) of %s, %d autotune files dropped, %.2f GiB' % (
        out.name, files, len(src), a.src, drop, out.with_suffix('.tar').stat().st_size / 2 ** 30))


if __name__ == '__main__':
    main()
