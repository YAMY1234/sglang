#!/usr/bin/env python3
"""Compile-only audit of the exact V2 factory keys used by serving.

Adapted from the V1 accuracy task's validate_precompile.py. No returned kernel
is invoked; the factories compile symbolic CuTe tensors and a fake stream.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import time

import torch

from sglang.kernels.ops.attention.dsa import indexer_vport
from sglang.kernels.ops.attention.dsa._indexer_vport import indexer_fp8 as pidx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    assert os.environ.get('SGLANG_K31_IDX_V2_GB300') == '1'
    assert os.environ.get('SGLANG_K31_IDX_V1_GB300') != '1'
    assert torch.cuda.get_device_capability() == (10, 3)
    assert (pidx.BQ, pidx.N, pidx.TMEM_COLS, pidx.TMEM_EXCLUSIVE) == (8, 256, 512, False)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    expected = [
        ('_score_kernel', (sms, pidx.STORE, 2048, 0, False)),
        ('_score_kernel', (sms, pidx.PUBLISH, 2048, 0, False)),
        ('_score_kernel', (sms, 0, 2048, 0, True)),
        ('_thr_select_kernel', (pidx.samples_for(pidx.CAP + 1, 2048),)),
        ('_cand_select2_kernel', (2048, pidx.CS2_CTAS_PER_SM * sms, False, None, False)),
        ('_rec_plan_kernel', ()),
        ('_split_kernels', (sms, 2048)),
        ('_select_kernels', (sms * 4, 2048)),
    ]
    seen, originals = [], {}
    for name, _ in expected:
        if name in originals:
            continue
        original = originals[name] = getattr(pidx, name)
        assert original.cache_info().currsize == 0

        def record(*positional, _name=name, _original=original, **kwargs):
            assert not kwargs, (_name, kwargs)
            seen.append((_name, positional))
            return _original(*positional)

        setattr(pidx, name, record)
    indexer_vport.precompile_gb300_v2()
    assert seen == expected, seen
    for name, original in originals.items():
        setattr(pidx, name, original)
        assert original.cache_info().currsize == sum(n == name for n, _ in expected)
    for name, positional in expected:
        factory = getattr(pidx, name)
        before = factory.cache_info()
        factory(*positional)
        after = factory.cache_info()
        assert after.hits == before.hits + 1 and after.misses == before.misses
    result = dict(utc=time.time(), verdict='PASS', compile_only=True, kernel_launches=0,
                  scoring_calls=0, helper_calls=1, cute_kernels=11,
                  device=torch.cuda.get_device_name(), factory_keys=seen,
                  cache_info={name: fn.cache_info()._asdict() for name, fn in originals.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
