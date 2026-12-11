#!/bin/bash
set -euo pipefail
TASK=/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/v2acc-b
GIT=/home/yangminl/Documents/Projects/sglang
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/v2acc-b
# Full immutable Python source at the exact user's Rubin commit; no desktop copy.
git -C "$GIT" archive --format=tar be44afa628 python | gzip -1 | /home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh rhea "mkdir -p $X/rubin-engine; tar xzf - -C $X/rubin-engine; sha256sum $X/rubin-engine/python/sglang/kernels/ops/attention/dsa/indexer_vport.py $X/rubin-engine/python/sglang/kernels/ops/attention/dsa/_indexer_vport/indexer_fp8.py" > "$TASK/evidence/rubin-source.out" 2> "$TASK/evidence/rubin-source.err"
