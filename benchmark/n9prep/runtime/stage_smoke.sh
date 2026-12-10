#!/bin/bash
set -euo pipefail
TREE=/home/yangminl/Documents/Projects/sglang-r1210-n9
REMOTE=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/n9prep
GSSH=/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh
files=(python/sglang/srt/environ.py python/sglang/srt/layers/attention/dsa_backend.py python/sglang/srt/model_executor/forward_batch_info.py python/sglang/srt/model_executor/model_runner.py python/sglang/srt/model_executor/r1210_control.py benchmark/sparse_mla_h8/smoke_backend.py benchmark/sparse_mla_h8/smoke_control.py benchmark/sparse_mla_h8/R1210-CONTROL.md)
git -C "$TREE" archive HEAD "${files[@]}" | gzip | "$GSSH" rhea "set -e; mkdir -p '$REMOTE'; if [ ! -d '$REMOTE/smoke-tree' ]; then cp -a /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/smla/tree '$REMOTE/smoke-tree'; fi; tar xzf - -C '$REMOTE/smoke-tree'; echo STAGED_N9_SMOKE" 
