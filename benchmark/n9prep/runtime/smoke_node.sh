#!/bin/bash
set -euo pipefail
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
ROOT=$X/r1210/n9prep
RUN=$ROOT/runtime-smoke
mkdir -p "$RUN" "$ROOT/cache"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPOOL_GPUS" OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/smoke-tree/python" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$ROOT/cache" TRITON_CACHE_DIR="$ROOT/cache/triton" CUDA_CACHE_PATH="$ROOT/cache/cuda"
export FLASHINFER_WORKSPACE_BASE="$ROOT/cache/flashinfer" TVM_FFI_CACHE_DIR="$ROOT/cache/tvm"
export TORCH_EXTENSIONS_DIR="$ROOT/cache/torch" CUTE_DSL_CACHE_DIR="$ROOT/cache/cute"
export SGLANG_JIT_CACHE_DIR="$ROOT/cache/sglang" XDG_CACHE_HOME="$ROOT/cache/xdg"
{
  date -u +%FT%TZ
  hostname -s
  printf 'claim=%s gpu=%s\n' "$GPOOL_CLAIM" "$GPOOL_GPUS"
  sed -n '/Cpus_allowed_list/p' /proc/self/status
  nvidia-smi -i "$GPOOL_GPUS" --query-gpu=name,uuid,clocks.sm,clocks.max.sm,power.limit,power.draw,temperature.gpu --format=csv,noheader
} > "$RUN/environment.txt"
python3 "$ROOT/smoke-tree/benchmark/sparse_mla_h8/smoke_backend.py" "$RUN" --sglang-python "$ROOT/smoke-tree/python" --runtime-control > "$RUN/stdout.log" 2> "$RUN/stderr.log"
