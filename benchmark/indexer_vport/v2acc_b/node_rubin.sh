#!/bin/bash
set -euo pipefail
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
R=$X/r1210/v2acc-b
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPOOL_GPUS" OMP_NUM_THREADS=4
export PYTHONPATH="$R/rubin-engine/python:$R/checker" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset SGLANG_K31_IDX_V1_GB300 SGLANG_K31_IDX_V2_GB300
export TMPDIR="$R/cache" TRITON_CACHE_DIR="$R/cache/triton" CUDA_CACHE_PATH="$R/cache/cuda"
export FLASHINFER_WORKSPACE_BASE="$R/cache/flashinfer" TVM_FFI_CACHE_DIR="$R/cache/tvm" TORCH_EXTENSIONS_DIR="$R/cache/torch" CUTE_DSL_CACHE_DIR="$R/cache/cute" SGLANG_JIT_CACHE_DIR="$R/cache/sglang" XDG_CACHE_HOME="$R/cache/xdg"
mkdir -p "$TMPDIR" "$R/step1-rubin"
nvidia-smi -i "$GPOOL_GPUS" --query-gpu=index,name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$R/step1-rubin/gpu-before.csv"
"$@"
nvidia-smi -i "$GPOOL_GPUS" --query-gpu=index,name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$R/step1-rubin/gpu-after.csv"
