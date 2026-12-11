#!/bin/bash
set -euo pipefail
HA=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op
R=$HA/r1210/v2acc-b
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPOOL_GPUS" OMP_NUM_THREADS=4
export PYTHONPATH="$R/engine/python:$R/checker" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset SGLANG_K31_IDX_V1_GB300
export SGLANG_K31_IDX_V2_GB300=1
export TMPDIR="$R/step1-cache" TRITON_CACHE_DIR="$R/step1-cache/triton" CUDA_CACHE_PATH="$R/step1-cache/cuda"
export FLASHINFER_WORKSPACE_BASE="$R/step1-cache/flashinfer" TVM_FFI_CACHE_DIR="$R/step1-cache/tvm" TORCH_EXTENSIONS_DIR="$R/step1-cache/torch" CUTE_DSL_CACHE_DIR="$R/step1-cache/cute" SGLANG_JIT_CACHE_DIR="$R/step1-cache/sglang" XDG_CACHE_HOME="$R/step1-cache/xdg"
mkdir -p "$TMPDIR" "$R/step1-gb300"
nvidia-smi -i 0 --query-gpu=index,name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$R/step1-gb300/gpu-before.csv"
python3 "$R/checker/verify_v2_cross_gpu.py" run --arm gb300 --capture-dir "$HA/r1210/v1acc/fresh-captures" --out "$R/step1-gb300/data"
nvidia-smi -i 0 --query-gpu=index,name,uuid,clocks.sm,power.draw,power.limit --format=csv > "$R/step1-gb300/gpu-after.csv"
