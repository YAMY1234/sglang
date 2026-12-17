#!/bin/bash
# PUB1 r1 (inside the container, the node's 4 GPUs): build pub1/bench/pubrig.cu with the image's nvcc and run it.
# usage: r1run.sh OUTDIR [R]
K=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/pub1
OUT=$1; R=${2:-40}
[ -n "$OUT" ] || { echo "usage: r1run.sh OUTDIR [R]"; exit 2; }
mkdir -p "$OUT"
export HOME=/tmp/pub1-home-$$
mkdir -p "$HOME"
echo "START $(date -u +%FT%TZ) host=$(hostname)"
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [ -n "$BUSY" ]; then echo "GPUs busy: $BUSY"; echo ABORT_BUSY; rm -rf "$HOME"; exit 4; fi
nvcc --version | tail -1 > "$OUT/nvcc.txt"
if ! nvcc -O2 -std=c++17 -arch=native -Xptxas -v -o "$HOME/pubrig" "$K/bench/pubrig.cu" -lcuda > "$OUT/build.txt" 2>&1; then
  echo BUILD_FAIL; grep -iE "error" "$OUT/build.txt" | head -20; rm -rf "$HOME"; exit 3
fi
echo BUILD_OK
nvidia-smi --query-gpu=index,name,clocks.sm,power.draw,temperature.gpu --format=csv > "$OUT/smi0.txt" 2>&1
timeout 600 "$HOME/pubrig" "$R" > "$OUT/pubrig.txt" 2>&1
echo "RC $?" >> "$OUT/pubrig.txt"
grep -E "^ARM|^FUZZ|ERR|PUBRIG_DONE|^RC" "$OUT/pubrig.txt" | tail -45
rm -rf "$HOME"
echo "DONE $(date -u +%FT%TZ)"
