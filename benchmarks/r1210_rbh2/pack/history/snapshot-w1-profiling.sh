#!/bin/bash
set -u
root=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2
date -Ins
squeue -hs -j 1603544 -o '%i %80j %M %N'
[[ -f "$root/active-path" ]] || exit 0
IFS= read -r run < "$root/active-path"
[[ "$run" = "$root"/* ]] || exit 1
shopt -s nullglob
for f in "$run"/{status,iteration,cleanup,sequence}.json; do
    [[ -s "$f" ]] && { echo "$f"; head -c 2200 "$f"; echo; }
done
for f in "$run"/{driver,iteration}.{out,err} "$run"/output/*/logs/{*prefill_w*.out,*decode_w0.out,*benchmark*.out,service_atrium-directory.out}; do
    [[ -s "$f" ]] || continue
    echo "$f"
    tail -c 16000 "$f" | tr '\r' '\n' | awk 'length>0' | tail -2 | cut -c1-440
    tail -c 60000 "$f" | grep -aEi 'Traceback|RuntimeError:|AssertionError:|Disk quota exceeded|SIGABRT|\[ERROR\]|slurmstepd: error' | tail -4 | cut -c1-440
done
for f in "$run"/output/*/logs/benchmark.out; do
    [[ -s "$f" ]] || continue
    tail -c 90000 "$f" | tr '\r' '\n' | awk '
      /\[realtime [^]]+ profiling\]/ {block=$0; next}
      block && /rps=.* done=|ttft    p50=|tot     in=/ {block=block "\n" $0}
      END {if (block) print block}'
done
