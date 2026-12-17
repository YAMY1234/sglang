#!/bin/bash
# dsw1h desktop fetch + summarize (Hecate): one broker call tars the run's small files (driver log, prep/rmc clock receipts, client files,
# READY, decode-batch and proof lines grepped from the server logs, not the full logs) to results/<RID>/, then runs reduce.py on the desk.
# usage: fetch.sh RID      (RID = the run id launch.sh printed: <mmdd-HHMM>-<claim>)
set -euo pipefail
RID=$1 X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/dsw1h/runs/$1
PK=$(cd "$(dirname "$0")/.." && pwd); OUT=$PK/results/$RID; mkdir -p "$OUT"
P='Decode batch|ENGAGED|DSAMETA|MPREF|S4NS|DROPWIDE|ZERO_EMPTY|FRONT_GRAPH|OutOfMemory|out of memory|Traceback|Error|retract|available_gpu_mem|max_total_num_tokens'
~/Documents/Projects/gpu-pool/bin/gpool-ssh hecate "cd $X && for f in */arm/server-*.log; do grep -E '$P' \$f > \$f.sel; done; \
  tar -czf - drive.log DRIVE_DONE summary.* reduce.out prep.txt rmc.txt gpufree-*-1.txt */arm/READY */arm/BOOTFAIL */arm/*.sel */arm/cmd-*.txt */client 2>/dev/null" < /dev/null | tar -C "$OUT" -xzf -
for f in "$OUT"/*/arm/server-*.log.sel; do mv "$f" "${f%.sel}"; done
python3 -I -B "$PK/bin/reduce.py" "$OUT"
