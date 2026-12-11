#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-exec lhr --timeout 60 -- 'python3 -I -B /scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v2acc-b/vehicle/read_progress.py' > "$here/progress-current.out" 2> "$here/progress-current.err"
sed -n '/^20/p; /^control.json/p; /^driver/p; /^requests/p; /^client.err/p; /FAILED/p; /^client-final/p; /^counter_summary/p' "$here/progress-current.out"
tail -n 3 "$here/progress-current.err"
