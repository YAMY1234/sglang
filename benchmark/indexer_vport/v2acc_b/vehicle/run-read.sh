set -euo pipefail
p=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/v2acc-b
test -f "$p/client-final.RC"
set +e
python3 -I -B "$p/accuracy/compare.py" --run "$p/accuracy-runs/final" --meta "$p/pack/prompts.meta.json" --server-log "$p/runs/v2acc-read/server-nvl72d034-t06.err" --server-log "$p/runs/v2acc-read/server-nvl72d034-t13.err" --out "$p/accuracy-runs/final/read" > "$p/reader.out" 2> "$p/reader.err"
rc=$?
printf '%s\n' "$rc" > "$p/reader.RC"
head -n 5 "$p/accuracy-runs/final/read/result.txt"
exit "$rc"
