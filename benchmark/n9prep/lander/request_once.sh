#!/bin/bash
set -u
ROOT=/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/n9prep
# The exclusive marker records the single authorized alloc attempt; never retry it.
(set -o noclobber; date -u +%FT%TZ > "$ROOT/state/request.started") || exit 2
/home/yangminl/.local/bin/python3.12 -I -B "$ROOT/lander/broker.py" \
  /home/yangminl/Documents/Projects/gpu-pool/bin/gpool --cluster rhea alloc \
  --lead kimi31pro-atrium-maxtput \
  --task 'n9-iter31r;expect=stage-1 GPU forward -3 ms or more with H8 ON vs OFF in-boot; y > 152,278 at c960 or c1040' \
  --nodes 9 --minutes 150 --wait 1440 --detach --json \
  > "$ROOT/state/request.out" 2> "$ROOT/state/request.err"
rc=$?
printf '%s\n' "$rc" > "$ROOT/state/request.rc"
exit "$rc"
