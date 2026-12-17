#!/bin/bash
# TOPX9 pkl1 (12-17 08:2x, NUM13 F-4): package-to-package G1c on one node, 3 separate boots in the acc27 form:
# m11 (official M11 sqsh b390a5f, m11.env), m12 (official M12 sqsh fff414d, m12.env), m13 (M12 sqsh + topx/ovl/m13a-18c97583
# = M13 package a1b50816 bytes, m13.env). Run dirs topx/runs/pkl1-<arm>-NODE. Read: python3 $Y/topx/an/g1x.py RUN...
# usage: bash pkl1run.sh JOB NODE
set -u
J=$1 N=$2
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
[ "$(hostname -s)" = "$N" ] || { echo "PKL1 wrong node $(hostname -s)"; exit 2; }
echo "PKL1 start $J $N $(date -u +%FT%TZ)"
for a in m12 m11 m13; do
  bash $Y/topx/bin/tep4ab9.sh $J $N pkl1-$a $Y/topx/items/pkl1-$a.env 16 < /dev/null
  echo "PKL1 $a rc=$? $(date -u +%FT%TZ)"
done
echo "PKL1 done $(date -u +%FT%TZ)"
