#!/bin/bash
# TOPX8 rb1 (12-17 06:5x): overlay-base check on one node, 5 separate boots img, ovla, ovlb, ovla, img (items
# topx/items/rb1-*.env, generator topx/bin/mkrb1.py), launcher topx/bin/tep4ab8.sh. Run dirs topx/runs/rb1-<arm><k>-NODE.
# usage: bash rb1run.sh JOB NODE
set -u
J=$1 N=$2
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
CM="--comment=lead=q38fn-rubin-solis;task=TOPX8"
SR="/usr/bin/srun --jobid=$J --overlap --cpu-bind=none -N1 -n1 -w $N"
[ "$(hostname -s)" = "$N" ] || { echo "RB1 wrong node $(hostname -s)"; exit 2; }
echo "RB1 start $J $N $(date -u +%FT%TZ)"
$SR --gres=none "$CM" --job-name=topx8-links bash $Y/topx/bin/links5.sh > $Y/topx/runs/rb1-links-$N.log 2>&1 < /dev/null
grep -h 'LINKS_' $Y/topx/runs/rb1-links-$N.log
for a in img1 ovla1 ovlb1 ovla2 img2; do
  bash $Y/topx/bin/tep4ab8.sh $J $N rb1-$a $Y/topx/items/rb1-${a%[0-9]}.env 18 < /dev/null
  echo "RB1 $a rc=$? $(date -u +%FT%TZ)"
done
echo "RB1 done $(date -u +%FT%TZ)"
