#!/bin/bash
# TOOLS20 (12-17): NCCL sm_107 rebuild, both checks in one 1N item on NODE (run via onnode.sh):
#  1. ncclinit.py arms lazy,b107,lazy2,b107b (pip NCCL vs the build: init time, all-reduce/all-gather bitwise suite);
#  2. only if every arm's ar_sha and ar_suite agree on all ranks: the in-server ABBA (topx/bin/tep4ab.sh, ncclab.env).
# usage: bash ncclab.sh JOB NODE
J=$1; N=$2
[ -z "$N" ] && { echo "usage: ncclab.sh JOB NODE"; exit 2; }
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
LIB=$Y/tools20/nccl/v2.30.7-1-sm107/libnccl.so.2
[ -s $LIB ] || { echo "ncclab: no built lib $LIB"; exit 3; }
bash $Y/tools20/bin/ncclinit.sh $J $N nccl2 lazy,b107,lazy2,b107b
S=$Y/tools20/runs/nccl2-$N/summary.txt
V=$(grep -o -E "'ar_(sha|suite)': '[0-9a-f]+'" $S | sort | uniq -c)
echo "ncclab: microbench sha groups:"; echo "$V"
if [ "$(echo "$V" | grep -c ar_sha)" != 1 ] || [ "$(echo "$V" | grep -c ar_suite)" != 1 ] || \
   [ "$(grep -c -E "^  r[0-3] " $S)" != 16 ]; then
  echo "ncclab: KILL: the build is not bitwise with pip NCCL (or an arm failed); no server A/B"; exit 4
fi
env TEP4_TASK=TOOLS20-ncclab bash $Y/topx/bin/tep4ab.sh $J $N t20ncclab $Y/tools20/items/ncclab.env 24
