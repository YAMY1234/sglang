#!/bin/bash
# TOOLS17 val16 replicate on one node: old harness (topx/bin/tep4ab.sh + tp4mb.py) and new harness (tools16 tep4ab4.sh +
# tp4mb3.py, warm once the node has its keyed caches) alternating, same items as val16 (tools16/items/val16-{old,new}.env).
# val16 v1 (hecate0337 12-17) read new-cold A-B = old +0.0001 ms but new-warm +0.0078 ms, one boot each: this tells a
# systematic harness shift from the per-capture slot noise. Runs: $Y/topx/runs/t17{o,w}<k><TAG>-<node>.
# usage: bash val16b.sh JOB NODE TAG [SEQ (default 'o w o w')]
J=$1; N=$2; T=${3:-b1}; SEQ=${4:-o w o w}
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
I=$Y/tools16/items
k=0
echo "val16b $T start $(date -u +%FT%TZ) seq $SEQ"
for p in $SEQ; do
  k=$((k + 1))
  if [ "$p" = o ]; then
    TEP4_TASK=TOOLS17 bash $Y/topx/bin/tep4ab.sh $J $N t17o$k$T $I/val16-old.env 13 < /dev/null
  else
    TEP4_TASK=TOOLS17 bash $Y/tools16/bin/tep4ab4.sh $J $N t17w$k$T $I/val16-new.env 13 < /dev/null
  fi
done
echo "val16b $T done $(date -u +%FT%TZ)"
