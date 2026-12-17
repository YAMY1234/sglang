#!/bin/bash
# TEP8B (cluster side, run on the node through hec1/bin/onnode.sh): the 1N TP4 keys-off regression pair on ONE node, in
# order served (rS) then TEP8B tree (rT), each topx/bin/tep4ab8.sh with 2 plain boots + greedy probe 8.
# usage: bash reg2.sh HOLDER NODE TAG MIN_EACH
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
J=$1; N=$2; T=$3; M=${4:-14}
export TEP4_TASK=TEP8B-reg
bash $Y/tep8b/bin/tep4ab8b.sh $J $N tep8b-${T}S $Y/tep8b/items/rS.env $M
echo "reg2 rS rc $? $(date -u +%FT%TZ)"
bash $Y/tep8b/bin/tep4ab8b.sh $J $N tep8b-${T}T $Y/tep8b/items/rT.env $M
echo "reg2 rT rc $? $(date -u +%FT%TZ)"
