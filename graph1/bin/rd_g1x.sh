# rd_g1x.sh RUN (GRAPH1): graph1-g1x readout. RUN = graph1g1x-<node>. Pass = G1c ids + logprobs of arms 1-4 == arm 0, engaged x4.
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis; R=$Y/topx/runs/$1
tail -2 $R/run.log | cut -c1-200
python3 $Y/topx/an/g1cmp.py $R/results.jsonl 2>&1 | tail -12 | cut -c1-300
grep -h "GRAPH1_COMPOSE_ENGAGED\|GRAPH1_COMPOSE built\|GRAPH1_COMPOSE refused\|GRAPH1 load\|GLUE5_COMPOSE hit\|GLUE5_COMPOSE refused\|Q38_AB on" $R/g_*/server.log 2>/dev/null | sed "s/^.*\(TP[0-9]\)/\1/" | cut -c1-220 | sort | uniq -c | sort -rn | head -24
grep -h "Traceback\|Error\|GRAPH1: " $R/g_*/server.log 2>/dev/null | sort | uniq -c | head -8 | cut -c1-200
python3 $Y/hec1/bin/engaged.py $R --short 2>&1 | head -20 | cut -c1-250
