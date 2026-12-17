# rd_ab1.sh RUN (GRAPH1): graph1-ab1 readout. RUN = graph1ab1-<node>. W/V/F/X - R per boot (abtep), then mean by hand.
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis; R=$Y/topx/runs/$1
tail -2 $R/run.log | cut -c1-200
for b in g_A g_B; do echo "== $b"; python3 $Y/topx/an/abtep.py $R/$b/server.log 2>&1 | tail -16 | cut -c1-220; done
grep -h "GRAPH1_COMPOSE_ENGAGED\|GRAPH1_COMPOSE refused\|GRAPH1 load\|GLUE5_COMPOSE hit\|GLUE5_COMPOSE refused" $R/g_*/server.log 2>/dev/null | sed "s/^.*\(TP[0-9]\)/\1/" | cut -c1-200 | sort | uniq -c | sort -rn | head -20
grep -h "Traceback\|GRAPH1: " $R/g_*/server.log 2>/dev/null | sort | uniq -c | head -6 | cut -c1-200
python3 $Y/hec1/bin/engaged.py $R --short 2>&1 | head -12 | cut -c1-250
