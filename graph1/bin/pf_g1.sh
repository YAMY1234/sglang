Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis; cd $Y
python3 topx/bin/mkpf5.py graph1g1x@$Y/graph1/items/g1x.env graph1ab1@$Y/graph1/items/ab1.env 2>&1 | cut -c1-300
for i in graph1g1x graph1ab1; do python3 bin/preflight.py --role microbench --json topx/pf/$i.json > graph1/pf-$i.txt 2>&1; echo "$i rc=$?"; grep -E "FAIL|WARN|PASS|RESULT" graph1/pf-$i.txt | cut -c1-200 | tail -8; done
md5sum graph1/items/g1x.env graph1/items/ab1.env topx/ovl/graph1-39471fb5/SHA1SUMS
