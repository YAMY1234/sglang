# CURVE-INT reader for regrF_int.sh (c1 + c12). Run: gpool-ssh --timeout 170 CLUSTER "bash -s NODE TAG" < rd_int.sh
# c1 part = topx/m17/bin/rd_regrF.sh unchanged (G1c bitwise 16/16, step pooled B-A within +/-0.004, gates 22/22, hook count).
# c12 part = curve/int/cl/cmpint.py c12 on the same boots (ref A-a).
N=$1 T=$2
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
R=$Y/topx/runs
bash $Y/topx/m17/bin/rd_regrF.sh $N $T
echo "== c12 (cmpint.py c12, ref = A-a)"
python3 -I $Y/curve/int/cl/cmpint.py c12 $R/$T-A-a-$N/results.jsonl $R/$T-B-a-$N/results.jsonl $R/$T-B-b-$N/results.jsonl $R/$T-A-b-$N/results.jsonl $R/$T-W-$N/results.jsonl 2>&1 | cut -c1-400
echo "== non-bitwise route / refusal lines per boot"
for b in A-a B-a B-b A-b; do f=$R/$T-$b-$N/g_A/server.log; echo "$b refusal $(grep -c 'is not the one the routes were checked against' $f) nonbitwise $(grep -cE 'non-bitwise small-M route serving|non-bitwise low-M route serving' $f) traceback $(grep -c Traceback $f) nan $(grep -ci 'nan detected' $f)"; done
