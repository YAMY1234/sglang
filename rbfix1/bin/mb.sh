#!/bin/bash
# RBFIX1 microbench step (copy of moeb1/bin/mb.sh); MOEB2 microbench step (from MOEC6's mb.sh), cluster-portable (Rhea or Hecate login node): one GPU of holder JOB on
# NODE, V6f image + overlay OVL, bench PY (default moeb1_chain.py) with the args after TAG. PRE: optional prefix.
# usage: OVL=<dir> [PY=sass.py] [TMO=s] bash mb.sh JOB NODE GPU TAG [bench args...]
J=$1; N=$2; GP=$3; TAG=$4; shift 4
[ -z "$TAG" ] && { echo "usage: mb.sh JOB NODE GPU TAG [args]"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
O=$Y/rbfix1
OVL=${OVL:?set OVL}
case "$(hostname)" in
  *hecate*) IMG=${IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443-reg.sqsh} ;;
  *) IMG=${IMG:-$L/q38fn-solis/img/sglang-v6f-rubin-2778443.sqsh} ;;
esac
[ -f "$IMG" ] || { echo "MB-FAIL image $IMG missing on $(hostname)"; exit 3; }
[ -f "$OVL/FILES" ] || { echo "MB-FAIL overlay $OVL missing on $(hostname)"; exit 3; }
OVM=$(grep '^python/' $OVL/FILES | sed "s#.*#$OVL/&:/sgl-workspace/sglang/&:ro#" | paste -sd, -)
mkdir -p $O/logs $O/results
# the srun goes into a step script on Lustre; Hecate (login Slurm 26.05 vs compute 25.11: "Insane message length")
# runs it detached on the holder's node through HEC1's onnode.sh (AGENT-COMMON 12-17 03:0x; survives a dropped ssh)
SS=$O/logs/$TAG.step.sh
cat > $SS <<EOS
cd /tmp
srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=rbfix1-$TAG \\
  --comment "lead=q38fn-rubin-solis;task=RBFIX1-$TAG" \\
  --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,TORCH_EXTENSIONS_DIR=/tmp/rbfix1-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/rbfix1-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/rbfix1-cute-$GP,TRITON_CACHE_DIR=/tmp/rbfix1-triton-$GP \\
  --container-image=$IMG --container-mounts=$L:$L,$OVM --no-container-mount-home --container-workdir=/tmp \\
  timeout -k 10 ${TMO:-900} ${PRE} python3 $O/bench/${PY:-fp1_chain.py} --out $O/results/$TAG.json $* > $O/logs/$TAG.log 2>&1 < /dev/null
EOS
cd /tmp
case "$(hostname)" in
  *hecate*) bash $Y/hec1/bin/onnode.sh --wait $N $O/runs/$TAG.$(date +%s) bash $SS < /dev/null ;;
  *) bash $SS < /dev/null ;;
esac
rc=$?
echo "ended rbfix1 $TAG: $(hostname) job $J node $N gpu $GP rc $rc log $O/logs/$TAG.log"
exit $rc
