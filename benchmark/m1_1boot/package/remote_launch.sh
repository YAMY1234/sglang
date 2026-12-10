#!/bin/bash
# AK submit.sh / inferencex/submit-cluster.sh native path, frozen for iter31r.
# The lander calls this once through gpool-ssh. No release, renewal or login here.
set -euo pipefail
exp=$1
cd "$exp"
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op
rundir=$X/runs/kimi31pro-rhea-atrium-port
export WS=$X
readarray -t identity < <(/usr/bin/python3 -I -B -c 'import json; d=json.load(open("grant.json")); print(d["id"]); print(d["job"])')
export GPOOL_CLAIM=${identity[0]} GPOOL_GPUS=0,1,2,3
job=${identity[1]}
export N9_HOLDER_JOB=$job CUDA_VISIBLE_DEVICES=$GPOOL_GPUS
test ! -f iteration.json
# Pin the same native harness used by AK. Never follow a mutable bench link to a
# newer bundle if it would silently change the served launcher.
harness=$rundir/323139d9ffef
test -f "$harness/srtslurm.yaml"
bench=$X/bench/1570a54f18398e742342ae00eda3924774a42959+srt-0d4cba6c22d2
ix=$bench/inferencex/inferencex-e2e
test -f "$ix/benchmarks/runtime_settings.sh"
cp "$harness/srtslurm.yaml" ./srtslurm.yaml
export SRTSLURM_CONFIG=$exp/srtslurm.yaml
export PATH=$bench/srtctl-env/bin:$PATH
export N9_REAL_SRUN=$(command -v srun)
mkdir -p "$exp/bin"
cp srun_context.sh bin/srun
chmod 755 bin/srun
export PATH=$exp/bin:$PATH
# Same sparse overlay construction as AK submit.sh's sglang_checkout.
repo=$X/repos/sglang
source_ref=$(/usr/bin/python3 -I -B -c 'import json; print(json.load(open("manifest.json"))["image_ref"])')
test -d "$repo/.git"
test ! -e overlay-src
git -C "$repo" worktree add -q --no-checkout --detach "$exp/overlay-src" "$source_ref"
git -C overlay-src sparse-checkout set python/sglang
git -C overlay-src checkout -q
git -C overlay-src apply --check "$exp/overlay.patch"
git -C overlay-src apply "$exp/overlay.patch"
set -a
. "$ix/benchmarks/runtime_settings.sh"
. ./point.env
set +a
export PYTHONPATH=$ix INFMAX_WORKSPACE=$ix
python multinode_prepare.py recipe.yaml prepared.bin
mapfile -d '' prepared < prepared.bin
python - "${prepared[@]}" --set "model.container=\"$IMAGE_CACHE\"" --unset srun_options.gpus-per-node <<'PY'
import json, os, sys
import acceptance
from infx.srt_slurm.synthetic_acceptance import plan_commands
plans = [list(getattr(p, 'command', p)) for p in plan_commands(sys.argv[1], os.environ['FRAMEWORK'], sys.argv[2:], os.environ)]
if len(plans) != 1:
    raise ValueError('one claim executes one native point')
if plans[0][:2] != ['srtctl', 'apply']:
    raise ValueError('expected original native srtctl apply')
open('allocation-plan.bin', 'wb').write(b''.join(a.encode()+b'\0' for a in plans[0]))
open('allocation-plan.json', 'w').write(json.dumps(plans[0], indent=2)+'\n')
PY
mapfile -d '' allocation_plan < allocation-plan.bin
# Native dry render first: this cannot submit a step or a holder.
dry_plan=("${allocation_plan[@]}")
dry_plan[1]=dry-run
"${dry_plan[@]}" > native-dry.out 2> native-dry.err
if [[ ${N9_NATIVE_DRY_ONLY:-0} == 1 ]]; then
  echo "N9_NATIVE_DRY_PASS $exp"
  exit 0
fi
# A live launch requires the gated Atrium tree used by both arms.
python3 -I -B - <<'PY_CHECK'
import json,pathlib
c=json.load(open('config.json'));a=c['atrium']
assert a['commit'] and len(a['commit']) == 40, 'Atrium served-tree port not gated'
assert pathlib.Path(a['tree_path']+'.commit').read_text().strip()==a['commit'], 'Atrium commit receipt differs'
assert pathlib.Path(a['tree_path']+'.tree').read_text().strip()==a['git_tree'], 'Atrium tree receipt differs'
assert c['functional_gate']['passed'], 'real native P/D functional check has not passed'
PY_CHECK
# One AK holder entry: 150-minute ceiling; native controller preserves holder cleanup reserve.
setsid nohup python holder-launch.py launch --job "$job" --state "$X/holders/$job" --exp "$exp" --seconds 9000 -- "${allocation_plan[@]}" > allocation-launch.log 2> allocation-launch.err < /dev/null &
pid=$!
echo "$pid" > holder-controller.pid
read_iteration() {
  state=MISSING step=- exit_code=- controller_exit_code=- leftovers=0
  [[ -f iteration.json ]] || return 0
  local snapshot
  snapshot=$(/usr/bin/python3 -I -B - <<'PY'
import json
m = json.load(open('iteration.json'))
print(m.get('state', 'UNKNOWN'), m.get('job_id') or '-',
      m.get('exit_code', '-'), m.get('controller_exit_code', '-'),
      len(m.get('leftover_steps', [])))
PY
)
  read -r state step exit_code controller_exit_code leftovers <<< "$snapshot"
}
check_terminal() {
  case "$state" in
    FAILED)
      echo "N9_LAUNCH_FAILED state=$state step=$step exit_code=$exit_code controller_exit_code=$controller_exit_code leftovers=$leftovers; claim kept" >&2
      exit 4
      ;;
    COMPLETED)
      if [[ $exit_code != 0 || $controller_exit_code != 0 || $leftovers != 0 ]]; then
        echo "N9_LAUNCH_FAILED inconsistent completion step=$step exit_code=$exit_code controller_exit_code=$controller_exit_code leftovers=$leftovers; claim kept" >&2
        exit 4
      fi
      echo "N9_LAUNCH_COMPLETED pid=$pid claim=$GPOOL_CLAIM job=$job step=$step state=COMPLETED exit_code=0 dir=$exp"
      exit 0
      ;;
    STARTING|RUNNING|MISSING) ;;
    *)
      echo "N9_LAUNCH_FAILED unknown iteration state=$state; claim kept" >&2
      exit 4
      ;;
  esac
}
for ((i=0; i<60; i++)); do
  read_iteration
  check_terminal
  if ! kill -0 "$pid" 2>/dev/null; then
    controller_rc=0
    wait "$pid" || controller_rc=$?
    read_iteration
    if [[ $controller_rc == 0 ]]; then
      check_terminal
    fi
    echo "N9_LAUNCH_FAILED holder controller exited rc=$controller_rc state=$state step=$step before confirmed startup; claim kept" >&2
    exit 4
  fi
  if [[ $state == RUNNING && $step != - ]]; then
    echo "N9_LAUNCH pid=$pid claim=$GPOOL_CLAIM job=$job step=$step state=RUNNING dir=$exp"
    exit 0
  fi
  sleep 1
done
echo "N9_LAUNCH_PENDING pid=$pid state=$state did not enter within 60s; left running, claim kept; inspect allocation-launch.err" >&2
exit 4
