#!/bin/bash
# HEC1 (12-17): run a command on a Hecate compute node, detached, through the login node's intra-cluster ssh hop.
# Why: Hecate login nodes run Slurm client 26.05.5 but every compute slurmd runs 25.11.8, so any srun started on the
# login node fails ("Insane message length"); srun started ON a compute node (client 25.11.8) works. Running the whole
# launcher on the node also follows the lead's 12-17 detached-launch rule (a login outage cannot cancel it).
# usage (on the Hecate login node, via gpool-ssh):
#   bash onnode.sh [--wait] [--hold-owner OWNER] NODE RUNDIR CMD [ARGS...]
#   - NODE must belong to a running job of ours (pam_slurm_adopt); RUNDIR gets onnode.{cmd,log,pid,rc}.
#   - without --wait: prints "STARTED NODE PID" and returns at once.
#   - with --wait: then blocks (the wait loop runs on NODE, not on the login node) and exits with CMD's rc;
#     if this ssh dies the command keeps running on NODE.
#   - TOOLS18 (AUDIT32 F8, 12-17): first runs holdchk.py: a node under a scored hold in force (BACKFILL export) or with a
#     live f13*- step is REFUSED (rc 7, nothing started) unless --hold-owner (or $ONNODE_HOLD_OWNER) names that owner;
#     a RUNDIR under $Y/<owner>/ counts as the owner's own launch (f13c/, f13d/ need no flag).
W=0; HO=${ONNODE_HOLD_OWNER:-}
while :; do case "$1" in --wait) W=1; shift ;; --hold-owner) HO=$2; shift 2 ;; *) break ;; esac; done
N=$1; RD=$2; shift 2
[ -n "$N" ] && [ -n "$RD" ] && [ $# -gt 0 ] || { echo "usage: onnode.sh [--wait] [--hold-owner OWNER] NODE RUNDIR CMD..."; exit 2; }
H=$(dirname "$(readlink -f "$0")")
python3 -I "$H/holdchk.py" "$N" --owner "$HO" --rundir "$RD"
HC=$?
[ $HC = 7 ] && exit 7
[ $HC = 0 ] || echo "HOLDCHK-ERROR rc=$HC: hold check broke, launching unchecked"
mkdir -p "$RD" || exit 2
[ -e "$RD/onnode.pid" ] && [ ! -e "$RD/onnode.rc" ] && { echo "BUSY $RD (onnode.pid without rc)"; exit 3; }
rm -f "$RD/onnode.rc" "$RD/onnode.pid"
printf '%q ' "$@" > "$RD/onnode.cmd"; echo >> "$RD/onnode.cmd"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$N" "setsid nohup bash $H/onnode-run.sh $RD > $RD/onnode.log 2>&1 < /dev/null & sleep 1; cat $RD/onnode.pid 2>/dev/null" < /dev/null
R=$?
[ $R = 0 ] || { echo "SSH-FAILED rc=$R node $N"; exit 5; }
echo "STARTED $N $(cat $RD/onnode.pid 2>/dev/null) $RD"
[ $W = 1 ] || exit 0
ssh -o BatchMode=yes -o ServerAliveInterval=30 "$N" "while [ ! -e $RD/onnode.rc ]; do sleep 15; done; cat $RD/onnode.rc" < /dev/null
RC=$(cat "$RD/onnode.rc" 2>/dev/null)
echo "ENDED $N rc=${RC:-lost-wait} $RD"
exit ${RC:-6}
