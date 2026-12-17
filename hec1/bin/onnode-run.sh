#!/bin/bash
# HEC1: body run by onnode.sh on the compute node (setsid nohup); records pid / host, runs RUNDIR/onnode.cmd, writes rc.
RD=$1
echo "$$ $(hostname -s) $(date -u +%FT%TZ)" > "$RD/onnode.pid"
cd /tmp
bash "$RD/onnode.cmd"
R=$?
echo $R > "$RD/onnode.rc"
echo "onnode-run end rc=$R $(date -u +%FT%TZ)"
