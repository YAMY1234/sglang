#!/bin/bash
set -eu
export GPOOL_CLAIM=7f10d672 GPOOL_GPUS=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3
srun --jobid=1603544 --overlap -w 'hecate[0235-0236,0238-0240,0245-0247]' --comment='lead=kimi31pro-atrium-maxtput;task=rbh2' --export=ALL,GPOOL_CLAIM=7f10d672,GPOOL_GPUS,CUDA_VISIBLE_DEVICES --account=coreai_comparch_aarwlt --job-name=rbh2-hardware --cpu-bind=none --nodes=8 --ntasks=8 --ntasks-per-node=1 bash -c '
host=$(hostname -s)
echo "$host $SLURM_JOB_ID.$SLURM_STEP_ID"
nvidia-smi --query-gpu=index,name,power.limit,clocks.mem,clocks.sm --format=csv,noheader | sed "s/^/$host /"
'
