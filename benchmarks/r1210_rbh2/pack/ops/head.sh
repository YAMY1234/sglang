#!/bin/bash
set -eu
root=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2
export GPOOL_CLAIM=7f10d672 GPOOL_GPUS=0,1,2,3 CUDA_VISIBLE_DEVICES=
srun --jobid=1603544 --overlap -w hecate0248 --comment='lead=kimi31pro-atrium-maxtput;task=rbh2' --export=ALL,GPOOL_CLAIM=7f10d672,GPOOL_GPUS,CUDA_VISIBLE_DEVICES --account=coreai_comparch_aarwlt --job-name=rbh2-w2-control --cpu-bind=none --nodes=1 --ntasks=1 --gres=none python3 -I -B "$root/pack/ops/$1" "${@:2}"
