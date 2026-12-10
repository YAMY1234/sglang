#!/bin/bash
# All stock holder/controller and srtctl steps inherit the exact claim context.
set -euo pipefail
: "${N9_REAL_SRUN:?}" "${N9_HOLDER_JOB:?}" "${GPOOL_CLAIM:?}" "${GPOOL_GPUS:?}"
# Inherit GPOOL_GPUS by name: Slurm treats commas in an explicit value as new
# export fields, which would truncate the four-GPU list to zero.
exec "$N9_REAL_SRUN" --jobid="$N9_HOLDER_JOB" --overlap --comment="lead=kimi31pro-atrium-maxtput;task=m1-1boot" --export="ALL,GPOOL_CLAIM=$GPOOL_CLAIM,GPOOL_GPUS" "$@"
