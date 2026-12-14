#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#SBATCH --job-name=aria-op-kimi31pro-rhea-atrium-port-c960-atr-a5bk3np9hfcs-c960-iter21r
#SBATCH --output=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/output/%j/logs/sweep_%j.log

#SBATCH --nodes=9

#SBATCH --ntasks=9
#SBATCH --ntasks-per-node=1



#SBATCH --segment=9


#SBATCH --account=coreai_comparch_trtllm
#SBATCH --time=02:30:00
#SBATCH --partition=batch-xdr


#SBATCH --exclusive



#SBATCH --mem=0



#SBATCH --signal=B:TERM@120



#SBATCH --nodelist=hecate0101,hecate0102,hecate0103,hecate0104,hecate0105,hecate0106,hecate0107,hecate0108,hecate0109



#SBATCH --no-requeue



#SBATCH --comment=lead=kimi31pro-atrium-maxtput;task=rb9-score-hecate




# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Orchestrator runs on HOST (needs srun access), spawns containerized workers
# Config: /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/config.yaml
# Generated: 20261214_005203

set -e
# Submission uses a login-architecture venv. Keep its executables out of every
# compute step, starting with the first preflight srun; retain site/Slurm paths.
IFS=: read -r -a aria_host_path <<< "${PATH:-/usr/bin:/bin}"
aria_native_path=""
for aria_path_entry in "${aria_host_path[@]}"; do
    case "${aria_path_entry%/}" in */srtctl-env/bin) continue ;; esac
    aria_native_path="${aria_native_path:+${aria_native_path}:}${aria_path_entry}"
done
export PATH="${aria_native_path:-/usr/bin:/bin}"
unset aria_host_path aria_native_path aria_path_entry

# Hecate: the entire all-node bare-host gate, including a step that never
# starts, is bounded before uv/bootstrap, image import, JIT or model work.
# Site/scheduler Prolog before batch-script entry is outside this bound.
export ARIA_NIC_PREFLIGHT_EPOCH=$(date +%s)
export SRTCTL_OUTPUT_DIR="/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/output/${SRTCTL_ITERATION_OUTPUT_ID:-${SLURM_JOB_ID}}"
timeout --signal=TERM --kill-after=2s 55s srun ${SRTCTL_ITERATION_PREFIX:+--job-name=${SRTCTL_ITERATION_PREFIX}nic} --overlap --kill-on-bad-exit=1 --nodes="${SLURM_JOB_NUM_NODES}" --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 bash -c 'h=$(hostname); python3 /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/runs/kimi31pro-hecate-atrium-port32/323139d9ffef/assets/nic/preflight.py '"'"'[{"name":"role:prefill","nodes":[0,1,2,3],"image":"/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh","identity":{"requested":"lmsysorg/sglang:dev-kimi-k31-pro-cu134@sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","digest":"sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","uri":"dockerhub.nvidia.com#lmsysorg/sglang:sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e"},"env":{"UCX_NET_DEVICES":"mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_11:1"},"l3":[]},{"name":"role:decode","nodes":[4,5,6,7],"image":"/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh","identity":{"requested":"lmsysorg/sglang:dev-kimi-k31-pro-cu134@sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","digest":"sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","uri":"dockerhub.nvidia.com#lmsysorg/sglang:sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e"},"env":{"UCX_NET_DEVICES":"mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_11:1"},"l3":[]}]'"'"' || { rc=$?; echo "NIC_PREFLIGHT FAIL node=$h exit=$rc"; exit "$rc"; }'


# Setup directories
SRTCTL_SOURCE="/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/bench/1570a54f18398e742342ae00eda3924774a42959+srt-0d4cba6c22d2/inferencex/inferencex-e2e/utils/srt-slurm"
OUTPUT_BASE="/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/output"
OUTPUT_DIR="${OUTPUT_BASE}/${SRTCTL_ITERATION_OUTPUT_ID:-${SLURM_JOB_ID}}"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Rendered by `srtctl render`: nothing submitted this script, so nothing copied the
# recipe into OUTPUT_DIR after sbatch handed back the job id. Stage it here instead.
cp "/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/rendered"/*.yaml "${OUTPUT_DIR}/"


# Export for Python orchestrator to use the same paths
export SRTCTL_OUTPUT_DIR="${OUTPUT_DIR}"

# Redirect stderr to stdout (SLURM captures both via --output)
exec 2>&1

echo "=========================================="
echo "🚀 srtctl Sweep Orchestrator"
echo "=========================================="
echo "Job ID: ${SRTCTL_ITERATION_OUTPUT_ID:-${SLURM_JOB_ID}}"
echo "Config: /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/runs/c1024-attempt3/config.yaml"
echo "Nodes: ${SLURM_JOB_NUM_NODES}"
echo "CPUs per node: ${SLURM_JOB_CPUS_PER_NODE:-unknown}"
echo "CPUs on orchestrator node: ${SLURM_CPUS_ON_NODE:-unknown}"
echo "GPUs per node: ${SLURM_GPUS_PER_NODE:-unknown}"
echo "Container: /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh"
echo "Start: $(date)"
echo "=========================================="
echo ""

# submit.py always copies the original submission config to OUTPUT_DIR/config.yaml.
# For override jobs it also writes the resolved runtime config below.
echo "Runtime config: ${OUTPUT_DIR}/config.yaml"

# Set source directory for container mounts (/configs)
export SRTCTL_SOURCE_DIR="${SRTCTL_SOURCE}"


export ARIA_NIC_PREFLIGHT_COMMAND='h=$(hostname); python3 /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/runs/kimi31pro-hecate-atrium-port32/323139d9ffef/assets/nic/preflight.py '"'"'[{"name":"role:prefill","nodes":[0,1,2,3],"image":"/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh","identity":{"requested":"lmsysorg/sglang:dev-kimi-k31-pro-cu134@sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","digest":"sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","uri":"dockerhub.nvidia.com#lmsysorg/sglang:sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e"},"env":{"UCX_NET_DEVICES":"mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_11:1"},"l3":[]},{"name":"role:decode","nodes":[4,5,6,7],"image":"/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/image-cache/lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh","identity":{"requested":"lmsysorg/sglang:dev-kimi-k31-pro-cu134@sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","digest":"sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e","uri":"dockerhub.nvidia.com#lmsysorg/sglang:sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e"},"env":{"UCX_NET_DEVICES":"mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_11:1"},"l3":[]}]'"'"' || { rc=$?; echo "NIC_PREFLIGHT FAIL node=$h exit=$rc"; exit "$rc"; }'

export GPOOL_CLAIM=faceb009

export GPOOL_GPUS=0,1,2,3


echo ""
echo "Preparing srtctl environment..."

# Use compute-arch uv from srt-slurm/bin (installed by make setup ARCH=<compute_arch>)
# This avoids arch mismatch when login node (x86_64) != compute node (aarch64)
export PATH="${SRTCTL_SOURCE}/bin:$HOME/.local/bin:$PATH"

# Use a compute-specific venv so we don't pick up the login node's .venv/
# (which may be built for a different arch, e.g. x86_64 login vs aarch64 compute)
export UV_PROJECT_ENVIRONMENT="${SRTCTL_SOURCE}/.venv-compute"

if ! command -v uv &> /dev/null; then
    echo "ERROR: uv not found. Run 'make setup ARCH=<compute_arch>' first."
    echo "  e.g., make setup ARCH=aarch64  (for GB200/Grace compute nodes)"
    exit 1
fi

echo "Using uv $(uv --version)..."

if [ -n "${DYNAMO_WHEEL_NAME:-}" ] || [ "${SRTCTL_PREFETCH_AI_DYNAMO:-0}" = "1" ]; then
    if [ -f "${SRTCTL_SOURCE}/src/srtctl/runtime_scripts/dynamo_wheels.py" ]; then
        uv run --no-project --python "${DYNAMO_PYTHON_VERSION:-3.12}" --with pip \
            python "${SRTCTL_SOURCE}/src/srtctl/runtime_scripts/dynamo_wheels.py" prefetch
    else
        echo "WARNING: ${SRTCTL_SOURCE}/src/srtctl/runtime_scripts/dynamo_wheels.py not found"
    fi
fi



echo "Running orchestrator on host (with srun access)..."
echo ""

# Run orchestrator on the HOST (not in container) so it has access to srun
# The orchestrator will spawn containerized workers
# Output goes to SLURM's --output (sweep_%j.log)
set +e  # Temporarily disable exit-on-error to capture exit code
cd "${SRTCTL_SOURCE}"
# Lock-protected venv sync to avoid concurrent .venv-compute teardown/recreate
# races across simultaneous SLURM jobs sharing this directory. uv may decide
# the existing venv is invalid (broken python interpreter symlink) and tear
# it down + rebuild; if N jobs do that at once they stomp each other with
# "Directory not empty" / "Failed to spawn 'python -m'" / missing CACHEDIR.TAG
# errors. The flock serializes only the venv init; the lock is released
# before the actual sweep so jobs still run in parallel.
flock -x "${SRTCTL_SOURCE}/.venv-compute.lock" uv sync --python 3.12 --no-dev
# The orchestrator runs in the background so that a TERM or INT to this shell reaches it, once: `scancel --signal=TERM
# --batch` (a cancel that lets the job end itself) or `#SBATCH --signal=B:TERM@<seconds>` ahead of the time limit. Its
# handler stops the workers and its cleanup runs host_setup's teardown while the job can still start steps; this shell
# waits for it. (A plain scancel ends the job at once: no step starts after it, so no teardown can run.)
uv run --python 3.12 --no-dev --no-sync python /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2/pack/launch/do_sweep.py "${OUTPUT_DIR}/config.yaml" &
SWEEP_PID=$!
SWEEP_SIGNALS=0
trap 'SWEEP_SIGNALS=$((SWEEP_SIGNALS + 1)); if [ "$SWEEP_SIGNALS" = 1 ]; then echo "Batch shell: signal received, forwarding SIGTERM to the orchestrator (pid ${SWEEP_PID})"; kill -TERM "${SWEEP_PID}" 2>/dev/null; fi' TERM INT
while :; do
    SEEN_SIGNALS=$SWEEP_SIGNALS
    wait "${SWEEP_PID}"
    EXIT_CODE=$?
    # a signal interrupts the wait, not the orchestrator: wait again for its own exit status
    [ "$SWEEP_SIGNALS" != "$SEEN_SIGNALS" ] || break
done
trap - TERM INT
set -e  # Re-enable exit-on-error

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Sweep completed successfully"
else
    echo "✗ Sweep failed (exit code: $EXIT_CODE)"
fi
echo "End: $(date)"
echo "=========================================="

exit ${EXIT_CODE}