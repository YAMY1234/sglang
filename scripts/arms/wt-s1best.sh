# worktrial session1.json 的 best 配置（它端到端回放用的那套，逐字照抄）。--radix-cache-skip-decode-insert 是它分支新增的参数。
source $S/arms/wt-common.sh
FLAGS+=(--hybrid-cache-checkpoints-level 3 --radix-cache-skip-decode-insert --max-running-requests 32 --max-mamba-cache-size 96 --schedule-policy shortest-prefill-first "${WT_HIC[@]}" --hicache-ratio 2)
ENVS+=(SGLANG_LOGPROB_CHUNK_SIZE=256)
