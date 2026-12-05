# 主机层分开调（64 棵）：KV 主机池 ratio 5 + 状态池 ratio 6（961 槽）。约 211 GB（197 GiB）。
# 依据：KV 池总是满的，状态池实际用到的槽数约等于 KV 的倍数 × 167（ratio 4 时 667、ratio 2 时 336），按同一倍数给（160 × 倍数 + 1）差约 4%；状态池比 KV 多给 1 个倍数就不缺了（o12 对 o7 +0.3 个点）。
source $S/arms/o5-x5.sh
SRC=$W/src/opt4
FLAGS+=(--hicache-ratio 5)
ENVS+=(SGLANG_HICACHE_MAMBA_HOST_RATIO=6)
