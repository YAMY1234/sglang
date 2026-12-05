# B0 + ReplaySSM spec-verify（每请求的 GDN 状态快照更少）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--enable-linear-replayssm-spec)
ENVS+=()
