# B0 + HiCache（host 内存做第二级 KV 缓存，默认 2 倍设备池）
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--enable-hierarchical-cache --hicache-ratio 2)
ENVS+=()
