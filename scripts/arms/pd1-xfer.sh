# PD 两侧共用：page 64、本角色的 NCCL 端口、bootstrap 端口、传输后端。由 pd1-p / pd1-d 在设好 PD_ROLE 后 source。
# 端口：PORT 由 pd_point.sh 给（P = 基址+1、D = 基址+2），NCCL 用 PORT+2；bootstrap 端口由 pd_point.sh 用 PD_BOOT 传进来，两侧相同。
# XFER：nvlink = Mooncake 同机 NVLink（cudaIpc，默认）；nixl = NIXL + UCX cuda_ipc；tcp = mooncake_tcp（只做功能验证）。
# --enable-request-time-stats-logging：每个请求一行 ReqTimeStats（decode 侧有 transfer_duration，prefill 侧有 transfer_speed / transfer_total），量传输耗时用。
FLAGS+=(--enable-request-time-stats-logging --page-size 64 --nccl-port $((PORT+2)) --disaggregation-mode $PD_ROLE --disaggregation-bootstrap-port ${PD_BOOT:?PD_BOOT 由 pd_point.sh 设置})
case ${XFER:-nvlink} in
  nvlink) FLAGS+=(--disaggregation-transfer-backend mooncake)
          ENVS+=(MC_INTRANODE_NVLINK=true SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK MC_TCP_ENABLE_CONNECTION_POOL=true);;
  nixl)   FLAGS+=(--disaggregation-transfer-backend nixl)
          ENVS+=(UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp UCX_NET_DEVICES=lo);;
  tcp)    FLAGS+=(--disaggregation-transfer-backend mooncake_tcp);;
  *) echo "bad XFER=$XFER" >&2; exit 9;;
esac
