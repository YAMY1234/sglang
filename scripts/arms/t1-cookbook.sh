# main 官方 cookbook 的 H200（SM90）FP8 格子（docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx）+ MTP 3/1/4。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 --attention-backend flashinfer --chunked-prefill-size 32768 --max-prefill-tokens 32768)
# chunk 32768 → DeepGEMM 预热每个 shape 要跑 65536 个 M（约 25 分钟），并且按 shape 拿 DG_JIT_CACHE_DIR/locks 下的排他锁，
# 会卡住同节点其它正在起动的服务（12-04 18:41–18:50 踩过）。给它一个私有缓存目录，锁就不共享了。
ENVS+=(SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg-cookbook)
