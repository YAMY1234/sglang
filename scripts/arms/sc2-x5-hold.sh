# x5 + 同前缀在跑时推迟：等待队列里的请求，若有还没进缓存的 prefill 会给它的未命中前缀补 ≥ 1024 token 的 checkpoint，就先不调度（最多 3 s）。
source $S/arms/sc0-x5-ctl.sh
ENVS+=(SGLANG_OPT_HOLD_SHARED_PREFILL_TOKENS=1024 SGLANG_OPT_HOLD_SHARED_PREFILL_MAX_S=3)
