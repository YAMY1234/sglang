# main 上 4 个 DFLASH 专用开关合开（不开 K31 总开关，它还会改别的默认值）：commit 索引一个 kernel 生成、draft KV 追加录成 graph、小拷贝合并、draft 小张量预取进 L2。
source $S/arms/x2-s7-bf16-ckpt3.sh
ENVS+=(SGLANG_OPT_DFLASH_COMMIT_METADATA=1 SGLANG_OPT_DFLASH_AUX_GRAPH=1 SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1 SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1)
