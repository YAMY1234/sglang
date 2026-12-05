# zb-x2-wt + --radix-cache-skip-decode-insert（Rubin 的 prefill-only 状态缓存，worktrial 手工移植；它只在 MTP 上跑过，和 DFLASH 一起是第一次）。
source $S/arms/zb-x2-wt.sh
FLAGS+=(--radix-cache-skip-decode-insert)
