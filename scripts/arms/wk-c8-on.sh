# worktrial 分支 + 它的 c8 预设，再把分支里移植的 kernel 开关全部打开（预设默认都没开；它自己在 H100 上没测出数）。只用于微基准。
# --enable-fused-qk-norm-rope 显式给上，让按行分块的 QK-norm + RoPE kernel 的调用点一定走到。
source $S/arms/wt-c8.sh
FLAGS+=(--enable-fused-qk-norm-rope)
ENVS+=(SGLANG_Q38C_EXTEND_FASTPATH=1 SGLANG_GDN_PREFILL_ALPHA_FUSED=1 SGLANG_OPT_LINEAR_ATTN_PREFILL_LAUNCH=1 SGLANG_FUSED_QK_NORM_ROPE_ROWS=1 SGLANG_SPEC_ROW_ARGMAX=1)
