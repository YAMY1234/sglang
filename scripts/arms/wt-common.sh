# worktrial 的分支 h100/qwen38-27b-integrated @ 0f4f0f64（= main@9c511c63 + 移植提交）+ 它 benchmark/h100_qwen38_27b/launch.sh 的 COMMON 参数。
# 和它原文的差别（3 处）：权重用官方 FP8 checkpoint 代替「BF16 checkpoint + --quantization fp8」（它自己测过两者在噪声内，S6 / O3）；
# 加了我们 harness 要的 --reasoning-parser qwen3 --enable-metrics；模型名用我们的 served name。其余逐字照抄。
SRC=${WT_SRC:-$W/src/worktrial-0f4f0f64}
MODEL_DIR=$L/models/Qwen3.8-27B-FP8
SERVED=Qwen/Qwen3.8-27B-FP8
FLAGS=(--tensor-parallel-size 1 --reasoning-parser qwen3 --enable-metrics --enable-cache-report
       --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer --decode-attention-backend flashinfer
       --mamba-radix-cache-strategy extra_buffer_lazy
       --speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7
       --chunked-prefill-size 8192 --mem-fraction-static 0.94)
ENVS=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
WT_HIC=(--enable-hierarchical-cache --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first)
