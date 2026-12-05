# worktrial 用自己的方法报数时的配置 S4（results/raw/s4-s2-mtp6.json 的 cmd + env，main 镜像，不带分支代码）。
# 和它的原命令相比：官方 FP8 checkpoint 代替 BF16 + --quantization fp8；served name 和 parser 用我们的（负载 A 走 /generate，不受影响）。
SRC=$W/src/main-bba82113
MODEL_DIR=$L/models/Qwen3.8-27B-FP8
SERVED=Qwen/Qwen3.8-27B-FP8
FLAGS=(--tensor-parallel-size 1 --reasoning-parser qwen3 --enable-metrics
       --hybrid-cache-checkpoints-level 3 --mem-fraction-static 0.90 --mamba-radix-cache-strategy extra_buffer_lazy
       --speculative-algorithm NEXTN --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7
       --decode-attention-backend flashinfer --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer)
ENVS=(SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1)
