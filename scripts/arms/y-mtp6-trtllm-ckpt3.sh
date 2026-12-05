# 他的 draft（MTP 6 步；wikitext 上接受长度 3.8–4.45，高于 DFlash2 的 3.07–4.0）放到我们的栈上：
# trtllm_mha + KV fp8 + 0.90 + track interval + HiCache + bf16 状态 + level 3。MTP 不占 draft 模型的显存，KV 池更大。
source $S/arms/a1-trtllm-cap.sh
FLAGS+=(--speculative-num-steps 6 --speculative-num-draft-tokens 7 --enable-hierarchical-cache
        --mamba-ssm-dtype bfloat16 --linear-attn-prefill-backend flashinfer --max-mamba-cache-size 160 --hybrid-cache-checkpoints-level 3)
