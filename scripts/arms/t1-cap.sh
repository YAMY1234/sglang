# B0 + 容量两项：KV FP8、显存占比 0.90。GDN 状态保持 fp32：SM90 上 FlashInfer GDN prefill 的默认只在 fp32 状态池下生效
# （layers/attention/linear/selection.py:_gdn_prefill_default），改 bf16 会退回 Triton prefill，单独放在 t1-mamba-bf16 里测。
source $S/arms/b0-main-fp8-mtp.sh
FLAGS+=(--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.90)
