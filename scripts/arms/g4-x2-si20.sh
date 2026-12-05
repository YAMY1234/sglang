# 只差开关 #4：x2 + --stream-interval 20（首 token 照常立刻发）。预期：每轮少一次输出打包和 IPC，上限是 host 间隙 0.3 ms / 轮。注意它改变客户端看到的分块节奏。
source $S/arms/x2-s7-bf16-ckpt3.sh
FLAGS+=(--stream-interval 20)
