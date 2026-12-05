# prefill 融合叠加测试的对照：x2，源码换成集成树 opt3（main + 混合量化 + SiLU 融合 + norm 融合，本地分支 h100/q38-27b-opt 的 c94c1ef18b），开关全关。
source $S/arms/x2-s7-bf16-ckpt3.sh
SRC=$W/src/opt3
