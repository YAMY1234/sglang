# RB-opt：rb-default + 清单（notes/rubin-branch-inventory.md）里对 27B/SM90/FP8/TP1/NEXTN 且不开 HiCache 时能走到的纯开关，gate 已在 c2f1df56 上逐行读过。
# 没开：R3/R4/R6/R7/R12/R14 都挂在 HiCache 上（本 arm 不开 HiCache）；A9 只在 greedy / sparse verify / TP>1 时触发，
# 而模型 generation_config 是 temperature 1.0、top_k 20（非 greedy）；A13 要先开 post-verify CUDA graph 且 mode 3 才生效；A7 有 host 内存嫌疑。
source $S/arms/rb-default.sh
ENVS+=(SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS=1)   # A5：纯文本 extend 的 mrope 位置在 device 上生成（forward_batch_info.py:1754）
ENVS+=(SGLANG_PLB_STREAM_PRIORITY=-1)                 # A6：forward / schedule / copy stream 优先级（model_runner.py:500、scheduler.py:1201,1763）
ENVS+=(SGLANG_FORWARD_HELPER_STREAM_PRIORITY=-1)      # A6：forward 路径 helper stream 优先级（runtime_context.py:1194）
ENVS+=(SGLANG_SPEC_ROW_ARGMAX=1)                      # A10：draft extend 的 top-1 走 split argmax（eagle_worker_v2.py:1485；verify 侧只在 greedy 时用）
FLAGS+=(--enable-decode-warmup)                       # A16：ready 前在 bs 16/4/2/1 各跑一轮 prefill+decode（startup_warmup.py:_refusal 只放行 EAGLEWorkerV2）
FLAGS+=(--freeze-gc-after-startup)                    # R15：scheduler 进程启动后 gc.collect + gc.freeze（scheduler.py:6676-6686）
