# RB-default：qwen38-fn-rubin @ c2f1df56ee2b（合并基点是 10-28 的 main 4517a5ff，比 bba82113 旧约 3000 个提交）+ 与 t2-track-inf-cap 完全相同的启动参数。
# 12 个 flag 在分支上都存在、名字相同，CPU 上 prepare_server_args 解析通过（logs/rb-cpucheck/out1）。
# 分支没有 --hybrid-cache-checkpoints-level；--mamba-track-interval 的约束同 main：>= num_draft_tokens 且被 page_size 整除（arg_groups/mamba_hook.py:145-147）。
source $S/arms/t2-track-inf-cap.sh
SRC=$W/src/rubin-c2f1df56
# 分支钉 sglang-kernel 0.4.10（FA3 还在 sgl_kernel.flash_attn 里）；镜像是 0.4.11（FA3 已搬走），直接起会 ModuleNotFoundError。
# 0.4.10 装在节点本地 $L/pydeps-rb0410（logs/rb-cpucheck/pip_k0410.sh），只对这个 arm 放到 PYTHONPATH 里；flashinfer 仍是镜像的 0.7.5.post1（分支钉 0.7.2）。
ENVS+=(PYTHONPATH=$SRC/python:$L/pydeps-rb0410)
