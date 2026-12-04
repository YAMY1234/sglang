# Qwen3.5 megakernel path (sgl-nvidia-mega) on 1x H100 for Qwen3.8-27B — verdict: NO

Investigated 2026-12-04 (sgl-nvidia-mega @ 6f8c8d9, sglang main @ 882eeba341).

Blockers (each sufficient on its own):
1. Arch guard: `sgl_nvidia_mega/qwen3_5/spec.py:86` isas={sm_100, sm_103}; sglang computes sm_90 on H100 and refuses
   (`sglang/kernels/plugin_kernels/nvidia/spec.py:448`). Unit test asserts sm_90 refused (`test/unit/test_qwen3_5_spec.py:150`).
2. Kernels use Blackwell-only instructions: tcgen05.alloc / tcgen05.mma kind::mxf4nvf4 (`sm103/moe/src/mkm_moe.cu:88,118`),
   tcgen05 FP8 MMA (`sm103/attention/skv2.py:154`), e2m1 conversions (`sm103/hop/src/rlin.cu:320`).
3. Model: only `Qwen3_5MoeForConditionalGeneration` (397B-A17B NVFP4) + its MTP draft are registered (`plugin.py:22,24`);
   dense `Qwen3_5ForConditionalGeneration` (our 27B) is not. Shapes hard-coded (hidden 4096, 60 layers, 512 experts).
4. Server requirements: FP8 KV, trtllm_mha attention, flashinfer_trtllm MoE, TP 2/4/8 decode.

Scope: decode-side (MTP target-verify + EAGLE draft). Our workload is prefill-heavy, so even on Blackwell the upside is limited.

How sglang calls it (for reference): `--enable-nvidia-megakernel` (main: `srt/arg_groups/fields/exec_.py:279`,
`srt/kernel_plugins/nvidia/binding.py:1006,1104`), `SGLANG_NVIDIA_MEGAKERNEL_SLOTS`, package installed in CUDA>=12.9 images.

SM90-portable leftovers (small):
- GDN prefill split-conv (Triton; avoids torch.split copies when Q+K+V width 16*128*2+48*128=10240 > MAX_FUSED_QKV_SPLIT_DIM=8192).
  Not on main; agent's back-of-envelope <1% of prefill time (unmeasured).
- `SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND` (sglang main environ.py:2161): GDN prefill inside breakable prefill CUDA graphs.
- Spec-step CUDA graph (decode, bs 1-8), untested on SM90.

Documented numbers: only GB300 TP8 deltas in commit d86aff9 body (e.g. route_lin bs1 2996->2850 us/step).
