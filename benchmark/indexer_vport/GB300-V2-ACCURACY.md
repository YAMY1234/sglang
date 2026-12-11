# V2 GB300 accuracy vehicle

Set `SGLANG_K31_IDX_V2_GB300=1` on SM103 and select `vport2` through the
R1210 runtime control file. Leave `SGLANG_K31_IDX_V1_GB300` unset or `0`:
the shared plan retains eight-row work items for V2. Rubin defaults stay intact.

The V2 port changes only the capability gate and TMEM allocation: nonexclusive
512 columns instead of Rubin's exclusive 576 columns. FP8 requires two
256-column accumulator stages and no MXFP4 scale-factor columns, so the eight
query rows, Blackwell MMA helpers, BF16 arithmetic and selector are unchanged.
Original vLLM code attribution remains in `_indexer_vport/SOURCE.md`.

Model construction precompiles V2's eleven symbolic CuTe kernels once per rank,
without invoking any returned kernel or creating synthetic scores or engagement
counters. The V1 initializer is not needed. Triton Q quantization, key gathering,
physical-index mapping and plan construction retain normal first-use JIT.

Run these inside a claimed GB300 container, with this checkout on `PYTHONPATH`:

```sh
export SGLANG_K31_IDX_V1_GB300=0 SGLANG_K31_IDX_V2_GB300=1
python3 benchmark/indexer_vport/validate_gb300_v2_precompile.py \
  --out /path/to/precompile-only.json
python3 benchmark/indexer_vport/verify_gb300_v2.py \
  --capture-dir /path/to/v1acc/fresh-captures --out /path/to/equality.jsonl
```

The second command checks the exact 24 files used by the completed V1 proof;
`v1acc-capture-manifest.json` pins filenames, SHA256, histories and geometry.
Different captures cannot pass by replacing the input directory. Original
tensor data stays on cluster. The proof replays served Triton Q quantization
and served FP8 K-store quantization from BF16 captures. K3.1 NoPE raw BF16 head
gates are normalized in BF16, then multiplied by Q scale and softmax scale in
FP32 in served order; V2 rounds those completed weights to BF16 once.

The independent reference converts FP8 Q/K values to FP32, disables TF32 and
computes their unscaled dot products. It rounds ReLU to BF16, updates four
BF16 FMA chains in increasing head order (`h % 4`), rounds each add in
`(chain0 + chain2) + (chain1 + chain3)` to BF16, multiplies the finished head
sum by the FP32 K scale, then rounds the final score to BF16. Moving K scale
before the BF16 ReLU would implement another formula. Causal masking follows;
equal scores, including signed zero, select the smaller logical key index.

Every row's top-2048 set must match exactly, including the named boundary tie
rule and `-1` padding. The checker also verifies gathered K bytes/scales and
BF16 head weights. Evidence is created exclusively, and only a complete match
writes `PASS.json`. This is untimed correctness evidence; it establishes neither
Rubin/GB300 bitwise equality nor real-generation accuracy.
