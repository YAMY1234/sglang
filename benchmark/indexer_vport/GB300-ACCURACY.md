# V1 GB300 accuracy vehicle

This experimental port is enabled only with `SGLANG_K31_IDX_V1_GB300=1`
on SM103. Select `vport1` through the existing R1210 forward control file.
The default SM107 path is unchanged. This is not an accuracy approval.

The GB300 scorer uses the Blackwell block-scaled MMA helper, four query
tokens per work item, two accumulator stages and a nonexclusive 512-column
TMEM allocation. V1's MXFP4 encoding, BF16 head arithmetic and lower-key-index
tie rule remain shared with the original implementation. See
`_indexer_vport/SOURCE.md` for the original vLLM code attribution.

The proof command, run inside a claimed GB300 container, is:

```sh
SGLANG_K31_IDX_V1_GB300=1 python3 benchmark/indexer_vport/verify_gb300_v1.py \
  --capture-dir /path/to/exact-captures --out /path/to/equality.jsonl
```

It requires 24 layers with saved BF16 queries and raw head gates. It replays
the served FP8 key-store quantizer, then compares the V1 encoder bytes/scales
and top-2048 sets against an independent torch FP32 implementation of the
MXFP4 formula and BF16 head reduction. TF32 is disabled. Equal scores select
the smaller logical key index. At least one row per capture must see more
than 2,048 keys. A completed proof writes `PASS.json`; missing evidence or a
mismatch cannot produce that marker. No kernel timing is claimed.

To collect exact inputs during a real-weight aggregate boot, set
`SGLANG_K31_V1ACC_CAPTURE_DIR` to a fresh directory. The optional hook captures
once per DSA layer when the R1210 arm is `off1` with the served indexer, one
ordinary eager prefill request, no prefix, and at least 4,096 new tokens.
It computes V1's query/key/raw-gate preparation in a shadow call, without
writing KV or changing the served selection. It saves 192 evenly spaced
queries and all first-chunk keys. This adds one-time projection and copy/write
latency, so that forward must not be used as performance evidence.

The existing i1b captures save normalized head gates rather than raw gates;
they do not satisfy this exact-input proof. A proxy gate is not silently used.

Passing this check proves only equality on the checked inputs on GB300.
GB300 versus Rubin V1 equality and real-generation model accuracy are separate
checks; neither follows from compilation or a top-k unit check.
