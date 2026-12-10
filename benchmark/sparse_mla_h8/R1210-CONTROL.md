# In-boot prefill crossover

Set `SGLANG_K31_R1210_CTL_FILE` on prefill workers only. The literal
`{hostname}` is resolved once at worker initialization to the short hostname,
so both workers on each node can use a shared mounted control directory.
Write matching controls for both nodes in a prefill group using an atomic
rename (`os.replace`). Each worker stats the file once at an ordinary model
forward boundary and reads JSON only when its inode, mtime or size changes.
There are no per-layer file reads or GPU synchronization operations.

```json
{"arm":"h8-a1-g1","SGLANG_DSA_PREFILL_H8":"1","SGLANG_K31_IDX_R1210":""}
```

The exact schema is a JSON object containing required string `arm` (1–128
characters), optional string `SGLANG_DSA_PREFILL_H8` (`"0"` or `"1"`), and
optional string `SGLANG_K31_IDX_R1210` (0–128 characters), with no additional
keys. Omitted switches use the values captured from the boot environment.
The default H8 boot value remains false. An unreadable or invalid update keeps
the last accepted state and logs `REJECTED`; it never silently substitutes a
new arm. The launch package validates its complete configuration separately.

`ModelRunner.forward` freezes the accepted state as `forward_batch.k31_r1210`
before any layer runs. Only ordinary extend forwards participate: decode,
target verification and draft-extend-v2 are unchanged. The AK prefill path is
eager; a replayed prefill CUDA graph would need separate graphs per switch
state and is outside this hook. H8 executes only on its existing ordinary
non-DCP TRT-LLM path. Static behavior without a control file remains unchanged.

An indexer implementation plugs in by reading
`r1210_indexer_mode(forward_batch)` from
`sglang.srt.model_executor.r1210_control`, then calling
`record_r1210_indexer(forward_batch, actual_implementation_name)` after its
dispatch. This commit stores the future indexer selector; it does not implement
an indexer variant or make a nonempty selector change the existing indexer.
Use the snapshot helper rather than caching the boot environment at import.

Each engine emits one-line JSON prefixed `[k31-r1210] `. Records carry
`event`, `utc`, `arm`, `h8`, `indexer`, `stage` (zero-based PP rank), `pid`,
`ctl` (resolved path), `forward_id`, and `counts`. Counts are cumulative within
that accepted arm: `forwards`, `new_tokens`, `cached_tokens`, `h8_calls`,
`trtllm_calls`, and `indexer_calls` (map by actual implementation). Token counts
come from CPU scheduler metadata, without copying tensors from the GPU.
`ACK` precedes the first forward under a new state; `STAT` follows its first
forward then every ten seconds; `END_ARM` closes the previous state.
The attention counters increment at the actual kernel dispatch, not from the
requested switch. Match all 16 prefill worker stage/host records before
attributing a window. Finish a timed window by changing to a distinct drain
arm so its final `END_ARM` counters are recorded on the next forward.

```bash
# CPU-only boundary/parser smoke, no package imports or GPU initialization.
python3 benchmark/sparse_mla_h8/smoke_control.py --sglang-python python

# Allocated Rubin container only: real forward_extend, static OFF/ON reference,
# followed by control-file OFF/ON/OFF with the opposite static env each time.
python3 benchmark/sparse_mla_h8/smoke_backend.py SMOKE_OUT \
  --sglang-python python --runtime-control
```

The GPU smoke requires exactly identical bytes between file-controlled and
corresponding static outputs. Its JSON also checks engine counters 1/0, 0/1,
1/0 (served/H8) across the three file-controlled forwards. The fixture remains
431 rows on a 212-SM Rubin, 96 heads, physical slots with nonidentity page
mapping and valid top-k lengths 1/63/64/65/2048; this checks integration, not
full-model accuracy or serving throughput.
