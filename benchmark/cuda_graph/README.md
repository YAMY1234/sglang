# Exact request bucket for the DCP4 owner-merge boundary

`dcp_owner94.json` adds only request bucket 94 to the supplied six-token
verify ladder. Use its JSON as `--cuda-graph-config` in place of the explicit
`--cuda-graph-bs-decode`/`--cuda-graph-max-bs-decode` arguments; retain all other
serving settings. It does not change the engine's default configuration.

At six verify tokens per request, 94 requests produce 564 rows. With four
context-parallel ranks and 424 resident merge slots, the existing guard admits
423 non-owner waiters. Padding to the 96-request graph would produce 576 rows
and 432 waiters, so it takes multicast. The residency and cluster guards remain
unchanged. Do not force owner mode on unsupported hardware or larger shapes.

Only graph selection counts 93 and 94 select a different bucket. When the
target runner requires DP synchronization, this count is the maximum across
DP ranks; a DP-local draft runner uses its local count. The maximum capture size,
request slots, and every bucket at or above 96 remain unchanged. Allocator
capacity and actual graph memory must still be checked on the target GPU.
A new graph shape can select different GEMM tactics; per-op top-k equality
does not establish bitwise whole-model equivalence.

CPU contract check (stdlib only):

```sh
python3 benchmark/cuda_graph/test_owner94_recipe.py
```

Captured-input GPU check (three input sets, four context-parallel ranks):

```sh
torchrun --standalone --nproc-per-node=4 \
  benchmark/cuda_graph/check_owner94_captures.py \
  --captures /path/to/captures --output /path/to/result.json
```

The script documents the capture format. It compares multicast and owner
merges bitwise on identical pushed candidates, then checks exact sorted index
equality between a padded 576-row multicast call and a 564-row owner call.
It reports raw order differences separately because independent local
candidate pushes may reorder indices. Three alternating captured input sets
also replay through 300 graph calls to cross the 8-bit epoch-tag wrap.
Padded 600-row and 672-row controls check that the enabled owner setting still
takes the guarded multicast path at the unchanged larger buckets.
