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

Only requests 93 and 94 select a different bucket. The maximum capture size,
request slots, and every bucket at or above 96 remain unchanged. Allocator
capacity and actual graph memory must still be checked on the target GPU.
A new graph shape can select different GEMM tactics; per-op top-k equality
does not establish bitwise whole-model equivalence.

CPU contract check (stdlib only):

```sh
python3 benchmark/cuda_graph/test_owner94_recipe.py
```
