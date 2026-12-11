# Unit U8: fixed-S D-store integration evidence

Base: `63be4242235d8d54a4d2a79ba3b33f38b7f3447a`. This directory contains desk-only audit, recipes, probes and mechanism readers. **No production SGLang patch or completed asynchronous retry is supplied.** Q7 reservation/drain selection remains open; full per-request HOLD/PASS continuation is incomplete engineering work. No GPU or serving measurements were taken.

- [Hook/result/cost matrix](audit/hook-audit.md) and [PP/DCP retry evidence](audit/bridge-patch-notes.md).
- [Dry GB300 recipe](recipes/README.md), retaining P PP8 and D TP8/attention-DP2/DCP4; unresolved bindings prevent launch.
- [T2/T4 harness and exact future commands](harness/README.md), including whole-keeper diagnostics and separate no-read A/B/A comparisons.
- `hook_tests/test_fixed_s_contract.py`: actual registry/signature/deficit/tail-release CPU fixtures.

From the SGLang checkout:

```sh
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/test_bridge.py
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/hook_tests/test_fixed_s_contract.py
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/harness/test_harness.py
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/recipes/render.py --sglang-repo . --out /tmp/u8-recipe-replay
```

Subdirectory READMEs use the original task working directory for commands. The gbrig planner is an explicitly external dependency; recipe rendering and CPU fixtures are otherwise self-contained given this Git object store and existing PyYAML. Synthetic fixture values are not workload measurements. `T2_pass`, `T4_full_test_pass` and promotion verdicts stay unknown without complete integration evidence.

## Fixed-S bridge probes

Run from the unit directory (no torch import, GPU or dependency install):

```sh
SGLANG_BRIDGE_ROOT=/home/yangminl/Documents/Projects/sglang-k31-dstore-u8 OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B bridge_tests/test_bridge.py
```

The committed copy lives at `tests/dstore_k31/u8/test_bridge.py`. From that checkout:

```sh
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B tests/dstore_k31/u8/test_bridge.py
```

The fixture extracts actual functions from the selected checkout with the Python AST and supplies small host-only collaborators. It does not duplicate the functions under test or import the serving stack.

The tests establish outer early-send suppression, native result side effects before the ordinary sender gate, host-only selective result views for the no-optional-payload case, terminal sender refusal, state left by native retract, and queued transfer ownership absent from the dequeued-work counter. The DCP probe executes the actual worker call and `send_kvcache_dcp` entry method, confirming that reset `index_slice.start` and unchanged native prefix reach the descriptor-plan builder; it stops before vectorized descriptor calculation or GPU transfer.

These are contract probes, not an implementation of request-local retry or a full partial-result continuation. They do not establish PP consensus, cancellation of in-flight DMA, D reservation reuse, optional result payload slicing, memory generations, or no-read TPOT. The native counter fixture executes the real Mooncake enqueue method and FastQueue, but does not run a transfer worker or CUDA event.

The PP release probe executes the real ordered-queue assertion using a stub relay. Independent stage-local selected result views break it; restoring a pending slot in original order passes the assertion. This is only evidence of the ordering contract, not proof of complete PP consensus or safe release.
