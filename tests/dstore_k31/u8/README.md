# Fixed-S bridge probes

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
