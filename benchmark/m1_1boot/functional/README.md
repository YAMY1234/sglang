# One-boot real P/D functional harness

This is the m1-pd2 real SGLang P PP2 + D TP2/attention-DP2 harness and unchanged eight-layer/16-expert synthetic BF16 model, adapted to one service/arena/P/D boot. It uses one GB300 node/four GPUs, the served passive arena / context-store topology and four count-split native posters per prefill stage. This checks completion and switching, with no performance or model-accuracy claim.

Stage this directory at `$HA/r1210/m1-1boot/functional`, and the engine Python tree at `functional/engine/python`. The engine raw Python revision must be passed explicitly. The harness reuses the container's Rust tree extension through symlinks in the staged engine directory. The exact Atrium commit `e4baaa451c290b1506bcc110c30b9ce876b26ad6`, Git tree `309818993208282467986112bfa0456d39813482`, must already be independently verified at `$HA/r1210/m1-1boot/atrium-tree/<commit>`; the launch mounts that directory read-only and never changes its files.

One group file drives all M1 switches. The harness atomically writes only `arm`, `SGLANG_K31_M1`, H8=`0`, and the empty indexer selector. The worker resolves `ATRIUM_SGL_P_NATIVE_POST_FILE=.../native-post.{pid}.txt`, initializes it and owns subsequent writes. The harness never writes that native file or changes any environment variable after startup. Exact e4baaa45 first prepares the current load with the old native policy, then reads the file for the next load. Therefore each boundary sends real cache-restoring P/D requests until both stages emit target r1210 ACKs, before starting the checked phase.

Phases are OFF1, ON and OFF2, each with six checked growing-context turns (4096 initial tokens, 64-token suffix and eight generated IDs per turn) plus separately recorded transition/proof requests. Complete cumulative counters are sampled after a bounded 31-second wait and one unique short no-cache-hit request, because Atrium's `PrefillSide.maybe_log` has a hardcoded 30-second interval. These bounded requests flush proof; they are neither timing trials nor keep-alive load. The reader checks stage and server process identity across all phases, ACK tuples, F2 holds/permission, frozen engine flags, native readiness, monotonic counters, six completions and error logs.

Raw `python_batches` and `ids_fenced` count only attempted native-policy preparation. Exact Atrium's default OFF path uses Python posting and the restored fence without incrementing those counters. The reader reports `default_python_batches_derived = load_batches - native_batches - python_batches`, supported by the pinned `LinkerCore.start/_start_native/run_batch` branches. OFF requires positive loads and this derived default-Python count, zero native/unfenced/refused deltas, and complete OFF F2/engine proof. ON requires positive native/unfenced and no Python/default-Python/refused/fenced deltas. `native_flips` must rise once ON and once OFF: it counts both directions, so an ON-only native_flips expectation would contradict this pinned API. The stable checked windows themselves exclude the transition flips.

Run through the existing gpool LHR broker, after staging and confirming the current claim:

```bash
~/Documents/Projects/gpu-pool/bin/gpool-exec lhr --timeout 20 -- 'bash /scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/m1-1boot/functional/launch-pd.sh oneboot-01 /scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/r1210/m1-1boot/atrium-tree/e4baaa451c290b1506bcc110c30b9ce876b26ad6 ENGINE_COMMIT CLAIM HOLDER HOST 0,1,2,3'
```

Launch returns immediately; inspect the output directory's `STEP`, `RC`, `RESULT.json`, `LOG-PROOF.json` and full server logs. Renew the used claim as needed; do not release it or cancel the holder. Only the harness's recorded child process groups are terminated on exit. Ports are P31280/D31281/bootstrap32098/service32090.

After retrieving evidence:

```bash
/home/yangminl/.local/bin/python3.12 -I -B functional/verify_logs.py --evidence EVIDENCE_DIRECTORY --out EVIDENCE_DIRECTORY/LOG-PROOF-RECHECK.json
/home/yangminl/.local/bin/python3.12 -I -B functional/selftest.py
bash -n functional/launch-pd.sh functional/pd-in-container.sh
```
