# GB300 D-store dry recipe (u8)

`rendered/dstore-lhr.dry.yaml` is a schema-2 ARIA recipe encoded as JSON (valid YAML), derived from the exact gbrig native snapshot. It is **a dry integration artifact**, not a launch-qualified recipe. `rendered/integration-contract.json` lists the required semantics and unresolved bindings. `OPEN_*` values are visible placeholders, not invented environment variables or defaults.

The retained shape is LHR GB300, four nodes with four GPUs each: P uses two nodes for one PP8 server (TP1, layers `12,12,12,12,12,12,12,9`); D uses two nodes for TP8 / attention-DP2 / DCP4 / attention-TP4. Page size remains native 64; Atrium's **logical** block is 256. The logical size must be advertised and checked by the integrated adapter, not implemented by changing `--page-size`.

Run the following from the u8 task directory. Both commands are local and dry only:

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B \
  recipes/render.py --out recipes/rendered

OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B \
  ../gbrig/harness/aba.py \
  --aria-root ../gbrig/aria --run gbrig-lhr \
  --native-recipe recipes/source-native-lhr.yaml \
  --atrium-overlay recipes/rendered/dstore-lhr.dry.yaml \
  --claim DRY-U8-NO-CLAIM --holder 999999 \
  --nodes dry-p0,dry-p1,dry-d0,dry-d1 \
  --duration 600 --warmup-per-lane 1 --concurrency 480 \
  --arm-budget-minutes 110 --cluster lhr \
  --name-prefix u8-dstore-dry \
  --out recipes/gbrig-dry-replay --dry-run
```

The second output directory must be new/empty, as required by the existing gbrig harness. The retained execution used `recipes/gbrig-dry`; its `plan.json` says `dry_run: true`, `boot_conditions_verified: false`. It checks identical nodes/replay and writes A/B/A arm recipes; it is not the full ARIA/srtctl renderer and cannot establish runtime integration. Fake names are only dry-run inputs. No claim was requested or inspected. No SGLang source overlay is supplied to this offline command: the integrated run must use the fixed SGLang `63be4242235d` plus U8's minimal patch, **not** gbrig's later `engine-0ea17cb424.patch`.

`render.py` and its native snapshot are portable; use `--sglang-repo /path/to/sglang` to select a Git object store containing the exact pinned base. The gbrig planner is an external task dependency shown explicitly in the command above.

The inherited native `rust_tree_core` extension is pinned at **18f0ac81a20f**, not S63. Its ABI compatibility with S63 plus the bridge must be demonstrated or it must be rebuilt with recorded identity before launch. This dry recipe does not qualify that artifact.

The renderer also executes just `_validate_prefill_start` and `_validate_prefill_complete` from the exact SGLang Git object using CPU stubs. Both roles pass `prefill_start`; both refuse `prefill_complete`. This is validation of those policy predicates, not a server import or boot. `checks.json` records this scope. `command-preview.txt` prints role arguments/environment and directory argv as comments; native launcher-assigned rank/address arguments are absent.

Concrete switches:

- P: `ATRIUM_ROLE=ctx`, `ATRIUM_SGL_P_RETAIN=0`, `ATRIUM_SGL_P_POSTED_WAIT=0`, `ATRIUM_SGL_GATE_WAIT_MS=0`, `ATRIUM_SGL_P_VERDICT=1`, `ATRIUM_SGL_P_NATIVE_POST=1`.
- D: `ATRIUM_ROLE=gen`, `ATRIUM_SGL_TP_GEN=1`, decode radix off, and per-rank own-host arena GiB left `OPEN_Q2_D_HOST_GIB_PER_RANK`.
- Both: `ATRIUM_SGL_EXPORT_EPOCH=1`, `ATRIUM_NOTIFY_NATIVE=1`, `ATRIUM_SGL_MOVER=1`, `SGLANG_PLUGINS=atrium`, mounted tree/plugin metadata on `PYTHONPATH`, native NIC names from the LHR rig.
- Both: `--disaggregation-decode-allocation-policy prefill_start`. `SGLANG_DISAGG_STAGING_BUFFER=0` concerns native P→D disaggregation only; Atrium must still use GPU read staging and DCP reconstruction.
- Service: `--gen-pool --gen pool --instance-main gen --validate-export-epoch`. Directory is colocated on first decode, matching the existing frontend placement without introducing a fifth node.

The four retired `ATRIUM_SGL_P_HBM`, `ATRIUM_SGL_P_HBM_DEMOTE`, `ATRIUM_SGL_P_STORE`, `ATRIUM_SGL_STORE_ORDER_GRACE_S` keys are absent from the output, as are the native-poster mode file and service `--ctx-store`, `--ctx-unreadable`, `--no-host-moves`, long lease timeout and `keep_prev_snap=1`. Native `SGLANG_HICACHE_COW_PER_LAYER=1` remains unchanged because it is inherited native behavior; T1 must show that no retained P tree content introduces COW waits. Disabling the P tree is not used to substitute for correct no-retain adapter behavior.

Required integration still has work:

- The audited Atrium base does not implement the native-poster flag or logical256 layout. `TP_GEN=1` currently rejects attention-DP2. Those are explicit U1/U6 seams, not evidence that the switches work already.
- Q2 fixes snapshot/host budgets and P passive arena placement/entry point. The dry recipe intentionally contains no made-up arena command and no zero-capacity default. Add only P passive-host services; D ranks own their local host arenas. The directory's expected participants must count every actual hello: 16 engine ranks plus the integrated P passive-host participants.
- Own D host is the first demotion destination; second-tier transfer is **D HBM directly to P host over the NIC**, with no host-to-host relay (the shared correction overrides the draft plan). A list of two policy targets does not prove that ordering; no such list is set.
- Q3–Q8 remain open exactly as named in the contract sidecar. In particular, compact prompt remains the native `1`; truthful identities must be wired by Q5, and `EXPORT_EPOCH=1` alone does not supply all-member/state validation.
- Pin the integrated Atrium tree and plugin metadata, finalize the S63+U8 source overlay, then require all member/state/logical256/native poster/notify capabilities at startup. Missing capability must refuse the requested mode. Do not accept the base's plain-SGLang fallback.

No GPU timing, throughput, accuracy, capacity budget, or performance parity is claimed. No sync/wait was added: these files only render configuration offline.
