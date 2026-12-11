STATUS: DONE GB300 D-store recipe dry-rendered and fixed-S policy predicates checked; runtime integration remains explicitly open. (2026-12-11T08:41:55Z)

1. No GPU, cluster call, allocation, boot, performance timing, or Atrium/SGLang edit in this subtask.
2. Native gbrig LHR shape preserved: P PP8/TP1; D TP8/attention-DP2/DCP4/attention-TP4; four nodes, four GPUs/node.
3. Both roles use `prefill_start`; native page size stays 64 while the required Atrium logical block is 256.
4. D gen, P no-retain, epochs, per-request verdict and fixed native-poster requests are present; old ctx-store/P-HBM switches are absent.
5. CPU execution of the actual S63 policy functions: prefill_start PASS for both roles; prefill_complete refused for both.
6. Existing gbrig A/B/A planner: DRY_RUN_PASS, same nodes/replay, boot conditions unverified. This is not a production srtctl/boot validation.
7. Resource values, P passive arenas and U1/U6 integration stay named OPEN seams; Q2–Q8 were not decided.
8. No measured ms, served/vLLM/SOL comparison, numerics result, per-stage saving or runtime zero-overhead claim.

## Outputs and exact reproduction

- `recipes/source-native-lhr.yaml`: exact native source snapshot; SHA256 `57c83a5a5edc04e0ab79417264eb6e8e7842967211af69e072aca8e893888db5` (matches gbrig successful-retry recipe).
- `recipes/render.py`: offline renderer; dependencies are stdlib plus existing OS pure-Python PyYAML, as gbrig uses; no install/build. The snapshot is self-contained; `--sglang-repo /path/to/sglang` selects a portable Git object store containing S63, without checkout.
- `recipes/rendered/dstore-lhr.dry.yaml`: full recipe (JSON is valid YAML).
- `recipes/rendered/integration-contract.json`: fixed requirements, artifact identities, named OPEN seams, `ready_to_boot:false`.
- `recipes/rendered/checks.json`: actual fixed-S validator outcomes and verification scope.
- `recipes/rendered/command-preview.txt`: environment/role argv/directory argv; dry comments, not a launch script.
- `recipes/gbrig-dry/plan.json` and three arm YAMLs: existing gbrig planner output, using fake dry claim/holder/nodes only.
- `recipes/README.md`: exact replay commands and operational integration requirements.

Commands run from `/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/ds-u8`:

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B recipes/render.py
```

Output:

```text
PASS: native GB300 shape, retired flags absent, fixed-S prefill_start validators.
DRY ONLY: integration-contract.json lists the unresolved launch bindings; no GPU or cluster calls.
```

```bash
OMP_NUM_THREADS=4 /home/yangminl/.local/bin/python3.12 -I -B ../gbrig/harness/aba.py \
  --aria-root ../gbrig/aria --run gbrig-lhr \
  --native-recipe recipes/source-native-lhr.yaml \
  --atrium-overlay recipes/rendered/dstore-lhr.dry.yaml \
  --claim DRY-U8-NO-CLAIM --holder 999999 \
  --nodes dry-p0,dry-p1,dry-d0,dry-d1 \
  --duration 600 --warmup-per-lane 1 --concurrency 480 \
  --arm-budget-minutes 110 --cluster lhr --name-prefix u8-dstore-dry \
  --out recipes/gbrig-dry --dry-run
```

Output: `status=DRY_RUN_PASS, arms=3, same_nodes=true, same_replay=true, boot_conditions_verified=false, native_as_both_arms=false`.

The gbrig planner requires a fresh output directory. README uses `recipes/gbrig-dry-replay` for reproduction. No source overlay was passed: the existing gbrig runtime was `0ea17cb424`, but this task requires `63be4242235d` plus minimal U8 patches. The successful gbrig engine patch is **not** selected or promoted by this recipe. The inherited rust-tree extension remains pinned at `18f0ac81a20ff6e5fa5798729e29eef53777155d` (native snapshot `:388–397`), not S63; its ABI/artifact compatibility must be demonstrated or rebuilt with identity before launch. This is `ARTIFACT_BINDINGS`, not a fixed-S runtime qualification. The official client fields are unchanged. The 600-second/c480/110-minute values in the dry plan are inherited gbrig diagnostic inputs and budget estimates, not measurements from u8 and not the official 3600-second y score.

## Evidence and exact switch mapping

`A` below means Atrium base `d05d951b354c27e5a674cbe0f0757eade3f33607` (shared k31-dstore-base, including PPR and gather); source paths are relative to `/home/yangminl/Documents/Projects/atrium-k31-dstore`. `S` means exact SGLang object `63be4242235d8d54a4d2a79ba3b33f38b7f3447a`, paths relative to `python/sglang/srt/`. The CPU validator is extracted by `git show S:path`; it does not import the moving checkout.

| Requested item | Recipe disposition and source |
|---|---|
| Native P shape | Snapshot `recipes/source-native-lhr.yaml:50`, `:102`, `:160`, `:188`: two nodes/eight GPUs, PP8/TP1, layers 12×7+9. |
| Native D shape | Snapshot `:192`, `:291`, `:292`, `:294`: two nodes/eight GPUs, TP8/DCP4/attention-DP2, hence attention-TP4. Native GB300 wide-push stays 0 at `:211`. |
| Native policy | Snapshot native `early` at `:174`, `:352`; dry recipe changes both to prefill_start. S `arg_groups/pd_disaggregation_hook.py:247–280` accepts this topology; `:208–212` rejects prefill_complete. `:268–276` rejects native disaggregation staging and invalid lookahead; dry env sets staging=0, Rust server=0, lookahead=1. |
| D gen / plugin | `ATRIUM_ROLE=gen`, `ATRIUM_SGL_TP_GEN=1`, `SGLANG_PLUGINS=atrium`; A `atrium/adapters/sglang/settings.py:132–143`, `pyproject.toml:21–25`. P retains `ctx` as reader role. Historical plugin tree/site mounts: old AK recipe `boot1/inplace/stk/setak/recipes-rhea/A5bK3nP9H-c960-d505w4-fence-cow-ak.yaml:141,566–568`. |
| D radix | `disable-radix-cache=true`, `disaggregation-decode-enable-radix-cache=false`. Native gbrig resolved D radix-off evidence: `../../results/gbrig.md`, “Actual policy”; S `arg_groups/pd_disaggregation_hook.py:100–129`. |
| P retains nothing | `ATRIUM_SGL_P_RETAIN=0`; A `atrium/adapters/sglang/settings.py:162`; plan `ATRIUM-DSTORE-PLAN-1210.md:59–64`. No P HBM/store/demote switch is emitted. The native P tree is preserved for scheduler/linker use, with integration required to skip finished-prompt insertion. |
| Remove old store | All four `ATRIUM_SGL_P_HBM`, `ATRIUM_SGL_P_HBM_DEMOTE`, `ATRIUM_SGL_P_STORE`, `ATRIUM_SGL_STORE_ORDER_GRACE_S` absent. Old switches at AK recipe `:134–136,148`; plan A `:59,72–79`. No service ctx-store/unreadable/no-host-moves/keep_prev_snap or lease-timeout override. |
| D ownership service | `--gen-pool --gen pool --instance-main gen --validate-export-epoch`; A `atrium/service/main.py:156–169`. Directory first-decode placement keeps four-node topology. `--expect` remains an explicit integration count; A `atrium/service/membership.py:122–128` counts actual participant hellos. |
| Epochs | `ATRIUM_SGL_EXPORT_EPOCH=1` on both roles; A settings `:141`, caps `:296–298,329–332`. Full member/state generations are a U1/U7 capability requirement, not inferred from this scalar switch. P OWNER_BOOT is **not** enabled: A caps `:327–328` only supports a non-pipeline server. |
| P verdict / no scheduler wait switch | `ATRIUM_SGL_P_VERDICT=1`, `P_POSTED_WAIT=0`, `GATE_WAIT_MS=0`; A settings `:156–159`. Actual nonblocking result/retry behavior remains U4/U7/U8 work. |
| Native notification and posting | `ATRIUM_NOTIFY_NATIVE=1` (A settings `:197`) plus `ATRIUM_SGL_P_NATIVE_POST=1` (K+ `e4baaa451:atrium/adapters/sglang/prefill.py:578–590`). No `P_NATIVE_POST_FILE`: K+ `linker.py:696–731` would stat/read the mode per load batch. Native poster is absent from A, so U6 must port it and refuse any missing startup capability. |
| Logical 256 | Sidecar requires `logical_block_tokens=256`, native page64 unchanged (`source-native-lhr.yaml:169,301`). A connector `:185–189` currently derives tpb from scheduler.page_size; no logical256 env/CLI exists. U1 `build_dstore_layout` is the required integration seam; changing page-size would be wrong. |
| D own host | Real `ATRIUM_SGL_ARENA_GIB` carries explicit `OPEN_Q2_D_HOST_GIB_PER_RANK`; A settings `:138–139`, connector `:264–270`. No guessed allocation or implicit zero. |
| NIC mapping | Rig native devices at snapshot `:118,190,352–353`; Atrium uses pipe-separated one-device-per-agent mapping, A `nicagent.py:45–55`. A comma list is rejected by the adapter. |
| Demotion / P arenas | Shared `../DSTORE-UNIT-COMMON.md` correction fixes own D host first, then direct D HBM→P host, never host relay. Q2 controls arena budgets/NUMA. Old `arena_daemon` is absent from A; no dead command copied. Generic A `atrium/hostd/daemon.py:291–328` exists but its integrated P-state role/count remains U5/Q2, not assumed. |

## OPEN seams and normal-path cost

The machine-readable list is `recipes/rendered/integration-contract.json:open_seams`. Q2 chooses/account snapshots and D/P host capacity, NUMA placement and exhaustion. Q3 picks nonblocking shorter-plan rebudget. Q4 fixes transfer-only leases. Q5 supplies token-exact tail encoding and truthful input identity while native compact prompt remains `1` (snapshot `:212`). Q6 supplies the required holder-word/owner-reset proof and state generations. Q7 selects reservation/reset protocol for asynchronous PP retry. Q8 resolves/quantifies prompt-state capture cost. None is chosen here.

Additional named integration seams: `U1_LOGICAL256`, `U1_DCP_MEMBERS`, `U5_PASSIVE_HOST`, `U6_NATIVE_POSTER`, `U1_STARTUP`, `ARTIFACT_BINDINGS`. A caps `:179–184` rejects TP_GEN with attention-DP2; A connector `:444–464,494–504` can fall back to plain SGLang. Thus setting flags cannot by itself produce the requested working mode. The output keeps `ready_to_boot:false` until integrated implementation and startup proof exist.

No new sync, wait, lock, kernel or runtime path was added by this recipe subtask. Enabling D gen, epochs, snapshots and posting requests real work in the adapters; no runtime zero-cost claim follows from this dry render. The engine's existing allocation/lookahead/PP release settings are retained. Native-poster boot proof must reject fallback rather than adding scheduler waiting. GPU tests T1–T7 and A/B-1 remain future integration work.

## Code and claims

Branch/commit: no commit made by this recipe subtask; all edits are task-owned `recipes/` and this file for the parent u8 branch/artifact set. No Atrium/SGLang source edit. No claim requested or held; no cluster contacted. Parent u8 owns mandatory idea-board accounting and final result integration.
