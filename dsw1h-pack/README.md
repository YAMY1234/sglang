# dsw1h: dsw1 ported to Hecate (12-17 02:5x-03:0x PT, CPU only; nothing filed, staged or launched)

Rhea has an all-node MAINT reservation from 04:00 PT 12-17, so this is the Hecate copy of dsw1 below (dsw1/ itself is unchanged).
- **Renders:** `render/HA-ES[C]-hecate-{xdr,spx}-config.yaml` = h1861 `pack/hecate-atrium[-esc]/renders/batch-{xdr,spx}-HA-ES[C]/config.yaml`. The Rhea renders and arms are kept under `render/rhea/` and `dry/rhea-1216/`.
- **Arms:** `bin/mkarms.py . xdr|spx` writes `arms/batch-xdr/` and `arms/batch-spx/`. Both partitions pass the same asserts, with the 4-key cap-112 delta and the same A/B/C switches.
  - xdr vs spx: only `UCX_NET_DEVICES` differs (8 vs 16 mlx5 rails). `decode.args` and `mounts.txt` are byte-equal.
  - vs Rhea: `UCX_NET_DEVICES` (roce_vf0_r* to mlx5_*), and two mounts (`/aria-client` and `/aria-agentx` come from `runs/kimi31pro-hecate-atrium-port32`).
- **Partition:** read at launch. `launch.sh`'s stage call also prints `scontrol show job -o <holder>`'s Partition, and `drive.sh` takes it as argument 7 and uses `arms/<partition>/`. Any other partition is refused, with the pack staged and nothing started.
- **Host setup as HA-ES on Hecate:** the prep step locks the HBM clock with `sudo -n nvidia-smi -lmc 4752,4752` and logs a `LMC <host> ok|fail` line. The end step resets it with `-rmc`, which also runs on the prep-fail exit. On Rhea, HA-ES only checked the clock.
- **Cluster touches:** gpool-ssh hecate only (broker), with 3 one-shot calls per launch (show, stage + partition, hop start). `fetch.sh` makes 1 call. `waitlaunch.py` polls every 90 s while waiting and every 300 s while the drive runs.
  - The hop passes the login's `SLURM_CONF` (unset on login-hecate04 at 02:56 PT) and `PATH` to node 0.
  - Runs and packs live under `/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/dsw1h/`.
- **Launch on a granted claim (task dsw1, 4N):** `cd <this dir> && setsid nohup python3 -I -B bin/waitlaunch.py --claim <CID> 'A B C' > results/waiter-stdout.log 2>&1 < /dev/null &`
  - It launches at once, polls DRIVE_DONE every 300 s, and marks the claim FREE (exempt note) at the end.
  - `waitlaunch.py RID` waits for a request first.
  - `bash bin/fetch.sh <RID>` pulls the readout.
- Receipts: `dry/hecate-1217/` (mount check, dry runs). The text below is dsw1's (Rhea) README; its design holds unchanged.

# dsw1: do the lossless decode switches already in our root (ht3p1d-d) cut K3.1's decode step? Decode-only pack, one 4-node Rhea claim

Built 12-16 16:3x-16:5x PT by a subagent, CPU only. Nothing was filed, launched or staged on Rhea.
**Rig.** dgrace2's decode-only pattern (`dgrace2/bin-oomr/node-oomr.sh`; 12-09 it held R116 on Rhea), rebuilt for HA-ES. The HA-ES decode role (TP16, attention DP4, DCP4, EP16, megamoe, DFlash2 K6, image a42079a8, 27 mounts, weights d9e99b0 at /model) is taken from `h1861/pack/rhea-atrium/renders/batch-HA-ES/config.yaml`, which is copied in `render/` (sha in `render/SOURCES.sha256`). The server is `sglang.launch_server --disaggregation-mode decode` behind HA-ES's `ARIA_WORKER_LAUNCHER`. Requests carry bootstrap host 2.2.2.2, so the KV transfer is faked and there is no prefill.
**Arms** (`bin/mkarms.py` writes `arms/`; the full diff is in `arms/ENV-DIFF.txt`):
- On every arm, vs HA-ES: HA-ESC's cap-112 delta, which is exactly 4 keys (`max-running-requests` 448, graphs to 112, `SGLANG_K31_DCP_VALUE_TC_CAP` 672 instead of 640), so that 112 per DP is reachable. Plus `--disaggregation-mode decode` (srtctl adds it to the decode role) and `--random-seed 42` (makes the check deterministic). Arm A's env equals HA-ES except TC_CAP (diffed by script: 342 keys).
- **A** = base. **B** = A + `SGLANG_K31_MOE_FRONT_MPREF=1`, `SGLANG_K31_FRONT_GRAPH_HI=1`, `SGLANG_K31_FRONT_GRAPH_MAXROWS=128` (HA-ES has 48), `SGLANG_K31_DSAMETA_HOIST=1`, `SGLANG_DV2_DROPWIDE_TV=4`, `SGLANG_DV2_DWIN16_ZERO_EMPTY=1`.
- **C** = B + `SGLANG_K31_WEXP_NSPLIT=1` + `SGLANG_K31_WEXP_S4NS=1`. Label: **not bitwise**, because its sum order is unverified. NSPLIT moves the MoE weights into a die-major layout (k3_genphase.py:166-218); I did not read the combine order.
- Order on the claim: A, B, C. An arm starts only if at least 30 min remain before cutoff (claim end - 5 min). C is the arm most likely to be dropped.
**Per arm:** boot, then a check, then load.
- Check: greedy outputs, 64 new tokens. C1 = 8 prompts sent one at a time. C2 = 256 prompts sent at once, which gives fronts of up to 96 rows per rank. Each pass runs twice in the same boot, which gives the A/A floor. Load: 96, 104 and 112 running per DP, each visited 3 times in the balanced order 96,104,112,112,104,96,104,96,112. Each visit is a closed loop with 4×(R+1) requests in flight: 30 s settle, then a 45 s window.
- Request shape: contexts are a quantile subsample of the served mix (dgrace2 `lens-R116`, mean 176.8k; scaled down only if the KV pool would pass 85 %). Outputs are 3,000-9,000 tokens.
- Metric (`bin/reduce.py`): step = 1000 × running × AL / gen tok/s, from every DP's decode-batch line. Lines count when running is within R±2 inside the window. Reported per arm and point: mean and p50, the 3-visit spread, AL, a fit of step against running, retractions, OOM count, and proof lines (`K31_DSAMETA ENGAGED`, `K31_MOE_FRONT_MPREF ENGAGED`, `wexp S4NS active`).
## Switches: code read in ht3p1d-d on Rhea (read-only greps, 12-16)
- **"RIG ONLY" is a comment label, not a code gate.** It appears only in module docstrings ("RIG ONLY until a rig A/B keeps it / until its unit and K-BOOT smoke pass"). The only code `_RIG` is QBREP's `rig` value (k31ht_qbrep_mxfp8.py:42), which is unrelated. Each switch reads its env word at import or preparation, so in the served decode path it is live when set.
- Gates on our HA-ES env, each checked:
  - MPREF acts with SPLITK + 2CTA: both are on.
  - FRONT_GRAPH_HI needs FRONT_GRAPH: on.
  - DSAMETA needs `K31_IDXK4_VARLEN=1` and DCP>1: both on.
  - DROPWIDE_TV needs DFLASH with a non-DSA draft attention: ours is `cutedsl_mla`.
  - NSPLIT needs a die-local map, and with S4A4 on it needs S4NS, otherwise it raises (k3_genphase.py:311).
- **Row bands, the main caveat.** Front rows per rank = 6 verify tokens × R / attention TP4 = 1.5 R (k3_vllm_boundary.py:141 sizes by rows × tp). At R 96/104/112 that is 144/156/168 rows. This is above MPREF's 49-96 band (moe_front.py:432) and above MAXROWS 128 (k31_front_graph.py:263). **So at the asked points MPREF and FRONT_GRAPH_HI/MAXROWS should not touch the verify step. Expect about 0 from them there.** They act at R ≤ 64 and R ≤ 85, which matters only in bursts. Grace's steady load (mean 88 per DP) sits where they act.
- **MAXROWS 48→128 is not strictly bitwise.** At rows 49-96 the front graph's router uses split-4 FP32 order: "routing weights differ in the last bits" (environ.py:2858-2862). HI is bitwise only in its own 97-160 band. MPREF ("same tactic and split") and DSAMETA (same kernels on a side stream; `SGLANG_K31_DSAMETA_CHECK=N` compares bit for bit) are bitwise as claimed.
- DWIN16_ZERO_EMPTY zeroes padded graph rows with one masked fill per layer. That is hygiene, and its cost is ≥ 0.
- Under the simulated acceptance HA-ES uses (`match-expected`, torch RNG), outputs are reproducible only with a fixed seed and the same call order. Hence `--random-seed 42` and the A/A passes.
**Rig caveats.** With fake transfer the prompt KV and DSA index keys are never written. Top-k then runs its tie case, and MoE routing overlaps more than when served (memories `decode-rig-fake-prefill-dsa-topk-inflated`, `fake-transfer-static-rig-understates-real-decode`). Absolute steps are therefore not the served ones: read the B−A and C−A deltas, and compare A's fit with HA-ES's served intercept 16.75 ms as a label only. The check compares the decode math on identical inputs, not output quality. Atrium is absent from D (it is absent in HA-ES too). There are no D-node arenas, and the launch is launch_server rather than dynamo.sglang.
## Dry run (desk, 12-16 16:4x PT; receipts in `dry/`)
- `mkarms.py`: MKARMS_PASS, 166 args, 27 mounts. The cap delta is asserted to be exactly 4 keys. The env diff is as listed above.
- `node.sh` (DSW1_DRY, node 0, arm B): the launch line's args equal `arms/decode.args` after a shlex round-trip. The sourced env equals `arms/B.env` (347 keys).
- `drive.sh` (DSW1_DRY, fake job and 4 nodes): 7 srun lines, all with `--jobid --overlap` and `lead=kimi31pro-atrium-maxtput;task=dsw1;expect=...`. It refuses 3 hosts, and it skips an arm when fewer than 30 min remain.
- `client.py --dry`: 9 visits. The KV scale is 1.0 at 96 and 104 and 0.978 at 112 (with the default 24 M tokens per DP); the real pool size is read from `/get_server_info`.
- `reduce.py` on synthetic logs with a planted −0.8 ms recovers −0.78/−0.82/−0.82 ms, and the planted C2 mismatch reads 63/64.
- `launch.sh` (DSW1_DRY): it accepts a live 16-GPU dsw1 claim and refuses any other. All `bash -n` and Python parse checks pass.
- Not checked on the desk: a real boot. The ht3p1d-d decode has not been booted under launch_server with fake transfer; dgrace2 did this only on Grace's 12-06 tree. A boot failure is fixed in place on the claim.
## Commands (the lead files; this pack filed nothing)
```
~/Documents/Projects/gpu-pool/bin/gpool --cluster rhea alloc --lead kimi31pro-atrium-maxtput --nodes 4 --minutes 107 \
  --task "dsw1;expect=lossless decode switches (MPREF/FRONT_GRAPH_HI/DSAMETA/DROPWIDE/ZERO_EMPTY; NSPLIT separate) cut step >=0.5 ms at 96-112/DP" \
  --idle-exempt-min 107 --idle-exempt-reason model_loading --idle-exempt-note "dsw1 decode-only rig: up to 3 boots of the 16-GPU decode on one claim" --wait 1440
bash ~/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/dsw1/bin/launch.sh <CLAIM> "A B C"   # stages pack, starts drive.sh on node 0
bash ~/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/dsw1/bin/fetch.sh <RID>             # desk: pulls small files, writes results/<RID>/summary.md
```
- The Slurm account comes from gpool's holder: inferencex only, never trtllm. `launch.sh` refuses a claim that is not live, not task dsw1, not 16 GPUs, or that has fewer than 40 min left. Monitoring is from the desk only: read `runs/<RID>/drive.log` with one-shot `gpool-ssh rhea cat`. Runs and packs live under `/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/dsw1/`.
**Expected runtime.** Per arm: boot about 15-25 min (cold JIT on the first arm; node-local cache after that), check about 2 min, load 9 × 75 s plus ramps, about 13 min, and stop about 2 min. That is about 32-42 min per arm. A and B fit in 107 min; C runs only if at least 30 min are left.
**What would justify the next scored hour.** All of the following must hold:
- B − A ≤ −0.5 ms (about −2 %) at both 104 and 112, larger than twice either arm's 3-visit spread; AL within 0.02 of A; 0 OOM and 0 retractions; proof lines present for DSAMETA and MPREF; the C1 and C2 check equal to A wherever A's own A/A pass is equal.

If B passes, put B's keys into the next scored hour and run accuracy in parallel. MAXROWS 128 changes routing bits, so give it the same not-bitwise label as NSPLIT. If only C beats A, an accuracy read must come first. If B ≈ A at 96-112 (the row-band reading predicts this), the remaining gap to Grace is her p4kczzlpq kernels (DIFF.md lever 3), not these switches.
