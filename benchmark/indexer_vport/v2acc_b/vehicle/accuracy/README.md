Task-owned CPU harness for the registered V2 accuracy screen. `RULES.md` is the decision protocol. `source/` contains unchanged, hash-pinned copies of the 12-04 client/reader; no original lane file is modified. Only `pair()` and `bracket()` are imported from the original reader; the new count gate is per group.

Run all preparation and generation commands on the cluster, using the already authorized claim/container. The 55 MB source pack stays on the cluster. Example paths assume the directory is mounted at `/v2acc/accuracy`:

```bash
python3 -I -B /v2acc/accuracy/prepare.py \
  --source /lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/k31-accuracy/pack \
  --out /v2acc/pack
```

On the LHR host the source is `/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op/k31-accuracy/pack`; use the path visible inside the container. The filtered `manifest.json` gives the derived hashes to record before the first V2 generation. No prompt contents change.

Start one dedicated PP8 aggregate K3.1 boot with `SGLANG_K31_R1210_CTL_FILE=/v2acc/control.json` pointing at a single shared control file visible to all ranks. H8 is off in every arm. With the server ready and no other clients:

```bash
python3 -I -B /v2acc/accuracy/drive.py \
  --endpoint http://127.0.0.1:30000 \
  --control /v2acc/control.json \
  --pack /v2acc/pack --out /v2acc/generation \
  --v2-ready-file /v2acc/step1-equality-ready.json --gate-timeout 1800
```

The driver refuses an existing output directory. It synchronously completes each arm, successfully flushes the cache, and atomically sets the next runtime control; it never changes the model boot or releases a claim. After OFF1 completes, before the V2 flush or control change, it requires the step-1 JSON marker to contain `{"event":"done","verdict":"PASS"}`. The proof may add evidence fields. The driver logs gate waits every 15 seconds, fails immediately on a completed non-PASS marker, and stops without enabling V2 if the finite gate timeout expires. It records the accepted marker and its SHA256. The proof reuses the same 24 saved real OFF1 captures from v1acc on one GPU of this task’s two-node claim; no new raw capture is enabled.

The original client is invoked with `three 3600 0 1` (budget, PAD=0, L concurrency=1); the budget argument does not impose a wall timeout on the seven required passes. The root task owns its four-hour deadline. The client writes an unused `RUN_EVAL` marker; this harness does not launch GSM8K.

After OFF2 completes, the driver switches to `complete-off` (served indexer, H8 off) and sends one separate, uncounted tiny diagnostic with max_tokens=1. This triggers OFF2 `END_ARM` on all ranks so final totals do not depend on the ten-second STAT interval. Its response is kept as `final-probe.json`, and the driver logs `final_dump`. The three counted arms and request sets remain unchanged.

Read with every rank's server log supplied (repeat `--server-log` for each file):

```bash
python3 -I -B /v2acc/accuracy/compare.py \
  --run /v2acc/generation --meta /v2acc/pack/prompts.meta.json \
  --server-log /v2acc/server-node0.log --server-log /v2acc/server-node1.log \
  --out /v2acc/read
```

Exit statuses: 0 PASS, 1 FAIL, 2 NO READ. These are the **token/engagement** verdict only; root combines them with the separate step-1 GPU equality evidence. `result.json` includes per-arm/pass counts, unrounded group metrics, named outliers, literal pairings, first-minute stage engagement, and the c12/c34 three-arm case read. `result.txt` is the short rendering.

This copy preserves the frozen client and source reader byte-for-byte. The task reader and driver change only V1/v1/vport1 labels to V2/v2/vport2; protocol version remains v1 and the HTTP API remains /v1/completions. No score threshold, prompt filter, request count, group, operation ordering or validity gate changed. The root registration is task-root `frozen-protocol.md`; `RULES.md` is byte-identical to it.

After a valid read, create the requested separate descriptive c37 comparison on the desktop, using downloaded small raw-response evidence (no prompt pack download):

```bash
/home/yangminl/.local/bin/python3.12 -I -B accuracy/read_c37.py \
  --v1-run ../v1acc/final-evidence/accuracy-runs/final \
  --v2-run final-evidence/accuracy-runs/final \
  --out final-evidence/c37-comparison.json
```

This reports T2/c37.t2 and its TT.r1 re-hit for both experiments, their first two tokens/chosen/top1 logprobs, all pair distances, and each experiment’s own d1 floor/bar. It does not feed V1 historical values into V2 scoring or change the verdict.
