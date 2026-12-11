# Accuracy vehicle source archive

This directory archives the task-owned code used by the v2acc-b accuracy read.
The archive copies existing files byte-for-byte; it changes neither the live
vehicle nor any registered decision rule. `accuracy-archive-provenance.json`
records each original path, byte count and SHA256, and compares inherited files
with the previous v2acc task where available. Raw prompts, responses, tensors,
logs, model weights and compiled extensions are not included.

## Authority and immutable inputs

`frozen-protocol.md`, `vehicle/accuracy/RULES.md`, and the original registration
receipt preserve the 00:50:01.894675Z V2 protocol. `lead-ruling.md` separately
records the subsequent pre-data task instruction making native Rubin-versus-
GB300 equality the step-1 authority. The old formula wording in the frozen
documents is retained as written; it is superseded only by that specific ruling.
All generation groups, prompts, thresholds and no-retry rules remain unchanged.

The accuracy engine is port commit
`4e035abb31300d5d97efb7356e6c0d9c616a3c77`, already in this branch's history.
`vehicle/engine-identity.json` also records the deployed version and compiled
extension hashes. The latter must come from the recorded cluster environment;
the binary is not included here. The real Rubin step-1 source is separately
pinned to `be44afa628d0aa893010987b5103edef2c20ff0a`.

The original config remains byte-identical at SHA256
`f440380559db20ea55266db29a7c48de8ae2bc831fa6cf4456ae32b9442afb2d`.
Its original V1 labels and environment entries are deliberately preserved.
`node.py` applies the previously established V2 override: unset
`SGLANG_K31_IDX_V1_GB300`, set `SGLANG_K31_IDX_V2_GB300=1`, and use
`/v2acc/control.json`. Server arguments and all other config fields are unchanged.

The unchanged source client is also committed at
`benchmark/n9prep/accuracy/acc_tok_client.py`; the local archive copy preserves
the path and hash expected by the frozen driver. The source reader and task
reader are included because the driver/reader package was previously present
only in task directories.

## Files and deployment layout

- `vehicle/{launch.py,node.py,wait_and_drive.py,config.json}` controls the
  real-weight two-node PP8 boot and waits for health before running the arms.
- `vehicle/accuracy/` contains registry preparation, the frozen OFF1/V2/OFF2
  driver, official reader, descriptive c37 comparison and focused CPU fixtures.
- `vehicle/{start-client.sh,run-read.sh}` records the executed client and reader
  invocations. `read_progress.py`, `early_engagement.py`, `poll.sh`, and
  `pull_evidence.py` record the task's progress/evidence collection helpers.
- `validation.json` and `engine-identity.json` are provenance receipts, not new
  runtime settings. All step-1 scripts remain beside this archive.
- `vehicle/{c37_complete.py,render_fragment.py}` are the final CPU-only reporting
  helpers. They consume the finalized same-run evidence and retain the initial
  incomplete-log NO READ separately. The official reader, requests and thresholds
  remain byte-identical. Their original task-relative evidence paths are retained;
  use the recorded task directory layout when reproducing the report.
- `audit/{audit_accuracy.py,audit_receipt_integrity.py}` independently recomputes
  the registered metrics and verifies traffic, engagement, source hashes and
  downloaded receipt integrity. These CPU-only helpers consume retained evidence
  through explicit command-line paths; they do not import or modify the official
  accuracy reader and cannot initiate generation.

The executed cluster layout mounts the task root as `/v2acc` and the immutable
engine as `/v2acc-engine`. Stage `vehicle/` scripts under the task's `vehicle/`
directory, and stage `vehicle/accuracy/` separately under the task's top-level
`accuracy/` directory. The registry is prepared under `pack/` using the pinned
source pack already on the cluster. Source and derived prompt hashes are in the
protocol and provenance manifest; prompt data remains outside this repository.

The launch scripts record the original task root, holder and hosts. A future
execution must use its own authorized claim and record its corresponding
launcher fields. OFF1 may run while step 1 is pending. The unchanged health
waiter points the driver at `/v2acc/step1/PASS.json`; only the completed native
comparison creates that marker. No individual GPU export can authorize V2.

The driver completes OFF2, writes `complete-off`, and sends the protocol's one
uncounted final counter probe. `run-read.sh` then invokes the frozen reader on
the complete three-arm records and both server logs. It does not retry traffic
or adjust any threshold. Its PASS/FAIL/NO READ verdict is combined with the
separate native step-1 proof by the task's final report.

## Local checks

Archive validation checks byte identity against the recorded source files and
parses Python and shell syntax. The existing driver fixture uses fake HTTP and
fake clients, so it can be run without the model, network, GPU or prompt pack:

```
python3 -I -B vehicle/accuracy/selftest_drive.py
```

The reader fixtures require the original small prompt metadata JSON supplied
explicitly with `--meta`; their default task-relative metadata path is preserved.
They do not require prompt token arrays or a server.
