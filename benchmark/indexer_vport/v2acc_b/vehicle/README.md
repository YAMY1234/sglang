# v2acc-b GB300 vehicle

The real-weight PP8 two-node boot uses the original v2acc-read config byte-for-byte (SHA256 f440380559db20ea55266db29a7c48de8ae2bc831fa6cf4456ae32b9442afb2d). The node controller, health waiter, frozen driver, reader, client and prompt pack are unchanged. No server arguments changed. The same physical hosts and GPUs were retained under the explicitly authorized inherited claim a125678b.

Only the launch metadata changes: remote task root becomes HA/r1210/v2acc-b, srun comments name task v2acc-b, and the launcher accepts the inherited v2acc claim as authorized. Container mount names stay /v2acc and /v2acc-engine, preserving runtime control paths and all frozen behavior. OFF1 starts after HEALTHY. V2 starts only if the parent explicitly reports STEP1 PASS and the required marker is then written.

Source engine was copied on LHR from the frozen v2acc engine; critical runtime files and extension have exact identities recorded in engine-identity.json. The copy produced filesystem permission-preservation warnings; content copied successfully, with pinned prompt/config/driver hashes subsequently verified. No source code was modified. The original task directory remains untouched.

Started at 2026-12-11T01:05:30Z: server step 1132424.49 and client step 1132424.51. Server run receipts are HA/r1210/v2acc-b/runs/v2acc-read. Accuracy output target is HA/r1210/v2acc-b/accuracy-runs/final.

Only these task-owned steps or their recorded process groups may be stopped. No release or holder cancellation is used. Claim renewals, if needed, use gpool --cluster lhr renew a125678b --minutes 15. No keepalive traffic.
