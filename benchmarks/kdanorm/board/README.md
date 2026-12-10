Idea-board drafts

These are committed, unposted post-schema drafts. All 12 include committed code attachments and passed the local offline board check. After committing, the parent attempted both `similar` and `post` for every draft; all 24 calls failed with connection refused. No post IDs were created. The public JSON prose uses relative latency changes, generic hardware/shape conditions and public symbols. Local source-log mappings live separately in evidence-map.json.

A positive gain_pct means lower latency. spread_pct is the sum of the baseline and candidate full three-trial ranges, divided by the baseline median. This conservative range is not a confidence interval. No serving throughput or TTFT gain is claimed.

Completed drafts:

- convlaunch.json: accepted, exact larger temporal tile; final served pair and 15 state/dispatch checks.
- coreregs.json: accepted, exact engine-only register rebalance; final served pair and six smoke phases.
- situ.json: accepted, exact CTA-size specialization; final served pair and three smoke cases.
- normexact.json: accepted, exact dead-statistic removal and token-grid norm.
- bankpendingadd.json: accepted, exact pending-add bank fusion, corrected capacity 2.
- normlut.json: rejected exact FP32 sigmoid lookup; cache/issue causes are unprofiled hypotheses.
- normapprox.json: rejected approximate arithmetic; reciprocal-only tested exact on one input, rsqrt changes bytes.
- convtoken2D.json: rejected slower token tiling; final timing and 15 smoke cases use the barrier-corrected source.
- convroll.json: rejected larger roll preloads.
- coredecomp.json: rejected existing decomposed route (configuration change).
- bankmx.json: rejected MX epilogue, corrected capacity 2.
- corenormfusion.json: rejected engine epilogue fusion with zero numerical error (strict byte identity unchecked); serialized epilogue bottleneck is a hypothesis.

All final paired timings and serving smokes are complete. The combined served-entry smoke passed 40 checks.

Code attachments from production commit `65dce7d2be`:

- normexact: full kdanorm_norm.py and its public wrapper glue.
- normapprox: full norm_fastmath.py experimental kernel.
- normlut: full norm_lut_candidates.py experimental kernel.
- convtoken2D: full conv_tile_impl.py; final timing now matches this barrier-corrected source.
- convroll: full conv_roll_impl.py.
- coredecomp: core_candidates.py route configuration and its pinned public baseline.
- bankpendingadd and bankmx: narrow multi-file framework diff of attn_res/fused_tma.cuh and public entry glue; source attribution is in both posts.
- corenormfusion: full core_norm_candidates.py with its complete epilogue implementation and source transformation.
- convlaunch: full causal_conv1d_triton.py.
- situ: full situ_and_mul.cuh and its public wrapper.
- coreregs: supported multi-file framework diff; the complete baseline core file alone exceeds the 256 KiB code-attachment limit.

All 12 drafts now include code attached from commit 65dce7d2be and pass offline validation. Nine use complete source files. The two bank drafts use the supported multi-file framework diff form because the existing full kernel contains a non-ASCII comment rejected by the board; the core register draft uses a diff because its full baseline exceeds 256 KiB. No production source was changed to work around those format limits. The parent owns the draft commit and normal similar/post steps; this subtask made no network calls.
