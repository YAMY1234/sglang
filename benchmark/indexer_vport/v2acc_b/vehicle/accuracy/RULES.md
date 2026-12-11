# V2 GB300 same-boot registry accuracy screen, protocol v1

This protocol is fixed before V2 generation. The result file records its registration UTC and SHA256. It is a new V2 screen, not a retrospective reclassification of form A. No threshold may be changed after V2 generation begins.

## Inputs and traffic

Source registry seed 20261201. Source `prompts.json` SHA256 `0f8390b512b66ccf7d16aa2ed0e52e9f3bfa1e65b3b132692e1f416d1f671812`; source `prompts.meta.json` SHA256 `3f9cb1172f7eb84bea79d224f1fc823014d6b319db0904efc0ea43e20c828e34`. Filter the source metadata list, retaining exactly classes `T1,T2,T3,L` with `32768 <= tokens <= 131072`, in original order. Preserve original token IDs, answer, segment order and metadata. Pin derived file hashes before the first V2 generation request.

There are 117 unique prompts: T1=20, T2=29, T3=32, L=36. Each arm sends 250 counted requests plus one uncounted tiny logprob probe, with temperature 0, max_tokens 64, logprobs 1. The original client SHA256 is `9527459343d0c5657fec69db3a733987f369d71fe465de9610d318545473005f`.

| Pass | Requests | Concurrency |
| --- | ---: | ---: |
| T1 | 20 | 1 |
| L | 36 | 1 |
| T2 | 29 | 1 |
| L.r1 | 36 | 1 |
| T3 | 32 | 1 |
| L.c | 36 | 32 |
| TT.r1 (T2 then T3) | 61 | 1 |

Order is OFF1 / V2 / OFF2 in one model boot. At each arm boundary all previous client requests have completed, and the server must acknowledge `/flush_cache?timeout=60` successfully before writing the new arm to the shared runtime control file. No other traffic shares this dedicated endpoint. No flush occurs inside an arm; the internal re-hit passes are preserved. PAD=0, no optional extras, no GSM8K or BEAM. This aggregate PP8 vehicle has no Atrium host pool; it does not test pool transfer, PD/DCP, speculative decoding, the full 12-04 pack, or Rubin equality.

## Statistics and groups

Group first executions T2+T3 has n=61; re-hits c1 L.r1+TT.r1 n=97; re-hits c32 L.c n=36; cold T1+L n=56. Match on `(pass,id)`. Preserve every registered row. Missing, duplicate or failed rows are NO READ, never silently dropped.

Reuse `pair()` and `bracket()` from `acc_compare_pd_idx4a3.py` SHA256 `a9414e2c1fa78af55194df36649bc4a8e837adee17f0f028f8db26a69b695c22` for scalar definitions. d1 is the absolute token-1 top-1 logprob difference. d2 is the token-2 top-1 logprob difference, eligible only when token 1 agrees. mad is the mean absolute chosen-logprob difference over the common output prefix, with the source's one-token minimum. The floor is this boot's OFF1 versus OFF2 only. For each request and scalar, the V2 statistic is the smaller available difference to OFF1 or OFF2. Identity means equality to either OFF arm. Tokens-2..64 identity is conditional on a matching first token, as in the source. Always print both literal V2/OFF pairings and all eligible denominators beside the line of record.

Percentile q is sorted values at zero-based `min(n-1,int(q*n))`, with q=.5/.99. Print n and the p99 kth-largest rank. Use unrounded numeric values for every decision.

Every group must meet all these accuracy lines:

1. Whole-output and tokens-2..64 identical fractions >= their OFF/OFF fractions minus 0.05. Fractions are compared without display rounding.
2. For **each of d1, d2 and mad**, p50 <= 1.5 * floor p50 + 0.002 and p99 <= 2 * floor p99 + 0.01.
3. For **d1 and d2 separately**, at most `ceil(n_group/100)` requests have the bracket difference strictly above that group's OFF/OFF maximum. Thus the allowance is exactly 1 for each statistic in each of the four groups. Counts are never pooled across groups; mad is deliberately excluded from this count, matching the explicit scope of P:5751. List all above-maximum requests. None may be correct in both OFF arms and wrong in V2.
4. Per group, LOST - GAINED <= max(1,D), where LOST is both OFF arms correct/V2 wrong, GAINED is both OFF arms wrong/V2 correct, and D is the OFF/OFF answer-flip count.
5. Preserve the source's relative cache-hit check: count rows with `V2.cached_tokens < min(OFF1.cached_tokens,OFF2.cached_tokens)-64`; this count must be <= the number of OFF/OFF rows with absolute cached-token difference >64 plus `ceil(n_group/100)`. Report cached-token totals and per-pass full re-hit coverage. Missing cached-token counts are NO READ. Low re-hit coverage common to all arms is reported as the aggregate vehicle's coverage limitation; it is not reinterpreted as Atrium pool coverage and does not erase or drop requests.

## c12.t3 and c34.t3

Both must appear in T3 and TT.r1, in all three arms. c12.t3 is 62,181 tokens, prefix 60,844, new 1,337, answer `582078`; c34.t3 is 79,428, prefix 78,296, new 1,132, answer `537051`. For each `(pass,id)` report three-arm first two tokens, chosen and top-1 logprobs, first differing token index, answer correctness, prompt/cached/completion lengths, plus all three pairings' d1/d2/mad and first-token eligibility. Read the first two generated-token confidences separately from correctness of the six-digit answer and from text continuing after that answer.

Historical form-A TT.r1 d2 differences to OFF1/OFF2 were c12 0.0359576856/0.0356604250 and c34 0.0344411146/0.0340945647, with all three arms answering correctly (`accuracy/pack/state/r1-rhea-15798d2f/results/result.json`). These are context only, not floors or bars. State recurrence or nonrecurrence of a new above-both-OFF outlier and whether the new case violates the current group's registered p99/count. A repeated confidence difference can fail even with a correct answer. Case inspection does not override numerical gates. The old form-A causal mechanism and GB300/Rubin V2 equality remain open unless separately proven.

## Validity, engagement and verdict

NO READ if any arm is incomplete, its client rc is nonzero, any registered request/probe fails, logprobs are missing/nonfinite, generated token/logprob lengths disagree, output has fewer than two tokens, prompt-token length differs between arms, cached-token counts are missing, an arm's first cold requests show cross-arm cache contamination, a flush is missing/rejected, a control mode is wrong, a restart changes the boot, or an unexpected fallback/unsupported path prevents the intended experiment. A cold T1/L request with >128 cached tokens is contamination for this pack (the allowance covers a shared trivial header); report the exact record.

All 8 PP stages must show the intended arm and mode. Each stage must show cumulative V2 calls >0 in the first 60 seconds after the first V2 request starts; OFF1 and OFF2 must show exactly 0 V2 calls on every reported counter snapshot. Final arm totals and counter evidence are retained. V2 may also show served calls for its unchanged decode path. Every stage's pid must remain fixed across arms. Runtime REJECTED events in the arm intervals are NO READ. Any missing engagement evidence is NO READ, not an accuracy FAIL.

The separate step-1 GPU equality proof must pass before an overall V2-accuracy PASS is issued. Its requirement is top-2048 set equality to the specified FP32 V2-quantization reference, with all boundary ties named. A missing or failed proof makes the overall result NO READ/BLOCKED. The token reader reports its own validity and accuracy verdict separately so it cannot invent the GPU proof.

PASS: all validity and engagement checks hold, every accuracy line passes, both named cases are read, and step-1 equality passed. FAIL: validity/engagement and step-1 proof hold, but at least one accuracy line fails. NO READ/BLOCKED: insufficient or invalid evidence for either verdict. No second attempt or changed threshold is chosen based on observed V2 answers. A pre-generation operational correction may be recorded with a new timestamp; any post-generation correction requires a separately registered experiment and does not replace this result.
