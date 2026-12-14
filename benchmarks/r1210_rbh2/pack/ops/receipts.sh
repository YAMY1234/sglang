#!/bin/bash
# Fetch compact native receipts with their site-relative paths intact.
set -eu -o pipefail
mode=${1:?choose w1, w2 or sources}
root=$(cd "$(dirname "$0")/../.." && pwd)
site=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2
run="$site/runs/c1024-attempt3"
dest="$root/evidence/receipts/$mode"
mkdir -p "$dest"
case "$mode" in
    w1)
        selections='analysis/{guards,status}.json w1-teardown-boundary.json w1-file-ends.json w2-duration-choice.json windows/W2/w1-boundary.json output/1603544.39/logs/{agentx_c960,D-WARMUP}.json output/1603544.39/logs/count-guards/{s21r-guards,lineage,starttime-diff,pre-t0-comparison,final-comparison,worker-config,client-start,window}.json'
        ;;
    w2)
        selections='windows/W2/{client-argv,w1-boundary,status}.json w2-file-ends.json windows/W2/logs/{D-WARMUP.json,agentx_c960.json,client.step} windows/W2/analysis/{status.json,w2-comparison.json,w2-client-report.md,c1100.json,c1100-turns.json.gz,w2-session-counts.tsv,w2-last900-session-counts.tsv,engine-table.out} {cleanup,iteration,status}.json w1-teardown-boundary.json w2-duration-choice.json'
        ;;
    sources) selections='executed-sources.sha256.gz executed-sources.err' ;;
    *) exit 2 ;;
esac
"$HOME/Documents/Projects/gpu-pool/bin/gpool-ssh" hecate "cd '$run' && set --; for f in $selections; do if test -f \"\$f\"; then set -- \"\$@\" \"\$f\"; fi; done; test \"\$#\" -gt 0 && tar czf - \"\$@\"" </dev/null 2>"$dest/broker.err" | tar xzf - -C "$dest"
