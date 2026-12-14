#!/bin/bash
set -eu -o pipefail
root=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/rbh2
run="$root/runs/c1024-attempt3"
py=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/bench/1570a54f18398e742342ae00eda3924774a42959+srt-0d4cba6c22d2/srtctl-env/bin/python
"$py" -I -B "$root/pack/ops/provenance.py" "$run" 2>"$run/executed-sources.err" | gzip -c > "$run/executed-sources.sha256.gz.tmp"
mv "$run/executed-sources.sha256.gz.tmp" "$run/executed-sources.sha256.gz"
