#!/bin/bash
set -euo pipefail
root=$1
cd "$root"
test ! -e iteration.json
# Refuse before any srun until the requested smallest P/D integration has passed.
python3 -I -B - <<'PY'
import json,pathlib
c=json.load(open('config.json'));a=c['atrium']
assert a['commit'] and c['functional_gate']['passed'], 'M1 functional prerequisite incomplete; claim kept'
assert pathlib.Path(a['tree_path']+'.commit').read_text().strip()==a['commit']
PY
setsid nohup python3 -I -B "$root/sequence.py" "$root" > "$root/sequence.out" 2> "$root/sequence.err" < /dev/null &
echo $! > "$root/sequence.pid"
