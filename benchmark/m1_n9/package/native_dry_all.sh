#!/bin/bash
set -euo pipefail
root=$1
cd "$root"
while IFS= read -r boot; do
 N9_NATIVE_DRY_ONLY=1 bash "$boot/remote_launch.sh" "$boot"
done < <(python3 -I -B -c 'import json; [print(b["remote"]) for b in json.load(open("boots.json"))]')
echo M1_NATIVE_DRY_ALL_PASS
