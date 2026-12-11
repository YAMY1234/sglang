#!/usr/bin/env bash
set -euo pipefail
HA=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op
WS=$HA/r1210/gbrig
R=$WS/runs/gbrig-lhr
OLD=$HA/runs/kimi31pro-lhr-atrium-iter13
H=53a19d44b7f0
mkdir -p "$R/$H" "$WS/repos" "$WS/assets" "$WS/image-cache" "$WS/packages/sgl-deep-gemm-0.2.8-eae77ab8b7e1"
[ -e "$R/bench" ] || ln -s "$(readlink -f "$OLD/bench")" "$R/bench"
cp "$OLD/$H/srtslurm.yaml" "$R/$H/srtslurm.yaml"
[ -d "$WS/repos/sglang/.git" ] || git clone --shared --no-checkout "$HA/repos/sglang" "$WS/repos/sglang"
IMG=lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh
[ -e "$WS/image-cache/$IMG" ] || ln -s "$HA/image-cache/$IMG" "$WS/image-cache/$IMG"
cp "$HA/image-cache/$IMG.aria-image" "$WS/image-cache/$IMG.aria-image"
PK=sgl-deep-gemm-0.2.8-eae77ab8b7e1
[ -e "$WS/packages/$PK/deep_gemm" ] || ln -s "$HA/packages/$PK/deep_gemm" "$WS/packages/$PK/deep_gemm"
chmod u+w "$WS/packages/$PK/"{files.sha256,aria-package.json} 2>/dev/null || true
cp "$HA/packages/$PK/"{files.sha256,aria-package.json} "$WS/packages/$PK/"
chmod u+w "$WS/packages/$PK/aria-package.json"
python3 - "$WS/packages/$PK/aria-package.json" "$WS/packages/$PK/deep_gemm" <<'PY2'
import json,sys
p=sys.argv[1]; m=json.load(open(p)); m['path']=sys.argv[2]; open(p,'w').write(json.dumps(m,indent=2)+'\n')
PY2
for f in "$HA/packages/$PK/"*.whl; do [ -e "$WS/packages/$PK/${f##*/}" ] || ln -s "$f" "$WS/packages/$PK/${f##*/}"; done
EXT=$HA/k31-gb300-devrig/from-rhea/runs/kimi31pro-rhea-1111/ext-wahead2-cm-18f0ac81a2/mem_cache.cpython-312-aarch64-linux-gnu.so
cp "$EXT" "$EXT.manifest.json" "$WS/assets/"
# Isolated writable client cache; source remains untouched.
if [ ! -d "$R/client" ]; then cp -R --no-preserve=all --reflink=auto "$(readlink -f "$OLD/client")" "$R/client"; fi
printf 'GBRIG_STAGE_DONE %s\n' "$(date -u +%FT%TZ)"
