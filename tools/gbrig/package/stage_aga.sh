#!/usr/bin/env bash
# Run on AGA through gpool-exec; writes only HA/r1210/gbrig.
set -euo pipefail
HA=/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/yangminl/aria-op
WS=$HA/r1210/gbrig
R=$WS/runs/gbrig-aga
OLD=$HA/runs/kimi31pro-aga-atrium-iter
H=53a19d44b7f0
IMG=lmsysorg+sglang+dev-kimi-k31-pro-cu134-a42079a8d129.sqsh
PK=sgl-deep-gemm-0.2.8-eae77ab8b7e1
DRAFT=$HA/models-src/kimi-k3.1-dflash2-preview-v2-hf-cc84366
MODEL=$HA/models-src/kimi-k3.1-pro-hf-d9e99b0
EXT=$HA/k31-gb300-devrig/from-rhea/runs/kimi31pro-rhea-1111/ext-wahead2-cm-18f0ac81a2/mem_cache.cpython-312-aarch64-linux-gnu.so
# Small receipts verify identity. Large checkpoint bytes are the historical served copy.
[[ $(sha256sum "$MODEL/config.json" | cut -d' ' -f1) == d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202 ]]
[[ $(sha256sum "$DRAFT/config.json" | cut -d' ' -f1) == 0d3f3231296e8cc009c6226da77b8435dff3a3e7357e9f5624bdb31a394c93ba ]]
[[ $(stat -c %s "$DRAFT/model.safetensors") == 5512621240 ]]
[[ $(sha256sum "$EXT" | cut -d' ' -f1) == abb128734a4b5af909e80dceedcc637d36c1386287fb569c001cc23b307de05e ]]
grep -qx 'digest=sha256:a42079a8d1299b94824eab821de5f261c016797434cf69dc1fb3b15bdfddfc0e' "$HA/image-cache/$IMG.aria-image"
test -f "$OLD/$H/srtslurm.yaml"
test -d "$OLD/client/aarch64"
mkdir -p "$R/$H" "$WS/repos" "$WS/assets" "$WS/image-cache" "$WS/packages/$PK"
[ -e "$R/bench" ] || ln -s "$(readlink -f "$OLD/bench")" "$R/bench"
cp "$OLD/$H/srtslurm.yaml" "$R/$H/srtslurm.yaml"
[ -d "$WS/repos/sglang/.git" ] || git clone --shared --no-checkout "$HA/repos/sglang" "$WS/repos/sglang"
[ -e "$WS/image-cache/$IMG" ] || ln -s "$HA/image-cache/$IMG" "$WS/image-cache/$IMG"
cp "$HA/image-cache/$IMG.aria-image" "$WS/image-cache/$IMG.aria-image"
[ -e "$WS/packages/$PK/deep_gemm" ] || ln -s "$HA/packages/$PK/deep_gemm" "$WS/packages/$PK/deep_gemm"
for f in files.sha256 aria-package.json; do
  [ ! -e "$WS/packages/$PK/$f" ] || chmod u+w "$WS/packages/$PK/$f"
  cp "$HA/packages/$PK/$f" "$WS/packages/$PK/$f"
done
chmod u+w "$WS/packages/$PK/aria-package.json"
python3 - "$WS/packages/$PK/aria-package.json" "$WS/packages/$PK/deep_gemm" <<'PY'
import json,sys
p=sys.argv[1]; m=json.load(open(p)); m['path']=sys.argv[2]
with open(p,'w') as f: f.write(json.dumps(m,indent=2)+'\n')
PY
for f in "$HA/packages/$PK/"*.whl; do [ -e "$WS/packages/$PK/${f##*/}" ] || ln -s "$f" "$WS/packages/$PK/${f##*/}"; done
cp "$EXT" "$EXT.manifest.json" "$WS/assets/"
# Historical run has a populated production client. The 1201 run's own client is empty.
if [ ! -d "$R/client" ]; then
  cp -R --preserve=mode,timestamps --reflink=auto "$(readlink -f "$OLD/client")" "$R/client"
fi
printf 'GBRIG_AGA_STAGE_DONE %s\n' "$(date -u +%FT%TZ)"
