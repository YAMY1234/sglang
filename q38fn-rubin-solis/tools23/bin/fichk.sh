#!/bin/bash
# TOOLS23 fichk: does a fiseed-seeded MTPENG2 FlashInfer module load warm and behave exactly like a cold build?
# One GPU (gpumicro, MAX_JOBS 8), M15 image cde5138 + overlay q38_mtp_moe.py of sglang ea00f4a3 (src=build|seed|cache).
#   A seeded:   fresh node-local slot, `fiseed.py guard` installs seed 0171736ad94c5578, d2a_rt.py --fi-so runtime
#   B unseeded: fresh empty slot, no guard (cold JIT build, as on a fresh node before TOOLS23), same bench
# Pass: A logs src=seed key=0171736ad94c5578 in < 5 s; B logs src=build; both d2a verdict + verdict_ii PASS (form (ii) rows
# 1/2/4/8 bitwise vs stock, graph == eager) and so_cmp code_equal vs the registered .so; A's .so sha256 = the seed's.
# usage (Hecate login node, BACKFILL): bash fichk.sh JOB NODE GPU TAG     (runs itself on NODE over the hop)
J=$1; N=$2; GP=$3; TAG=$4
[ -z "$TAG" ] && { echo "usage: fichk.sh JOB NODE GPU TAG"; exit 2; }
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
IMG=${IMG:-$L/q38fn-solis/img/sglang-f13-rubin-cde5138.sqsh}
OV=$Y/tools23/ovl/fiseed1
REF=$Y/mtpeng2/fiso/fused_moe_trtllm_sm107_me2-bb52ac7c.so
SEEDSO=14dd4f657fe301cf014cc5524348dd92ae508617a408bf06bbb0135c61161104
R=$Y/tools23/runs/fichk-$TAG-$N
if [ "$(hostname -s)" != "$N" ]; then
  mkdir -p $R
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no $N "bash $0 $J $N $GP $TAG" > $R/node.log 2>&1 < /dev/null
  rc=$?
  grep -h '^FICHK' $R/node.log
  echo "ended tools23 fichk $TAG: job $J node $N gpu $GP rc $rc run $R"
  exit $rc
fi
S=/raid/scratch/yangminl-t23fichk/$TAG-$(date +%s)
mkdir -p $S/A $S/B $R
for f in $IMG $REF $OV/q38_mtp_moe.py; do [ -s $f ] || { echo "FICHK FAIL missing $f"; exit 3; }; done
echo "FICHK start $(date -u +%FT%TZ) node $N gpu $GP img $(basename $IMG) slots $S"
python3 -I $Y/bin/fiseed.py guard --slot $S/A --sqsh $IMG 2>&1 | tee $R/guardA.log
run() {  # $1 = arm, slot $S/$1 mounted at /q38jit
  srun --jobid=$J --overlap -N1 -n1 -w $N --cpu-bind=none --job-name=t23-fichk-$TAG-$1 \
    "--comment=lead=q38fn-rubin-solis;task=TOOLS23-fichk" \
    --export=ALL,CUDA_VISIBLE_DEVICES=$GP,PYTHONDONTWRITEBYTECODE=1,MAX_JOBS=8,FLASHINFER_WORKSPACE_BASE=/q38jit/fi,TORCH_EXTENSIONS_DIR=/tmp/t23-ext-$GP,SGLANG_JIT_CACHE_DIR=/tmp/t23-jit-$GP,CUTE_DSL_CACHE_DIR=/tmp/t23-cute-$GP,TRITON_CACHE_DIR=/tmp/t23-triton-$GP \
    --container-image=$IMG --no-container-mount-home --container-workdir=/tmp \
    --container-mounts=$L:$L,$S/$1:/q38jit,$OV/q38_mtp_moe.py:/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/q38_mtp_moe.py:ro \
    timeout -k 10 1200 python3 $Y/topx/bench/d2a_rt.py --out $R/$1.json --skip-exh 1 --rows 1,2,4,8 \
    --default-rows 1,2,4,8 --fi-so runtime --ref-so $REF > $R/$1.log 2>&1 < /dev/null
  echo "FICHK arm $1 rc=$? $(date -u +%FT%TZ)"
}
run A
run B
# key determinism on a fresh node: the key of B's cold build (inputs only, not .so bytes) must equal the seed's; also
# proves unsquashfs works on the host side of a compute node (publish after a new image's first build needs it)
python3 -I $Y/bin/fiseed.py key --slot $S/B --sqsh $IMG --tmp $S 2>&1 | tee $R/keyB.log
python3 -I - $R $S $SEEDSO <<'EOF'
import glob, hashlib, json, re, sys
R, S, SEEDSO = sys.argv[1:4]
ok, rep = True, {}
for arm in 'AB':
    log = open(f'{R}/{arm}.log', errors='replace').read()
    m = re.search(r'MTPENG2_FI_MODULE rank=\d+ src=(\w+) path=(\S+)(?: key=(\S+))? \(([\d.]+) s\)', log)
    try:
        j = json.load(open(f'{R}/{arm}.json'))
    except Exception as e:
        j = {}
    so = glob.glob(f'{S}/{arm}/fi/.cache/flashinfer/*/*/cached_ops/fused_moe_trtllm_sm107_me2/fused_moe_trtllm_sm107_me2.so')
    h = hashlib.sha256(open(so[0], 'rb').read()).hexdigest() if so else None
    rep[arm] = dict(src=m.group(1) if m else None, key=m.group(3) if m else None, s=float(m.group(4)) if m else None,
                    verdict=j.get('verdict'), verdict_ii=j.get('verdict_ii'),
                    code_equal=(j.get('so_cmp') or {}).get('code_equal'), so_sha256=h)
    print(f'FICHK {arm} {json.dumps(rep[arm])}')
a, b = rep['A'], rep['B']
checks = {
    'A src=seed key=0171736ad94c5578 < 5 s': a['src'] == 'seed' and (a['key'] or '').startswith('0171736ad94c5578') and (a['s'] or 99) < 5,
    'B src=build (cold)': b['src'] == 'build',
    'A,B verdict + verdict_ii PASS': all(x['verdict'] == 'PASS' and x['verdict_ii'] == 'PASS' for x in (a, b)),
    'A,B so_cmp code_equal vs registered .so': a['code_equal'] is True and b['code_equal'] is True,
    'A .so = seed .so': a['so_sha256'] == SEEDSO,
}
kb = open(f'{R}/keyB.log', errors='replace').read()
checks['B cold-build key = seed key 0171736ad94c5578 (computed on the node)'] = ' 0171736ad94c5578' in kb
for k, v in checks.items():
    print(f'FICHK {"ok  " if v else "MISS"} {k}')
print(f'FICHK B .so {"==" if b["so_sha256"] == a["so_sha256"] else "!="} A .so (cold build byte-reproducible: {b["so_sha256"] == a["so_sha256"]}); '
      f'B cold build {b["s"]} s vs A seeded load {a["s"]} s')
print('FICHK', 'PASS' if all(checks.values()) else 'FAIL')
EOF
case "$S" in /raid/scratch/yangminl-t23fichk/*-[0-9]*) rm -rf "$S" ;; esac
echo "FICHK end $(date -u +%FT%TZ)"
