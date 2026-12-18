#!/bin/bash
# CURVE-INT (12-18) copy of nximg1/bin/regrF_nx.sh (md5 070b7f8e): the c1 regrc1 method (rel3) + the c12 C12R phase, on the
# e4ecc50 image. A = e4ecc50 sqsh as shipped (no overlay), B = e4ecc50 sqsh + the CURVE-INT overlay OVL; harness
# curve/int/cl/tp4c12.py (= topx/bin/tp4g1.py + MB_C12) for every boot, so A and B run the same G1c + C12R + step reps.
# Boots W A-a B-a B-b A-b (W discarded), slot-swapped as regrF. Reader: curve/int/cl/rd_int.sh.
# usage: bash regrF_int.sh JOB NODE TAG OVLTAG [HOOK_SHA1 expected in B; default = the image hook 529dfc8e]
set -u
J=$1 N=$2 T=$3 OT=$4 HS=${5:-529dfc8e62a28efb8e3cfc654556b8ff3007ec5f}
L=/lustre/fsw/coreai_comparch_inferencex/yangminl
Y=$L/q38fn-rubin-solis
I=$Y/topx/m17/items; O=$Y/curve/int/off; mkdir -p $O
CM="--comment=lead=q38fn-rubin-solis;task=curve-int-regrF"
[ "$(hostname -s)" = "$N" ] || { echo "REGRF wrong node $(hostname -s)"; exit 2; }
E4=$L/q38fn-solis/img/sglang-f13-rubin-e4ecc50.sqsh
EA=$I/sdso20A.env
FOV=$Y/curve/int/ovl/$OT; NONE=$Y/f13j/ovl/none
for f in $E4 $EA $FOV/FILES $Y/curve/int/cl/tp4c12.py; do [ -s $f ] || { echo "REGRF missing $f"; exit 3; }; done
(cd $FOV && sha256sum -c --quiet SHA256SUMS) || { echo "REGRF overlay sha256 mismatch $FOV"; exit 3; }
echo "REGRF start $J $N $T ovl $OT $(date -u +%FT%TZ)"
HK=python/sglang/srt/arg_groups/qwen4_exp_gb300_hook.py
if grep -qx $HK $FOV/FILES; then H=$(sha1sum $FOV/$HK | cut -c1-40); else H=529dfc8e62a28efb8e3cfc654556b8ff3007ec5f; fi
echo "REGRF hook sha1 $H (want $HS)"
[ "$H" = "$HS" ] || { echo "REGRF candidate hook sha1 is not $HS"; exit 4; }
EAI=$O/$T-A.env; EB=$O/$T-B.env
mk() {  # $1 out, $2 overlay dir, $3 label
  { echo "# CURVE-INT $T $3: sdso20A.env with MB_IMG=e4ecc50 sqsh, MB_FOV=$2, harness tp4c12.py + MB_C12=1"
    grep -v '^#' $EA | sed -e "s#^MB_IMG=.*#MB_IMG='$E4'#" -e "s#^MB_FOV=.*#MB_FOV='$2'#" -e "s#^MB_PY=.*#MB_PY='../../curve/int/cl/tp4c12.py'#"
    echo "MB_C12='1'"; } > $1
}
mk $EAI $NONE A; mk $EB $FOV B
grep -H "MB_IMG\|MB_FOV\|MB_PY\|MB_C12" $EAI $EB
if cat $EAI $EB | grep -v '^#' | grep -q 'SGLANG_GREEDY_DRAFT_FASTPATH\|SGLANG_Q38_MOE_RB\|SGLANG_QSA_FG_LATE_TRIGGER\|FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN'; then echo "REGRF env carries a fixed key"; exit 3; fi
for b in ${REGRF_BOOTS:-W A-a B-a B-b A-b}; do
  E=$EAI; case $b in B-*) E=$EB ;; esac
  TEP4_TASK=curve-int-$T bash $Y/topx/m16/bin/tep4ab_rel.sh $J $N $T-$b $E 28 < /dev/null
  echo "REGRF $b rc=$? $(date -u +%FT%TZ)"
done
echo "REGRF done $(date -u +%FT%TZ)"
