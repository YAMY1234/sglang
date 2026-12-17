#!/bin/bash
# dsw1h desktop launcher (Hecate port of dsw1): stage the pack on Hecate Lustre and read the holder's partition (one broker call),
# then start drive.sh on the claim's node 0 with one ssh hop from the login (setsid -f; nothing stays on the login node).
# Hecate is broker-only (10 logins in 10 min lock the account): every touch is gpool-ssh hecate, one-shot; 3 calls in all (show, stage, start).
# Refuses unless the claim is live, lead kimi31pro-atrium-maxtput, task dsw1, 16 GPUs, >= 40 min left, partition batch-xdr|batch-spx.
# usage: launch.sh CLAIM [ARMS]     (DSW1_DRY=1 DSW1_SHOW='<gpool show --json>' DSW1_PART=batch-xdr: print the remote commands, run nothing remote)
set -euo pipefail
CLAIM=$1 ARMS=${2:-A B C}
PK=$(cd "$(dirname "$0")/.." && pwd)
GP=~/Documents/Projects/gpu-pool/bin/gpool SSH=~/Documents/Projects/gpu-pool/bin/gpool-ssh
X=/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op/r1210/dsw1h
if [ -n "${DSW1_DRY:-}${DSW1_SHOW:-}" ]; then SHOW=${DSW1_SHOW:?}; else SHOW=$("$GP" --cluster hecate show "$CLAIM" --json < /dev/null); fi   # DSW1_SHOW alone: a holder with no gpool claim (12-17 gpool step-launch outage)
read -r JOB NODES LEFT OK < <(python3 -I -c '
import json,sys; s=json.loads(sys.argv[1]); h=s.get("hosts"); n=",".join(h) if isinstance(h,list) else (s.get("nodelist") or "")
ok=bool(s.get("live")) and not s.get("closing") and s.get("lead")=="kimi31pro-atrium-maxtput" and str(s.get("task","")).split(";")[0]=="dsw1" and len(s.get("gpus") or [])==16
left=min(int(s.get("left_min") or 0), int(s.get("holder_left_min") or 10**6))
print(s.get("job"), n, left, int(ok))' "$SHOW")
[ "$OK" = 1 ] || { echo "REFUSED: claim $CLAIM not live / not dsw1 / not 16 GPUs"; exit 3; }
[ "$LEFT" -ge 40 ] || { echo "REFUSED: $LEFT min left < 40"; exit 3; }
RID=$(date -u +%m%d-%H%M)-$CLAIM RD=$X/runs/$RID CUT=$(( $(date -u +%s) + (LEFT - 5) * 60 ))
HEAD=${NODES%%,*}
case "$HEAD" in *\[*) HEAD=$(python3 -I -c 'import re,sys; m=re.match(r"([a-z]+)\[(\d+)", sys.argv[1]); print(m[1]+m[2])' "$HEAD");; esac   # hecate[0101-0104] -> hecate0101
cd "$PK" && find bin arms render -type f ! -path '*/__pycache__/*' | sort | xargs sha256sum > MANIFEST.sha256
STAGE="mkdir -p $X/pack.$RID && tar -C $X/pack.$RID -xf - && cd $X/pack.$RID && sha256sum --quiet -c MANIFEST.sha256 && echo STAGE_OK $X/pack.$RID; scontrol show job -o $JOB | grep -o 'Partition=[^ ]*'"
if [ -n "${DSW1_DRY:-}" ]; then PART=${DSW1_PART:?}; echo "DRY stage: tar(bin arms render MANIFEST.sha256) | gpool-ssh hecate \"$STAGE\""
else
  SO=$(tar -C "$PK" -cf - bin arms render MANIFEST.sha256 | "$SSH" hecate "$STAGE"); echo "$SO"
  grep -q "^STAGE_OK $X/pack.$RID\$" <<< "$SO" || { echo "REFUSED: stage not verified (no STAGE_OK)"; exit 4; }
  PART=$(grep -o '^Partition=[^ ]*' <<< "$SO" | cut -d= -f2 || true)
fi
case "$PART" in batch-xdr|batch-spx) [ -s "$PK/arms/$PART/A.env" ] || { echo "REFUSED: no arms for $PART"; exit 3; };;
  *) echo "REFUSED: holder $JOB partition '$PART' is not batch-xdr / batch-spx (pack staged, nothing started)"; exit 3;; esac
CMD="mkdir -p $RD && cd $RD && setsid -f bash $X/pack.$RID/bin/drive.sh $X/pack.$RID $RD $JOB $CLAIM '$NODES' $CUT $PART '$ARMS' > $RD/drive.out 2>&1 < /dev/null; echo DRIVER_STARTED $RD"
# the node's ssh shell may lack the login's Slurm setup (CMH 12-15): the login's SLURM_CONF (if set) and PATH ride along as $1 $2
PRE='unset $(compgen -e | grep "^SLURM_"); [ -n "$1" ] && export SLURM_CONF="$1"; export PATH="$2"'
CB=$(printf '%s\n%s' "$PRE" "$CMD" | base64 -w0)
HOP="ssh -n -o BatchMode=yes -o ConnectTimeout=30 $HEAD \"echo $CB | base64 -d | bash -s -- '\${SLURM_CONF:-}' '\$PATH'\""
if [ -n "${DSW1_DRY:-}" ]; then
  echo "DRY start: gpool-ssh hecate \"$HOP\""; echo "DRY decoded: $(echo "$CB" | base64 -d | tr '\n' ';')"; exit 0
fi
"$SSH" hecate "$HOP" < /dev/null
echo "LAUNCHED claim=$CLAIM job=$JOB partition=$PART head=$HEAD run=$RD cutoff=$(TZ=America/Los_Angeles date -d "@$CUT" '+%H:%M PT')"
